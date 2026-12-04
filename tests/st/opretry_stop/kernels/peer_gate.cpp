/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#ifndef __gm__
#define __gm__
#endif
#ifndef __aicore__
#define __aicore__ [aicore]
#endif

#include <pto/pto-inst.hpp>
#include "async_kernel_api.h"
#include "common/platform_config.h"
#include "platform_comm/comm_context.h"
#include "tensor.h"

// Counters occupy separate cache lines. READY proves the peer registered its
// completion wait after its real SDMA read finished.
constexpr int kReadyWord = 16;
constexpr uint64_t kReadyTimeoutTicks = 5ULL * PLATFORM_PROF_SYS_CNT_FREQ;

constexpr uint64_t kTransientFault = 1ULL << 8;
constexpr uint64_t kFaultModeMask = kTransientFault - 1;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    auto ctx = get_async_ctx(args);
    auto *token = reinterpret_cast<__gm__ Tensor *>(args[1]);
    auto *evidence = reinterpret_cast<__gm__ Tensor *>(args[2]);
    auto *signal_tensor = reinterpret_cast<__gm__ Tensor *>(args[3]);
    auto *comm = reinterpret_cast<__gm__ CommContext *>(args[4]);
    int mode = static_cast<int>(args[5]) & kFaultModeMask;
    auto *record = reinterpret_cast<__gm__ uint32_t *>(evidence->buffer.addr) + evidence->start_offset;
    auto *signals =
        reinterpret_cast<volatile __gm__ uint32_t *>(signal_tensor->buffer.addr) + signal_tensor->start_offset;
    const auto offset = reinterpret_cast<uint64_t>(signals) - comm->windowsIn[comm->rankId];
    auto *peer = reinterpret_cast<__gm__ uint32_t *>(comm->windowsIn[1 - comm->rankId] + offset);
    auto *done = reinterpret_cast<__gm__ float *>(token->buffer.addr) + token->start_offset;
    if ((args[5] & kTransientFault) != 0 && record[0] != 0) mode = 0;
    record[0] += 1;
    *done = 1.0f;
    pto2::detail::defer_flush_range(done, sizeof(float));
    if (comm->rankId == 1) {
        save_expected_notification_counter(ctx, signals, 1);
        record[1] = 1;
        pto2::detail::defer_flush(ctx);
        pto2::detail::defer_flush_range(record, 64);
        send_notification(peer + kReadyWord, 1, pto::comm::NotifyOp::Set);
        if (mode == 0) send_notification(peer, 1, pto::comm::NotifyOp::Set);
        return;
    }
    const uint64_t start = get_sys_cnt();
    while (true) {
        pto2::detail::defer_flush_range(signals + kReadyWord, sizeof(uint32_t));
        if (signals[kReadyWord] == 1) break;
        if (get_sys_cnt() - start >= kReadyTimeoutTicks) {
            record[3] = 1;
            pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
            pto2::detail::defer_flush(ctx);
            pto2::detail::defer_flush_range(record, 64);
            return;
        }
    }
    record[2] = static_cast<uint32_t>(mode);
    if (mode == 5) {
        // Runtime's example/kernel_func/error_OP.cpp uses the same instruction.
        // Publish the handshake evidence before interrupting this AIV; no
        // completion condition or normal kernel return reports this failure.
        pto2::detail::defer_flush_range(record, 64);
        pto2::detail::defer_flush(ctx);
        asm volatile("trap" ::: "memory");
        return;
    } else if (mode == 1) {
        // Existing scheduler validation rejects this completion descriptor;
        // no invalid DMA or hardware CQE is fabricated.
        register_completion_condition(ctx, CompletionToken{0, 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0});
    } else if (mode == 2) {
        record[4] = 1;
        for (uint32_t i = 0; i <= ctx.completion_capacity; ++i)
            register_completion_condition(
                ctx,
                CompletionToken{
                    reinterpret_cast<uint64_t>(record + 4), 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0
                }
            );
    } else if (mode != 3) {
        // Mode 4 deliberately withholds the protocol notification; both
        // AIV kernels return and the runtime waits on an unmet condition.
        if (mode == 0) send_notification(peer, 1, pto::comm::NotifyOp::Set);
        save_expected_notification_counter(ctx, signals, 1);
    }
    pto2::detail::defer_flush(ctx);
    pto2::detail::defer_flush_range(record, 64);
}
