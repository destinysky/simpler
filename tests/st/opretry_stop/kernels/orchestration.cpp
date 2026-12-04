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
#include "orchestration_api.h"
#include "platform_comm/comm_context.h"

constexpr uint64_t kTransientFault = 1ULL << 8;
constexpr uint64_t kFaultModeMask = kTransientFault - 1;

extern "C" {
__attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 9};
}

__attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    auto *comm = reinterpret_cast<CommContext *>(args.scalar<uint64_t>(0));
    const auto mode = args.scalar<uint64_t>(1);
    CoreTaskArgs read;
    read.add_input(args.tensor(0).ref());
    read.add_output(args.tensor(1).ref());
    read.add_scalar(reinterpret_cast<uint64_t>(comm));
    rt_submit_aiv_task(0, read);

    CoreTaskArgs gate;
    gate.add_input(args.tensor(1).ref());
    gate.add_output(args.tensor(2).ref());
    gate.add_inout(args.tensor(4).ref());
    gate.add_input(args.tensor(5).ref());
    gate.add_scalar(reinterpret_cast<uint64_t>(comm));
    gate.add_scalar(mode);
    const auto gate_output = rt_submit_aiv_task(1, gate);

    if ((mode & kFaultModeMask) == 3 && comm->rankId == 0) {
        uint32_t index[1] = {0};
        (void)get_tensor_data<float>(args.tensor(2).ref(), 1, index, gate_output.task_id());
        const auto attempts = get_tensor_data<uint32_t>(args.tensor(4).ref(), 1, index, gate_output.task_id());
        if ((mode & kTransientFault) == 0 || attempts == 1)
            rt_report_fatal(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, "opretry test: peer waiting after SDMA read");
    }
    CoreTaskArgs consume;
    consume.add_input(args.tensor(1).ref());
    consume.add_output(args.tensor(3).ref());
    consume.add_input(args.tensor(2).ref());
    rt_submit_aiv_task(2, consume);
}
}
