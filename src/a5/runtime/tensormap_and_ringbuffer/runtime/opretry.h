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
#pragma once

#include "common/opretry_control.h"
#include "runtime_core.h"
#include "runtime_status.h"
#include "aicpu/cache_maintenance.h"

// A stop request uses the ordinary fatal-exit path without replacing an existing fault.
inline bool opretry_checkpoint(RuntimeContext *rt) {
    if (rt == nullptr || rt->opretry_control == 0) return false;
    auto *control = reinterpret_cast<OpRetryControl *>(rt->opretry_control);
    cache_invalidate_range(control, sizeof(*control));
    if (control->run_epoch != rt->opretry_epoch || control->requested_epoch != rt->opretry_epoch) return false;
    auto *header = rt->orchestrator.sm_header;
    if (header->sched_error_code.load(std::memory_order_acquire) == SIMPLER_ERROR_NONE) {
        int32_t expected = SIMPLER_ERROR_NONE;
        header->orch_error_code.compare_exchange_strong(
            expected, SIMPLER_ERROR_OPRETRY_STOP, std::memory_order_acq_rel
        );
    }
    return true;
}
