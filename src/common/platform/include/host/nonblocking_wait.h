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

#include <chrono>
#include "runtime_c_api.h"

// Per-event timeout tracking for nonblocking completion polling.
// Pending polls keep their deadline; each following event gets a full timeout.
class NonblockingWait {
public:
    template <typename Query>
    int poll(void *event, int timeout_ms, bool *complete, Query query) {
        if (event_ != event) {
            event_ = event;
            started_ = Clock::now();
        }
        const int rc = query(complete);
        if (rc != 0) return rc;
        if (*complete) event_ = nullptr;
        else if (timeout_ms >= 0 && Clock::now() - started_ >= std::chrono::milliseconds(timeout_ms))
            return SIMPLER_NATIVE_RUN_WAIT_TIMEOUT;
        return 0;
    }

private:
    using Clock = std::chrono::steady_clock;
    void *event_{nullptr};
    Clock::time_point started_{};
};
