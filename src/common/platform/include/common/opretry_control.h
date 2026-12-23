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

#include <cstdint>
#include <type_traits>

// One attempt's stop request. Storage remains owned until execution has stopped.
struct OpRetryControl {
    uint64_t dispatch_id{0};
    volatile uint64_t requested_dispatch_id{0};
};
inline constexpr uint32_t OPRETRY_STOP_POLL_INTERVAL = 64;
static_assert(sizeof(OpRetryControl) == 16);
static_assert(std::is_trivially_copyable_v<OpRetryControl> && std::is_standard_layout_v<OpRetryControl>);
