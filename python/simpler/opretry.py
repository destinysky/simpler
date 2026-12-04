# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class OpRetryConfig:
    """Opt in to replayable tasks. Each fault-to-accept round and final settlement
    use timeout_s independently; execution keeps its native wait timeouts.
    retry_count excludes the original execution. Zero timeout is unbounded.
    """

    timeout_s: float = 30.0
    retry_count: int = 1

    def __post_init__(self) -> None:
        if type(self.retry_count) is not int or self.retry_count < 0:
            raise ValueError("opretry retry_count must be a nonnegative integer")
        if not math.isfinite(self.timeout_s) or self.timeout_s < 0:
            raise ValueError("opretry timeout_s must be nonnegative and finite (0 means no coordination deadline)")
