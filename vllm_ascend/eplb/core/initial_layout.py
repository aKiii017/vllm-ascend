#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Initial physical expert layout shared by weight loading and the runtime placement.

The flattened position is the global physical expert id; rank ``r`` owns the slice
``[r * slots_per_rank, (r + 1) * slots_per_rank)``. Originals stay contiguous per
rank and every redundant slot is a copy of one original of another rank, arranged
so that the LPLB solve kernel can take every redundant expert without dropping
edges: each rank is the home of at most ``replicas_per_rank`` duplicated experts
and hosts exactly ``replicas_per_rank`` copies.
"""
import numpy as np

# LPLB solve kernel: edges per rank on each side (home side and copy side).
MAX_REPLICAS_PER_RANK = 2


def _sequential_expert_map(
    num_routed_experts: int,
    num_redundant_experts: int,
    ep_size: int,
) -> list[int]:
    """Fallback for redundancy that cannot be spread evenly: copies follow the originals."""
    slots_per_rank = (num_routed_experts + num_redundant_experts) // ep_size
    result: list[int] = []
    primary_begin = 0
    for rank in range(ep_size):
        redundant_count = num_redundant_experts // ep_size + (rank < num_redundant_experts % ep_size)
        primary_end = primary_begin + slots_per_rank - redundant_count
        result.extend(range(primary_begin, primary_end))
        result.extend((primary_end + index) % num_routed_experts for index in range(redundant_count))
        primary_begin = primary_end
    return result


def build_distributed_initial_expert_map(
    num_routed_experts: int,
    num_redundant_experts: int,
    ep_size: int,
) -> list[int]:
    """Return physical-to-logical ids for ``num_routed_experts + num_redundant_experts`` slots.

    With ``replicas_per_rank = num_redundant_experts // ep_size`` copies on every rank, the copy
    ``j`` of rank ``r`` duplicates original ``j`` of rank ``(r + 1 + j) % ep_size``. Rank ``s``
    therefore exports its originals ``0..replicas_per_rank-1`` to ranks ``s-1 .. s-replicas_per_rank``:
    ``replicas_per_rank`` outgoing and ``replicas_per_rank`` incoming edges per rank.
    """
    if num_redundant_experts == 0:
        return list(range(num_routed_experts))
    num_physical_experts = num_routed_experts + num_redundant_experts
    if num_routed_experts < 1 or ep_size < 1 or num_physical_experts % ep_size:
        raise ValueError("Physical experts must be divisible by a positive EP size")

    replicas_per_rank, uneven = divmod(num_redundant_experts, ep_size)
    if uneven or replicas_per_rank > MAX_REPLICAS_PER_RANK or ep_size < 2:
        return _sequential_expert_map(num_routed_experts, num_redundant_experts, ep_size)

    homes_per_rank = num_routed_experts // ep_size
    result: list[int] = []
    for rank in range(ep_size):
        first = rank * homes_per_rank
        result.extend(range(first, first + homes_per_rank))
        for j in range(replicas_per_rank):
            source = (rank + 1 + j) % ep_size
            result.append(source * homes_per_rank + j)
    return result


def initial_placement_tensor(num_routed_experts: int, num_redundant_experts: int, ep_size: int):
    """Same layout as a ``[ep_size, slots_per_rank]`` int32 tensor for the runtime placement."""
    placement = build_distributed_initial_expert_map(num_routed_experts, num_redundant_experts, ep_size)
    return np.array(placement, dtype=np.int32).reshape(ep_size, -1)
