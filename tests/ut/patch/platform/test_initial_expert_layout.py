# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest

from vllm_ascend.distributed.eplb.eplb_state import EXPERT_MAPPING_EP_SIZE
from vllm_ascend.patch.platform import patch_eplb
from vllm_ascend.patch.platform.patch_eplb import (
    _build_distributed_initial_expert_map,
    _with_allocated_redundant_experts,
    _with_expert_mapping_ep_size,
)


def test_initial_replicas_are_spread_across_ep_ranks():
    layout = _build_distributed_initial_expert_map(5, 3, ep_size=2)
    assert layout == [0, 1, 2, 3, 2, 3, 4, 0]
    assert [layout[:4].count(0), layout[4:].count(0)] == [1, 1]


def test_initial_layout_preserves_v1_and_zero_redundancy():
    assert _build_distributed_initial_expert_map(5, 3, ep_size=1) == [
        0,
        1,
        2,
        3,
        4,
        0,
        1,
        2,
    ]
    assert _build_distributed_initial_expert_map(5, 0, ep_size=5) == list(range(5))
    with pytest.raises(ValueError, match="divisible"):
        _build_distributed_initial_expert_map(5, 2, ep_size=2)


def test_weight_mapping_ep_size_is_scoped_to_the_call():
    wrapped = _with_expert_mapping_ep_size(
        lambda _model: EXPERT_MAPPING_EP_SIZE.get(),
        lambda model: model.moe_config.ep_size if model._use_v2_model_runner else 1,
    )
    v2 = SimpleNamespace(moe_config=SimpleNamespace(ep_size=4), _use_v2_model_runner=True)
    v1 = SimpleNamespace(moe_config=SimpleNamespace(ep_size=4), _use_v2_model_runner=False)
    assert wrapped(v2) == 4
    assert wrapped(v1) == 1
    assert EXPERT_MAPPING_EP_SIZE.get() == 1


class _Experts:
    def __init__(self, num_experts, num_logical_experts, fused_shared=0, mix_placement=False):
        self.moe_config = SimpleNamespace(num_experts=num_experts, num_logical_experts=num_logical_experts)
        self.expert_map_manager = SimpleNamespace(num_fused_shared_experts=fused_shared)
        self.mix_placement = mix_placement


def _model(*layers):
    return SimpleNamespace(modules=lambda: [SimpleNamespace(), *layers], named_parameters=lambda: [])


def _requested_redundancy(routed_experts):
    return _with_allocated_redundant_experts(
        lambda model, num_experts, num_redundant_experts=0: num_redundant_experts,
        routed_experts,
    )


def test_weight_mapping_places_ascend_allocated_replicas():
    make = _requested_redundancy(_Experts)
    model = _model(_Experts(80, 64), _Experts(80, 64))
    assert make(model, 64) == 16
    assert make(model, num_experts=64, num_redundant_experts=8) == 8


@pytest.mark.parametrize(
    "layers",
    [
        [_Experts(64, 64)],
        [_Experts(80, 64, mix_placement=True)],
        [_Experts(80, 64), _Experts(72, 64)],
        [_Experts(80, 64, fused_shared=2)],
    ],
    ids=["no_replicas", "mixed_placement", "layers_disagree", "mapping_differs"],
)
def test_weight_mapping_keeps_the_requested_redundancy(layers):
    assert _requested_redundancy(_Experts)(_model(*layers), 64) == 0


def test_model_weight_mapping_covers_ascend_allocated_replicas():
    """Legacy ``load_weights`` call the class attribute patched at import time."""
    routed_experts = patch_eplb._routed_experts.RoutedExperts
    layer = object.__new__(routed_experts)
    for name, value in vars(_Experts(80, 64)).items():
        object.__setattr__(layer, name, value)

    mapping = routed_experts.make_expert_params_mapping(_model(layer), "gate_proj", "down_proj", "up_proj", 64)

    logical_by_physical = {
        expert_id: int(weight_name.split(".")[1]) for _, weight_name, expert_id, shard_id in mapping if shard_id == "w2"
    }
    assert logical_by_physical == {physical: physical % 64 for physical in range(80)}
