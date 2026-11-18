#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""步级流水模式（§28 修复②，LPLB_ASCEND_PIPELINED）单元测试。

CPU 可跑：need_all_reduce=True + ep_group=None → flush 走本地 buffer
（与 AllGather 同语义），验证步边界/滞后一步 ratio/判定回填/重建失效/确定性。
"""

import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.eplb.lplb.planner import LplbPlanner


def _placement_to_global_map(rank_slots, n_logical):
    ep_size = len(rank_slots)
    m = torch.full((ep_size, n_logical), -1, dtype=torch.int64)
    for r, slots in enumerate(rank_slots):
        for slot, e in enumerate(slots):
            m[r, e] = slot
    return m


def _two_layer_case():
    """4 rank / 8 专家 / 每 rank 3 槽：e0、e2 入域。"""
    rank_slots = [
        [0, 1, 4],
        [2, 3, 4],
        [4, 5, 0],
        [6, 7, 2],
    ]
    global_map = _placement_to_global_map(rank_slots, n_logical=8)
    log2phy = torch.tensor([0, 1, 3, 4, 2, 7, 9, 10], dtype=torch.int32)
    return global_map, log2phy


def _make_planner(threshold=0.0):
    planner = LplbPlanner(
        SimpleNamespace(
            lplb_min_tokens=0,
            lplb_dikin_iters=5,
            lplb_debug=False,
            lplb_use_npu_solve=False,
            lplb_use_npu_count_map=False,
            lplb_refine_from=1,
            lplb_skew_threshold=threshold,
            lplb_skew_recheck_steps=3,
        )
    )
    planner.pipelined = True
    global_map, log2phy = _two_layer_case()
    layers = []
    for _ in range(2):
        layers.append(SimpleNamespace(
            global_expert_map=global_map.clone(),
            log2phy=log2phy.clone(),
            get_log2phy_map=lambda: log2phy.clone(),
        ))
    planner.build_all_layers(layers)
    planner.update_layer_tables(0, global_map, log2phy.clone(), heat=torch.ones(8))
    planner.update_layer_tables(1, global_map, log2phy.clone(), heat=torch.ones(8))
    return planner


def _concentrated():
    return torch.zeros(64, 2, dtype=torch.int64)  # 全打 e0


def _uniform_exact():
    flat = torch.repeat_interleave(torch.arange(8), 16)
    return flat.reshape(-1, 2).contiguous()


def _run_step(planner, batch):
    """一步 = 两层依次 redirect（层序 0→1）。"""
    outs = [planner.redirect(0, batch, True, None),
            planner.redirect(1, batch, True, None)]
    return outs


class TestPipelinedBasic(unittest.TestCase):

    def test_first_step_no_ratio_falls_back(self):
        p = _make_planner()
        outs = _run_step(p, _concentrated())
        self.assertTrue(all(o is None for o in outs))  # 首步无历史 ratio → 静态绑定
        self.assertEqual(p.count_calls, 2)  # count 照跑（写 buffer）

    def test_second_step_redirects_with_stale_ratio(self):
        p = _make_planner()
        _run_step(p, _concentrated())  # 步 1：写 buffer
        outs = _run_step(p, _concentrated())  # 步 2：首层 flush → ratio 生效
        self.assertTrue(all(o is not None for o in outs))
        # flush 清的是步 1 的挂起集；步 2 自己的 count 已重新登记
        self.assertEqual(p._pipe_fresh, {0, 1})
        # 输出含 e0 的两个物理实例（0 与 8：r0 slot0 / r2 slot2）
        out_flat = outs[0].reshape(-1)
        self.assertTrue(((out_flat == 0) | (out_flat == 8)).all())
        # 洪峰下 LP 应显著分流（两侧都有流量）
        self.assertGreater(int((out_flat == 8).sum()), 0)
        self.assertGreater(int((out_flat == 0).sum()), 0)

    def test_step_boundary_by_layer_rollover(self):
        p = _make_planner()
        p.redirect(0, _concentrated(), True, None)
        p.redirect(1, _concentrated(), True, None)
        self.assertEqual(p._pipe_fresh, {0, 1})
        p.redirect(0, _concentrated(), True, None)  # 层号回卷 → flush
        self.assertEqual(p._pipe_fresh, {0})  # 步 2 仅层 0 已写


class TestPipelinedGate(unittest.TestCase):

    def test_verdict_reject_propagates_to_next_step(self):
        # v2 去同步化：判定 flag 留设备侧，host 在下一次 flush 收割——拒绝比
        # v1 多滞后一个 flush（步 4 的均衡计数在步 5 flush 判定、步 6 生效）
        p = _make_planner(threshold=2.0)
        _run_step(p, _concentrated())  # 步 1 偏斜批
        outs = _run_step(p, _concentrated())  # 步 2：flush 解出偏斜 ratio → 分流
        self.assertTrue(all(o is not None for o in outs))
        outs = _run_step(p, _uniform_exact())  # 步 3：均衡批写 buffer（map 仍用偏斜 ratio）
        self.assertTrue(all(o is not None for o in outs))
        _run_step(p, _uniform_exact())  # 步 4：均衡计数入 buffer
        outs = _run_step(p, _uniform_exact())  # 步 5：flush 收割均衡 flag；首层 ①−
        # 检查先于本步 flush → 首层走 identity-ratio map（非 None 但语义=静态
        # 绑定），次层起 G-skip 生效
        self.assertIsNotNone(outs[0])
        self.assertIsNone(outs[1])
        outs = _run_step(p, _uniform_exact())  # 步 6：全层 G-skip 生效
        self.assertTrue(all(o is None for o in outs))
        # 全层跳过的步不进流水分支 → flush 不触发 → 旧 flag 挂起待恢复计数时
        # 收割（自恢复设计）——本序列只收割了一次：below=2（两层各一）
        self.assertEqual(p.gate_reject.get("skew_below"), 2)

    def test_rebuild_invalidates_pipe_ratio(self):
        p = _make_planner()
        _run_step(p, _concentrated())
        _run_step(p, _concentrated())
        self.assertTrue(p._pipe_valid)
        global_map, log2phy = _two_layer_case()
        p.update_layer_tables(0, global_map, log2phy.clone(), heat=torch.ones(8))
        self.assertNotIn(0, p._pipe_valid)  # 旧 ratio 随旧表作废
        self.assertIn(1, p._pipe_valid)  # 未重建的层不受影响


class TestPipelinedDeterminism(unittest.TestCase):

    def test_replay_identical(self):
        results = []
        for _ in range(2):
            p = _make_planner(threshold=2.0)
            seq = []
            for batch in (_concentrated(), _concentrated(), _uniform_exact(), _uniform_exact()):
                seq.append(_run_step(p, batch))
            results.append(seq)
        for step_a, step_b in zip(results[0], results[1]):
            for a, b in zip(step_a, step_b):
                if a is None or b is None:
                    self.assertIs(a, b)
                else:
                    self.assertTrue(torch.equal(a, b))

    def test_buffer_rows_track_per_layer_histogram(self):
        p = _make_planner()
        # 层 0 与层 1 不同批：buffer 各行应持有各自的直方图
        p.redirect(0, torch.zeros(16, 2, dtype=torch.int64), True, None)   # 全 e0
        p.redirect(1, torch.ones(16, 2, dtype=torch.int64) * 3, True, None)  # 全 e3
        self.assertEqual(int(p._pipe_buf[0, 0]), 32)
        self.assertEqual(int(p._pipe_buf[0, 3]), 0)
        self.assertEqual(int(p._pipe_buf[1, 3]), 32)
        self.assertEqual(int(p._pipe_buf[1, 0]), 0)


if __name__ == "__main__":
    unittest.main()
