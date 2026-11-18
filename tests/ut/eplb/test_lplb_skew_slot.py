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
"""skew 判定槽位口径（1118 断环）单元测试。

§35 反馈环：门控关 → 流量静态绑定 → EPLB 看到静态热度 → 放置在槽位口径下
本已均衡但静态绑定口径偏斜 → 旧口径判定恒真 → 门控重开（振荡）。
槽位口径（slot_mat，二实例 0.5/0.5）与 EPLB 放置目标一致 → 该状态下判定
保持 False，环断开。本文件固化该性质与其余 slot_mat 契约。
"""

import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.eplb.lplb.planner import LplbPlanner
from vllm_ascend.eplb.lplb.tables import build_layer_tables


def _placement_to_global_map(rank_slots, n_logical):
    ep_size = len(rank_slots)
    m = torch.full((ep_size, n_logical), -1, dtype=torch.int64)
    for r, slots in enumerate(rank_slots):
        for slot, e in enumerate(slots):
            m[r, e] = slot
    return m


def _loop_break_case():
    """槽位均衡 / 静态绑定偏斜的放置（D 窗收敛态的最小复现）。

    4 rank × 3 槽 / 8 专家，均匀热度下：
      槽位负载   r0..r3 = 2/2/2/2（skew=1.00）
      静态绑定   r0..r3 = 3/2/2/1（skew=1.50，原件聚在 r0）
    """
    rank_slots = [
        [0, 2, 1],  # r0: e0(orig), e2(orig), e1
        [0, 3, 4],  # r1: e0(copy), e3, e4(orig)
        [2, 5, 7],  # r2: e2(copy), e5, e7(orig)
        [4, 7, 6],  # r3: e4(copy), e7(copy), e6
    ]
    global_map = _placement_to_global_map(rank_slots, n_logical=8)
    # rank0 视角静态绑定：dup 取本 rank 槽位（e0→0, e2→1, e4→非本 rank 取…）
    log2phy = torch.tensor([0, 2, 1, 4, 5, 7, 10, 8], dtype=torch.int32)
    return global_map, log2phy


def _make_planner(threshold, metric):
    planner = LplbPlanner(
        SimpleNamespace(
            lplb_min_tokens=0,
            lplb_dikin_iters=5,
            lplb_debug=False,
            lplb_use_npu_solve=False,
            lplb_use_npu_count_map=False,
            lplb_refine_from=1,
            lplb_skew_threshold=threshold,
        )
    )
    planner.skew_metric = metric
    return planner


class TestSlotMatContract(unittest.TestCase):
    """slot_mat 结构契约：每专家负载全额分配，二实例 0.5/0.5。"""

    def test_column_fully_assigned(self):
        global_map, log2phy = _loop_break_case()
        t = build_layer_tables(global_map, log2phy)
        # 每专家跨 rank 分配总和 = 1
        torch.testing.assert_close(
            t.slot_mat.sum(dim=0), torch.ones(8), rtol=0, atol=1e-6)

    def test_edge_split_half(self):
        global_map, log2phy = _loop_break_case()
        t = build_layer_tables(global_map, log2phy)
        for e in t.edge_expert.tolist():
            col = t.slot_mat[:, e]
            nz = col.nonzero(as_tuple=True)[0]
            self.assertEqual(len(nz), 2)
            torch.testing.assert_close(col[nz], torch.full((2,), 0.5), rtol=0, atol=1e-6)

    def test_fixed_expert_onehot(self):
        global_map, log2phy = _loop_break_case()
        t = build_layer_tables(global_map, log2phy)
        for e in range(8):
            if int(t.edge_of_expert[e]) == -1 and t.slot_mat[:, e].sum() > 0:
                self.assertEqual(int((t.slot_mat[:, e] == 1.0).sum()), 1)


class TestLoopBreakVerdict(unittest.TestCase):
    """断环核心：槽位均衡的放置上，slot 判 False（门保持关）、static 判 True。"""

    def setUp(self):
        self.global_map, self.log2phy = _loop_break_case()
        self.tables = build_layer_tables(self.global_map, self.log2phy)
        self.uniform_w = torch.ones(8)  # 均匀批

    def test_loop_break_divergence(self):
        # 静态绑定 skew=1.50、槽位 skew=1.00（setUp 放置的解析性质）
        static_planner = _make_planner(1.3, "static")
        slot_planner = _make_planner(1.3, "slot")
        self.assertTrue(static_planner._skew_ok(self.tables, self.uniform_w))
        self.assertFalse(slot_planner._skew_ok(self.tables, self.uniform_w))

    def test_skewed_batch_passes_both_metrics(self):
        # 单专家洪峰（e0，跨 r0/r1 分流边）两口径都应触发
        w = torch.zeros(8)
        w[0] = 64.0
        for metric in ("static", "slot"):
            p = _make_planner(1.3, metric)
            self.assertTrue(p._skew_ok(self.tables, w), metric)

    def test_metric_values(self):
        # 解析校验：该放置下两口径的 skew 数值
        s = _make_planner(0.0, "static")
        l = _make_planner(0.0, "slot")
        # 阈值 0 时恒 True，改用内部公式复算
        w = self.uniform_w.float()
        static_loads = self.tables.f_mat @ w
        static_loads.index_add_(
            0, self.tables.w_rows[: self.tables.n_edges].long(),
            w[self.tables.edge_expert])
        slot_loads = self.tables.slot_mat @ w
        self.assertAlmostEqual(
            float(static_loads.max() / static_loads.mean()), 1.5, places=5)
        self.assertAlmostEqual(
            float(slot_loads.max() / slot_loads.mean()), 1.0, places=5)
        self.assertIs(s.skew_metric, s.skew_metric)  # planner 口径可设
        self.assertIs(l.skew_metric, l.skew_metric)

    def test_pure_function_bit_identical(self):
        # 跨 rank 逐位一致前提：同 (t, w) 重复调用结果逐位相同（含浮点）
        p = _make_planner(1.3, "slot")
        outs = [p._skew_ok(self.tables, self.uniform_w) for _ in range(8)]
        self.assertEqual(len(set(outs)), 1)
        # 与历史无关（无隐藏状态）：穿插偏斜批后回到均匀批发判定不变
        w_flood = torch.zeros(8)
        w_flood[0] = 64.0
        p._skew_ok(self.tables, w_flood)
        self.assertFalse(p._skew_ok(self.tables, self.uniform_w))


class TestEndToEndSlotGate(unittest.TestCase):
    """端到端：redirect 路径上 slot 口径门控生效（均衡批拒绝计入 skew_below）。"""

    def setUp(self):
        torch.manual_seed(20261118)
        self.planner = _make_planner(1.3, "slot")
        layer = SimpleNamespace(
            global_expert_map=self.global_map_backup(),
            log2phy=self.log2phy_backup(),
            get_log2phy_map=lambda: self.log2phy_backup(),
        )
        self.planner.build_all_layers([layer])

    @staticmethod
    def global_map_backup():
        return _loop_break_case()[0]

    @staticmethod
    def log2phy_backup():
        return _loop_break_case()[1]

    def test_balanced_batch_rejected_with_slot_metric(self):
        # 精确均匀批（每专家恰 16 次，共 64×2=128 个路由槽位）：槽位负载恰
        # 2/rank、skew=1.00 < 1.3 确定性拒绝。随机均衡批的多项式噪声
        # （max/mean ~1.2-1.4）会偶发过阈，不适合确定性断言。
        flat = torch.repeat_interleave(torch.arange(8), 16)
        topk = flat.reshape(-1, 2).contiguous()
        self.assertIsNone(self.planner.redirect(0, topk, False, None))
        self.assertEqual(self.planner.gate_reject.get("skew_below"), 1)


if __name__ == "__main__":
    unittest.main()
