# SPDX-License-Identifier: Apache-2.0
"""LPLB 静态表预解（worker 子进程侧）。

背景（2026-11-16 profiler 定位）：update_layer_tables 在主进程做
reduce_to_mappable + build_layer_tables + _solve_lp（CPU ~10ms/层）+
heat D2H + to_device，每层 ~20ms host 停顿 × 26 层 ≈ 0.5s/周期，
设备空隙 8 倍于 OFF 基线（trace 与 tables rebuilt 日志 100% 对齐）。

本模块把 CPU 部分（reduce/build/LP 预解）挪到 EPLB worker 子进程
（pack_update_info 处 heat/log2phy/global_map 本就已备齐），
成品 LayerTables（CPU 张量，含 ratio_static）随既有 IPC 链路回传，
主进程只做 build_npu_view/build_map_view + to_device。

契约：
- presolve_layer 全兜底：任何异常返回 None，主进程回退原有全量路径
  （worker 崩溃会挂死引擎，辅助计算绝不允许抛出——18:15 实录）。
- 输入与主进程路径同源（global_expert_map=new_expert_map、log2phy=
  generate_log2phy_map 产物、heat=pack 的逐逻辑专家热度），
  torch 单线程（worker 子进程 torch.set_num_threads(1)）确定性归约，
  各 rank 独立预解结果 bit 一致（tests/ut/eplb/test_lplb_presolve.py 覆盖）。
"""

from __future__ import annotations

import logging

import torch

from vllm_ascend.eplb.lplb.planner import LplbPlanner
from vllm_ascend.eplb.lplb.tables import build_layer_tables, reduce_to_mappable

logger = logging.getLogger(__name__)


def presolve_layer(
    global_expert_map: torch.Tensor,
    log2phy: torch.Tensor,
    heat: torch.Tensor,
    dikin_iters: int,
) -> dict | None:
    """放置刷新时的单层 CPU 预解（worker 子进程调用，异常返回 None）。

    Args:
        global_expert_map: [ep_size, n_logical] int，值=逻辑专家在该 rank 的
            局部槽位号，未放置为 -1（与 build_layer_tables 契约一致）。
        log2phy: [n_logical] int32，本 rank 静态绑定（generate_log2phy_map 产物）。
        heat: [n_logical] float，逐逻辑专家周期热度（全 rank 一致）。
        dikin_iters: Dikin 迭代数（planner 同源配置）。

    Returns:
        {"tables": LayerTables(CPU, ratio_static 已填或 None),
         "n_dropped": int, "n_total": int}；失败返回 None。
    """
    try:
        global_expert_map = global_expert_map.to(torch.int64).cpu()
        log2phy = log2phy.to(torch.int32).cpu()
        heat_t = heat.detach().to(torch.float32).cpu()

        reduced_map, n_dropped, n_total = reduce_to_mappable(
            global_expert_map, log2phy, heat_t
        )
        tables = build_layer_tables(reduced_map, log2phy)
        if heat_t is not None and tables.n_edges > 0:
            ratio_static, avail, _ = LplbPlanner._solve_lp(
                tables, heat_t, dikin_iters
            )
            tables.ratio_static = ratio_static if bool(avail.item()) else None
        return {
            "tables": tables,
            "n_dropped": int(n_dropped),
            "n_total": int(n_total),
        }
    except Exception as e:  # noqa: BLE001 —— 辅助计算全兜底，崩 worker 挂死引擎
        logger.warning("[lplb/presolve] 层预解失败，主进程将回退全量路径: %s", e)
        return None
