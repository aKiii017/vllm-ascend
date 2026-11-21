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
"""LPLB 高频路径：count → solve → map（P2 torch 原型）。

设计依据：LPLB-P1-design.md §4。三步全部用 torch 现成算子在 device 上完成，
不引入自定义算子；整条路径（含 avail 判定）无 host 同步——所有分支通过
torch.where 在 device 上选择，avail 失败计数存 device 张量，读取时才同步。
语义即对拍 golden reference（§4.6）：

- solve：全局单 LP（不按组拆），Dikin 仿射缩放迭代 ×lplb_dikin_iters，
  可用性判定失败时全部边兜底 0.5 对半分
- map：全局线性同余 key (i*499+41) & 0x7FFFFFFF 段内排序 + 精确整数分流
  round(ratio_e × n_e)；key 值两两不同（499 与 2^31 互质），
  排序结果与实现无关，AllGather 模式下各 rank 逐位一致
- 打散不用原 kernel 的 % N_e 形式，天然规避 gcd(499, N_e)≠1 的非置换缺陷
"""

import os
import threading
import time

import torch
import torch.distributed as dist
from vllm.logger import logger

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.eplb.lplb.npu_solve import (
    _KERNEL_GEOMETRY,
    NpuMapView,
    NpuSolveView,
    build_map_view,
    build_npu_view,
    kernel_available,
)
from vllm_ascend.eplb.lplb.tables import (
    FALLBACK_RATIO,
    LayerTables,
    build_layer_tables,
    reduce_to_mappable,
)

# Dikin 迭代常数（§4.2，更新形式与 minilp.cu 对齐：d = x∘g 乘性更新）
_STEP_FACTOR = 0.999  # 步长系数：α = 0.999 / d_max
_AVAIL_D_MAX = 0.1  # 收敛判定：d_max 阈值（有符号 max，与 kernel 一致）
_AVAIL_BIG_M = 1e-4  # 可行性判定：人工变量 x_M 上界
_AVAIL_RESIDUAL = 0.05  # 可行性判定：|Ax-b|_max 阈值
# map 打散常数（§4.3，对齐原 kernel 的线性同余形式）
_SCATTER_MUL = 499
# 表重建 host 开销打点：每 MoE 层数（DeepSeek-V2-Lite 26 层）聚合输出一条
_REBUILD_LOG_EVERY = 26
_SCATTER_ADD = 41
_KEY_MASK = 0x7FFFFFFF

# 运行状态汇总日志的节流间隔（秒）。非 debug 模式下这是门控拒绝/求解失败
# 等状态的唯一可见出口（§5-6 监控）
_STAT_LOG_INTERVAL_S = 60.0


class LplbPlanner:
    """LPLB 状态持有与高频分流。由 eplb_adaptor 持有，经模块级单例访问。"""

    def __init__(self, eplb_config) -> None:
        self.min_tokens: int = eplb_config.lplb_min_tokens
        self.dikin_iters: int = eplb_config.lplb_dikin_iters
        self.tables: dict[int, LayerTables] = {}
        self.device: torch.device | None = None
        # 监控指标（§5-6）：device 张量计数器，读取时才同步
        self.avail_fail_count: torch.Tensor | None = None  # int64 标量
        self.solve_count: torch.Tensor | None = None  # int64 标量
        # debug：逐次调用耗时/正确性日志（含 NPU 同步点，仅验证期使用）
        self.debug: bool = bool(getattr(eplb_config, "lplb_debug", False))
        self._time_sum = {"count": 0.0, "solve": 0.0, "map": 0.0, "total": 0.0}
        self._time_n = 0
        self.gate_reject: dict[str, int] = {}  # 门控拒绝原因 → 次数
        # 表重建 host 开销打点（预解挪 worker 子进程 d19f299bb 的窗口验证读数）
        self._rebuild_host_n = 0
        self._rebuild_host_ms = 0.0
        self._rebuild_host_max = 0.0
        self._rebuild_hit = 0
        # 运行期门控文件（验证专用，免重启 A/B）：LPLB_ASCEND_GATE_FILE=<path> 后，
        # 文件内容为 "0" 时全层回退 log2phy；1s 缓存，缺文件/读失败视为开（生产默认不设）
        self.gate_file: str = os.environ.get("LPLB_ASCEND_GATE_FILE", "")
        self._gate_cache: tuple[float, bool] = (0.0, True)
        # 运行期模式文件（验证专用，三臂 ABA 免重启）：LPLB_ASCEND_MODE_FILE=<path>
        # 内容 "static" = 静态表模式（跳过逐步 solve/AR，用重建时预解的
        # ratio_static），"live"/缺省 = 逐步求解
        self.mode_file: str = os.environ.get("LPLB_ASCEND_MODE_FILE", "")
        self._mode_cache: tuple[float, str] = (0.0, "live")
        # 自适应触发：rank 负载 max/mean 低于阈值时跳过本步 LPLB（均衡批无
        # 收益，省 solve+map）。0=关闭。env 覆盖供验证窗口调参。
        # 判定口径 skew_metric（1118 断环）："static" = 静态绑定负载（f_mat+
        # 入域边原件侧；地板 ~1.19，阈值须 ≥1.3 且受 §35 反馈环困扰）；
        # "slot" = 槽位负载（二实例 0.5/0.5 分摊，与 EPLB 槽位 imbalance 同
        # 目标、与 1.0 对齐；门控行为不改变其放置目标 → 反馈环断开）。
        env_skew = os.environ.get("LPLB_ASCEND_SKEW_THRESHOLD", "")
        if env_skew:
            try:
                self.skew_threshold: float = float(env_skew)
            except ValueError:
                self.skew_threshold = 0.0
        else:
            self.skew_threshold = float(getattr(eplb_config, "lplb_skew_threshold", 0.0))
        env_metric = os.environ.get("LPLB_ASCEND_SKEW_METRIC", "")
        self.skew_metric: str = env_metric or str(
            getattr(eplb_config, "lplb_skew_metric", "static"))
        # 自适应触发跨步判定（gate 在 count 之前）：每层缓存上次判定；
        # 上次判定"均衡"且未到复核间隔 → 连 count 都不跑直接回退静态绑定，
        # 稳态地板 = 每层每 N 步 1 次 count+判定（env 覆盖供验证窗口调参）。
        # N=0 语义（2026-11-21）：不跳过——每层每步都做一次新鲜 count+判定，
        # 判定"均衡"当步仍回退静态绑定，但下一步重新计数（无跨步缓存效应）
        env_recheck = os.environ.get("LPLB_ASCEND_SKEW_RECHECK", "")
        try:
            self.skew_recheck_steps: int = (
                int(env_recheck) if env_recheck
                else int(getattr(eplb_config, "lplb_skew_recheck_steps", 8))
            )
        except (TypeError, ValueError):
            self.skew_recheck_steps = 8
        self._gate_layer_cache: dict[int, tuple[bool, int]] = {}  # layer -> (上次判定, 距判定步数)
        self.count_calls: int = 0  # count 实际执行次数（缓存跳过不计；metrics 暴露）
        self._last_stat_log = 0.0  # 上次汇总日志的 monotonic 时刻
        # 步级流水模式（1118 §28 修复②，env 默认关）：count 写合并 buffer、map 用
        # 上一步 ratio、下一步首层一次合并 AR（26 次 → 1 次）+ 批量判定（26 次
        # host 同步 → 1 次）+ solve 异步入队。仅 need_all_reduce 路径生效；
        # 语义变化 = ratio 滞后一个合格步（热度相关性强，可接受，见 §36 设计）
        self.pipelined: bool = os.environ.get("LPLB_ASCEND_PIPELINED", "0") == "1"
        self._pipe_buf: torch.Tensor | None = None  # [n_layers, max_n_logical] int32
        self._pipe_ar: torch.Tensor | None = None   # 同尺寸 AR 缓冲
        self._pipe_ratio_edges: dict[int, torch.Tensor] = {}  # 上一步 solve 结果
        self._pipe_flags_dev: dict[int, torch.Tensor | None] = {}  # 设备侧判定 flag
        self._pipe_valid: set[int] = set()  # ratio 可用（上一步判定通过）的层
        self._pipe_fresh: set[int] = set()  # 本合格步已写 count 的层
        self._pipe_last_layer: int = -1
        self._pipe_ep_group = None
        # flush 批量预置（1119 v3：堆叠 slot_mat / wk 索引 / ratio 索引），
        # 表重建时置 None 重建
        self._pipe_prep: dict | None = None
        # 批化路径健康位：任一批化算子异常 → 本次起永久回退 v2 逐层（表重建时
        # 重置）。1119 v3 首上卡教训：提取处 reshape 遗漏（1D vs 2D where），
        # CPU UT 无内核不可达该路径 → 除修复外加本保险 + 形状单测
        self._pipe_batch_ok: bool = True
        # v4 持久缓冲（1119 v3 trace 定位：Cast→[~14ms]→Fill 分配停等，慢相位
        # 下阻塞式分配抽干设备队列）。count 的 gather/hist 与 map 段的
        # zeros/full/ones 全部改预分配复用，消除 Fill 类分配位点；随表重建失效
        self._map_bufs: dict[int, dict] = {}
        self._hist_tmp: torch.Tensor | None = None
        # NPU 内核 solve 路径（npu_solve.py 逻辑置换适配器；默认关，验证后开）
        self.use_npu_solve: bool = bool(getattr(eplb_config, "lplb_use_npu_solve", False))
        # solve 内核精化起点（1=每步精化，5=仅末步精化省 ~40% solve 耗时）；
        # 仅当加载的 lplb_npu 扩展 schema 支持该参数时透传（旧 .so 四参兼容）
        self._refine_from: int = min(5, max(1, int(getattr(eplb_config, "lplb_refine_from", 1))))
        self._solve_extra: tuple = ()
        self.npu_views: dict[int, "NpuSolveView"] = {}
        self._wk_buffer: torch.Tensor | None = None  # [max N_LOGICAL] int32，solve 输入复用缓冲（按内核几何取前缀）
        self._ar_buffer: torch.Tensor | None = None  # [n_logical] int32，all_reduce 复用缓冲（省每层 clone 分配；hist 本地值 map/log 仍要用）
        self._npu_avail: torch.Tensor | None = None  # int32 标量，内核原地累计可用组数
        self._npu_solve_calls = 0  # host 侧调用计数（配合 _npu_avail 求失败率）
        self._last_debug: dict = {}  # 逐次调试信息（torch 路径在 _solve 写，内核路径在 _solve_npu 写）
        if self.use_npu_solve and not kernel_available():
            logger.warning("[lplb] lplb_use_npu_solve=true 但 lplb_npu 扩展不可用，回退 torch solve")
            self.use_npu_solve = False
        if self.use_npu_solve:
            try:
                n_args = len(torch.ops.lplb_npu.solve.default._schema.arguments)
            except Exception:  # noqa: BLE001 —— 老扩展无该属性按四参处理
                n_args = 4
            if n_args >= 5:
                self._solve_extra = (self._refine_from,)
            elif self._refine_from != 1:
                logger.warning(
                    "[lplb] lplb_refine_from=%d 需要新版 lplb_npu 扩展（五参 schema），"
                    "当前扩展不支持，按 1（每步精化）运行", self._refine_from,
                )
        # count/map 内核档（§P4）：虚拟部署视图（NpuMapView），依赖 solve 视图的
        # 定向+染色簿记；solve 视图不存在时自动整层回退 torch count/map
        self.use_npu_count_map: bool = bool(
            getattr(eplb_config, "lplb_use_npu_count_map", False)
        ) and self.use_npu_solve
        if getattr(eplb_config, "lplb_use_npu_count_map", False) and not self.use_npu_solve:
            logger.warning(
                "[lplb] lplb_use_npu_count_map 依赖 lplb_use_npu_solve，已禁用 count/map 内核档"
            )
        self.npu_map_views: dict[int, "NpuMapView"] = {}
        self._n_sms: int = 24  # count/map 内核段切分（A3 单 die 24 AI core）
        # 周期汇总日志改由后台线程触发（2026-11-10 trace 归因：原来挂在
        # lplb_redirect 高频路径上，压测首请求时刻 8 个 worker 的节流同时到期，
        # .item() 同步 + 日志写在 profiler with_stack 下每 rank 停 ~1.6s，
        # 再被热度 allGather 放大成全员集合等待）。后台线程独立睡眠/触发，
        # forward 关键路径不再承担任何 stats 开销。
        self._stats_thread = threading.Thread(
            target=self._stats_logger_loop, name="lplb-stats-logger", daemon=True
        )
        self._stats_thread.start()

    @property
    def out_of_scope_experts(self) -> int:
        return sum(t.n_out_of_scope for t in self.tables.values())

    def maybe_log_stats(self) -> None:
        """周期性汇总运行状态（节流 _STAT_LOG_INTERVAL_S）。

        仅保留给低频外部调用；高频路径（lplb_redirect）不调用——周期触发
        在后台线程 _stats_logger_loop 中，避免 .item() 同步与日志写落在
        forward 关键路径上（2026-11-10 trace 归因：单点可停 ~1.6s/rank）。
        """
        now = time.monotonic()
        if now - self._last_stat_log < _STAT_LOG_INTERVAL_S:
            return
        self._last_stat_log = now
        self._log_stats_once()

    def _stats_logger_loop(self) -> None:
        """后台慢循环：1s 刷门控文件缓存 + 到点写汇总日志。

        门控文件的磁盘读全部收在本线程（每秒一次）——2026-11-10 trace 归因：
        门控文件在 NFS 上时，高负载下单次 open 可阻塞秒级，绝不允许落在
        forward 高频路径上。stats 的设备同步/日志写同理只阻塞本线程；
        门控关闭时跳过设备读数（无 LPLB 活动，计数器无意义）。
        """
        next_stat = time.monotonic() + _STAT_LOG_INTERVAL_S
        while True:
            time.sleep(1.0)
            try:
                self._poll_gate_file()
                self._poll_mode_file()
                now = time.monotonic()
                if now < next_stat:
                    continue
                next_stat = now + _STAT_LOG_INTERVAL_S
                self._last_stat_log = now
                if not self._gate_open():
                    continue
                self._log_stats_once()
            except Exception:
                # stats/门控轮询是观测旁路，任何异常都不能影响服务
                logger.warning("[lplb] stats logger iteration failed", exc_info=True)

    def _poll_gate_file(self) -> None:
        """读门控文件并刷新内存缓存（仅后台线程调用）。"""
        if not self.gate_file:
            return
        try:
            with open(self.gate_file) as f:
                state = f.read().strip() != "0"
        except Exception:
            state = True  # 缺文件/读失败视为开（与初始化默认一致）
        self._gate_cache = (time.monotonic(), state)

    def _poll_mode_file(self) -> None:
        """读模式文件并刷新内存缓存（仅后台线程调用；与门控文件同容错语义）。"""
        if not self.mode_file:
            return
        try:
            with open(self.mode_file) as f:
                mode = f.read().strip()
        except Exception:
            mode = "live"  # 缺文件/读失败按逐步求解
        self._mode_cache = (time.monotonic(), mode if mode in ("live", "static") else "live")

    def _static_active(self) -> bool:
        """静态表模式是否生效（读内存缓存，高频路径零文件 IO）。"""
        return bool(self.mode_file) and self._mode_cache[1] == "static"

    def _log_stats_once(self) -> None:
        """读计数器并写一行汇总日志。覆盖：门控拒绝原因分布（LPLB 为何不触发）、
        求解次数、avail 失败率、出域专家总数。device 计数器仅此处 .item() 同步。"""
        if self.solve_count is None:
            return
        solve = int(self.solve_count.item())
        avail_fail = int(self.avail_fail_count.item())
        kernel_info = ""
        if self._npu_avail is not None:
            kernel_fail = self._npu_solve_calls - int(self._npu_avail.item())
            kernel_info = (
                f" kernel_solve={self._npu_solve_calls} kernel_avail_fail={kernel_fail}"
            )
        logger.info(
            "[lplb] stats: solve=%d avail_fail=%d(%.3f%%) out_of_scope=%d gate_reject=%s%s",
            solve,
            avail_fail,
            avail_fail / solve * 100 if solve else 0.0,
            self.out_of_scope_experts,
            self.gate_reject,
            kernel_info,
        )

    def metrics(self) -> dict[str, float]:
        """读取监控指标（含 host 同步，仅供打点/日志低频调用）。"""
        n = max(self._time_n, 1)
        return {
            "solve_count": int(self.solve_count.item()) if self.solve_count is not None else 0,
            "avail_fail_count": int(self.avail_fail_count.item()) if self.avail_fail_count is not None else 0,
            "out_of_scope_experts": self.out_of_scope_experts,
            "gate_reject": dict(self.gate_reject),
            "count_calls": self.count_calls,
            "avg_count_ms": self._time_sum["count"] / n,
            "avg_solve_ms": self._time_sum["solve"] / n,
            "avg_map_ms": self._time_sum["map"] / n,
            "avg_total_ms": self._time_sum["total"] / n,
            "timed_calls": self._time_n,
        }

    # ---------------- 低频：表构建 ----------------

    def build_all_layers(self, moe_layers: list) -> None:
        """init 时从各层初始放置表构建全部边缘表并下发 device。"""
        first = moe_layers[0]
        self.device = first.log2phy.device
        self.solve_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.avail_fail_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self._ar_buffer = torch.zeros(
            first.log2phy.numel(), dtype=torch.int32, device=self.device
        )
        if self.use_npu_solve:
            self._wk_buffer = torch.zeros(
                max(g["n_logical"] for g in _KERNEL_GEOMETRY.values()),
                dtype=torch.int32, device=self.device,
            )
            self._npu_avail = torch.zeros(1, dtype=torch.int32, device=self.device)
        n_inactive = 0
        for layer_id, layer in enumerate(moe_layers):
            global_map = getattr(layer, "global_expert_map", None)
            if global_map is None:
                logger.warning("[lplb] layer %s has no global_expert_map, LPLB inactive", layer_id)
                n_inactive += 1
                continue
            self.update_layer_tables(layer_id, global_map, layer.get_log2phy_map())
        logger.info(
            "[lplb] planner built: %s active / %s total layers, out_of_scope_experts=%s",
            len(self.tables) - n_inactive,
            len(moe_layers),
            self.out_of_scope_experts,
        )

    def update_layer_tables(
        self,
        layer_id: int,
        global_expert_map: torch.Tensor,
        log2phy: torch.Tensor | None = None,
        heat: torch.Tensor | None = None,
        presolved: dict | None = None,
    ) -> None:
        """放置刷新时重建单层边缘表（host 侧构建后下发，分钟级事件）。

        log2phy 缺省时从层模块取当前值（与下发链路同源，保证一致）。
        heat：EPLB 重放置时的逐逻辑专家热度（全 rank 一致），作为合法边
        子集抽取的权重——放置不可定向时按它贪心丢冷边（死副本语义），
        保证任意 EPLB 放置下内核视图可用，无需引导放置表。
        presolved：worker 子进程预解成品（presolve_layer 产物，含 CPU
        LayerTables 与丢边计数）。有效时跳过本进程的 reduce/build/静态
        预解（CPU LP ~10ms/层，2026-11-16 定位的主进程表重建停顿主因）；
        None/无效则回退原有全量路径。
        """
        _t_rebuild_start = time.perf_counter()
        tables: "LayerTables" | None = None
        if (
            isinstance(presolved, dict)
            and isinstance(presolved.get("tables"), LayerTables)
        ):
            pt = presolved["tables"]
            # 结构一致性守卫：预解所用放置与本次下发不一致（IPC 错位等）
            # 则弃用，回退全量路径
            if (
                pt.ep_size == global_expert_map.shape[0]
                and pt.n_logical == global_expert_map.shape[1]
            ):
                tables = pt
                n_dropped = int(presolved.get("n_dropped", 0))
                n_total = int(presolved.get("n_total", 0))
                if n_dropped:
                    logger.info(
                        "[lplb] layer=%s 放置不可定向 → 边子集抽取：丢 %d/%d 条边"
                        "（死副本，流量走静态绑定；worker 预解）",
                        layer_id, n_dropped, n_total,
                    )
        if tables is None:
            reduced_map, n_dropped, n_total = (
                reduce_to_mappable(global_expert_map, log2phy, heat) if log2phy is not None
                else (global_expert_map, 0, 0)
            )
            if n_dropped:
                logger.info(
                    "[lplb] layer=%s 放置不可定向 → 边子集抽取：丢 %d/%d 条边"
                    "（死副本，流量走静态绑定）",
                    layer_id, n_dropped, n_total,
                )
                global_expert_map = reduced_map
            tables = build_layer_tables(global_expert_map, log2phy)
            # 静态表预解：周期热度在该放置下的最优分流比例（分钟级事件，CPU 求解
            # ~10ms/层）。LPLB_ASCEND_MODE_FILE=static 时 redirect 直接复用，跳过
            # 逐步 solve 与热度 AR（三臂 ABA 的"静态表"臂）。
            if heat is not None and tables.n_edges > 0:
                try:
                    ratio_static, avail, _ = self._solve_lp(
                        tables, heat.detach().cpu().float(), self.dikin_iters
                    )
                    tables.ratio_static = ratio_static if bool(avail.item()) else None
                except Exception as e:  # noqa: BLE001 —— 预解失败仅失去静态臂，不影响在线路径
                    logger.warning("[lplb] 主进程静态预解失败（ratio_static=None）: %s", e)
                    tables.ratio_static = None
        if tables.n_edges == 0:
            # 无入域边：该层退化为纯静态绑定
            self.tables.pop(layer_id, None)
            self.npu_views.pop(layer_id, None)
            self.npu_map_views.pop(layer_id, None)
            logger.info(
                "[lplb] layer=%s tables rebuilt: edges=0 out_of_scope=%d → 退化为静态绑定",
                layer_id, tables.n_out_of_scope,
            )
            return
        # 表重建 host 开销打点（每 MoE 层数一次聚合）：预解注入命中数与
        # 主进程停顿——2026-11-16 窗口验证预解挪 worker 子进程（d19f299bb）
        # 的主读数，注入路径预期 <1ms/层（全量路径 ~20ms/层）
        self._rebuild_host_n += 1
        _layer_ms = (time.perf_counter() - _t_rebuild_start) * 1000.0
        self._rebuild_host_ms += _layer_ms
        self._rebuild_host_max = max(self._rebuild_host_max, _layer_ms)
        self._rebuild_hit += 1 if presolved is not None and tables is presolved.get("tables") else 0
        if self._rebuild_host_n >= _REBUILD_LOG_EVERY:
            logger.info(
                "[lplb] rebuild host cost: %d layers, presolve_hit=%d, "
                "avg %.2fms/layer (max %.2fms)",
                self._rebuild_host_n, self._rebuild_hit,
                self._rebuild_host_ms / self._rebuild_host_n,
                self._rebuild_host_max,
            )
            self._rebuild_host_n = 0
            self._rebuild_hit = 0
            self._rebuild_host_ms = 0.0
            self._rebuild_host_max = 0.0
        view = build_npu_view(tables) if self.use_npu_solve else None
        map_view = (
            build_map_view(tables, view)
            if (self.use_npu_count_map and view is not None)
            else None
        )
        if self.device is not None:
            tables = tables.to_device(self.device)
            if view is not None:
                view = view.to_device(self.device)
            if map_view is not None:
                map_view = map_view.to_device(self.device)
        self.tables[layer_id] = tables
        # 放置已变 → 静态绑定口径负载随之变化，该层自适应触发判定失效；
        # 步级流水的上一步 ratio 也随旧表作废（防新放置配旧比例）
        self._gate_layer_cache.pop(layer_id, None)
        self._pipe_valid.discard(layer_id)
        self._pipe_ratio_edges.pop(layer_id, None)
        self._pipe_prep = None  # 视图/表已变，flush 批量预置整体重建
        self._pipe_batch_ok = True  # 新放置给批化路径一次新机会（失败即回退 v2）
        self._map_bufs.pop(layer_id, None)  # v4：边数/形状随新表变，持久缓冲重建
        if view is not None:
            self.npu_views[layer_id] = view
        else:
            self.npu_views.pop(layer_id, None)
        if map_view is not None:
            self.npu_map_views[layer_id] = map_view
        else:
            self.npu_map_views.pop(layer_id, None)
        logger.info(
            "[lplb] layer=%s tables rebuilt: edges=%d out_of_scope=%d npu_solve=%s npu_map=%s",
            layer_id, tables.n_edges, tables.n_out_of_scope,
            "on" if view is not None else "off",
            "on" if map_view is not None else "off",
        )

    def _skew_ok(self, t: LayerTables, w: torch.Tensor) -> bool:
        """自适应触发判定：rank 负载 max/mean ≥ 阈值才值得分流。

        口径由 skew_metric 决定（1118 断环）：
        - "static"：静态绑定负载 = 固定专家（f_mat@w）+ 入域边原件侧（静态绑定
          全走原件）。地板 ~1.19（§33），且门控关闭经 EPLB 热度反馈推高自身（§35）。
        - "slot"：槽位负载 = slot_mat@w（二实例 0.5/0.5、出域 1/n），与 EPLB
          槽位 imbalance 同目标、与 1.0 对齐；门控关闭不改变其放置目标 → 断环。

        **必须是 (t, w) 的纯函数**（1117 q3_skew15 事故）：redirect 决策是全局
        路由决定，8 个 rank 必须逐位一致——本函数曾被 50ms 墙钟 TTL 缓存且跨层
        共享，各 rank 时钟相位差使判定分歧 → 有的 rank 跳过 count 的 all_reduce
        而其他 rank 照进 → HCCL 集合通信不齐挂死（vector core timeout 击杀）。
        任何缓存/共享语义（按步、按层）都只能建在跨 rank 确定性键上；
        .item() 同步成本已由 ①− 跨步缓存摊薄到新鲜复核步，无需再省。
        """
        try:
            skew = self._skew_value(t, w)
            return bool((skew >= self.skew_threshold).item())
        except Exception:  # noqa: BLE001 —— 门控失败按触发处理（保守）
            return True

    def _skew_value(self, t: LayerTables, w: torch.Tensor) -> torch.Tensor:
        """_skew_ok 的设备侧数值（0 维 tensor，不做 host 同步）——
        供步级流水模式批量判定：逐层算完后一次 .tolist() 拉回，26 次同步 → 1 次。"""
        w = w.float()
        if self.skew_metric == "slot":
            loads = t.slot_mat @ w
        else:
            loads = t.f_mat @ w
            loads.index_add_(0, t.w_rows[: t.n_edges].long(), w[t.edge_expert])
        return loads.max() / loads.mean().clamp(min=1.0)

    def _gate_open(self) -> bool:
        """运行期门控：只读内存缓存，返回后台线程最近一次刷新的结果。

        forward 高频路径绝不做文件 IO（2026-11-10 trace 归因：NFS 上门控
        文件读取在高负载时可阻塞秒级，曾落在 moe_forward 关键路径上）。
        缓存由 _stats_logger_loop 每秒刷新，翻转延迟 ≤~1s（与原语义一致）。
        """
        if not self.gate_file:
            return True
        return self._gate_cache[1]

    # ---------------- 高频：redirect ----------------

    def redirect(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
        need_all_reduce: bool,
        ep_group,
    ) -> torch.Tensor | None:
        """count → solve → map，返回物理 id；不可用时返回 None（回退 log2phy）。

        输入为逻辑 id [T, K]（router 直出，无 padding、无共享专家）。
        """
        tables = self.tables.get(layer_id)
        if tables is None:
            return None
        flat = topk_ids.reshape(-1).to(torch.int64)
        if flat.numel() == 0:
            return None

        # ① count（§4.1）：本路径 topk_ids 无 -1 padding，直接直方图。
        # MC2/AlltoAll 下 LP 需全局负载（all_reduce），map 用本地计数（与原版语义一致）；
        # AllGather 下本地直方图即全局直方图，零通信。
        # count/map 内核档（§P4）：count_idx 直方图 + map_idx 分流（虚拟部署视图），
        # all_reduce 仍外置 HCCL；视图缺失/内核异常时整层回退 torch count/map。
        t0 = self._tick()
        view = self.npu_views.get(layer_id)
        map_view = self.npu_map_views.get(layer_id) if self.use_npu_count_map else None
        # 静态表模式：分流比例来自重建时预解的 ratio_static（周期热度），
        # map 只需本地计数——跳过热度 AR（静态比例与逐步热度无关）
        use_static = self._static_active() and tables.ratio_static is not None
        # ①− 自适应触发跨步判定（gate 在 count 之前）：上次判定"均衡"且未到
        # 复核间隔的层，连 count 都不跑，整层直接回退静态绑定——稳态下
        # count/AR/launch 节奏税每层每 N 步只付 1 次（1117 trace：+3.1ms/步
        # 空隙税与 count 全局化 AR 均由"无失衡也照付全价"引起）。
        # N=0 时本路径永不命中：每层每步新鲜判定，"均衡"回退只作用于当步
        if self.skew_threshold > 0 and not use_static:
            cached = self._gate_layer_cache.get(layer_id)
            if cached is not None and not cached[0] and cached[1] < self.skew_recheck_steps:
                self._gate_layer_cache[layer_id] = (cached[0], cached[1] + 1)
                self.gate_reject["skew_below_cached"] = (
                    self.gate_reject.get("skew_below_cached", 0) + 1
                )
                return None
        # 步级流水（§28 修复②）：MC2/AllToAll 路径改走合并 AR + 上一步 ratio
        if self.pipelined and not use_static and need_all_reduce:
            return self._redirect_pipelined(
                layer_id, topk_ids, flat, tables, ep_group, view, map_view)
        fake_flat: torch.Tensor | None = None
        matrix: torch.Tensor | None = None
        if map_view is not None:
            try:
                fake_flat = map_view.log2fake[flat]
                total_256, matrix = torch.ops.lplb_npu.count_idx(
                    fake_flat, self._n_sms, 256  # block_dim：分段并行参数，非 N_LOGICAL
                )
                # 内核计数在假逻辑空间；翻译回真实逻辑空间（gather 即反置换）
                hist = total_256[map_view.log2fake].to(torch.int32)
            except Exception:
                self.gate_reject["npu_count_error"] = self.gate_reject.get("npu_count_error", 0) + 1
                map_view, fake_flat, matrix = None, None, None
        if map_view is None:
            hist = torch.bincount(flat, minlength=tables.n_logical).to(torch.int32)
        self.count_calls += 1
        w_hist = hist
        if need_all_reduce and not use_static:
            w_hist = self._ar_buffer[: hist.numel()].copy_(hist)
            # ep_group 是 vllm GroupCoordinator(Patch)，torch.distributed 只接受
            # 底层已注册的 ProcessGroup（device_group，HCCL）
            pg = getattr(ep_group, "device_group", ep_group)
            dist.all_reduce(w_hist, group=pg)
        t1 = self._tick()

        # ①½ 自适应触发（新鲜判定 + 缓存回填）：静态绑定口径的 rank 负载
        # max/mean 低于阈值 = 本批已均衡，LPLB 无收益，整层回退静态绑定。
        # live 模式判定结果写入跨步缓存（驱动下个 N 步的 ①− 快速路径）。
        # 判定为每层纯函数（_skew_ok 无任何 rank 本地状态）——跨 rank
        # 逐位一致是集合通信正确性的硬前提，不允许墙钟/相位类输入
        if self.skew_threshold > 0:
            ok = self._skew_ok(tables, w_hist)
            if not use_static:
                self._gate_layer_cache[layer_id] = (ok, 0)
            if not ok:
                self.gate_reject["skew_below"] = self.gate_reject.get("skew_below", 0) + 1
                return None

        # ② solve（§4.2）：LP 输出每条边流向原件的比例
        # 静态表模式直接取预解比例；逐步模式走 NPU 内核（视图可映射时），
        # 契约拒绝等异常落 torch 兜底
        if use_static:
            ratio_edges = tables.ratio_static
        elif view is not None:
            try:
                ratio_edges = self._solve_npu(view, w_hist)
            except Exception:
                self.gate_reject["npu_solve_error"] = self.gate_reject.get("npu_solve_error", 0) + 1
                ratio_edges = self._solve(tables, w_hist.float())
        else:
            ratio_edges = self._solve(tables, w_hist.float())
        ratio = torch.zeros(tables.n_logical, dtype=torch.float32, device=flat.device)
        ratio[tables.edge_expert] = ratio_edges
        t2 = self._tick()

        # ③ map（§4.3）：精确整数分流，确定性打散（提取为 _map_stage 新老路径共用）
        out = self._map_stage(
            layer_id, tables, flat, hist, ratio_edges, view, map_view, fake_flat, matrix)
        t3 = self._tick()

        if self.debug:
            self._log_call(layer_id, topk_ids, tables, ratio, hist, out, t0, t1, t2, t3)
        return out.reshape(topk_ids.shape).to(topk_ids.dtype)

    # ---------------- 步级流水（§28 修复②，LPLB_ASCEND_PIPELINED=1） ----------------

    def _ensure_pipe_buffers(self, device: torch.device) -> None:
        """合并 count buffer / AR buffer 懒分配（首次流水调用时）。"""
        if self._pipe_buf is not None:
            return
        n_layers = max(self.tables) + 1
        max_log = max(t.n_logical for t in self.tables.values())
        self._pipe_buf = torch.zeros(n_layers, max_log, dtype=torch.int32, device=device)
        self._pipe_ar = torch.zeros_like(self._pipe_buf)

    def _pipe_build_prep(self, device: torch.device) -> dict | None:
        """v3 flush 批量预置（表重建后首次 flush 重建，分钟级频率）：

        - slot_stack：全部层 slot_mat 堆叠 [L, P, N]，slot 度量的批判定用；
          层间形状不齐或缺席 → 整段缺省，回退逐层 _skew_value。
        - wk/probs/src/scale/flat/ridx/flipb：视图层 solve 输入填充与输出提取
          的堆叠索引；无内核视图（_wk_buffer 未分配）→ 缺省，回退逐层 _solve_npu。
        padding 全部落 0 / 指向尾列垃圾位（内核只读 [:n_log] 前缀），
        多次写同址值恒 0，无写序歧义。"""
        prep: dict = {}
        layers = sorted(self.tables)
        if self.skew_metric == "slot" and layers:
            mats = [self.tables[L].slot_mat for L in layers]
            if all(m.shape == mats[0].shape for m in mats):
                prep["slot_stack"] = torch.stack([m.float() for m in mats])
                prep["flag_pos"] = {L: i for i, L in enumerate(layers)}
        vlayers = [L for L in layers if L in self.npu_views]
        if vlayers and self._wk_buffer is not None:
            try:
                views = [self.npu_views[L] for L in vlayers]
                m_max = max(v.wk_idx.numel() for v in views)
                e_max = max(v.ratio_idx.numel() for v in views)
                n_log = max(_KERNEL_GEOMETRY[v.r2o.shape[0]]["n_logical"] for v in views)
                probs_row = max(v.r2o.numel() for v in views)  # G*dup
                wk_row = n_log + 1  # 尾列垃圾位
                n = len(vlayers)
                prep["solve_rows"] = torch.tensor(vlayers, dtype=torch.int64, device=device)
                prep["src"] = torch.zeros(n, m_max, dtype=torch.int64, device=device)
                prep["scale"] = torch.zeros(n, m_max, dtype=torch.float32, device=device)
                prep["flat"] = torch.full((n, m_max), wk_row - 1, dtype=torch.int64, device=device)
                prep["ridx"] = torch.zeros(n, e_max, dtype=torch.int64, device=device)
                prep["flipb"] = torch.zeros(n, e_max, dtype=torch.bool, device=device)
                prep["wk"] = torch.zeros(n, wk_row, dtype=torch.int32, device=device)
                prep["probs"] = torch.zeros(n, probs_row, dtype=torch.float32, device=device)
                for i, v in enumerate(views):
                    m, e = v.wk_idx.numel(), v.ratio_idx.numel()
                    prep["src"][i, :m] = v.wk_src
                    prep["scale"][i, :m] = v.wk_scale
                    prep["flat"][i, :m] = v.wk_idx + i * wk_row
                    prep["ridx"][i, :e] = v.ratio_idx + i * probs_row
                    prep["flipb"][i, :e] = v.flip
                prep["solve_pos"] = {L: i for i, L in enumerate(vlayers)}
            except Exception:
                for k in ("solve_rows", "src", "scale", "flat", "ridx", "flipb",
                          "wk", "probs", "solve_pos"):
                    prep.pop(k, None)
        return prep or None

    @staticmethod
    def _pipe_batch_fill_wk(wf: torch.Tensor, prep: dict) -> None:
        """wf（AR 结果 float 化）→ 堆叠 wk 行：gather×mul×to + 平铺索引写。
        padding 项 scale=0 → 写垃圾列 0，内核只读各行 [:n_log] 前缀。"""
        prep["wk"].zero_()
        vals = (wf.index_select(0, prep["solve_rows"]).gather(1, prep["src"])
                * prep["scale"]).to(torch.int32)
        prep["wk"].view(-1)[prep["flat"].view(-1)] = vals.view(-1)

    @staticmethod
    def _pipe_batch_extract(prep: dict) -> torch.Tensor:
        """probs 堆叠缓冲 → 逐层原件比例 [n, e_max]（gather + where 各一次）。

        注意 p 必须先 view_as(flipb) 回二维再 where（1119 v3 首上卡事故：
        1D [n*e] 对 2D [n,e] 广播失败，CPU UT 无内核未覆盖此路径）。"""
        p = prep["probs"].view(-1)[prep["ridx"].view(-1)].view_as(prep["flipb"])
        return torch.where(prep["flipb"], 1.0 - p, p)

    def _pipe_flush(self) -> None:
        """处理挂起 buffer：1 次合并 AR → 设备侧判定 → 全量 solve，零 host 同步。

        1118 v2（F 窗 trace 定位）：v1 的 tolist 同步在步首造成 1-2ms host 阻塞，
        各 rank 时长不一 → 步首失步脉冲 → 模型自身 1155 次 AR 的 p50 从 390µs
        涨到 996µs（+700ms/窗，摊入 TTFT 即 +4.4% 残留）。v2 去同步化：
        - 判定 flag 留设备侧（skew >= threshold 的 0 维 bool tensor）；
        - solve 对全部到期层无条件入队（~3 层 × 114µs，浪费可忽略）；
        - map 消费时设备侧选择 ratio = where(flag, solved, 1.0)
          （flag 假 = 全走原件 = 静态绑定语义）；
        - host 的 G-skip/激活位从上一次 flush 的旧 flag 读（旧张量早已算完，
          读取零等待）——跳过决策滞后两步（与既有一步滞后同类）。
        层集合跨 rank 一致（①− 状态 rank 一致），AR 参与逐 bit 对齐。

        1119 v3（F3r1 trace 定位）：v2 零同步，但步尾仍是 26 层 × ~13 次 host
        dispatch（判定 5 + wk 填充 5 + 内核 1 + 提取 3）。正常 host 相位被
        enqueue 预跑余量吸收；慢 host 相位下余量耗尽 → 步尾 5-20ms 设备空隙
        + 逐层 1-2ms 微隙（r1 live 空闲 +432ms 的两族成分）。v3 批化：判定 /
        solve 预备 / 比例提取跨层堆叠成单次 dispatch（内核调用受 numel=256
        契约限制仍逐层），~340 → ~60 次/步。几何不齐 / debug / 异常自动回退
        v2 逐层路径；批判定与逐层判定同为 (tables, w) 的确定性函数，跨 rank
        逐位一致性不变。
        """
        # 先收割上一轮的设备 flag（零等待）→ 更新 host 侧状态
        self._pipe_harvest_flags()
        if not self._pipe_fresh:
            return
        layers = sorted(self._pipe_fresh)
        self._pipe_fresh = set()
        w = self._pipe_ar.view(-1).copy_(self._pipe_buf.view(-1))
        pg = None
        if self._pipe_ep_group is not None:
            pg = getattr(self._pipe_ep_group, "device_group", self._pipe_ep_group)
        if pg is not None:
            dist.all_reduce(w, group=pg)
        w2d = w.view_as(self._pipe_buf)
        if self._pipe_prep is None:
            self._pipe_prep = self._pipe_build_prep(w2d.device)
        prep = self._pipe_prep or {}
        wf = w2d.float()

        # 批量判定（slot 度量）：堆叠 slot_mat 一次 bmm 出全部层 flag
        flags_b = None
        if self._pipe_batch_ok and "slot_stack" in prep and self.skew_threshold > 0:
            try:
                loads = torch.bmm(prep["slot_stack"], wf.unsqueeze(2)).squeeze(2)
                flags_b = (loads.max(dim=1).values
                           / loads.mean(dim=1).clamp(min=1.0)) >= self.skew_threshold
            except Exception:
                self._pipe_batch_ok = False
                self.gate_reject["npu_batch_error"] = self.gate_reject.get("npu_batch_error", 0) + 1

        # 批量 wk 填充（失败 → 本表周期内永久回退 v2，本轮逐层 _solve_npu）
        wk2d = prep.get("wk") if self._pipe_batch_ok else None
        if wk2d is not None:
            try:
                self._pipe_batch_fill_wk(wf, prep)
            except Exception:
                self._pipe_batch_ok = False
                self.gate_reject["npu_batch_error"] = self.gate_reject.get("npu_batch_error", 0) + 1
                wk2d = None

        # solve：内核逐层（numel=256 契约），wk 已批量就位；异常层就地回退 v2 路径
        sp = prep.get("solve_pos", {})
        fallback_done: set[int] = set()
        for L in layers:
            t = self.tables[L]
            # 判定 flag：设备侧 0 维 bool（threshold=0 时恒真，与老路径一致）
            if self.skew_threshold > 0:
                if flags_b is not None:
                    flag = flags_b[prep["flag_pos"][L]]
                else:
                    flag = self._skew_value(t, w2d[L, : t.n_logical]) >= self.skew_threshold
            else:
                flag = None
            view = self.npu_views.get(L)
            batched = view is not None and wk2d is not None and not self.debug and L in sp
            if batched:
                try:
                    g = view.r2o.shape[0]
                    n_log = _KERNEL_GEOMETRY[g]["n_logical"]
                    probs, _ = torch.ops.lplb_npu.solve(
                        wk2d[sp[L], :n_log].view(1, g, n_log // g),
                        view.r2o, view.phy2log, self._npu_avail, *self._solve_extra)
                    prep["probs"][sp[L], : probs.numel()].copy_(probs.reshape(-1))
                    self._npu_solve_calls += 1
                except Exception:
                    self.gate_reject["npu_solve_error"] = self.gate_reject.get("npu_solve_error", 0) + 1
                    self._pipe_batch_ok = False  # 布局/契约类错误会逐次复现 → 回退
                    batched = False
            if not batched:
                try:
                    if view is not None:
                        ratio_edges = self._solve_npu(view, w2d[L, : t.n_logical])
                    else:
                        ratio_edges = self._solve(t, wf[L, : t.n_logical])
                except Exception:
                    self.gate_reject["npu_solve_error"] = self.gate_reject.get("npu_solve_error", 0) + 1
                    ratio_edges = self._solve(t, wf[L, : t.n_logical])
                fallback_done.add(L)
                self._pipe_ratio_edges[L] = ratio_edges
            self._pipe_flags_dev[L] = flag
            self._pipe_valid.add(L)

        # 批量比例提取（view 层一次 gather + where；失败 → 就地逐层 _solve_npu
        # 重算并永久回退，绝不带着未定义 ratio 往下走）
        r_all = None
        if wk2d is not None:
            try:
                r_all = self._pipe_batch_extract(prep)
            except Exception:
                self._pipe_batch_ok = False
                self.gate_reject["npu_batch_error"] = self.gate_reject.get("npu_batch_error", 0) + 1
        if r_all is not None:
            for L in layers:
                if L in fallback_done or L not in sp:
                    continue
                self._pipe_ratio_edges[L] = r_all[sp[L], : self.tables[L].n_edges]
        else:
            for L in layers:
                if L in fallback_done or L not in sp:
                    continue
                t = self.tables[L]
                try:
                    self._pipe_ratio_edges[L] = self._solve_npu(
                        self.npu_views[L], w2d[L, : t.n_logical])
                except Exception:
                    self._pipe_ratio_edges[L] = self._solve(t, wf[L, : t.n_logical])

        # 整缓冲单次清零（未参与层行本为 0，全量清等价；26 次 → 1 次）
        self._pipe_buf.zero_()

    def _pipe_harvest_flags(self) -> None:
        """读取上一轮 flush 的设备 flag（值早已算完，tolist 即回）→ 更新
        G-skip 缓存 / 观测计数 / 本层激活位。跨 rank 逐位一致（flag 是
        AR 后数据的确定函数）。"""
        if not self._pipe_flags_dev:
            return
        for L, flag in list(self._pipe_flags_dev.items()):
            if flag is None:  # threshold=0：无判定，视作通过
                ok = True
            else:
                ok = bool(flag.item())
                self.gate_reject.setdefault("skew_below" if not ok else "skew_pass", 0)
                self.gate_reject["skew_below" if not ok else "skew_pass"] = (
                    self.gate_reject["skew_below" if not ok else "skew_pass"] + 1)
            self._gate_layer_cache[L] = (ok, 0)
            if not ok:
                self._pipe_valid.discard(L)
        self._pipe_flags_dev = {}

    def _redirect_pipelined(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
        flat: torch.Tensor,
        tables: LayerTables,
        ep_group,
        view,
        map_view,
    ) -> torch.Tensor | None:
        """步级流水路径：本层 count 写合并 buffer，map 用上一步 ratio。

        步边界检测 = 层号回卷（递增序列出现 ≤ 即新步）。稀疏参与下边界可能
        滞后 1-2 个合格步（层号未回卷时 buffer 跨步累积"各层最新计数"），
        该混合语义跨 rank 一致、无集合通信风险，热工上可接受（v1 已知近似）。
        ratio 滞后一个合格步：分流比例来自上一批的热度（相关性强）。
        """
        if layer_id <= self._pipe_last_layer:
            self._pipe_flush()
        self._pipe_last_layer = layer_id
        self._pipe_ep_group = ep_group
        self._ensure_pipe_buffers(flat.device)

        # count（同老路径：内核档含假逻辑空间翻译）
        fake_flat: torch.Tensor | None = None
        matrix: torch.Tensor | None = None
        if map_view is not None:
            try:
                fake_flat = map_view.log2fake[flat]
                total_256, matrix = torch.ops.lplb_npu.count_idx(
                    fake_flat, self._n_sms, 256)
                # v4：持久 hist 缓冲（gather out= 直写，消掉 gather+to 两次分配；
                # dtype 随内核输出定，copy_ 进 int32 buffer 时自动转换）
                n_log = tables.n_logical
                if (self._hist_tmp is None or self._hist_tmp.numel() < n_log
                        or self._hist_tmp.dtype != total_256.dtype
                        or self._hist_tmp.device != total_256.device):
                    self._hist_tmp = torch.zeros(
                        max(256, n_log), dtype=total_256.dtype, device=total_256.device)
                hist = self._hist_tmp[:n_log]
                torch.gather(total_256, 0, map_view.log2fake, out=hist)
            except Exception:
                self.gate_reject["npu_count_error"] = self.gate_reject.get("npu_count_error", 0) + 1
                map_view, fake_flat, matrix = None, None, None
        if map_view is None:
            hist = torch.bincount(flat, minlength=tables.n_logical).to(torch.int32)
        self._pipe_buf[layer_id, : tables.n_logical].copy_(hist)
        self._pipe_fresh.add(layer_id)
        self.count_calls += 1

        # map：ratio 在（host 侧滞后有效性）→ 分流；设备 flag 假则 ratio=1
        #（全走原件 = 静态绑定语义）——选择在设备侧完成，无 host 同步
        if layer_id not in self._pipe_valid:
            return None
        ratio_edges = self._pipe_ratio_edges[layer_id]
        flag = self._pipe_flags_dev.get(layer_id)
        if flag is not None:
            # v4：持久 ones（ones_like 分配+Fill 是实测停等位点之一）
            bufs = self._ensure_map_bufs(layer_id, tables, ratio_edges.device)
            ratio_edges = torch.where(
                flag, ratio_edges, bufs["ones"][: ratio_edges.numel()])
        out = self._map_stage(
            layer_id, tables, flat, hist, ratio_edges, view, map_view, fake_flat, matrix)
        return out.reshape(topk_ids.shape).to(topk_ids.dtype)

    def _ensure_map_bufs(self, layer_id: int, tables: "LayerTables", device) -> dict:
        """v4 持久 map 缓冲（ratio/ow/ones）：形状随表重建变，惰性重建。
        消除 map 段 zeros/full/ones_like 的分配+Fill 位点（慢相位分配停等）。"""
        bufs = self._map_bufs.get(layer_id)
        if (bufs is None
                or bufs["ratio"].numel() != tables.n_logical
                or bufs["ow"].numel() != tables.ep_size * 2
                or bufs["ones"].numel() < max(tables.n_edges, 1)
                or bufs["ratio"].device != device):
            bufs = {
                "ratio": torch.zeros(tables.n_logical, dtype=torch.float32, device=device),
                "ow": torch.full(
                    (tables.ep_size * 2,), FALLBACK_RATIO, dtype=torch.float32, device=device),
                "ones": torch.ones(max(tables.n_edges, 1), dtype=torch.float32, device=device),
            }
            self._map_bufs[layer_id] = bufs
        return bufs

    def _map_stage(
        self,
        layer_id: int,
        tables: LayerTables,
        flat: torch.Tensor,
        hist: torch.Tensor,
        ratio_edges: torch.Tensor,
        view,
        map_view,
        fake_flat: torch.Tensor | None,
        matrix: torch.Tensor | None,
    ) -> torch.Tensor:
        """③ map（§4.3）：精确整数分流，确定性打散（新老路径共用）。

        内核档：o_weight 用视图空间比例（flip 前的内核直出语义）；
        内核打散 (cnt*499+41)%total 在 499|n_e 时退化为 499 量子化（§2.5
        原实现缺陷，内核忠实继承），debug 自检容差随之放宽。
        """
        # v4：持久缓冲复用（zero_/fill_ 有清零内核但无分配——分配才是停等源）
        bufs = self._ensure_map_bufs(layer_id, tables, flat.device)
        ratio = bufs["ratio"]
        ratio.zero_()
        ratio[tables.edge_expert] = ratio_edges
        if map_view is not None:
            try:
                o_weight = bufs["ow"]
                o_weight.fill_(FALLBACK_RATIO)
                view_ratio = torch.where(view.flip, 1.0 - ratio_edges, ratio_edges)
                o_weight[map_view.ow_idx] = view_ratio
                mapped_fake = torch.ops.lplb_npu.map_idx(
                    fake_flat,
                    o_weight.view(1, tables.ep_size, 2),
                    matrix,
                    map_view.o2r,
                    map_view.phy2log,
                    self._n_sms,
                    256,  # block_dim，同 count
                )
                out = map_view.out_translate[mapped_fake]
            except Exception:
                self.gate_reject["npu_map_error"] = self.gate_reject.get("npu_map_error", 0) + 1
                out = self._map(tables, ratio, hist, flat)
        else:
            out = self._map(tables, ratio, hist, flat)
        return out

    # ---------------- debug 计时与日志 ----------------

    def _tick(self) -> float:
        """debug 计时点。NPU 算子是异步的，取时前先同步；非 debug 模式零开销。"""
        if not self.debug:
            return 0.0
        if self.device is not None and self.device.type != "cpu":
            try:
                torch.npu.synchronize()
            except Exception:
                pass
        return time.perf_counter()

    def _log_call(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
        t: LayerTables,
        ratio: torch.Tensor,
        hist: torch.Tensor,
        out_flat: torch.Tensor,
        t0: float,
        t1: float,
        t2: float,
        t3: float,
    ) -> None:
        """逐次调用日志 + map 自检（逐边比对实际/期望原件分流数）。"""
        # map 自检：对输出按物理 id 做直方图，逐边验证精确分流。
        # 内核 map 档：打散式 (cnt*499+41)%n 在 499|n 时退化为 499 量子化
        #（§2.5 原实现缺陷，内核忠实继承），自检容差放宽到 min(n,499)+1
        kernel_map = layer_id in self.npu_map_views
        phys_space = int(max(t.phy_orig.max(), t.phy_copy.max(), t.log2phy_static.max())) + 1
        hist_out = torch.bincount(out_flat.to(torch.int64), minlength=phys_space)
        expect_orig = torch.round(ratio[t.edge_expert] * hist[t.edge_expert].float()).to(torch.int64)
        actual_orig = hist_out[t.phy_orig[t.edge_expert].to(torch.int64)]
        if kernel_map:
            tol = torch.clamp(hist[t.edge_expert].to(torch.int64), max=499) + 1
            n_mismatch = int(((expect_orig - actual_orig).abs() > tol).sum())
        else:
            n_mismatch = int((expect_orig != actual_orig).sum())
        in_scope_tok = int(hist[t.in_scope].sum())

        d = self._last_debug
        # 入域边的原件分流比例（avail=False 时全为 0.5 兜底值，所见即所得）
        edge_ratio = ratio[t.edge_expert].tolist()
        ratio_str = ",".join(f"{v:.2f}" for v in edge_ratio)
        logger.info(
            "[lplb] layer=%s T=%s K=%s | count %.3fms solve %.3fms map %.3fms total %.3fms | "
            "avail=%s m=%.4f d_max=%.4f resid=%.4f x_M=%.2e | edges=%s in_scope_tok=%s map_mismatch=%s "
            "ratio=[%s]",
            layer_id,
            topk_ids.shape[0],
            topk_ids.shape[1],
            (t1 - t0) * 1e3,
            (t2 - t1) * 1e3,
            (t3 - t2) * 1e3,
            (t3 - t0) * 1e3,
            d.get("avail"),
            d.get("m", float("nan")),
            d.get("d_max", float("nan")),
            d.get("residual", float("nan")),
            d.get("x_M", float("nan")),
            t.n_edges,
            in_scope_tok,
            n_mismatch,
            ratio_str,
        )
        if n_mismatch > 0:
            logger.warning("[lplb] layer=%s map 分流不精确：%s 条边实际与期望不符", layer_id, n_mismatch)
        self._time_sum["count"] += (t1 - t0) * 1e3
        self._time_sum["solve"] += (t2 - t1) * 1e3
        self._time_sum["map"] += (t3 - t2) * 1e3
        self._time_sum["total"] += (t3 - t0) * 1e3
        self._time_n += 1

    @staticmethod
    def _build_lp(t: LayerTables, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A 两段式构建：clone 静态结构，scatter 填 w 系数，Big-M 列 = b - A·1。

        独立成方法供对拍测试复用（§5-2：scipy 用同一 (A, b, c) 求解比对）。
        """
        nv = t.nv
        a = t.a_static.clone()
        w_e = w[t.edge_expert]
        a[t.w_rows, t.w_cols] = w_e.repeat(2)
        b = t.b_static.clone()
        b[: t.ep_size] = -(t.f_mat @ w)
        a[:, nv - 1] = b - a @ torch.ones(nv, dtype=torch.float32, device=a.device)
        return a, b, t.c_vec

    def _solve_npu(self, view: NpuSolveView, w_hist: torch.Tensor) -> torch.Tensor:
        """NPU 内核 LP 求解（与 §4.2 同语义同常数）。返回 [E] 原件比例（float32）。

        内核已对不可用 group 原地落 0.5 兜底（probs 即为最终比例），
        可用组数原地累计进 self._npu_avail（stats 汇总时读取，高频路径零同步）。
        """
        self._npu_solve_calls += 1
        avail_before = int(self._npu_avail.item()) if self.debug else 0
        wk = self._wk_buffer
        wk.zero_()
        wk[view.wk_idx] = (w_hist[view.wk_src] * view.wk_scale).to(torch.int32)
        n_log = _KERNEL_GEOMETRY[view.r2o.shape[0]]["n_logical"]
        probs, _ = torch.ops.lplb_npu.solve(
            wk[:n_log].view(1, view.r2o.shape[0], n_log // view.r2o.shape[0]),
            view.r2o,
            view.phy2log,
            self._npu_avail,
            *self._solve_extra,
        )
        if self.debug:
            # 内核不暴露 m/d_max/resid/x_M；avail 读计数器增量（debug 才付同步代价）
            self._last_debug = {
                "avail": int(self._npu_avail.item()) > avail_before,
                "m": float("nan"), "d_max": float("nan"),
                "residual": float("nan"), "x_M": float("nan"),
            }
        # 内核比例是视图空间（视图原件方向）语义；flip 边翻回 tables 原件方向
        p = probs.view(-1)[view.ratio_idx]
        return torch.where(view.flip, 1.0 - p, p)

    @staticmethod
    def _solve_lp(t: LayerTables, w: torch.Tensor, dikin_iters: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """纯 LP 求解（无计数/日志副作用，任意设备可用，无 host 同步）。

        静态表预解（update_layer_tables，CPU/周期热度）与在线求解（_solve，
        device/逐步热度）共用；标准形与常数同 §4.2。
        Returns: (边比例 [E]，avail 标量布尔张量，诊断张量 dict)
        """
        e, nv = t.n_edges, t.nv
        w = w / w.max().clamp(min=1.0)
        a, b, c = LplbPlanner._build_lp(t, w)

        x = torch.ones(nv, dtype=torch.float32, device=a.device)
        info = torch.zeros((), dtype=torch.int32, device=a.device)
        d = torch.zeros(nv, dtype=torch.float32, device=a.device)
        for _ in range(dikin_iters):
            d2 = x * x
            ad2 = a * d2.unsqueeze(0)  # A·D²
            gram = ad2 @ a.T  # [NC, NC] SPD
            lower, info = torch.linalg.cholesky_ex(gram)
            y = torch.cholesky_solve((ad2 @ c).unsqueeze(1), lower).squeeze(1)
            g = c - a.T @ y
            # 乘性更新（对齐 minilp.cu）：d = x∘g，x ← x∘(1 − 0.999·d/d_max)。
            # 该形式每步都把阻塞分量推进 99.9%，冷启动下 5 次迭代即可收敛；
            # 教科书 D² 形式 + 0.9 比率检验在本 LP 上 30 次迭代仍有数 % 差距。
            d = x * g
            d_max = d.max()
            alpha = _STEP_FACTOR / d_max.clamp(min=1e-12)  # d_max=0 即收敛，步长无害化
            x = x * (1.0 - alpha * d)

        residual = (a @ x - b).abs().max()
        avail = (
            (info == 0)
            & (d.max() < _AVAIL_D_MAX)
            & (x[nv - 1] >= 0)
            & (x[nv - 1] < _AVAIL_BIG_M)
            & (residual < _AVAIL_RESIDUAL)
        )
        diag = {"d_max": d.max(), "residual": residual, "x_M": x[nv - 1], "m": x[nv - 2]}
        fallback = torch.full((e,), FALLBACK_RATIO, dtype=torch.float32, device=a.device)
        return torch.where(avail, x[:e].clamp(0.0, 1.0), fallback), avail, diag

    def _solve(self, t: LayerTables, w: torch.Tensor) -> torch.Tensor:
        """全局单 LP，Dikin 仿射缩放迭代。返回 [E] 原件比例。

        标准形：min cᵀx s.t. Ax=b, x≥0；x=[a(E), b(E), s(R), m, x_M]。
        全程无 host 同步：Cholesky 失败经 info 进入 avail 判定、落 0.5 兜底
        （§4.6，规避原实现 posv status 未读的缺陷）。
        """
        self.solve_count += 1
        ratio, avail, diag = self._solve_lp(t, w.float(), self.dikin_iters)
        self.avail_fail_count += (~avail).to(torch.int64)
        if self.debug:
            # 以下 .item() 类读取引入 host 同步，仅验证期开启
            self._last_debug = {
                "avail": bool(avail.item()),
                "d_max": float(diag["d_max"].item()),
                "residual": float(diag["residual"].item()),
                "x_M": float(diag["x_M"].item()),
                "m": float(diag["m"].item()),
            }
            if not self._last_debug["avail"]:
                logger.warning(
                    "[lplb] LP avail 失败，本层全部边兜底 0.5：d_max=%.4f resid=%.4f x_M=%.2e",
                    self._last_debug["d_max"],
                    self._last_debug["residual"],
                    self._last_debug["x_M"],
                )
        return ratio

    def _map(
        self,
        t: LayerTables,
        ratio: torch.Tensor,
        counts_local: torch.Tensor,
        flat: torch.Tensor,
    ) -> torch.Tensor:
        """比例 → 物理 id。key = (i*499+41) & 0x7FFFFFFF 两两不同，
        按 (专家, key) 排序取段内位次，前 round(ratio_e × n_e) 个去原件。"""
        device = flat.device
        n = flat.numel()
        key = (torch.arange(n, dtype=torch.int64, device=device) * _SCATTER_MUL + _SCATTER_ADD) & _KEY_MASK
        sort_key = flat * (_KEY_MASK + 1) + key  # 字典序 (e, key)，值唯一 → 排序结果与实现无关
        order = torch.argsort(sort_key)
        e_sorted = flat[order]

        counts = counts_local.to(torch.int64)
        seg_start = counts.cumsum(0) - counts
        seg_pos = torch.arange(n, dtype=torch.int64, device=device) - seg_start[e_sorted]
        n_orig = torch.round(ratio * counts.to(torch.float32)).to(torch.int64)

        in_scope_sorted = t.in_scope[e_sorted]
        to_orig = in_scope_sorted & (seg_pos < n_orig[e_sorted])
        routed_sorted = torch.where(
            in_scope_sorted,
            torch.where(to_orig, t.phy_orig[e_sorted], t.phy_copy[e_sorted]),
            t.log2phy_static[e_sorted],
        )
        out = torch.empty_like(routed_sorted)
        out[order] = routed_sorted
        return out


# ---------------- 模块级单例与门控入口 ----------------

_PLANNER: LplbPlanner | None = None


def get_lplb_planner() -> LplbPlanner | None:
    return _PLANNER


def init_lplb_planner(eplb_config, moe_layers: list) -> LplbPlanner:
    """由 eplb_adaptor 在 init 时调用（§3.4 级 1 校验已在 config/adaptor 完成）。"""
    global _PLANNER
    planner = LplbPlanner(eplb_config)
    planner.build_all_layers(moe_layers)
    _PLANNER = planner
    return planner


def _is_graph_capturing() -> bool:
    """ACL Graph 捕获检测（§3.4 级 3：P2 仅 eager 路径启用）。"""
    try:
        return bool(torch.npu.is_current_stream_capturing())
    except Exception:
        return False


def lplb_redirect(layer, topk_ids: torch.Tensor, in_profile_run: bool) -> torch.Tensor | None:
    """routed_experts._select_experts 的分叉入口。返回 None = 回退 log2phy 原路径。

    门控（§3.4，级 1 已在 init 校验）：级 2 profile run / 级 3 图捕获 / 级 4 token 阈值。
    拒绝原因计入 planner.gate_reject，debug 模式下逐次打 debug 日志。
    """
    planner = _PLANNER
    if planner is None:
        return None
    # 周期 stats 汇总已由 planner 后台线程负责，高频路径零调用
    reason = None
    if in_profile_run:
        reason = "profile_run"
    elif not planner._gate_open():
        reason = "gate_file"
    elif topk_ids.shape[0] < planner.min_tokens:
        reason = "min_tokens"
    elif _is_graph_capturing():
        reason = "graph_capture"
    if reason is not None:
        planner.gate_reject[reason] = planner.gate_reject.get(reason, 0) + 1
        if planner.debug:
            logger.debug(
                "[lplb] gate reject layer=%s reason=%s T=%s",
                getattr(layer, "eplb_layer_index", "?"),
                reason,
                topk_ids.shape[0],
            )
        return None
    try:
        comm_type = getattr(_EXTRA_CTX, "moe_comm_type", None)
    except AssertionError:
        # forward context 未建立（非前向路径调用），按零通信处理
        comm_type = None
    need_all_reduce = comm_type in (MoECommType.MC2, MoECommType.ALLTOALL, MoECommType.FUSED_MC2)
    ep_group = None
    if need_all_reduce:
        ep_group = getattr(layer.moe_config, "ep_group", None)
        if ep_group is None:
            planner.gate_reject["no_ep_group"] = planner.gate_reject.get("no_ep_group", 0) + 1
            return None
    return planner.redirect(layer.eplb_layer_index, topk_ids, need_all_reduce, ep_group)
