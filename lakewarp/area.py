"""把前期代表面积、后期结冰概率与对齐路径族接成可微的面积损失。

数据流与既有口径一致：

* 对齐给出廊道格点上的路径占用概率 ``p``（自由能路径族的格点边缘）；
* 后期结冰概率 ``q`` 带自己的有效掩码，按行用“有效质量” ``F = Σ p·m``
  归一得到映射回前期样点的概率 ``y = Σ p·m·q / F``；
* 前期样点的代表面积 ``a_i`` 把映射概率变成断面面积 ``A_i = a_i·y_i``；
* 调用方的自定义面积损失给出外部梯度 ``u_i = ∂L/∂A_i``，本模块把它沿
  投影比、路径概率（含分母与跨行列耦合）回传到两期原始特征坐标和
  后期有效概率 ``q``。

路径概率是自由能配分函数对发射对数权的梯度；面积信号对 ``p`` 的梯度
``v = ∂L/∂p`` 经路径协方差（Hessian-向量积）回到格点代价，再复用
:class:`lakewarp.cost.FeatureAdjoint` 的特征链式规则。整个过程只做
前向/后向消息扫描，不展开路径列表，也不构造稠密候选矩阵；额外工作
数组按 :func:`lakewarp.workspace.choose` 的预算约定预留。

支持门槛（``F >= τ·M``，``M = Σ p``）的判定在求导时固定为当前掩码；
落在门槛切换边缘的行会显式标记，返回的梯度只是当前有效分支的单侧
（固定掩码）导数，绝不混合两侧梯度。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Iterable

import numpy as np

from .calibration import Calibration, prepare
from .contracts import (
    InvalidInput,
    Settings,
    Transect,
    WorkspaceLimit,
    as_numeric,
    integer,
    real,
    require,
)
from .corridor import Corridor, Span, corridor
from .cost import FeatureAdjoint, LocalCosts
from .messages import (
    NO_PATH,
    Row,
    Suffix,
    backward,
    forward,
    probability as path_probability,
)
from .transport import Transport
from .workspace import Plan, choose
from .alignment import ForwardTape, align

# 边缘相对容差：|F - τM| <= edge_tolerance * max(1, F, τM) 视为切换边缘。
DEFAULT_EDGE_TOLERANCE = 1e-10


class SupportEdge(InvalidInput):
    """面积投影落在支持门槛的切换边缘，当前点不是普通可微点。"""

    def __init__(self, result: "AreaResult") -> None:
        self.result = result
        rows = ", ".join(str(row.index) for row in result.edge_rows)
        super().__init__(f"前期样点 {rows} 位于支持门槛切换边缘，需按非光滑点处理")


@dataclass(frozen=True, slots=True)
class EdgeRow:
    """单个前期样点的门槛边缘证据。"""

    index: int
    margin: float
    threshold_mass: float
    effective_mass: float
    total_mass: float
    active: bool


@dataclass(frozen=True, slots=True)
class AreaSegment:
    """一段带局部人工面积目标的前期样点区间（半开行区间）。"""

    start_row: int
    stop_row: int
    target: float
    weight: float = 1.0

    def __post_init__(self) -> None:
        start = integer(self.start_row, "人工面积段开始行", 0, 99_999)
        stop = integer(self.stop_row, "人工面积段结束行", start + 1, 100_000)
        target = real(self.target, "人工面积目标", 0.0, 1e15)
        weight = real(self.weight, "面积段权重", 1e-8, 1e6)
        object.__setattr__(self, "start_row", start)
        object.__setattr__(self, "stop_row", stop)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "weight", weight)

    @classmethod
    def from_json(cls, raw: object) -> "AreaSegment":
        from .contracts import exact_keys

        data = exact_keys(raw, {"start_row", "stop_row", "target"}, {"weight"})
        return cls(data["start_row"], data["stop_row"], data["target"],
                    data.get("weight", 1.0))


def segment_area_loss(area_values: object,
                      segments: Iterable[AreaSegment]) -> tuple[float, np.ndarray]:
    """局部人工面积的加权平方损失及其对各样点面积 ``A_i`` 的外部梯度。

    ``L = Σ_s (w_s/2)·(Σ_{i∈s} A_i - T_s)²``，返回 ``(loss, ∂L/∂A)``。
    区间允许重叠，重叠行的梯度按各段累加；这正是
    :func:`area_gradient` 的 ``upstream`` 入参口径。
    """
    values = as_numeric(area_values, "样点面积", 1)
    require(values.ndim == 1 and values.size >= 1, "样点面积须为非空一维数组")
    require(bool(np.isfinite(values).all() and (values >= 0).all()), "样点面积须非负有限")
    items = tuple(segments)
    require(1 <= len(items) <= 100_000, "人工面积段数量不合法")
    upstream = np.zeros(values.shape, dtype=np.float64)
    loss = 0.0
    for segment in items:
        require(isinstance(segment, AreaSegment), "面积段须为 AreaSegment")
        require(segment.stop_row <= values.shape[0], "人工面积段行号超出前期样点")
        total = float(np.sum(values[segment.start_row:segment.stop_row]))
        residual = total - segment.target
        loss += 0.5 * segment.weight * residual * residual
        upstream[segment.start_row:segment.stop_row] += segment.weight * residual
    return float(loss), upstream


@dataclass(slots=True, eq=False)
class AreaResult:
    """一次面积映射-回传的全部证据与梯度。"""

    status: str
    reason: str | None
    settings: Settings
    minimum_fraction: float
    edge_tolerance: float
    representative_area: np.ndarray | None = None
    probability: np.ndarray | None = None
    probability_valid: np.ndarray | None = None
    mapped_probability: np.ndarray | None = None
    area: np.ndarray | None = None
    computable: np.ndarray | None = None
    edge: np.ndarray | None = None
    edge_rows: tuple[EdgeRow, ...] = ()
    quality: np.ndarray | None = None
    effective_mass: np.ndarray | None = None
    total_mass: np.ndarray | None = None
    upstream: np.ndarray | None = None
    mapped_upstream: np.ndarray | None = None
    total_area: float | None = None
    computable_area_weight: float | None = None
    area_upstream_dot: float | None = None
    ignored_upstream_rows: tuple[int, ...] = ()
    ignored_upstream_mass: float = 0.0
    left_gradient: np.ndarray | None = None
    right_gradient: np.ndarray | None = None
    probability_gradient: np.ndarray | None = None
    plan: Plan | None = None
    calls: int = 0
    evaluated_cells: int = 0

    @property
    def differentiable(self) -> bool:
        """对齐成功且没有门槛边缘时，返回的梯度是该点的普通导数。"""
        if self.edge is None:
            return False
        return self.status == "aligned" and not bool(self.edge.any())

    def row(self, index: int) -> dict:
        require(self.mapped_probability is not None, "没有逐行证据")
        edge = bool(self.edge[index]) if self.edge is not None else False
        return {
            "index": index,
            "representative_area": float(self.representative_area[index]),
            "probability": float(self.probability[index]),
            "probability_valid": bool(self.probability_valid[index]),
            "mapped_probability": float(self.mapped_probability[index]),
            "area": float(self.area[index]),
            "computable": bool(self.computable[index]),
            "edge": edge,
            "quality": float(self.quality[index]),
            "effective_mass": float(self.effective_mass[index]),
            "total_mass": float(self.total_mass[index]),
            "upstream": float(self.upstream[index]),
            "area_upstream": float(self.mapped_upstream[index]),
            "area_contribution": float(self.area[index] * self.upstream[index]),
        }

    def summary(self) -> dict:
        norms = {}
        if self.left_gradient is not None:
            norms["left_gradient_norm"] = float(np.linalg.norm(self.left_gradient))
            norms["right_gradient_norm"] = float(np.linalg.norm(self.right_gradient))
            norms["probability_gradient_norm"] = float(np.linalg.norm(self.probability_gradient))
        return {
            "status": self.status,
            "reason": self.reason,
            "total_area": self.total_area,
            "computable_rows": None if self.computable is None
            else int(np.count_nonzero(self.computable)),
            "left_rows": None if self.computable is None else int(self.computable.size),
            "edge_rows": [row.index for row in self.edge_rows],
            "ignored_upstream_rows": list(self.ignored_upstream_rows),
            "workspace": None if self.plan is None else self.plan.document(),
            "evaluated_cells": self.evaluated_cells,
            "calls": self.calls,
            **norms,
        }

    def document(self) -> dict:
        """JSON 可序列化的完整核对文档（数组转为嵌套列表）。"""
        doc = self.summary()
        if self.mapped_probability is not None:
            doc["rows"] = [self.row(i) for i in range(self.mapped_probability.size)]
            doc["edge_detail"] = [asdict(row) for row in self.edge_rows]
            doc["arrays"] = {
                "representative_area": self.representative_area.tolist(),
                "probability": self.probability.tolist(),
                "probability_valid": self.probability_valid.tolist(),
                "mapped_probability": self.mapped_probability.tolist(),
                "area": self.area.tolist(),
                "computable": self.computable.tolist(),
                "edge": self.edge.tolist(),
                "quality": self.quality.tolist(),
                "effective_mass": self.effective_mass.tolist(),
                "total_mass": self.total_mass.tolist(),
                "upstream": self.upstream.tolist(),
                "mapped_upstream": self.mapped_upstream.tolist(),
                "left_gradient": None if self.left_gradient is None else self.left_gradient.tolist(),
                "right_gradient": None if self.right_gradient is None else self.right_gradient.tolist(),
                "probability_gradient": (None if self.probability_gradient is None
                                        else self.probability_gradient.tolist()),
            }
        return doc


def _probability_input(probability: object, valid: object, right_count: int
                       ) -> tuple[np.ndarray, np.ndarray]:
    data = as_numeric(probability, "后期有效结冰概率", 1)
    mask = np.asarray(valid)
    require(data.shape == (right_count,), "后期概率长度与后期样点数不符")
    require(mask.shape == data.shape and mask.dtype.kind == "b", "后期概率掩码须为同形布尔数组")
    live = data[mask]
    require(bool(np.isfinite(live).all() and (live >= 0.0).all() and (live <= 1.0).all()),
            "有效后期结冰概率须为有限的 [0, 1] 数值")
    # 缺测位置按库内约定清洗为 0；这些格点在投影与导数中都乘掩码，不参与计算。
    clean = np.zeros(data.shape, dtype=np.float64)
    clean[mask] = live.astype(np.float64)
    return clean, mask


def _upstream_input(upstream: object, left_count: int) -> np.ndarray:
    data = as_numeric(upstream, "前期面积损失外部梯度", 1)
    require(data.shape == (left_count,), "面积外部梯度长度与前期样点数不符")
    require(bool(np.isfinite(data).all() and (np.abs(data) <= 1e9).all()),
            "面积外部梯度须有限且绝对值不超过 1e9")
    return data.astype(np.float64)


def area_extra_bytes(band: Corridor, calibration: Calibration,
                     left_channels: int, right_channels: int,
                     left_count: int, right_count: int) -> int:
    """面积回传相对对齐预算额外驻留的主要工作数组字节数。"""
    cells = band.cells
    channels = len(calibration.channels)
    extra = 0
    extra += 16 * cells                                  # v 与 μF 两个格点 packed 数组
    extra += 16 * (left_count + right_count) * channels  # FeatureAdjoint 准备坐标累加器
    extra += 8 * (left_count * left_channels + right_count * right_channels)  # 散射后原特征梯度
    extra += 8 * 8 * band.widest                         # 逐行 μ/h/λ/权重缓冲
    extra += 8 * (12 * left_count + 4 * right_count)    # 证据向量与概率梯度
    extra += 2 * left_count                              # 布尔掩码
    return extra + 1024


def _reward_forward_row(span: Span, energy: np.ndarray, f_row: Row,
                        prev_f: Row | None, prev_mu: np.ndarray | None,
                        v_row: np.ndarray, cfg: Settings) -> np.ndarray:
    """按与 :func:`lakewarp.messages.forward` 相同的前驱贡献递推前缀奖励期望 μF。

    ``μF[k]`` 是“到达本格的前缀路径”上 ``Σ v`` 的条件期望（含本格 ``v``）。
    前驱混合权重由前向对数贡献的 softmax 给出，因此路径族的耦合被完整保留。
    """
    mu = np.zeros(span.width, dtype=np.float64)
    up = cfg.step_left / cfg.temperature
    across = cfg.step_right / cfg.temperature
    for k in range(span.width):
        if not np.isfinite(energy[k]):
            continue
        column = span.start + k
        if span.row == 0 and column == 0:
            mu[k] = float(v_row[k])
            continue
        logs: list[float] = []
        moments: list[float] = []
        if prev_f is not None and prev_mu is not None:
            diagonal = prev_f.at(column - 1)
            above = prev_f.at(column) - up
            if np.isfinite(diagonal):
                logs.append(float(diagonal))
                moments.append(float(prev_mu[column - 1 - prev_f.start]))
            if np.isfinite(above):
                logs.append(float(above))
                moments.append(float(prev_mu[column - prev_f.start]))
        if k > 0 and np.isfinite(f_row.values[k - 1]):
            logs.append(float(f_row.values[k - 1] - across))
            moments.append(float(mu[k - 1]))
        if not logs:
            # 没有可达前驱的格点在前向表中为 NO_PATH，不参与任何路径。
            continue
        log_arr = np.asarray(logs, dtype=np.float64)
        moment_arr = np.asarray(moments, dtype=np.float64)
        weights = np.exp(log_arr - log_arr.max())
        weights /= weights.sum()
        mu[k] = float(v_row[k] + np.dot(weights, moment_arr))
    return mu


def _reward_backward_row(span: Span, log_energy: np.ndarray, incoming: np.ndarray,
                         after: Suffix | None, h_next: np.ndarray | None,
                         h_next_start: int, v_row: np.ndarray,
                         cfg: Settings, last_row: int, last_column: int) -> np.ndarray:
    """按与 :func:`lakewarp.messages.backward` 相同的后继贡献递推后缀奖励期望 h。

    ``h[k]`` 是“从本格开始的尾段”上 ``Σ v`` 的条件期望（含本格 ``v``）。
    """
    h = np.zeros(span.width, dtype=np.float64)
    up = cfg.step_left / cfg.temperature
    across = cfg.step_right / cfg.temperature
    for k in range(span.width - 1, -1, -1):
        if not np.isfinite(log_energy[k]):
            continue
        column = span.start + k
        if span.row == last_row and column == last_column:
            h[k] = float(v_row[k])
            continue
        logs: list[float] = []
        rewards: list[float] = []
        if after is not None and h_next is not None:
            diagonal = after.at(column + 1)
            above = after.at(column) - up
            if np.isfinite(diagonal):
                logs.append(float(diagonal))
                rewards.append(float(h_next[column + 1 - h_next_start]))
            if np.isfinite(above):
                logs.append(float(above))
                rewards.append(float(h_next[column - h_next_start]))
        if k + 1 < span.width and np.isfinite(incoming[k + 1]):
            logs.append(float(incoming[k + 1] - across))
            rewards.append(float(h[k + 1]))
        if not logs:
            continue
        log_arr = np.asarray(logs, dtype=np.float64)
        reward_arr = np.asarray(rewards, dtype=np.float64)
        weights = np.exp(log_arr - log_arr.max())
        weights /= weights.sum()
        h[k] = float(v_row[k] + np.dot(weights, reward_arr))
    return h


def _unreachable(settings: Settings, reason: str, plan: Plan | None,
                 costs: LocalCosts | None) -> AreaResult:
    return AreaResult(
        status="unreachable", reason=reason, settings=settings,
        minimum_fraction=0.0, edge_tolerance=DEFAULT_EDGE_TOLERANCE,
        plan=plan, calls=0 if costs is None else costs.calls,
        evaluated_cells=0 if costs is None else costs.examined,
    )


def area_gradient(left: Transect, right: Transect, calibration: Calibration,
                  settings: Settings, representative_area: object,
                  probability: object, probability_valid: object,
                  upstream: object, *, minimum_fraction: float = 0.65,
                  edge_tolerance: float = DEFAULT_EDGE_TOLERANCE,
                  edge_policy: str = "active") -> AreaResult:
    """计算自定义前期面积损失对两期原始特征与后期有效概率的梯度。

    参数
    ----
    left, right:
        两期已校验样带；``left`` 为前期（面积所在坐标），``right`` 为后期。
    calibration:
        两期共用的标定对象，特征梯度按标定尺度链式散射回原始波段坐标。
    settings:
        对齐规程；半径、温度、步长、最小共同权重与内存预算均生效。内部
        固定需要路径后验，且不依赖调用方的 ``gradient``/``viterbi`` 开关。
    representative_area:
        前期每个样点的代表面积 ``a_i``（非负，一维，长度 ``left.count``），
        例如沿样带的 Voronoi 长度乘以断面有效宽度。
    probability, probability_valid:
        后期每个样点的有效结冰概率 ``q_j∈[0,1]`` 与同形布尔有效掩码；
        缺测概率的格点不进入分子也不进入有效质量，但仍通过路径协方差
        影响回传到代价的梯度结构。
    upstream:
        调用方自定义面积损失对各样点面积的外部梯度
        ``u_i = ∂L/∂A_i``（一维，长度 ``left.count``）。不满足支持要求的
        行其上游会被强制清零并在结果中登记，绝不以零面积或全覆盖混入损失。
    minimum_fraction:
        投影支持比例门槛 ``τ``，与 :meth:`Transport.project` 同口径。
    edge_tolerance:
        判定门槛切换边缘的相对容差。
    edge_policy:
        ``"active"``（默认）返回当前有效分支的固定掩码梯度并在
        ``edge``/``edge_rows`` 明示边缘；``"raise"`` 在存在边缘行时抛出
        :class:`SupportEdge`，异常对象的 ``result`` 仍携带已算好的证据与梯度。

    返回 :class:`AreaResult`：成功时 ``left_gradient``/``right_gradient``
    与 :func:`lakewarp.align` 的自由能梯度同坐标（原始特征矩阵，失效波段
    为零），可直接相加；``probability_gradient`` 形状为 ``(right.count,)``。
    """
    require(isinstance(left, Transect) and isinstance(right, Transect),
            "须提供两次已校验的观测")
    require(isinstance(calibration, Calibration), "须提供共用标定")
    require(isinstance(settings, Settings), "须提供对齐规程")
    require(edge_policy in ("active", "raise"), "边缘策略须为 active 或 raise")
    tau = real(minimum_fraction, "最小支持比例", 0.0, 1.0)
    edge_tol = real(edge_tolerance, "门槛边缘容差", 0.0, 1.0)
    area = as_numeric(representative_area, "前期代表面积", 1)
    require(area.shape == (left.count,), "代表面积长度与前期样点数不符")
    require(bool(np.isfinite(area).all() and (area >= 0.0).all()
                 and (area <= 1e15).all()), "代表面积须为 [0, 1e15] 内有限非负数")
    q, q_valid = _probability_input(probability, probability_valid, right.count)
    grad_area = _upstream_input(upstream, left.count)

    calibration.indices(left)
    calibration.indices(right)
    # 面积回传需要完整路径后验；特征导数由本模块的协方差扫描自行产生。
    cfg = replace(settings, posterior=True, gradient=False, viterbi=False)
    prepared_left = prepare(left, calibration)
    prepared_right = prepare(right, calibration)
    band = corridor(left, right, cfg)
    if not band.contains_endpoints() or np.any(band.starts == band.ends):
        return _unreachable(cfg, "physical-corridor", None, None)

    costs = LocalCosts(prepared_left, prepared_right, cfg)
    extra = area_extra_bytes(band, calibration, len(left.channels),
                             len(right.channels), left.count, right.count)
    if cfg.memory < extra + 1024:
        raise WorkspaceLimit(
            f"面积梯度额外工作数组需要 {extra} 字节，预算 {cfg.memory} 字节")
    budget_cfg = replace(cfg, memory=cfg.memory - extra)
    plan = choose(band, budget_cfg, len(calibration.channels),
                  len(left.channels), len(right.channels))

    # ---- 前向消息（与 prepared_align 相同的驱动，磁带按预算布局） ----
    tape = ForwardTape(band, plan)
    previous: Row | None = None
    for span in band:
        cell = costs.row(span)
        energy = -cell.values / cfg.temperature
        previous, _ = forward(span, energy, previous, cfg)
        if np.all(np.isneginf(previous.values)):
            return _unreachable(cfg, "missing-route", plan, costs)
        tape.remember(span.row, previous)
    assert previous is not None
    logz = previous.at(band.right_count - 1)
    if logz == NO_PATH:
        return _unreachable(cfg, "missing-endpoint", plan, costs)

    # ---- 后向扫描得到路径占用概率（端点为所有路径共有，置 1） ----
    posterior = np.zeros(band.cells, dtype=np.float64)
    after_suffix: Suffix | None = None
    for i, f_row in tape.rows(costs):
        span = band.span(i)
        local = costs.row(span)
        suffix, same = backward(span, -local.values / cfg.temperature,
                                after_suffix, band, cfg)
        probabilities = path_probability(f_row, suffix, logz)
        if i == 0:
            probabilities[0] = 1.0
        if i == band.left_count - 1:
            probabilities[-1] = 1.0
        posterior[span.bucket] = probabilities
        after_suffix = same

    # ---- 复用既有投影口径：y、支持掩码、有效/总质量 ----
    caster = Transport(band, posterior)
    projection = caster.project(q[:, None], q_valid[:, None], minimum_fraction=tau)
    mapped = projection.values[:, 0]
    computable = projection.mask[:, 0]
    effective = projection.effective_mass[:, 0]
    total_mass = projection.total_mass

    # 支持要求是硬约束：不满足的行不进入损失，外部梯度在这些行强制为零。
    ignored_rows = tuple(int(i) for i in np.flatnonzero(~computable & (grad_area != 0.0)))
    ignored_mass = float(np.sum(np.abs(grad_area[~computable])))
    upstream_used = grad_area * computable
    mapped_upstream = area * upstream_used          # d_i = ∂L/∂y_i = a_i·u_i
    area_values = np.where(computable, area * mapped, 0.0)
    quality = np.where(total_mass > 0, effective / np.maximum(total_mass, 1e-300), 0.0)
    total_area = float(np.sum(area_values))
    computable_area_weight = float(np.sum(area[computable]))
    area_upstream_dot = float(np.sum(upstream_used * area_values))

    # ---- v_a = ∂L/∂p_a：投影比关于路径边缘的局部导数（含分母） ----
    v = np.zeros(band.cells, dtype=np.float64)
    q_gradient = np.zeros(right.count, dtype=np.float64)
    for i in range(left.count):
        if not computable[i]:
            continue
        span = band.span(i)
        weights = posterior[span.bucket]
        mask = q_valid[span.columns].astype(np.float64)
        q_values = q[span.columns]
        f_mass = effective[i]
        v[span.bucket] = (mapped_upstream[i] * mask
                          * (q_values - mapped[i]) / f_mass)
        # ∂L/∂q_j = Σ_i d_i·p_{ij}·m_j/F_i（同一右列可属于多行廊道）。
        q_gradient[span.columns] += (weights * mask / f_mass) * mapped_upstream[i]

    g_reward = float(np.sum(v * posterior))

    # ---- 前缀奖励期望 μF（前向次序，μF 按格点驻留） ----
    mu_forward = np.zeros(band.cells, dtype=np.float64)
    prev_f: Row | None = None
    prev_mu: np.ndarray | None = None
    for i in range(left.count):
        span = band.span(i)
        cell = costs.row(span)
        energy = -cell.values / cfg.temperature
        f_row, _ = forward(span, energy, prev_f, cfg)
        mu_row = _reward_forward_row(span, energy, f_row, prev_f, prev_mu,
                                    v[span.bucket], cfg)
        mu_forward[span.bucket] = mu_row
        prev_f = f_row
        prev_mu = mu_row

    # ---- 后向奖励期望 h 与 Hessian-向量积，直接累积到特征代价伴随 ----
    f_rows = {i: row for i, row in tape.rows(costs)}
    adjoint = FeatureAdjoint(costs)
    tail_suffix: Suffix | None = None
    h_next: np.ndarray | None = None
    h_next_start = 0
    last_row = left.count - 1
    for i in range(last_row, -1, -1):
        span = band.span(i)
        f_row = f_rows[i]
        local = costs.row(span, derivative=True)
        log_energy = -local.values / cfg.temperature
        _suffix, same = backward(span, log_energy, tail_suffix, band, cfg)
        p_row = posterior[span.bucket]
        h_row = _reward_backward_row(
            span, log_energy, same.incoming, tail_suffix, h_next, h_next_start,
            v[span.bucket], cfg, last_row, right.count - 1)
        # λ_e = Cov(I_cell, R_v) = p·(μF + h - v - E[R_v])
        lambda_emission = p_row * (mu_forward[span.bucket] + h_row
                                   - v[span.bucket] - g_reward)
        # e = -cost/T，故 ∂L/∂cost = -λ_e/T；复用自由能的特征链式累加。
        cost_weight = -lambda_emission / cfg.temperature
        adjoint.add(span, cost_weight, local.derivative)
        h_next = h_row
        h_next_start = span.start
        tail_suffix = same

    left_gradient, right_gradient = adjoint.finish()
    require(bool(np.isfinite(left_gradient).all()
                 and np.isfinite(right_gradient).all()
                 and np.isfinite(q_gradient).all()),
            "面积梯度超出浮点有限范围，请减小面积或外部梯度量级")

    # ---- 门槛边缘明示：只报告当前有效分支，不混合另一侧 ----
    threshold_mass = tau * total_mass
    margin = effective - threshold_mass
    edge_band = edge_tol * np.maximum(1.0, np.maximum(effective, threshold_mass))
    edge_mask = np.abs(margin) <= edge_band
    edge_rows = tuple(EdgeRow(
        index=int(i), margin=float(margin[i]),
        threshold_mass=float(threshold_mass[i]),
        effective_mass=float(effective[i]), total_mass=float(total_mass[i]),
        active=bool(computable[i]))
        for i in np.flatnonzero(edge_mask))

    result = AreaResult(
        status="support-edge" if edge_rows else "aligned",
        reason=None, settings=cfg, minimum_fraction=tau, edge_tolerance=edge_tol,
        representative_area=area, probability=q, probability_valid=q_valid,
        mapped_probability=mapped, area=area_values, computable=computable,
        edge=edge_mask, edge_rows=edge_rows, quality=quality,
        effective_mass=effective, total_mass=total_mass,
        upstream=upstream_used, mapped_upstream=mapped_upstream,
        total_area=total_area, computable_area_weight=computable_area_weight,
        area_upstream_dot=area_upstream_dot,
        ignored_upstream_rows=ignored_rows, ignored_upstream_mass=ignored_mass,
        left_gradient=left_gradient, right_gradient=right_gradient,
        probability_gradient=q_gradient, plan=plan,
        calls=costs.calls, evaluated_cells=costs.examined)
    if edge_rows and edge_policy == "raise":
        raise SupportEdge(result)
    return result


@dataclass(frozen=True, slots=True, eq=False)
class AreaDirection:
    """对两期原始特征与后期概率的联合扰动方向，用于差分核对。"""

    left: np.ndarray
    right: np.ndarray
    probability: np.ndarray

    def checked(self, left_scan: Transect, right_scan: Transect,
                probability: np.ndarray, probability_valid: np.ndarray
                ) -> "AreaDirection":
        sides = []
        for label, raw, scan in (("前期特征", self.left, left_scan),
                                  ("后期特征", self.right, right_scan)):
            arr = np.asarray(raw)
            require(arr.shape == scan.features.shape and arr.dtype.kind in "fiu",
                    f"{label}扰动方向尺寸不匹配")
            require(bool(np.isfinite(arr).all() and (np.abs(arr) <= 1e6).all()),
                    f"{label}扰动方向不合法")
            require(not np.any(arr[~scan.valid]), f"{label}缺失格不能施加扰动")
            sides.append(arr.astype(np.float64))
        q_dir = np.asarray(self.probability)
        q = np.asarray(probability, dtype=np.float64)
        q_mask = np.asarray(probability_valid)
        require(q_dir.shape == q.shape and q_dir.dtype.kind in "fiu",
                "后期概率扰动方向尺寸不符")
        require(bool(np.isfinite(q_dir).all() and (np.abs(q_dir) <= 1e9).all()),
                "后期概率扰动方向不合法")
        require(not np.any(q_dir[~q_mask]), "后期概率缺测位置不能施加扰动")
        return AreaDirection(sides[0], sides[1], q_dir.astype(np.float64))


def check_area_gradient(left: Transect, right: Transect, calibration: Calibration,
                        settings: Settings, representative_area: object,
                        probability: object, probability_valid: object,
                        upstream: object, direction: AreaDirection,
                        *, step: float = 1e-5, minimum_fraction: float = 0.65,
                        edge_tolerance: float = DEFAULT_EDGE_TOLERANCE) -> dict:
    """用中心差分核对 :func:`area_gradient` 的联合 VJP。

    差分数值标量为 ``Φ = Σ_i u_i·A_i``，其中 ``u`` 固定为基础点经支持
    掩码后的外部梯度（即算子在固定掩码/有效边界下求导的那个线性泛函）。
    基础点不应落在支持门槛边缘，否则差分本身会越过非光滑切换。
    """
    result = area_gradient(left, right, calibration, settings, representative_area,
                          probability, probability_valid, upstream,
                          minimum_fraction=minimum_fraction,
                          edge_tolerance=edge_tolerance)
    require(result.left_gradient is not None and result.right_gradient is not None
            and result.probability_gradient is not None, "不可达观测不能核对面积梯度")
    q = np.asarray(probability, dtype=np.float64)
    q_mask = np.asarray(probability_valid, dtype=bool)
    delta = direction.checked(left, right, q, q_mask)
    analytic = float(np.sum(result.left_gradient * delta.left)
                     + np.sum(result.right_gradient * delta.right)
                     + np.sum(result.probability_gradient * delta.probability))
    h = real(step, "差分步长", 1e-9, 0.1)
    area_weights = np.asarray(representative_area, dtype=np.float64)
    used_upstream = result.upstream

    def scalar(features_left: np.ndarray, features_right: np.ndarray,
               q_values: np.ndarray) -> float:
        scan_left = Transect(left.station, left.channels, left.metres,
                             features_left, left.valid)
        scan_right = Transect(right.station, right.channels, right.metres,
                              features_right, right.valid)
        run = align_quiet(scan_left, scan_right, calibration, settings)
        require(run.status == "aligned" and run.posterior is not None,
                "扰动后对齐不可达，无法核对面积梯度")
        projection = Transport.from_alignment(run).project(
            q_values[:, None], q_mask[:, None], minimum_fraction=minimum_fraction)
        area_values = area_weights * projection.values[:, 0]
        return float(np.sum(used_upstream * area_values))

    values = []
    for sign in (-1.0, 1.0):
        values.append(scalar(left.features + sign * h * delta.left,
                             right.features + sign * h * delta.right,
                             q + sign * h * delta.probability))
    numerical = (values[1] - values[0]) / (2.0 * h)
    return {"analytic": analytic, "numerical": numerical,
            "absolute_error": abs(analytic - numerical),
            "relative_error": abs(analytic - numerical)
            / max(abs(analytic), abs(numerical), 1e-10)}


def align_quiet(left: Transect, right: Transect, calibration: Calibration,
                settings: Settings):
    """核对用：以后验模式运行既有对齐核。"""
    return align(left, right, calibration,
                replace(settings, posterior=True, gradient=False, viterbi=False))
