"""用独立的人工定位区间评价路径与映射结果。"""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum

import numpy as np

from .alignment import Alignment
from .contracts import Transect, exact_keys, integer, name, real, require
from .transport import Projection


@dataclass(frozen=True, slots=True)
class Anchor:
    index: int
    lower: float
    upper: float
    weight: float = 1.0

    @classmethod
    def from_json(cls, raw: object) -> Anchor:
        fields = exact_keys(raw, {"index", "lower", "upper"}, {"weight"})
        index = integer(fields["index"], "前期样点", 0, 99_999)
        lower = real(fields["lower"], "人工区间下限", -1e8, 1e8)
        upper = real(fields["upper"], "人工区间上限", lower, 1e8)
        weight = real(fields.get("weight", 1.0), "积分权重", 1e-8, 1e6)
        return cls(index, lower, upper, weight)


@dataclass(frozen=True, slots=True)
class Reference:
    examiner: str
    left: str
    right: str
    anchors: tuple[Anchor, ...]

    @classmethod
    def from_json(cls, raw: object) -> Reference:
        data = exact_keys(raw, {"examiner", "left", "right", "anchors"})
        source = data["anchors"]
        require(isinstance(source, list) and 1 <= len(source) <= 100_000, "人工标点数量不合法")
        points = tuple(sorted((Anchor.from_json(row) for row in source), key=lambda a: a.index))
        require(len({a.index for a in points}) == len(points), "同一判读包含重复样点")
        return cls(name(data["examiner"], "判读编号"), name(data["left"], "前期观测"),
                   name(data["right"], "后期观测"), points)

    def to_json(self) -> dict:
        return {"examiner": self.examiner, "left": self.left, "right": self.right,
                "anchors": [{"index": a.index, "lower": a.lower, "upper": a.upper, "weight": a.weight}
                            for a in self.anchors]}


@dataclass(frozen=True, slots=True, eq=False)
class AnchorScore:
    index: int
    target: tuple[float, float]
    status: str
    allocated: bool
    mass: float | None
    missed_metres: float | None
    total: float
    lower: float | None
    upper: float | None

    def report(self) -> dict:
        return {
            "index": self.index, "target": list(self.target), "status": self.status,
            "inside_corridor": self.allocated, "probability": self.mass,
            "missed_metres": self.missed_metres, "total_visits": self.total,
            "central_interval": None if self.lower is None else [self.lower, self.upper],
        }


def _interval(positions: np.ndarray, mass: np.ndarray, center_mass: float) -> tuple[float, float]:
    cumulative = np.cumsum(mass) / mass.sum()
    axis_limit = len(positions) - 1
    tail = (1.0 - center_mass) / 2
    lo = min(int(np.searchsorted(cumulative, tail, side="right")), axis_limit)
    hi = min(int(np.searchsorted(cumulative, 1.0 - tail, side="left")), axis_limit)
    return float(positions[lo]), float(positions[hi])


def _score(anchor: Anchor, answer: Alignment, axis: np.ndarray, central: float) -> AnchorScore:
    span = answer.band.span(anchor.index)
    selected = axis[span.columns]
    label = ((selected >= anchor.lower) & (selected <= anchor.upper))
    usable = bool(np.any(label))
    expected = (anchor.lower, anchor.upper)
    if answer.posterior is None:
        return AnchorScore(anchor.index, expected, "no-path", usable, None, None, 0, None, None)
    weights = answer.posterior[span.bucket]
    total = float(np.sum(weights))
    if not total:
        return AnchorScore(anchor.index, expected, "no-support", usable, None, None, 0, None, None)
    error = np.maximum(0, np.maximum(anchor.lower - selected, selected - anchor.upper))
    inside = min(1.0, float(weights[label].sum() / total))
    misses = float(weights.dot(error) / total)
    first, last = _interval(selected, weights, central)
    return AnchorScore(anchor.index, expected, "scored", usable, inside, misses, total, first, last)


def evaluate(reference: Reference, left: Transect, right: Transect, answer: Alignment,
             *, central: float = 0.9) -> dict:
    require((reference.left, reference.right) == (left.station, right.station), "人工点与观测对不同")
    require((left.count, right.count) == (answer.band.left_count, answer.band.right_count),
            "对齐输出与观测对长度不同")
    require(answer.status == "unreachable" or answer.posterior is not None, "没有可评价的完整后验")
    quantile = real(central, "中心区间质量", 1e-9, 1)
    scores = []
    for anchor in reference.anchors:
        require(0 <= anchor.index < left.count, "人工点行号超出前期观测")
        scores.append(_score(anchor, answer, right.metres, quantile))
    weight = fsum(row.weight for row in reference.anchors)
    covered = adjust_mass = misses = 0.0
    for item, row in zip(scores, reference.anchors, strict=True):
        if item.mass is not None and item.missed_metres is not None:
            covered += row.weight
            adjust_mass += row.weight * item.mass
            misses += row.weight * item.missed_metres
    return {
        "examiner": reference.examiner, "left": reference.left, "right": reference.right,
        "central": quantile, "rows": [row.report() for row in scores],
        "coverage": covered / weight,
        "score": None if not covered else adjust_mass / covered,
        "unconditional_score": adjust_mass / weight,
        "mean_miss": None if not covered else misses / covered,
        "outside_corridor": [row.index for row in scores if not row.allocated],
    }


def compare(first: dict, second: dict) -> dict:
    for key in ("examiner", "left", "right", "central"):
        require(first[key] == second[key], f"两套结果的 {key} 口径不同")
    changes = []
    for a, b in zip(first["rows"], second["rows"], strict=True):
        require((a["index"], a["target"]) == (b["index"], b["target"]), "两组人工标点口径不同")
        if a["probability"] is None or b["probability"] is None:
            delta = None
        else:
            delta = b["probability"] - a["probability"]
        changes.append({"index": a["index"], "before_status": a["status"],
                        "after_status": b["status"], "delta_probability": delta,
                        "removed_from_corridor": a["inside_corridor"] and not b["inside_corridor"]})
    return {"rows": changes, "coverage_delta": second["coverage"] - first["coverage"],
            "unconditional_delta": second["unconditional_score"] - first["unconditional_score"]}


@dataclass(frozen=True, slots=True)
class PairedProjection:
    present: np.ndarray
    difference: np.ndarray
    rms: tuple[float | None, ...]
    bias: tuple[float | None, ...]
    counts: tuple[int, ...]


def projection_error(first: Projection, second: Projection) -> PairedProjection:
    require(first.values.shape == second.values.shape, "投影结果不在相同坐标")
    mask = first.mask & second.mask
    residual = np.where(mask, second.values - first.values, 0)
    counts = tuple(map(int, np.sum(mask, axis=0)))
    rms = tuple(float(np.sqrt(np.dot(col, col) / n)) if n else None
                for n, col in zip(counts, residual.T, strict=True))
    bias = tuple(float(col.sum() / n) if n else None
                 for n, col in zip(counts, residual.T, strict=True))
    return PairedProjection(mask, residual, rms, bias, counts)
