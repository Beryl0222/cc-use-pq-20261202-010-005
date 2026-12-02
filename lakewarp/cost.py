"""局部代价及其对观测特征的导数。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import Prepared
from .contracts import Settings, require
from .corridor import Span


@dataclass(frozen=True, slots=True)
class CellRow:
    values: np.ndarray
    coverage: np.ndarray
    derivative: np.ndarray | None


class LocalCosts:
    def __init__(self, left: Prepared, right: Prepared, settings: Settings) -> None:
        require(left.calibration is right.calibration, "对齐须使用同一标定对象")
        self.left = left
        self.right = right
        self.settings = settings
        self.calls = 0
        self.examined = 0

    @property
    def channels(self) -> int:
        return len(self.left.calibration.channels)

    def row(self, span: Span, *, derivative: bool = False) -> CellRow:
        self.calls += 1
        self.examined += span.width
        p = self.settings
        i = span.row
        j = span.columns
        weights = self.left.calibration.weight
        valid = self.right.valid[j] & self.left.valid[i]
        weighted = weights * valid
        coverage = np.minimum(weighted.sum(axis=1), 1.0)
        bound = (coverage >= p.min_weight - 1e-14) & (coverage > 0)
        difference = self.left.values[i] - self.right.values[j]
        # 伪 Huber 代价用等价的有理式，避免很小残差的消差。
        denom = np.hypot(1.0, difference / p.robust_scale)
        robust = difference * (difference / (denom + 1))
        divisor = np.where(bound, coverage, 1.0)
        appearance = (weighted * robust).sum(axis=1) / divisor
        offset = (self.right.source.metres[j] - self.left.source.metres[i] - p.shift) / p.radius
        values = appearance + p.missing_cost * (1.0 - coverage) + p.position_cost * np.square(offset)
        values[~bound] = np.inf
        slope = None
        if derivative:
            slope = weighted * (difference / denom) / divisor[:, None]
            slope[~bound] = 0.0
        return CellRow(values, coverage, slope)


class FeatureAdjoint:
    def __init__(self, costs: LocalCosts) -> None:
        self.costs = costs
        self.left = np.zeros_like(costs.left.values)
        self.right = np.zeros_like(costs.right.values)

    def add(self, span: Span, probabilities: np.ndarray, derivative: np.ndarray) -> None:
        require(probabilities.shape == (span.width,), "概率行与廊道区间不匹配")
        contribution = probabilities[:, None] * derivative
        self.left[span.row] += contribution.sum(axis=0)
        self.right[span.columns] -= contribution

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        return self.costs.left.scatter(self.left), self.costs.right.scatter(self.right)
