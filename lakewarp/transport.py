"""把后期特征或冰水分类概率用对齐分布映射回前期坐标。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .alignment import Alignment
from .contracts import as_numeric, immutable, real, require
from .corridor import Corridor


@dataclass(frozen=True, slots=True, eq=False)
class Projection:
    values: np.ndarray
    mask: np.ndarray
    effective_mass: np.ndarray
    total_mass: np.ndarray
    mapped_sources: np.ndarray


class Transport:
    def __init__(self, band: Corridor, probabilities: np.ndarray) -> None:
        values = as_numeric(probabilities, "路径占用概率", 1)
        require(values.shape == (band.cells,), "路径占用概率长度与廊道不符")
        require(bool(np.isfinite(values).all() and ((values >= 0) & (values <= 1 + 1e-12)).all()),
                "路径占用概率超限")
        self.band = band
        self.probabilities = immutable(values, np.float64)

    @classmethod
    def from_alignment(cls, result: Alignment) -> Transport:
        require(result.status == "aligned" and result.posterior is not None,
                "映射需要有完整路径占用概率的对齐结果")
        return cls(result.band, result.posterior)

    def _input(self, signal: object, valid: object) -> tuple[np.ndarray, np.ndarray]:
        data = as_numeric(signal, "后期网格数据", 2)
        mask = np.asarray(valid)
        require(data.shape[0] == self.band.right_count and 1 <= data.shape[1] <= 1024,
                "后期特征轴长不符")
        require(mask.shape == data.shape and mask.dtype.kind == "b", "后期掩码尺寸或类型不符")
        require(bool(np.isfinite(data[mask]).all() and (np.abs(data[mask]) <= 1e9).all()),
                "后期有效值须有限且在允许范围内")
        return data, mask

    def project(self, signal: object, valid: object, *, minimum_fraction: float = 0.65) -> Projection:
        data, mask = self._input(signal, valid)
        threshold = real(minimum_fraction, "最小支持比例", 0, 1)
        shape = (self.band.left_count, data.shape[1])
        values = np.zeros(shape)
        available = np.zeros(shape, dtype=bool)
        effective = np.zeros(shape)
        masses = np.zeros(shape[0])
        sources = np.zeros(shape, dtype=np.int64)
        for span in self.band:
            row = span.row
            weights = self.probabilities[span.bucket]
            selected = mask[span.columns]
            combined = weights[:, None] * selected
            mass = weights.sum()
            found = combined.sum(axis=0)
            present = (found > 0) & (found >= threshold * mass - 1e-14)
            masked = np.where(selected, data[span.columns], 0)
            numerators = np.sum(combined * masked, axis=0)
            np.divide(numerators, found, where=present, out=values[row])
            available[row] = present
            effective[row] = found
            masses[row] = mass
            sources[row] = np.count_nonzero(combined, axis=0)
        return Projection(values, available, effective, masses, sources)

    def adjoint(self, upstream: object, valid: object, *, minimum_fraction: float = 0.65) -> np.ndarray:
        """固定对齐概率时，计算投影相对于后期数据的转置算子。"""
        direction = as_numeric(upstream, "前期网格梯度", 2)
        observed = np.asarray(valid)
        require(observed.dtype.kind == "b", "后期掩码须为布尔数组")
        require(observed.shape == (self.band.right_count, direction.shape[1])
                and direction.shape[0] == self.band.left_count
                and 1 <= direction.shape[1] <= 1024, "投影梯度坐标不匹配")
        require(bool(np.isfinite(direction).all() and (np.abs(direction) <= 1e9).all()), "投影梯度超出有限范围")
        cutoff = real(minimum_fraction, "最小支持比例", 0, 1)
        result = np.zeros(observed.shape)
        for span in self.band:
            weights = self.probabilities[span.bucket]
            contributions = weights[:, None] * observed[span.columns]
            totals = contributions.sum(axis=0)
            permitted = (totals > 0) & (totals >= cutoff * weights.sum() - 1e-14)
            factor = np.zeros(direction.shape[1])
            np.divide(direction[span.row], totals, where=permitted, out=factor)
            result[span.columns] += contributions * factor
        return result


@dataclass(frozen=True, slots=True)
class Boundary:
    lower: float
    upper: float
    i: int
    j: int
    center: float


def transition(metres: object, scores: object, good: object,
               threshold: float = 0.5) -> tuple[Boundary, ...]:
    pos = as_numeric(metres, "前期位置", 1)
    signal = as_numeric(scores, "结冰概率", 1)
    valid = np.asarray(good)
    require(pos.shape == signal.shape == valid.shape and valid.dtype.kind == "b", "界面坐标尺寸不符")
    require(bool(np.isfinite(pos).all() and (np.diff(pos) > 0).all()), "界面位置须递增")
    live = signal[valid]
    require(bool(np.isfinite(live).all() and ((live >= 0) & (live <= 1)).all()), "结冰概率超出范围")
    level = real(threshold, "界面阈值", 0, 1)
    found = []
    for i in range(len(pos) - 1):
        if not valid[i] or not valid[i + 1]:
            continue
        a, b = signal[i], signal[i + 1]
        if (a >= level) == (b >= level):
            continue
        amount = (level - a) / (b - a)
        middle = pos[i] + amount * (pos[i + 1] - pos[i])
        found.append(Boundary(float(pos[i]), float(pos[i+1]), i, i+1, float(middle)))
    return tuple(found)
