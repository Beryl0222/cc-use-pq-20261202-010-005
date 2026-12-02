"""为有缺测的多波段学习共同位置、尺度和权重。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .contracts import (
    Transect, as_numeric, exact_keys, immutable, integer, real, require, tuple_of_names,
)


@dataclass(frozen=True, slots=True, eq=False)
class Calibration:
    channels: tuple[str, ...]
    center: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    samples: np.ndarray

    def __post_init__(self) -> None:
        channels = tuple_of_names(self.channels, "标定波段", 32)
        size = len(channels)
        center = as_numeric(self.center, "中心值", 1)
        scale = as_numeric(self.scale, "尺度", 1)
        weight = as_numeric(self.weight, "权重", 1)
        samples = as_numeric(self.samples, "样本数", 1)
        require(all(x.shape == (size,) for x in (center, scale, weight, samples)), "标定列数不匹配")
        require(bool(np.isfinite(center).all() and (np.abs(center) <= 1e6).all()), "中心值不合法")
        require(bool(((scale >= 1e-6) & (scale <= 1e7)).all()), "尺度不合法")
        require(bool(np.isfinite(weight).all() and (weight >= 0).all() and (weight <= 1e7).all()),
                "权重须非负且有限")
        total = float(weight.sum())
        require(total > 0, "标定至少须保留一个正权重波段")
        require(bool((samples >= 0).all() and (samples <= 2**53).all()
                     and np.equal(samples, np.floor(samples)).all()), "样本数须为非负整数")
        for field, value in (
            ("center", center), ("scale", scale), ("weight", weight / total), ("samples", samples),
        ):
            object.__setattr__(self, field, immutable(value, np.int64 if field == "samples" else np.float64))
        object.__setattr__(self, "channels", channels)

    @classmethod
    def identity(cls, channels: Iterable[str]) -> Calibration:
        keys = tuple_of_names(channels, "标定波段", 32)
        n = len(keys)
        return cls(keys, np.zeros(n), np.ones(n), np.ones(n), np.zeros(n, dtype=np.int64))

    @classmethod
    def from_json(cls, raw: object) -> Calibration:
        data = exact_keys(raw, {"channels", "center", "scale", "weight", "samples"})
        return cls(**data)

    def to_json(self) -> dict:
        return {
            "channels": list(self.channels),
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "weight": self.weight.tolist(),
            "samples": self.samples.tolist(),
        }

    def indices(self, observed: Transect) -> np.ndarray:
        positions = {channel: index for index, channel in enumerate(observed.channels)}
        unknown = set(positions).difference(self.channels)
        require(not unknown, f"观察 {observed.station} 的标定不认识波段 {sorted(unknown)}")
        return np.array([positions.get(channel, -1) for channel in self.channels], dtype=np.int64)


@dataclass(frozen=True, slots=True, eq=False)
class Prepared:
    source: Transect
    values: np.ndarray
    valid: np.ndarray
    mapped: np.ndarray
    calibration: Calibration

    def scatter(self, gradient: np.ndarray) -> np.ndarray:
        require(gradient.shape == self.values.shape, "梯度与标定坐标不同")
        output = np.zeros(self.source.features.shape)
        active = self.mapped >= 0
        output[:, self.mapped[active]] = gradient[:, active] / self.calibration.scale[active]
        output[~self.source.valid] = 0
        return output


def prepare(scan: Transect, calibration: Calibration) -> Prepared:
    mapped = calibration.indices(scan)
    shape = (scan.count, len(mapped))
    output = np.zeros(shape, dtype=np.float64)
    known = np.zeros(shape, dtype=np.bool_)
    active = mapped >= 0
    known[:, active] = scan.valid[:, mapped[active]]
    output[:, active] = ((scan.features[:, mapped[active]] - calibration.center[active])
                         / calibration.scale[active])
    output[~known] = 0
    return Prepared(scan, immutable(output), immutable(known), immutable(mapped), calibration)


@dataclass(slots=True)
class _Accumulator:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def merge(self, values: np.ndarray) -> None:
        if not values.size:
            return
        count = len(values)
        mean = float(np.mean(values, dtype=np.float64))
        residual = values - mean
        m2 = float(np.dot(residual, residual))
        full = self.n + count
        gap = mean - self.mean
        self.m2 += m2 + gap * gap * self.n * count / full
        self.mean += gap * count / full
        self.n = full


def fit(scans: Iterable[Transect], channels: Iterable[str], *, min_samples: int = 5,
        floor: float = 0.05, priors: dict[str, float] | None = None) -> Calibration:
    order = tuple_of_names(channels, "标定波段", 32)
    lower = real(floor, "尺度下限", 1e-6, 1e6)
    needed = integer(min_samples, "最少样本", 2, 1_000_000)
    priors = priors or {}
    require(set(priors).issubset(order), "先验权重指定了未登记波段")
    prior = np.array([real(priors.get(ch, 1.0), ch, 0, 1e7) for ch in order])
    work = {ch: _Accumulator() for ch in order}
    seen: set[str] = set()
    for scan in scans:
        require(scan.station not in seen, f"标定使用了重复观察 {scan.station}")
        seen.add(scan.station)
        for j, channel in enumerate(scan.channels):
            require(channel in work, f"标定样本带有未登记波段 {channel}")
            work[channel].merge(scan.features[scan.valid[:, j], j])
    counts = np.array([row.n for row in work.values()], dtype=np.int64)
    centers = np.array([row.mean for row in work.values()])
    scales = np.array([
        max(lower, np.sqrt(max(0.0, row.m2) / (row.n - 1))) if row.n >= needed else 1.0
        for row in work.values()
    ])
    prior[counts < needed] = 0
    return Calibration(order, centers, scales, prior, counts)
