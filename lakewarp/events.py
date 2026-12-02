"""用两态路径归约计算穿过观测区间的概率。"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite

import numpy as np

from .calibration import Calibration, prepare
from .contracts import Settings, Transect, exact_keys, integer, name, real, require
from .corridor import Corridor, Span, corridor
from .cost import LocalCosts
from .messages import NO_PATH, Row, add
from .workspace import choose


@dataclass(frozen=True, slots=True)
class Window:
    label: str
    start_row: int
    stop_row: int
    low: float
    high: float

    @classmethod
    def from_json(cls, raw: object) -> Window:
        data = exact_keys(raw, {"label", "start_row", "stop_row", "low", "high"})
        begin = integer(data["start_row"], "区间开始行", 0, 99_999)
        end = integer(data["stop_row"], "区间结束行", begin + 1, 100_000)
        low = real(data["low"], "观测区间下限", -1e8, 1e8)
        high = real(data["high"], "观测区间上限", low, 1e8)
        return cls(name(data["label"], "区间名称"), begin, end, low, high)

    def cells(self, at: Span, axis: np.ndarray) -> np.ndarray:
        if not self.start_row <= at.row < self.stop_row:
            return np.zeros(at.width, dtype=bool)
        right = axis[at.columns]
        return (right >= self.low) & (right <= self.high)


@dataclass(slots=True, eq=False)
class EventTape:
    miss: Row
    hit: Row

    def at(self, column: int) -> tuple[float, float]:
        return self.miss.at(column), self.hit.at(column)


def _advance(at: Span, previous: EventTape | None, scores: np.ndarray, touches: np.ndarray,
             stride: tuple[float, float]) -> EventTape:
    miss, hit = np.full(at.width, NO_PATH), np.full(at.width, NO_PATH)
    up, across = stride
    for k, emission in enumerate(scores):
        if not isfinite(emission):
            continue
        j = k + at.start
        if at.row == 0 and j == 0:
            (hit if touches[k] else miss)[k] = emission
            continue
        before = (NO_PATH, NO_PATH)
        above = before
        if previous is not None:
            before = previous.at(j - 1)
            a, b = previous.at(j)
            above = (a - up, b - up)
        same = ((miss[k-1] - across, hit[k-1] - across) if k else (NO_PATH, NO_PATH))
        m = add(add(before[0], above[0]), same[0])
        h = add(add(before[1], above[1]), same[1])
        if touches[k]:
            hit[k] = emission + add(m, h)
        else:
            miss[k] = emission + m
            hit[k] = emission + h
    return EventTape(Row(at.start, miss), Row(at.start, hit))


def _one(window: Window, costs: LocalCosts, band: Corridor) -> dict:
    config = costs.settings
    addressable = supported = 0
    previous = None
    stride = (config.step_left / config.temperature, config.step_right / config.temperature)
    for at in band:
        touches = window.cells(at, costs.right.source.metres)
        scores = -costs.row(at).values / config.temperature
        addressable += int(np.count_nonzero(touches))
        supported += int(np.count_nonzero(touches & np.isfinite(scores)))
        previous = _advance(at, previous, scores, touches, stride)
    assert previous is not None
    miss, hit = previous.at(band.right_count - 1)
    denominator = add(miss, hit)
    mass = None if denominator == NO_PATH else (0.0 if hit == NO_PATH else exp(min(0, hit-denominator)))
    return {"label": window.label, "corridor_points": addressable, "supported_points": supported,
            "hit_probability": mass, "log_partition": None if denominator == NO_PATH else denominator}


def crossing_probability(left: Transect, right: Transect, calibration: Calibration,
                         settings: Settings, windows: tuple[Window, ...]) -> list[dict]:
    from dataclasses import replace

    require(1 <= len(windows) <= 48 and len({row.label for row in windows}) == len(windows),
            "一次须查询 1 至 48 个不重名的区间")
    require(all(row.stop_row <= left.count for row in windows), "区间行号超出观测")
    cfg = replace(settings, posterior=False, gradient=False, viterbi=False)
    band = corridor(left, right, cfg)
    # 两条滚动状态各保留前一行及当前行，先从预算扣除新增状态。
    extra = band.widest * 24
    require(cfg.memory >= 1024 + extra, "穿越概率状态超出预算")
    choose(band, replace(cfg, memory=cfg.memory-extra), len(calibration.channels),
           len(left.channels), len(right.channels))
    costs = LocalCosts(prepare(left, calibration), prepare(right, calibration), cfg)
    return [_one(window, costs, band) for window in windows]
