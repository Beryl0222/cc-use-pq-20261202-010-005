"""廊道内的前向、后向及最优路径动态规划。"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log1p

import numpy as np

from .contracts import Settings, require
from .corridor import Corridor, Span

NO_PATH = float("-inf")
NONE, DIAG, LEFT, RIGHT = 0, 1, 2, 3


def add(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if b == NO_PATH:
        return a
    return a + log1p(exp(b - a))


@dataclass(slots=True, eq=False)
class Row:
    start: int
    values: np.ndarray

    def at(self, column: int) -> float:
        j = column - self.start
        return float(self.values[j]) if 0 <= j < len(self.values) else NO_PATH


def _forward_inputs(previous: Row | None, column: int, up: float) -> tuple[float, float]:
    if previous is None:
        return NO_PATH, NO_PATH
    return previous.at(column - 1), previous.at(column) - up


def forward(span: Span, emission: np.ndarray, previous: Row | None, settings: Settings,
            optimum: Row | None = None, directions: np.ndarray | None = None) -> tuple[Row, Row | None]:
    f = np.full(span.width, NO_PATH)
    best = None if directions is None else np.full(span.width, NO_PATH)
    up = settings.step_left / settings.temperature
    across = settings.step_right / settings.temperature
    for k, energy in enumerate(emission):
        if not isfinite(energy):
            continue
        column = span.start + k
        if span.row == 0 and column == 0:
            f[k] = energy
            if best is not None:
                best[k] = energy
            continue
        diagonal, above = _forward_inputs(previous, column, up)
        same = f[k - 1] - across if k else NO_PATH
        f[k] = energy + add(add(diagonal, above), same)
        if best is not None and directions is not None:
            d, u = _forward_inputs(optimum, column, up)
            s = best[k - 1] - across if k else NO_PATH
            # 对角、前一期继续、后一期继续，作为确定的同分次序。
            score, code = max(((d, DIAG), (u, LEFT), (s, RIGHT)), key=lambda item: item[0])
            if score != NO_PATH:
                best[k] = energy + score
                directions[k] = code
    return Row(span.start, f), None if best is None else Row(span.start, best)


@dataclass(slots=True, eq=False)
class Suffix:
    start: int
    incoming: np.ndarray

    def at(self, column: int) -> float:
        j = column - self.start
        return float(self.incoming[j]) if 0 <= j < len(self.incoming) else NO_PATH


def backward(span: Span, emission: np.ndarray, next_row: Suffix | None, band: Corridor,
             settings: Settings) -> tuple[np.ndarray, Suffix]:
    # 后向量不含本格发射代价，避免占用概率计算重复计入同一格。
    suffix = np.full(span.width, NO_PATH)
    incoming = np.full(span.width, NO_PATH)
    up = settings.step_left / settings.temperature
    across = settings.step_right / settings.temperature
    for k in range(span.width - 1, -1, -1):
        energy = emission[k]
        if not isfinite(energy):
            continue
        column = span.start + k
        if span.row == band.left_count - 1 and column == band.right_count - 1:
            suffix[k] = 0.0
        else:
            d = next_row.at(column + 1) if next_row else NO_PATH
            u = next_row.at(column) - up if next_row else NO_PATH
            s = incoming[k + 1] - across if k + 1 < span.width else NO_PATH
            suffix[k] = add(add(d, u), s)
        incoming[k] = energy + suffix[k]
    return suffix, Suffix(span.start, incoming)


def probability(f: Row, suffix: np.ndarray, partition: float) -> np.ndarray:
    return np.exp(np.minimum(0.0, f.values + suffix - partition))


def trace(band: Corridor, directions: np.ndarray) -> list[tuple[int, int]]:
    i, j = band.left_count - 1, band.right_count - 1
    positions = [(i, j)]
    while i or j:
        index = band.index(i, j)
        require(index is not None, "最优路径离开廊道")
        code = int(directions[index])
        require(code in (DIAG, LEFT, RIGHT), "最优路径不连续")
        i -= code in (DIAG, LEFT)
        j -= code in (DIAG, RIGHT)
        positions.append((i, j))
    return positions[::-1]
