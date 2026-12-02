"""以物理距离限制允许对齐的采样对，并定义紧凑坐标。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .contracts import Settings, Transect, immutable, require


@dataclass(frozen=True, slots=True)
class Span:
    row: int
    start: int
    end: int
    offset: int

    @property
    def width(self) -> int:
        return self.end - self.start

    def contains(self, column: int) -> bool:
        return self.start <= column < self.end

    @property
    def bucket(self) -> slice:
        return slice(self.offset, self.offset + self.width)

    @property
    def columns(self) -> slice:
        return slice(self.start, self.end)


@dataclass(frozen=True, slots=True, eq=False)
class Corridor:
    starts: np.ndarray
    ends: np.ndarray
    offsets: np.ndarray
    right_count: int

    @property
    def left_count(self) -> int:
        return len(self.starts)

    @property
    def cells(self) -> int:
        return int(self.offsets[-1])

    @property
    def widest(self) -> int:
        return int(np.max(self.ends - self.starts))

    def span(self, i: int) -> Span:
        return Span(i, int(self.starts[i]), int(self.ends[i]), int(self.offsets[i]))

    def __iter__(self) -> Iterator[Span]:
        return (self.span(i) for i in range(self.left_count))

    def contains_endpoints(self) -> bool:
        return self.span(0).contains(0) and self.span(self.left_count - 1).contains(self.right_count - 1)

    def coordinates(self, index: int) -> tuple[int, int]:
        require(0 <= index < self.cells, "对齐格点索引超出范围")
        row = int(np.searchsorted(self.offsets, index, side="right")) - 1
        return row, int(self.starts[row] + index - self.offsets[row])

    def index(self, i: int, j: int) -> int | None:
        span = self.span(i)
        return span.offset + j - span.start if span.contains(j) else None

    def widths(self) -> np.ndarray:
        return self.ends - self.starts

    def pack(self, matrix: np.ndarray) -> np.ndarray:
        require(matrix.shape == (self.left_count, self.right_count), "矩阵与廊道范围不一致")
        flat = np.empty(self.cells, dtype=matrix.dtype)
        for span in self:
            flat[span.bucket] = matrix[span.row, span.columns]
        return flat

    def restore(self, values: np.ndarray, fill: float = 0, *, cell_limit: int = 4_000_000) -> np.ndarray:
        require(values.shape == (self.cells,), "廊道格点数不一致")
        require(self.left_count * self.right_count <= cell_limit, "稠密重建超过调用者允许的格点数")
        matrix = np.full((self.left_count, self.right_count), fill, dtype=values.dtype)
        for span in self:
            matrix[span.row, span.columns] = values[span.bucket]
        return matrix

    def geometry(self) -> dict:
        return {
            "left_count": self.left_count,
            "right_count": self.right_count,
            "cells": self.cells,
            "widest": self.widest,
            "empty_rows": int(np.count_nonzero(self.starts == self.ends)),
            "endpoints": self.contains_endpoints(),
        }


def corridor(left: Transect, right: Transect, settings: Settings) -> Corridor:
    corrected = left.metres + settings.shift
    starts = np.searchsorted(right.metres, corrected - settings.radius, side="left")
    ends = np.searchsorted(right.metres, corrected + settings.radius, side="right")
    offsets = np.empty(len(starts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(ends - starts, dtype=np.int64, out=offsets[1:])
    return Corridor(immutable(starts), immutable(ends), immutable(offsets), right.count)


def row_sections(band: Corridor, interval: int) -> list[tuple[int, int]]:
    return [(start, min(start + interval, band.left_count))
            for start in range(0, band.left_count, interval)]
