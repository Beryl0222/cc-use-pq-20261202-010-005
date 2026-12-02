"""对齐核的数值工作数组预算和行检查点布局。"""
from __future__ import annotations

from dataclasses import dataclass
from math import isqrt

import numpy as np

from .contracts import Settings, WorkspaceLimit
from .corridor import Corridor, row_sections


@dataclass(frozen=True, slots=True)
class Plan:
    strategy: str
    interval: int
    checkpoint_cells: int
    block_cells: int
    resident_bytes: int
    peak_bytes: int
    limit: int
    examined_forward: int

    def document(self) -> dict:
        return {
            "strategy": self.strategy,
            "interval": self.interval,
            "checkpoint_cells": self.checkpoint_cells,
            "block_cells": self.block_cells,
            "resident_bytes": self.resident_bytes,
            "peak_bytes": self.peak_bytes,
            "limit": self.limit,
            "examined_forward": self.examined_forward,
        }


def result_bytes(band: Corridor, settings: Settings, channels: int, left_ch: int, right_ch: int) -> int:
    coordinates = 8 * (3 * band.left_count + 1)
    visits = 8 * band.cells if settings.posterior else 0
    gradients = 8 * (band.left_count * left_ch + band.right_count * right_ch) if settings.gradient else 0
    summaries = 8 * (5 * band.left_count + band.right_count) if settings.needs_backward else 0
    path = 16 * (band.left_count + band.right_count - 1) if settings.viterbi else 0
    return coordinates + visits + gradients + summaries + path


def _scratch(band: Corridor, opts: Settings, channels: int, left_ch: int, right_ch: int) -> int:
    floats_per_cell = 14 + 9 * channels
    mapped = (band.left_count + band.right_count) * channels * 9
    work = band.widest * floats_per_cell * 8 + 3 * mapped
    if opts.gradient:
        work += 8 * (band.left_count + band.right_count) * channels
        work += 8 * (band.left_count * left_ch + band.right_count * right_ch)
    if opts.viterbi:
        work += band.cells
    return work + 1024


def _sizes(band: Corridor, interval: int) -> tuple[int, int]:
    edges = row_sections(band, interval)
    starts = np.array([a for a, _ in edges], dtype=np.int64)
    stops = np.array([b for _, b in edges], dtype=np.int64)
    block_cells = int(np.max(band.offsets[stops] - band.offsets[starts]))
    checkpoint_widths = band.ends[starts[1:] - 1] - band.starts[starts[1:] - 1]
    return int(checkpoint_widths.sum()), block_cells


def _candidate_intervals(count: int) -> list[int]:
    if count <= 128:
        return list(range(1, count + 1))
    root = isqrt(count)
    choices = {1, count, root}
    choices.update(range(max(1, root - 24), min(count, root + 24) + 1))
    span = 1
    while span < count:
        choices.add(span)
        choices.add(min(count, span + span // 2))
        span *= 2
    return sorted(choices)


def choose(band: Corridor, settings: Settings, channels: int, left_ch: int, right_ch: int) -> Plan:
    residence = result_bytes(band, settings, channels, left_ch, right_ch)
    overhead = _scratch(band, settings, channels, left_ch, right_ch) + residence
    if not settings.needs_backward:
        if overhead <= settings.memory:
            return Plan("rolling", 0, 0, 0, residence, overhead, settings.memory, band.cells)
        raise WorkspaceLimit(f"滚动前向需要 {overhead} 字节，预算 {settings.memory}")
    full = overhead + band.cells * 8
    if settings.strategy != "checkpoint" and full <= settings.memory:
        return Plan("full", band.left_count, 0, band.cells, residence, full, settings.memory, band.cells)
    if settings.strategy == "full":
        raise WorkspaceLimit(f"完整前向表需要 {full} 字节，预算 {settings.memory}")
    candidates = []
    for interval in _candidate_intervals(band.left_count):
        checkpoints, block = _sizes(band, interval)
        needed = overhead + 8 * (checkpoints + block)
        # 同一格的前向最多重算一次，回放次序从后向前。
        visits = band.cells * 2
        candidates.append(Plan("checkpoint", interval, checkpoints, block, residence, needed,
                               settings.memory, visits))
    best = min(candidates, key=lambda plan: (plan.peak_bytes, -plan.interval))
    if best.peak_bytes > settings.memory:
        raise WorkspaceLimit(f"当前廊道和输出至少需要 {best.peak_bytes} 字节，预算 {settings.memory}")
    return best
