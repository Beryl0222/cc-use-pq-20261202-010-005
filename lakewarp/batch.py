"""按结果占用及单次工作峰值处理同一批观测对。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np

from .alignment import Alignment, align
from .calibration import Calibration
from .contracts import Settings, Transect, WorkspaceLimit, integer, name, require
from .corridor import corridor
from .workspace import choose


@dataclass(frozen=True, slots=True, eq=False)
class Pair:
    key: str
    left: Transect
    right: Transect
    settings: Settings = Settings()

    def __post_init__(self) -> None:
        name(self.key, "观测对编号")
        require(isinstance(self.left, Transect) and isinstance(self.right, Transect),
                "观测对须引用已校验观测")
        require(isinstance(self.settings, Settings), "观测对须引用对齐规程")


@dataclass(frozen=True, slots=True)
class Permit:
    key: str
    peak: int
    output: int
    settings: Settings


@dataclass(frozen=True, slots=True)
class Wave:
    indices: tuple[int, ...]
    retained_before: int
    peak: int


@dataclass(frozen=True, slots=True)
class BatchPlan:
    permits: tuple[Permit, ...]
    waves: tuple[Wave, ...]
    budget: int

    def report(self) -> dict:
        return {
            "budget": self.budget,
            "waves": [{"keys": [self.permits[i].key for i in wave.indices],
                       "resident_before": wave.retained_before, "peak": wave.peak}
                      for wave in self.waves],
            "retained": sum(permit.output for permit in self.permits),
        }


def _fit(pair: Pair, calibration: Calibration, remaining: int) -> Permit:
    band = corridor(pair.left, pair.right, pair.settings)
    if not band.contains_endpoints() or np.any(band.starts == band.ends):
        required = 8 * (3 * band.left_count + 1)
        if required > remaining:
            raise WorkspaceLimit(f"观测对 {pair.key} 的空廊道坐标也超出预算")
        return Permit(pair.key, required, required, pair.settings)
    if remaining < 1024:
        raise WorkspaceLimit(f"观测对 {pair.key} 只剩 {remaining} 字节")
    scoped = replace(pair.settings, memory=min(remaining, pair.settings.memory))
    token = choose(band, scoped, len(calibration.channels),
                   len(pair.left.channels), len(pair.right.channels))
    return Permit(pair.key, token.peak_bytes, token.resident_bytes, scoped)


def plan_batch(pairs: tuple[Pair, ...], calibration: Calibration, budget: int, workers: int) -> BatchPlan:
    budget = integer(budget, "批预算", 1024, 2**40)
    workers = integer(workers, "并行份数", 1, 32)
    require(1 <= len(pairs) <= 1024, "一次批处理须有 1 至 1024 对")
    require(len({pair.key for pair in pairs}) == len(pairs), "同批观测对编号重复")
    permits = []
    waves = []
    before = 0
    cursor = 0
    while cursor < len(pairs):
        first = cursor
        active = 0
        while cursor < len(pairs) and cursor - first < workers:
            pair = pairs[cursor]
            calibration.indices(pair.left)
            calibration.indices(pair.right)
            try:
                permit = _fit(pair, calibration, budget - before - active)
            except WorkspaceLimit as exc:
                if cursor == first:
                    raise WorkspaceLimit(f"观测对 {pair.key} 无法按批预算排入: {exc}") from exc
                break
            active += permit.peak
            permits.append(permit)
            cursor += 1
        waves.append(Wave(tuple(range(first, cursor)), before, before + active))
        before += sum(permit.output for permit in permits[first:cursor])
    return BatchPlan(tuple(permits), tuple(waves), budget)


def align_batch(pairs: Iterable[Pair], calibration: Calibration, *, budget: int,
                workers: int = 1) -> tuple[BatchPlan, dict[str, Alignment]]:
    ordered = tuple(pairs)
    plan = plan_batch(ordered, calibration, budget, workers)
    answers: dict[str, Alignment] = {}

    def obtain(index: int) -> Alignment:
        pair = ordered[index]
        return align(pair.left, pair.right, calibration, plan.permits[index].settings)

    if workers == 1:
        for index, pair in enumerate(ordered):
            answers[pair.key] = obtain(index)
        return plan, answers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for wave in plan.waves:
            futures = [pool.submit(obtain, i) for i in wave.indices]
            for i, future in zip(wave.indices, futures, strict=True):
                answers[ordered[i].key] = future.result()
    return plan, answers
