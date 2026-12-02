"""把标定、代价、预算、路径消息和特征梯度接成一次调用。"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .calibration import Calibration, Prepared, prepare
from .contracts import Settings, Transect, require
from .corridor import Corridor, corridor, row_sections
from .cost import FeatureAdjoint, LocalCosts
from .messages import NO_PATH, Row, Suffix, backward, forward, probability, trace
from .posterior import Evidence, Moments
from .workspace import Plan, choose


@dataclass(slots=True, eq=False)
class Alignment:
    status: str
    band: Corridor
    plan: Plan | None
    energy: float | None = None
    posterior: np.ndarray | None = None
    left_gradient: np.ndarray | None = None
    right_gradient: np.ndarray | None = None
    evidence: Evidence | None = None
    path: list[tuple[int, int]] | None = None
    best_energy: float | None = None
    passes: int = 0
    evaluated_cells: int = 0
    reason: str | None = None

    def result(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "energy": self.energy,
            "best_energy": self.best_energy,
            "geometry": self.band.geometry(),
            "workspace": None if self.plan is None else self.plan.document(),
            "evaluated_rows": self.passes,
            "evaluated_cells": self.evaluated_cells,
        }


class ForwardTape:
    def __init__(self, band: Corridor, plan: Plan) -> None:
        self.band = band
        self.plan = plan
        self.checkpoints: dict[int, Row] = {}
        self.state = np.empty(band.cells) if plan.strategy == "full" else None

    def remember(self, i: int, value: Row) -> None:
        if self.state is not None:
            self.state[self.band.span(i).bucket] = value.values
        elif (self.plan.strategy == "checkpoint"
              and (i + 1) % self.plan.interval == 0 and i + 1 < self.band.left_count):
            self.checkpoints[i] = value

    def rows(self, costs: LocalCosts) -> Iterator[tuple[int, Row]]:
        if self.state is not None:
            for i in range(self.band.left_count - 1, -1, -1):
                span = self.band.span(i)
                yield i, Row(span.start, self.state[span.bucket])
            return
        for first, last in reversed(row_sections(self.band, self.plan.interval)):
            prev = self.checkpoints.get(first - 1)
            block = []
            for i in range(first, last):
                span = self.band.span(i)
                local = costs.row(span)
                prev, _ = forward(span, -local.values / costs.settings.temperature, prev, costs.settings)
                block.append(prev)
            for i in range(last - 1, first - 1, -1):
                yield i, block[i - first]


def _reverse(result: Alignment, tape: ForwardTape, costs: LocalCosts, logz: float) -> None:
    cfg = costs.settings
    band = result.band
    if cfg.posterior:
        result.posterior = np.zeros(band.cells)
    adjoint = FeatureAdjoint(costs) if cfg.gradient else None
    moments = Moments(band, costs.right.source.metres, cfg)
    after: Suffix | None = None
    for i, f in tape.rows(costs):
        span = band.span(i)
        local = costs.row(span, derivative=cfg.gradient)
        suffix, same = backward(span, -local.values / cfg.temperature, after, band, cfg)
        probabilities = probability(f, suffix, logz)
        # 首尾是所有可达路径共有的格点。
        if i == 0:
            probabilities[0] = 1.0
        if i == band.left_count - 1:
            probabilities[-1] = 1.0
        if result.posterior is not None:
            result.posterior[span.bucket] = probabilities
        if adjoint is not None:
            assert local.derivative is not None
            adjoint.add(span, probabilities, local.derivative)
        moments.record(span, probabilities, local)
        moments.edges(span, f, after, same, logz)
        after = same
    if adjoint is not None:
        result.left_gradient, result.right_gradient = adjoint.finish()
    result.evidence = moments.finish(logz)


def prepared_align(left: Prepared, right: Prepared, settings: Settings) -> Alignment:
    band = corridor(left.source, right.source, settings)
    if not band.contains_endpoints() or np.any(band.starts == band.ends):
        return Alignment("unreachable", band, None, reason="physical-corridor")
    costs = LocalCosts(left, right, settings)
    plan = choose(band, settings, costs.channels, len(left.source.channels), len(right.source.channels))
    tape = ForwardTape(band, plan)
    directions = np.zeros(band.cells, dtype=np.uint8) if settings.viterbi else None
    previous = optimum = None
    for span in band:
        energy = -costs.row(span).values / settings.temperature
        codes = None if directions is None else directions[span.bucket]
        previous, optimum = forward(span, energy, previous, settings, optimum, codes)
        if np.all(np.isneginf(previous.values)):
            return Alignment("unreachable", band, plan, reason="missing-route",
                             passes=costs.calls, evaluated_cells=costs.examined)
        tape.remember(span.row, previous)
    assert previous is not None
    final = band.right_count - 1
    logz = previous.at(final)
    result = Alignment("aligned", band, plan)
    if logz == NO_PATH:
        result.status = "unreachable"
        result.reason = "missing-endpoint"
    else:
        result.energy = -logz * settings.temperature
        if directions is not None and optimum is not None:
            result.path = trace(band, directions)
            result.best_energy = -optimum.at(final) * settings.temperature
        if settings.needs_backward:
            _reverse(result, tape, costs, logz)
    result.passes = costs.calls
    result.evaluated_cells = costs.examined
    return result


def align(left: Transect, right: Transect, calibration: Calibration | None = None,
          settings: Settings | None = None) -> Alignment:
    require(isinstance(left, Transect) and isinstance(right, Transect), "须提供两次已校验的观测")
    calibration = calibration or Calibration.identity(tuple(dict.fromkeys((*left.channels, *right.channels))))
    return prepared_align(prepare(left, calibration), prepare(right, calibration), settings or Settings())
