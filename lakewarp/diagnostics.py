"""用可归因的信息核对廊道、梯度和观测质量。"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import fsum

import numpy as np

from .alignment import Alignment, align
from .calibration import Calibration, prepare
from .contracts import Settings, Transect, real, require
from .corridor import corridor
from .cost import LocalCosts


def blockage(left: Transect, right: Transect, calibration: Calibration, settings: Settings) -> dict:
    before, after = prepare(left, calibration), prepare(right, calibration)
    band = corridor(left, right, settings)
    costs = LocalCosts(before, after, settings)
    first_dead = None
    physical = []
    deficient = []
    maximum = []
    reachable_counts = []
    above = set()
    for span in band:
        cell = costs.row(span)
        good = np.isfinite(cell.values)
        if not span.width:
            physical.append(span.row)
        elif not np.any(good):
            deficient.append(span.row)
        maximum.append(float(np.max(cell.coverage)) if span.width else 0.0)
        current = set()
        for relative, permitted in enumerate(good):
            j = span.start + relative
            if permitted and ((span.row == 0 and j == 0) or
                              j - 1 in above or j in above or j - 1 in current):
                current.add(j)
        reachable_counts.append(len(current))
        if not current and first_dead is None:
            first_dead = span.row
        above = current
    return {"geometry": band.geometry(), "no_physical_candidates": physical,
            "no_supported_candidates": deficient, "first_dead_row": first_dead,
            "largest_coverage": maximum, "reachable_cells": reachable_counts,
            "can_reach_end": right.count - 1 in above}


def drop_observations(scan: Transect, keep: object) -> Transect:
    retained = np.asarray(keep)
    require(retained.shape == scan.valid.shape and retained.dtype.kind == "b", "屏蔽矩阵与观测形状不符")
    return Transect(scan.station, scan.channels, scan.metres, scan.features, scan.valid & retained)


def ablation(left: Transect, right: Transect, calibration: Calibration, settings: Settings) -> dict:
    cfg = replace(settings, posterior=False, gradient=False, viterbi=False)
    baseline = align(left, right, calibration, cfg)
    outputs = []
    for i, channel in enumerate(calibration.channels):
        if calibration.weight[i] == 0:
            continue
        masks = []
        for sample in (left, right):
            keep = np.ones(sample.valid.shape, dtype=bool)
            if channel in sample.channels:
                keep[:, sample.channels.index(channel)] = False
            masks.append(drop_observations(sample, keep))
        trial = align(*masks, calibration, cfg)
        outputs.append({
            "channel": channel,
            "usable": trial.status == "aligned",
            "reason": trial.reason,
            "delta": None if baseline.energy is None or trial.energy is None
                     else trial.energy - baseline.energy,
        })
    return {"baseline": baseline.result(), "ablations": outputs}


def conservation(answer: Alignment) -> dict:
    require(answer.status == "aligned" and answer.evidence is not None, "需要对齐分布的证据")
    stats = answer.evidence
    steps = stats.step_counts
    total = fsum(map(float, stats.visited_mass))
    out = {
        "left_visits": total,
        "right_visits": fsum(map(float, stats.right_mass)),
        "steps_plus_start": fsum(steps.values()) + 1,
        "left_advance": steps["diagonal"] + steps["left"],
        "right_advance": steps["diagonal"] + steps["right"],
    }
    errors = {
        "equal_visits": abs(out["left_visits"] - out["right_visits"]),
        "whole_path": abs(out["left_visits"] - out["steps_plus_start"]),
        "left_distance": abs(out["left_advance"] - (answer.band.left_count - 1)),
        "right_distance": abs(out["right_advance"] - (answer.band.right_count - 1)),
    }
    return {"statistics": out, "errors": errors}


@dataclass(frozen=True, slots=True, eq=False)
class Direction:
    left: np.ndarray
    right: np.ndarray

    def checked(self, a: Transect, b: Transect) -> Direction:
        sides = []
        for label, raw, target in (("前期", self.left, a), ("后期", self.right, b)):
            arr = np.asarray(raw)
            require(arr.shape == target.features.shape and arr.dtype.kind in "fiu", f"{label}方向尺寸不匹配")
            require(bool(np.isfinite(arr).all() and (np.abs(arr) <= 1e6).all()), f"{label}扰动方向不合法")
            require(not np.any(arr[~target.valid]), f"{label}缺失格不能施加扰动")
            sides.append(arr.astype(np.float64))
        return Direction(*sides)


def check_adjoint(left: Transect, right: Transect, calibration: Calibration, settings: Settings,
                  direction: Direction, step: float = 1e-5) -> dict:
    dx = direction.checked(left, right)
    h = real(step, "差分步长", 1e-9, 0.1)
    exact = align(left, right, calibration, replace(settings, gradient=True, posterior=False, viterbi=False))
    require(exact.left_gradient is not None and exact.right_gradient is not None, "不可达观测不能核对梯度")
    analytic = float(np.sum(exact.left_gradient * dx.left) + np.sum(exact.right_gradient * dx.right))
    energies = []
    for sign in (-1, 1):
        scans = [Transect(raw.station, raw.channels, raw.metres, raw.features + sign*h*delta, raw.valid)
                 for raw, delta in ((left, dx.left), (right, dx.right))]
        score = align(*scans, calibration, replace(settings, gradient=False, posterior=False, viterbi=False))
        require(score.energy is not None, "扰动后缺失可对齐路径")
        energies.append(score.energy)
    numerical = (energies[1] - energies[0]) / (2*h)
    return {"analytic": analytic, "numerical": numerical,
            "absolute_error": abs(analytic-numerical),
            "relative_error": abs(analytic-numerical) / max(abs(analytic), abs(numerical), 1e-10)}
