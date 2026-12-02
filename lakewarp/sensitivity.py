"""在输入掩码及候选格点固定时核对规程及特征的连续导数。"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import fsum

import numpy as np

from .alignment import Alignment, align
from .calibration import Calibration, prepare
from .contracts import Settings, Transect, real, require


@dataclass(frozen=True, slots=True)
class Adjustment:
    temperature: float = 0.0
    position_cost: float = 0.0
    missing_cost: float = 0.0
    step_left: float = 0.0
    step_right: float = 0.0
    robust_scale: float = 0.0


def _scalars(name: str, values: Adjustment) -> tuple[float, ...]:
    return tuple(real(getattr(values, key), f"{name} {key}", -1e8, 1e8)
                 for key in Adjustment.__dataclass_fields__)


def settings_gradient(left: Transect, right: Transect, calibration: Calibration,
                      cfg: Settings, answer: Alignment) -> Adjustment:
    require(answer.posterior is not None and answer.evidence is not None,
            "核对规程梯度需要路径概率")
    first, second = prepare(left, calibration), prepare(right, calibration)
    grad_missing = 0.0
    grad_pos = 0.0
    grad_scale = 0.0
    stripes = answer.band
    require(stripes.left_count == left.count and stripes.right_count == right.count,
            "已保存概率与观测形状不同")
    for at in stripes:
        rows = second.values[at.columns]
        occupied = answer.posterior[at.bucket]
        usable = first.valid[at.row] & second.valid[at.columns]
        weight = calibration.weight * usable
        coverage = np.minimum(1.0, np.sum(weight, axis=1))
        offset = (right.metres[at.columns] - left.metres[at.row] - cfg.shift) / cfg.radius
        grad_missing += float(occupied.dot(1 - coverage))
        grad_pos += float(occupied.dot(offset**2))
        normalized = (first.values[at.row] - rows) / cfg.robust_scale
        radius = np.hypot(normalized, 1)
        # d(s²(hypot(1,r/s)-1))/ds = s*(h-1)^2/h
        with np.errstate(under="ignore"):
            dr = cfg.robust_scale * (radius - 1) * ((radius - 1) / radius)
        positive = coverage > 0
        local = np.zeros(at.width)
        np.divide(np.sum(weight * dr, axis=1), coverage, out=local, where=positive)
        grad_scale += float(occupied.dot(local))
    return Adjustment(-answer.evidence.entropy, grad_pos, grad_missing,
                      answer.evidence.step_counts["left"], answer.evidence.step_counts["right"],
                      grad_scale)


def directional(left: Transect, right: Transect, calibration: Calibration, cfg: Settings,
                change: Adjustment, h: float = 1e-5) -> dict:
    config = replace(cfg, posterior=True, gradient=False, viterbi=False)
    direction = _scalars("扰动", change)
    epsilon = real(h, "差分步长", 1e-9, 0.1)
    fields = tuple(Adjustment.__dataclass_fields__)
    result = align(left, right, calibration, config)
    derivative = settings_gradient(left, right, calibration, config, result)
    numerical = []
    forward = replace(cfg, posterior=False, gradient=False, viterbi=False)
    for sign in (-1, 1):
        alternate = {field: getattr(cfg, field) + sign*epsilon*delta
                     for field, delta in zip(fields, direction, strict=True)}
        result = align(left, right, calibration, replace(forward, **alternate))
        require(result.energy is not None, "扰动规程不能对齐两条观测")
        numerical.append(result.energy)
    analytic = fsum(a*b for a, b in zip(_scalars("解析", derivative), direction, strict=True))
    estimate = (numerical[1] - numerical[0]) / (2*epsilon)
    return {"estimated": estimate, "derivative": analytic, "error": abs(analytic - estimate),
            "components": dict(zip(fields, _scalars("解析", derivative), strict=True))}
