"""合成多期观测与人工定位区间，便于离线体验。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .artifacts import Job
from .calibration import Calibration, fit
from .contracts import Settings, Transect, integer
from .fieldcheck import Anchor, Reference
from .template import Example


@dataclass(frozen=True, slots=True, eq=False)
class LakeSeason:
    anchor: Transect
    samples: tuple[Example, ...]
    calibration: Calibration
    labels: Reference
    preferences: Settings
    score: np.ndarray
    available: np.ndarray


def _observed(metres: np.ndarray, edge: float, rng: np.random.Generator) -> np.ndarray:
    ice = np.tanh((edge - metres) / 23)
    reflectance = 0.3 + 0.21 * ice + 0.035 * np.sin(metres / 16)
    polarization = 0.5 - 0.19 * ice + 0.04 * np.cos(metres / 26)
    texture = 0.4 + 0.15 * np.sin(metres / 13) - 0.10 * ice
    return np.column_stack((reflectance, polarization, texture)) + rng.normal(0, .004, (len(metres), 3))


def winter(seed: int = 85, count: int = 42) -> LakeSeason:
    root = integer(seed, "样本种子", 0, 2**32 - 1)
    size = integer(count, "合成样本长度", 12, 4096)
    rng = np.random.default_rng(root)
    names = ("反射", "偏振", "纹理")
    base = np.linspace(0, 260, size)
    edge = 104.0
    anchor_values = _observed(base, edge, rng)
    anchor_mask = np.ones(anchor_values.shape, dtype=bool)
    anchor_mask[size//5:size//4, 1] = False
    anchor = Transect("初期", names, base, anchor_values, anchor_mask)
    observations = []
    for index, (shift, offset, order) in enumerate((
        (9.0, 18.0, (2, 0, 1)), (12.0, 10.0, (0, 2)), (-8.0, 24.0, (1, 2, 0)),
    ), 1):
        locations = base + shift + 2 * np.sin(base / 49)
        values = _observed(base, edge+offset, rng)[:, order]
        mask = np.ones(values.shape, dtype=bool)
        if len(order) == 3:
            mask[size//3:size//3 + 2, index % len(order)] = False
        scan = Transect(f"复测{index}", tuple(names[j] for j in order), locations, values, mask)
        observations.append(Example(scan, 1.0 + index / 10, shift))
    calibration = fit([anchor, *(row.scan for row in observations)], names)
    first = observations[0].scan
    marks = tuple(Anchor(i, float(first.metres[i]-13), float(first.metres[i]+13))
                  for i in range(0, size, max(1, size // 7)))
    labels = Reference("合成定位", anchor.station, first.station, marks)
    flags = Settings(radius=36, shift=observations[0].shift, min_weight=0.6, gradient=True, viterbi=True)
    score = (1 + np.tanh((122 - base) / 23)) / 2
    available = np.ones((size, 1), dtype=bool)
    available[size//2, 0] = False
    return LakeSeason(anchor, tuple(observations), calibration, labels, flags, score[:, None], available)


def example_job(seed: int = 85, count: int = 42) -> Job:
    scenario = winter(seed, count)
    return Job(scenario.anchor, scenario.samples[0].scan, scenario.calibration, scenario.preferences)


def batch_document(scenario: LakeSeason) -> dict:
    from dataclasses import asdict

    pairs = []
    for example in scenario.samples:
        settings = asdict(scenario.preferences)
        settings["shift"] = example.shift
        pairs.append({"key": example.scan.station, "left": scenario.anchor.to_json(),
                      "right": example.scan.to_json(), "settings": settings})
    return {"pairs": pairs, "calibration": scenario.calibration.to_json()}


def fit_document(scenario: LakeSeason) -> dict:
    return {"anchor": scenario.anchor.to_json(), "calibration": scenario.calibration.to_json(),
            "samples": [{"scan": example.scan.to_json(), "weight": example.weight, "shift": example.shift}
                        for example in scenario.samples]}
