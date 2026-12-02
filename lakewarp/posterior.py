"""逐行归约对齐概率，输出置信与可解释的用量。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import Settings
from .corridor import Corridor, Span
from .cost import CellRow
from .messages import Row, Suffix


@dataclass(slots=True, eq=False)
class Evidence:
    visited_mass: np.ndarray
    distance_mean: np.ndarray
    distance_sd: np.ndarray
    channel_support: np.ndarray
    strongest_column: np.ndarray
    right_mass: np.ndarray
    step_counts: dict[str, float]
    expected_energy: float
    entropy: float


class Moments:
    def __init__(self, band: Corridor, columns: np.ndarray, config: Settings) -> None:
        self.config = config
        self.columns = columns
        self.mass = np.zeros(band.left_count)
        self.mean = np.full(band.left_count, np.nan)
        self.sd = np.full(band.left_count, np.nan)
        self.coverage = np.zeros(band.left_count)
        self.mode = np.full(band.left_count, -1, dtype=np.int64)
        self.right = np.zeros(band.right_count)
        self.energy = 0.0
        self.steps = np.zeros(3)

    def record(self, at: Span, probabilities: np.ndarray, cell: CellRow) -> None:
        i = at.row
        total = float(np.sum(probabilities))
        self.mass[i] = total
        self.right[at.columns] += probabilities
        matched = probabilities > 0
        if not matched.any():
            return
        coordinates = self.columns[at.columns]
        # 先在局部坐标归约，避开接近浮点上限的地理坐标消差。
        origin = coordinates[0]
        relative = coordinates - origin
        center = np.dot(probabilities, relative) / total
        sigma = np.dot(probabilities, np.square(relative - center)) / total
        self.mean[i] = origin + center
        self.sd[i] = np.sqrt(sigma)
        self.coverage[i] = np.dot(probabilities, cell.coverage) / total
        self.mode[i] = at.start + int(np.argmax(probabilities))
        self.energy += float(np.dot(probabilities[matched], cell.values[matched]))

    def edges(self, at: Span, row: Row, after: Suffix | None, same: Suffix,
              logz: float) -> None:
        settings = self.config
        log_up = settings.step_left / settings.temperature
        log_right = settings.step_right / settings.temperature
        for k in range(at.width):
            f = float(row.values[k])
            if not np.isfinite(f):
                continue
            j = at.start + k
            if after is not None:
                self.steps[0] += np.exp(min(0.0, f + after.at(j + 1) - logz))
                self.steps[1] += np.exp(min(0.0, f + after.at(j) - log_up - logz))
            self.steps[2] += np.exp(min(0.0, f + same.at(j + 1) - log_right - logz))

    def finish(self, logz: float) -> Evidence:
        cfg = self.config
        energy = self.energy + cfg.step_left * self.steps[1] + cfg.step_right * self.steps[2]
        entropy = max(0.0, logz + energy / cfg.temperature)
        steps = dict(zip(("diagonal", "left", "right"), map(float, self.steps)))
        return Evidence(self.mass, self.mean, self.sd, self.coverage, self.mode, self.right, steps,
                        float(energy), entropy)
