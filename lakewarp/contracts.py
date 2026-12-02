"""观测、规程和上游学习器的共有约定。"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Iterable

import numpy as np


class InvalidInput(ValueError):
    """输入不符合数值契约。"""


class WorkspaceLimit(InvalidInput):
    """内存预算内没有满足契约的执行方式。"""


def require(test: bool, message: str) -> None:
    if not test:
        raise InvalidInput(message)


def real(value: object, name: str, lo: float, hi: float) -> float:
    require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_)),
            f"{name} 须为数值")
    result = float(value)
    require(np.isfinite(result) and lo <= result <= hi, f"{name} 超出范围 [{lo}, {hi}]")
    return result


def integer(value: object, name: str, lo: int, hi: int) -> int:
    require(isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)),
            f"{name} 须为整数")
    result = int(value)
    require(lo <= result <= hi, f"{name} 超出范围 [{lo}, {hi}]")
    return result


def name(value: object, label: str) -> str:
    require(isinstance(value, str) and 1 <= len(value) <= 80 and value == value.strip(),
            f"{label} 须为 1 至 80 个非空白起止字符")
    require(all(c.isprintable() for c in value), f"{label} 含不可见字符")
    return value


def tuple_of_names(values: Iterable[str], label: str, limit: int) -> tuple[str, ...]:
    require(not isinstance(values, str), f"{label} 须为名称列表")
    try:
        names = tuple(name(entry, label) for entry in values)
    except TypeError as exc:
        raise InvalidInput(f"{label} 须为名称列表") from exc
    require(1 <= len(names) <= limit and len(set(names)) == len(names),
            f"{label} 长度不符或名称重复")
    return names


def exact_keys(payload: object, required: set[str], optional: set[str] | None = None) -> dict:
    require(isinstance(payload, dict), "须提供 JSON 对象")
    keys = set(payload)
    unknown = keys - required - (optional or set())
    missing = required - keys
    require(not unknown and not missing, f"字段不匹配，缺 {sorted(missing)}，多 {sorted(unknown)}")
    return payload


def as_numeric(value: object, label: str, ndim: int) -> np.ndarray:
    try:
        data = np.asarray(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise InvalidInput(f"{label} 形状不规则") from exc
    require(data.ndim == ndim and data.dtype.kind in "fiu", f"{label} 须为 {ndim} 维实数数组")
    return data


def immutable(value: np.ndarray, dtype=None) -> np.ndarray:
    # 从不可变字节构造，避免调用方重新赋予可写权限。
    a = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True, slots=True, eq=False)
class Transect:
    station: str
    channels: tuple[str, ...]
    metres: np.ndarray
    features: np.ndarray
    valid: np.ndarray

    def __post_init__(self) -> None:
        station = name(self.station, "观测编号")
        channels = tuple_of_names(self.channels, "波段", 32)
        metres = as_numeric(self.metres, "距离", 1)
        features = as_numeric(self.features, "特征", 2)
        valid = np.asarray(self.valid)
        require(1 <= len(metres) <= 100_000, "采样位置数量须在 1 至 100000")
        require(features.shape == (len(metres), len(channels)), "特征矩阵尺寸与距离或波段不同")
        require(valid.dtype.kind == "b" and valid.shape == features.shape, "有效掩码须为同形布尔数组")
        metres = metres.astype(np.float64)
        require(bool(np.isfinite(metres).all() and (np.abs(metres) <= 1e8).all()),
                "距离须为有限的米坐标")
        require(bool((np.diff(metres) >= 1e-6).all()), "采样位置须依距离严格递增")
        present = features[valid]
        require(bool(np.isfinite(present).all() and (np.abs(present) <= 1e6).all()),
                "有效特征须为有限值且绝对值不超过 1000000")
        clean = np.zeros(features.shape, dtype=np.float64)
        clean[valid] = present
        object.__setattr__(self, "station", station)
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "metres", immutable(metres))
        object.__setattr__(self, "features", immutable(clean))
        object.__setattr__(self, "valid", immutable(valid))

    @property
    def count(self) -> int:
        return len(self.metres)

    @classmethod
    def from_json(cls, payload: object) -> Transect:
        data = exact_keys(payload, {"station", "channels", "metres", "features"}, {"valid"})
        entries = data["features"]
        require(isinstance(entries, list) and bool(entries), "features 须为非空列表")
        if "valid" in data:
            return cls(data["station"], data["channels"], data["metres"], entries, data["valid"])
        for row in entries:
            require(isinstance(row, list) and bool(row), "特征行须为非空列表")
        valid = [[v is not None for v in row] for row in entries]
        clean = [[0.0 if v is None else v for v in row] for row in entries]
        return cls(data["station"], data["channels"], data["metres"], clean, valid)

    def to_json(self) -> dict:
        data = self.features.astype(object)
        data[~self.valid] = None
        return {
            "station": self.station,
            "channels": list(self.channels),
            "metres": self.metres.tolist(),
            "features": data.tolist(),
        }


@dataclass(frozen=True, slots=True)
class Settings:
    radius: float = 35.0
    shift: float = 0.0
    temperature: float = 0.7
    min_weight: float = 0.55
    robust_scale: float = 1.5
    missing_cost: float = 0.4
    position_cost: float = 0.15
    step_left: float = 0.25
    step_right: float = 0.25
    memory: int = 64 * 1024 * 1024
    posterior: bool = True
    gradient: bool = False
    viterbi: bool = False
    strategy: str = "auto"

    def __post_init__(self) -> None:
        bounds = {
            "radius": (1e-5, 2e8), "shift": (-2e8, 2e8), "temperature": (1e-4, 1e4),
            "min_weight": (1e-6, 1.0), "robust_scale": (1e-4, 1e3),
            "missing_cost": (0, 1e4), "position_cost": (0, 1e4),
            "step_left": (0, 1e4), "step_right": (0, 1e4),
        }
        for field, (low, high) in bounds.items():
            object.__setattr__(self, field, real(getattr(self, field), field, low, high))
        object.__setattr__(self, "memory", integer(self.memory, "memory", 1024, 2**40))
        require(self.strategy in ("auto", "full", "checkpoint"), "未知执行方式")
        for flag in ("posterior", "gradient", "viterbi"):
            require(isinstance(getattr(self, flag), bool), f"{flag} 须为布尔值")

    @classmethod
    def from_json(cls, raw: object) -> Settings:
        return cls(**exact_keys(raw, set(), set(cls.__dataclass_fields__)))

    @property
    def needs_backward(self) -> bool:
        return self.posterior or self.gradient
