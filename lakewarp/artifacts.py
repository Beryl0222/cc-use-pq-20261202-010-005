"""保存和复核对齐制品，同时保留原始输入所用的坐标与标定。"""
from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .alignment import Alignment, align
from .calibration import Calibration
from .contracts import InvalidInput, Settings, Transect, exact_keys, integer, require

MAX_DOCUMENT = 32 * 1024**2
MAX_ARTIFACT = 256 * 1024**2
_STORAGE = {"b": "|b1", "i": "<i8", "f": "<f8"}


def encode(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode()


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        require(key not in result, f"JSON 字段重复: {key}")
        result[key] = value
    return result


def _reject(value: str) -> None:
    raise InvalidInput(f"JSON 数值不可用: {value}")


def decode(raw: bytes) -> object:
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise InvalidInput(f"不能读取 UTF-8 JSON: {exc}") from exc


def file_json(path: Path) -> object:
    with path.open("rb") as stream:
        data = stream.read(MAX_DOCUMENT + 1)
    require(len(data) <= MAX_DOCUMENT, "输入文档太大")
    return decode(data)


def checksum(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def write_atomic(path: Path, writer: Callable) -> None:
    path = path.absolute()
    with tempfile.NamedTemporaryFile(prefix=f".{path.name}.", dir=path.parent,
                                     mode="w+b", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    data = encode(value) + b"\n"
    require(len(data) <= MAX_DOCUMENT, "输出文档太大")
    write_atomic(path, lambda stream: stream.write(data))


@dataclass(frozen=True, slots=True, eq=False)
class Job:
    left: Transect
    right: Transect
    calibration: Calibration
    settings: Settings

    @classmethod
    def from_json(cls, raw: object) -> Job:
        data = exact_keys(raw, {"left", "right"}, {"calibration", "settings"})
        left, right = Transect.from_json(data["left"]), Transect.from_json(data["right"])
        order = tuple(dict.fromkeys((*left.channels, *right.channels)))
        calibration = (Calibration.from_json(data["calibration"]) if "calibration" in data
                       else Calibration.identity(order))
        return cls(left, right, calibration, Settings.from_json(data.get("settings", {})))

    def to_json(self) -> dict:
        return {"left": self.left.to_json(), "right": self.right.to_json(),
                "calibration": self.calibration.to_json(), "settings": asdict(self.settings)}

    def run(self) -> Alignment:
        return align(self.left, self.right, self.calibration, self.settings)


def _array(value: np.ndarray) -> np.ndarray:
    require(value.dtype.kind in _STORAGE, "制品数组必须为布尔、整数或双精度浮点")
    output = np.asarray(value, dtype=_STORAGE[value.dtype.kind], order="C")
    return output


def _arrays(result: Alignment) -> dict[str, np.ndarray]:
    values = {
        "starts": result.band.starts,
        "ends": result.band.ends,
        "offsets": result.band.offsets,
    }
    for key in ("posterior", "left_gradient", "right_gradient", "path"):
        data = getattr(result, key)
        if data is not None:
            values[key] = np.asarray(data)
    if result.evidence is not None:
        for key in ("visited_mass", "distance_mean", "distance_sd", "channel_support",
                    "strongest_column", "right_mass"):
            values[key] = getattr(result.evidence, key)
    return {key: _array(array) for key, array in values.items()}


def _describe(array: np.ndarray) -> dict:
    return {"dtype": array.dtype.str, "shape": list(array.shape),
            "sha256": checksum(array.tobytes(order="C"))}


def _summary(result: Alignment) -> dict:
    info = result.result()
    if result.evidence:
        info["distribution"] = {
            "step_counts": result.evidence.step_counts, "entropy": result.evidence.entropy,
            "expected_energy": result.evidence.expected_energy,
        }
    return info


def save(path: Path, job: Job, answer: Alignment) -> str:
    arrays = _arrays(answer)
    description = {key: _describe(value) for key, value in arrays.items()}
    summary = _summary(answer)
    body = {"schema": 1, "job": job.to_json(), "summary": summary, "arrays": description}
    digest = checksum(encode(body))
    body["digest"] = digest
    header = encode(body)
    require(len(header) <= MAX_DOCUMENT, "制品描述超出限制")
    require(sum(value.nbytes for value in arrays.values()) + len(header) <= MAX_ARTIFACT,
            "制品超出限制")
    def write(stream) -> None:
        with zipfile.ZipFile(stream, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", header)
            for key, value in arrays.items():
                with archive.open(key + ".npy", mode="w") as output:
                    np.lib.format.write_array(output, value, allow_pickle=False)
    write_atomic(path, write)
    return digest


_EXPECTED = {
    "starts", "ends", "offsets", "posterior", "left_gradient", "right_gradient", "path",
    "visited_mass", "distance_mean", "distance_sd", "channel_support", "strongest_column",
    "right_mass",
}


@dataclass(slots=True, eq=False)
class Artifact:
    job: Job
    summary: dict
    matrices: dict[str, np.ndarray]
    digest: str

    def cell(self, row: int, col: int) -> float | None:
        i = integer(row, "前期行号", 0, self.job.left.count - 1)
        j = integer(col, "后期行号", 0, self.job.right.count - 1)
        data = self.matrices
        if "posterior" not in data:
            return None
        if not data["starts"][i] <= j < data["ends"][i]:
            return 0.0
        index = int(data["offsets"][i] + j - data["starts"][i])
        return float(data["posterior"][index])


def _read_npy(payload: bytes, meta: dict) -> np.ndarray:
    expected = exact_keys(meta, {"dtype", "shape", "sha256"})
    shape = expected["shape"]
    require(isinstance(shape, list) and 1 <= len(shape) <= 2, "制品数组级别不符")
    dim = tuple(integer(x, "制品轴长", 0, MAX_ARTIFACT) for x in shape)
    dtype = expected["dtype"]
    require(dtype in _STORAGE.values(), "制品数组类型不符")
    stream = io.BytesIO(payload)
    version = np.lib.format.read_magic(stream)
    require(version in ((1, 0), (2, 0)), "制品数组版本不支持")
    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
              else np.lib.format.read_array_header_2_0)
    header_dim, column_major, header_type = reader(stream, max_header_size=4096)
    require(header_dim == dim and header_type.str == dtype and not column_major,
            "制品数组头部与清单不符")
    size = int(np.prod(dim, dtype=object)) * header_type.itemsize
    require(size == len(payload) - stream.tell(), "制品数组的有效字节数不符")
    array = np.frombuffer(payload, dtype=header_type, count=size // header_type.itemsize,
                          offset=stream.tell()).reshape(dim)
    require(isinstance(array, np.ndarray) and array.shape == dim and array.dtype.str == dtype,
            "数组结构与制品清单不符")
    require(_describe(array) == expected, "制品数组内容指纹不符")
    return array


def _check_geometry(artifact: Artifact) -> None:
    from .corridor import corridor
    band_obj = corridor(artifact.job.left, artifact.job.right, artifact.job.settings)
    arrays = artifact.matrices
    for field in ("starts", "ends", "offsets"):
        require(np.array_equal(arrays[field], getattr(band_obj, field)), "制品坐标与观测不一致")
    require(artifact.summary.get("geometry") == band_obj.geometry(), "制品统计与坐标不一致")
    status = artifact.summary.get("status")
    require(status in ("aligned", "unreachable"), "未知对齐状态")
    options = artifact.job.settings
    channels_left, channels_right = len(artifact.job.left.channels), len(artifact.job.right.channels)
    n, m = band_obj.left_count, band_obj.right_count
    sizes: dict[str, tuple[int, ...]] = {"starts": (n,), "ends": (n,), "offsets": (n+1,)}
    if status == "aligned":
        if options.posterior:
            sizes["posterior"] = (band_obj.cells,)
        if options.gradient:
            sizes.update(left_gradient=(n, channels_left), right_gradient=(m, channels_right))
        if options.needs_backward:
            sizes.update((key, (n,)) for key in ("visited_mass", "distance_mean", "distance_sd",
                                                "channel_support", "strongest_column"))
            sizes["right_mass"] = (m,)
        if options.viterbi:
            count = len(arrays.get("path", ()))
            require(max(n, m) <= count <= n+m-1, "路径步数不合法")
            sizes["path"] = (count, 2)
    require({key: a.shape for key, a in arrays.items()} == sizes, "制品输出与运行配置不一致")


def load(path: Path) -> Artifact:
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            filenames = {entry.filename for entry in entries}
            require(len(entries) == len(filenames) <= len(_EXPECTED)+1
                    and sum(item.file_size for item in entries) <= MAX_ARTIFACT + 16_384,
                    "制品文件过大或存在重复条目")
            require("manifest.json" in filenames and archive.getinfo("manifest.json").file_size <= MAX_DOCUMENT,
                    "制品清单缺失或过大")
            manifest = exact_keys(decode(archive.read("manifest.json")),
                                  {"schema", "digest", "job", "summary", "arrays"})
            digest = manifest.pop("digest")
            require(manifest["schema"] == 1 and digest == checksum(encode(manifest)), "制品清单指纹不符")
            record = manifest["arrays"]
            require(isinstance(record, dict) and {"starts", "ends", "offsets"} <= set(record) <= _EXPECTED,
                    "制品数组清单不符")
            require(filenames == {"manifest.json", *(key + ".npy" for key in record)}, "制品成员不符")
            arrays = {key: _read_npy(archive.read(key + ".npy"), meta) for key, meta in record.items()}
        found = Artifact(Job.from_json(manifest["job"]), manifest["summary"], arrays, digest)
        require(isinstance(found.summary, dict), "制品摘要无法读取")
        _check_geometry(found)
        return found
    except (OSError, zipfile.BadZipFile, TypeError, ValueError, KeyError, EOFError) as exc:
        raise InvalidInput(f"无法读取对齐制品: {exc}") from exc


def replay(file: Artifact) -> dict:
    current = file.job.run()
    old = file.matrices
    regenerated = _arrays(current)
    same_fields = old.keys() == regenerated.keys()
    changed = set(old) ^ set(regenerated)
    for key in old.keys() & regenerated.keys():
        a, b = old[key], regenerated[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            changed.add(key)
            continue
        close = (np.allclose(a, b, rtol=1e-11, atol=1e-12, equal_nan=True)
                 if a.dtype.kind == "f" else np.array_equal(a, b))
        if not close:
            changed.add(key)
    recorded = file.summary
    actual = _summary(current)
    match = (recorded["status"] == actual["status"] and recorded["reason"] == actual["reason"]
             and all(recorded[key] == actual[key] if recorded[key] is None or actual[key] is None
                     else np.isclose(recorded[key], actual[key], rtol=1e-11, atol=1e-12)
                     for key in ("energy", "best_energy")))
    if "distribution" in recorded or "distribution" in actual:
        a, b = recorded.get("distribution"), actual.get("distribution")
        fields = ("diagonal", "left", "right")
        match = bool(match and isinstance(a, dict) and isinstance(b, dict)
                     and np.allclose([a["entropy"], a["expected_energy"], *(a["step_counts"][key] for key in fields)],
                                     [b["entropy"], b["expected_energy"], *(b["step_counts"][key] for key in fields)],
                                     rtol=1e-11, atol=1e-12))
    return {"digest": file.digest, "consistent": bool(same_fields and not changed and match),
            "changed_arrays": sorted(changed), "summary_match": bool(match), "replayed": actual}
