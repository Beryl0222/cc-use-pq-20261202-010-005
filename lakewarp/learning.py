"""记录模板拟合合同和分段迭代，避免用旧标定或旧样本继续拟合。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .artifacts import checksum, encode, file_json, write_json
from .calibration import Calibration
from .contracts import Settings, Transect, exact_keys, integer, real, require
from .template import Example, FitOptions, Iteration, fit_template


@dataclass(frozen=True, slots=True, eq=False)
class Training:
    anchor: Transect
    samples: tuple[Example, ...]
    calibration: Calibration
    settings: Settings
    options: FitOptions

    @classmethod
    def from_json(cls, raw: object) -> Training:
        data = exact_keys(raw, {"anchor", "samples", "calibration"}, {"settings", "options"})
        anchor = Transect.from_json(data["anchor"])
        calibration = Calibration.from_json(data["calibration"])
        source = data["samples"]
        require(isinstance(source, list) and 1 <= len(source) <= 512, "拟合样本数不合法")
        samples = []
        for row in source:
            item = exact_keys(row, {"scan"}, {"weight", "shift"})
            samples.append(Example(Transect.from_json(item["scan"]),
                                   item.get("weight", 1), item.get("shift", 0)))
        samples.sort(key=lambda sample: sample.scan.station)
        return cls(anchor, tuple(samples), calibration, Settings.from_json(data.get("settings", {})),
                   FitOptions.from_json(data.get("options", {})))

    def document(self) -> dict:
        return {"anchor": self.anchor.to_json(), "calibration": self.calibration.to_json(),
                "settings": asdict(self.settings), "options": asdict(self.options),
                "samples": [{"scan": item.scan.to_json(), "shift": item.shift, "weight": item.weight}
                            for item in self.samples]}

    def fingerprint(self) -> str:
        return checksum(encode(self.document()))


@dataclass(frozen=True, slots=True)
class Round:
    attempt: int
    stop: str
    steps: tuple[Iteration, ...]
    profile_hash: str

    @classmethod
    def from_json(cls, raw: object) -> Round:
        data = exact_keys(raw, {"attempt", "stop", "steps", "profile_hash"})
        attempt = integer(data["attempt"], "拟合轮", 1, 1000)
        stop = data["stop"]
        require(stop in ("iteration-limit", "stationary", "step-unavailable"), "状态不符")
        require(isinstance(data["steps"], list) and len(data["steps"]) <= 100, "步数不符")
        steps = []
        for i, row in enumerate(data["steps"], 1):
            fields = exact_keys(row, {"number", "loss", "gradient_norm", "rate", "attempts"})
            require(fields["number"] == i, "轮内步数不连续")
            step = Iteration(i, real(fields["loss"], "目标", -1e30, 1e30),
                             real(fields["gradient_norm"], "梯度", 0, 1e30),
                             real(fields["rate"], "步长", 1e-18, 10),
                             integer(fields["attempts"], "尝试次数", 1, 26))
            require(not steps or step.loss <= steps[-1].loss, "记录中的接受损失递增")
            steps.append(step)
        digest = data["profile_hash"]
        require(isinstance(digest, str) and len(digest) == 64 and
                all(c in "0123456789abcdef" for c in digest), "模板指纹格式不合法")
        return cls(attempt, stop, tuple(steps), digest)


@dataclass(frozen=True, slots=True, eq=False)
class TrainingState:
    profile: Transect
    contract: str
    examples: tuple[str, ...]
    excluded: dict[str, str]
    rounds: tuple[Round, ...]

    def document(self) -> dict:
        return {"schema": 1, "profile": self.profile.to_json(), "contract": self.contract,
                "examples": list(self.examples), "excluded": self.excluded,
                "rounds": [asdict(round_) for round_ in self.rounds]}

    def summary(self) -> dict:
        last = self.rounds[-1]
        return {"contract": self.contract, "profile_hash": last.profile_hash, "round": last.attempt,
                "stop": last.stop, "examples": list(self.examples), "excluded": self.excluded,
                "accepted_steps": len(last.steps), "last_loss": last.steps[-1].loss if last.steps else None}


def write_state(path: Path, state: TrainingState) -> None:
    record = state.document()
    write_json(path, {"record": record, "digest": checksum(encode(record))})


def read_state(path: Path, training: Training) -> TrainingState:
    wrapper = exact_keys(file_json(path), {"record", "digest"})
    record = exact_keys(wrapper["record"], {"schema", "contract", "examples", "excluded", "rounds", "profile"})
    require(wrapper["digest"] == checksum(encode(record)) and record["schema"] == 1, "模板状态指纹不符")
    require(record["contract"] == training.fingerprint(), "训练样本、标定或规程与续跑记录不同")
    profile = Transect.from_json(record["profile"])
    samples = {entry.scan.station for entry in training.samples}
    names = record["examples"]
    excluded = record["excluded"]
    require(isinstance(names, list) and all(isinstance(v, str) for v in names)
            and isinstance(excluded, dict) and all(isinstance(v, str) for v in excluded.values()),
            "拟合样本清单格式不符")
    require(set(names).isdisjoint(excluded) and set(names).union(excluded) == samples
            and len(set(names)) == len(names), "拟合样本清单不能对应训练合同")
    row = record["rounds"]
    require(isinstance(row, list) and 1 <= len(row) <= 1000, "拟合轮次不能核对")
    rounds = tuple(Round.from_json(item) for item in row)
    for i, stage in enumerate(rounds, 1):
        require(stage.attempt == i, "轮次编号不连续")
        if i > 1 and stage.steps and rounds[i-2].steps:
            require(stage.steps[0].loss <= rounds[i-2].steps[-1].loss + 1e-12, "轮间目标不一致")
    require(rounds[-1].profile_hash == checksum(encode(profile.to_json())), "最新模板与轮次记录不一致")
    return TrainingState(profile, record["contract"], tuple(names), excluded, rounds)


def train(contract: Training, current: TrainingState | None = None) -> TrainingState:
    digest = contract.fingerprint()
    require(current is None or current.contract == digest, "续拟合使用了另一套参数")
    history = current.rounds if current else ()
    require(len(history) < 1000, "已达拟合轮次上限")
    fitted = fit_template(contract.anchor, contract.samples, contract.calibration, contract.settings,
                          contract.options, None if current is None else current.profile)
    if current:
        require(current.examples == fitted.examples and current.excluded == fitted.excluded, "续跑样本集合改变")
    fingerprint = checksum(encode(fitted.profile.to_json()))
    stage = Round(len(history)+1, fitted.stop, fitted.history, fingerprint)
    return TrainingState(fitted.profile, digest, fitted.examples, fitted.excluded, (*history, stage))
