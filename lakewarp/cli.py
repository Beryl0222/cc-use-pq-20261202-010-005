"""观察、对齐制品、学习和人工区间核对的本地入口。"""
from __future__ import annotations

import argparse
import sys
from shutil import rmtree
from tempfile import mkdtemp
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .alignment import Alignment
from .artifacts import Artifact, Job, encode, file_json, load, replay, save, write_json
from .batch import Pair, align_batch
from .calibration import Calibration, fit
from .contracts import InvalidInput, Settings, Transect, exact_keys, integer, require
from .corridor import corridor
from .diagnostics import Direction, ablation, blockage, check_adjoint, conservation
from .fieldcheck import Reference, compare, evaluate
from .events import Window, crossing_probability
from .sensitivity import Adjustment, directional
from .learning import Training, read_state, train, write_state
from .synthetic import area_document, batch_document, fit_document, winter
from .area import area_gradient
from .transport import Transport, transition


def _report(value: dict) -> None:
    print(encode(value).decode())


def _scenario(args: argparse.Namespace) -> int:
    scene = winter(args.seed, args.count)
    args.directory.mkdir(parents=True, exist_ok=True)
    samples = {
        "pair.json": Job(scene.anchor, scene.samples[0].scan, scene.calibration, scene.preferences).to_json(),
        "batch.json": batch_document(scene),
        "training.json": fit_document(scene),
        "reference.json": scene.labels.to_json(),
        "signal.json": {"values": scene.score.tolist(), "valid": scene.available.tolist()},
        "area.json": area_document(scene),
    }
    for key, value in samples.items():
        write_json(args.directory / key, value)
    _report({"directory": str(args.directory), "files": sorted(samples), "kind": "合成数据"})
    return 0


def _align(args: argparse.Namespace) -> int:
    job = Job.from_json(file_json(args.input))
    output = job.run()
    digest = save(args.output, job, output)
    _report({**output.result(), "digest": digest, "artifact": str(args.output)})
    return 0 if output.status == "aligned" else 2


def _train(args: argparse.Namespace) -> int:
    config = Training.from_json(file_json(args.input))
    previous = read_state(args.resume, config) if args.resume else None
    state = train(config, previous)
    write_state(args.output, state)
    _report(state.summary())
    return 0


def _read(args: argparse.Namespace) -> int:
    artifact = load(args.input)
    row = {"digest": artifact.digest, "summary": artifact.summary}
    if args.cell:
        row["cell"] = {"indices": args.cell, "visits": artifact.cell(*args.cell)}
    if args.replay:
        status = replay(artifact)
        row["verification"] = status
    _report(row)
    return 3 if args.replay and not row["verification"]["consistent"] else 0


def _batch(args: argparse.Namespace) -> int:
    doc = exact_keys(file_json(args.input), {"calibration", "pairs"})
    calibration = Calibration.from_json(doc["calibration"])
    require(isinstance(doc["pairs"], list) and 1 <= len(doc["pairs"]) <= 1024, "观测对列表长度不符")
    pairs = []
    for raw in doc["pairs"]:
        record = exact_keys(raw, {"key", "left", "right"}, {"settings"})
        pairs.append(Pair(record["key"], Transect.from_json(record["left"]),
                          Transect.from_json(record["right"]), Settings.from_json(record.get("settings", {}))))
    plan, output = align_batch(pairs, calibration, budget=args.budget, workers=args.workers)
    args.directory.mkdir(parents=True, exist_ok=True)
    generation = Path(mkdtemp(prefix="result-", dir=args.directory))
    manifest = []
    try:
        for index, pair in enumerate(pairs):
            file = generation / f"pair-{index+1:04d}.npz"
            answer = output[pair.key]
            selected = plan.permits[index].settings
            digest = save(file, Job(pair.left, pair.right, calibration, selected), answer)
            manifest.append({"key": pair.key, "artifact": str(file.relative_to(args.directory)),
                             "digest": digest, "status": answer.status, "reason": answer.reason})
        contents = {"plan": plan.report(), "pairs": manifest}
        write_json(args.directory / "batch-result.json", contents)
    except Exception:
        rmtree(generation)
        raise
    _report(contents)
    return 0


def _audit(args: argparse.Namespace) -> int:
    job = Job.from_json(file_json(args.input))
    row = blockage(job.left, job.right, job.calibration, job.settings)
    row["waveband_ablation"] = ablation(job.left, job.right, job.calibration, job.settings)
    run = job.run()
    if run.evidence is not None:
        row["conservation"] = conservation(run)
    if args.direction:
        raw = exact_keys(file_json(args.direction), {"left", "right"})
        survey = Direction(np.asarray(raw["left"]), np.asarray(raw["right"]))
        row["gradient_check"] = check_adjoint(job.left, job.right, job.calibration, job.settings, survey)
    _report(row)
    return 0


def _events(args: argparse.Namespace) -> int:
    job = Job.from_json(file_json(args.input))
    data = file_json(args.windows)
    require(isinstance(data, list) and 1 <= len(data) <= 48, "须给出 1 至 48 个区间")
    windows = tuple(Window.from_json(row) for row in data)
    output = crossing_probability(job.left, job.right, job.calibration, job.settings, windows)
    _report({"left": job.left.station, "right": job.right.station, "windows": output})
    return 0


def _sensitivity(args: argparse.Namespace) -> int:
    job = Job.from_json(file_json(args.input))
    change = Adjustment(**exact_keys(file_json(args.adjustment), set(), set(Adjustment.__dataclass_fields__)))
    _report(directional(job.left, job.right, job.calibration, job.settings, change, args.step))
    return 0


def _recovered(file: Artifact) -> Alignment:
    shape = corridor(file.job.left, file.job.right, file.job.settings)
    return Alignment(file.summary["status"], shape, None, posterior=file.matrices.get("posterior"))


def _evaluate(args: argparse.Namespace) -> int:
    annotation = Reference.from_json(file_json(args.reference))
    first = load(args.input)
    primary = evaluate(annotation, first.job.left, first.job.right, _recovered(first), central=args.central)
    row: dict = {"current": primary}
    if args.compare:
        second = load(args.compare)
        require(first.job.left.to_json() == second.job.left.to_json() and
                first.job.right.to_json() == second.job.right.to_json(), "比较须用同一观测输入")
        result = evaluate(annotation, second.job.left, second.job.right, _recovered(second),
                          central=args.central)
        row.update(other=result, changes=compare(primary, result))
    _report(row)
    return 0


def _project(args: argparse.Namespace) -> int:
    file = load(args.input)
    signal = exact_keys(file_json(args.signal), {"values", "valid"})
    caster = Transport.from_alignment(_recovered(file))
    answer = caster.project(signal["values"], signal["valid"], minimum_fraction=args.fraction)
    size = answer.values.shape[1]
    row = {"values": np.where(answer.mask, answer.values, None).tolist(),
           "effective_mass": answer.effective_mass.tolist(), "mass": answer.total_mass.tolist(),
           "sources": answer.mapped_sources.tolist(),
           "coordinate": file.job.left.metres.tolist(), "alignment": file.digest}
    if args.boundary is not None:
        index = integer(args.boundary, "结冰评分列", 0, size-1)
        row["boundaries"] = [asdict(item) for item in transition(
            file.job.left.metres, answer.values[:, index], answer.mask[:, index])]
    write_json(args.output, row)
    _report({"artifact": str(args.output), "available": int(answer.mask.sum()),
             "observed": int(answer.mask.size), "alignment": file.digest})
    return 0


def _area(args: argparse.Namespace) -> int:
    job = Job.from_json(file_json(args.job))
    raw = exact_keys(file_json(args.input),
                     {"representative_area", "probability", "upstream"},
                     {"probability_valid", "minimum_fraction", "edge_tolerance",
                      "edge_policy"})
    right_count = job.right.count
    probability = np.asarray(raw["probability"], dtype=np.float64)
    if "probability_valid" in raw:
        valid = np.asarray(raw["probability_valid"])
    else:
        valid = np.ones(right_count, dtype=bool)
    result = area_gradient(
        job.left, job.right, job.calibration, job.settings,
        raw["representative_area"], probability, valid, raw["upstream"],
        minimum_fraction=raw.get("minimum_fraction", args.fraction),
        edge_tolerance=raw.get("edge_tolerance", args.edge_tolerance),
        edge_policy=raw.get("edge_policy", args.edge_policy))
    write_json(args.output, result.document())
    summary = result.summary()
    _report({"output": str(args.output), **{k: summary[k] for k in
              ("status", "reason", "total_area", "computable_rows", "left_rows",
               "edge_rows", "ignored_upstream_rows", "workspace",
               "evaluated_cells", "calls", "left_gradient_norm",
               "right_gradient_norm", "probability_gradient_norm")
              if k in summary}})
    if result.status == "unreachable":
        return 2
    return 0


def _cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="湖岸多时相软对齐算子")
    modes = parser.add_subparsers(dest="operation", required=True)
    scenario = modes.add_parser("sample", help="生成合成观测与独立定位区间")
    scenario.add_argument("directory", type=Path)
    scenario.add_argument("--seed", type=int, default=85)
    scenario.add_argument("--count", type=int, default=42)
    scenario.set_defaults(run=_scenario)
    work = modes.add_parser("align", help="对齐一对样带并保存结果")
    work.add_argument("input", type=Path)
    work.add_argument("output", type=Path)
    work.set_defaults(run=_align)
    read = modes.add_parser("inspect", help="检查制品、查询格点或重算")
    read.add_argument("input", type=Path)
    read.add_argument("--cell", nargs=2, type=int)
    read.add_argument("--replay", action="store_true")
    read.set_defaults(run=_read)
    bunch = modes.add_parser("batch", help="按预算处理多对观测")
    bunch.add_argument("input", type=Path)
    bunch.add_argument("directory", type=Path)
    bunch.add_argument("--budget", type=int, default=64 * 1024**2)
    bunch.add_argument("--workers", type=int, default=1)
    bunch.set_defaults(run=_batch)
    learn = modes.add_parser("train", help="拟合模板并保留可续算状态")
    learn.add_argument("input", type=Path)
    learn.add_argument("output", type=Path)
    learn.add_argument("--resume", type=Path)
    learn.set_defaults(run=_train)
    audit = modes.add_parser("audit", help="核对可达性、守恒和梯度")
    audit.add_argument("input", type=Path)
    audit.add_argument("--direction", type=Path)
    audit.set_defaults(run=_audit)
    assess = modes.add_parser("evaluate", help="按独立人工区间评价对齐结果")
    assess.add_argument("input", type=Path)
    assess.add_argument("reference", type=Path)
    assess.add_argument("--compare", type=Path)
    assess.add_argument("--central", type=float, default=0.9)
    assess.set_defaults(run=_evaluate)
    project = modes.add_parser("project", help="将后期资料映射回前期距离坐标")
    project.add_argument("input", type=Path)
    project.add_argument("signal", type=Path)
    project.add_argument("output", type=Path)
    project.add_argument("--fraction", type=float, default=0.65)
    project.add_argument("--boundary", type=int)
    project.set_defaults(run=_project)
    area = modes.add_parser("area", help="按前期代表面积与外部面积梯度回传两期特征梯度")
    area.add_argument("job", type=Path, help="对齐合同 JSON（同 align/audit 输入）")
    area.add_argument("input", type=Path, help="面积输入 JSON：representative_area/probability/upstream 等")
    area.add_argument("output", type=Path, help="输出证据与梯度 JSON")
    area.add_argument("--fraction", type=float, default=0.65, help="投影支持比例门槛")
    area.add_argument("--edge-tolerance", type=float, default=1e-10, help="门槛边缘相对容差")
    area.add_argument("--edge-policy", choices=("active", "raise"), default="active",
                      help="边缘行返回单侧梯度并标记，或直接抛出 SupportEdge")
    area.set_defaults(run=_area)
    events = modes.add_parser("crossing", help="核对穿过指定观测区间的路径概率")
    events.add_argument("input", type=Path)
    events.add_argument("windows", type=Path)
    events.set_defaults(run=_events)
    sensitivity = modes.add_parser("sensitivity", help="核对规程参数的方向导数")
    sensitivity.add_argument("input", type=Path)
    sensitivity.add_argument("adjustment", type=Path)
    sensitivity.add_argument("--step", type=float, default=1e-5)
    sensitivity.set_defaults(run=_sensitivity)
    return parser


def main(argv: list[str] | None = None) -> int:
    options = _cli().parse_args(argv)
    try:
        return options.run(options)
    except (OSError, InvalidInput) as exc:
        print(encode({"error": str(exc)}).decode(), file=sys.stderr)
        return 1
