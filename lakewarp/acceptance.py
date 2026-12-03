"""离线合成观测的完整验收，从标定到投影和续拟合。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .alignment import align
from .area import AreaDirection, AreaSegment, area_gradient, check_area_gradient, segment_area_loss
from .artifacts import Job, encode, load, replay, save
from .batch import Pair, align_batch
from .diagnostics import Direction, check_adjoint, conservation
from .fieldcheck import evaluate
from .events import Window, crossing_probability
from .learning import Training, read_state, train, write_state
from .sensitivity import Adjustment, directional
from .synthetic import fit_document, winter
from .transport import Transport, transition


def main() -> None:
    sample = winter(count=36)
    right = sample.samples[0].scan
    contract = sample.preferences
    first = Job(sample.anchor, right, sample.calibration, contract)
    second = replace(first, settings=replace(contract, strategy="checkpoint"))
    standard, replayed = first.run(), second.run()
    assert standard.energy is not None and replayed.energy is not None
    assert standard.plan is not None and replayed.plan is not None
    assert (standard.plan.strategy, replayed.plan.strategy) == ("full", "checkpoint")
    assert standard.energy == replayed.energy
    assert np.array_equal(standard.posterior, replayed.posterior)
    assert np.array_equal(standard.left_gradient, replayed.left_gradient)
    assert np.array_equal(standard.right_gradient, replayed.right_gradient)
    assert standard.path == replayed.path
    assert max(conservation(standard)["errors"].values()) < 1e-9
    assert standard.posterior is not None
    side = np.where(sample.anchor.valid, 0.02, 0.0)
    perturbation = Direction(side, np.zeros(right.features.shape))
    assert check_adjoint(sample.anchor, right, sample.calibration, contract, perturbation)["absolute_error"] < 1e-6
    adjustment = Adjustment(temperature=0.1, position_cost=0.2, step_left=-0.1)
    assert directional(sample.anchor, right, sample.calibration, contract, adjustment)["error"] < 1e-6
    scores = evaluate(sample.labels, sample.anchor, right, standard)
    assert scores["coverage"] == 1 and 0 <= scores["score"] <= 1
    windows = (Window("端点", 0, 1, right.metres[0], right.metres[0]),)
    assert crossing_probability(sample.anchor, right, sample.calibration, contract, windows)[0]["hit_probability"] == 1
    caster = Transport.from_alignment(standard)
    projected = caster.project(sample.score, sample.available)
    left_c = np.ones_like(projected.values)
    adjoint = caster.adjoint(left_c, sample.available)
    assert np.isclose(float(np.sum(projected.values)), float(np.sum(adjoint * sample.score)))
    boundaries = transition(sample.anchor.metres, projected.values[:, 0], projected.mask[:, 0])
    assert boundaries
    # 面积回传：前期代表面积 × 映射的后期结冰概率，配合局部人工面积段损失，
    # 核对对两期原始特征与后期有效概率的梯度（含路径分母与跨行列耦合）。
    anchor_metres = sample.anchor.metres
    along = np.empty(sample.anchor.count)
    along[1:-1] = (anchor_metres[2:] - anchor_metres[:-2]) / 2
    along[0] = anchor_metres[1] - anchor_metres[0]
    along[-1] = anchor_metres[-1] - anchor_metres[-2]
    representative_area = along * 18.0
    ice_q = (1 + np.tanh((118.0 - right.metres) / 20.0)) / 2
    ice_valid = np.ones(right.count, dtype=bool)
    ice_valid[right.count // 2] = False
    area_first = area_gradient(sample.anchor, right, sample.calibration, contract,
                                representative_area, ice_q, ice_valid,
                                np.zeros(sample.anchor.count), minimum_fraction=0.6)
    assert area_first.status == "aligned" and area_first.total_area > 0
    third = sample.anchor.count // 3
    segments = (
        AreaSegment(0, third, target=float(area_first.area[:third].sum()) * 0.9),
        AreaSegment(third, 2 * third, target=float(area_first.area[third:2 * third].sum()) * 1.1,
                    weight=2.0),
        AreaSegment(2 * third, sample.anchor.count,
                    target=float(area_first.area[2 * third:].sum())),
    )
    area_loss, area_upstream = segment_area_loss(area_first.area, segments)
    assert area_loss >= 0 and np.isfinite(area_upstream).all()
    area_direction = AreaDirection(
        np.where(sample.anchor.valid, 0.01, 0.0),
        np.where(right.valid, 0.01, 0.0),
        np.where(ice_valid, 0.01, 0.0))
    area_check = check_area_gradient(sample.anchor, right, sample.calibration, contract,
                                      representative_area, ice_q, ice_valid, area_upstream,
                                      area_direction, step=1e-6, minimum_fraction=0.6)
    assert area_check["relative_error"] < 1e-6, area_check
    area_result = area_gradient(sample.anchor, right, sample.calibration, contract,
                                 representative_area, ice_q, ice_valid, area_upstream,
                                 minimum_fraction=0.6)
    assert area_result.left_gradient is not None and area_result.right_gradient is not None
    assert np.isfinite(area_result.probability_gradient).all()
    pairs = tuple(Pair(entry.scan.station, sample.anchor, entry.scan,
                       replace(contract, shift=entry.shift)) for entry in sample.samples)
    plan, answer = align_batch(pairs, sample.calibration, budget=90_000, workers=3)
    assert len(answer) == 3 and all(row.status == "aligned" for row in answer.values())
    assert all(wave.peak <= plan.budget for wave in plan.waves)
    with TemporaryDirectory(prefix="lakewarp-") as folder:
        place = Path(folder)
        artifact = place / "aligned.npz"
        original = save(artifact, second, replayed)
        actual = load(artifact)
        assert original == actual.digest and replay(actual)["consistent"]
        assert actual.cell(0, 0) == 1
        train_input = fit_document(sample)
        train_input["options"] = {"iterations": 2}
        training = Training.from_json(train_input)
        after = train(training)
        state = place / "fit.json"
        write_state(state, after)
        final = train(training, read_state(state, training))
        assert len(final.rounds) == 2 and final.rounds[-1].steps[0].loss < after.rounds[-1].steps[-1].loss
        assert np.array_equal(final.profile.valid, sample.anchor.valid)
    print(encode({"aligned": len(answer), "posterior": "equal", "gradient": "checked",
                  "anchors": len(scores["rows"]), "boundaries": len(boundaries),
                  "area_rows": int(area_result.computable.sum()),
                  "area_gradient_error": area_check["relative_error"],
                  "training_rounds": 2, "artifact": "replayed"}).decode())


if __name__ == "__main__":
    main()
