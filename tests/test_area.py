import contextlib
import io
import itertools
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from lakewarp import Calibration, Settings, Transect, align
from lakewarp.area import (
    AreaDirection,
    AreaSegment,
    SupportEdge,
    area_extra_bytes,
    area_gradient,
    check_area_gradient,
    segment_area_loss,
)
from lakewarp.artifacts import Job, encode
from lakewarp.cli import main as cli_main
from lakewarp.contracts import InvalidInput, WorkspaceLimit
from lakewarp.corridor import corridor
from lakewarp.synthetic import winter
from lakewarp.transport import Transport

from test_kernel import scan


def small_fixture():
    a = scan("早", [0, 2, 4], [[0.1, 1.3], [.7, .8], [1.5, 2]],
             [[True, True], [True, False], [True, True]])
    b = scan("晚", [0, 1, 3, 4], [[1, 0.1], [0.8, 0.2], [1.8, 1.8], [2, 1.1]],
             [[True, True], [True, True], [False, True], [True, True]],
             ("近红外", "红"))
    cal = Calibration(("红", "近红外"), [1, 4], [.7, 2], [2, 3], [9, 8])
    cfg = Settings(radius=3, temperature=0.47, min_weight=0.22)
    area = np.array([6.0, 6.0, 6.0])
    q = np.array([0.9, 0.2, 0.7, 0.4])
    qv = np.array([True, True, True, False])
    upstream = np.array([0.3, -0.2, 0.5])
    return a, b, cal, cfg, area, q, qv, upstream


def frozen_area_scalar(a, b, cal, cfg, area_w, q, qv, mapped_upstream, frozen_rows,
                       features_left, features_right, q_values):
    """固定支持行集合的面积标量，用于门槛边缘处的单侧差分核对。"""
    left = Transect(a.station, a.channels, a.metres, features_left, a.valid)
    right = Transect(b.station, b.channels, b.metres, features_right, b.valid)
    answer = align(left, right, cal, replace(cfg, posterior=True, gradient=False, viterbi=False))
    if answer.status != "aligned":
        return np.nan
    total = 0.0
    for i in frozen_rows:
        span = answer.band.span(i)
        weights = answer.posterior[span.bucket]
        mask = qv[span.columns]
        mass = float((weights * mask).sum())
        mapped = float((weights * mask * q_values[span.columns]).sum() / mass)
        total += float(mapped_upstream[i]) * mapped
    return total


class AreaGradientTest(unittest.TestCase):
    def setUp(self):
        (self.a, self.b, self.cal, self.cfg, self.area, self.q,
         self.qv, self.up) = small_fixture()

    def test_evidence_matches_transport_and_unsupported_rows_never_enter(self):
        result = area_gradient(self.a, self.b, self.cal, self.cfg, self.area,
                               self.q, self.qv, self.up)
        self.assertEqual(result.status, "aligned")
        self.assertFalse(result.edge.any())
        answer = align(self.a, self.b, self.cal, self.cfg)
        projection = Transport.from_alignment(answer).project(
            self.q[:, None], self.qv[:, None], minimum_fraction=0.65)
        np.testing.assert_array_equal(result.computable, projection.mask[:, 0])
        np.testing.assert_allclose(result.mapped_probability, projection.values[:, 0],
                                   rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(result.effective_mass, projection.effective_mass[:, 0],
                                   rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(result.total_mass, projection.total_mass,
                                   rtol=1e-12, atol=1e-14)
        expected_area = np.where(result.computable, self.area * result.mapped_probability, 0.0)
        np.testing.assert_allclose(result.area, expected_area)
        self.assertAlmostEqual(result.total_area, float(expected_area.sum()), places=12)
        # 第 3 行支持不足：面积为零且其非零外部梯度被强制排除并登记。
        self.assertFalse(result.computable[2])
        self.assertEqual(result.area[2], 0.0)
        self.assertEqual(result.upstream[2], 0.0)
        self.assertEqual(result.ignored_upstream_rows, (2,))
        self.assertAlmostEqual(result.ignored_upstream_mass, abs(self.up[2]))
        # 概率梯度与既有固定概率转置算子在同一上游口径下完全一致。
        linear = Transport(answer.band, answer.posterior).adjoint(
            result.mapped_upstream[:, None], self.qv[:, None], minimum_fraction=0.65)[:, 0]
        np.testing.assert_allclose(result.probability_gradient, linear, rtol=1e-12, atol=1e-14)
        # 原特征坐标形状与失效位零梯度。
        self.assertEqual(result.left_gradient.shape, self.a.features.shape)
        self.assertEqual(result.right_gradient.shape, self.b.features.shape)
        self.assertEqual(result.probability_gradient.shape, self.q.shape)
        self.assertEqual(result.left_gradient[1, 1], 0.0)   # 前期第 2 行近红外缺测
        self.assertEqual(result.right_gradient[2, 0], 0.0)  # 后期第 3 行近红外缺测
        # 完整文档可经库内 JSON 编码（无 NaN）。
        encode(result.document())

    def test_each_feature_and_probability_coordinate_matches_finite_difference(self):
        h = 1e-6
        for i, j in itertools.product(range(self.a.count), range(len(self.a.channels))):
            if not self.a.valid[i, j]:
                continue
            direction = AreaDirection(_unit(self.a.features.shape, i, j),
                                      np.zeros_like(self.b.features),
                                      np.zeros_like(self.q))
            check = check_area_gradient(self.a, self.b, self.cal, self.cfg, self.area,
                                        self.q, self.qv, self.up, direction, step=h)
            self.assertLess(check["absolute_error"], 2e-7,
                            msg=f"left {i} {self.a.channels[j]}: {check}")
            self.assertAlmostEqual(check["analytic"],
                                   float(area_gradient(self.a, self.b, self.cal, self.cfg,
                                                        self.area, self.q, self.qv,
                                                        self.up).left_gradient[i, j]),
                                   places=12)
        for j, k in itertools.product(range(self.b.count), range(len(self.b.channels))):
            if not self.b.valid[j, k]:
                continue
            direction = AreaDirection(np.zeros_like(self.a.features),
                                      _unit(self.b.features.shape, j, k),
                                      np.zeros_like(self.q))
            check = check_area_gradient(self.a, self.b, self.cal, self.cfg, self.area,
                                        self.q, self.qv, self.up, direction, step=h)
            self.assertLess(check["absolute_error"], 2e-7,
                            msg=f"right {j} {self.b.channels[k]}: {check}")
        for j in range(self.b.count):
            if not self.qv[j]:
                continue
            dq = np.zeros_like(self.q)
            dq[j] = 1.0
            check = check_area_gradient(self.a, self.b, self.cal, self.cfg, self.area,
                                        self.q, self.qv, self.up,
                                        AreaDirection(np.zeros_like(self.a.features),
                                                      np.zeros_like(self.b.features), dq),
                                        step=h)
            self.assertLess(check["absolute_error"], 2e-7, msg=f"q {j}: {check}")

    def test_joint_direction_matches_central_difference(self):
        rng = np.random.default_rng(12)
        dl = np.zeros_like(self.a.features)
        dr = np.zeros_like(self.b.features)
        dq = np.zeros_like(self.q)
        dl[self.a.valid] = rng.normal(size=int(self.a.valid.sum()))
        dr[self.b.valid] = rng.normal(size=int(self.b.valid.sum()))
        dq[self.qv] = rng.normal(size=int(self.qv.sum()))
        check = check_area_gradient(self.a, self.b, self.cal, self.cfg, self.area,
                                   self.q, self.qv, self.up,
                                   AreaDirection(dl, dr, dq), step=1e-6)
        self.assertLess(check["absolute_error"], 1e-8)
        self.assertLess(check["relative_error"], 1e-7)

    def test_gradients_add_to_existing_free_energy_gradient(self):
        energy = align(self.a, self.b, self.cal, replace(self.cfg, gradient=True))
        area = area_gradient(self.a, self.b, self.cal, self.cfg, self.area,
                             self.q, self.qv, self.up)
        self.assertIsNotNone(energy.left_gradient)
        combined_left = energy.left_gradient + area.left_gradient
        combined_right = energy.right_gradient + area.right_gradient
        self.assertEqual(combined_left.shape, self.a.features.shape)
        self.assertEqual(combined_right.shape, self.b.features.shape)
        self.assertTrue(np.isfinite(combined_left).all() and np.isfinite(combined_right).all())
        # 联合目标 F_energy + Φ 的方向导数与两部分解析梯度之和一致。
        rng = np.random.default_rng(5)
        dl = np.zeros_like(self.a.features)
        dr = np.zeros_like(self.b.features)
        dl[self.a.valid] = rng.normal(size=int(self.a.valid.sum())) * 0.1
        dr[self.b.valid] = rng.normal(size=int(self.b.valid.sum())) * 0.1
        h = 1e-6
        analytic = float(np.sum(combined_left * dl) + np.sum(combined_right * dr))

        def energy_value(fl, fr):
            aa = Transect(self.a.station, self.a.channels, self.a.metres, fl, self.a.valid)
            bb = Transect(self.b.station, self.b.channels, self.b.metres, fr, self.b.valid)
            return align(aa, bb, self.cal, replace(self.cfg, gradient=False)).energy

        num_e = ((energy_value(self.a.features + h * dl, self.b.features + h * dr)
                  - energy_value(self.a.features - h * dl, self.b.features - h * dr))
                 / (2 * h))
        num_a = ((frozen_area_scalar(self.a, self.b, self.cal, self.cfg, self.area,
                                     self.q, self.qv, area.mapped_upstream,
                                     [0, 1], self.a.features + h * dl,
                                     self.b.features + h * dr, self.q)
                  - frozen_area_scalar(self.a, self.b, self.cal, self.cfg, self.area,
                                       self.q, self.qv, area.mapped_upstream,
                                       [0, 1], self.a.features - h * dl,
                                       self.b.features - h * dr, self.q)) / (2 * h))
        self.assertLess(abs(analytic - (num_e + num_a)), 5e-6)

    def test_gradient_step_fine_tunes_features_against_custom_area_segments(self):
        # 端到端微调回路：自定义局部人工面积段损失 -> 外部梯度 -> 两期特征梯度
        # -> 沿梯度下降更新前期特征，损失应下降（符号与坐标约定的最终核对）。
        zero_up = np.zeros(self.a.count)
        baseline = area_gradient(self.a, self.b, self.cal, self.cfg, self.area,
                                 self.q, self.qv, zero_up)
        segment = AreaSegment(0, 2, target=5.0)
        loss0, upstream = segment_area_loss(baseline.area, (segment,))
        self.assertGreater(baseline.area[:2].sum(), 5.0)
        gradient = area_gradient(self.a, self.b, self.cal, self.cfg, self.area,
                                 self.q, self.qv, upstream)

        def loss_with(left_features):
            moved = Transect(self.a.station, self.a.channels, self.a.metres,
                             left_features, self.a.valid)
            evidence = area_gradient(moved, self.b, self.cal, self.cfg, self.area,
                                     self.q, self.qv, zero_up)
            loss, _ = segment_area_loss(evidence.area, (segment,))
            return loss

        decreases = []
        for rate in (1e-2, 3e-3, 1e-3, 3e-4):
            updated = self.a.features - rate * gradient.left_gradient
            decreases.append(loss0 - loss_with(updated))
        self.assertTrue(max(decreases) > 1e-5, msg=f"梯度步未能降低面积损失: {decreases}")

    def test_support_edge_is_flagged_and_two_branches_are_not_blended(self):
        answer = align(self.a, self.b, self.cal, self.cfg)
        projection = Transport.from_alignment(answer).project(
            self.q[:, None], self.qv[:, None])
        quality = projection.effective_mass[:, 0] / projection.total_mass
        tau_edge = float(quality[1])
        edge = area_gradient(self.a, self.b, self.cal, self.cfg, self.area,
                             self.q, self.qv, self.up, minimum_fraction=tau_edge,
                             edge_tolerance=1e-9)
        self.assertEqual(edge.status, "support-edge")
        self.assertFalse(edge.differentiable)
        self.assertTrue(edge.edge[1])
        self.assertEqual([row.index for row in edge.edge_rows], [1])
        self.assertAlmostEqual(edge.edge_rows[0].margin, 0.0, delta=1e-12)
        with self.assertRaises(SupportEdge) as caught:
            area_gradient(self.a, self.b, self.cal, self.cfg, self.area, self.q,
                          self.qv, self.up, minimum_fraction=tau_edge,
                          edge_tolerance=1e-9, edge_policy="raise")
        self.assertEqual(caught.exception.result.status, "support-edge")
        # 边缘活动分支的梯度与“固定掩码”中心差分一致（单侧导数，非混合）。
        rng = np.random.default_rng(21)
        dl = np.zeros_like(self.a.features)
        dr = np.zeros_like(self.b.features)
        dq = np.zeros_like(self.q)
        dl[self.a.valid] = rng.normal(size=int(self.a.valid.sum()))
        dr[self.b.valid] = rng.normal(size=int(self.b.valid.sum()))
        dq[self.qv] = rng.normal(size=int(self.qv.sum()))
        h = 1e-6
        analytic = float(np.sum(edge.left_gradient * dl)
                        + np.sum(edge.right_gradient * dr)
                        + np.sum(edge.probability_gradient * dq))
        plus = frozen_area_scalar(self.a, self.b, self.cal, self.cfg, self.area,
                                  self.q + h * dq, self.qv, edge.mapped_upstream,
                                  [0, 1], self.a.features + h * dl,
                                  self.b.features + h * dr, self.q + h * dq)
        minus = frozen_area_scalar(self.a, self.b, self.cal, self.cfg, self.area,
                                   self.q - h * dq, self.qv, edge.mapped_upstream,
                                   [0, 1], self.a.features - h * dl,
                                   self.b.features - h * dr, self.q - h * dq)
        numerical = (plus - minus) / (2 * h)
        self.assertLess(abs(analytic - numerical), 2e-6)
        # 门槛另一侧（该行判为不支持）给出不同的梯度，且自身可差分核对。
        off = area_gradient(self.a, self.b, self.cal, self.cfg, self.area,
                            self.q, self.qv, self.up, minimum_fraction=tau_edge + 1e-3)
        self.assertEqual(off.status, "aligned")
        self.assertFalse(off.computable[1])
        self.assertFalse(off.edge.any())
        self.assertFalse(np.allclose(edge.left_gradient, off.left_gradient))
        self.assertFalse(np.allclose(edge.right_gradient, off.right_gradient))
        check = check_area_gradient(self.a, self.b, self.cal, self.cfg, self.area,
                                     self.q, self.qv, self.up,
                                     AreaDirection(dl, dr, dq), step=1e-6,
                                     minimum_fraction=tau_edge + 1e-3)
        self.assertLess(check["absolute_error"], 1e-7)

    def test_invalid_contracts(self):
        with self.assertRaises(InvalidInput):
            area_gradient(self.a, self.b, self.cal, self.cfg, [1, 2], self.q, self.qv, self.up)
        with self.assertRaises(InvalidInput):
            area_gradient(self.a, self.b, self.cal, self.cfg, [-1, 6, 6], self.q, self.qv, self.up)
        with self.assertRaises(InvalidInput):
            area_gradient(self.a, self.b, self.cal, self.cfg, self.area, self.q, self.qv,
                          [1, 2])
        bad_q = self.q.copy()
        bad_q[0] = 1.4
        with self.assertRaises(InvalidInput):
            area_gradient(self.a, self.b, self.cal, self.cfg, self.area, bad_q, self.qv, self.up)
        with self.assertRaises(InvalidInput):
            area_gradient(self.a, self.b, self.cal, self.cfg, self.area, self.q,
                          np.ones(self.q.shape, dtype=int), self.up)
        with self.assertRaises(InvalidInput):
            area_gradient(self.a, self.b, self.cal, self.cfg, self.area, self.q, self.qv,
                          self.up, edge_policy="blend")
        unknown_cal = Calibration.identity(("红",))
        with self.assertRaises(InvalidInput):
            area_gradient(self.a, self.b, unknown_cal, self.cfg, self.area, self.q, self.qv, self.up)

    def test_unreachable_pair_is_reported_without_gradients(self):
        shifted = area_gradient(self.a, self.b, self.cal,
                                replace(self.cfg, shift=200.0), self.area, self.q, self.qv, self.up)
        self.assertEqual(shifted.status, "unreachable")
        self.assertEqual(shifted.reason, "physical-corridor")
        self.assertIsNone(shifted.plan)
        self.assertIsNone(shifted.left_gradient)
        dead_left = scan("前", [0, 2, 4], [[0, 1], [0, 1], [0, 1]],
                         [[True, True], [False, False], [True, True]])
        missing = area_gradient(dead_left, self.b, self.cal, self.cfg, self.area,
                                self.q, self.qv, self.up)
        self.assertEqual(missing.status, "unreachable")
        self.assertEqual(missing.reason, "missing-route")
        self.assertIsNone(missing.left_gradient)


class SegmentAndBudgetTest(unittest.TestCase):
    def _winter_inputs(self, seed=85, count=42, sample_index=0):
        scene = winter(seed=seed, count=count)
        example = scene.samples[sample_index]
        left, right, cal = scene.anchor, example.scan, scene.calibration
        cfg = replace(scene.preferences, gradient=False, viterbi=False, posterior=True)
        metres = left.metres
        lengths = np.empty(left.count)
        lengths[1:-1] = (metres[2:] - metres[:-2]) / 2.0
        lengths[0] = metres[1] - metres[0]
        lengths[-1] = metres[-1] - metres[-2]
        area = lengths * 18.0
        q = (1 + np.tanh((118.0 - right.metres) / 20.0)) / 2.0
        qv = np.ones(right.count, dtype=bool)
        qv[right.count // 2] = False
        rng = np.random.default_rng(seed)
        upstream = rng.normal(0.0, 0.05, left.count)
        return scene, left, right, cal, cfg, area, q, qv, upstream

    def test_checkpoint_and_tight_budget_give_identical_gradients(self):
        _, left, right, cal, cfg, area, q, qv, up = self._winter_inputs()
        full = area_gradient(left, right, cal, cfg, area, q, qv, up)
        self.assertEqual(full.plan.strategy, "full")
        checkpoint = area_gradient(left, right, cal, replace(cfg, strategy="checkpoint"),
                                    area, q, qv, up)
        self.assertEqual(checkpoint.plan.strategy, "checkpoint")
        band = corridor(left, right, cfg)
        extra = area_extra_bytes(band, cal, len(left.channels), len(right.channels),
                                 left.count, right.count)
        tight = area_gradient(left, right, cal,
                              replace(cfg, strategy="checkpoint",
                                      memory=checkpoint.plan.peak_bytes + extra),
                              area, q, qv, up)
        self.assertEqual(tight.plan.strategy, "checkpoint")
        for name, got, ref in (("left", tight.left_gradient, full.left_gradient),
                               ("right", tight.right_gradient, full.right_gradient),
                               ("probability", tight.probability_gradient,
                                full.probability_gradient),
                               ("mapped", tight.mapped_probability, full.mapped_probability),
                               ("area", tight.area, full.area)):
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14, err_msg=name)
        np.testing.assert_array_equal(tight.computable, full.computable)
        with self.assertRaises(WorkspaceLimit):
            area_gradient(left, right, cal, replace(cfg, memory=2048),
                          area, q, qv, up)

    def test_custom_segment_loss_reused_on_another_observation_set(self):
        _, left, right, cal, cfg, area, q, qv, _ = self._winter_inputs(seed=19, count=28, sample_index=1)
        zero_up = np.zeros(left.count)
        first = area_gradient(left, right, cal, cfg, area, q, qv, zero_up,
                              minimum_fraction=0.6)
        self.assertEqual(first.status, "aligned")
        self.assertGreater(first.total_area, 0.0)
        segments = (
            AreaSegment(0, left.count // 3, target=float(first.area[:left.count // 3].sum()) * 0.9),
            AreaSegment(left.count // 3, 2 * left.count // 3,
                        target=float(first.area[left.count // 3:2 * left.count // 3].sum()) * 1.1,
                        weight=2.0),
            AreaSegment(2 * left.count // 3, left.count,
                        target=float(first.area[2 * left.count // 3:].sum())),
        )
        loss, upstream = segment_area_loss(first.area, segments)
        self.assertTrue(np.isfinite(loss) and loss >= 0)
        self.assertEqual(upstream.shape, (left.count,))
        result = area_gradient(left, right, cal, cfg, area, q, qv, upstream,
                               minimum_fraction=0.6)
        self.assertEqual(result.status, "aligned")
        rng = np.random.default_rng(31)
        dl = np.zeros_like(left.features)
        dr = np.zeros_like(right.features)
        dq = np.zeros_like(q)
        dl[left.valid] = rng.normal(size=int(left.valid.sum())) * 0.05
        dr[right.valid] = rng.normal(size=int(right.valid.sum())) * 0.05
        dq[qv] = rng.normal(size=int(qv.sum())) * 0.05
        check = check_area_gradient(left, right, cal, cfg, area, q, qv, upstream,
                                   AreaDirection(dl, dr, dq), step=1e-6,
                                   minimum_fraction=0.6)
        self.assertLess(check["relative_error"], 1e-6, msg=str(check))
        self.assertLess(check["absolute_error"], 1e-3, msg=str(check))
        doc = result.document()
        encode(doc)
        # 区间越界与非法段被拒绝。
        with self.assertRaises(InvalidInput):
            segment_area_loss(first.area, (AreaSegment(0, left.count + 1, target=1.0),))
        with self.assertRaises(InvalidInput):
            AreaSegment(2, 1, target=1.0)

    def test_cli_area_entry_writes_evidence_and_gradients(self):
        scene = winter(seed=85, count=24)
        job = Job(scene.anchor, scene.samples[0].scan, scene.calibration,
                  replace(scene.preferences, gradient=False, viterbi=False))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            job_path = root / "job.json"
            area_path = root / "area.json"
            out_path = root / "area-out.json"
            job_path.write_text(json.dumps(job.to_json(), ensure_ascii=False))
            n, m = scene.anchor.count, scene.samples[0].scan.count
            area_doc = {
                "representative_area": (np.linspace(5.0, 7.0, n) * 12.0).tolist(),
                "probability": (0.5 + 0.4 * np.sin(np.linspace(0, 3, m))).tolist(),
                "probability_valid": [True] * (m - 1) + [False],
                "upstream": np.linspace(-0.02, 0.02, n).tolist(),
            }
            area_path.write_text(json.dumps(area_doc, ensure_ascii=False))
            with contextlib.redirect_stdout(io.StringIO()):
                code = cli_main(["area", str(job_path), str(area_path), str(out_path)])
            self.assertEqual(code, 0)
            payload = json.loads(out_path.read_text())
            self.assertEqual(payload["status"], "aligned")
            self.assertEqual(len(payload["arrays"]["left_gradient"]), n)
            self.assertEqual(len(payload["arrays"]["right_gradient"]), m)
            self.assertEqual(len(payload["arrays"]["probability_gradient"]), m)
            self.assertIn("rows", payload)


def _unit(shape, row, col):
    array = np.zeros(shape, dtype=np.float64)
    array[row, col] = 1.0
    return array


if __name__ == "__main__":
    unittest.main()
