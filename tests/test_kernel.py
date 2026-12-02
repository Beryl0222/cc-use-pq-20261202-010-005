import itertools
import math
import unittest
from dataclasses import replace

import numpy as np

from lakewarp import Calibration, Settings, Transect, align
from lakewarp.calibration import fit, prepare
from lakewarp.contracts import InvalidInput, WorkspaceLimit
from lakewarp.corridor import corridor
from lakewarp.diagnostics import Direction, ablation, blockage, check_adjoint, conservation
from lakewarp.events import Window, crossing_probability
from lakewarp.sensitivity import Adjustment, directional
from lakewarp.synthetic import example_job


def scan(label, distances, features, valid=None, channels=("红", "近红外")):
    data = np.asarray(features)
    return Transect(label, channels, np.asarray(distances), data,
                    np.ones(data.shape, dtype=bool) if valid is None else np.asarray(valid))


def paths(cost, cfg):
    n, m = cost.shape
    def visit(i, j, previous, energy, codes):
        if not (i < n and j < m and np.isfinite(cost[i,j])):
            return
        visited = (*previous, (i,j))
        price = energy + cost[i,j]
        if (i,j) == (n-1,m-1):
            yield visited, price, codes
        for a, b, extra, code in ((1,1,0,0), (1,0,cfg.step_left,1), (0,1,cfg.step_right,2)):
            yield from visit(i+a, j+b, visited, price+extra, (*codes,code))
    return list(visit(0,0,(),0.0,()))


def oracle_cost(left, right, cal, cfg):
    data = np.full((left.count,right.count), np.inf)
    for i,j in itertools.product(range(left.count),range(right.count)):
        r = (right.metres[j] - left.metres[i] - cfg.shift) / cfg.radius
        if abs(r) > 1:
            continue
        seen = []
        for ch, scale, weight in zip(cal.channels, cal.scale, cal.weight, strict=True):
            if ch in left.channels and ch in right.channels:
                a,b = left.channels.index(ch),right.channels.index(ch)
                if left.valid[i,a] and right.valid[j,b]:
                    diff = (left.features[i,a] - right.features[j,b]) / scale
                    loss = cfg.robust_scale**2 * (math.sqrt(1+(diff/cfg.robust_scale)**2)-1)
                    seen.append((weight,loss))
        count = math.fsum(x[0] for x in seen)
        if count >= cfg.min_weight - 1e-14 and count:
            data[i,j] = (math.fsum(w*x for w,x in seen)/count + cfg.missing_cost*(1-count)
                         + cfg.position_cost*r*r)
    return data


def enumerated(left, right, cal, cfg):
    matrix = oracle_cost(left, right, cal, cfg)
    outcomes = paths(matrix, cfg)
    if not outcomes:
        return None
    origin = min(row[1] for row in outcomes)
    weights = np.array([math.exp(-(row[1]-origin)/cfg.temperature) for row in outcomes])
    total = weights.sum()
    expected = np.zeros(matrix.shape)
    steps = np.zeros(3)
    for (route, _, codes), p in zip(outcomes, weights/total, strict=True):
        for i,j in route:
            expected[i,j] += p
        for t in codes:
            steps[t] += p
    return origin-cfg.temperature*math.log(total), expected, steps, outcomes, weights/total


class InputTest(unittest.TestCase):
    def test_missing_is_not_a_numeric_zero(self):
        x = scan("点一", [0, 2], [[0, np.nan], [1, 2]], [[True, False], [True,True]])
        self.assertEqual(x.features[0,1], 0)
        self.assertFalse(x.valid[0,1])
        self.assertEqual(x.to_json()["features"], [[0,None],[1,2]])
        self.assertFalse(x.features.flags.writeable)
        with self.assertRaises(ValueError):
            x.features.setflags(write=True)
        reread = Transect.from_json(x.to_json())
        np.testing.assert_array_equal(reread.valid,x.valid)
        np.testing.assert_array_equal(reread.features,x.features)

    def test_invalid_contracts(self):
        for bad in ([0,0],[1,0],[0,np.inf],[0,1e-9]):
            with self.subTest(bad=bad), self.assertRaises(InvalidInput):
                scan("点",bad,[[0,1],[2,3]])
        with self.assertRaises(InvalidInput):
            scan("点",[0],[[np.nan,1]])
        with self.assertRaises(InvalidInput):
            scan("点",[0],[[0,1]],[[1,0]])
        with self.assertRaises(InvalidInput):
            Settings(temperature=0)
        with self.assertRaises(InvalidInput):
            Settings(memory=True)
        with self.assertRaises(InvalidInput):
            Settings.from_json({"shortcut": 1})
        with self.assertRaises(InvalidInput):
            Transect.from_json({"station":"点","channels":["红"],"metres":[0,1],
                                "features":[[0],[1,2]]})

    def test_label_alignment_fits_masked_data(self):
        a = scan("点一",[0,1,2],[[1,4],[9,3],[5,12]],[[True,True],[False,True],[True,False]])
        b = scan("点二",[0,1],[[6,7],[12,9]],channels=("近红外","红"))
        model = fit((a,b), ("红","近红外","纹理"), min_samples=3)
        expectation = np.array([1,5,7,9])
        self.assertAlmostEqual(model.center[0], expectation.mean())
        self.assertAlmostEqual(model.scale[0], expectation.std(ddof=1))
        self.assertAlmostEqual(model.center[1], np.mean([4,3,6,12]))
        self.assertEqual(model.weight[2],0)
        self.assertEqual(model.samples.tolist(), [4,4,0])
        self.assertEqual(prepare(b,model).mapped.tolist(), [1,0,-1])
        with self.assertRaises(InvalidInput):
            fit((a,a), ("红","近红外"), min_samples=2)
        with self.assertRaises(InvalidInput):
            fit((a,b), ("红","近红外"), min_samples=10)

    def test_band_edges_and_compressed_roundtrip(self):
        a = scan("先",[0,3,11],[[1,1],[1,1],[1,1]])
        b = scan("后",[1,3,6,9,12],[[1,1]]*5)
        band = corridor(a,b,Settings(radius=3,shift=1))
        self.assertEqual(band.starts.tolist(), [0,0,3])
        self.assertEqual(band.ends.tolist(), [2,3,5])
        self.assertEqual(band.offsets.tolist(), [0,2,5,7])
        dense = np.arange(15).reshape(3,5)
        packed = band.pack(dense)
        self.assertEqual(packed.tolist(), [0,1,5,6,7,13,14])
        self.assertEqual(band.coordinates(4), (1,2))
        self.assertIsNone(band.index(2,2))
        self.assertEqual(band.restore(packed,-1).tolist(),
                         [[0,1,-1,-1,-1],[5,6,7,-1,-1],[-1,-1,-1,13,14]])
        with self.assertRaises(InvalidInput):
            band.restore(packed,cell_limit=10)


class KernelTest(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings(radius=3, temperature=0.47, min_weight=0.22, gradient=True, viterbi=True)
        self.a = scan("早",[0,2,4],[[0.1,1.3],[.7,.8],[1.5,2]],
                      [[True,True],[True,False],[True,True]])
        self.b = scan("晚",[0,1,3,4],[[1,0.1],[0.8,0.2],[1.8,1.8],[2,1.1]],
                      [[True,True],[True,True],[False,True],[True,True]],("近红外","红"))
        self.cal = Calibration(("红","近红外"),[1,4],[.7,2],[2,3],[9,8])

    def test_enumeration_verifies_energy_visits_and_step_counts(self):
        origin, counts, strides, routes, _ = enumerated(self.a,self.b,self.cal,self.cfg)
        answer = align(self.a,self.b,self.cal,self.cfg)
        self.assertAlmostEqual(answer.energy, origin,places=12)
        np.testing.assert_allclose(answer.band.restore(answer.posterior),counts,rtol=1e-12,atol=1e-13)
        np.testing.assert_allclose(list(answer.evidence.step_counts.values()),strides,rtol=1e-12)
        self.assertAlmostEqual(answer.best_energy,min(row[1] for row in routes),places=12)
        self.assertIn(tuple(answer.path),[row[0] for row in routes])
        self.assertLess(max(conservation(answer)["errors"].values()),1e-12)

    def test_each_feature_column_matches_unscaled_finite_difference(self):
        base = align(self.a,self.b,self.cal,self.cfg)
        for i,j in itertools.product(range(self.a.count),range(len(self.a.channels))):
            if not self.a.valid[i,j]:
                self.assertEqual(base.left_gradient[i,j], 0)
                continue
            direction = np.zeros_like(self.a.features)
            direction[i,j] = 1
            est = check_adjoint(self.a,self.b,self.cal,self.cfg,Direction(direction,np.zeros_like(self.b.features)))
            self.assertLess(est["absolute_error"], 2e-8)
            self.assertAlmostEqual(est["analytic"],base.left_gradient[i,j],places=12)
        self.assertEqual(base.right_gradient[2,0],0)

    def test_parameter_differentiation_includes_step_energy_and_entropy(self):
        data = directional(self.a,self.b,self.cal,self.cfg,Adjustment(
            temperature=.4,position_cost=.6,missing_cost=-.5,step_left=.3,step_right=.2,robust_scale=.5))
        self.assertLess(data["error"],1e-8)
        self.assertLess(data["components"]["temperature"],0)
        self.assertGreater(data["components"]["missing_cost"],0)
        self.assertGreater(data["components"]["robust_scale"],0)

    def test_band_contains_hole_and_reason_is_unreachable(self):
        old = scan("前",[0,2,4],[[0,1],[0,1],[0,1]],[[True,True],[False,False],[True,True]])
        result = align(old,self.b,self.cal,self.cfg)
        self.assertEqual(result.status,"unreachable")
        self.assertEqual(result.reason,"missing-route")
        self.assertIsNone(result.energy)
        self.assertIsNone(result.posterior)
        proof = blockage(old,self.b,self.cal,self.cfg)
        self.assertEqual(proof["no_supported_candidates"],[1])
        self.assertEqual(proof["first_dead_row"],1)
        self.assertFalse(proof["can_reach_end"])
        missing_end = align(self.a,self.b,self.cal,replace(self.cfg,shift=200))
        self.assertEqual(missing_end.reason,"physical-corridor")
        self.assertIsNone(missing_end.plan)

    def test_checkpoint_matches_full_without_posterior_at_tight_budget(self):
        job = example_job(count=96)
        cfg = replace(job.settings,posterior=False,gradient=True)
        full = replace(job,settings=cfg).run()
        checkpoint = replace(job,settings=replace(cfg,strategy="checkpoint")).run()
        limit = checkpoint.plan.peak_bytes
        self.assertLess(limit,full.plan.peak_bytes)
        low = replace(job,settings=replace(cfg,memory=limit)).run()
        self.assertEqual(low.plan.strategy,"checkpoint")
        self.assertEqual(low.plan.peak_bytes,limit)
        self.assertIsNone(low.posterior)
        self.assertEqual(low.evaluated_cells,3*low.band.cells)
        self.assertEqual(full.evaluated_cells,2*full.band.cells)
        np.testing.assert_array_equal(full.left_gradient,low.left_gradient)
        np.testing.assert_array_equal(full.right_gradient,low.right_gradient)
        with self.assertRaises(WorkspaceLimit):
            replace(job,settings=replace(cfg,memory=limit-1)).run()
        with self.assertRaises(WorkspaceLimit):
            replace(job,settings=replace(cfg,memory=limit,strategy="full")).run()

    def test_path_window_counts_each_crossing_once(self):
        _, visits, _, routes, p = enumerated(self.a,self.b,self.cal,self.cfg)
        windows = (Window("目标",0,2,0,3), Window("部分",1,2,1,1), Window("外部",0,3,40,41))
        results = crossing_probability(self.a,self.b,self.cal,self.cfg,windows)
        for q,row in zip(windows,results,strict=True):
            truth = sum(z for (route,score,codes),z in zip(routes,p,strict=True)
                        if any(q.start_row <= i < q.stop_row and q.low <= self.b.metres[j] <= q.high
                               for i,j in route))
            self.assertAlmostEqual(row["hit_probability"],truth,places=12)
        self.assertAlmostEqual(results[0]["hit_probability"],1)
        self.assertGreater(visits[:2,:3].sum(),1)
        self.assertEqual(results[-1]["corridor_points"],0)

    def test_ablation_distinguishes_failed_channel_exclusion(self):
        result = ablation(self.a,self.b,self.cal,replace(self.cfg,min_weight=.4))
        self.assertEqual(result["baseline"]["status"],"aligned")
        self.assertEqual([x["channel"] for x in result["ablations"]],list(self.cal.channels))
        first, second = result["ablations"]
        self.assertFalse(first["usable"])
        self.assertEqual(first["reason"], "missing-route")
        self.assertIsNone(first["delta"])
        self.assertTrue(second["usable"])
        self.assertGreater(second["delta"], 0)

    def test_unique_cell_zero_gradient_and_finite_small_temperature(self):
        a = scan("一",[0],[[100,-100]])
        b = scan("二",[0],[[100,-100]])
        cfg = replace(self.cfg,temperature=1e-4)
        result = align(a,b,self.cal,cfg)
        self.assertEqual(result.energy,0)
        self.assertEqual(result.best_energy,0)
        self.assertEqual(result.posterior.tolist(),[1])
        self.assertEqual(result.path,[(0,0)])
        self.assertTrue(np.all(result.left_gradient == 0))
        self.assertEqual(result.evidence.entropy,0)
        self.assertEqual(conservation(result)["errors"],dict.fromkeys(
            ("equal_visits","whole_path","left_distance","right_distance"),0))
