import unittest
from dataclasses import replace

import numpy as np

from lakewarp import Settings, align
from lakewarp.batch import Pair, align_batch, plan_batch
from lakewarp.contracts import InvalidInput, WorkspaceLimit
from lakewarp.corridor import corridor
from lakewarp.fieldcheck import Anchor, Reference, compare, evaluate, projection_error
from lakewarp.synthetic import example_job, winter
from lakewarp.template import Example, FitOptions, fit_template
from lakewarp.transport import Transport, transition

from test_kernel import scan


class TransportTest(unittest.TestCase):
    def setUp(self):
        a = scan("前",[0,1,2],[[.2,1],[.9,1],[1,3]])
        b = scan("后",[0,1,2,3],[[.2,1],[.7,1],[.9,2],[1,3]])
        self.band = corridor(a,b,Settings(radius=5))
        self.first = a
        self.second = b
        self.visits = np.array([[1,.3,0,0],[0,.6,.4,0],[0,0,.5,1]])

    def test_projection_ignores_masked_payload_and_accounts_multiple_visits(self):
        transport = Transport(self.band,self.band.pack(self.visits))
        signal = [[0,2],[1,5],[2,float("nan")],[3,8]]
        mask = [[True,True],[True,True],[True,False],[True,True]]
        answer = transport.project(signal,mask,minimum_fraction=.7)
        np.testing.assert_allclose(answer.values[:,0],[.3/1.3,1.4,4/1.5])
        self.assertFalse(answer.mask[1,1])
        self.assertEqual(answer.values[1,1],0)
        self.assertAlmostEqual(answer.effective_mass[1,1],.6)
        self.assertAlmostEqual(answer.total_mass[1],1)
        self.assertEqual(answer.mapped_sources[:,1].tolist(),[2,1,1])
        self.assertEqual(answer.mask[:,1].tolist(),[True,False,False])
        full = transport.project(signal,mask,minimum_fraction=.6)
        self.assertTrue(full.mask[1,1])
        self.assertTrue(full.mask[2,1])
        self.assertEqual(full.values[2,1],8)

    def test_transpose_dot_product_and_disallowed_cells(self):
        transport = Transport(self.band,self.band.pack(self.visits))
        direction = np.array([[1.,2.],[2.,3.],[3.,-2.]])
        mask = np.array([[True,True],[True,True],[True,False],[True,True]])
        data = np.arange(8,dtype=float).reshape(4,2)
        output = transport.project(data,mask,minimum_fraction=.7)
        actual = transport.adjoint(direction,mask,minimum_fraction=.7)
        self.assertAlmostEqual(float(np.sum(direction*output.values)),float(np.sum(actual*data)))
        self.assertEqual(actual[2,1],0)
        self.assertEqual(actual[3,1],0)
        with self.assertRaises(InvalidInput):
            transport.adjoint(direction[:2],mask)

    def test_boundary_never_crosses_a_missing_interval(self):
        values = [.8,.1,.8,.4,.2]
        locations = [0.,2.,4.,9.,10.]
        observed = [True,False,True,True,True]
        marks = transition(locations,values,observed)
        self.assertEqual(len(marks),1)
        self.assertEqual((marks[0].i,marks[0].j),(2,3))
        self.assertAlmostEqual(marks[0].center,7.75)
        with self.assertRaises(InvalidInput):
            transition(locations,values,[1,0,1,1,1])
        with self.assertRaises(InvalidInput):
            transition(locations,[1.2,.4,.5,.4,.2],observed)

    def test_evaluation_separates_distance_coverage_and_alignment_status(self):
        answer = align(self.first,self.second,settings=Settings(radius=5,posterior=True))
        markers = Reference("人工","前","后",(Anchor(0,0,0,2),Anchor(2,100,100,1)))
        score = evaluate(markers,self.first,self.second,answer)
        self.assertEqual(score["coverage"],1)
        self.assertEqual(score["outside_corridor"],[2])
        self.assertEqual(score["rows"][1]["probability"],0)
        self.assertGreater(score["rows"][1]["missed_metres"],95)
        unavailable = align(self.first,self.second,settings=Settings(radius=2,shift=80))
        no_result = evaluate(markers,self.first,self.second,unavailable)
        self.assertEqual(no_result["coverage"],0)
        self.assertIsNone(no_result["score"])
        self.assertEqual(no_result["unconditional_score"],0)
        self.assertAlmostEqual(compare(score,no_result)["coverage_delta"],-1)
        self.assertEqual(compare(score,no_result)["rows"][0]["after_status"],"no-path")

    def test_projection_comparison_excludes_cells_missing_in_either_output(self):
        transport = Transport(self.band,self.band.pack(self.visits))
        a = transport.project([[0,1],[1,3],[2,4],[3,5]],[[True,True]]*4)
        b = transport.project([[0,5],[1,7],[2,8],[3,9]],[[True,False]]*4)
        result = projection_error(a,b)
        self.assertEqual(result.counts,(3,0))
        self.assertEqual(result.rms,(0,None))
        self.assertEqual(result.bias,(0,None))


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.sample = winter(count=60)
        sample = self.sample
        self.pairs = tuple(Pair(row.scan.station, sample.anchor,row.scan,
                                replace(sample.preferences,shift=row.shift))
                           for row in sample.samples)

    def test_retained_outputs_limit_later_waves_and_order_is_stable(self):
        first = self.pairs[0]
        answer = align(first.left,first.right,self.sample.calibration,first.settings)
        one = answer.plan.peak_bytes
        kept = answer.plan.resident_bytes
        budget = 2*one + kept
        plan, results = align_batch(self.pairs,self.sample.calibration,budget=budget,workers=3)
        self.assertEqual(len(plan.waves),2)
        self.assertEqual(plan.waves[-1].retained_before,sum(x.output for x in plan.permits[:2]))
        self.assertTrue(all(wave.peak <= budget for wave in plan.waves))
        self.assertEqual(list(results),[p.key for p in self.pairs])
        for entry in self.pairs:
            actual = results[entry.key]
            exact = align(entry.left,entry.right,self.sample.calibration,entry.settings)
            np.testing.assert_array_equal(actual.posterior,exact.posterior)
            np.testing.assert_array_equal(actual.right_gradient,exact.right_gradient)

    def test_too_small_and_duplicate_before_computation(self):
        with self.assertRaises(WorkspaceLimit):
            plan_batch(self.pairs,self.sample.calibration,1024,2)
        with self.assertRaises(InvalidInput):
            plan_batch((self.pairs[0],self.pairs[0]),self.sample.calibration,100_000,2)
        with self.assertRaises(InvalidInput):
            plan_batch(self.pairs,self.sample.calibration,100_000,0)

    def test_physical_failure_keeps_other_valid_result(self):
        first = self.pairs[0]
        other = replace(self.pairs[1],settings=replace(self.pairs[1].settings,shift=1800))
        plan, items = align_batch((other,first),self.sample.calibration,budget=100_000,workers=2)
        self.assertEqual(items[other.key].reason,"physical-corridor")
        self.assertEqual(items[first.key].status,"aligned")
        self.assertLess(plan.permits[0].peak,plan.permits[1].peak)


class FittingTest(unittest.TestCase):
    def test_learning_drops_invalid_pair_without_changing_missing_coordinates(self):
        scenario = winter(count=25)
        bad = Example(scenario.samples[0].scan,1,500)
        rows = (bad,*scenario.samples[1:])
        out = fit_template(scenario.anchor,rows,scenario.calibration,
                           scenario.preferences,FitOptions(iterations=6,minimum=2))
        self.assertEqual(out.excluded,{bad.scan.station:"physical-corridor"})
        self.assertEqual(set(out.examples),{entry.scan.station for entry in rows[1:]})
        self.assertGreater(len(out.history),1)
        self.assertTrue(all(a.loss>b.loss for a,b in zip(out.history,out.history[1:])))
        self.assertEqual(out.profile.channels,scenario.anchor.channels)
        np.testing.assert_array_equal(out.profile.metres,scenario.anchor.metres)
        np.testing.assert_array_equal(out.profile.valid,scenario.anchor.valid)
        self.assertTrue(np.any(out.profile.features != scenario.anchor.features))
        self.assertTrue(np.all(out.profile.features[~out.profile.valid] == 0))
        with self.assertRaises(InvalidInput):
            fit_template(scenario.anchor,rows,scenario.calibration,scenario.preferences,
                         FitOptions(iterations=1,strict=True))

    def test_resume_stays_within_anchor_box_and_matches_continuous_fit(self):
        sample = winter(count=20)
        recipe = FitOptions(iterations=2,max_change=.05)
        stage = fit_template(sample.anchor,sample.samples,sample.calibration,sample.preferences,recipe)
        replay = fit_template(sample.anchor,sample.samples,sample.calibration,sample.preferences,recipe,
                              start=stage.profile)
        full = fit_template(sample.anchor,sample.samples,sample.calibration,sample.preferences,
                            replace(recipe,iterations=4))
        np.testing.assert_array_equal(replay.profile.features,full.profile.features)
        delta = np.abs(replay.profile.features-sample.anchor.features)
        self.assertLessEqual(np.max(delta/sample.calibration.scale),.05000001)
        with self.assertRaises(InvalidInput):
            fit_template(sample.anchor,sample.samples,sample.calibration,sample.preferences,recipe,
                         start=sample.samples[0].scan)

    def test_shared_reference_gradients_are_deterministic_under_sample_order(self):
        scenario = winter(count=18)
        fit = FitOptions(iterations=2)
        a = fit_template(scenario.anchor,scenario.samples,scenario.calibration,scenario.preferences,fit)
        b = fit_template(scenario.anchor,reversed(scenario.samples),scenario.calibration,scenario.preferences,fit)
        self.assertEqual(a.examples,b.examples)
        self.assertEqual(a.history,b.history)
        np.testing.assert_array_equal(a.profile.features,b.profile.features)
