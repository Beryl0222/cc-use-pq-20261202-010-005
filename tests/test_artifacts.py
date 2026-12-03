import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from lakewarp.artifacts import Job, checksum, encode, file_json, load, replay, save, write_atomic
from lakewarp.contracts import InvalidInput
from lakewarp.learning import Training, read_state, train, write_state
from lakewarp.synthetic import example_job, fit_document, winter


class ArtifactTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.file = self.path / "evidence.npz"
        self.job = example_job(count=24)

    def test_saved_summary_arrays_and_replay_bind_real_coordinates(self):
        run = self.job.run()
        original = save(self.file,self.job,run)
        loaded = load(self.file)
        self.assertEqual(original,loaded.digest)
        self.assertEqual(loaded.job.left.to_json(),self.job.left.to_json())
        self.assertEqual(loaded.job.right.to_json(),self.job.right.to_json())
        self.assertEqual(loaded.summary["energy"],run.energy)
        np.testing.assert_array_equal(loaded.matrices["offsets"],run.band.offsets)
        np.testing.assert_array_equal(loaded.matrices["posterior"],run.posterior)
        np.testing.assert_array_equal(loaded.matrices["left_gradient"],run.left_gradient)
        self.assertEqual(loaded.cell(0,0),1)
        self.assertEqual(loaded.cell(0,self.job.right.count-1),0)
        self.assertTrue(replay(loaded)["consistent"])
        self.assertFalse(loaded.matrices["posterior"].flags.writeable)

    def test_archive_rejects_modified_arrays_and_missing_member(self):
        save(self.file,self.job,self.job.run())
        with zipfile.ZipFile(self.file) as archive:
            entries = {key:archive.read(key) for key in archive.namelist()}
        with zipfile.ZipFile(self.path/"missing.npz","w") as archive:
            for key,value in entries.items():
                if key != "starts.npy":
                    archive.writestr(key,value)
        with self.assertRaisesRegex(InvalidInput,"成员"):
            load(self.path/"missing.npz")
        values = bytearray(entries["posterior.npy"])
        values[-1] ^= 1
        entries["posterior.npy"] = bytes(values)
        with zipfile.ZipFile(self.path/"changed.npz","w") as archive:
            for key,value in entries.items():
                archive.writestr(key,value)
        with self.assertRaisesRegex(InvalidInput,"指纹"):
            load(self.path/"changed.npz")

    def test_replay_rejects_summary_mismatch_even_with_updated_digest(self):
        save(self.file,self.job,self.job.run())
        with zipfile.ZipFile(self.file) as archive:
            entries = {key:archive.read(key) for key in archive.namelist()}
        item = json.loads(entries["manifest.json"])
        item.pop("digest")
        item["summary"]["distribution"]["entropy"] += 1
        item["digest"] = checksum(encode(item))
        with zipfile.ZipFile(self.file,"w") as archive:
            for key,value in entries.items():
                archive.writestr(key,encode(item) if key == "manifest.json" else value)
        result = replay(load(self.file))
        self.assertFalse(result["consistent"])
        self.assertFalse(result["summary_match"])
        self.assertEqual(result["changed_arrays"],[])

    def test_failed_rename_path_keeps_previous_document(self):
        target = self.path/"stable"
        target.write_bytes(b"old")
        def fail(stream):
            stream.write(b"partial")
            raise OSError("allocation interrupted")
        with self.assertRaises(OSError):
            write_atomic(target,fail)
        self.assertEqual(target.read_bytes(),b"old")
        self.assertEqual(list(self.path.glob(".stable.*")),[])

    def test_unreachable_archive_can_be_reopened_as_non_result(self):
        job = replace(self.job,settings=replace(self.job.settings,shift=900))
        save(self.file,job,job.run())
        archive = load(self.file)
        self.assertEqual(archive.summary["status"],"unreachable")
        self.assertIsNone(archive.summary["energy"])
        self.assertIsNone(archive.cell(0,0))
        self.assertTrue(replay(archive)["consistent"])

    def test_resume_rejects_changed_contract_and_tampered_profile(self):
        scene = winter(count=17)
        doc = fit_document(scene)
        doc["options"] = {"iterations":1}
        baseline = Training.from_json(doc)
        state = train(baseline)
        out = self.path/"training.json"
        write_state(out,state)
        self.assertEqual(read_state(out,baseline).contract,baseline.fingerprint())
        new = replace(baseline,options=replace(baseline.options,ridge=.27))
        with self.assertRaisesRegex(InvalidInput,"规程与续跑"):
            read_state(out,new)
        payload = file_json(out)
        payload["record"]["profile"]["features"][0][1] = .888
        payload["digest"] = checksum(encode(payload["record"]))
        out.write_bytes(encode(payload))
        with self.assertRaisesRegex(InvalidInput,"轮次记录"):
            read_state(out,baseline)

    def test_cli_actual_json_and_reopen_pipeline(self):
        command = [sys.executable,"-m","lakewarp"]
        def execute(*args):
            result = subprocess.run([*command,*map(str,args)],capture_output=True,text=True,check=True)
            return json.loads(result.stdout)
        outputs = execute("sample",self.path,"--count",20)
        self.assertEqual(set(outputs["files"]),
                         {"pair.json","batch.json","training.json","reference.json",
                          "signal.json","area.json"})
        result = execute("align",self.path/"pair.json",self.file)
        self.assertEqual(result["status"],"aligned")
        inspect = execute("inspect",self.file,"--cell",0,0,"--replay")
        self.assertEqual(inspect["digest"],result["digest"])
        self.assertTrue(inspect["verification"]["consistent"])
        evaluated = execute("evaluate",self.file,self.path/"reference.json")
        self.assertEqual(evaluated["current"]["coverage"],1)
        projected = execute("project",self.file,self.path/"signal.json",self.path/"mapped.json","--boundary",0)
        self.assertGreater(projected["available"],10)
        self.assertEqual(file_json(self.path/"mapped.json")["alignment"],result["digest"])
        area = execute("area",self.path/"pair.json",self.path/"area.json",self.path/"area-out.json")
        self.assertIn(area["status"], ("aligned","support-edge"))
        self.assertGreater(area["total_area"],0)
        area_doc = file_json(self.path/"area-out.json")
        self.assertEqual(len(area_doc["arrays"]["left_gradient"]),20)
        self.assertEqual(len(area_doc["arrays"]["right_gradient"]),20)
        self.assertEqual(len(area_doc["arrays"]["probability_gradient"]),20)
        malformed = self.path/"bad.json"
        malformed.write_bytes(b'{"left":0,"left":1,"right":2}')
        failure = subprocess.run([*command,"align",str(malformed),str(self.path/"unused.npz")],
                                 capture_output=True,text=True)
        self.assertEqual(failure.returncode,1)
        self.assertIn("字段重复",json.loads(failure.stderr)["error"])
        self.assertFalse((self.path/"unused.npz").exists())

    def test_batch_publishes_relative_generation_and_keeps_previous_snapshot(self):
        command = [sys.executable, "-m", "lakewarp"]
        place = self.path / "batch-out"
        subprocess.run([*command, "sample", str(self.path), "--count", "18"],
                       capture_output=True, text=True, check=True)
        results = []
        for workers in (1, 2):
            run = subprocess.run([*command, "batch", str(self.path/"batch.json"), str(place),
                                  "--workers", str(workers)], capture_output=True, text=True, check=True)
            saved = json.loads(run.stdout)
            self.assertEqual(file_json(place/"batch-result.json"), saved)
            self.assertEqual([r["status"] for r in saved["pairs"]], ["aligned"]*3)
            results.append(saved)
        for a, b in zip(results[0]["pairs"], results[1]["pairs"], strict=True):
            self.assertNotEqual(a["artifact"], b["artifact"])
            self.assertEqual(load(place/a["artifact"]).summary["energy"],
                             load(place/b["artifact"]).summary["energy"])
