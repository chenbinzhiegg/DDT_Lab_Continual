"""Offline tests for A-CL-04; no Isaac Sim or CUDA is used."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import a_cl_04 as cli
from study import PROBE, SPEED, write_json


def make_plan(seed=43):
    return dict(seed=seed, envs=1024, source=80, steps=480, interval=60, smoke=False,
                speed=SPEED, probe=PROBE, legs="scaled-pd", precision=True,
                calibrated=dict(path="runs/calibrated/source/model_80.pt", sha256="a" * 64,
                                seconds=10., iteration=80, weights=[.25, -.30] + [0.] * 9),
                action_filter=[.25, -.30] + [0.] * 9, code="b" * 64,
                ablation="bn_lr", command_min=.5)


def make_checkpoint(iteration=0, source=False, native=False):
    w = torch.full((2,), 99. if source else 1. + iteration)
    norm = torch.zeros(2) if native else torch.full((2,), 7.)
    actor = {"actor.w": w, "obs_normalizer._mean": norm,
             "obs_normalizer._var": torch.ones(2) if native else torch.full((2,), 2.),
             "obs_normalizer._std": torch.ones(2) if native else torch.full((2,), 3.),
             "mlp_encoder.0.running_mean": torch.zeros(2)}
    model = {"actor_teacher_backbone." + k: v.clone() for k, v in actor.items()}
    model.update(std=torch.ones(2), **{"critic.w": torch.full((2,), 3.)})
    return dict(actor=actor, model=model, count=0 if native else 7,
                critic_count=0, optimizer=dict(state={}, param_groups=[dict(lr=1e-5)]),
                k=torch.ones(3), lr=1e-5, iteration=iteration, seconds=float(iteration),
                action_filter=[.25, -.30] + [0.] * 9)


class TestACl04(unittest.TestCase):
    def test_reference_plan_validation(self):
        cli.check_reference_plan(make_plan(), 43)
        for key, value in (("seed", 42), ("steps", 2), ("interval", 1), ("envs", 32),
                           ("ablation", "bn"), ("command_min", 0.), ("action_filter", [0.])):
            with self.subTest(key=key):
                plan = make_plan()
                plan[key] = value
                with self.assertRaises(ValueError):
                    cli.check_reference_plan(plan, 43)
        for key in ("pnn", "refine"):
            plan = make_plan()
            plan[key] = {}
            with self.assertRaises(ValueError):
                cli.check_reference_plan(plan, 43)

    def test_prepare_fresh_smoke_and_exact_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "ROOT", Path(tmp)), \
                patch.object(cli, "import_source") as imported, patch.object(cli, "digest", return_value="c" * 64):
            root = Path(tmp)
            ref = cli.reference(43)
            ref.mkdir(parents=True)
            write_json(ref / "plan.json", make_plan())
            out = cli.run_dir(43, True)
            plan = cli.prepare(out, 43, True)
            self.assertEqual((plan["envs"], plan["steps"], plan["interval"], plan["smoke"]), (32, 2, 1, True))
            self.assertEqual(json.loads((out / "plan.yaml").read_text()), plan)
            self.assertTrue((out / "entry_digest.json").is_file())
            self.assertIn("code", json.loads((out / "plan_diff.json").read_text())["differences"])
            cli.prepare(out, 43, True)
            self.assertEqual(imported.call_count, 2)
            write_json(out / "plan.json", dict(plan, envs=64))
            with self.assertRaises(ValueError):
                cli.prepare(out, 43, True)
            ref42 = cli.reference(42)
            ref42.mkdir(parents=True)
            write_json(ref42 / "plan.json", make_plan(42))
            other = cli.run_dir(42)
            other.mkdir(parents=True)
            (other / "unexpected").write_text("keep")
            with self.assertRaises(ValueError):
                cli.prepare(other, 42)

    def test_worker_exit_code_and_independent_log(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "ROOT", Path(tmp)), \
                patch.object(cli.subprocess, "run", return_value=SimpleNamespace(returncode=7)) as run:
            out = Path(tmp) / "runs/a_cl_04/seed43"
            out.mkdir(parents=True)
            self.assertEqual(cli.run_worker(out, "A_scratch"), 7)
            logs = list((Path(tmp) / "runs/a_cl_04/logs").glob("*.log"))
            self.assertEqual(len(logs), 1)
            self.assertIn("exit_code=7", logs[0].read_text())
            self.assertIn("A_scratch", run.call_args.args[0])
            self.assertEqual(len(list((Path(tmp) / "runs/a_cl_04/logs").glob("*.json"))), 1)

    def test_training_log_must_be_contiguous(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "ROOT", Path(tmp)):
            root = Path(tmp)
            out = root / "runs/a_cl_04/seed43"
            logs = root / "runs/a_cl_04/logs"
            logs.mkdir(parents=True)
            log = logs / "train.log"
            log.write_text("\x1b[1mLearning iteration 0/2\x1b[0m\nLearning iteration 2/2\n")
            meta = dict(command=["python", "-u", str(root / "worker.py"), str(out), "A_scratch"],
                        exit_code=0, log=str(log.relative_to(root)))
            write_json(logs / "train.json", meta)
            with self.assertRaisesRegex(ValueError, "不连续"):
                cli.verify_training_log(out, 2)
            log.write_text("Learning iteration 0/2\nLearning iteration 1/2\n")
            self.assertEqual(cli.verify_training_log(out, 2)["exit_code"], 0)

    def test_checkpoint_initialization_and_bn_audit(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "ROOT", Path(tmp)), \
                patch.object(cli, "verify_training_log", return_value={"exit_code": 0}):
            root = Path(tmp)
            seed = 43
            plan = make_plan(seed)
            ref = cli.reference(seed)
            out = cli.run_dir(seed)
            for folder in (ref, out):
                (folder / "source").mkdir(parents=True)
                (folder / "A_scratch" if folder == out else folder / "A_transfer").mkdir()
                write_json(folder / "plan.json", plan)
                group_dir = folder / ("A_scratch" if folder == out else "A_transfer")
                (group_dir / "env.yaml").write_text("path: " + str(folder) + "\nvalue: same\n")
                (group_dir / "np3o.yaml").write_text("path: " + str(folder) + "\nvalue: same\n")
            source_blob = root / "source_blob.pt"
            torch.save(make_checkpoint(source=True), source_blob)
            digest = cli.sha(source_blob)
            plan["calibrated"]["sha256"] = digest
            for folder in (ref, out):
                write_json(folder / "plan.json", plan)
                (folder / "source/model_80.pt").write_bytes(source_blob.read_bytes())
            torch.save(make_checkpoint(native=True), ref / "A_transfer/model_0.pt")
            target = out / "A_scratch"
            for iteration in (0, 60, 120, 180, 240, 300, 360, 420, 480):
                ck = make_checkpoint(iteration, native=iteration == 0)
                if iteration:
                    ck["count"] = iteration
                    ck["critic_count"] = iteration
                    ck["optimizer"]["state"] = {0: dict(step=iteration)} if iteration else {}
                torch.save(ck, target / f"model_{iteration}.pt")
            write_json(out / "A_scratch.json", dict(iterations=480, resumed=False))
            audit = cli.audit_training(out, seed)
            self.assertEqual(len(audit["checkpoints"]), 9)
            self.assertTrue(audit["native_input_normalization"])
            self.assertTrue(audit["actual_yaml_matches"])
            torch.save(make_checkpoint(60, native=False), target / "model_60.pt")
            with self.assertRaises(ValueError):
                cli.audit_training(out, seed)
            torch.save(make_checkpoint(60, native=True), target / "model_60.pt")
            (target / "model_600.pt").write_bytes((target / "model_60.pt").read_bytes())
            with self.assertRaisesRegex(ValueError, "额外/旧检查点"):
                cli.audit_training(out, seed)

    def test_metrics_area_threshold_and_72_rows(self):
        rows = []
        transfer = []
        for seed in cli.TRAIN_SEEDS:
            for method, destination in (("scratch", rows), ("transfer", transfer)):
                for protocol, eval_seeds, iterations in (
                        ("standard", (10000 + seed,), cli.ITERATIONS),
                        ("heldout", cli.HELD_OUT, cli.VALIDATION_ITERATIONS)):
                    for eval_seed in eval_seeds:
                        for task in ("fast", "flat"):
                            for iteration in iterations:
                                if protocol == "heldout":
                                    offset = cli.HELD_OUT.index(eval_seed)
                                    success = (1., .5, 0.)[offset] if task == "fast" else .125
                                    survival = (.25, .5, .75)[offset] if task == "fast" else .125
                                else:
                                    success = .5 if task == "fast" else 0.
                                    survival = .75
                                destination.append(dict(method=method, train_seed=seed, eval_seed=eval_seed,
                                    protocol=protocol, group="A_scratch" if method == "scratch" else "A_transfer",
                                    task=task, iteration=iteration, seconds=float(iteration), speed=PROBE[task],
                                    trials=64, survival=survival, success=success, mae=.2, mean_speed=1., speed_std=.1))
        self.assertEqual(len(rows), 72)
        self.assertAlmostEqual(cli.normalized_area([r for r in rows if r["train_seed"] == 43
            and r["protocol"] == "standard" and r["task"] == "fast"]), .5)
        self.assertEqual(cli.first_threshold([dict(iteration=60, seconds=12., success=45 / 64)]), (60, 12.))
        self.assertEqual(cli.first_threshold([dict(iteration=60, seconds=12., success=44 / 64)]), (None, None))
        audit = dict(source_seconds=10., runs={str(s): dict(result=dict(trainable=100,
            actor_trainable=90, actor_total=100)) for s in cli.TRAIN_SEEDS})
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "RESULT", Path(tmp)), \
                patch.object(cli, "reference", side_effect=lambda s: Path(tmp) / f"ref{s}"), \
                patch.object(cli, "historical_transfer_rows", return_value=transfer):
            for seed in cli.TRAIN_SEEDS:
                ref = Path(tmp) / f"ref{seed}"
                ref.mkdir()
                write_json(ref / "A_transfer.json", dict(trainable=110, actor_trainable=90, actor_total=100))
            stats = cli.write_reports(rows, audit)
            with (Path(tmp) / "metrics.csv").open(newline="") as file:
                saved = list(csv.DictReader(file))
            with (Path(tmp) / "paired_comparison.csv").open(newline="") as file:
                paired = list(csv.DictReader(file))
            self.assertEqual(len(saved), 72)
            self.assertEqual(len(paired), 72)
            self.assertTrue(all(r["method"] == "scratch" for r in saved))
            self.assertAlmostEqual(stats[43]["transfer"]["area"], .5)
            for seed in cli.TRAIN_SEEDS:
                for method in cli.METHODS:
                    held = stats[seed][method]["heldout_final"]
                    self.assertEqual(len(held), 3)
                    self.assertTrue(all(r["task"] == "fast" and r["iteration"] == 480 for r in held))
                    self.assertAlmostEqual(stats[seed][method]["heldout_success"], .5)
                    self.assertAlmostEqual(stats[seed][method]["heldout_survival"], .5)
            summary = (Path(tmp) / "summary.md").read_text()
            self.assertIn("首次≥45/64", summary)
            self.assertIn("独立高速末档合计", summary)
            self.assertIn("独立高速末档成功率差", summary)
            self.assertIn("3×64=192", summary)
            self.assertTrue((Path(tmp) / "manifest.json").exists() is False)


if __name__ == "__main__":
    unittest.main()
