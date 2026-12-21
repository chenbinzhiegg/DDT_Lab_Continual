import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from scripts import a_cl_03 as acl

ROOT = Path(__file__).resolve().parents[1]


class TestACl03(unittest.TestCase):
    def test_import_help_and_fixed_matrix(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/a_cl_03.py"), "--help"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("replay", result.stdout)
        flat, scan = acl.flat_cells(), acl.scan_cells()
        self.assertEqual((len(flat), len(scan)), (15, 25))
        self.assertEqual([cell.cell_id for cell in flat[:3]], [
            "flat_source_s80", "flat_seed43_plain_i480", "flat_seed43_pnn_i480",
        ])
        self.assertTrue(all(cell.history for cell in flat[:3]))
        self.assertEqual([cell.speed for cell in scan[::5]], list(acl.SCAN_SPEEDS))
        self.assertTrue(all(cell.route == "source" for cell in flat if cell.group == "A_retained"))
        self.assertTrue(all(cell.test_seed == 10201 for cell in flat + scan))

    def test_train_seed_is_parsed_from_explicit_model_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs/a_bn_lr_480_60_seed43_min0.5"
            model = run / "A_transfer/model_480.pt"
            model.parent.mkdir(parents=True)
            model.write_bytes(b"checkpoint")
            plan = run / "plan.json"
            plan.write_text(json.dumps({"seed": 201, "source": 80}))
            args = NS(
                model=model, plan=None, group=None, route="target", speed=.4,
                seed=10201, cell_id=None, phase="flat", train_seed=None,
                iteration=480, history=None, history_group=None,
            )
            cell = acl.cell_from_args(args, model, plan, None)
            self.assertEqual(cell.train_seed, 43)
            self.assertEqual(cell.test_seed, 10201)

    def test_parity_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            history = Path(tmp) / "test_flat_A_transfer.json"
            history.write_text(json.dumps([dict(
                group="A_transfer", iteration=480, trials=64, survival=1.,
                success=.75, mae=.04, mean_speed=.4, speed_std=.02,
            )]))
            cell = acl.Cell(
                "cell", "flat", "A_transfer", "plain", "target", 43, .4, 480,
                Path(tmp) / "model.pt", Path(tmp) / "plan.json", history, "A_transfer",
            )
            metrics = dict(survivors=63, successes=48, mae=.045, mean_speed=.4, speed_std=.02)
            self.assertTrue(acl.compare_parity(cell, metrics)["passed"])
            metrics["survivors"] = 62
            self.assertFalse(acl.compare_parity(cell, metrics)["passed"])
            metrics["survivors"] = 63
            metrics["mae"] = .0451
            self.assertFalse(acl.compare_parity(cell, metrics)["passed"])

    def test_record_trajectory_captures_pre_reset_state_and_masks_it(self):
        class Manager:
            def __init__(self):
                self.active_terms = ["base_contact", "time_out"]
                self.terms = (torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool))

            def compute(self):
                return self.terms[0] | self.terms[1]

            def get_term(self, name):
                return self.terms[0 if name == "base_contact" else 1]

        class Env:
            def __init__(self):
                self.unwrapped = self
                self.num_envs = 2
                self.device = "cpu"
                self.step_index = -1
                self.manager = Manager()
                self.termination_manager = self.manager
                self.command_manager = NS(get_command=lambda name: torch.tensor([[.4, 0., 0.], [.4, 0., 0.]]))
                self.episode_length_buf = torch.zeros(2, dtype=torch.long)
                self.cfg = NS(observations=NS(policy=NS(
                    velocity_commands=NS(scale=(2., 2., .25))
                )))
                self.scene = {"robot": NS(data=NS(
                    root_pos_w=torch.zeros(2, 3), root_quat_w=torch.tensor([[1., 0., 0., 0.]] * 2),
                    root_lin_vel_b=torch.zeros(2, 3), root_ang_vel_b=torch.zeros(2, 3),
                    joint_pos=torch.zeros(2, 1), joint_vel=torch.zeros(2, 1),
                ))}

            def obs(self):
                result = torch.zeros(2, 10, 31)
                result[:, :, 6] = .8
                return result

            def reset(self, seed=None):
                self.step_index = -1
                self.manager.terms = (torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool))
                return {"policy": self.obs()}, {}

            def step(self, action):
                self.step_index += 1
                speed = torch.full((2,), .4)
                if self.step_index == 60:
                    speed[1] = 1.23
                elif self.step_index > 60:
                    speed[1] = 99.
                self.scene["robot"].data.root_lin_vel_b[:, 0] = speed
                term = torch.zeros(2, dtype=torch.bool)
                timeout = torch.zeros(2, dtype=torch.bool)
                term[1] = self.step_index == 60
                self.manager.terms = (term, timeout)
                done = self.manager.compute()
                if done[1]:
                    self.scene["robot"].data.root_lin_vel_b[1, 0] = 9.99
                return {"policy": self.obs()}, None, term, timeout, {}

        class Model:
            def act_inference(self, obs):
                return torch.zeros(2, 8)

        with tempfile.TemporaryDirectory() as tmp:
            trajectory = Path(tmp) / "trajectory.csv"
            episodes, _ = acl.record_trajectory(
                Env(), Model(), .4, 10201, trajectory, Path(tmp) / "reset.json",
                expected_num_envs=2,
            )
            with trajectory.open(newline="") as file:
                rows = list(csv.DictReader(file))
            terminal = next(row for row in rows if row["step"] == "60" and row["env_id"] == "1")
            masked = next(row for row in rows if row["step"] == "61" and row["env_id"] == "1")
            self.assertAlmostEqual(float(terminal["forward_speed"]), 1.23, places=6)
            self.assertEqual((terminal["first_done"], terminal["valid"], terminal["reset_after"]), ("1", "0", "1"))
            self.assertEqual((masked["post_reset"], masked["valid"], masked["scored"]), ("1", "0", "0"))
            self.assertEqual(episodes[0]["alive"], 1)
            self.assertEqual(episodes[1]["alive"], 0)
            self.assertEqual(episodes[1]["first_term_reason"], "base_contact")

    def test_offline_summary_math_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cell_dir = root / "cell"
            cell_dir.mkdir()
            trajectory = cell_dir / "trajectory.csv"
            with trajectory.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=acl.TRAJECTORY_FIELDS)
                writer.writeheader()
                for step in range(250):
                    for env_id in range(3):
                        if env_id == 0:
                            speed, active, valid = (.3 if step % 2 == 0 else .5), 1, 1
                        elif env_id == 1:
                            speed, active, valid = .4, 1, 1
                        else:
                            active = int(step <= 60)
                            speed = .4 if step <= 60 else 99.
                            valid = int(step < 60)
                        first_done = int(env_id == 2 and step == 60)
                        writer.writerow({
                            "step": step, "env_id": env_id,
                            **{field: 0. for field in acl.ACTION_FIELDS},
                            "forward_speed": speed, "angular_velocity_z": 0.,
                            "command_x": .4, "command_y": 0., "command_z": 0.,
                            "term": first_done, "timeout": 0, "first_done": first_done,
                            "episode_active": active, "valid": valid,
                            "scored": int(valid and step >= 50), "post_reset": int(not active),
                            "reset_after": first_done,
                            "first_term_reason": "base_contact" if first_done else "",
                        })
            metadata = {
                "cell": dict(
                    cell_id="flat_seed43_plain_i480", phase="flat", group="A_transfer",
                    method="plain", route="target", train_seed=43, test_seed=10201,
                    iteration=480, speed=.4, model="model.pt", plan="plan.json",
                    history=None, history_group=None,
                ),
                "num_envs": 3, "steps": 250, "test_seed": 10201, "wall_seconds": 1.,
            }
            (cell_dir / "cell.json").write_text(json.dumps(metadata))
            (cell_dir / "reset.json").write_text("{}")
            output = root / "summary"
            self.assertEqual(acl.main(["summarize", "--input", str(root / "cell"), "--output", str(output)]), 0)
            with (output / "metrics.csv").open(newline="") as file:
                metrics = next(csv.DictReader(file))
            self.assertEqual(int(metrics["trials"]), 3)
            self.assertEqual(int(metrics["survivors"]), 2)
            self.assertEqual(int(metrics["successes"]), 1)
            self.assertEqual(int(metrics["survivor_over_threshold"]), 1)
            self.assertEqual(int(metrics["not_alive"]), 1)
            self.assertAlmostEqual(float(metrics["mae"]), .05)
            self.assertAlmostEqual(float(metrics["speed_std"]), .05)
            self.assertAlmostEqual(float(metrics["survivor_sigma2_over_rmse2"]), 1.)
            with (output / "episodes.csv").open(newline="") as file:
                episodes = list(csv.DictReader(file))
            self.assertEqual(len(episodes), 3)
            self.assertEqual(episodes[2]["first_term_reason"], "base_contact")
            self.assertEqual(episodes[2]["scored_steps"], "10")
            self.assertTrue((output / "parity.csv").is_file())
            self.assertTrue((output / "trajectory_index.csv").is_file())
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertFalse(manifest["matrix"]["complete"])
            self.assertIn("metrics.csv", manifest["outputs"])

    def test_output_overwrite_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileExistsError):
                acl.ensure_new_output(root)
            (root / "metrics.csv").write_text("old")
            with self.assertRaises(FileExistsError):
                acl.ensure_summary_output(root)


if __name__ == "__main__":
    unittest.main()
