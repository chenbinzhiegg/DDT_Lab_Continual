import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from scripts import extend_source as ext


class TestExtend(TestCase):
    def test_fork_only_compatible_source(self):
        with TemporaryDirectory() as tmp, patch.object(ext, "ROOT", Path(tmp)):
            root = Path(tmp)
            (root/"configs").mkdir()
            (root/"configs/egg-assets.json").write_bytes(b"{}")
            folder = root/"runs/e8_s2_t2_i1_scaled-pd_precision_seed42"
            (folder/"source").mkdir(parents=True)
            cfg = dict(source=2, steps=2, interval=1, seed=42, legs="scaled-pd", envs=8,
                       precision=True, probe=ext.PROBE, speed=ext.SPEED, smoke=False,
                       code=hashlib.sha256(b"{}").hexdigest())
            ext.write_json(folder/"plan.json", cfg)
            ext.write_json(folder/"source.json", dict(iterations=2))
            for i in range(3):
                torch.save(dict(iteration=i), folder/"source"/f"model_{i}.pt")
            dest, _ = ext.prepare(folder, 4)
            self.assertEqual(json.loads((dest/"plan.json").read_text()), dict(cfg, source=4))
            self.assertEqual(json.loads((folder/"plan.json").read_text()), cfg)
            self.assertFalse((dest/"source.json").exists())
            self.assertEqual(len(list((dest/"source").glob("*.pt"))), 3)
            with self.assertRaises(FileExistsError):
                ext.prepare(folder, 4)
            (root/"changed.py").write_text("x=42")
            with self.assertRaises(ValueError):
                ext.prepare(folder, 6)
