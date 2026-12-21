import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import study


class CalibrationTest(unittest.TestCase):
    def test_import(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(study, "ROOT", Path(tmp)):
            parent = Path(tmp)/"runs"/"base"
            ck = parent/"source"/"model_80.pt"
            ck.parent.mkdir(parents=True)
            meta = dict(smoke=False, source=80, legs="scaled-pd", precision=True)
            study.write_json(parent/"calibration.json", meta)
            torch.save(dict(calibration=meta, iteration=80, actor={"w":torch.ones(2)},
                            action_filter=[.1]*11, seconds=50.), ck)
            info = study.calibrated_source(ck)
            self.assertEqual(info["sha256"], study.calibrated_source(ck, False)["sha256"])
            out = parent.parent/"test"
            out.mkdir()
            study.import_source(out, info)
            dst = out/"source"/ck.name
            self.assertEqual(ck.read_bytes(), dst.read_bytes())
            dst.write_bytes(b"bad copy")
            with self.assertRaises(ValueError):
                study.import_source(out, info)
            ck.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                study.import_source(out, info)
