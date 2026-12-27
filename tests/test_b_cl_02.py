import unittest
import numpy as np
from scripts.b_cl_02_report import episode, summary
from scripts.b_cl_02 import terrain_function
from types import SimpleNamespace
import hashlib


class Tracking(unittest.TestCase):
    def test_components_and_warmup(self):
        def score(offset,sd):
            trace = np.zeros((250,17))
            trace[50:,0] = .4 + offset + np.tile([sd,-sd],100)
            return episode(trace,None,None)
        rows = [score(-.1,0),score(0,.1),score(-.1,.12),score(0,.01)]
        stats = summary(rows)
        self.assertEqual(stats["passed"],1)
        self.assertEqual(stats["slow4_miss"],2)
        for k in ("bias1_residual0","bias0_residual1","bias1_residual1"):
            self.assertEqual(stats[k],1)
        self.assertAlmostEqual(rows[0]["residual"],0)
        self.assertAlmostEqual(rows[2]["sd"],.12)

    def test_first_done_only(self):
        x = np.zeros((250,17))
        x[[1,19],-1] = 1
        flags = np.zeros((250,2),bool)
        flags[1,1] = True
        result = episode(x,flags,np.array(["timeout","contact"]))
        self.assertEqual(result,dict(status="ended",step=2,reason="contact"))
        self.assertIsNone(summary([result])["mae"])

    def test_terrain(self):
        def generate(*args):
            mesh = SimpleNamespace(vertices=np.array([[1.,2.,-.02]]),faces=np.array([0]))
            return [mesh],np.array([4.,4.,.025])
        hashes = []
        for h in (100,50,0):
            digest = hashlib.sha256()
            meshes,o = terrain_function(generate,h,digest)(0,None)
            np.testing.assert_allclose(o,[4,4,.025*h/100])
            np.testing.assert_allclose(meshes[0].vertices,[[1,2,-.02*h/100]])
            hashes.append(digest.hexdigest())
        self.assertEqual(len(set(hashes)),1)

    def test_wheel_probe(self):
        from scripts.b_cl_02_probe import Offset
        import torch
        original = torch.arange(16,dtype=torch.float32).view(2,8)
        model = SimpleNamespace(act_inference=lambda x: original)
        for sign in (-1,1):
            out = Offset(model,sign*.05).act_inference(None)
            expected = torch.tensor([0.,0.,0.,sign*.05]*2).expand(2,8)
            torch.testing.assert_close(out-original,expected)
        self.assertEqual(original.sum(),120)
