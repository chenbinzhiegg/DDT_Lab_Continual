import contextlib
import fcntl
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import status


class StatusTest(unittest.TestCase):
    def test_interrupted_and_busy(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(status, "ROOT", Path(tmp)):
            folder = Path(tmp)/"runs"/"example"
            (folder/"source").mkdir(parents=True)
            (folder/"source/model_200.pt").touch()
            (folder/"source/model_1000.pt.part").touch()
            (folder/"plan.json").write_text(json.dumps(dict(legs="egg-dc",smoke=True,seed=42,source=1000,steps=600)))
            (folder/"eval_source.json").write_text('{"groups":["source"]}')
            (folder/"eval_A.json").write_text('{"groups":["source"]}')
            output = io.StringIO()
            with (folder/"lock").open("w") as lock, contextlib.redirect_stdout(output):
                fcntl.flock(lock, fcntl.LOCK_EX)
                status.inspect_run(folder)
            for marker in ("--legs egg-dc", "source 评估缺文件", "运行锁占用", "200/1000", "未标记完成", "test_fast_source.json"):
                self.assertIn(marker,output.getvalue())
