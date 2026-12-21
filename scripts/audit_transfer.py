"""Verify the initialization and fixed compensation of a calibrated comparison."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transfer import read, checkpoints


def audit(folder, letter, final=False):
    plan = json.loads((folder/"plan.json").read_text())
    source = folder/"source"/f"model_{plan['source']}.pt"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == plan["calibrated"]["sha256"]
    parent = read(source)
    a, b = [folder/f"{letter}_{mode}" for mode in ("scratch","transfer")]
    x, y = [read(d/"model_0.pt") for d in (a,b)]
    assert x["action_filter"] == y["action_filter"] == parent["action_filter"] == plan["action_filter"]
    assert y["count"] == parent["count"] and x["count"] == 0
    assert not x["optimizer"]["state"] and not y["optimizer"]["state"]
    assert x["critic_count"] == y["critic_count"] == 0
    assert x["lr"] == y["lr"] and torch.equal(x["k"], y["k"])
    assert x["model"].keys() == y["model"].keys()
    for k,v in x["model"].items():
        if not k.startswith("actor_teacher_backbone."):
            assert torch.equal(v, y["model"][k]), k
    assert all(torch.equal(v,y["actor"][k]) for k,v in parent["actor"].items())
    assert any(not torch.equal(v,x["actor"][k]) for k,v in parent["actor"].items())
    for file in ("np3o.yaml","env.yaml"):
        assert (a/file).read_text().replace(str(a),"GROUP") == (b/file).read_text().replace(str(b),"GROUP"), file
    if final:
        for group in (a,b):
            expected = sorted(set(range(0,plan["steps"]+1,plan["interval"])) | {plan["steps"]})
            files = checkpoints(group)
            assert [int(path.stem[6:]) for path in files] == expected
            for i,path in zip(expected,files):
                ck = read(path)
                assert ck["iteration"] == i and ck["action_filter"] == parent["action_filter"]
                assert all(torch.isfinite(v).all() for v in ck["model"].values())
    print(letter, "verified", "all checkpoints" if final else "initialization")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--suite", choices=["A","B","AB"], default="AB")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    for letter in args.suite:
        audit(args.folder.resolve(), letter, args.final)
