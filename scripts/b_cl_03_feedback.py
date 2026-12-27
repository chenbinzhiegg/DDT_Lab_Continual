"""Trace and intervene on the common wheel correction in isolated Isaac replays."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import b_cl_02 as replay
from study import preflight, write_json

OUT = replay.ROOT/"runs/b_cl_03/feedback"
MODES = ("online","reference")
SIGNS = (0,1,-1)
COLUMNS = ("raw","previous","gain","pitch","gravity","constant","online","used","executed",
           "pitch_rate","bottom_speed","wheel_input")


def components(raw, obs, coeff):
    """Common mode of feedback.correct, excluding differential steering."""
    import torch
    w = raw[:,[3,7]].mean(1)
    prev = obs[:,[-5,-1]].mean(1)
    return torch.stack((w,coeff[1]*(prev-w),coeff[2]*w,coeff[4]*obs[:,1],
                        coeff[5]*obs[:,3],coeff[6]*obs[:,6]+coeff[7]),1)


class Trace:
    def __init__(self, env, model, sign, ref):
        self.robot = env.unwrapped.scene["robot"]
        self.ids = self.robot.find_bodies(".*_foot")[0]
        assert len(self.ids)==2
        self.model,self.sign,self.ref = model,sign,ref
        self.log = []
        self.actor = model.actor_teacher_backbone
        assert len(self.actor._forward_hooks)==1
        self.hook = self.actor.register_forward_hook(self.capture,prepend=True)

    def capture(self,actor,inputs,output):
        self.parts = components(output,inputs[0],actor.previous_action_weight)

    def act_inference(self,obs):
        import torch
        action = self.model.act_inference(obs).clone()
        wheels = action[:,[3,7]].mean(1)
        correction = wheels-self.parts[:,0]
        used = correction if self.ref is None else self.ref[len(self.log)]
        action[:,[3,7]] += ((used-correction)+self.sign*.05)[:,None]
        data = self.robot.data
        # World horizontal speed of the point 87 mm below the wheel COM.
        # Approximation only: no surface normal or exact contact location.
        v = data.body_com_lin_vel_w[:,self.ids]
        omega = data.body_com_ang_vel_w[:,self.ids]
        point = v[:,:,:2]+.087*torch.stack((-omega[:,:,1],omega[:,:,0]),dim=-1)
        more = torch.stack((correction,used,action[:,[3,7]].mean(1),data.root_ang_vel_b[:,1],
                            point.norm(dim=-1).mean(1),wheels),1)
        self.log.append(torch.cat((self.parts,more),dim=1))
        return action


def run(seed,mode,sign,folder,smoke=False):
    app = replay.start_simulation()
    try:
        import numpy as np
        import torch
        from transfer import inherit,read
        from scripts.a_cl_03 import ReplayEngine
        digest = replay.hashlib.sha256()
        env,rc = replay.build(seed,100,digest)
        try:
            model = ReplayEngine(env,rc,seed).runner().alg.actor_critic.eval()
            inherit(model,read(replay.weights(43)))
            ref = None
            if mode=="reference":
                ref = torch.as_tensor(np.load(OUT/f"{seed}_online_0/signals.npy")[:,:,6],device="cuda:0")
            folder.mkdir(exist_ok=False,parents=True)
            with torch.inference_mode():
                policy = Trace(env,model,sign,ref)
                traj = replay.record(env,policy,seed,12 if smoke else 250,folder/"trace.npz")
                policy.hook.remove()
                values = torch.stack(policy.log).cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("nonfinite diagnostic")
            np.testing.assert_allclose(values[:,:,:6].sum(2),values[:,:,11],atol=3e-6)
            np.testing.assert_allclose(values[:,:,0]+values[:,:,7]+sign*.05,values[:,:,8],atol=3e-6)
            np.testing.assert_array_equal(values[:,:,8],traj[:,:,[11,15]].mean(2))
            np.save(folder/"signals.npy",values)
            write_json(folder/"done.json",dict(seed=seed,mode=mode,sign=sign,terrain=digest.hexdigest(),
                code=replay.sha(Path(__file__)),model=replay.sha(replay.weights(43)),columns=COLUMNS,
                signals=replay.sha(folder/"signals.npy"),trace=replay.sha(folder/"trace.npz")))
        finally:
            env.close()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.app.close()


def verify(folder,seed,mode,sign):
    import numpy as np
    meta = json.loads((folder/"done.json").read_text())
    if (meta["code"]!=replay.sha(Path(__file__)) or meta["signals"]!=replay.sha(folder/"signals.npy")
            or meta["trace"]!=replay.sha(folder/"trace.npz") or meta["model"]!=replay.sha(replay.weights(43))
            or (meta["seed"],meta["mode"],meta["sign"])!=(seed,mode,sign)):
        raise ValueError(folder)
    base = replay.RUN/f"h100_{seed}/43"
    if meta["terrain"]!=json.loads((base/"done.json").read_text())["terrain"]:
        raise ValueError("terrain mismatch")
    old = base if not sign else replay.RUN.parent/f"probe/{seed}_{sign}"
    with np.load(old/"43.npz") as orig,np.load(folder/"trace.npz") as data:
        for k in ("origin","state","mass","material","joint"):
            np.testing.assert_array_equal(orig[k],data[k])
        if mode=="online" or not sign:
            np.testing.assert_allclose(data["trace"],orig["trace"],atol=1e-6,rtol=0)
        if mode=="reference":
            np.testing.assert_array_equal(np.load(folder/"signals.npy")[:,:,7],
                                          np.load(OUT/f"{seed}_online_0/signals.npy")[:,:,6])
    return meta


def main():
    if len(sys.argv)==1:
        preflight()
        for seed in replay.SEEDS:
            for mode in MODES:
                for sign in SIGNS:
                    folder = OUT/f"{seed}_{mode}_{sign}"
                    if not (folder/"done.json").exists():
                        subprocess.run([sys.executable,"-u",__file__,str(seed),mode,str(sign)],check=True)
                    verify(folder,seed,mode,sign)
    elif sys.argv[1:]==["smoke"]:
        run(10201,"online",0,OUT/"smoke",True)
    else:
        seed,mode,sign = sys.argv[1:]
        if int(seed) not in replay.SEEDS or mode not in MODES or int(sign) not in SIGNS:
            raise ValueError(sys.argv)
        run(int(seed),mode,int(sign),OUT/f"{seed}_{mode}_{sign}")


if __name__=="__main__":
    main()
