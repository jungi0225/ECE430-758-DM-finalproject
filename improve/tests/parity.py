"""Checks that the batched harness is the upstream evaluation in a different wrapper.

1. loader   : EMA weights loaded directly == weights loaded through the upstream workspace
2. sampler  : Planner(defaults) == upstream policy.predict_action when fed the same Gaussian draws
3. env      : pool environments == upstream runner environment stack under identical actions
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dpx import common
from dpx.common import load_policy, setup_torch, checkpoint_path
import numpy as np
import torch
import dill, hydra
from dpx.envpool import EnvPool, make_env
from dpx.planner import Planner

setup_torch()
report = {}

# ---------------------------------------------------------------- 1. loader
payload = torch.load(open(checkpoint_path("cnn", "train_0"), "rb"), pickle_module=dill,
                     map_location="cpu", weights_only=False)
cfg = payload["cfg"]
ws = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(common.IMPROVE / "cache" / "ws_tmp"))
ws.load_payload(payload, exclude_keys=None, include_keys=None)
official = ws.ema_model.to("cuda:0").eval()
mine, _ = load_policy("cnn", "train_0", use_cache=False)
sd_a, sd_b = official.state_dict(), mine.state_dict()
assert sd_a.keys() == sd_b.keys()
assert all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)
report["loader_cnn_state_dict_equal"] = True

# ---------------------------------------------------------------- 2. sampler parity
pool = EnvPool(n_workers=4)
seeds = list(range(0, 6)) + list(range(4300000, 4300050))
obs = torch.from_numpy(pool.reset(seeds).astype(np.float32)).to("cuda:0")
pool.release()
for arch in ("cnn", "trf"):
    pol = official if arch == "cnn" else load_policy("trf", "train_0", use_cache=False)[0]
    torch.manual_seed(123); torch.cuda.manual_seed_all(123)
    with torch.no_grad():
        ref = pol.predict_action({"obs": obs})
    planner = Planner(pol, {}, global_rng=True)
    torch.manual_seed(123); torch.cuda.manual_seed_all(123)
    act, info = planner.plan(obs, None, planner.new_state(len(seeds)), np.arange(len(seeds)))
    diff = float(np.abs(act - ref["action"].cpu().numpy()).max())
    report[f"sampler_{arch}_max_abs_diff_px"] = diff
    report[f"sampler_{arch}_bit_identical"] = bool(np.array_equal(act, ref["action"].cpu().numpy()))
    assert diff < 1e-3, diff

# ---------------------------------------------------------------- 3. environment parity
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy.gym_util.video_recording_wrapper import VideoRecordingWrapper, VideoRecorder
kp = PushTKeypointsEnv.genenerate_keypoint_manager_params()


def upstream_env():
    return MultiStepWrapper(
        VideoRecordingWrapper(
            PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False, **kp),
            video_recoder=VideoRecorder.create_h264(fps=10, codec="h264", input_pix_fmt="rgb24", crf=22,
                                                    thread_type="FRAME", thread_count=1),
            file_path=None),
        n_obs_steps=2, n_action_steps=8, max_episode_steps=300)


rng = np.random.default_rng(0)
worst = 0.0
for seed in (4300000, 4400007, 4500049, 3):
    a, b = upstream_env(), make_env(kp)
    a.seed(seed); b.seed(seed)
    oa, ob = a.reset(), b.reset()
    worst = max(worst, float(np.abs(oa - ob).max()))
    for _ in range(40):
        # actions near the block so that contacts happen
        center = oa[-1, :18].reshape(9, 2).mean(0)
        act = center + rng.normal(0, 40, size=(8, 2))
        oa, ra, da, _ = a.step(act)
        ob, rb, db, _ = b.step(act)
        worst = max(worst, float(np.abs(oa - ob).max()), abs(ra - rb))
        assert da == db
        if da:
            break
    assert np.max(a.reward) == np.max(b.reward)
report["env_max_abs_diff"] = worst
assert worst == 0.0
pool.close()
print(json.dumps(report, indent=2))
(common.IMPROVE / "tests" / "parity_report.json").write_text(json.dumps(report, indent=2))
