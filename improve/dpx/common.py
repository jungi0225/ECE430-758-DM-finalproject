"""Shared setup: environment variables, paths, frozen-policy loading.

The released Diffusion Policy checkpoints are used unchanged (EMA weights + stored
normalizer).  Nothing in the upstream repository is modified by this package.
"""
import os

# single-threaded math libraries: parallelism comes from env worker processes
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
for _k, _v in {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy",
               "MPLBACKEND": "Agg", "WANDB_MODE": "disabled"}.items():
    os.environ.setdefault(_k, _v)
import pathlib
import sys

PKG = pathlib.Path(__file__).resolve().parent
IMPROVE = PKG.parent
# GPU: CUDA_VISIBLE_DEVICES if set, else the index in the optional untracked file improve/.gpu, else 0
_gpu = IMPROVE / ".gpu"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", _gpu.read_text().strip() if _gpu.exists() else "0")
ROOT = IMPROVE.parent
REPO = ROOT / "diffusion_policy"          # upstream checkout (commit 5ba07ac)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import torch

ARCHS = ("cnn", "trf")
CKPTS = ("train_0", "train_1", "train_2")
CKPT_DIRS = {"cnn": ROOT / "checkpoints", "trf": ROOT / "transformer" / "checkpoints"}
# initial states prescribed by each checkpoint's own config: (training.seed + 1) * 100000
TEST_START = {"train_0": 4300000, "train_1": 4400000, "train_2": 4500000}
N_TEST = 50
DEV_START = 9500000        # development states: all method/hyper-parameter choices are made here
HOLD_START = 9600000       # held-out states: touched only by the frozen confirmatory protocol


def setup_torch():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)


def checkpoint_path(arch, ckpt_id):
    return next((CKPT_DIRS[arch] / ckpt_id).glob("epoch=*.ckpt"))


def load_policy(arch, ckpt_id, device="cuda:0", use_cache=True):
    """Return (policy, cfg).  policy = EMA weights in eval mode, exactly as eval.py uses."""
    import dill
    import hydra
    cache = IMPROVE / "cache" / f"{arch}_{ckpt_id}_ema.pt"
    if use_cache and cache.exists():
        slim = torch.load(cache, map_location="cpu", weights_only=False)
    else:
        with open(checkpoint_path(arch, ckpt_id), "rb") as f:
            payload = torch.load(f, pickle_module=dill, map_location="cpu", weights_only=False)
        assert payload["cfg"].training.use_ema
        slim = {"cfg": payload["cfg"], "ema": payload["state_dicts"]["ema_model"],
                "source": str(checkpoint_path(arch, ckpt_id))}
        if use_cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(slim, cache)
    cfg = slim["cfg"]
    policy = hydra.utils.instantiate(cfg.policy)
    policy.load_state_dict(slim["ema"])
    policy.to(device).eval()
    assert policy.n_obs_steps == 2 and policy.n_action_steps == 8
    assert policy.noise_scheduler.config.num_train_timesteps == 100
    r = cfg.task.env_runner
    assert r.max_steps == 300 and r.n_obs_steps == 2 and r.n_action_steps == 8
    assert r.legacy_test and r.n_latency_steps == 0 and not r.agent_keypoints
    assert r.test_start_seed == TEST_START[ckpt_id] and r.n_test == N_TEST
    return policy, cfg


def state_seeds(spec, ckpt_id):
    """'test' -> the checkpoint's own 50 test states; 'dev:a:b' / 'hold:a:b' -> START+a .. START+b-1."""
    if spec == "test":
        s = TEST_START[ckpt_id]
        return list(range(s, s + N_TEST))
    kind, a, b = spec.split(":")
    start = {"dev": DEV_START, "hold": HOLD_START}[kind]
    return list(range(start + int(a), start + int(b)))


def episode_generator(env_seed, sseed):
    """Independent CPU noise stream per (initial state, sampling seed)."""
    ss = np.random.SeedSequence([20261202, 7, int(env_seed), int(sseed)])
    seed = int(ss.generate_state(1, dtype=np.uint64)[0]) % (2 ** 63 - 1)
    return torch.Generator(device="cpu").manual_seed(seed)
