"""Samplers for the frozen epsilon-prediction denoiser (100 training steps, cosine schedule).

`ddpm`    : the upstream ancestral sampler (Diffusers 0.11.1 DDPMScheduler.step, fixed_small,
            clip_sample=True) re-implemented operation by operation so that noise can be
            supplied per episode.  Bit-parity with the upstream policy is tested in tests/parity.py.
`ddim`    : DDIM with stochasticity eta on an arbitrary decreasing subset of the 100 timesteps
            (eta=1 is the strided ancestral sampler, eta=0 the deterministic ODE step).
`dpmpp2m` : DPM-Solver++(2M), data-prediction multistep solver in log-SNR time.

All samplers clip the predicted clean sample to [-1, 1] exactly as the training scheduler does.
"""
import math
import numpy as np
import torch


def make_timesteps(steps, spacing="trailing", T=100, t_start=None, t_end=None):
    """Decreasing list of training timesteps visited by a `steps`-step sampler.

    leading  : Diffusers default used by upstream DDIM configs: (T//steps) * [steps-1 .. 0]
    trailing : starts at T-1 (pure noise), ends at T/steps - 1
    linspace : evenly spaced from T-1 to 0
    custom   : evenly spaced from t_start to t_end
    """
    if spacing == "leading":
        ratio = T // steps
        ts = [(steps - 1 - i) * ratio for i in range(steps)]
    elif spacing == "trailing":
        ts = [int(round(T - i * T / steps)) - 1 for i in range(steps)]
    elif spacing == "linspace":
        ts = [int(round(v)) for v in np.linspace(T - 1, 0, steps)]
    elif spacing == "custom":
        ts = [int(round(v)) for v in np.linspace(t_start, t_end, steps)]
    else:
        raise ValueError(spacing)
    assert all(0 <= t < T for t in ts), ts
    assert all(a > b for a, b in zip(ts[:-1], ts[1:])), f"timesteps must strictly decrease: {ts}"
    return ts


class Sched:
    def __init__(self, scheduler):
        cfg = scheduler.config
        assert cfg.prediction_type == "epsilon" and cfg.clip_sample and cfg.variance_type == "fixed_small"
        self.T = int(cfg.num_train_timesteps)
        self.betas32 = scheduler.betas.clone()
        self.alphas32 = scheduler.alphas.clone()
        self.ab32 = scheduler.alphas_cumprod.clone()
        self.one32 = torch.tensor(1.0)
        self.ab = [float(v) for v in self.ab32.double()]

    def abar(self, t):
        return 1.0 if t < 0 else self.ab[t]

    def lam(self, t):
        a = self.abar(t)
        return 0.5 * math.log(a / (1.0 - a))


def n_transition_noises(kind, ts, eta):
    """How many Gaussian draws (beyond the initial one) a sampler consumes per sample."""
    if kind == "ddpm":
        return sum(1 for t in ts if t > 0)
    if kind == "ddim" and eta > 0:
        return len(ts) - 1
    return 0


def sample(sched, eps_fn, x, ts, kind="ddpm", noise=None, eta=0.0, temp=1.0,
           clip=True, clip_eps=True, guide_fn=None, x0_hook=None):
    """Run the reverse process from x (state at ts[0]) down to a clean sample.

    eps_fn(x, t) -> predicted noise (conditioning is applied inside eps_fn)
    noise        -> tensor (n_noise, *x.shape) of standard normals, consumed in order
    guide_fn     -> optional callable(x0, t) returning a modified clean-sample estimate
    """
    ni = 0
    prev_x0, prev_h = None, None
    for i, t in enumerate(ts):
        s = ts[i + 1] if i + 1 < len(ts) else -1
        eps = eps_fn(x, t)
        if kind == "ddpm":
            assert s == t - 1, "upstream ancestral sampler needs consecutive timesteps"
            ab_t = sched.ab32[t]
            ab_prev = sched.ab32[t - 1] if t > 0 else sched.one32
            beta_prod_t = 1 - ab_t
            beta_prod_prev = 1 - ab_prev
            x0 = (x - beta_prod_t ** 0.5 * eps) / ab_t ** 0.5
            x0 = torch.clamp(x0, -1, 1)
            if guide_fn is not None:
                x0 = guide_fn(x0, t)
            c0 = (ab_prev ** 0.5 * sched.betas32[t]) / beta_prod_t
            ct = sched.alphas32[t] ** 0.5 * beta_prod_prev / beta_prod_t
            x = c0 * x0 + ct * x
            if t > 0:
                var = torch.clamp((1 - ab_prev) / (1 - ab_t) * sched.betas32[t], min=1e-20)
                z = noise[ni]; ni += 1
                if temp != 1.0:
                    z = z * temp
                x = x + (var ** 0.5) * z
            continue

        ab_t, ab_s = sched.abar(t), sched.abar(s)
        x0 = (x - math.sqrt(1 - ab_t) * eps) / math.sqrt(ab_t)
        if clip:
            x0 = torch.clamp(x0, -1, 1)
        if guide_fn is not None:
            x0 = guide_fn(x0, t)
        if x0_hook is not None:
            x0_hook(i, t, x0)
        if kind == "ddim":
            if s < 0:
                x = x0
                continue
            if clip and clip_eps:
                eps = (x - math.sqrt(ab_t) * x0) / math.sqrt(1 - ab_t)
            sigma = eta * math.sqrt((1 - ab_s) / (1 - ab_t)) * math.sqrt(1 - ab_t / ab_s)
            x = math.sqrt(ab_s) * x0 + math.sqrt(max(1 - ab_s - sigma ** 2, 0.0)) * eps
            if sigma > 0:
                z = noise[ni]; ni += 1
                x = x + sigma * temp * z
        elif kind == "dpmpp2m":
            if s < 0:
                x = x0
                continue
            lam_t, lam_s = sched.lam(t), sched.lam(s)
            h = lam_s - lam_t
            if prev_x0 is None:
                d = x0
            else:
                r = prev_h / h
                d = (1 + 1 / (2 * r)) * x0 - (1 / (2 * r)) * prev_x0
            sig_t, sig_s = math.sqrt(1 - ab_t), math.sqrt(1 - ab_s)
            x = (sig_s / sig_t) * x - math.sqrt(ab_s) * math.expm1(-h) * d
            prev_x0, prev_h = x0, h
        else:
            raise ValueError(kind)
    return x
