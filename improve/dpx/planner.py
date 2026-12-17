"""Action-chunk planner around a frozen Diffusion Policy.

A method is a plain dict (see DEFAULTS).  One call to `plan` = one policy query for every
active episode: draw K candidate chunks with the chosen sampler, pick one with the chosen
selection rule, return the 8 actions to execute.  With the defaults this is exactly the
upstream `predict_action` (100-step ancestral sampling, one sample).
"""
import math
import numpy as np
import torch

from .sampling import Sched, make_timesteps, n_transition_noises, sample

DEFAULTS = dict(
    sampler="ddpm",        # ddpm | ddim | dpmpp2m
    steps=100,
    spacing="trailing",    # leading | trailing | linspace | custom
    t_start=None, t_end=None,
    eta=0.0,               # ddim stochasticity
    temp=1.0,              # std multiplier of transition noise
    init_temp=1.0,         # std multiplier of the initial noise
    clip=True, clip_eps=True,
    K=1,                   # candidates per decision
    select="first",        # first | medoid | kde | coherent | goal | sim | random
    kde_h=0.1,
    coh_rho=0.5,
    goal_index=None,       # CNN only: which predicted time index is scored (default: after the executed chunk)
    sim_metric="final",    # sim look-ahead: final | max | kpdist | max_kpdist | kpdist_succ | trunc
    sim_h=None,            # look-ahead length in control steps (default: the executed chunk; "full": all predicted actions)
    trunc_min=2,           # sim_metric="trunc": minimum number of actions executed per decision
    sim_opt=None,          # model-simulator options: src=obs|state, agent_vel, block_vel, kp_noise, agent_radius, ...
    n_exec=8,              # actions executed per decision
    warm=None,             # warm start: dict(t0=..., ) -> start from the noised previous plan
    ensemble=None,         # list of checkpoint ids whose noise predictions are averaged (same arch)
    mixture=False,         # with `ensemble`: candidate k is sampled from member k % n instead of averaging
    proposal="policy",     # policy | random  (random = straight-line shooting, control without the diffusion prior)
    rand_vmax=30.0,        # random proposals: maximum speed in pixels per control step
)


class Planner:
    def __init__(self, policy, method=None, goal_kps=None, global_rng=False, members=None):
        self.policy = policy
        self.members = members      # policies whose epsilon predictions are averaged (ensemble)
        self.m = dict(DEFAULTS)
        if method:
            unknown = set(method) - set(DEFAULTS)
            assert not unknown, f"unknown method keys {unknown}"
            self.m.update(method)
        m = self.m
        self.arch = "trf" if hasattr(policy, "obs_as_cond") else "cnn"
        if self.arch == "cnn":
            assert not policy.obs_as_global_cond and not policy.obs_as_local_cond
            assert policy.oa_step_convention
            self.D = policy.action_dim + policy.obs_dim
        else:
            assert policy.obs_as_cond
            self.D = policy.action_dim
        self.T = policy.horizon
        self.To = policy.n_obs_steps
        self.Da = policy.action_dim
        self.start = self.To - 1
        self.device = policy.device
        self.sched = Sched(policy.noise_scheduler)
        if m["sampler"] == "ddpm":
            assert m["steps"] == 100, "upstream ancestral sampler: use ddim with eta=1 for fewer steps"
            self.ts = list(range(99, -1, -1))
        else:
            self.ts = make_timesteps(m["steps"], m["spacing"], 100, m["t_start"], m["t_end"])
        self.n_trans = n_transition_noises(m["sampler"], self.ts, m["eta"])
        self.K = int(m["K"])
        self.n_exec = int(m["n_exec"])
        self.n_models = 1 if (not members or self.m["mixture"]) else len(members)
        self.nfe_per_plan = 0 if self.m["proposal"] == "random" else len(self.ts) * self.K * self.n_models
        self.global_rng = global_rng     # parity tests only: draw like upstream from the global CUDA RNG
        self.goal_kps = None if goal_kps is None else torch.as_tensor(goal_kps, dtype=torch.float32, device=self.device)
        self.diag = {"imag": [], "sel": []}   # diagnostics accumulated over a rollout

    # ------------------------------------------------------------------ state
    def new_state(self, n):
        return {"prev": torch.zeros((n, self.T, self.D), device=self.device),
                "has_prev": torch.zeros(n, dtype=torch.bool, device=self.device)}

    # ------------------------------------------------------------------ noise
    def _draw(self, gens, B):
        shape = (self.K, 1 + self.n_trans, self.T, self.D)
        if self.global_rng:
            assert self.K == 1
            out = [torch.randn((B, self.T, self.D), device=self.device, dtype=torch.float32)
                   for _ in range(1 + self.n_trans)]
            return torch.stack(out, dim=1).unsqueeze(1)
        z = torch.stack([torch.randn(shape, generator=g, dtype=torch.float32) for g in gens])
        return z.to(self.device)

    # ------------------------------------------------------------------ plan
    @torch.no_grad()
    def plan(self, obs, gens, state, idxs, pool=None):
        """obs: float32 tensor (B, 2, 20) on device.  Returns (actions np (B, n_exec, 2), info)."""
        m, pol = self.m, self.policy
        B, K, T, D, Da, To = obs.shape[0], self.K, self.T, self.D, self.Da, self.To
        idx_t = torch.as_tensor(idxs, device=self.device)
        nobs = pol.normalizer["obs"].normalize(obs)
        if self.arch == "cnn":
            self._imagination_error(obs, state, idx_t)
        z = self._draw(gens, B)                                   # (B, K, 1+n_trans, T, D)
        nobs_k = nobs[:, :To].repeat_interleave(K, dim=0) if K > 1 else nobs[:, :To]
        x = z[:, :, 0].reshape(B * K, T, D)
        if m["init_temp"] != 1.0:
            x = x * m["init_temp"]
        ts = self.ts
        if m["warm"] is not None:
            x, ts = self._warm_start(x, state, idx_t, B, K)
        noise = z[:, :, 1:].reshape(B * K, self.n_trans, T, D).transpose(0, 1) if self.n_trans else None

        models = [p.model for p in self.members] if self.members else [pol.model]
        nm = len(models)
        mix = bool(m["mixture"]) and nm > 1
        if mix:
            assert K % nm == 0, "mixture proposals need K divisible by the number of members"
            member_of = (torch.arange(B * K, device=self.device) % K) % nm     # candidate k -> member k % nm

        def call(mod, xt, tt, cond):
            if self.arch == "cnn":
                return mod(xt, tt, local_cond=None, global_cond=None)
            return mod(xt, tt, cond)

        def eps_fn(xt, t):
            if self.arch == "cnn":
                xt[:, :To, Da:] = nobs_k
            tt = torch.tensor(t, device=self.device)
            if nm == 1:
                return call(models[0], xt, tt, nobs_k)
            if mix:
                out = torch.empty_like(xt)
                for j, mod in enumerate(models):
                    sel_j = member_of == j
                    out[sel_j] = call(mod, xt[sel_j], tt, nobs_k[sel_j])
                return out
            return torch.stack([call(mod, xt, tt, nobs_k) for mod in models]).mean(0)

        if m["proposal"] == "random":
            x = self._random_proposals(obs, z, B, K)
        else:
            x = sample(self.sched, eps_fn, x, ts, kind=m["sampler"], noise=noise, eta=m["eta"],
                       temp=m["temp"], clip=m["clip"], clip_eps=m["clip_eps"])
        if self.arch == "cnn":
            x[:, :To, Da:] = nobs_k
        x = x.reshape(B, K, T, D)
        self.last_x = x                                            # all candidates (normalised), for diagnostics
        naction = x[..., :Da]
        sel, info = self._select(x, naction, state, idx_t, idxs, pool, obs)
        ar = torch.arange(B, device=self.device)
        chosen = x[ar, sel]                                        # (B, T, D)
        state["prev"][idx_t] = chosen
        state["has_prev"][idx_t] = True
        action_pred = pol.normalizer["action"].unnormalize(chosen[..., :Da])
        action = action_pred[:, self.start:self.start + self.n_exec].detach().cpu().numpy()
        info["nfe"] = 0 if m["proposal"] == "random" else len(ts) * K * self.n_models
        if "n_exec" in info:                                       # model-chosen execution length per episode
            keep = info["n_exec"].cpu().numpy()
            action = [action[i, :keep[i]] for i in range(B)]
        return action, info

    # ------------------------------------------------------------------ control: proposals without the policy
    def _random_proposals(self, obs, z, B, K):
        """Straight-line targets from the current agent position: random direction, random speed."""
        u = torch.special.ndtr(z[:, :, 0, 0, :2])                    # two uniforms per candidate from its noise
        theta = 2 * math.pi * u[..., 0]
        speed = self.m["rand_vmax"] * u[..., 1]
        steps = torch.arange(self.T, device=self.device, dtype=torch.float32) - (self.start - 1)
        steps = steps.clamp(min=0)                                    # index `start` is one step ahead
        d = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1) * speed[..., None]      # (B, K, 2)
        pos = obs[:, -1, 18:20][:, None, None, :] + steps[None, None, :, None] * d[:, :, None, :]
        pos = pos.clamp(0, 512)
        x = torch.zeros((B * K, self.T, self.D), device=self.device)
        x[..., :self.Da] = self.policy.normalizer["action"].normalize(pos).reshape(B * K, self.T, self.Da)
        return x

    # ------------------------------------------------------------------ diagnostics
    def _imagination_error(self, obs, state, idx_t):
        """How well did the previous plan's imagined keypoints predict the observation we see now?"""
        has = state["has_prev"][idx_t]
        if not bool(has.any()):
            return
        Da, e = self.Da, self.start + self.n_exec
        prev = state["prev"][idx_t][has]
        un = self.policy.normalizer["obs"].unnormalize
        pred = un(prev[:, e, Da:])[:, :18].reshape(-1, 9, 2)        # imagined block keypoints after the chunk
        before = un(prev[:, self.To - 1, Da:])[:, :18].reshape(-1, 9, 2)   # observed keypoints when planning
        now = obs[has][:, -1, :18].reshape(-1, 9, 2)
        err = (pred - now).norm(dim=-1).mean(-1)
        move = (now - before).norm(dim=-1).mean(-1)
        pmove = (pred - before).norm(dim=-1).mean(-1)
        self.diag["imag"].append(torch.stack([err, move, pmove], dim=1).cpu().numpy())

    def diag_summary(self):
        out = {}
        if self.diag["imag"]:
            a = np.concatenate(self.diag["imag"])
            mv = a[:, 1] > 2.0
            out["imag_n"] = int(len(a))
            out["imag_err_px_mean"] = float(a[:, 0].mean())
            out["imag_err_px_median"] = float(np.median(a[:, 0]))
            out["imag_err_px_p90"] = float(np.percentile(a[:, 0], 90))
            out["imag_frac_block_moved"] = float(mv.mean())
            if mv.sum() > 10:
                out["imag_err_px_mean_when_moved"] = float(a[mv, 0].mean())
                out["actual_move_px_mean_when_moved"] = float(a[mv, 1].mean())
                out["corr_pred_vs_actual_move"] = float(np.corrcoef(a[:, 1], a[:, 2])[0, 1])
        if self.diag["sel"]:
            b = np.concatenate(self.diag["sel"])
            out["sel_changed_frac"] = float((b[:, 0] != 0).mean())
            out["sel_score_spread_mean"] = float(b[:, 1].mean())
        return out

    # ------------------------------------------------------------------ selection rules
    def _select(self, x, naction, state, idx_t, idxs, pool, obs):
        m = self.m
        B, K = naction.shape[:2]
        dev = self.device
        info = {}
        rule = m["select"]
        if K == 1 or rule == "first":
            return torch.zeros(B, dtype=torch.long, device=dev), info
        s, e = self.start, self.start + self.n_exec
        if rule in ("medoid", "kde"):
            seg = naction[:, :, s:e].reshape(B, K, -1)
            d = torch.cdist(seg, seg)                              # (B, K, K)
            if rule == "medoid":
                score = -d.sum(-1)
            else:
                score = torch.logsumexp(-(d ** 2) / (2 * m["kde_h"] ** 2), dim=-1)
            return score.argmax(-1), info
        if rule == "coherent":
            L = self.T - e                                          # overlap with the previous plan
            prev = state["prev"][idx_t][:, e:e + L, :self.Da]       # (B, L, Da)
            new = naction[:, :, s:s + L]                            # (B, K, L, Da)
            w = torch.tensor([m["coh_rho"] ** j for j in range(L)], device=dev)
            dist = (((new - prev[:, None]) ** 2).sum(-1) * w).sum(-1)   # (B, K)
            sel = dist.argmin(-1)
            sel = torch.where(state["has_prev"][idx_t], sel, torch.zeros_like(sel))
            return sel, info
        if rule == "goal":
            assert self.arch == "cnn", "goal selection needs the CNN policy's predicted observations"
            gi = e if m["goal_index"] is None else int(m["goal_index"])
            nobs_pred = x[:, :, gi, self.Da:]                       # (B, K, 20)
            obs_pred = self.policy.normalizer["obs"].unnormalize(nobs_pred)
            kps = obs_pred[..., :18].reshape(B, K, 9, 2)
            dist = (kps - self.goal_kps).norm(dim=-1).mean(-1)      # (B, K) mean keypoint error, pixels
            sel = dist.argmin(-1)
            self.diag["sel"].append(torch.stack([sel.float(), dist.max(-1).values - dist.min(-1).values], dim=1).cpu().numpy())
            return sel, info
        if rule == "sim":
            metric = m["sim_metric"]
            trunc = metric == "trunc"
            L = self.n_exec if (m["sim_h"] is None or trunc) else (self.T - s if m["sim_h"] == "full" else int(m["sim_h"]))
            act = self.policy.normalizer["action"].unnormalize(naction)[:, :, s:s + L]
            opt = dict(m["sim_opt"] or {})
            if trunc:
                opt["per_step"] = True
            res = torch.as_tensor(pool.lookahead(idxs, act.detach().cpu().numpy().astype(np.float64), opt), device=dev)
            succ = res[..., 3]
            if metric == "final":        # coverage reward after the chunk
                score = res[..., 0]
            elif metric == "max":        # best coverage reward inside the chunk
                score = res[..., 1]
            elif metric == "kpdist":     # dense: mean keypoint distance to the goal after the look-ahead
                score = -res[..., 2]
            elif metric == "max_kpdist":  # coverage first, keypoint distance breaks ties
                score = res[..., 1] - 1e-4 * res[..., 2]
            elif metric == "kpdist_succ":  # keypoint distance, but a candidate that reaches success always wins
                score = -res[..., 2] + 1e6 * (succ >= 0)
            elif trunc:
                # choose the candidate AND how many of its actions to execute: stop where the model
                # predicts the smallest keypoint distance (ties -> execute more), never fewer than trunc_min
                kd = res[..., 4:]                                       # (B, K, L)
                jmin = int(m["trunc_min"])
                rev = torch.flip(kd[..., jmin - 1:], dims=[-1])
                best, arg = rev.min(-1)                                 # ties -> first in reversed = longest
                n_keep = (L - 1 - arg) + 1                              # number of actions to execute
                hit = succ >= 0
                n_keep = torch.where(hit, succ.long() + 1, n_keep)
                score = -best + 1e6 * hit
                sel = score.argmax(-1)
                info["n_exec"] = n_keep[torch.arange(B, device=dev), sel]
                return sel, info
            else:
                raise ValueError(metric)
            # exact ties (e.g. block untouched by every candidate) fall back to the first candidate
            return score.argmax(-1), info
        if rule == "random":
            return torch.zeros(B, dtype=torch.long, device=dev), info
        raise ValueError(rule)

    # ------------------------------------------------------------------ re-imagination (CNN joint model as dynamics model)
    @torch.no_grad()
    def reimagine(self, x_cand, obs, M=1, steps=10, generator=None):
        """Sample future observations given the observed history AND a candidate action sequence.

        The joint model p(a, o) is conditioned on the actions by replacement inpainting: at every
        denoising step the action channels are overwritten with the forward-noised candidate actions.
        x_cand: (B, K, T, D) normalised candidates; returns normalised obs predictions (B, K, M, T, Do).
        """
        assert self.arch == "cnn"
        pol, Da, To = self.policy, self.Da, self.To
        B, K, T, D = x_cand.shape
        n = B * K * M
        a = x_cand[..., :Da].repeat_interleave(M, dim=1).reshape(n, T, Da)
        nobs = pol.normalizer["obs"].normalize(obs)[:, :To].repeat_interleave(K * M, dim=0)
        z = torch.randn((n, T, D), device=self.device, generator=generator)
        eps_known = z[..., :Da].clone()
        x = z
        ts = make_timesteps(steps, "trailing", 100)
        for i, t in enumerate(ts):
            ab_t = self.sched.abar(t)
            ab_s = self.sched.abar(ts[i + 1]) if i + 1 < len(ts) else 1.0
            x[..., :Da] = math.sqrt(ab_t) * a + math.sqrt(1 - ab_t) * eps_known
            x[:, :To, Da:] = nobs
            eps = pol.model(x, torch.tensor(t, device=self.device), local_cond=None, global_cond=None)
            x0 = torch.clamp((x - math.sqrt(1 - ab_t) * eps) / math.sqrt(ab_t), -1, 1)
            x0[..., :Da] = a
            if ab_s >= 1.0:
                x = x0
                break
            eps = (x - math.sqrt(ab_t) * x0) / math.sqrt(1 - ab_t)
            x = math.sqrt(ab_s) * x0 + math.sqrt(1 - ab_s) * eps
        x[:, :To, Da:] = nobs
        return x[..., Da:].reshape(B, K, M, T, D - Da)

    # ------------------------------------------------------------------ warm start
    def _warm_start(self, z0, state, idx_t, B, K):
        """Start from the previous plan shifted by the executed chunk and re-noised to level t0."""
        w = self.m["warm"]
        t0 = int(w["t0"])
        prev = state["prev"][idx_t]                                 # (B, T, D)
        shift = self.n_exec
        shifted = torch.cat([prev[:, shift:], prev[:, -1:].expand(-1, shift, -1)], dim=1)
        ab = self.sched.abar(t0)
        x_w = math.sqrt(ab) * shifted.repeat_interleave(K, 0) + math.sqrt(1 - ab) * z0
        has = state["has_prev"][idx_t].repeat_interleave(K, 0)
        if not bool(has.all()):
            # episodes without a previous plan must run the full (cold) schedule; the caller
            # guarantees homogeneous batches by planning the first step separately
            assert not bool(has.any()), "mixed warm/cold batch"
            return z0, self.ts
        ts_w = make_timesteps(int(w["steps"]), "custom", 100, t0, int(w.get("t_end", 0))) if int(w["steps"]) > 1 else [t0]
        return x_w, ts_w
