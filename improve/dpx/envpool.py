"""Process pool of official Push-T keypoint environments.

Each episode is the upstream stack  MultiStepWrapper(PushTKeypointsEnv(legacy=True)) with
n_obs_steps=2, max_episode_steps=300 and the upstream 'max' reward aggregation, i.e. the
same objects the official PushTKeypointsRunner builds (minus the video wrapper, which does
not touch the dynamics).  A thin recorder logs every control step for analysis.
"""
from . import common  # noqa: F401  (env vars + sys.path)
import json
import multiprocessing as mp
import numpy as np
import gym

from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper

GOAL_POSE = np.array([256.0, 256.0, np.pi / 4])


class Recorder(gym.Wrapper):
    """Logs (action, agent pos, block pose, reward, contacts) of every control step."""

    def __init__(self, env):
        super().__init__(env)
        self.trace = []
        self.init = None

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        e = self.env
        self.trace = []
        self.init = [float(e.agent.position[0]), float(e.agent.position[1]),
                     float(e.block.position[0]), float(e.block.position[1]), float(e.block.angle)]
        return obs

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.trace.append((float(action[0]), float(action[1]),
                           float(info["pos_agent"][0]), float(info["pos_agent"][1]),
                           float(info["block_pose"][0]), float(info["block_pose"][1]),
                           float(info["block_pose"][2]), float(reward), float(info["n_contacts"])))
        return obs, reward, done, info


def make_env(kp_kwargs, max_steps=300):
    env = PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False, **kp_kwargs)
    return MultiStepWrapper(Recorder(env), n_obs_steps=2, n_action_steps=8, max_episode_steps=max_steps)


def goal_keypoints(kp_kwargs):
    """World coordinates of the 9 block keypoints when the block sits exactly on the goal."""
    import skimage.transform as st
    local = np.asarray(kp_kwargs["local_keypoint_map"]["block"], dtype=np.float64)
    tf = st.AffineTransform(rotation=GOAL_POSE[2], translation=GOAL_POSE[:2])
    return tf(local)


def _clone_sim(src, scratch):
    """Copy the physical state of PushTEnv `src` into `scratch` (privileged: reads simulator state)."""
    scratch._setup()
    scratch.block.angle = src.block.angle
    scratch.block.position = tuple(src.block.position)
    scratch.block.velocity = tuple(src.block.velocity)
    scratch.block.angular_velocity = src.block.angular_velocity
    scratch.agent.position = tuple(src.agent.position)
    scratch.agent.velocity = tuple(src.agent.velocity)


def pose_from_keypoints(local, world):
    """Rigid transform (position of body origin, angle) with world = R(angle) local + position."""
    lc, wc = local.mean(0), world.mean(0)
    a, b = local - lc, world - wc
    theta = float(np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum()))
    c, s = np.cos(theta), np.sin(theta)
    pos = wc - np.array([[c, -s], [s, c]]) @ lc
    return pos, theta


def _sim_from_obs(ms_env, scratch, local_kps, opt, rng):
    """Initialise the model simulator from what the POLICY observes (no simulator state is read).

    Block pose: rigid fit to the 9 observed keypoints.  Block velocity: finite difference of the
    last two observations (the block is quasi-static: space damping is 0, so velocity only carries
    one physics sub-step).  Agent position: observed.  Agent velocity: the agent is a kinematic
    PD-controlled body whose motion depends only on the commands the controller itself issued, so the
    controller can integrate it exactly ('track'); 'fd' uses a finite difference instead.
    """
    hist = list(ms_env.obs)
    cur = np.array(hist[-1][:20], dtype=np.float64)
    prev = np.array(hist[-2][:20], dtype=np.float64) if len(hist) > 1 else cur.copy()
    noise = float(opt.get("kp_noise", 0.0))
    if noise > 0:
        cur = cur + rng.normal(0, noise, size=20) * np.r_[np.ones(18), np.zeros(2)]
        prev = prev + rng.normal(0, noise, size=20) * np.r_[np.ones(18), np.zeros(2)]
    pos, th = pose_from_keypoints(local_kps, cur[:18].reshape(9, 2))
    pos0, th0 = pose_from_keypoints(local_kps, prev[:18].reshape(9, 2))
    dt = 1.0 / scratch.control_hz
    scratch._setup()
    scratch.block.angle = th
    scratch.block.position = tuple(pos)
    if opt.get("block_vel", "fd") == "fd":
        dth = (th - th0 + np.pi) % (2 * np.pi) - np.pi
        scratch.block.angular_velocity = dth / dt
        cog = scratch.block.center_of_gravity
        # velocity is that of the centre of gravity
        def cog_world(p, a):
            c, s = np.cos(a), np.sin(a)
            return p + np.array([c * cog[0] - s * cog[1], s * cog[0] + c * cog[1]])
        scratch.block.velocity = tuple((cog_world(pos, th) - cog_world(pos0, th0)) / dt)
    scratch.agent.position = tuple(cur[18:20])
    av = opt.get("agent_vel", "track")
    if av == "track":
        scratch.agent.velocity = tuple(ms_env.env.env.agent.velocity)
    elif av == "fd":
        scratch.agent.velocity = tuple((cur[18:20] - prev[18:20]) / dt)


def _make_scratch(kp_kwargs, opt):
    """Model simulator; `opt` may deliberately mis-specify it (ablation of model quality)."""
    scratch = PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False, **kp_kwargs)
    scratch.seed(0)
    if "agent_radius" in opt or "block_scale" in opt or "k_p" in opt:
        r, sc = float(opt.get("agent_radius", 15)), float(opt.get("block_scale", 30))
        orig_circle, orig_tee = scratch.add_circle, scratch.add_tee
        scratch.add_circle = lambda position, radius: orig_circle(position, r)
        scratch.add_tee = lambda position, angle, scale=30, **kw: orig_tee(position, angle, scale=sc, **kw)
    scratch.reset()
    if "k_p" in opt:
        scratch.k_p = float(opt["k_p"])
        scratch.k_v = 2.0 * np.sqrt(scratch.k_p)
    return scratch


def _worker(conn, kp_kwargs, max_steps):
    goal_kps = goal_keypoints(kp_kwargs)
    local_kps = np.asarray(kp_kwargs["local_keypoint_map"]["block"], dtype=np.float64)
    la_rng = np.random.default_rng(12345)
    envs = {}
    free = []
    scratches = {}
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                out = []
                for idx, seed in data:
                    env = free.pop() if free else make_env(kp_kwargs, max_steps)
                    env.seed(int(seed))
                    out.append(env.reset()[:, :20])
                    envs[idx] = env
                conn.send(np.stack(out) if out else np.zeros((0, 2, 20)))
            elif cmd == "step":
                idxs, acts = data
                obs, rew, done, nst = [], [], [], []
                for idx, act in zip(idxs, acts):
                    env = envs[idx]
                    o, r, d, _ = env.step(act)
                    obs.append(o[:, :20]); rew.append(r); done.append(d); nst.append(len(env.reward))
                conn.send((np.stack(obs), np.array(rew), np.array(done, dtype=bool), np.array(nst)))
            elif cmd == "final":
                out = {}
                for idx in data:
                    env = envs[idx]
                    rec = env.env
                    out[idx] = {"score": float(np.max(env.reward)), "steps": len(env.reward),
                                "final_reward": float(env.reward[-1]),
                                "argmax_step": int(np.argmax(env.reward))}
                conn.send(out)
            elif cmd == "trace":
                out = {}
                for idx in data:
                    rec = envs[idx].env
                    out[idx] = {"init": rec.init, "trace": np.array(rec.trace, dtype=np.float32)}
                conn.send(out)
            elif cmd == "lookahead":
                # data: idxs, cands (n, K, L, 2), opt.  Simulate every candidate with the model simulator.
                idxs, cands, opt = data
                key = json.dumps(opt, sort_keys=True)
                if key not in scratches:
                    scratches[key] = _make_scratch(kp_kwargs, opt)
                scratch = scratches[key]
                L = cands.shape[2]
                per_step = bool(opt.get("per_step", False))
                # columns: final reward, max reward, final keypoint distance, first success step (-1: none)
                #          [, keypoint distance after each of the L steps]
                res = np.zeros((len(idxs), cands.shape[1], 4 + (L if per_step else 0)), dtype=np.float64)
                for i, idx in enumerate(idxs):
                    ms = envs[idx]
                    for k in range(cands.shape[1]):
                        if opt.get("src", "obs") == "state":
                            _clone_sim(ms.env.env, scratch)
                        else:
                            _sim_from_obs(ms, scratch, local_kps, opt, la_rng)
                        rmax, r, succ, kd = 0.0, 0.0, -1, 0.0
                        for j, a in enumerate(cands[i, k]):
                            ob, r, d, info = scratch.step(a)
                            rmax = max(rmax, r)
                            if per_step:
                                kd = np.linalg.norm(ob[:18].reshape(9, 2) - goal_kps, axis=1).mean()
                                res[i, k, 4 + j:] = kd
                            if d:
                                succ = j
                                break
                        if not per_step:
                            kd = np.linalg.norm(scratch._get_obs()[:18].reshape(9, 2) - goal_kps, axis=1).mean()
                        res[i, k, :4] = (r, rmax, kd, succ)
                conn.send(res)
            elif cmd == "release":
                for idx in data:
                    free.append(envs.pop(idx))
                conn.send(None)
            elif cmd == "close":
                conn.send(None)
                break
    except (EOFError, KeyboardInterrupt):
        pass


class EnvPool:
    def __init__(self, n_workers=8, max_steps=300):
        self.kp_kwargs = PushTKeypointsEnv.genenerate_keypoint_manager_params()
        self.goal_kps = goal_keypoints(self.kp_kwargs)
        ctx = mp.get_context("fork")
        self.conns, self.procs = [], []
        for _ in range(n_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, self.kp_kwargs, max_steps), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        self.W = n_workers
        self.n = 0

    def _split(self, idxs):
        buckets = [[] for _ in range(self.W)]
        for pos, idx in enumerate(idxs):
            buckets[idx % self.W].append(pos)
        return buckets

    def reset(self, env_seeds):
        self.n = len(env_seeds)
        idxs = list(range(self.n))
        buckets = self._split(idxs)
        for w, b in enumerate(buckets):
            self.conns[w].send(("reset", [(idxs[p], env_seeds[p]) for p in b]))
        obs = np.zeros((self.n, 2, 20), dtype=np.float64)
        for w, b in enumerate(buckets):
            o = self.conns[w].recv()
            if b:
                obs[b] = o
        return obs

    def step(self, idxs, actions):
        """idxs: episode indices; actions: sequence of (h_i, 2) arrays (h_i may differ)."""
        buckets = self._split(idxs)
        for w, b in enumerate(buckets):
            if b:
                self.conns[w].send(("step", ([int(idxs[p]) for p in b], [np.asarray(actions[p]) for p in b])))
        n = len(idxs)
        obs = np.zeros((n, 2, 20), dtype=np.float64)
        rew = np.zeros(n); done = np.zeros(n, dtype=bool); nst = np.zeros(n, dtype=np.int64)
        for w, b in enumerate(buckets):
            if b:
                o, r, d, s = self.conns[w].recv()
                obs[b] = o; rew[b] = r; done[b] = d; nst[b] = s
        return obs, rew, done, nst

    def _gather(self, cmd, idxs):
        buckets = self._split(idxs)
        for w, b in enumerate(buckets):
            if b:
                self.conns[w].send((cmd, [int(idxs[p]) for p in b]))
        out = {}
        for w, b in enumerate(buckets):
            if b:
                r = self.conns[w].recv()
                if r:
                    out.update(r)
        return out

    def final(self):
        return self._gather("final", list(range(self.n)))

    def traces(self, idxs=None):
        return self._gather("trace", list(range(self.n)) if idxs is None else list(idxs))

    def lookahead(self, idxs, cands, opt=None):
        buckets = self._split(idxs)
        for w, b in enumerate(buckets):
            if b:
                self.conns[w].send(("lookahead", ([int(idxs[p]) for p in b], cands[b], opt or {})))
        res = None
        for w, b in enumerate(buckets):
            if b:
                r = self.conns[w].recv()
                if res is None:
                    res = np.zeros((len(idxs),) + r.shape[1:])
                res[b] = r
        return res

    def release(self):
        self._gather("release", list(range(self.n)))
        self.n = 0

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None)); c.recv()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2)
