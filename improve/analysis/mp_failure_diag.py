"""Per-decision look-ahead statistics of the model-predictive planner on hard states."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dpx import common
from dpx.common import load_policy, setup_torch, episode_generator
import numpy as np, torch
from dpx.envpool import EnvPool
from dpx.planner import Planner
setup_torch()
arch, ckpt = sys.argv[1], sys.argv[2]
seeds = [int(s) for s in sys.argv[3].split(',')]
K = int(sys.argv[4]) if len(sys.argv) > 4 else 8
pol, _ = load_policy(arch, ckpt)
pool = EnvPool(n_workers=6)
goal = pool.goal_kps
SIM = {"src": "obs", "agent_vel": "fd", "block_vel": "fd"}
planner = Planner(pol, dict(sampler="ddim", steps=10, spacing="trailing", K=K, select="sim", sim_metric="kpdist", sim_h="full", sim_opt=SIM), goal_kps=goal)
n = len(seeds); obs = pool.reset(seeds); gens = [episode_generator(s, 0) for s in seeds]
state = planner.new_state(n); done = np.zeros(n, bool)
cap = {}; orig = pool.lookahead
def spy(idxs, cands, o=None):
    r = orig(idxs, cands, o); cap['res'] = r; cap['idxs'] = np.array(idxs); return r
pool.lookahead = spy
log = {s: [] for s in seeds}
while not done.all():
    act = np.flatnonzero(~done)
    ob = torch.from_numpy(obs[act].astype(np.float32)).to(planner.device)
    actions, info = planner.plan(ob, [gens[i] for i in act], state, act, pool)
    cur = np.linalg.norm(obs[act][:, -1, :18].reshape(-1, 9, 2) - goal, axis=-1).mean(-1)
    kd = cap['res'][..., 2]
    for j, i in enumerate(act):
        log[seeds[i]].append((cur[j], kd[j].min(), np.median(kd[j]), kd[j].max(), obs[i][-1, 18], obs[i][-1, 19]))
    o, r, d, _ = pool.step(act, actions); obs[act] = o; done[act] = d
fin = pool.final(); pool.close()
for i, s in enumerate(seeds):
    L = np.array(log[s])
    print(f"\nstate {s}  score {fin[i]['score']:.3f} steps {fin[i]['steps']}")
    print("  dec: cur kpdist | best / median / worst candidate after look-ahead | agent xy")
    for t in range(0, min(len(L), 16)):
        print(f"   {t:2d}: {L[t,0]:6.1f} | {L[t,1]:6.1f} {L[t,2]:6.1f} {L[t,3]:6.1f} | ({L[t,4]:3.0f},{L[t,5]:3.0f})")
