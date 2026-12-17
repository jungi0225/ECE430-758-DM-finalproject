"""Write the frozen method lists of the confirmatory evaluation (see protocol_final.json).

  python make_final_methods.py <tau> [sampler]
"""
import json
import sys

TAU = float(sys.argv[1]) if len(sys.argv) > 1 else 1.3
SAMPLER = sys.argv[2] if len(sys.argv) > 2 else "ddim"
SIM = {"src": "obs", "agent_vel": "fd", "block_vel": "fd"}
few = dict(sampler=SAMPLER, steps=10, spacing="trailing", eta=0.0)
mp = dict(few, select="sim", sim_metric="kpdist", sim_h="full", sim_opt=SIM, init_temp=TAU)

# ---------------------------------------------------------------- fast samplers (one sample per decision)
S = {}
for n in (2, 3, 5, 10, 20, 50):
    S[f"ddim_trail_{n}"] = dict(sampler="ddim", steps=n, spacing="trailing", eta=0.0)
for n in (5, 10, 20):
    S[f"dpmpp_trail_{n}"] = dict(sampler="dpmpp2m", steps=n, spacing="trailing")
for n in (10, 20, 50):
    S[f"anc_trail_{n}"] = dict(sampler="ddim", steps=n, spacing="trailing", eta=1.0)
for n in (5, 10, 20):
    S[f"ddim_lead_{n}"] = dict(sampler="ddim", steps=n, spacing="leading", eta=0.0, clip_eps=False)
S["dpmpp_trail_32"] = dict(sampler="dpmpp2m", steps=32, spacing="trailing")
S["anc_trail_32"] = dict(sampler="ddim", steps=32, spacing="trailing", eta=1.0)
# 5-step grid chosen on development states (start 95, end 5 instead of the trailing 99 -> 19)
S["ddim5_s95_e5"] = dict(sampler="ddim", steps=5, spacing="custom", t_start=95, t_end=5, eta=0.0)
json.dump(S, open("methods/final_samplers.json", "w"), indent=1)

# ---------------------------------------------------------------- model-predictive best-of-K
M = {}
M["mp_k8"] = dict(mp, K=8)                                   # main method
for K in (2, 4, 16):
    M[f"mp_k{K}"] = dict(mp, K=K)
M["k1_tau"] = dict(few, init_temp=TAU)                       # K=1 at the same proposal temperature
M["mp_k8_tau1"] = dict(mp, K=8, init_temp=1.0)               # no tempering
M["medoid_k8"] = dict(few, K=8, select="medoid", init_temp=TAU)   # selection without a reward
M["rand_k64"] = dict(mp, K=64, proposal="random", init_temp=1.0)  # look-ahead without the diffusion prior
# breadth vs depth at <= 100 denoiser evaluations per decision
M["mp_k4_n20"] = dict(mp, K=4, steps=20)
M["mp_k2_n50"] = dict(mp, K=2, steps=50)
M["mp_k16_n5"] = dict(mp, K=16, steps=5, spacing="custom", t_start=95, t_end=5)
# quality of the scoring model
M["mp_k8_noise10"] = dict(mp, K=8, sim_opt=dict(SIM, kp_noise=10.0))    # 10 px noise on the observed keypoints
M["mp_k8_radius12"] = dict(mp, K=8, sim_opt=dict(SIM, agent_radius=12))  # wrong pusher radius (15 -> 12)
# design choices
M["mp_k8_dpmpp"] = dict(mp, K=8, sampler="dpmpp2m")          # candidate sampler
M["mp_k8_exec"] = dict(mp, K=8, sim_h=None)                  # look-ahead only over the executed 8 actions
M["mp_k8_cov"] = dict(mp, K=8, sim_metric="final")           # sparse reward: coverage after the look-ahead
json.dump(M, open("methods/final_mp.json", "w"), indent=1)

# one policy that mixes the proposals of the three training seeds (3 candidates each)
X = {"mix3_k9": dict(mp, K=9, ensemble=["train_0", "train_1", "train_2"], mixture=True)}
json.dump(X, open("methods/final_mix.json", "w"), indent=1)

# CNN only: the policy's own imagined observations as the scoring model
C = {"imagine_k8": dict(few, K=8, select="goal", init_temp=TAU),
     "imagine_k8_tau1": dict(few, K=8, select="goal")}
json.dump(C, open("methods/final_cnn_only.json", "w"), indent=1)
print(len(S), len(M), len(X), len(C), "methods; tau =", TAU, "sampler =", SAMPLER)
