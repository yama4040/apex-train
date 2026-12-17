import os, sys, io, contextlib
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ""); os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, "/home/haru1/apex-train"); os.chdir("/home/haru1/apex-train")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v20_sim as V
import check_reward_sanity_ymulti as CS
import rule_reward_ymulti as RR
from environment_ymulti import EnvironmentYMulti
with contextlib.redirect_stdout(io.StringIO()):
    import generate_eval_csv_v17b_ymulti as G
name, variant = sys.argv[1], sys.argv[2]
V.apply_variant(variant)
sc = {n: kw for n, k, kw in V.scenario_list()}
with contextlib.redirect_stdout(io.StringIO()):
    env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)
env.reset(**sc[name]); st = {"braking": False}
N = {0: "惰", 1: "力", 2: "制"}
hist = []
while True:
    a = CS.rule_greedy(env, st)
    dw = env.is_dwelling
    if dw: st["braking"] = False
    else: a = CS.apply_forbid(env, st, a)
    _, _, done = env.step(a)
    r = dict(env.last_raw_state)
    if not dw:
        bal = V.balance_case(r) if "C" in variant else None
        nm = "案C・間隔" if bal else G.case_of(r)[0]
        hist.append((env.t, r["section"], r["current_speed"], r["v_std"], N[int(a)], nm, r.get("mode")))
    if done: break
# 相に分けて、5秒未満の相の前後を表示
phases = []
for h in hist:
    if phases and phases[-1][0] == h[4] and abs(h[0] - phases[-1][2][-1][0] - 1) < 1.01:
        phases[-1][2].append(h)
    else:
        phases.append([h[4], h[0], [h]])
print(name, variant, "終", env.t, "相の数", len(phases))
for i, (n, t0, hs) in enumerate(phases):
    mark = "★短" if len(hs) < 5 else ""
    print(f"  {mark:3} t={t0:4.0f} 区間{hs[0][1]} {n}×{len(hs):3}  v {hs[0][2]:4.1f}→{hs[-1][2]:4.1f} vstd {hs[0][3]:4.1f}  {hs[0][5][:30]} / {hs[-1][5][:30]}  mode={hs[0][6]}")
