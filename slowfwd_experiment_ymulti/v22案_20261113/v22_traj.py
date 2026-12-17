"""v22 の案の変種で、テストケースを規則どおり（ルール貪欲）に走らせた運転曲線（1歩ごとの記録と図）。v22_sim.py の変種をそのまま使う。
uv run python v22_traj.py <ケース,...> <変種,...> <出力の名前>"""
import os, sys, io, contextlib, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v22_sim as V
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))


def traj(args):
    ci, variant = args
    V.apply_variant(variant)
    import apex_ymulti as AX
    import generate_eval_csv_v20b_ymulti as G20B
    kw = dict(AX.TEST_CASES[ci]["kw"])
    with contextlib.redirect_stdout(io.StringIO()):
        env = V.EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)
        env.reset(**kw)
    st, rows, steps = {"braking": False}, [], 0
    while steps < 20000:
        dw = env.is_dwelling
        a = V.CS.rule_greedy(env, st)
        if dw:
            st["braking"] = False
        else:
            a = V.CS.apply_forbid(env, st, a)
        _, _, done = env.step(a)
        raw = dict(env.last_raw_state or {})
        rows.append(dict(t=float(env.t), sec=int(raw.get("section", 0) or 0), dw=bool(dw), x=float(env.position), v=float(env.speed), a=int(a),
                         mode=str(raw.get("mode") or ""), band=raw.get("fc_band_on"), top=raw.get("fc_band_top"), low=raw.get("fc_band_low"),
                         cap=raw.get("fc_cap_max"), held=raw.get("fc_held_max"), fdep=str(raw.get("forward_departed_next", "")),
                         fwd=str(raw.get("forward_info", ""))[:30], lim=raw.get("dist_to_stop_limit"), delay=raw.get("total_delay"),
                         case=G20B.case_of(dict(raw))[0] if not dw else "停車"))
        steps += 1
        if done:
            break
    return (ci, variant), rows


if __name__ == "__main__":
    cases = [int(x) for x in sys.argv[1].split(",")]
    variants = sys.argv[2].split(",")
    name = sys.argv[3]
    with Pool(10) as pool:
        res = dict(pool.map(traj, [(c, v) for c in cases for v in variants], chunksize=1))
    pickle.dump(res, open(os.path.join(HERE, f"traj_{name}.pkl"), "wb"))
    print("ok", len(res))
