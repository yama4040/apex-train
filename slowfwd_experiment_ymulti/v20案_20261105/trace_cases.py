"""規則どおりの走り（ルール貪欲）の各歩に、当たっている規則の局面の名前を付けて、ひと続きの区間ごとにまとめて表示する（試算・CPU）。

使い方（作業フォルダで）:
  CUDA_VISIBLE_DEVICES="" uv run python <このファイル> <ケース番号> [変種]
"""
import os
import sys
import io
import contextlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, "/home/haru1/apex-train")
os.chdir("/home/haru1/apex-train")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import noslow_sim as NS
import check_reward_sanity_ymulti as CS
import rule_reward_ymulti as RR
from environment_ymulti import EnvironmentYMulti

with contextlib.redirect_stdout(io.StringIO()):
    import generate_eval_csv_v17b_ymulti as G

N = {0: "惰", 1: "力", 2: "制"}


def main():
    ci = int(sys.argv[1])
    variant = sys.argv[2] if len(sys.argv) > 2 else "v19"
    NS.apply_variant(variant)
    cases = NS.build_cases()
    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)
    env.reset(**cases[ci]["kw"])
    st = {"braking": False}
    runs = []
    forced = 0
    while True:
        forb = list(env.forbidden_action)
        a = CS.rule_greedy(env, st)
        if not env.is_dwelling:
            a = CS.apply_forbid(env, st, a)
        dw = env.is_dwelling
        _, _, done = env.step(a)
        r = dict(env.last_raw_state)
        if not dw:
            name, _cap = G.case_of(r)
            if forb[1] and forb[0] and a == 2:
                forced += 1
                name += "［強制制動］"
            key = (r["section"], name, r.get("mode"))
            info = (env.t, r["current_speed"], r["v_std"], r["signal_speed"], N[int(a)], r.get("forward_departed_next"),
                    float(r.get("headway_deviation") or 0.0))
            if runs and runs[-1][0] == key:
                runs[-1][2].append(info)
            else:
                runs.append([key, info, [info]])
        if done:
            break
    print(f"case {ci} {cases[ci]['desc']} 変種 {variant}: 終 t={env.t:.0f}（遅れ {env.t - 340:+.0f}秒）・強制制動 {forced} 歩")
    for key, first, infos in runs:
        sec, name, mode = key
        t0, t1 = infos[0][0], infos[-1][0]
        notes = "".join(sorted(set(i[4] for i in infos)))
        v0, v1 = infos[0][1], infos[-1][1]
        print(f"  区間{sec} t={t0:4.0f}〜{t1:4.0f} {name[:34]:34} mode={str(mode)[:13]:13} ノッチ{notes:3} "
              f"v {v0:4.1f}→{v1:4.1f} vstd {infos[0][2]:4.1f} 信号 {infos[0][3]:4.1f} 先行 {infos[0][5]} 乖離 {infos[0][6]:+.0f}")


if __name__ == "__main__":
    main()
