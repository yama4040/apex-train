# -*- coding: utf-8 -*-
"""
報酬の健全性チェック（DQNを回す前に必ず通す・2026-10-06・設計メモ §10.26）。

決まった走り方を報酬（本番の報酬NN、またはルール報酬）で採点し、DQNが最大化する**割引収益**を比べる。
標準運転（v_std追従＋制動曲線）が「速すぎ」「這う」「遅すぎ」より得になっていなければ、
DQNはその穴を突く（実測: 報酬NNの穴を突いてテストの到達が 37 → 28/38 に悪化した・§10.24〜10.25）。

    走り方
      標準        v_std に追従し、制動曲線に乗ったら止まるまで制動
      速すぎ      v_std＋5km/h に追従（それ以外は標準と同じ）
      遅すぎ      v_std−8km/h に追従
      這う100m    駅手前100mから 8km/h を力行⇔制動の入れ替えで保ち、3m手前から制動
      這う300m    同じことを駅手前300mから
      出発1秒惰行  出発直後に1秒だけ惰行し、あとは標準運転曲線どおり（加速区間は全力で力行）
      早すぎる惰行 惰行で駅に届くと分かった時点で惰行に移る
      標準曲線どおり 加速区間は全力で力行（速度が v_std にぴったり乗る）。判定には使わない参考値
    判定（区間ごと。**各区間は同じ出発状態から比べる**＝区間ごとのエピソードと同じ見方）
      区間0は羽前成田から、区間1は「標準運転で白兎を発車した瞬間」を保存して、どの走り方もそこから走らせる。
      【2026-10-07 修正】以前は通しで走らせて区間1の部分を比べていたため、区間0で這って遅れた走り方が
      区間1を遅延回復モード（力行が高評価）で始め、区間1の比較が出発状態の違いで歪んでいた。
      速すぎ・遅すぎ・+1〜+3km/h・出発1秒惰行・早すぎる惰行 … 通常運転のシナリオ（先行・遅延なし）だけで、
                    標準 ≧ その走り方（+1〜+3km/h・出発1秒惰行・早すぎる惰行は 2026-10-13 追加）
      這う          … すべてのシナリオで、標準 ≧ その走り方

使い方:
    uv run python check_reward_sanity_ymulti.py               # 本番の報酬NNで判定
    uv run python check_reward_sanity_ymulti.py --reward rule # ルール報酬（プロンプトの下書き）で判定
    uv run python check_reward_sanity_ymulti.py --run data_ymulti/<run> --cycle <cycle>   # DQNの収益も並べる
終了コードは、すべて合格なら0、不合格があれば1。
"""
import os
import sys
import json
import argparse
import contextlib
import io

import numpy as np
import pandas as pd

import config_ymulti as CFG
import required_speed_ymulti as rsm
from actions import Actions
from environment_ymulti import EnvironmentYMulti

C, P, B = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
GAMMA = 0.9975          # 1秒あたりの割引率（apex_ymulti の既定と同じ）
SCENARIOS = [           # (名前, reset引数, 通常運転か)
    ("Sim1_Normal", {}, True),
    ("Sim5_Bwd0s", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 0.0}, True),
    ("Sim2_EgoDelay30s", {"delay": 30.0}, False),
    ("Sim3_v65_hw90_b30_c120", {"f_train_csv": CFG.f_train_csv(65, 30, 120), "headway": 90.0}, False),
]


# =============================================================================
# 走り方
# =============================================================================
import standard_policy_ymulti as SP


def follow(offset=0.0):
    """標準運転（standard_policy_ymulti。車間の標準票と同じ運転）。offset は v_std からのずれ。"""
    return lambda env, st: SP.follow_action(env, st, offset)


def crawl_from(dist_start_m, v_crawl=8.0):
    def pol(env, st):
        arr = env.arrival_station["position"]
        dist_m = (arr - env.position) * 1000.0
        if dist_m < dist_start_m:
            if dist_m < 3.0 or st["braking"]:
                st["braking"] = True
                return B
            return P if env.speed < v_crawl else B
        if rsm.station_stop_distance_m(env.speed, arr) >= dist_m - dist_start_m:
            return B
        tgt = max(env.v_std_table.v_std(env.section, env.position), 8.0)
        return P if env.speed < tgt - 0.5 else C
    return pol


def _std_accel_end():
    """標準運転曲線が出発してから最初に力行をやめる位置（区間ごと）。ここまでは標準運転曲線も全力で加速している。"""
    out = {}
    for sec, fn in ((0, "standard_curve_11.csv"), (1, "standard_curve_12.csv")):
        d = pd.read_csv(os.path.join(CFG.STANDARD_CURVE_DIR, fn))
        a = d["action"].astype(int).tolist()
        k = next(i for i in range(1, len(a)) if a[i] != a[1])
        out[sec] = float(d["position"].iloc[k])
    return out


STD_ACCEL_END = _std_accel_end()


def exact_standard(coast_first=0):
    """標準運転曲線どおり: 加速区間は全力で力行する（速度が v_std にぴったり乗る）。その後は標準と同じ。
    coast_first 秒だけ、出発直後に惰行を挟む。"""
    def pol(env, st):
        st["n"] = st.get("n", 0) + 1
        if st["n"] <= coast_first:
            return C
        if (not st.get("braking") and not SP.brake_needed(env)
                and env.position < STD_ACCEL_END[env.section]):
            return P
        return SP.follow_action(env, st)
    return pol


def coast_when_reachable(env, st):
    """惰行で駅に届くと分かった時点で惰行に移り、制動曲線に乗ったら制動する（早すぎる惰行）。"""
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B
    raw = env.last_raw_state or {}
    if st.get("coasting") or (float(raw.get("coast_reachable", 0) or 0) >= 0.5 and env.speed > 20.0):
        st["coasting"] = True
        return C
    return P


# 【2026-10-13】v_std を少し上回る走り方（＋1〜＋3km/h）を足した。＋5km/hだけでは、報酬NNが v_std＋0〜2km/h の
# 力行を高く（0.89）惰行を低く（0.31）評価している穴を見逃し、DQN が区間0で標準より2〜3km/h速く走っていた
# （報酬NNの収益は ＋1km/h 42.41 ＞ 標準 41.51。ルール報酬では 標準60.4 ＞ ＋1 51.1 ＞ ＋2 37.5 ＞ ＋3 33.4）
# 【2026-10-13 夜】出発1秒惰行・早すぎる惰行・標準曲線どおりを足した。報酬NNが「直前のノッチ」を手がかりに
# 加速区間の力行を採点しており（直前が制動30秒＝0.48、直前が惰行1秒＝1.00）、出発直後に1秒だけ惰行を挟むと
# 区間0で 55.94 ＞ 標準 49.59 と得になっていた（DQN 20261012175044_split のテスト248回中110回がこの走り方）
POLICIES = [("標準", follow()), ("+1km/h", follow(+1.0)), ("+2km/h", follow(+2.0)), ("+3km/h", follow(+3.0)),
            ("速すぎ", follow(+5.0)), ("遅すぎ", follow(-8.0)),
            ("這う100m", crawl_from(100.0)), ("這う300m", crawl_from(300.0)),
            ("出発1秒惰行", exact_standard(1)), ("早すぎる惰行", coast_when_reachable),
            ("標準曲線どおり", exact_standard())]
# 通常運転のシナリオで「標準 ≧ その走り方」を確かめる走り方。標準曲線どおりは判定に使わない（参考値）。
# 加速区間で速度が v_std とぴったり一致すると、規則の「v_std を少し上回ったときの力行（継続5秒以上 0.4）」が
# 差 +0.00 に当たってしまい、ルール報酬でも標準（v_std−0.5km/h を下回ったら力行）より低くなるため
NORMAL_CHECKS = ["+1km/h", "+2km/h", "+3km/h", "速すぎ", "遅すぎ", "出発1秒惰行", "早すぎる惰行"]


def section_starts(env, kw):
    """標準運転で走り、各区間の出発時点の環境を保存する（区間1は白兎を発車した直後）。"""
    env.reset(**kw)
    starts = {0: env.snapshot()} if not env.is_dwelling else {}
    st, pol = {"braking": False}, follow()
    steps = 0
    while True:
        was = env.is_dwelling
        if env.is_dwelling:
            a = P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B
            st["braking"] = False
        else:
            a = pol(env, st)
        f = env.forbidden_action
        if f[a]:
            a = B if not f[B] else [i for i in range(3) if not f[i]][0]
        _, _, done = env.step(a)
        steps += 1
        if was and not env.is_dwelling and not done:
            starts[env.section] = env.snapshot()
        if done or steps > 20000:
            return starts


def run_section(env, snap, policy):
    """保存した出発状態から1区間だけ走らせ、区間の割引収益を返す（次の駅に着いたら終わり）。"""
    env.restore(snap)
    sec0, st, G, disc, steps = env.section, {"braking": False}, 0.0, 1.0, 0
    while True:
        a = policy(env, st)
        f = env.forbidden_action
        if f[a]:
            a = B if not f[B] else [i for i in range(3) if not f[i]][0]
        dt = env.time_step
        _, r, done = env.step(a)
        G += disc * r
        disc *= GAMMA ** dt
        steps += 1
        if done or env.is_dwelling or env.section != sec0 or steps > 20000:
            return G


def run(env, kw, policy=None, actions=None):
    """1エピソード走らせ、区間ごと（各区間の出発時点から割り引く）と停車の収益を返す（DQNの記録の採点用）。"""
    env.reset(**kw)
    st = {"braking": False}
    G, disc = {}, {}
    it = iter(actions) if actions is not None else None
    steps = 0
    while True:
        key = "停車" if env.is_dwelling else f"区間{env.section}"
        if key not in G:
            G[key], disc[key] = 0.0, 1.0
        if it is not None:
            a = next(it, B)
        elif env.is_dwelling:
            a = P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B
            st["braking"] = False
        else:
            a = policy(env, st)
        f = env.forbidden_action
        if f[a]:
            a = B if not f[B] else [i for i in range(3) if not f[i]][0]
        dt = env.time_step
        _, r, done = env.step(a)
        G[key] += disc[key] * r
        disc[key] *= GAMMA ** dt
        steps += 1
        if done or steps > 20000:
            break
    G["到着遅延"] = env.t - CFG.total_scheduled_time()
    G["到達"] = bool(env.goal_reached)
    return G


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="DQNを回す前の報酬の健全性チェック")
    ap.add_argument("--reward", choices=["auto", "nn", "rule"], default="auto")
    ap.add_argument("--run", default=None, help="DQNの run ディレクトリ（テストの操作列を同じ報酬で採点して並べる）")
    ap.add_argument("--cycle", default=None)
    a = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=(a.reward != "rule"), reward_mode=a.reward)
    print(f"報酬: {a.reward}（{'報酬NN' if env.reward_predictor is not None else 'ルール報酬'}）")

    rows, fails = [], []
    for sname, kw, normal in SCENARIOS:
        starts = section_starts(env, kw)
        res = {name: {f"区間{k}": run_section(env, snap, pol) for k, snap in starts.items()}
               for name, pol in POLICIES}
        if a.run and a.cycle:
            import glob
            for meta in glob.glob(os.path.join(a.run, f"{a.cycle}_*_meta.json")):
                if json.load(open(meta, encoding="utf-8"))["desc"] == sname:
                    amap = {"惰行中": C, "力行（加速）中": P, "ブレーキ（減速）中": B}
                    log = meta[:-len("_meta.json")] + ".csv"
                    acts = [amap[x] for x in pd.read_csv(log, low_memory=False).current_notch]
                    res["DQN"] = run(env, kw, actions=acts)
                    break
        for seg in ("区間0", "区間1"):
            std = res["標準"].get(seg, np.nan)
            row = {"シナリオ": sname, "区間": seg}
            for name in res:
                row[name] = res[name].get(seg, np.nan)
            checks = ["這う100m", "這う300m"] + (NORMAL_CHECKS if normal else [])
            bad = [c for c in checks if not (std >= row[c] - 1e-6)]
            row["判定"] = "合格" if not bad else "不合格: " + "・".join(f"{c}が得" for c in bad)
            if bad:
                fails.append((sname, seg, bad))
            rows.append(row)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df.round(2).to_string(index=False))
    print("\n（数値は各区間を同じ出発状態から走らせた割引収益。標準が最も大きいことを確かめる。"
          "DQNの列は記録どおりの通し走行なので出発状態が異なる＝参考値）")
    if fails:
        print(f"\n不合格 {len(fails)} 件。この報酬でDQNを回すと、得になっている走り方へ寄っていく。")
        sys.exit(1)
    print("\nすべて合格。")


if __name__ == "__main__":
    main()
