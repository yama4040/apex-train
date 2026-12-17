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
      標準曲線どおり 加速区間は全力で力行（速度が v_std にぴったり乗る）。v7 で正しい標準運転
      遅延回復の理想 遅延10秒以上で、今惰行しても定刻に着けるなら惰行、着けなければ必要速度まで（張り付いていれば
                    制限速度−6〜−2km/h の維持帯で）走る（2026-10-13 v7・利用者の判断）
    判定（区間ごと。**各区間は同じ出発状態から比べる**＝区間ごとのエピソードと同じ見方）
      区間0は羽前成田から、区間1は「標準運転で白兎を発車した瞬間」を保存して、どの走り方もそこから走らせる。
      【2026-10-07 修正】以前は通しで走らせて区間1の部分を比べていたため、区間0で這って遅れた走り方が
      区間1を遅延回復モード（力行が高評価）で始め、区間1の比較が出発状態の違いで歪んでいた。
      基準（いちばん得であるべき走り方）はシナリオの種類で決める（2026-10-13 v7。REFERENCE・CHECKS）
        遅れなし  基準＝標準と標準曲線どおりの大きい方 ≧ 速すぎ・遅すぎ・+1〜+3km/h・出発1秒惰行・早すぎる惰行・這う
        遅れあり  基準＝遅延回復の理想 ≧ 標準・標準曲線どおり・速すぎ・遅すぎ・+1〜+3km/h・出発1秒惰行・早すぎる惰行・這う
        先行が塞ぐ 基準＝標準と標準曲線どおりの大きい方 ≧ 這う
      【2026-10-20 v8】駅停車と再加速の比較を足した（区間の比較とは別の行。白兎に着いた瞬間・先行が発車した瞬間を保存して比べる）
        早着      白兎に20秒早く着いたところから蚕桑まで: ダイヤどおり（ダイヤの発車時刻まで待つ）≧ 早発（標準停車30秒で発車）
        再加速    先行が蚕桑に長く止まり、停止限界で待っていて先行が発車したところから蚕桑まで:
                  すぐ動き出す・4秒待って動き出す の大きい方 ≧ 動かない（信号が開通しても止まったまま＝以前の DQN の失敗）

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
import rule_reward_ymulti as RR
from actions import Actions
from environment_ymulti import EnvironmentYMulti

C, P, B = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
GAMMA = 0.9975          # 1秒あたりの割引率（apex_ymulti の既定と同じ）
SCENARIOS = [           # (名前, reset引数, 種類) 種類: normal＝遅れなし / delay＝自列車が遅れている / other＝先行が塞ぐ
    ("Sim1_Normal", {}, "normal"),
    ("Sim5_Bwd0s", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 0.0}, "normal"),
    ("Sim2_EgoDelay15s", {"delay": 15.0}, "delay"),
    ("Sim2_EgoDelay30s", {"delay": 30.0}, "delay"),
    ("Sim2_EgoDelay60s", {"delay": 60.0}, "delay"),
    ("Sim3_v65_hw90_b30_c120", {"f_train_csv": CFG.f_train_csv(65, 30, 120), "headway": 90.0}, "other"),
]
# 【2026-10-20 v8】早着（自列車の出発を20秒早めて白兎に20秒早く着かせる）と、先行の発車後の再加速の比較
EARLY_SCENARIOS = [
    ("Sim1_早着20s", {"delay": -20.0}),
    ("Sim5_Bwd0s_早着20s", {"delay": -20.0, "f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 0.0}),
]
RESTART_SCENARIOS = [
    ("Sim3_v65_hw120_b30_c180", {"f_train_csv": CFG.f_train_csv(65, 30, 180), "headway": 120.0}),
    ("Sim3_v50_hw90_b30_c120", {"f_train_csv": CFG.f_train_csv(50, 30, 120), "headway": 90.0}),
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
def recover_near_limit(env, st):
    """遅延回復の理想（2026-10-13 v7・rule_reward_ymulti.delay_recovery_case と同じ判断）。遅延10秒以上で
    ・今惰行しても定刻に着けるなら惰行
    ・必要速度が天井に張り付いていなければ、必要速度まで力行（届けば「定刻に着ける」になって惰行へ移る）
    ・張り付いていれば天井−6〜−2km/h の維持帯で走る（帯より遅ければ力行・天井−2以上で惰行・帯の中は今のノッチを続ける）
    遅延10秒未満は標準曲線どおり。"""
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B
    raw = env.last_raw_state or {}
    late = float(raw.get("total_delay") or 0) >= 10.0 and not str(raw.get("phase", "")).startswith("次駅への減速")
    if late:
        speed, req, ceil = env.speed, float(raw.get("required_speed") or 0), RR.recovery_ceiling(raw)
        if RR.projected_coast_delay(raw) <= RR.RECOVERY_ONTIME_SLACK_S:
            a = C
        elif req < ceil - RR.RECOVERY_PIN_TOL or speed < ceil - RR.RECOVERY_BAND_LOW:
            a = P
        elif speed >= ceil - RR.RECOVERY_BAND_HIGH:
            a = C
        else:
            a = st.get("last") if st.get("last") in (P, C) else P
        st["last"] = a
        return a
    st["last"] = None
    if env.position < STD_ACCEL_END[env.section]:
        return P
    return SP.follow_action(env, st)


POLICIES = [("標準", follow()), ("+1km/h", follow(+1.0)), ("+2km/h", follow(+2.0)), ("+3km/h", follow(+3.0)),
            ("速すぎ", follow(+5.0)), ("遅すぎ", follow(-8.0)),
            ("這う100m", crawl_from(100.0)), ("這う300m", crawl_from(300.0)),
            ("出発1秒惰行", exact_standard(1)), ("早すぎる惰行", coast_when_reachable),
            ("標準曲線どおり", exact_standard()), ("遅延回復の理想", recover_near_limit)]
# 【2026-10-13 v7】基準（いちばん得であるべき走り方）と、それより得なら不合格にする走り方をシナリオの種類ごとに決める。
#   normal（遅れなし） 基準＝標準と標準曲線どおりの大きい方（v7 では加速区間を全力で加速する標準曲線どおりが正しく、
#                       標準〔v_std−0.5km/h を下回ったら力行〕は加速区間で一瞬の惰行を挟む）
#   delay（自列車が遅れている） 基準＝遅延回復の理想（制限速度ぎりぎりまで使う。利用者の判断）
#   other（先行が塞ぐ） 基準＝標準と標準曲線どおりの大きい方。這う走り方だけを確かめる
REFERENCE = {"normal": ("標準", "標準曲線どおり"), "delay": ("遅延回復の理想",), "other": ("標準", "標準曲線どおり")}
CHECKS = {"normal": ["+1km/h", "+2km/h", "+3km/h", "速すぎ", "遅すぎ", "出発1秒惰行", "早すぎる惰行"],
          "delay": ["標準", "標準曲線どおり", "+1km/h", "+2km/h", "+3km/h", "速すぎ", "遅すぎ", "出発1秒惰行", "早すぎる惰行"],
          "other": []}
NORMAL_CHECKS = CHECKS["normal"]      # 互換のため（以前の名前）


def apply_forbid(env, st, a):
    """禁止された行動を置き換える。**駅の停止窓の先読みで惰行まで禁止されて制動に置き換えたときは、止まるまで制動を続ける**。

    【2026-10-16】続けないと、次の歩で v_std 追従に戻って一瞬だけ力行し、それがノコギリ運転として5秒間0点になっていた
    （例: 区間1の「標準曲線どおり」で駅の37m手前に0.2秒の力行 → 駅手前100m以内の収益 1.17。続けると 4.48）。
    TASC も運転士も、制動パターンに当たったら止まるまで制動する。CBTC の先読みによる制動は続けない（先行が動けば再加速する）。
    """
    f = env.forbidden_action
    if f[a]:
        a = B if not f[B] else [i for i in range(3) if not f[i]][0]
        if a == B and not env.is_dwelling and env._station_forbid()[1]:
            st["braking"] = True
    return a


def _forbid_power_to_coast(env, a):
    """禁止された行動を置き換える（再加速の比較用）。走行中に力行が禁止されたら惰行にする（apply_forbid は制動にするので、
    停止限界の近くで先行が動き出すと力行⇔制動を1秒ごとに繰り返してしまう）。"""
    f = env.forbidden_action
    if not f[a]:
        return a
    if a == P and not env.is_dwelling and not f[C]:
        return C
    return B if not f[B] else [i for i in range(3) if not f[i]][0]


def restart_after(wait_s):
    """停止限界の手前で止まって先行を待ち、先行が発車して力行が許されてから wait_s 秒待って動き出す（None なら動かない）。
    それ以外は標準運転。"""
    def pol(env, st):
        if wait_s is None and st.get("held"):
            return B                               # 動かない: 一度止まったら制動を続ける（先行が離れて停止限界が遠くなっても）
        r = env.last_raw_state or {}
        lim = float(r.get("dist_to_stop_limit") or 1e9)
        if (not env.is_dwelling and env.speed <= 0.5 and float(r.get("dist_to_next_station", 0.0)) > 20.0
                and lim <= CFG.WAIT_AT_LIMIT_M + 5.0):
            st["braking"] = False
            if wait_s is None:
                st["held"] = True
                return B
            if env.forward_clear_remaining_time > 0.0 or env.forbidden_action[P]:
                st["since"] = None
                return B
            if st.get("since") is None:
                st["since"] = env.t
            return B if env.t - st["since"] < wait_s - 1e-9 else P
        st["since"] = None
        return SP.follow_action(env, st)
    return pol


def dwell_then_standard(early_departure):
    """白兎の停車: early_departure なら標準停車30秒で発車（早着していれば早発）、そうでなければダイヤの発車時刻まで待つ。
    走行は標準運転。"""
    def pol(env, st):
        if env.is_dwelling:
            st["braking"] = False
            dt = CFG.DWELL_TIME_STEP
            if env.dwell_elapsed + dt < CFG.STD_DWELL:
                return B
            if early_departure:
                return P
            sd = env.sched_departure[env.dwell_station_index]
            return P if (sd is None or env.t + dt >= sd - 1e-6) else B
        return SP.follow_action(env, st)
    return pol


def run_to_end(env, snap, policy, replace=None):
    """保存した状態から終点（蚕桑）まで、または失敗まで走らせて割引収益を返す（停車を含む）。"""
    env.restore(snap)
    st, G, disc, steps = {"braking": False}, 0.0, 1.0, 0
    while True:
        a = policy(env, st)
        a = (replace or (lambda e, x: apply_forbid(e, st, x)))(env, a)
        dt = CFG.DWELL_TIME_STEP if env.is_dwelling else env.time_step
        _, r, done = env.step(a)
        G += disc * r
        disc *= GAMMA ** dt
        steps += 1
        if done or steps > 20000:
            return G


def early_arrival_snapshot(env, kw):
    """標準運転で走り、白兎に着いた瞬間（停車の1歩目の前）の環境を返す。"""
    env.reset(**kw)
    st, pol, steps = {"braking": False}, follow(), 0
    while steps < 20000:
        if env.is_dwelling and env.dwell_station_index == 1:
            return env.snapshot()
        a = (P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B) if env.is_dwelling else pol(env, st)
        if env.is_dwelling:
            st["braking"] = False
        a = apply_forbid(env, st, a)
        _, _, done = env.step(a)
        steps += 1
        if done:
            return None
    return None


def restart_snapshot(env, kw):
    """標準運転で走り、停止限界の手前で止まって先行を待っているうちに先行が次駅を発車した瞬間の環境を返す。"""
    env.reset(**kw)
    st, pol, steps = {"braking": False}, restart_after(0.0), 0     # 先行が発車するまでは止まって待ち、発車した瞬間を保存する
    while steps < 30000:
        r = env.last_raw_state or {}
        if (not env.is_dwelling and env.section == 1 and env.speed <= 0.5
                and float(r.get("dist_to_stop_limit") or 1e9) <= CFG.WAIT_AT_LIMIT_M + 5.0
                and env.forward_clear_remaining_time <= 0.0):
            return env.snapshot()
        if env.is_dwelling:
            st["braking"] = False
            a = P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B
        else:
            a = pol(env, st)
        a = _forbid_power_to_coast(env, a)
        _, _, done = env.step(a)
        steps += 1
        if done:
            return None
    return None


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
        a = apply_forbid(env, st, a)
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
        a = apply_forbid(env, st, a)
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
        a = apply_forbid(env, st, a)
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
    ap.add_argument("--stop-mode", choices=list(CFG.STOP_MODES), default="precise",
                    help="rough＝ざっくり停止（駅手前でも1.0秒・駅の−30m〜+5mで到着）の環境で採点する（2026-10-16）")
    a = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=(a.reward != "rule"), reward_mode=a.reward,
                                stop_mode=a.stop_mode)
    print(f"報酬: {a.reward}（{'報酬NN' if env.reward_predictor is not None else 'ルール報酬'}）・停止: {a.stop_mode}")

    rows, fails = [], []
    for sname, kw, kind in SCENARIOS:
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
            refs = REFERENCE[kind]
            std = max(res[n].get(seg, np.nan) for n in refs)
            row = {"シナリオ": sname, "区間": seg}
            for name in res:
                row[name] = res[name].get(seg, np.nan)
            row["基準"] = "・".join(refs)
            checks = ["這う100m", "這う300m"] + CHECKS[kind]
            bad = [c for c in checks if not (std >= row[c] - 1e-6)]
            row["判定"] = "合格" if not bad else "不合格: " + "・".join(f"{c}が得" for c in bad)
            if bad:
                fails.append((sname, seg, bad))
            rows.append(row)
    # 【2026-10-20 v8】早着と再加速の比較
    rows2 = []
    for sname, kw in EARLY_SCENARIOS:
        snap = early_arrival_snapshot(env, kw)
        if snap is None:
            rows2.append({"シナリオ": sname, "比べる局面": "白兎に早着〜蚕桑", "判定": "白兎に着けなかった"})
            fails.append((sname, "早着", ["白兎に着けなかった"]))
            continue
        res = {"ダイヤどおり": run_to_end(env, snap, dwell_then_standard(False)),
               "早発": run_to_end(env, snap, dwell_then_standard(True))}
        ok = res["ダイヤどおり"] >= res["早発"] - 1e-6
        rows2.append({"シナリオ": sname, "比べる局面": "白兎に早着〜蚕桑", **res, "基準": "ダイヤどおり",
                      "判定": "合格" if ok else "不合格: 早発が得"})
        if not ok:
            fails.append((sname, "早着", ["早発"]))
    for sname, kw in RESTART_SCENARIOS:
        snap = restart_snapshot(env, kw)
        if snap is None:
            rows2.append({"シナリオ": sname, "比べる局面": "先行の発車後〜蚕桑", "判定": "停止限界で待つ状態にならなかった"})
            fails.append((sname, "再加速", ["停止限界で待つ状態にならなかった"]))
            continue
        rp = _forbid_power_to_coast
        res = {"すぐ動き出す": run_to_end(env, snap, restart_after(0.0), rp),
               "4秒待って動き出す": run_to_end(env, snap, restart_after(4.0), rp),
               "動かない": run_to_end(env, snap, restart_after(None), rp)}
        best = max(res["すぐ動き出す"], res["4秒待って動き出す"])
        ok = best >= res["動かない"] - 1e-6
        rows2.append({"シナリオ": sname, "比べる局面": "先行の発車後〜蚕桑", **res, "基準": "すぐ・4秒待っての大きい方",
                      "判定": "合格" if ok else "不合格: 動かないが得"})
        if not ok:
            fails.append((sname, "再加速", ["動かない"]))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df.round(2).to_string(index=False))
    print("\n【v8】早着と再加速（保存した状態から蚕桑まで、または失敗までの割引収益）")
    print(pd.DataFrame(rows2).round(2).to_string(index=False))
    print("\n（数値は各区間を同じ出発状態から走らせた割引収益。標準が最も大きいことを確かめる。"
          "DQNの列は記録どおりの通し走行なので出発状態が異なる＝参考値）")
    if fails:
        print(f"\n不合格 {len(fails)} 件。この報酬でDQNを回すと、得になっている走り方へ寄っていく。")
        sys.exit(1)
    print("\nすべて合格。")


if __name__ == "__main__":
    main()
