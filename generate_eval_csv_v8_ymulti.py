# -*- coding: utf-8 -*-
"""
v8（2026-10-20・利用者の判断）で規則が変わった2つの局面を、LLM 評価用CSVにする（設計メモ §10.43）。

  A 先行の発車後の再加速 … 先行待ち（どのノッチも0.5）は「先行がまだ次駅にいる（先行クリア残時間が正）か、停止限界が近すぎて
    力行できない」ときだけになった。先行が発車して動き出せるようになったら、信号開通後の再加速（力行0.9・惰行と制動0.05）で評価する。
  C 早着したときの発車 … ダイヤの発車時刻（標準運転時分と標準停車時間を足した時刻。白兎は210秒）より前の発車は早発
    （発車0.1・待機0.9）。状況①②・間隔調整・後続の接近によらない（状況③はそのまま）。待機の減点は「発車予定」
    （標準停車30秒の終わりとダイヤの発車時刻の遅い方）からの超過で数える。

局面（rule_reward_ymulti と同じ判定で分ける）:
   A1 先行待ち（先行がまだ次駅にいる）                         どのノッチも0.5
   A2 先行待ち（先行は発車したが、停止限界が近すぎて力行できない）  どのノッチも0.5
   A3 信号開通後の再加速（止まっている）                        力行0.9・惰行と制動0.05
   A4 信号開通後の再加速（5km/h未満で動き出した）                同上
   A5 再加速のあと（停止限界で待ったあと 5〜25km/h）             減速フェーズの規則（v8 で変わらない。対照）
   C1 早着中・状況①                                          待機0.9・発車0.1
   C2 早着中・状況②                                          同上
   C3 早着中・状況③                                          状況③の値（待機0.9・発車0.05）
   C4 早着中・後続が詰まっている（乖離＋60秒以上）               待機0.9・発車0.1（以前は発車0.9）
   C5 早着中・前が詰まっている（乖離−60秒以下）                  待機0.9・発車0.1
   C6 早着した列車の発車時刻ちょうど（発車予定からの超過5秒以下）    状況①②の値（状況①なら発車0.9・待機0.35）
   C7 早着した列車が発車時刻を過ぎた（発車予定からの超過5〜60秒）   同上（待機は発車予定からの超過で減点）

候補の集め方:
  A 先行が次駅に長く止まるシナリオ（区間1: 先行が蚕桑に120〜420秒／区間0: 先行が白兎に300・420秒／指令交信5種）で、
    自列車は指令に従わず定時に発車し、標準運転（v_std・＋3・−5km/h）で停止限界まで詰める。停止限界で止まったら、
    先行が発車して力行が許されてから 0・4・8秒待って動き出す（待つ間が A3）。あわせて DQN（--dqn-run）の最後の2サイクルの
    テスト走行を記録どおりに再生する（先行が蚕桑に止まるテストで、動き出さずに打ち切られた走行を含む）。
  C 早着させるシナリオ（自列車の出発を5〜40秒早める／定時に出て速く走る〔v_std＋3・＋5・＋8km/h・過剰力行・遅延回復の方策〕）×
    先行（なし・普通・蚕桑に長く止まる・指令交信）× 後続（なし・定時・120秒・360秒遅れ・75秒と100秒早い）で、白兎で発車予定の60秒後まで待つ。
    後続が早い（標準より近い）シナリオが無いと、早着した列車は後続より前に出るので「早着中に後続が詰まっている」状態ができない。
    状態は1秒ごとに変わるので、早着中は2秒ごと・発車時刻ちょうどは1秒ごと・過ぎてからは5秒ごとに候補にする
    （A は先行待ち10秒ごと・再加速のあと2秒ごと・その間は1歩ごと）。
  決まった方策は次の DQN と同じ停止のモード（--stop-mode・既定 rough＝1秒刻み）で、DQN の再生は記録したときのモードで走らせる。

選び方: 局面 × 区間（A のみ）× 列車 × 指令 の区分ごとに、候補の数の√に比例して状態を配り（1区分2状態以上）、区分の中では
互いに離れた順に選ぶ（特徴量106列を候補全体で標準化した距離）。v8 で規則が変わったのはこの局面そのものなので、学習データから
遠いかどうかでは絞らない（同じ状態でも v7 以前のラベルは規則が古い）。特徴量がまったく同じ候補は1つにまとめる。
確認用は局面ごとに --check-per-group 状態（既定 A 3・C 2〜3）を、主な数値（先行クリア残時間・停止限界までの距離・速度・
ダイヤの発車時刻までの残り・発車予定からの超過・状況の余裕・乖離）が散らばるように先に選び、学習用からは外す。

出力（どれも学習データ置き場には直接入れない。評価の出力先を refresh_train_data_ymulti.SOURCES に v8 で登録して取り込む）:
  評価用csv_Yamagata_v8_check/    確認用（既定 約60行・**学習には入れない**）。参考/確認の状態.csv に v8 のルール報酬を並べる
  評価用csv_Yamagata_v8_restart/  A の学習用（--restart-rows・既定500行以下）
  評価用csv_Yamagata_v8_early/    C の学習用（--early-rows・既定500行）

使い方:
    uv run python generate_eval_csv_v8_ymulti.py --plan               # 局面ごとの候補の数と配り方だけ
    uv run python generate_eval_csv_v8_ymulti.py                      # 書き出す
    uv run python generate_eval_csv_v8_ymulti.py --reuse-candidates   # 前回集めた候補を使い回す
"""
import os
import io
import csv
import json
import math
import argparse
import contextlib
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config_ymulti as CFG
import reward_features_ymulti as rf
import rule_reward_ymulti as RR
import standard_policy_ymulti as SP
import generate_eval_csv_ymulti as G
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_trains_ymulti as TR
from generate_eval_csv_visited_ymulti import farthest_points, available_cycles

DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261019181211_split")
OUT_CHECK = "評価用csv_Yamagata_v8_check"
OUT_RESTART = "評価用csv_Yamagata_v8_restart"
OUT_EARLY = "評価用csv_Yamagata_v8_early"
STOP_MODE = "rough"            # 決まった方策の停止のモード（main() が --stop-mode で上書き。並列のワーカーは fork で引き継ぐ）
C_, P_, B_ = COV.C_, COV.P_, COV.B_
_num = TR._num
GROUP_LABEL = {
    "A1": "先行待ち（先行がまだ次駅にいる）",
    "A2": "先行待ち（先行は発車・力行できない）",
    "A3": "信号開通後の再加速（止まっている）",
    "A4": "信号開通後の再加速（5km/h未満）",
    "A5": "再加速のあと（5〜25km/h・対照）",
    "C1": "早着中・状況①",
    "C2": "早着中・状況②",
    "C3": "早着中・状況③",
    "C4": "早着中・後続が詰まっている",
    "C5": "早着中・前が詰まっている",
    "C6": "早着した列車の発車時刻ちょうど",
    "C7": "早着した列車が発車時刻を過ぎた",
}
# 候補にする間隔[秒]（同じ走行・同じ局面の中）。発車の瞬間は間隔によらず候補にする
SAMPLE_GAP = {"A1": 10.0, "A2": 0.0, "A3": 0.0, "A4": 0.0, "A5": 2.0,
              "C1": 2.0, "C2": 2.0, "C3": 2.0, "C4": 2.0, "C5": 2.0, "C6": 1.0, "C7": 5.0}
CHECK_PER_GROUP = {"A1": 3, "A2": 3, "A3": 3, "A4": 2, "A5": 2,
                   "C1": 3, "C2": 2, "C3": 2, "C4": 2, "C5": 2, "C6": 2, "C7": 2}
# 学習用の状態を局面に配る割合。A1 は v8 で値が変わらず（どのノッチも0.5）、学習データにも先行待ちの行がすでにある
# （評価し直しで185行）ので少なくする。足りない局面の余りは、候補の残っている局面へ割合に応じて回す
GROUP_SHARE = {"A1": 0.10, "A2": 0.20, "A3": 0.30, "A4": 0.20, "A5": 0.20,
               "C1": 0.25, "C2": 0.10, "C3": 0.10, "C4": 0.15, "C5": 0.10, "C6": 0.15, "C7": 0.15}


# =============================================================================
# シナリオ
# =============================================================================
def build_restart_scenarios():
    """A: 先行が次駅に長く止まり、自列車が停止限界まで詰めて待つシナリオ。"""
    f = CFG.f_train_csv
    sc = []
    for coast in (50, 65):
        for c in (120, 180, 300, 420):          # 区間1: 先行が蚕桑に止まる時間
            for hw in (60, 90, 120):
                for bd in (None, 120.0):
                    kw = {"f_train_csv": f(coast, 30, c), "headway": float(hw)}
                    if bd is not None:
                        kw["backward_delay"] = bd
                    sc.append((f"aC_v{coast}_c{c}_hw{hw}_bw{'なし' if bd is None else int(bd)}", kw))
        for b in (300, 420):                    # 区間0: 先行が白兎に止まる時間
            for hw in (60, 90, 120):
                for bd in (None, 0.0):
                    kw = {"f_train_csv": f(coast, b, 30), "headway": float(hw)}
                    if bd is not None:
                        kw["backward_delay"] = bd
                    sc.append((f"aB_v{coast}_b{b}_hw{hw}_bw{'なし' if bd is None else int(bd)}", kw))
    for dtype in ("sick", "accident", "door", "emergency", "adjust"):
        for station in (1, 2):
            for hw in (90, 120):
                kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(65, dtype, station), "headway": float(hw),
                      "dispatch": {"type": dtype, "station": station}}
                if station == 1:
                    kw["start_dwell"] = True
                sc.append((f"aD_{dtype}_st{station}_hw{hw}", kw))
    return sc


def build_early_scenarios():
    """C: 白兎に早着するシナリオ（自列車の出発を早める／定時に出て速く走る）。"""
    f = CFG.f_train_csv
    sc = []
    fwd = ((65, 30, 30, 120), (65, 30, 30, 90), (50, 30, 30, 150), (55, 30, 60, 90),
           (65, 30, 120, 120), (65, 30, 180, 120))
    for d in (0, -5, -10, -20, -40):
        sc.append((f"eS_d{d}", {"delay": float(d)}))
        for coast, b, c, hw in fwd:
            for bd in (None, 0.0, 120.0, 360.0):
                kw = {"delay": float(d), "f_train_csv": f(coast, b, c), "headway": float(hw)}
                if bd is not None:
                    kw["backward_delay"] = bd
                sc.append((f"eF_d{d}_v{coast}_c{c}_hw{hw}_bw{'なし' if bd is None else int(bd)}", kw))
        # 後続が標準より近い（出発を75・100秒早める＝助走を延ばす）。早着した列車は後続より前に出るので、これが無いと
        # 「早着中に後続が詰まっている（乖離＋60秒以上）」の状態が1つもできない
        for coast, b, c, hw in fwd[:2] + fwd[3:4]:
            for bd in (-75.0, -100.0):
                kw = {"delay": float(d), "f_train_csv": f(coast, b, c), "headway": float(hw), "backward_delay": bd}
                sc.append((f"eF_d{d}_v{coast}_c{c}_hw{hw}_bw{int(bd)}", kw))
        for dtype in ("sick", "accident", "door", "emergency", "adjust"):   # 当該駅＝蚕桑（白兎に留まるのが正解）
            for bd in (None, 120.0):
                kw = {"delay": float(d), "f_train_csv": CFG.f_train_csv_for_dispatch(65, dtype, 2), "headway": 120.0,
                      "dispatch": {"type": dtype, "station": 2}}
                if bd is not None:
                    kw["backward_delay"] = bd
                sc.append((f"eD_d{d}_{dtype}_bw{'なし' if bd is None else int(bd)}", kw))
    return sc


def build_all_scenarios():
    sc = build_restart_scenarios() + build_early_scenarios()
    names = [n for n, _ in sc]
    assert len(names) == len(set(names)), "シナリオの名前が重なっている"
    for n, kw in sc:
        if kw.get("f_train_csv"):
            assert os.path.exists(kw["f_train_csv"]), f"先行列車のCSVがありません: {kw['f_train_csv']}（{n}）"
    return sc


def build_jobs(dqn_run, dqn_cycles):
    """(種類, …, シナリオ名) のリスト。種類: rs＝停止限界で待ってから動き出す／sp＝v_std＋offset／pol＝決まった方策／dqn＝再生。"""
    jobs = []
    for sname, _kw in build_restart_scenarios():
        for off in (0.0, 3.0, -5.0):
            for wait_s in (0, 4, 8):
                jobs.append(("rs", off, wait_s, "on_time", sname))
        jobs.append(("rs", 0.0, 0, "wait_for_forward", sname))
    for sname, kw in build_early_scenarios():
        if kw.get("delay", 0.0) < 0.0:
            for off in (0.0, 3.0):
                jobs.append(("sp", off, "hold60", sname))
        else:
            for off in (3.0, 5.0, 8.0):
                jobs.append(("sp", off, "hold60", sname))
            for pname in ("over_power", "delay_recovery"):
                jobs.append(("pol", pname, "hold60", sname))
    if dqn_run and os.path.isdir(dqn_run):
        for c in (dqn_cycles or available_cycles(dqn_run)[-2:]):
            for ci in range(64):
                p = os.path.join(dqn_run, f"{c}_{ci}.csv")
                if os.path.exists(p) and os.path.exists(p[:-4] + "_meta.json"):
                    jobs.append(("dqn", os.path.basename(os.path.normpath(dqn_run)), c, ci))
    return jobs


def job_tag(job):
    if job[0] == "rs":
        return f"rs{job[1]:+.0f}w{job[2]}__{job[3]}__{job[4]}"
    if job[0] == "sp":
        return f"sp{job[1]:+.0f}__{job[2]}__{job[3]}"
    if job[0] == "pol":
        return f"{job[1]}__{job[2]}__{job[3]}"
    return f"{job[1]}__c{job[2]}__ci{job[3]}"


def job_is_early(job):
    return job[0] in ("sp", "pol")


# =============================================================================
# 走らせ方
# =============================================================================
def restart_action(env, st, off, wait_s):
    """標準運転（v_std＋off）。停止限界の手前で止まったら、先行が発車して力行が許されてから wait_s 秒待って動き出す。"""
    r = env.last_raw_state or {}
    if (not env.is_dwelling and env.speed <= 0.5 and _num(r, "dist_to_next_station") > 20.0
            and _num(r, "dist_to_stop_limit", 1e9) <= CFG.WAIT_AT_LIMIT_M + 5.0):
        st["braking"] = False                    # 止まったのは先行のため（駅の制動曲線の覚えを外す）
        if env.forward_clear_remaining_time > 0.0 or env.forbidden_action[P_]:
            st["since"] = None
            return B_
        if st.get("since") is None:
            st["since"] = env.t
        if env.t - st["since"] < wait_s - 1e-9:
            return B_
        return P_
    st["since"] = None
    return SP.follow_action(env, st, off)


def safe(env, a):
    """禁止された行動を置き換える。走行中に力行が禁止されたら惰行（許されなければ制動）にする。
    SP.safe は制動に置き換えるので、停止限界の近くで先行が動き出すと力行⇔制動を1秒ごとに繰り返し、ノコギリ運転の状態ばかりになる。"""
    f = env.forbidden_action
    if not f[a]:
        return a
    if env.is_dwelling:
        return B_ if not f[B_] else P_
    if a == P_ and not f[C_]:
        return C_
    return B_ if not f[B_] else [i for i in range(3) if not f[i]][0]


def dwell_act(env, kind):
    """駅停車中の行動。hold60 は発車予定（標準停車30秒の終わりとダイヤの発車時刻の遅い方）から60秒待って発車する。"""
    if kind != "hold60":
        return G.dwell_action(env, kind)
    dt = CFG.DWELL_TIME_STEP
    e = env.dwell_elapsed + dt                   # この歩を終えたときの停車経過
    idx = env.dwell_station_index
    sd = env.sched_departure[idx] if idx is not None else None
    rem = (sd - (env.t + dt)) if sd is not None else -1e9
    over = max(0.0, min(e - CFG.STD_DWELL, -rem))
    return P_ if (e >= CFG.STD_DWELL and rem <= 0.0 and over >= 60.0) else B_


def walk(env, job, scenarios, before=None, after=None, max_steps=30000):
    """job を走らせる。before(k) は歩 k を進める前、after(k, a) は進めた後に呼ぶ。早着の走行は白兎を発車したら止める。"""
    if job[0] == "dqn":
        _, run, c, ci = job
        p = os.path.join("data_ymulti", run, f"{c}_{ci}.csv")
        meta = json.load(open(p[:-4] + "_meta.json", encoding="utf-8"))
        log = pd.read_csv(p, low_memory=False, usecols=["current_notch", "position"])
        env.reset(**meta.get("kw", {}))
        for k, row in enumerate(log.itertuples(index=False)):
            if before:
                before(k)
            a = COV.NOTCH[row.current_notch]
            env.step(a)
            if abs(env.last_raw_state["position"] - row.position) > 1e-6:
                return                           # 走行ログと一致しなくなったら打ち切る
            if after:
                after(k, a)
        return
    env.reset(**scenarios[job[-1]])
    st = {}
    if job[0] == "rs":
        _, off, wait_s, dk, _s = job
        run_act = lambda: restart_action(env, st, off, wait_s)
    elif job[0] == "sp":
        _, off, dk, _s = job
        run_act = lambda: SP.follow_action(env, st, off)
    else:
        _, pname, dk, _s = job
        fn = G.RUNNING_POLICIES[pname][0]
        run_act = lambda: fn(env, {})
    stop_early = job_is_early(job)
    done, k = False, 0
    while not done and k < max_steps:
        if before:
            before(k)
        if env.is_dwelling:
            st["braking"] = False                # 駅に止まるための制動の覚えを外す（SP.follow_action は停車中に外すが、停車中は呼ばない）
        a = safe(env, dwell_act(env, dk) if env.is_dwelling else run_act())
        _o, _r, done = env.step(a)
        if after:
            after(k, a)
        k += 1
        if stop_early and not env.is_dwelling and any(d["station"] == "白兎" and d["dwell"] is not None for d in env.dwell_log):
            return


# =============================================================================
# 局面
# =============================================================================
def early_arrival(r):
    """白兎に早着したか（ダイヤの発車時刻が、標準停車30秒の終わりより後）。"""
    return rf.sched_dep_remaining(r) + _num(r, "dwell_elapsed") > CFG.STD_DWELL + rf.SCHED_DEP_TOL_S


def group_of(r, hist):
    """局面の記号（docstring の表）。当たらなければ None。hist は走行ごとの覚え（停止限界で待った区間）。"""
    if _num(r, "is_dwelling") >= 0.5:
        if int(_num(r, "section")) != 1 or _num(r, "dwell_elapsed") < _num(r, "dwell_min", CFG.DWELL_MIN) - 1e-6:
            return None                          # 白兎の停車だけ（停車中の section は停車駅の番号）。最低停車前は発車できない
        if not early_arrival(r):
            return None
        clear, reach = _num(r, "forward_clear_remaining_time"), _num(r, "time_to_stop_limit")
        if rf.before_sched_dep(r):
            if clear > reach:
                return "C3"
            if clear > reach - 30.0:
                return "C2"
            dev = _num(r, "headway_deviation")
            has_bwd = "後続列車なし" not in str(r.get("backward_info", "後続列車なし"))
            if has_bwd and dev >= CFG.SPACING_HOLD_DEVIATION_S:
                return "C4"
            if has_bwd and dev <= -CFG.SPACING_HOLD_DEVIATION_S:
                return "C5"
            return "C1"
        over = rf.dwell_over_plan(r)
        if clear > reach:
            return None                          # 状況③は早着かどうかで値が変わらない
        if over <= 5.0:
            return "C6"
        if over <= 60.0:
            return "C7"
        return None
    sec = int(_num(r, "section"))
    if RR.waiting_at_limit(r):
        hist["waited"] = sec
        return "A1" if _num(r, "forward_clear_remaining_time") > 0.0 else "A2"
    if RR.restart_after_clear(r):
        hist["waited"] = sec
        return "A3" if _num(r, "current_speed") <= 0.5 else "A4"
    if (hist.get("waited") == sec and 5.0 <= _num(r, "current_speed") < 25.0
            and _num(r, "dist_to_next_station") > 20.0):
        return "A5"
    return None


def trains_label(r):
    return TR.trains(r) or "列車なし"


def stratum(g, r):
    disp = "指令なし" if str(r.get("dispatch_type") or "none") == "none" else "指令あり"
    if g.startswith("A"):
        return f"{g}|区間{int(_num(r, 'section'))}|{trains_label(r)}|{disp}"
    return f"{g}|{trains_label(r)}|{disp}"


def key_vec(g, r):
    """確認用の状態を散らす主な数値（規則の境目に効く量）。"""
    if g.startswith("A"):
        return [min(_num(r, "forward_clear_remaining_time"), 300.0) / 60.0, _num(r, "dist_to_stop_limit", 0.0) / 10.0,
                _num(r, "current_speed") / 5.0, _num(r, "section"), _num(r, "signal_speed") / 20.0]
    clear, reach = _num(r, "forward_clear_remaining_time"), _num(r, "time_to_stop_limit")
    return [rf.sched_dep_remaining(r) / 10.0, rf.dwell_over_plan(r) / 10.0,
            float(np.clip(reach - 30.0 - clear, -120.0, 120.0)) / 30.0,
            float(np.clip(_num(r, "headway_deviation"), -180.0, 180.0)) / 60.0,
            0.0 if str(r.get("dispatch_type") or "none") == "none" else 1.0]


# =============================================================================
# 並列の1単位
# =============================================================================
def _make_env(mode):
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=mode)


def job_mode(job):
    if job[0] == "dqn":
        cfg = os.path.join("data_ymulti", job[1], "run_config.json")
        return json.load(open(cfg, encoding="utf-8")).get("stop_mode", "precise") if os.path.exists(cfg) else "precise"
    return STOP_MODE


def _collect_chunk(items):
    """走行のまとまりを走らせて候補（走行番号・歩・局面・生の状態）を返す。"""
    scenarios = dict(build_all_scenarios())
    envs, cands = {}, []
    for ji, job in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]
        hist = {"waited": None, "last": {}}

        def after(k, a, ji=ji, env=env, hist=hist):
            r = env.last_raw_state
            g = group_of(r, hist)
            if g is None:
                return
            departing = _num(r, "is_dwelling") >= 0.5 and a == P_
            if not departing and env.t - hist["last"].get(g, -1e9) < SAMPLE_GAP[g] - 1e-9:
                return
            hist["last"][g] = env.t
            cands.append((ji, k, g, dict(r)))
        walk(env, job, scenarios, after=after)
    return cands


def _variants_chunk(items):
    """選んだ状態の直前まで作り直し、許される各ノッチを1歩進めた行を返す。"""
    scenarios = dict(build_all_scenarios())
    envs, out = {}, []
    for ji, job, ks in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]

        def before(k, ks=ks, job=job, env=env, ji=ji):
            if k not in ks:
                return
            snap = env.snapshot()
            # 禁止のフラグは元の状態で1回だけ取る（1つ前に試したノッチを進めたあとの状態で判定すると、禁止の境目の近くで
            # 許される行が抜けたり、禁止された行が混ざったりする。generate_eval_csv_coverage3_ymulti.py などと同じ書き方だった）
            forb = list(env.forbidden_action)
            trial = [B_, P_] if env.is_dwelling else [C_, P_, B_]
            for b in trial:
                if forb[b]:
                    continue
                env.restore(snap)
                env.step(b)
                raw = dict(env.last_raw_state)
                s, part = ks[k]
                raw["run_id"] = f"v8{part}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
                raw["cov_stratum"] = s
                raw["_part"] = part
                raw["_key"] = (ji, k)
                out.append(raw)
            env.restore(snap)
        walk(env, job, scenarios, before=before)
    return out


def _pool_map(fn, items, workers, parts):
    from concurrent.futures import ProcessPoolExecutor
    chunks = [items[i::parts] for i in range(parts)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(fn, chunks)


# =============================================================================
# 選び方
# =============================================================================
def alloc_sqrt(counts, want, floor=2):
    """区分ごとの候補の数 counts に、合計 want 状態を √件数に比例して配る（1区分 floor 以上・候補の数を超えない）。"""
    n = pd.Series(counts).astype(int)
    n = n[n > 0]
    if n.empty or want <= 0:
        return n * 0
    base = np.minimum(n, floor)
    w = np.sqrt(n)
    S = max(want - int(base.sum()), 0)
    for _ in range(100):
        q = np.minimum(np.maximum(base, (S * w / w.sum()).apply(math.ceil)), n)
        if q.sum() >= want or q.sum() >= n.sum():
            return q.astype(int)
        S = int(S * 1.15) + 1
    return q.astype(int)


def pick_check(cd, idx_by_group):
    """確認用の状態を局面ごとに選ぶ（主な数値が散らばるように）。返り値: [候補の行番号]"""
    picks = []
    for g, ix in sorted(idx_by_group.items()):
        k = CHECK_PER_GROUP.get(g, 2)
        if len(ix) == 0:
            continue
        K = np.array([key_vec(g, cd.at[i, "_raw"]) for i in ix], dtype=float)
        c = K.mean(axis=0)
        sel = farthest_points(K, k, -np.linalg.norm(K - c, axis=1))   # 1つ目は局面の中で典型的な状態、あとは離れた順
        picks += [int(ix[j]) for j in sel]
    return picks


def alloc_groups(n_by_group, want):
    """局面ごとの候補の数に、合計 want 状態を GROUP_SHARE の割合で配る（候補の数を超えない。余りは残っている局面へ）。"""
    n = pd.Series(n_by_group).astype(int)
    q = pd.Series(0, index=n.index)
    left = want
    for _ in range(20):
        open_g = [g for g in n.index if q[g] < n[g]]
        if left <= 0 or not open_g:
            break
        w = pd.Series({g: GROUP_SHARE.get(g, 0.1) for g in open_g})
        add = (left * w / w.sum()).apply(math.ceil)
        for g in open_g:
            a = int(min(add[g], n[g] - q[g]))
            q[g] += a
        left = want - int(q.sum())
    return q


def pick_train(cd, X, part_ix, rows_target, rows_per_state):
    """学習用の状態を、局面ごとの割合（GROUP_SHARE）で配ってから、局面の中の区分に√件数で配って選ぶ。
    返り値: [(候補の行番号, 区分, 区分の中の順位)], 区分の表"""
    strata = cd["_stratum"].values[part_ix]
    groups = cd["_g"].values[part_ix]
    counts = pd.Series(strata).value_counts()
    want = int(math.ceil(rows_target / rows_per_state * 1.15))      # 多めに選んでから削る
    qg = alloc_groups(pd.Series(groups).value_counts(), want)
    q = pd.concat([alloc_sqrt(counts[[s for s in counts.index if s.split("|")[0] == g]], int(qg[g]))
                   for g in qg.index if qg[g] > 0]).astype(int)
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = part_ix[np.where(strata == s)[0]]
        Xs = X[sub]
        sel = farthest_points(Xs, int(qq), np.linalg.norm(Xs - Xs.mean(axis=0), axis=1))
        picks += [(int(sub[j]), s, rank) for rank, j in enumerate(sel)]
    tab = pd.DataFrame({"候補": counts, "選ぶ（削る前）": q}).fillna(0).astype(int).sort_values("選ぶ（削る前）", ascending=False)
    return picks, tab


def trim_rows(rows, picks, target, keys):
    """目標の行数に合わせて状態を外す（区分の中で後に選んだ状態から。同じなら枠の大きい区分から）。"""
    by_key = defaultdict(list)
    for r in rows:
        by_key[r["_key"]].append(r)
    quota = pd.Series([s for _, s, _ in picks]).value_counts().to_dict()
    order = sorted(((rank / quota[s], quota[s], keys[i]) for i, s, rank in picks), reverse=True)
    total, drop = len(rows), set()
    for _ratio, _q, key in order:
        if total <= target:
            break
        if key in by_key and key not in drop and quota_left(drop, key, picks, keys):
            total -= len(by_key[key])
            drop.add(key)
    return [r for r in rows if r["_key"] not in drop], len(drop)


def quota_left(drop, key, picks, keys):
    """区分に1状態は残す（外し過ぎて局面が消えないように）。"""
    s_of = {keys[i]: s for i, s, _ in picks}
    s = s_of[key]
    alive = [k for k, ss in s_of.items() if ss == s and k not in drop and k != key]
    return len(alive) >= 1


def write_rows(out_dir, fname, rows):
    os.makedirs(os.path.join(out_dir, "参考"), exist_ok=True)
    cols = list(rf.RAW_COLS) + ["cov_stratum"]
    path = os.path.join(out_dir, fname)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            o = {c: ("" if r.get(c) is None else r.get(c, "")) for c in cols}
            for c in rf.LLM_OUTPUT_COLS:
                o[c] = ""
            for c, v in o.items():
                if isinstance(v, float):
                    o[c] = f"{v:.4f}"
            wr.writerow(o)
    print(f"  → {path}  {len(rows)} 行")
    return path


def reference_table(rows):
    """行ごとの局面・主な数値・v8 のルール報酬（確認・参考用）。"""
    out = []
    for r in rows:
        g = str(r["cov_stratum"]).split("|")[0]
        out.append({
            "run_id": r["run_id"], "局面": g, "局面の説明": GROUP_LABEL[g], "区分": r["cov_stratum"],
            "ノッチ": r.get("current_notch"), "v8のルール報酬": round(RR.evaluate(r), 3),
            "速度": round(_num(r, "current_speed"), 2), "停止限界まで[m]": round(_num(r, "dist_to_stop_limit", 0.0), 1),
            "先行クリア残[s]": round(_num(r, "forward_clear_remaining_time"), 1), "信号現示": round(_num(r, "signal_speed"), 1),
            "停車経過[s]": round(_num(r, "dwell_elapsed"), 1), "発車時刻まで[s]": round(rf.sched_dep_remaining(r), 1),
            "発車予定からの超過[s]": round(rf.dwell_over_plan(r), 1),
            "状況の余裕[s]": round(_num(r, "time_to_stop_limit") - 30.0 - _num(r, "forward_clear_remaining_time"), 1),
            "乖離[s]": round(_num(r, "headway_deviation"), 1), "指令": r.get("dispatch_type"),
            "後続": "なし" if "後続列車なし" in str(r.get("backward_info", "後続列車なし")) else "あり",
        })
    return pd.DataFrame(out)


# =============================================================================
def main():
    global STOP_MODE
    ap = argparse.ArgumentParser(description="v8 で規則が変わった局面（先行の発車後の再加速・早着の発車）の評価用CSVを作る")
    ap.add_argument("--restart-rows", type=int, default=500, help="A の学習用の行数（既定500以下）")
    ap.add_argument("--early-rows", type=int, default=500, help="C の学習用の行数（既定500）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=None)
    ap.add_argument("--stop-mode", default="rough", choices=["rough", "precise"],
                    help="決まった方策を走らせる停止のモード（既定 rough＝次の DQN と同じ）。DQN の再生は記録したときのモード")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plan", action="store_true", help="局面ごとの候補の数と配り方だけ表示して書き出さない")
    ap.add_argument("--reuse-candidates", action="store_true", help="前回集めた候補を使い回す")
    a = ap.parse_args()
    STOP_MODE = a.stop_mode
    cand_path = os.path.join("coverage_ymulti", f"candidates_v8_{STOP_MODE}_{os.path.basename(os.path.normpath(a.dqn_run or 'none'))}.pkl")
    scenarios = build_all_scenarios()
    jobs = build_jobs(a.dqn_run, a.dqn_cycles)
    print(f"停止のモード（決まった方策）: {STOP_MODE} / シナリオ {len(scenarios)} 本 / 走らせる走行 {len(jobs)} 本"
          f"（決まった方策 {sum(j[0] != 'dqn' for j in jobs)}・DQN {sum(j[0] == 'dqn' for j in jobs)}）/ 並列 {a.workers}")

    # --- 1. 候補を集める ---
    if a.reuse_candidates and os.path.exists(cand_path):
        cands = joblib.load(cand_path)
        print(f"前回集めた候補を使います: {len(cands):,} 状態")
    else:
        cands, n, parts = [], 0, a.workers * 4
        for part in _pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 12 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態", flush=True)
        os.makedirs(os.path.dirname(cand_path), exist_ok=True)
        joblib.dump(cands, cand_path)
    cd = pd.DataFrame([r for _, _, _, r in cands])
    cd["_job"] = [j for j, _, _, _ in cands]
    cd["_k"] = [k for _, k, _, _ in cands]
    cd["_g"] = [g for _, _, g, _ in cands]
    cd["_raw"] = [r for _, _, _, r in cands]
    del cands
    cd = cd.drop_duplicates(["_job", "_k"]).reset_index(drop=True)
    X = rf.build_state_matrix(cd.drop(columns=["_raw"]))[0]
    _u, first = np.unique(np.round(X, 5), axis=0, return_index=True)
    keep = np.sort(first)
    print(f"候補 {len(cd):,} 状態のうち、特徴量が同じものをまとめて {len(keep):,} 状態")
    cd = cd.iloc[keep].reset_index(drop=True)
    X = StandardScaler().fit_transform(X[keep])
    cd["_stratum"] = [stratum(g, r) for g, r in zip(cd["_g"], cd["_raw"])]
    keys = {i: (int(j), int(k)) for i, (j, k) in enumerate(zip(cd["_job"], cd["_k"]))}
    src = np.array(["DQN" if jobs[j][0] == "dqn" else "決まった方策" for j in cd["_job"]])
    tab_g = pd.crosstab(cd["_g"], src)
    tab_g["説明"] = [GROUP_LABEL[g] for g in tab_g.index]
    print("\n局面ごとの候補（状態の数）")
    print(tab_g.to_string())

    # --- 2. 確認用を先に選び、学習用から外す ---
    idx_by_group = {g: np.where(cd["_g"].values == g)[0] for g in GROUP_LABEL}
    check = pick_check(cd, idx_by_group)
    rest = np.setdiff1d(np.arange(len(cd)), np.array(check, dtype=int))
    isA = cd["_g"].str.startswith("A").values
    picks_a, tab_a = pick_train(cd, X, rest[isA[rest]], a.restart_rows, 2.4)
    picks_c, tab_c = pick_train(cd, X, rest[~isA[rest]], a.early_rows, 2.0)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    for lab, tab in (("A 先行の発車後", tab_a), ("C 早着の発車", tab_c)):
        print(f"\n[{lab}] 区分の表")
        print(tab.to_string())
        print(f"  区分 {len(tab)} 個・選ぶ状態（削る前）{int(tab['選ぶ（削る前）'].sum())}")
    print(f"\n確認用 {len(check)} 状態（局面ごと: {pd.Series(cd['_g'].values[check]).value_counts().sort_index().to_dict()}）")
    if a.plan:
        return

    # --- 3. 作り直して、選んだ状態で各ノッチを1歩進めた行を作る ---
    want = defaultdict(dict)
    for i in check:
        want[int(cd.at[i, "_job"])][int(cd.at[i, "_k"])] = (cd.at[i, "_stratum"], "chk")
    for part, picks in (("a", picks_a), ("c", picks_c)):
        for i, s, _rank in picks:
            want[int(cd.at[i, "_job"])][int(cd.at[i, "_k"])] = (s, part)
    items = [(ji, jobs[ji], ks) for ji, ks in sorted(want.items())]
    rows = []
    for part in _pool_map(_variants_chunk, items, a.workers, a.workers * 2):
        rows += part
    by_part = defaultdict(list)
    for r in rows:
        by_part[r["_part"]].append(r)
    rows_a, nd_a = trim_rows(by_part["a"], picks_a, a.restart_rows, keys)
    rows_c, nd_c = trim_rows(by_part["c"], picks_c, a.early_rows, keys)
    print(f"[A] 作った行 {len(by_part['a']):,} → {nd_a} 状態を外して {len(rows_a):,} 行 / "
          f"[C] {len(by_part['c']):,} → {nd_c} 状態を外して {len(rows_c):,} 行 / [確認] {len(by_part['chk'])} 行")

    # 確認用は局面の順に並べる（途中で止めても局面が偏らない）
    chk = sorted(by_part["chk"], key=lambda r: (str(r["cov_stratum"]).split("|")[0], str(r["run_id"])))
    for out_dir, fname, rr in ((OUT_CHECK, "01_v8の確認.csv", chk),
                               (OUT_RESTART, "01_先行の発車後の再加速.csv", rows_a),
                               (OUT_EARLY, "01_早着の発車判断.csv", rows_c)):
        write_rows(out_dir, fname, rr)
        ref = reference_table(rr)
        ref.to_csv(os.path.join(out_dir, "参考", "状態の一覧.csv"), index=False, encoding="utf-8-sig")
        print(f"     局面ごとの行数: {ref['局面'].value_counts().sort_index().to_dict()}")
    tab_a.to_csv(os.path.join(OUT_RESTART, "参考", "区分の表.csv"), encoding="utf-8-sig")
    tab_c.to_csv(os.path.join(OUT_EARLY, "参考", "区分の表.csv"), encoding="utf-8-sig")
    for out_dir in (OUT_CHECK, OUT_RESTART, OUT_EARLY):
        pd.DataFrame([{"シナリオ": n, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in kw.items()}}
                      for n, kw in scenarios]).to_csv(os.path.join(out_dir, "参考", "シナリオの一覧.csv"), index=False,
                                                      encoding="utf-8-sig")
    total = len(chk) + len(rows_a) + len(rows_c)
    print(f"合計 {total:,} 行（確認 {len(chk)}・A {len(rows_a)}・C {len(rows_c)}）")


if __name__ == "__main__":
    main()
