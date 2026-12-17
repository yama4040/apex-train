# -*- coding: utf-8 -*-
"""
東西線（`*_tozai` 系）の LLM 評価用CSVを、**報酬NNの穴を埋めるように**作る（2026-10-24・利用者の依頼・設計メモ §10.60）。

報酬NN は今は山形の学習データ（train_reward_csv_direct_Yamagata）だけで学んでいる。東西線の状態のうち、その学習データの範囲に
入るものは山形のラベルをそのまま使える（設計メモ §10.55）。範囲の外＝**報酬NNの穴**（急勾配±35‰・ATC 現示が下がる手前・
列車長200m・駅ごとの標準停車25秒・運転間隔140秒・7駅間 など）だけを選んで LLM に評価させる。

  1. 候補を集める: 東西線の環境（environment_tozai）を、シナリオ（下）× 走らせ方（標準運転〔v_std・＋3・−5km/h〕・ルール貪欲〔1歩ごとに
     ルール報酬が最も高いノッチ〕・駅間停車防止の正例・遅延回復の力行・負例〔過剰力行・早すぎる惰行・無駄な制動・ノコギリ・制動の遅早・
     ちんたら運転〕）× 停車の長さ（定刻・先行が出るまで待つ・60秒・120秒）で走らせ、走行中は4歩ごと（駅手前100m以内は20歩ごと）、
     停車中は5秒ごと（120秒まで）・15秒ごとの状態を候補にする。
  2. 範囲の外を測る: 山形の学習データの各行を**山形の特徴量**（reward_features_ymulti）で、候補を**東西線の特徴量**（reward_features_tozai。
     同じ名前・同じ定義で、路線の値だけ東西線）で作り、共通の特徴量（路線の形に縛られた4つ〔残り駅数・終着までの距離と時間・出発間隔〕を除く）を
     山形の学習データで標準化して、最も近い山形の行までの距離を測る。山形の行どうしの最近傍距離の95%点より遠ければ範囲の外。
  3. 区分ごとに配る: 範囲の外の状態を、区分（走行中は 区間×フェーズ×モード×列車×指令、停車中は 駅×状況の余裕×超過×列車×指令）ごとに
     √件数で配り、区分の中では互いに離れた順に選ぶ（山形の網羅性の評価用CSVと同じ選び方）。
  4. 選んだ状態で許される各ノッチを1歩進めた行を書く（停車中は待機・発車。禁止された行動は書かない）。失敗で終わる行には
     ほかのノッチなら避けられたか（fail_avoidable）を書く。

出力: 評価用csv_Tozai3/（評価ランナーはファイル名の順に処理する）
  00_試し評価.csv          … プロンプトの下書きを確かめるための少数（東西線で足した規則に当たる状態を多めに。まずこれだけ評価する）
  01_ATC現示と急勾配.csv   … ATC 現示が下がる手前・急な下り勾配で ATC 現示に近い・標準運転曲線が力行/制動している所
  02_駅停車中の発車判断.csv
  03_次駅への減速.csv
  04_巡航.csv              … 巡航・制限速度区間に接近中
  05_駅出発直後.csv
  参考/                    … 区分の表・シナリオの一覧・状態の一覧

使い方:
  uv run python generate_eval_csv_tozai.py --plan                 # 候補を集めて区分の表と件数だけ（候補は控えに残る）
  uv run python generate_eval_csv_tozai.py --reuse-candidates     # 書き出す（既定 走行中1,800行・停車中600行・試し120行）
"""
import os
import io
import csv
import glob
import json
import math
import random
import argparse
import contextlib
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import config_tozai as CFG
import reward_features_tozai as rf
import rule_reward_tozai as RR
import required_speed_tozai as rsm
import standard_policy_tozai as SP
from actions import Actions

OUT_DIR_DEFAULT = CFG.EVAL_CSV_DIR
CAND_PATH = os.path.join("coverage_tozai", "candidates_tozai.pkl")
STOP_MODE = "rough"            # 次の DQN と同じ（駅手前でも1秒刻み。停止位置は学習のあと TASC で補正する）
YAMAGATA_TRAIN_DIR = "train_reward_csv_direct_Yamagata"
EXCLUDE_FEATURES = ["stations_remaining", "total_remaining_distance", "total_remaining_time", "standard_headway"]
C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
TAG = {C_: "C", P_: "P", B_: "B"}
MARGIN_EDGES = (-60.0, -20.0, 0.0, 20.0, 60.0)
OVER_EDGES = (5.0, 30.0, 90.0, 200.0)
DISPATCH_SHARE = 0.3
# 東西線で足した規則（T1 ATC 現示の近く・T2 標準運転曲線のノッチ）に当たる状態の最低数。範囲外かによらず足す
# （√件数の配分では、T2 の制動〔門前仲町→茅場町の −35‰・現示が70→55km/h に下がる手前。候補94状態〕が2行しか入らなかった）
RULE_QUOTA = {"T1": 40, "T2制動": 25, "T2力行": 30}


# =============================================================================
# シナリオ
# =============================================================================
def build_scenarios():
    f = CFG.f_train_csv
    sc = [("solo", {}), ("solo_d20", {"delay": 20.0}), ("solo_d45", {"delay": 45.0}), ("solo_d90", {"delay": 90.0})]
    # 先行（標準運転）× 出発間隔 × 先行の停車の延長（駅: 秒）
    ext = [None, {2: 85}, {3: 145}, {5: 300}, {6: 75}, {4: 180}]
    for hw in (140, 110, 90, 70):
        for e in ext:
            kw = {"f_train_csv": f("std"), "headway": float(hw)}
            if e:
                kw["forward_dwell"] = e
            sc.append((f"std_hw{hw}_" + ("x" if not e else "_".join(f"s{k}d{v}" for k, v in e.items())), kw))
    # 先行が惰行ポイントで遅め・団子
    for kind in ("coast45", "coast50", "coast55", "slow45to35", "slow50to40", "slow55to45"):
        for hw in (140, 100):
            sc.append((f"{kind}_hw{hw}", {"f_train_csv": f(kind), "headway": float(hw)}))
        sc.append((f"{kind}_hw120_ext", {"f_train_csv": f(kind), "headway": 120.0, "forward_dwell": {3: 70, 5: 70}}))
    # 先行と後続
    for bd in (0.0, 60.0, 120.0, 240.0):
        for hw in (140, 100):
            sc.append((f"std_hw{hw}_bw{int(bd)}", {"f_train_csv": f("std"), "headway": float(hw), "backward_delay": bd}))
        sc.append((f"slow50to40_hw110_bw{int(bd)}", {"f_train_csv": f("slow50to40"), "headway": 110.0, "backward_delay": bd}))
    # 自列車の遅れ＋後続（後続がいるときの遅延回復）
    for d in (30.0, 60.0):
        for bd in (0.0, 120.0):
            sc.append((f"std_hw140_d{int(d)}_bw{int(bd)}", {"f_train_csv": f("std"), "headway": 140.0, "delay": d, "backward_delay": bd}))
    # 指令交信（当該駅で先行が長く止まる。走行表の停車も指令に合わせ、半分は＋120秒ずらす）
    for typ in ("sick", "door", "emergency", "accident"):
        for k in (2, 4, 6):
            base = CFG.DISPATCH_TYPES[typ]["forward_dwell"]
            for jit, tag in ((0, ""), (120, "_long")):
                if typ == "accident" and jit:
                    continue
                kw = {"f_train_csv": f("std"), "headway": 140.0, "dispatch": {"type": typ, "station": k},
                      "forward_dwell": {k: base + jit}}
                sc.append((f"disp_{typ}_st{k}{tag}", kw))
    sc.append(("disp_adjust_st3", {"f_train_csv": f("std"), "headway": 140.0, "dispatch": {"type": "adjust", "station": 3},
                                   "forward_dwell": {3: CFG.std_dwell(3) + 15}}))
    for k in (3, 5):
        sc.append((f"disp_sick_st{k}_bw0", {"f_train_csv": f("std"), "headway": 140.0, "backward_delay": 0.0,
                                            "dispatch": {"type": "sick", "station": k}, "forward_dwell": {k: 300}}))
    # 起点駅（東陽町）の停車から（当該駅が木場の指令に備える）
    sc.append(("start_dwell_std_hw100", {"f_train_csv": f("std"), "headway": 100.0, "start_dwell": True}))
    sc.append(("start_dwell_sick_st1", {"f_train_csv": f("std"), "headway": 140.0, "start_dwell": True,
                                        "dispatch": {"type": "sick", "station": 1}, "forward_dwell": {1: 300}}))
    names = [n for n, _ in sc]
    assert len(names) == len(set(names))
    return sc


# =============================================================================
# 走らせ方
# =============================================================================
def _brake_needed(env):
    return SP.brake_needed(env)


def _signal_guard(env, margin=2.0):
    return env.speed > min(env.cbtc_signal_speed, env.atc_signal_speed) - margin


def _restart(env):
    return env.speed < 5.0 and env.cbtc_signal_speed > 5.0 and env.station_remaining_distance > 0.03


def _ceil(env):
    return env.atc_signal_speed - 1.0


def p_anti_mid_stop(env, st, prm):
    """【正例】先行に塞がれている局面で、現示回避速度（無ければ機外停車防止の上限）に沿って早めに惰行する。"""
    if _brake_needed(env) or _signal_guard(env):
        return B_
    if _restart(env):
        return P_
    raw = getattr(env, "last_raw_state", None) or {}
    tgt = raw.get("signal_free_speed") or raw.get("target_speed_no_stop") or 40.0
    return P_ if env.speed < min(tgt, _ceil(env)) - 3.0 else C_


def p_delay_recovery(env, st, prm):
    """【正例】遅延している局面で ATC の先読みの線の直下まで力行して回復する。"""
    if _brake_needed(env) or _signal_guard(env, 1.0):
        return B_
    return P_ if env.speed < _ceil(env) - 2.0 else C_


def p_over_power(env, st, prm):
    """【負例】過剰力行（ATC の線の直下まで加速し続ける）。"""
    if _brake_needed(env):
        return B_
    return P_ if env.speed < _ceil(env) - 0.5 else C_


def p_early_coast(env, st, prm):
    """【負例】早すぎる惰行（低い速度で惰行に移り、急な上りで失速する）。"""
    if _brake_needed(env) or _signal_guard(env):
        return B_
    if env.speed < prm.get("coast_at", 32.0) and env.t - env.section_start_t < 25.0:
        return P_
    return C_


def p_useless_brake(env, st, prm):
    """【負例】理由のない制動を挟む。"""
    a = SP.follow_action(env, st)
    return B_ if (not env.is_dwelling and int(env.t) % 19 in (0, 1, 2)) else a


def p_sawtooth(env, st, prm):
    """【負例】ノコギリ運転（数秒ごとに力行と惰行・制動を入れ替える）。"""
    if _brake_needed(env) or _signal_guard(env):
        return B_
    period = prm.get("period", 3)
    return P_ if (int(env.t) // period) % 2 == 0 else (B_ if prm.get("brake") else C_)


def p_late_brake(env, st, prm):
    """【負例】駅の制動の開始が遅い（環境の先読みが過走を禁止するので、禁止されるまで惰行する）。"""
    if _signal_guard(env):
        return B_
    return SP.follow_action(env, st) if not _brake_needed(env) else C_


def p_early_brake(env, st, prm):
    """【負例】駅の制動の開始が早すぎる。"""
    if _signal_guard(env):
        return B_
    if env.station_remaining_distance * 1000.0 <= prm.get("early_m", 450.0):
        return B_
    return SP.follow_action(env, st)


def p_creep(env, st, prm):
    """【負例】ちんたら運転。"""
    if _brake_needed(env) or _signal_guard(env):
        return B_
    return P_ if env.speed < prm.get("creep_v", 15.0) else C_


def p_atc_ignore(env, st, prm):
    """【負例】ATC 現示が下がる手前でも力行を続ける（環境が線を超える力行・惰行を禁止するので、禁止されて初めて制動）。"""
    if _brake_needed(env):
        return B_
    return P_ if env.speed < env.current_speed_limit - 1.0 else C_


RUNNING_POLICIES = {
    "anti_mid_stop": (p_anti_mid_stop, {}), "delay_recovery": (p_delay_recovery, {}),
    "over_power": (p_over_power, {}), "early_coast": (p_early_coast, {}), "useless_brake": (p_useless_brake, {}),
    "sawtooth": (p_sawtooth, {"period": 3}), "sawtooth_b": (p_sawtooth, {"period": 2, "brake": True}),
    "late_brake": (p_late_brake, {}), "early_brake": (p_early_brake, {}), "creep": (p_creep, {}),
    "atc_ignore": (p_atc_ignore, {}),
}


def dwell_action(env, kind):
    e = env.dwell_elapsed + CFG.DWELL_TIME_STEP
    k = env.dwell_station_index
    std = CFG.std_dwell(k)
    if kind == "on_time":
        return P_ if SP.dwell_ready(env) else B_
    if kind == "early":                       # 標準停車で発車（発車時刻を待たない＝早着なら早発）
        return P_ if e >= std else B_
    if kind == "wait_for_forward":
        raw = getattr(env, "last_raw_state", None) or {}
        if not SP.dwell_ready(env):
            return B_
        return B_ if raw.get("forward_clear_remaining_time", 0.0) > raw.get("time_to_stop_limit", 0.0) else P_
    if kind.startswith("hold_"):
        return P_ if e >= float(kind[5:]) else B_
    return P_ if SP.dwell_ready(env) else B_


def greedy_action(env):
    """ルール貪欲: 許される各ノッチを1歩試し、ルール報酬（rule_reward_tozai。下書き）が最も高いものを選ぶ。"""
    snap = env.snapshot()
    forb = env.forbidden_action
    best, bv = None, -1.0
    for b in ([B_, P_] if env.is_dwelling else [C_, P_, B_]):
        if forb[b]:
            continue
        env.restore(snap)
        env.step(b)
        v = env.last_llm_reward
        if v > bv + 1e-9:
            best, bv = b, v
    env.restore(snap)
    return best


def build_jobs(scenarios):
    jobs = []
    for sname, _kw in scenarios:
        for off in (0.0, 3.0, -5.0):
            jobs.append(("sp", off, "on_time", sname))
        jobs.append(("greedy", sname))
        jobs.append(("policy", "anti_mid_stop", "wait_for_forward", sname))
    for sname, _kw in scenarios[::2]:
        jobs.append(("sp", 0.0, "hold_60", sname))
        jobs.append(("sp", 0.0, "early", sname))
        jobs.append(("policy", "delay_recovery", "on_time", sname))
    for pname in RUNNING_POLICIES:
        if pname in ("anti_mid_stop", "delay_recovery"):
            continue
        for sname, _kw in scenarios[::4]:
            jobs.append(("policy", pname, "on_time", sname))
    for sname, _kw in scenarios[::3]:
        jobs.append(("sp", 0.0, "hold_120", sname))
    return jobs


def job_tag(job):
    if job[0] == "sp":
        return f"sp{job[1]:+.0f}_{job[2]}__{job[3]}"
    if job[0] == "greedy":
        return f"greedy__{job[1]}"
    return f"{job[1]}_{job[2]}__{job[3]}"


def walk(env, job, scenarios, before=None, after=None, max_steps=4000):
    """job を最後まで走らせる。before(k) は歩 k を進める前、after(k, a) は進めた後に呼ぶ。"""
    sname = job[-1] if job[0] != "greedy" else job[1]
    env.reset(**scenarios[sname])
    st = {}
    for k in range(max_steps):
        if job[0] == "greedy":
            a = greedy_action(env)
        elif env.is_dwelling:
            a = dwell_action(env, job[2])
        elif job[0] == "sp":
            a = SP.follow_action(env, st, job[1])
        else:
            fn, prm = RUNNING_POLICIES[job[1]]
            a = fn(env, st, prm)
        a = SP.safe(env, int(a))
        if before:
            before(k)
        _, _, done = env.step(a)
        if after:
            after(k, a)
        if done:
            return


# =============================================================================
# 区分
# =============================================================================
def _num(r, k, d=0.0):
    try:
        v = float(r.get(k))
        return d if v != v else v
    except (TypeError, ValueError):
        return d


def trains(r):
    f = "先行列車なし" not in str(r.get("forward_info", ""))
    b = "後続列車なし" not in str(r.get("backward_info", ""))
    return "先行と後続" if (f and b) else ("先行のみ" if f else ("後続のみ" if b else "列車なし"))


def _band(x, edges, labels):
    for e, lab in zip(edges, labels):
        if x < e:
            return lab
    return labels[-1]


def phase_group(r):
    ph = str(r["phase"])
    if _num(r, "is_dwelling") >= 0.5:
        return "停車"
    if ph.startswith("駅出発直後"):
        return "出発直後"
    if ph.startswith("次駅への減速"):
        return "駅手前" if _num(r, "dist_to_next_station") <= 100.0 else "減速"
    if ph.startswith("駅停車完了"):
        return "停車完了"
    if ph.startswith("制限速度区間に接近中"):
        return "制限接近"
    return "巡航"


def tozai_special(r):
    """東西線で足した規則（T1・T2）が当たる状態か（ファイル01に入れる）。"""
    if _num(r, "is_dwelling") >= 0.5:
        return False
    if RR.atc_brake_case(r) is not None:
        return True
    return str(r.get("std_notch") or "") in ("制動",) or (str(r.get("std_notch") or "") == "力行" and not rf.in_std_accel(r)
                                                         and phase_group(r) in ("巡航", "制限接近"))


def stratum(r):
    tr = trains(r)
    sec = int(_num(r, "section"))
    disp = "指令なし" if str(r.get("dispatch_type") or "none") == "none" else "指令あり"
    g = phase_group(r)
    if g == "停車":
        mg = _band(_num(r, "time_to_stop_limit") - 30.0 - _num(r, "forward_clear_remaining_time"), MARGIN_EDGES,
                   ["余裕<-60", "-60〜-20", "-20〜0", "0〜20", "20〜60", "余裕>60"])
        ov = _band(_num(r, "dwell_elapsed") - _num(r, "dwell_std", 30.0), OVER_EDGES, ["超過<5", "5〜30", "30〜90", "90〜200", "超過>200"])
        return f"停車|{CFG.STATION_NAMES_JA[sec]}|{mg}|{ov}|{tr}|{disp}"
    ms = [m[0] for m in rf.active_modes(r)]
    m = "重複" if len(ms) >= 2 else ms[0]
    sp = "T" if tozai_special(r) else "-"
    return f"走行|区間{sec}|{g}|{m}|{tr}|{disp}|{sp}"


def out_file(r, trial=False):
    if trial:
        return "00_試し評価"
    g = phase_group(r)
    if g == "停車":
        return "02_駅停車中の発車判断"
    if tozai_special(r):
        return "01_ATC現示と急勾配"
    return {"減速": "03_次駅への減速", "駅手前": "03_次駅への減速", "巡航": "04_巡航", "制限接近": "04_巡航",
            "出発直後": "05_駅出発直後"}.get(g, "04_巡航")


# =============================================================================
# 並列の1単位
# =============================================================================
def _make_env():
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_tozai import EnvironmentTozai
        return EnvironmentTozai(stop_mode=STOP_MODE)


def _collect_chunk(items):
    scenarios = dict(build_scenarios())
    env = _make_env()
    cands = []
    for ji, job in items:
        def after(k, a, ji=ji):
            r = env.last_raw_state
            if _num(r, "is_dwelling") >= 0.5:
                if _num(r, "dwell_elapsed") < _num(r, "dwell_min") - 1e-6:
                    return
                e = round(_num(r, "dwell_elapsed"))
                if not (a == P_ or (e <= 120 and e % 5 == 0) or e % 15 == 0):
                    return
            else:
                near = _num(r, "dist_to_next_station") <= 100.0
                if (near and k % 25) or (not near and k % 5):
                    return
            cands.append((ji, k, dict(r)))
        try:
            walk(env, job, scenarios, after=after)
        except ValueError as e:                  # 開始時点で先行が近すぎるシナリオなど
            print(f"  [飛ばす] {job_tag(job)}: {e}", flush=True)
    return cands


def _variants_chunk(items):
    scenarios = dict(build_scenarios())
    env = _make_env()
    out = []
    for ji, job, ks in items:
        def before(k, ks=ks, job=job):
            if k not in ks:
                return
            snap = env.snapshot()
            trial = [B_, P_] if env.is_dwelling else [C_, P_, B_]
            forb = list(env.forbidden_action)
            rows = []
            for b in trial:
                if forb[b]:
                    continue
                env.restore(snap)
                env.step(b)
                raw = dict(env.last_raw_state)
                raw["run_id"] = f"tz__{job_tag(job)}__k{k}__{TAG[b]}"
                raw["cov_stratum"] = ks[k][0]
                raw["_file"] = ks[k][1]
                raw["_key"] = (ji, k)
                raw["_failed"] = bool(env.failed)
                rows.append(raw)
            if any(r["_failed"] for r in rows):
                ok = [r for r in rows if not r["_failed"]]
                for r in rows:
                    if r["_failed"]:
                        r["fail_avoidable"] = "避けられた" if ok else "避けられなかった"
            out.extend(rows)
            env.restore(snap)
        try:
            walk(env, job, scenarios, before=before)
        except ValueError:
            pass
    return out


def _pool_map(fn, items, workers, parts):
    from concurrent.futures import ProcessPoolExecutor
    chunks = [items[i::parts] for i in range(parts)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(fn, chunks)


# =============================================================================
# 選び方
# =============================================================================
def yamagata_covered():
    """山形の学習データを山形の特徴量で行列にする（共通の特徴量・路線の形に縛られた4つを除く）。"""
    import reward_features_ymulti as rfy
    paths = sorted(glob.glob(os.path.join(YAMAGATA_TRAIN_DIR, "*.csv")))
    cov = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig") for p in paths], ignore_index=True)
    cols = [c for c in rfy.STATE_FEATURE_COLS if c not in EXCLUDE_FEATURES and c in rf.STATE_FEATURE_COLS]
    X, _ = rfy.build_state_matrix(cov, cols)
    dwell = (pd.to_numeric(cov["is_dwelling"], errors="coerce").fillna(0) >= 0.5).values
    return X, dwell, cols, len(paths)


def farthest_points(X, k, seed_d):
    """最遠点の貪欲法（generate_eval_csv_visited_ymulti.farthest_points と同じ）。"""
    if k >= len(X):
        return list(range(len(X)))
    picked = [int(np.argmax(seed_d))]
    dmin = np.linalg.norm(X - X[picked[0]], axis=1)
    while len(picked) < k:
        i = int(np.argmax(dmin))
        if dmin[i] <= 0.0:
            break
        picked.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(X - X[i], axis=1))
    return picked


def rule_category(r):
    """東西線で足した規則のどれに当たる走行中の状態か（T1・T2制動・T2力行。当たらなければ None）。"""
    if _num(r, "is_dwelling") >= 0.5:
        return None
    if RR.atc_brake_case(r) is not None:
        return "T1"
    if RR.std_notch_case(r, rf.decide_mode(r)) is None:
        return None
    return "T2制動" if str(r.get("std_notch") or "") == "制動" else "T2力行"


def add_rule_quota(cd, Xd, picks, recs):
    """規則ごとに RULE_QUOTA 状態に届くまで、まだ選んでいない候補から互いに離れた順に足す。"""
    cats = np.array([rule_category(r) for r in recs], dtype=object)
    picked = {i for i, *_ in picks}
    out = list(picks)
    for cat, q in RULE_QUOTA.items():
        have = sum(1 for i in picked if cats[i] == cat)
        pool = np.array([i for i in np.where(cats == cat)[0] if i not in picked], dtype=int)
        need = min(q - have, len(pool))
        if need > 0:
            sel = farthest_points(Xd[pool], need, np.ones(len(pool)))
            for rank, j in enumerate(sel):
                i = int(pool[j])
                picked.add(i)
                out.append((i, cd.iloc[i]["_stratum"], 1000 + rank, float("nan")))
        print(f"  規則の枠 {cat}: 選んだ状態 {have} → {have + max(need, 0)}（候補 {int((cats == cat).sum())}）")
    return out


def select_part(cd, Xd, cov_X, cov_mask, part_mask, n_states, label):
    nn = NearestNeighbors(n_neighbors=2).fit(cov_X[cov_mask])
    d_cov = nn.kneighbors(cov_X[cov_mask])[0][:, 1]
    ix_part = np.where(part_mask)[0]
    dist = nn.kneighbors(Xd[ix_part], n_neighbors=1)[0][:, 0]
    for pct in (95, 90, 85, 80, 70):
        thr = float(np.percentile(d_cov, pct))
        far = dist > thr
        if far.sum() >= n_states:
            break
    print(f"\n[{label}] 候補 {len(ix_part):,} 状態 / 山形の学習データ {int(cov_mask.sum()):,} 行 / 範囲外の基準 {pct}%点 {thr:.2f}"
          f" → 範囲外 {int(far.sum()):,}（{far.mean() * 100:.0f}%）")
    strata = cd["_stratum"].values[ix_part]
    n_out = pd.Series(strata[far]).value_counts()

    def alloc(group, want):
        n = n_out[[s for s in n_out.index if s in group]]
        if n.empty or want <= 0:
            return n * 0
        w = np.sqrt(n)
        S = want
        for _ in range(80):
            q = np.minimum((S * w / w.sum()).apply(math.ceil), n)
            if q.sum() >= want or q.sum() >= n.sum():
                return q
            S = int(S * 1.15) + 1
        return q
    disp = {s for s in n_out.index if "指令あり" in s}
    q_nod = alloc(set(n_out.index) - disp, n_states - int(round(n_states * DISPATCH_SHARE)))
    q_disp = alloc(disp, n_states - int(q_nod.sum()))
    q = pd.concat([q_nod, q_disp]).astype(int)
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = np.where(far & (strata == s))[0]
        sel = farthest_points(Xd[ix_part[sub]], int(qq), dist[sub])
        picks += [(int(ix_part[sub[j]]), s, rank, float(dist[sub[j]])) for rank, j in enumerate(sel)]
    tab = pd.DataFrame({"候補": pd.Series(strata).value_counts(), "範囲外": n_out, "選ぶ": q}).fillna(0).astype(int)
    tab = tab[tab["範囲外"] > 0].sort_values("選ぶ", ascending=False)
    return picks, tab, dist


def main():
    global DISPATCH_SHARE
    ap = argparse.ArgumentParser(description="東西線の LLM 評価用CSVを、報酬NNの穴（山形の学習データから遠い状態）を埋めるように作る")
    ap.add_argument("--running-rows", type=int, default=1800, help="走行中の行数（既定1,800）")
    ap.add_argument("--dwell-rows", type=int, default=600, help="駅停車中の行数（既定600）")
    ap.add_argument("--trial-states", type=int, default=45, help="試し評価の状態数（既定45。約120行）")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dispatch-share", type=float, default=DISPATCH_SHARE)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    ap.add_argument("--max-jobs", type=int, default=None, help="走行を先頭から間引いてこの本数だけ（動作確認用。候補の控えは書かない）")
    a = ap.parse_args()
    DISPATCH_SHARE = a.dispatch_share
    scenarios = build_scenarios()
    jobs = build_jobs(scenarios)
    if a.max_jobs:
        jobs = jobs[::max(1, len(jobs) // a.max_jobs)][:a.max_jobs]
    print(f"停止のモード: {STOP_MODE} / シナリオ {len(scenarios)} 本 / 走らせる走行 {len(jobs)} 本 / 並列 {a.workers}")

    # --- 1. 山形の学習データ（網羅済み）---
    cov_X0, cov_dwell, cols, n_files = yamagata_covered()
    print(f"山形の学習データ {len(cov_X0):,} 行（{n_files} ファイル。停車中 {int(cov_dwell.sum()):,}）・比べる特徴量 {len(cols)} 個")

    # --- 2. 候補 ---
    if a.reuse_candidates and os.path.exists(CAND_PATH):
        cands = joblib.load(CAND_PATH)
        print(f"前回集めた候補を使います: {len(cands):,} 状態")
    else:
        cands, n, parts = [], 0, a.workers * 3
        for part in _pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 8 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態", flush=True)
        if not a.max_jobs:
            os.makedirs(os.path.dirname(CAND_PATH), exist_ok=True)
            joblib.dump(cands, CAND_PATH)
    cd = pd.DataFrame([r for _, _, r in cands])
    cd["_job"] = [j for j, _, _ in cands]
    cd["_k"] = [k for _, k, _ in cands]
    del cands
    cd = cd[~cd["phase"].astype(str).str.startswith("駅停車完了")]
    cd = cd.drop_duplicates(["_job", "_k"]).reset_index(drop=True)
    # 標準化は山形の学習データと候補を合わせて行う（山形でほとんど変わらない特徴量〔ATC 現示＝制限速度70km/h・制限速度区間に接近中など〕を
    # 山形だけで標準化すると、東西線の値がわずかに違うだけで何十倍もの距離になり、ほぼすべての候補が「範囲外」になる）
    Xd0 = rf.build_state_matrix(cd, cols)[0]
    sc = StandardScaler().fit(np.vstack([cov_X0, Xd0]))
    cov_X = np.nan_to_num(sc.transform(cov_X0))
    Xd = np.nan_to_num(sc.transform(Xd0))
    _u, first = np.unique(np.round(Xd, 6), axis=0, return_index=True)
    keep = np.sort(first)
    print(f"候補 {len(cd):,} 状態のうち、特徴量が同じものをまとめて {len(keep):,} 状態")
    cd = cd.iloc[keep].reset_index(drop=True)
    Xd = Xd[keep]
    recs = cd.to_dict("records")
    cd["_stratum"] = [stratum(r) for r in recs]
    cd["_group"] = [phase_group(r) for r in recs]
    is_dwell = (cd["_group"] == "停車").values

    # --- 3. 範囲外を区分ごとに選ぶ ---
    n_run = int(math.ceil(a.running_rows / 2.6))
    n_dw = int(math.ceil(a.dwell_rows / 2.0))
    picks_r, tab_r, dist_r = select_part(cd, Xd, cov_X, ~cov_dwell, ~is_dwell, n_run, "走行中")
    picks_d, tab_d, dist_d = select_part(cd, Xd, cov_X, cov_dwell, is_dwell, n_dw, "駅停車中")
    picks_r = add_rule_quota(cd, Xd, picks_r, recs)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 400)
    for lab, tab in (("走行中", tab_r), ("駅停車中", tab_d)):
        print(f"\n[{lab}] 区分の表（範囲外がある区分・上位40）")
        print(tab.head(40).to_string())
        print(f"  区分 {len(tab)} 個・選ぶ状態 {int(tab['選ぶ'].sum())}")
    picks = picks_r + picks_d
    # 試し評価: 選んだ状態のうち、東西線で足した規則に当たる状態を半分・それ以外を半分、互いに離れた順に
    pidx = np.array([i for i, *_ in picks])
    sp_mask = np.array([cd.iloc[i]["_stratum"].endswith("|T") for i in pidx])
    trial = set()
    for mask, n_t in ((sp_mask, a.trial_states // 2), (~sp_mask, a.trial_states - a.trial_states // 2)):
        sub = pidx[mask]
        if len(sub):
            sel = farthest_points(Xd[sub], min(n_t, len(sub)), np.ones(len(sub)))
            trial |= {int(sub[j]) for j in sel}
    print(f"\n試し評価の状態 {len(trial)}（東西線で足した規則に当たる {int(sum(1 for i in trial if cd.iloc[i]['_stratum'].endswith('|T')))}）")
    if a.plan:
        return

    # --- 4. 作り直して各ノッチの行を作る ---
    want = defaultdict(dict)
    for i, s, _rank, _d in picks:
        r = cd.iloc[i]
        want[int(r["_job"])][int(r["_k"])] = (s, out_file(r.to_dict(), trial=(i in trial)))
    items = [(ji, jobs[ji], ks) for ji, ks in sorted(want.items())]
    rows = []
    for part in _pool_map(_variants_chunk, items, a.workers, a.workers * 2):
        rows += part
    print(f"作った行 {len(rows):,}（状態 {len(picks)}）")

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    cols_out = list(rf.RAW_COLS) + ["cov_stratum"]
    by_file = defaultdict(list)
    for r in rows:
        by_file[r["_file"]].append(r)
    total = 0
    for fname, rr in sorted(by_file.items()):
        path = os.path.join(a.out_dir, f"{fname}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols_out, extrasaction="ignore")
            wr.writeheader()
            for r in rr:
                o = {c: ("" if r.get(c) is None else r.get(c, "")) for c in cols_out}
                for c in rf.LLM_OUTPUT_COLS:
                    o[c] = ""
                for c, v in o.items():
                    if isinstance(v, float):
                        o[c] = f"{v:.4f}"
                wr.writerow(o)
        total += len(rr)
        print(f"  → {path}  {len(rr)} 行")
    tab_r.to_csv(os.path.join(a.out_dir, "参考", "区分の表_走行中.csv"), encoding="utf-8-sig")
    tab_d.to_csv(os.path.join(a.out_dir, "参考", "区分の表_駅停車中.csv"), encoding="utf-8-sig")
    pd.DataFrame([{"シナリオ": n, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in kw.items()}}
                  for n, kw in scenarios]).to_csv(os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False, encoding="utf-8-sig")
    st = []
    for i, s, rank, d in picks:
        r = cd.iloc[i]
        st.append({"区分": s, "区分の中の順位": rank, "山形の学習データまでの距離": round(d, 3), "試し評価": i in trial,
                   "走らせ方": job_tag(jobs[int(r["_job"])]), "歩": int(r["_k"]), "区間": r["section"], "フェーズ": r["phase"],
                   "速度": round(float(r["current_speed"]), 1), "v_std": round(float(r["v_std"]), 1),
                   "ATC現示": r["speed_limit"], "ATCの先読みの線": round(float(r["atc_signal_speed"]), 1),
                   "勾配": r["current_gradient"], "標準運転曲線のノッチ": r.get("std_notch", "")})
    pd.DataFrame(st).to_csv(os.path.join(a.out_dir, "参考", "状態の一覧.csv"), index=False, encoding="utf-8-sig")
    print(f"合計 {total:,} 行（LLM が毎時約100行なら約{total / 100:.0f}時間）")


if __name__ == "__main__":
    main()
