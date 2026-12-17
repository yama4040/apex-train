# -*- coding: utf-8 -*-
"""
東西線（YMULTI_ROUTE=tozai・東陽町→日本橋・8時台の型）の LLM 評価用CSV を、**山形の学習データ（今の2区間）と5駅の評価分から遠い状態**で作る
（2026-11-20・docs_東西線_設計.md §6・§8 T6。プロンプトは東西線の版 t25）。**山形の5駅の評価が終わってから** LLM で評価する（利用者の判断）。

作りは generate_eval_csv_ext5_ymulti.py（5駅）と同じ:
  1. 候補を集める: 東西線の環境を、場面（区間0〜3から・先行〔惰行65・55・45・団子〕× 出発間隔140・110秒・後続・遅れ・先行の突発的な遅延・
     指令〔当該駅 木場・門前仲町・茅場町・日本橋〕）× 走らせ方（標準運転〔v_std・+3・−5km/h〕・規則どおり〔t25 の1歩貪欲〕・今の2区間で学んだ
     DQN〔観測は同じ63次元。東西線は学んでいないので崩れた走りも含む〕・駅間停車防止・遅延回復・負例〔過剰力行・早すぎる惰行・無駄な制動・
     ノコギリ・制動の遅早・ちんたら運転〕・60秒待つ）で走らせ、走行中は3歩ごと（駅手前100m 以内は10歩ごと）、停車中は決まった経過秒の状態を候補にする。
  2. 範囲の外を測る: 候補（東西線の設定で計算）と、山形の学習データ・5駅の評価用CSV（**山形の設定で計算**。東西線の設定で計算すると、
     標準停車などの値が東西線のものになる）の特徴量（reward_features_ymulti・166列）を、山形の学習データで標準化して最も近い行までの距離を測る。
     山形の学習データどうしの最近傍距離の95%点より遠ければ範囲の外。
  3. 区分ごとに配る: 範囲の外の状態を、区分（走行中は 区間×フェーズ×モード×列車、停車中は 駅×状況の余裕×列車×指令）ごとに √件数で配り、
     区分の中では互いに離れた順に選ぶ。東西線だけの規則（T1 ATC 現示・T2 標準運転曲線のノッチ・T2 発車直後）・急な下りの抑速（v25）・
     各駅の発車判断は最低数を足す。
  4. 選んだ状態で許される各ノッチを1歩進めた行を書く（停車中は待機・発車）。

出力: 評価用csv_Tozai_ymulti/（CFG.EVAL_CSV_DIR。評価ランナーはファイル名の順に処理する）
  00_試し評価.csv                  … 区分ごとに少しずつ（T1・T2 などを多めに。まずこれだけ評価して規則どおりかを確かめる）
  01_区間0_東陽町→木場.csv         … 965m・−16‰ の下り
  02_区間1_木場→門前仲町.csv       … 1,058m・+29.7‰ の上り
  03_区間2_門前仲町→茅場町.csv     … 1,802m・隅田川の下（−35〜+35‰・ATC 70→55→70→55）
  04_区間3_茅場町→日本橋.csv       … 531m・ATC 55
  05_駅停車中の発車判断.csv        … 東陽町・木場・門前仲町・茅場町
  参考/                            … 区分の表・場面と走らせ方の一覧・選んだ状態の一覧

使い方（CPU だけ・学習中の DQN の GPU を取らない。11/21 に本体へ写した）:
  cd /home/haru1/apex-train
  YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_ymulti.py --plan               # 候補を集めて区分の表だけ
  YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_ymulti.py --reuse-candidates   # 書き出す
  YMULTI_ROUTE=tozai uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Tozai_ymulti --out-dir 評価済ログ_Tozai_ymulti --dry-run
"""
import os
os.environ.setdefault("YMULTI_ROUTE", "tozai")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import sys
import io
import csv
import glob
import json
import math
import time
import argparse
import subprocess
import contextlib
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import config_ymulti as CFG
import reward_features_ymulti as rf
import rule_reward_ymulti as RR
import standard_policy_ymulti as SP
import check_reward_sanity_ymulti as CK
import generate_eval_csv_ymulti as G
import prompt_ymulti as PY
from actions import Actions

if "--ref-worker" not in sys.argv:          # 山形の行の特徴量を作る工程（--ref-worker）だけは山形の設定で動く
    assert CFG.LINE == "tozai", "YMULTI_ROUTE=tozai で動かすこと"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
TAG = {C_: "C", P_: "P", B_: "B"}
OUT_DIR_DEFAULT = CFG.EVAL_CSV_DIR
CACHE_DIR = "coverage_ymulti_tozai"
CAND_PATH = os.path.join(CACHE_DIR, "candidates_tozai.pkl")
REF_FEAT_PATH = os.path.join(CACHE_DIR, "ref_features_yamagata.npz")    # 山形（今の2区間の学習データ＋5駅の評価用CSV）の特徴量（山形の設定で計算）
REF_SOURCES = (("base", "train_reward_csv_direct_Yamagata"),           # 今の2区間の学習データ（読むだけ）
               ("ext5", "評価用csv_Yamagata_ext5"))                    # 5駅の評価用CSV（11/21 に評価が終わると学習データに入る）
STOP_MODE = "rough"
DQN_RUN = os.path.join("data_ymulti", "20261117105142_split")
DQN_CYCLE = 23000
H0 = float(CFG.STD_DEPARTURE_INTERVAL)                                 # 140秒
DWELL_CHECK = {55, 56, 57, 60, 61, 62, 63, 65, 67, 70, 71, 72, 75, 80, 90, 105, 120, 150, 180, 240, 300, 360, 420}
EXCLUDE_FEATURES = ["standard_headway"]
NAMES = [CFG.STATION_NAMES_JA[i] for i in CFG.STATION_INDICES]       # 東陽町・木場・門前仲町・茅場町・日本橋
SEC_FILE = {0: "01_区間0_東陽町→木場", 1: "02_区間1_木場→門前仲町", 2: "03_区間2_門前仲町→茅場町", 3: "04_区間3_茅場町→日本橋"}


# =============================================================================
# 場面と走らせ方
# =============================================================================
def scenarios():
    """(名前, reset の引数) の並び。区間0〜3から始め、先行・後続・指令・遅れを組み合わせる。"""
    f = CFG.f_train_csv
    sd = CFG.std_dwell
    sc = []

    def add(name, kw):
        sc.append((name, kw))
    for s in (0, 1, 2, 3):
        for d in (0, 20, 45, 90):
            add(f"s{s}_solo_d{d}", {"start_section": s, "delay": float(d)})
        for v in (65, 55, 45):
            for hw in (H0, H0 - 30.0):
                add(f"s{s}_v{v}_hw{int(hw)}", {"start_section": s, "f_train_csv": f(v, 30, 30), "headway": hw})
        for v1, v2 in ((50, 40), (55, 45), (45, 35)):
            add(f"s{s}_slow{v1}to{v2}", {"start_section": s, "f_train_csv": CFG.f_train_slow_csv(v1, v2), "headway": H0 - 10.0})
        # 【2026-11-21 案A】間隔調整のしきい値（入る28秒・駅で待つ37秒）の前後を通るよう、後続の遅れを 30・45・120秒にも広げる（乖離 ≈ −後続の遅れ）
        for bd in (0.0, 30.0, 45.0, 60.0, 120.0):
            add(f"s{s}_v60_bw{int(bd)}", {"start_section": s, "f_train_csv": f(60, 30, 30), "headway": H0, "backward_delay": bd})
        # 自列車が30秒遅れ・後続は定時（後ろが詰まる。乖離 ≈ +30秒）
        add(f"s{s}_d30_bw0", {"start_section": s, "delay": 30.0, "f_train_csv": f(60, 30, 30), "headway": H0, "backward_delay": 0.0})
        add(f"s{s}_d45_v65_hw{int(H0)}", {"start_section": s, "delay": 45.0, "f_train_csv": f(65, 30, 30), "headway": H0})
        add(f"s{s}_d90_bw0", {"start_section": s, "delay": 90.0, "f_train_csv": f(60, 30, 30), "headway": H0, "backward_delay": 0.0})
        # 先行の突発的な遅延（次駅・その次の駅で停車が延びる。標準停車＋30・60秒）。次駅なら停車から始めて発車判断も見る
        for st in (s + 1, s + 2):
            if st <= len(NAMES) - 1:
                for x in (30.0, 60.0):
                    kw = {"start_section": s, "f_train_csv": f(60, 30, 30), "headway": H0, "forward_dwell": {st: sd(st) + x}}
                    if st == s + 1:
                        kw["start_dwell"] = True
                    add(f"s{s}_v60_fd{st}_{int(x)}", kw)
    # 【2026-11-21】東陽町（始発駅）で先行が大きく遅れている（出発間隔60・75秒＝先行が80・65秒遅れ）。発車してよい時刻を
    # 「先行の出発＋90秒」（最小の出発間隔）が決める局面（区間0からの開始は東陽町に停車した状態から）
    for v in (65, 50):
        for hw in (60.0, 75.0):
            add(f"s0_v{v}_hw{int(hw)}_late", {"start_section": 0, "f_train_csv": f(v, 30, 30), "headway": hw})
            add(f"s0_v{v}_hw{int(hw)}_late_bw0", {"start_section": 0, "f_train_csv": f(v, 30, 30), "headway": hw, "backward_delay": 0.0})
    # 指令（当該駅が木場・門前仲町・茅場町・日本橋）。当該駅の1つ手前から停車で始める場面と、2つ手前から走る場面
    import apex_ymulti as A                       # 指令の停車の値に、駅ごとの標準停車との差を足す（dispatch_dwell_shift）
    for dtype in ("sick", "door", "emergency", "adjust", "accident"):
        info = CFG.DISPATCH_TYPES[dtype]
        fdw = float(info["forward_dwell"]) if info["forward_dwell"] else 90.0
        for st in (1, 2, 3, 4):
            for s in (st - 1, st - 2):
                if s < 0:
                    continue
                kw = {"start_section": s, "f_train_csv": f(60, 30, 30), "headway": H0,
                      "dispatch": {"type": dtype, "station": st}, "forward_dwell": {st: fdw + A.dispatch_dwell_shift(st)}}
                if s == st - 1:
                    kw["start_dwell"] = True
                    kw["headway"] = max(H0, CFG.std_dwell(s) + 40.0 + 30.0)
                add(f"disp_{dtype}_st{st}_s{s}", kw)
    return sc


NEG = ("early_coast", "over_power", "useless_brake", "sawtooth", "late_brake", "early_brake", "creep")


def build_jobs(sc):
    jobs = []
    for i, (name, kw) in enumerate(sc):
        for off in (0.0, 3.0, -5.0):
            jobs.append(("sp", off, name))
        jobs.append(("rule", name))
        jobs.append(("dqn", name))
        if kw.get("f_train_csv"):
            jobs.append(("pol", "anti_mid_stop", "wait_for_forward", name))
        if kw.get("delay", 0.0) > 0.0:
            jobs.append(("pol", "delay_recovery", "on_time", name))
        if i % 3 == 0:
            for p in NEG:
                jobs.append(("pol", p, "on_time", name))
        if i % 4 == 1:
            jobs.append(("pol", "std", "hold_60", name))
    return jobs


def job_tag(job):
    if job[0] == "sp":
        return f"sp{job[1]:+.0f}__{job[2]}"
    if job[0] in ("rule", "dqn"):
        return f"{job[0]}__{job[1]}"
    return f"{job[1]}__{job[2]}__{job[3]}"


_DQN = {}


def _dqn_act(env):
    if "nets" not in _DQN:
        import eval_ma_ymulti as E
        _DQN["nets"] = E.load_dqn(DQN_RUN, DQN_CYCLE)
    prun, pdw = _DQN["nets"]
    obs = np.asarray(env.normalized_state, dtype=np.float32)[None, :]
    f3 = np.asarray(env.forbidden_action, dtype=bool)
    if env.is_dwelling:
        q = pdw(obs).numpy()[0].copy()
        q[f3[[B_, P_]]] = -np.inf               # 停車用の網は [待機, 発車]
        return [B_, P_][int(np.argmax(q))]
    q = prun(obs).numpy()[0].copy()
    q[f3] = -np.inf
    return int(np.argmax(q))


def walk(env, job, scen, before=None, after=None, max_steps=3000):
    """job を最後まで走らせる。before(k) は歩 k を進める前、after(k, a) は進めた後に呼ぶ（候補集めと行の書き出しで同じ走りを再現する）。"""
    kw = scen[job[-1]]
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(**kw)
    st, sst = {"braking": False}, {}
    done, k = False, 0
    while not done and k < max_steps:
        if before:
            before(k)
        dw = env.is_dwelling
        if job[0] == "sp":
            a = SP.safe(env, SP.follow_action(env, sst, job[1]))
        elif job[0] == "rule":
            a = CK.rule_greedy(env, {"braking": False} if dw else st)
            a = CK.apply_forbid(env, st, a)
        elif job[0] == "dqn":
            a = _dqn_act(env)
        else:
            fn = G.RUNNING_POLICIES[job[1]][0]
            a = G.dwell_action(env, job[2]) if dw else fn(env, {})
            forb = env.forbidden_action
            if forb[a]:
                allowed = [i for i, x in enumerate(forb) if not x]
                a = B_ if (dw and B_ in allowed) else allowed[0]
        with contextlib.redirect_stdout(io.StringIO()):
            _s, _r, done = env.step(a)
        if job[0] == "rule" and not dw:
            st["last"] = a
        if after:
            after(k, a)
        k += 1


# =============================================================================
# 区分
# =============================================================================
def _num(r, k, d=0.0):
    try:
        v = float(r.get(k, d))
        return d if v != v else v
    except (TypeError, ValueError):
        return d


def phase_group(r):
    ph = str(r.get("phase", ""))
    if _num(r, "is_dwelling") >= 0.5:
        return "停車"
    if ph.startswith("駅出発直後"):
        return "出発直後"
    if ph.startswith("次駅への減速"):
        return "駅手前" if _num(r, "dist_to_next_station") <= 100.0 else "減速"
    if ph.startswith("駅停車完了"):
        return "停車完了"
    return "巡航"


def trains(r):
    f = "先行なし" if "先行列車なし" in str(r.get("forward_info", "")) else "先行あり"
    b = "後続なし" if "後続列車なし" in str(r.get("backward_info", "")) else "後続あり"
    return f"{f}・{b}"


def steep_tag(r):
    """v25 の急な下りの抑速の局面（遅延回復の判定が示される行だけ）。"""
    if _num(r, "is_dwelling") >= 0.5:
        return ""
    try:
        modes = [m[0] for m in rf.active_modes(r)]
        if "delay_recovery" not in modes:
            return ""
        c = RR.delay_recovery_case(r)[0]
    except Exception:
        return ""
    return c.split("（")[0] if "急な下り" in c else ""


def stratum(r):
    sec = int(_num(r, "section"))
    g = phase_group(r)
    disp = "指令なし" if str(r.get("dispatch_type") or "none") in ("none", "nan", "") else "指令あり"
    if g == "停車":
        clear, reach = _num(r, "forward_clear_remaining_time"), _num(r, "time_to_stop_limit")
        sit = "①" if clear <= reach - 30.0 else ("②" if clear <= reach else "③")
        return f"停車|{NAMES[min(sec, len(NAMES) - 1)]}|{sit}|{trains(r)}|{disp}"      # 停車中の section は停車駅の番号
    ms = [m[0] for m in rf.active_modes(r)]
    m = "重複" if len(ms) >= 2 else (ms[0] if ms else "normal")
    return f"走行|区間{sec}|{g}|{m}|{trains(r)}"


def out_file(r):
    if _num(r, "is_dwelling") >= 0.5:
        return "05_駅停車中の発車判断"
    return SEC_FILE.get(int(_num(r, "section")), "04_区間3_茅場町→日本橋")


def _spacing_edge(r):
    """【2026-11-21 案A】間隔調整のしきい値（入る CFG.SPACING_DEVIATION_S・駅で待つ CFG.SPACING_HOLD_DEVIATION_S）の前後（|乖離| 20〜50秒・後続あり）"""
    if "後続列車なし" in str(r.get("backward_info", "")):
        return ""
    dev = _num(r, "headway_deviation")
    if not (20.0 <= abs(dev) <= 50.0):
        return ""
    return "前詰まり" if dev < 0 else "後ろ詰まり"


def special(r):
    """最低数を足す局面（00_試し評価にも多めに入れる）。東西線だけの規則（T1・T2）・急な下り（v25）・各駅の発車判断・間隔調整のしきい値の前後。"""
    if _num(r, "is_dwelling") >= 0.5:
        oi = rf.origin_interval_remaining(r)
        if oi is not None and oi > -10.0 and oi >= _num(r, "sched_dep_remaining") - 1e-6:
            return "東陽町の最小の出発間隔"        # 【2026-11-21】先行の出発＋90秒が発車してよい時刻を決めている（過ぎて10秒まで）
        e = _spacing_edge(r)
        if e and _num(r, "section") >= 1:          # 中間駅（木場・門前仲町・茅場町）の発車判断で、乖離がしきい値の前後
            return f"間隔調整の境目・駅・{e}"
        return f"{NAMES[min(int(_num(r, 'section')), len(NAMES) - 1)]}の発車判断"
    if RR.atc_brake_case(r) is not None:
        return "T1_ATC現示"
    e = _spacing_edge(r)
    if e:
        return f"間隔調整の境目・走行・{e}"
    try:
        mode = [m[0] for m in rf.active_modes(r)]
    except Exception:
        mode = []
    m0 = mode[0] if len(mode) == 1 else ""
    if m0 == "normal":
        if RR.std_notch_departure_case(r, "normal") is not None:
            return "T2_発車直後"
        t2 = RR.std_notch_case(r, "normal")
        if t2 is not None:
            return "T2_" + str(r.get("std_notch", ""))
    t = steep_tag(r)
    if t:
        return "v25_" + t
    return ""


SPECIAL_QUOTA = {"T1_ATC現示": 60, "T2_力行": 30, "T2_制動": 30, "T2_発車直後": 30,
                 "v25_急な下りの抑速・制限速度の手前": 15, "v25_急な下りの抑速・制限速度 −5km/h まで落としている途中": 10,
                 "v25_急な下りの抑速・制限速度 −5km/h 以上で惰行": 15,
                 "東陽町の発車判断": 25, "東陽町の最小の出発間隔": 30, "木場の発車判断": 30, "門前仲町の発車判断": 30, "茅場町の発車判断": 30,
                 # 【2026-11-21 案A】間隔調整のしきい値の前後
                 "間隔調整の境目・走行・前詰まり": 40, "間隔調整の境目・走行・後ろ詰まり": 25,
                 "間隔調整の境目・駅・前詰まり": 30, "間隔調整の境目・駅・後ろ詰まり": 20}


# =============================================================================
# 並列の仕事
# =============================================================================
def _make_env():
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=STOP_MODE, long_dwell_obs=True)


def _collect_chunk(items):
    scen = dict(scenarios())
    env = _make_env()
    out = []
    for ji, job in items:
        def after(k, a, ji=ji):
            r = env.last_raw_state
            if float(r["is_dwelling"]) >= 0.5:
                if float(r["dwell_elapsed"]) < float(r["dwell_min"]) - 1e-6:
                    return                       # 最低停車前は発車が選べない
                if round(float(r["dwell_elapsed"])) not in DWELL_CHECK and a != P_:
                    return
            else:
                near = float(r["dist_to_next_station"]) <= 100.0
                if (near and k % 10) or (not near and k % 3):
                    return
            out.append((ji, k, dict(r)))
        try:
            walk(env, job, scen, after=after)
        except Exception as e:
            msg = str(e)
            if "CBTC停止限界" not in msg:
                print(f"  [走らせられない] {job_tag(job)}: {msg[:120]}", flush=True)
            out.append((ji, -1, {"_skip": msg[:60]}))
    return out


def _variants_chunk(items):
    """選んだ状態の直前まで同じ走りで進め、許される各ノッチを1歩進めた行を返す。items = [(ji, job, {k: (区分, 書き出すファイル)}), ...]"""
    scen = dict(scenarios())
    env = _make_env()
    out = defaultdict(list)
    for ji, job, ks in items:
        def before(k, ks=ks, job=job):
            if k not in ks:
                return
            snap = env.snapshot()
            trial = [B_, P_] if env.is_dwelling else [C_, P_, B_]
            forb = list(env.forbidden_action)
            for b in trial:
                if forb[b]:
                    continue
                env.restore(snap)
                with contextlib.redirect_stdout(io.StringIO()):
                    env.step(b)
                raw = dict(env.last_raw_state)
                fname = ks[k][1]
                raw["run_id"] = f"tozai_{fname[:2]}__{job_tag(job)}__k{k}__{TAG[b]}"
                raw["cov_stratum"] = ks[k][0]
                out[fname].append(raw)
            env.restore(snap)
        try:
            walk(env, job, scen, before=before, max_steps=max(ks) + 2)
        except Exception as e:
            print(f"  [行を作れない] {job_tag(job)}: {e}", flush=True)
    return dict(out)


def _feat_chunk(rows):
    cols = [c for c in rf.STATE_FEATURE_COLS if c not in EXCLUDE_FEATURES]
    return np.vstack([rf.state_vector(r, cols) for r in rows]).astype(np.float32) if rows else np.zeros((0, len(cols)), np.float32)


def _pool_map(fn, chunks, workers):
    from concurrent.futures import ProcessPoolExecutor
    out = []
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as ex:
        for n, part in enumerate(ex.map(fn, chunks), 1):
            out.append(part)
            if n % max(1, len(chunks) // 8) == 0:
                print(f"    {n}/{len(chunks)}", flush=True)
    return out


# =============================================================================
# 山形の行の特徴量（山形の設定で計算する。別の工程で動かして控える）
# =============================================================================
def ref_features_main(route, src_dir, out_path, workers):
    """--ref-worker で呼ばれる（YMULTI_ROUTE=route の工程）。src_dir の CSV の行の特徴量を out_path に書く。"""
    assert CFG.ROUTE == route, (CFG.ROUTE, route)
    rows = []
    for fn in sorted(glob.glob(os.path.join(BASE_DIR, src_dir, "*.csv"))):
        rows += pd.read_csv(fn, low_memory=False).to_dict("records")
    chunks = [rows[i::workers * 4] for i in range(workers * 4)]
    parts = _pool_map(_feat_chunk, chunks, workers)
    order = np.concatenate([np.arange(len(rows))[i::workers * 4] for i in range(workers * 4)])
    X = np.vstack(parts)
    Xs = np.empty_like(X)
    Xs[order] = X
    np.savez(out_path, X=Xs, cols=np.array([c for c in rf.STATE_FEATURE_COLS if c not in EXCLUDE_FEATURES]))
    print(f"  {route}: {src_dir} の {len(rows):,} 行 → {out_path}", flush=True)
    return 0


def ref_features(workers, extra=(), tag=""):
    """山形（今の2区間の学習データ・5駅の評価用CSV）の特徴量。各路線の設定の工程で計算して控える。戻り値 (X, 出どころの並び)
    【2026-11-26 東西線の2回目】extra＝足す基準 [(路線, フォルダ)]（東西線1回目の評価済みの行など・その路線の設定で計算）。tag は控えの名前の末尾"""
    cols = [c for c in rf.STATE_FEATURE_COLS if c not in EXCLUDE_FEATURES]
    feat_path = REF_FEAT_PATH if not tag else REF_FEAT_PATH.replace(".npz", f"_{tag}.npz")
    if os.path.exists(feat_path):
        z = np.load(feat_path, allow_pickle=True)
        if list(z["cols"]) == cols:
            return z["X"], list(z["src"])
    os.makedirs(CACHE_DIR, exist_ok=True)
    Xs, srcs = [], []
    for route, src_dir in tuple(REF_SOURCES) + tuple(extra):
        tmp = os.path.join(CACHE_DIR, f"ref_{route}.npz" if (route, src_dir) in REF_SOURCES
                           else f"ref_{route}_{os.path.basename(src_dir.rstrip('/'))}.npz")
        envv = dict(os.environ)
        envv["YMULTI_ROUTE"] = route              # base も名前で渡す（このスクリプトは未指定なら tozai にするため）
        envv["YMULTI_REWARD_NN_DIR"] = envv.get("YMULTI_REWARD_NN_DIR", "reward_nn_v24_ymulti_seed42")
        subprocess.run([sys.executable, os.path.abspath(__file__), "--ref-worker", route, src_dir, tmp, "--workers", str(workers)],
                       check=True, env=envv, cwd=BASE_DIR)
        z = np.load(tmp, allow_pickle=True)
        if list(z["cols"]) != cols:
            raise RuntimeError(f"{route} の特徴量の列が東西線の設定と食い違います")
        Xs.append(z["X"])
        srcs += [route] * len(z["X"])
    X = np.vstack(Xs)
    np.savez(feat_path, X=X, cols=np.array(cols), src=np.array(srcs))
    return X, srcs


def farthest(X, k, seed_d):
    """互いに離れた順に k 個（最初は学習データから最も遠いもの）。"""
    n = len(X)
    if k >= n:
        return list(range(n))
    picks = [int(np.argmax(seed_d))]
    d = np.linalg.norm(X - X[picks[0]], axis=1)
    while len(picks) < k:
        i = int(np.argmax(d))
        picks.append(i)
        d = np.minimum(d, np.linalg.norm(X - X[i], axis=1))
    return picks


def allocate(counts, total):
    """区分ごとの件数 → √件数に比例した配分（各区分1以上・件数以下）。"""
    keys = list(counts)
    w = np.array([math.sqrt(counts[k]) for k in keys])
    alloc = {k: 0 for k in keys}
    if not keys or total <= 0:
        return alloc
    raw = w / w.sum() * total
    for k, x in zip(keys, raw):
        alloc[k] = int(min(counts[k], max(1, round(x))))
    return alloc


def main():
    ap = argparse.ArgumentParser(description="東西線（tozai）の LLM 評価用CSV（山形の学習データ・5駅の評価分から遠い状態）")
    ap.add_argument("--plan", action="store_true", help="候補を集めて区分の表だけ出す（候補は控えに残す）")
    ap.add_argument("--reuse-candidates", action="store_true", help="前回集めた候補を使う")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--run-states", type=int, default=1500, help="走行中の状態の数（各ノッチで約2.8行）")
    ap.add_argument("--dwell-states", type=int, default=400, help="停車中の状態の数（待機・発車で2行）")
    ap.add_argument("--trial-states", type=int, default=60, help="00_試し評価の状態の数")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--ref-worker", nargs=3, metavar=("ROUTE", "SRC_DIR", "OUT"), help=argparse.SUPPRESS)
    # 【2026-11-26 利用者の依頼「山形で評価する対象が無いときは東西線の評価を」】東西線の2回目: 1回目の評価済みの行も基準に足し、
    # 1回目と重ならない（遠い）状態を選ぶ。候補・基準の控えは --cache-tag の名前で別に置く（1回目の控えは上書きしない）
    ap.add_argument("--extra-ref", nargs=2, action="append", default=[], metavar=("ROUTE", "DIR"),
                    help="「範囲の外」を測る基準に足す（例: tozai 評価済ログ_Tozai_ymulti）")
    ap.add_argument("--cache-tag", default="", help="候補・基準の控えの名前の末尾（例: 2）")
    a = ap.parse_args()
    if a.ref_worker:
        return ref_features_main(a.ref_worker[0], a.ref_worker[1], a.ref_worker[2], a.workers)
    t0 = time.time()
    sc = scenarios()
    jobs = build_jobs(sc)
    print(f"場面 {len(sc)}・走らせ方を合わせて {len(jobs)} 本（{CFG.ROUTE}・プロンプト {PY.PROMPT_VERSION}）", flush=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    cand_path = CAND_PATH if not a.cache_tag else CAND_PATH.replace(".pkl", f"_{a.cache_tag}.pkl")
    if a.reuse_candidates and os.path.exists(cand_path):
        cands = joblib.load(cand_path)
        print(f"候補を読み込んだ: {len(cands):,} 状態", flush=True)
    else:
        print("候補を集める", flush=True)
        items = list(enumerate(jobs))
        chunks = [items[i::a.workers * 3] for i in range(a.workers * 3)]
        cands = [c for part in _pool_map(_collect_chunk, chunks, a.workers) for c in part]
        skipped = sorted({jobs[c[0]][-1] for c in cands if c[1] < 0})
        cands = [c for c in cands if c[1] >= 0]
        print(f"  始めた時点で先行がすぐ前にいて走らせられなかった場面 {len(skipped)}: {skipped}", flush=True)
        joblib.dump(cands, cand_path)
        print(f"  候補 {len(cands):,} 状態（{time.time() - t0:.0f}秒）", flush=True)

    # 範囲の外（山形の行は山形の設定で計算した特徴量。標準化は山形の学習データ〔今の2区間〕で）
    Xref, srcs = ref_features(a.workers, [tuple(x) for x in a.extra_ref], a.cache_tag)
    base_mask = np.array([s == "base" for s in srcs])
    rows = [c[2] for c in cands]
    chunks = [rows[i::a.workers * 4] for i in range(a.workers * 4)]
    print("  候補の特徴量を作る", flush=True)
    Xc = np.vstack(_pool_map(_feat_chunk, chunks, a.workers))
    order = np.concatenate([np.arange(len(rows))[i::a.workers * 4] for i in range(a.workers * 4)])
    Xc_sorted = np.empty_like(Xc)
    Xc_sorted[order] = Xc
    Xc = Xc_sorted
    sc_ = StandardScaler().fit(Xref[base_mask])
    Zref, Zc = sc_.transform(Xref), sc_.transform(Xc)
    Zbase = Zref[base_mask]
    dtr = NearestNeighbors(n_neighbors=2).fit(Zbase).kneighbors(Zbase, n_neighbors=2)[0][:, 1]
    thr = float(np.percentile(dtr, 95))
    dc = NearestNeighbors(n_neighbors=1).fit(Zref).kneighbors(Zc, n_neighbors=1)[0][:, 0]
    out_mask = dc > thr
    df = pd.DataFrame({"ji": [c[0] for c in cands], "k": [c[1] for c in cands], "dist": dc, "out": out_mask})
    df["stratum"] = [stratum(r) for r in rows]
    df["file"] = [out_file(r) for r in rows]
    df["special"] = [special(r) for r in rows]
    df["section"] = [int(_num(r, "section")) for r in rows]
    df["dwell"] = [_num(r, "is_dwelling") >= 0.5 for r in rows]
    print(f"\n範囲の外のしきい値（山形の学習データどうしの最近傍距離の95%点）: {thr:.2f}・山形の参照 {len(Xref):,} 行"
          f"（今の2区間 {int(base_mask.sum()):,}・" + "・".join(f"{r} {sum(1 for x in srcs if x == r):,}" for r in sorted(set(srcs)) if r != "base")
          + "）", flush=True)
    for (dw, sec), g in df.groupby(["dwell", "section"]):
        print(f"  {'停車中' if dw else '走行中'}・{('区間' if not dw else '駅') + str(sec)}: 候補 {len(g):6,} ・範囲の外 {g.out.mean():5.1%}", flush=True)
    ref = os.path.join(a.out_dir, "参考")
    os.makedirs(ref, exist_ok=True)
    tab = df[df.out].groupby(["file", "stratum"]).size().rename("範囲の外の候補").reset_index()
    tab.to_csv(os.path.join(ref, "区分の表.csv"), index=False, encoding="utf-8-sig")
    print("\n特別な局面（範囲の外／全部）:", {k: f"{int(((df.special == k) & df.out).sum())}/{int((df.special == k).sum())}"
                                         for k in SPECIAL_QUOTA}, flush=True)
    if a.plan:
        print(tab.groupby("file")["範囲の外の候補"].agg(["count", "sum"]).to_string())
        return 0

    # 選ぶ
    pick = []
    taken = set()
    for sp_name, q in SPECIAL_QUOTA.items():
        idx = df.index[(df.special == sp_name)].tolist()
        idx = sorted(idx, key=lambda i: -df.dist[i])
        sel = [idx[j] for j in farthest(Zc[idx], min(q, len(idx)), df.dist.values[idx])] if idx else []
        for i in sel:
            taken.add(i)
            pick.append((i, df.stratum[i] + "|" + sp_name, df.file[i]))
    for dw, total in ((False, a.run_states), (True, a.dwell_states)):
        sub = df[df.out & (df.dwell == dw) & ~df.index.isin(taken)]
        counts = sub.groupby("stratum").size().to_dict()
        alloc = allocate(counts, total - sum(1 for p in pick if df.dwell[p[0]] == dw))
        for s, n in alloc.items():
            idx = sub.index[sub.stratum == s].tolist()
            for j in farthest(Zc[idx], n, df.dist.values[idx]):
                i = idx[j]
                taken.add(i)
                pick.append((i, df.stratum[i], df.file[i]))
    trial = set()
    by_sp = defaultdict(list)
    for i, s, f in pick:
        by_sp[df.special[i] or s.split("|")[0] + "|" + s.split("|")[1]].append(i)
    keys = sorted(by_sp)
    while len(trial) < a.trial_states and any(by_sp[k] for k in keys):
        for k in keys:
            if by_sp[k] and len(trial) < a.trial_states:
                trial.add(by_sp[k].pop(0))
    plan = defaultdict(dict)
    for i, s, f in pick:
        plan[int(df.ji[i])][int(df.k[i])] = (s, "00_試し評価" if i in trial else f)
    print(f"\n選んだ状態: {len(pick)}（走行中 {sum(1 for p in pick if not df.dwell[p[0]])}・停車中 {sum(1 for p in pick if df.dwell[p[0]])}・"
          f"試し {len(trial)}）", flush=True)
    items = [(ji, jobs[ji], ks) for ji, ks in plan.items()]
    chunks = [items[i::a.workers * 3] for i in range(a.workers * 3)]
    print("各ノッチの行を作る", flush=True)
    parts = _pool_map(_variants_chunk, chunks, a.workers)
    files = defaultdict(list)
    for p in parts:
        for f, rs in p.items():
            files[f] += rs
    cols = list(rf.RAW_COLS) + ["cov_stratum"]
    os.makedirs(a.out_dir, exist_ok=True)
    tot = 0
    for f in sorted(files):
        rs = sorted(files[f], key=lambda r: r["run_id"])
        with open(os.path.join(a.out_dir, f + ".csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rs:
                o = {}
                for c in cols:
                    v = r.get(c, "")
                    o[c] = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                w.writerow(o)
        tot += len(rs)
        print(f"  {f}.csv: {len(rs)} 行", flush=True)
    sel = df.loc[[p[0] for p in pick], ["ji", "k", "stratum", "file", "special", "dist"]].copy()
    sel["job"] = [job_tag(jobs[int(j)]) for j in sel.ji]
    sel.to_csv(os.path.join(ref, "選んだ状態.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([{"番号": i, "走らせ方": job_tag(j)} for i, j in enumerate(jobs)]).to_csv(
        os.path.join(ref, "走らせ方.csv"), index=False, encoding="utf-8-sig")
    print(f"\n合計 {tot} 行 → {a.out_dir}/（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
