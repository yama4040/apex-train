# -*- coding: utf-8 -*-
"""
報酬NN の穴（2026-10-29 の健全性チェックの不合格）を埋める評価用CSV（プロンプトは v14 のまま・設計メモ §10.64）。

10/29 に今の報酬NN（10/28 11:16・v14 のラベル込み）で健全性チェック（ざっくり停止）を回すと不合格が6件あった。
学習データの LLM のラベルと照らし合わせ、評価用データで埋められる2つをここで作る:
  ①② 区間1（白兎の発車）で「出発1秒惰行」が得（Sim1_Normal +0.28・Sim5_Bwd0s +0.19。前の報酬NN は Sim1 で −3.2 の損）。
       今の報酬NN は、1秒惰行したあとの力行に0.95（前の報酬NN は0.0）、停車から直接出た最初の力行に 23.34〜23.40km で0.94
       （1秒惰行してからの力行には同じ所で1.00）を付ける（直前ノッチの近道）。DQN 20261028120056_split は白兎を出た1歩目に
       力行しない割合が85%（前回の run は39%）で、発車直後に惰行・制動・力行を1秒ごとに替えることがある
  ③④ 先行が予告なく蚕桑に300・420秒止まると「這う」が「力行⇔制動」より損（報酬NN 10.3＜42.0・ルール報酬 47.8＞41.5）。
       学習データの LLM のラベルは這う規則どおり（加速をやめて惰行 0.93・5km/h 以下からの力行 0.89）なのに、報酬NN は
       健全性チェックで通る状態で、這う惰行を0.62・目安の速度までの力行を0.23 と低く付ける
  ⑤⑥ 間隔調整（前が詰まっている）の力行は LLM のラベル自体が低い（駅出発直後 0.25・ルール報酬 0.90。167行）。
       データを足しても変わらないので、ここでは作らない（規則かプロンプトを利用者が決める）

出力: 評価用csv_Yamagata_v14b/（評価ランナーはファイル名の順に処理する）
  01_発車直後の加速.csv          羽前成田・白兎の発車から、標準運転曲線の加速区間の終わり（区間0 21.701km・区間1 23.991km）の先50m
                                 （発車から60秒まで）の走行中の状態。通常運転・遅延回復だけ（間隔調整・駅間停車防止・値が確定の局面は除く）。3ノッチの組
  02_先行の停車延長で這う.csv     先行の停車延長で這う規則（rule_reward_ymulti.overstay_crawl_case）に当たる状態。3ノッチの組
  参考/                          状態の一覧（区分・報酬NN・v14 のルール報酬）・区分の表・シナリオの一覧

候補の走らせ方（決まった方策はざっくり停止。DQN の再生は記録したときの停止のモード）
  01  シナリオ: 通常運転・後続あり（先行65km/h・出発間隔120秒・後続定時＝Sim5_Bwd0s）・遅れ15秒
      区間0 は羽前成田の発車から、区間1 は標準運転で白兎に着き、発車予定から 0・10・20 秒遅れて発車してから、
      発車直後の操作 exact（標準運転曲線どおり）/ coast1・coast2（1・2秒惰行）/ cb（惰行1秒・制動1秒）/ pb（力行1秒・制動1秒）/
      pbpb / bp（制動1秒）のあと標準運転曲線どおり
  02  シナリオ: 先行65km/h が蚕桑に180・300・420秒（出発間隔90・120秒・後続なし／定時）、白兎に300・420秒（出発間隔90・120秒）、
      先行の団子（50→40km/h）が蚕桑に90・150秒
      走らせ方: crawl（健全性チェックの這う）/ greedy（ルール貪欲）/ std（標準＝停止限界の手前で力行⇔制動）/ coaststop（惰行で駅間に止まる）/
      coastearly（45km/h で惰行し、15km/h まで落ちたら25km/h まで力行）
  DQN の再生  今の run の直近のテスト（--dqn-last 回）の全42ケース（01・02 の両方の候補になる）

選び方
  01  区分（区間 × 走らせ方の種類〔停車から直接・ためらい・DQN〕× 発車からの秒の帯 × 直前の操作）。種類ごとの割合（GROUP_SHARE）で配ってから、
      種類の中を √件数で配り、区分の中は学習データから遠い順・互いに離れた順に選ぶ（v14 と同じ）
  02  区分（区間 × 這う規則の局面 × 速度の帯 × 走らせ方の種類）ごとに、報酬NN とルール報酬の差（ノッチごとの差の最大）が
      GAP_HI（0.2）以上の状態の数で √件数に配り、区分の中はその状態から、食い違い（差の最大＋最も高いノッチが違えば0.3）の
      最も大きい状態に始めて互いに離れた順に選ぶ（ルール報酬は選ぶ目安だけ・ラベルは LLM）

**GPU は使わない**（DQN の学習器が使っている。学習中に GPU で報酬NN を何度も呼ぶと学習が数倍遅くなった。10/29）。報酬NN は各ワーカーの中で CPU で読む。

使い方:
    uv run python generate_eval_csv_v14b_ymulti.py --plan              # 候補の数と配り方だけ（候補は coverage_ymulti/candidates_v14b.pkl に控える）
    uv run python generate_eval_csv_v14b_ymulti.py --reuse-candidates  # 書き出す（--states01 / --states02 状態の数・--workers 並列数）
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""              # GPU は DQN の学習器が使うので触らない（10/29）
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import io
import re
import json
import glob
import math
import argparse
import contextlib
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

import config_ymulti as CFG
import reward_features_ymulti as rf
import rule_reward_ymulti as RR
import standard_policy_ymulti as SP
import check_reward_sanity_ymulti as CK
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
from generate_eval_csv_visited_ymulti import farthest_points

OUT_DIR = "評価用csv_Yamagata_v14b"
STOP_MODE = "rough"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261028120056_split")
C_, P_, B_ = COV.C_, COV.P_, COV.B_
GROUPS = ("01", "02")
FNAME = {"01": "01_発車直後の加速.csv", "02": "02_先行の停車延長で這う.csv"}
ACCEL_END = CK.STD_ACCEL_END                 # 標準運転曲線が最初に力行をやめる位置 {区間: km}
DEP_WINDOW_S = 60.0                          # 01: 発車から何秒までの状態を候補にするか
DEP_TAIL_KM = 0.05                           # 01: 加速区間の終わりの先何 km までを候補にするか
PREFIX = {"exact": [], "coast1": [C_], "coast2": [C_, C_], "cb": [C_, B_], "pb": [P_, B_], "pbpb": [P_, B_, P_, B_], "bp": [B_]}
LATES = (0.0, 10.0, 20.0)                    # 01: 白兎を発車予定から何秒遅れて発車するか
POL02 = ("crawl", "greedy", "std", "coaststop", "coastearly")
GROUP_SHARE = {"停車から直接": 0.25, "ためらい": 0.35, "DQN": 0.40}     # 01: 走らせ方の種類ごとの割合
GAP_HI = 0.2                                 # 02: 報酬NN とルール報酬の差の最大がこれ以上の状態から選ぶ
COAST_EARLY_KMH = 45.0

_NNP = None


def nn_predictor():
    """報酬NN（今の本番のモデル）。ワーカーごとに1回だけ CPU で読む。"""
    global _NNP
    if _NNP is None:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from direct_reward_predictor_ymulti import DirectRewardPredictorYMulti
            _NNP = DirectRewardPredictorYMulti()
    return _NNP


def _f(r, k, default=0.0):
    return rf._f(r, k, default)


def _s(r, k):
    return rf._s(r, k)


def _slim(raw):
    """書き出す列だけにした生の状態（候補の控えを小さくする）。"""
    return {k: raw.get(k) for k in rf.RAW_COLS}


# =============================================================================
# シナリオ・走らせ方
# =============================================================================
def scenarios_01():
    return [("normal", {}),
            ("bwd0", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 0.0}),
            ("delay15", {"delay": 15.0})]


def scenarios_02():
    out = []
    for c in (180, 300, 420):
        for hw in (90.0, 120.0):
            for bd in (None, 0.0):
                kw = {"f_train_csv": CFG.f_train_csv(65, 30, c), "headway": hw}
                if bd is not None:
                    kw["backward_delay"] = bd
                out.append((f"fwd65_c{c}_hw{int(hw)}_{'nobwd' if bd is None else 'bwd0'}", kw))
    for b in (300, 420):
        for hw in (90.0, 120.0):
            out.append((f"fwd65_b{b}_hw{int(hw)}", {"f_train_csv": CFG.f_train_csv(65, b, 30), "headway": hw}))
    for d in (90.0, 150.0):
        out.append((f"slow50to40_c{int(d)}", {"f_train_csv": CFG.f_train_slow_csv(50, 40), "headway": 90.0,
                                               "backward_delay": 0.0, "forward_dwell": {1: 30.0, 2: d}}))
    return out


def scen_table():
    t = {f"01:{n}": kw for n, kw in scenarios_01()}
    t.update({f"02:{n}": kw for n, kw in scenarios_02()})
    return t


def dqn_cycles(run, last):
    cyc = sorted(int(re.match(r"(\d+)_summary", os.path.basename(p)).group(1))
                 for p in glob.glob(os.path.join(run, "*_summary.json")))
    return [c for c in cyc if c > 0][-last:]


def build_jobs(dqn_run, last):
    jobs = []
    for name, _kw in scenarios_01():
        for pf in PREFIX:
            jobs.append(("p01", name, 0, 0.0, pf))
            for late in LATES:
                jobs.append(("p01", name, 1, late, pf))
    for name, _kw in scenarios_02():
        for post in POL02:
            jobs.append(("p02", name, post))
    if dqn_run:
        run = os.path.basename(os.path.normpath(dqn_run))
        for cyc in dqn_cycles(dqn_run, last):
            for p in sorted(glob.glob(os.path.join(dqn_run, f"{cyc}_*_meta.json"))):
                meta = json.load(open(p, encoding="utf-8"))
                jobs.append(("dqn", run, int(cyc), int(meta["case"])))
    return jobs


def job_tag(job):
    if job[0] == "dqn":
        return f"{job[1]}__c{job[2]}__ci{job[3]}"
    if job[0] == "p01":
        return f"{job[1]}__s{job[2]}__late{int(job[3])}__{job[4]}"
    return f"{job[1]}__{job[2]}"


def job_src(job):
    if job[0] == "dqn":
        return "DQN"
    if job[0] == "p01":
        return "停車から直接" if job[4] == "exact" else "ためらい"
    return "決まった方策"


def job_mode(job):
    if job[0] == "dqn":
        cfg = os.path.join("data_ymulti", job[1], "run_config.json")
        return json.load(open(cfg, encoding="utf-8")).get("stop_mode", "precise") if os.path.exists(cfg) else "precise"
    return STOP_MODE


def _make_env(mode):
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=mode, long_dwell_obs=True)


def prefix_policy(prefix):
    """発車直後に prefix の操作を1秒ずつ行い、あとは標準運転曲線どおり（加速区間は全力で力行）。"""
    base = CK.exact_standard(0)

    def pol(env, st):
        i = st.get("i", 0)
        if i < len(prefix):
            st["i"] = i + 1
            return prefix[i]
        return base(env, st.setdefault("base", {"braking": False}))
    return pol


def coastearly(env, st):
    """45km/h まで力行して惰行。15km/h まで落ちたら25km/h まで力行（駅間で止まらないよう）。駅・停止限界の手前は制動。"""
    if env.is_dwelling:
        for k in ("braking", "coast", "rp"):
            st.pop(k, None)
        return SP.follow_action(env, st)
    r = env.last_raw_state or {}
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B_
    if _f(r, "delta_stop_eff", 1e9) <= 15.0:
        return B_
    v = env.speed
    if not st.get("coast") and v < COAST_EARLY_KMH:
        return P_
    st["coast"] = True
    if v < 15.0:
        st["rp"] = True
    if st.get("rp") and v < 25.0:
        return P_
    st["rp"] = False
    return C_


def policy02(post):
    return {"crawl": CK.overstay_policy("crawl"), "coaststop": CK.overstay_policy("coast_stop"),
            "std": CK.follow(), "greedy": CK.rule_greedy, "coastearly": coastearly}[post]


def walk(env, job, scen, on_state, max_steps=6000):
    """job を走らせ、走行中の各歩の手前で on_state(k, ext) を呼ぶ。ext は {"t_dep": 発車からの秒, "sec": 区間}。
    on_state は状態を変えない（各ノッチを試したら元に戻す）。01 の決まった方策は発車から60秒・加速区間の先50m で打ち切る。"""
    if job[0] == "dqn":
        _, run, cyc, ci = job
        meta = json.load(open(os.path.join("data_ymulti", run, f"{cyc}_{ci}_meta.json"), encoding="utf-8"))
        log = pd.read_csv(os.path.join("data_ymulti", run, f"{cyc}_{ci}.csv"), low_memory=False, usecols=["current_notch"])
        env.reset(**meta["kw"])
        t_dep = None if env.is_dwelling else env.t
        for k, nt in enumerate(log["current_notch"]):
            if not env.is_dwelling:
                on_state(k, {"t_dep": env.t - t_dep if t_dep is not None else 1e9, "sec": env.section})
            was = env.is_dwelling
            _o, _r, done = env.step(COV.NOTCH[nt])
            if was and not env.is_dwelling:
                t_dep = env.t
            if done:
                break
        return
    if job[0] == "p01":
        _, name, sec, late, pf = job
        env.reset(**scen[f"01:{name}"])
        t_dep = env.t if sec == 0 else None
        st_a, st_b, pol = {"braking": False}, {}, prefix_policy(PREFIX[pf])
        for k in range(max_steps):
            if env.is_dwelling or env.section < sec:
                if env.is_dwelling:                              # 白兎の停車: 発車予定から late 秒遅れて発車
                    st_a["braking"] = False
                    dt = CFG.DWELL_TIME_STEP
                    if env.dwell_elapsed + dt < CFG.STD_DWELL:
                        a = B_
                    else:
                        sd = env.sched_departure[env.dwell_station_index]
                        plan = max(sd if sd is not None else 0.0, env.t - env.dwell_elapsed + CFG.STD_DWELL)
                        a = P_ if env.t + dt >= plan + late - 1e-6 else B_
                else:
                    a = CK.apply_forbid(env, st_a, SP.follow_action(env, st_a))
                was = env.is_dwelling
                _o, _r, done = env.step(a)
                if was and not env.is_dwelling:
                    t_dep = env.t
                if done:
                    return
                continue
            if env.section != sec or t_dep is None:
                return
            if env.position > ACCEL_END[sec] + DEP_TAIL_KM or env.t - t_dep > DEP_WINDOW_S:
                return
            on_state(k, {"t_dep": env.t - t_dep, "sec": sec})
            a = CK.apply_forbid(env, st_b, pol(env, st_b))
            _o, _r, done = env.step(a)
            if done or env.is_dwelling:
                return
        return
    _, name, post = job
    env.reset(**scen[f"02:{name}"])
    st, pol = {"braking": False}, policy02(post)
    for k in range(max_steps):
        if not env.is_dwelling:
            on_state(k, {"t_dep": 1e9, "sec": env.section})
        a = pol(env, st)
        a = CK.apply_forbid(env, st, a) if post in ("std", "crawl", "coaststop") else V8.safe(env, a)
        _o, _r, done = env.step(a)
        if done:
            break


# =============================================================================
# 候補の条件・区分
# =============================================================================
def _confirmed(r):
    """値が確定の局面（先行待ち・信号開通後の再加速・先行の停車延長で這う・停車延長後の再加速）。"""
    return (RR.waiting_at_limit(r) or RR.restart_after_clear(r) or RR.overstay_crawl_case(r) is not None
            or RR.after_overstay_reaccel_case(r) is not None)


def is_01(r, ext):
    if r is None or _f(r, "is_dwelling") >= 0.5:
        return False
    sec = ext["sec"]
    if sec not in ACCEL_END or ext["t_dep"] > DEP_WINDOW_S or _f(r, "position") > ACCEL_END[sec] + DEP_TAIL_KM:
        return False
    if rf.decide_mode(r) not in ("normal", "delay_recovery"):
        return False
    return not _confirmed(r)


def crawl_kind(r):
    c = RR.overstay_crawl_case(r)
    if c is None:
        return None
    s = c[0]
    for key, lab in (("以下", "5km/h以下から力行"), ("移った直後", "目安まで加速して惰行に移った直後"),
                     ("力行している途中", "目安まで力行している途中"), ("加速をやめて惰行", "加速をやめて惰行")):
        if key in s:
            return lab
    return "その他"


def is_02(r):
    return r is not None and _f(r, "is_dwelling") < 0.5 and crawl_kind(r) is not None


def prev_kind(r):
    """この歩の手前の操作の並び（停車から直接か・短い切り替えの途中か）。"""
    notch, hold = _s(r, "current_notch")[:2], _f(r, "holding_time")
    prev, pdur = _s(r, "prev_notch")[:2], _f(r, "prev_notch_duration")
    # 停車（羽前成田は始めの制動の保持）から直接: まだ停車の制動のままか、停車の制動から切り替えた力行を続けている
    if (notch == "ブレ" and hold >= 20.0) or (notch == "力行" and prev == "ブレ" and pdur >= 20.0):
        return "停車から"
    if hold < 5.0 and _f(r, "prev_notch_duration") < 5.0:
        return "短い切替の途中"
    return "その他"


def stratum01(r, ext, src):
    t = ext["t_dep"]
    tb = "0〜5秒" if t < 5 else ("5〜12秒" if t < 12 else ("12〜25秒" if t < 25 else "25〜60秒"))
    return f"{src}|区間{ext['sec']}|発車から{tb}|{prev_kind(r)}"


def stratum02(r, ext, src):
    v = _f(r, "current_speed")
    vb = "0〜5" if v < 5 else ("5〜15" if v < 15 else ("15〜25" if v < 25 else "25〜"))
    return f"区間{ext['sec']}|{crawl_kind(r)}|{vb}km/h|{'DQN' if src == 'DQN' else '決まった方策'}"


def probe(env):
    """今の状態で許される各ノッチを1歩試す。返り値 [(ノッチ, 1歩後の生の状態, 報酬NN, ルール報酬)]（状態は元に戻す）。"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    out = []
    for b in (C_, P_, B_):
        if forb[b]:
            continue
        env.restore(snap)
        env.step(b)
        raw = dict(env.last_raw_state)
        out.append((b, _slim(raw), float(nn_predictor().predict_reward(dict(raw))), float(RR.evaluate(dict(raw)))))
    env.restore(snap)
    return out


def score(trial):
    nn = np.array([t[2] for t in trial])
    ru = np.array([t[3] for t in trial])
    gap = float(np.max(np.abs(nn - ru)))
    flip = float(set(np.flatnonzero(nn >= nn.max() - 1e-9)).isdisjoint(np.flatnonzero(ru >= ru.max() - 1e-9)))
    return gap + 0.3 * flip, gap, flip


# =============================================================================
# 候補を集める（並列）
# =============================================================================
def _collect_chunk(items):
    scen = scen_table()
    envs, cands = {}, []
    for ji, job in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]
        src = job_src(job)
        groups = ("01",) if job[0] == "p01" else (("02",) if job[0] == "p02" else GROUPS)

        def on_state(k, ext, ji=ji, env=env, src=src, groups=groups):
            r = env.last_raw_state
            if r is None:
                return
            if "01" in groups and is_01(r, ext):
                cands.append(("01", ji, k, _slim(r), dict(ext), src, None))
            if "02" in groups and is_02(r):
                tr = probe(env)
                if tr:
                    cands.append(("02", ji, k, _slim(r), dict(ext), src, tr))
        walk(env, job, scen, on_state)
    return cands


def _variants_chunk(items):
    """01: 選んだ状態（歩 k の手前）まで作り直し、許される各ノッチを1歩進めた行（報酬NN・ルール報酬つき）を返す。"""
    scen = scen_table()
    envs, out = {}, []
    for ji, job, ks in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]

        def on_state(k, ext, ks=ks, env=env, ji=ji):
            if k in ks:
                out.append((ji, k, probe(env), float(env.last_raw_state.get("position") or 0.0)))
        walk(env, job, scen, on_state)
    return out


def _pool_map(fn, items, workers, parts):
    from concurrent.futures import ProcessPoolExecutor
    chunks = [items[i::parts] for i in range(parts)]
    chunks = [c for c in chunks if c]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(fn, chunks)


# =============================================================================
# 選ぶ
# =============================================================================
def select_01(cd, X, d_train, n_states):
    """種類ごとの割合で配ってから、種類の中を √件数で配る。区分の中は学習データから遠い順・互いに離れた順。"""
    picks, tabs = [], []
    for src, share in GROUP_SHARE.items():
        ix = np.where(cd["_src"].values == src)[0]
        if len(ix) == 0:
            continue
        counts = cd["_stratum"].iloc[ix].value_counts()
        q = V8.alloc_sqrt(counts, int(math.ceil(n_states * share)), floor=1)
        for s, qq in q.items():
            if qq <= 0:
                continue
            sub = np.where(cd["_stratum"].values == s)[0]
            sel = farthest_points(X[sub], int(qq), d_train[sub])
            picks += [(int(sub[j]), s, rank) for rank, j in enumerate(sel)]
        tabs.append(pd.DataFrame({"候補": counts, "選ぶ": q}).fillna(0).astype(int))
    tab = pd.concat(tabs).sort_values("選ぶ", ascending=False) if tabs else pd.DataFrame()
    return picks, tab


def select_02(cd, X, d_train, n_states):
    """報酬NN とルール報酬の食い違いが GAP_HI 以上の状態の数で √件数に配り（食い違いの大きい区分を厚く。10/29 の1回目の配り方は
    候補の数で配ったため、差0.04 の区分に6状態・差0.75 の区分に1〜2状態だった）、区分の中は食い違いが GAP_HI 以上の状態から、
    食い違いの最も大きい状態に始めて互いに離れた順に選ぶ。"""
    hi = cd["_gap"].values >= GAP_HI
    counts = cd["_stratum"].value_counts()
    n_hi = cd.loc[hi, "_stratum"].value_counts()
    q = V8.alloc_sqrt(n_hi, n_states, floor=1)
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = np.where((cd["_stratum"].values == s) & hi)[0]
        sel = farthest_points(X[sub], int(qq), cd["_score"].values[sub] + 1e-3 * d_train[sub])
        picks += [(int(sub[j]), s, rank) for rank, j in enumerate(sel)]
    tab = pd.DataFrame({"候補": counts, f"差{GAP_HI:g}以上": n_hi, "選ぶ": q,
                        "差の最大の平均": cd.groupby("_stratum")["_gap"].mean().round(3)})
    return picks, tab.fillna(0).astype({"候補": int, f"差{GAP_HI:g}以上": int, "選ぶ": int}).sort_values("選ぶ", ascending=False)


def rows_from(g, job, k, trial, stratum):
    rows = []
    for b, raw, nn, ru in trial:
        r = dict(raw)
        r["run_id"] = f"v14b_{g}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = stratum
        r["_nn"], r["_rule"] = nn, ru
        rows.append(r)
    return rows


def order_states(states):
    """状態（3ノッチの組）を、特徴量で互いに離れた順に並べる（途中で評価を止めても偏らないように）。"""
    if len(states) <= 2:
        return states
    X = StandardScaler().fit_transform(rf.build_state_matrix(pd.DataFrame([s[0] for s in states]))[0])
    sel = farthest_points(X, len(X), np.linalg.norm(X - X.mean(axis=0), axis=1))
    chosen = set(sel)
    return [states[i] for i in sel] + [states[i] for i in range(len(states)) if i not in chosen]


def reference_table(rows):
    out = []
    for r in rows:
        out.append({"run_id": r["run_id"], "区分": r["cov_stratum"], "ノッチ": r.get("current_notch"),
                    "モード": rf.decide_mode(r), "報酬NN": round(r["_nn"], 3), "v14のルール報酬": round(r["_rule"], 3),
                    "差（NN−ルール）": round(r["_nn"] - r["_rule"], 3), "這う規則": crawl_kind(r) or "",
                    "速度": round(_f(r, "current_speed"), 2), "v_std": round(_f(r, "v_std"), 2),
                    "位置[km]": round(_f(r, "position"), 4), "駅まで[m]": round(_f(r, "dist_to_next_station"), 1),
                    "継続[s]": r.get("holding_time"), "直前のノッチ": r.get("prev_notch"), "直前の継続[s]": r.get("prev_notch_duration"),
                    "停止限界まで[m]": r.get("dist_to_stop_limit"), "遅れ[s]": round(_f(r, "total_delay"), 1),
                    "区間": int(_f(r, "section"))})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="報酬NN の穴（10/29 の健全性チェックの不合格）を埋める評価用CSVを作る")
    ap.add_argument("--states01", type=int, default=90, help="01 発車直後の加速 の状態の数（1状態あたり3行まで）")
    ap.add_argument("--states02", type=int, default=80, help="02 先行の停車延長で這う の状態の数（1状態あたり3行まで）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-last", type=int, default=10, help="再生する DQN のテスト（最新から何回分か）")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=6, help="並列数（DQN の学習と CPU を分け合うので控えめに）")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    cand_path = os.path.join("coverage_ymulti", "candidates_v14b.pkl")
    # 【10/29】候補は走行の番号で控えるので、走行の一覧も一緒に控えて使い回す。学習中の DQN はテストが増え続け、
    # 一覧を作り直すと「直近 N 回」がずれて別のテストを再生していた（1回目の書き出しで 01 の DQN の行が別の状態になった）
    saved = joblib.load(cand_path) if a.reuse_candidates and os.path.exists(cand_path) else None
    if isinstance(saved, dict) and "jobs" in saved:
        jobs, cands = saved["jobs"], saved["cands"]
        print(f"前回集めた候補を使います: {len(cands):,} 状態（{saved.get('made', '')} に集めたもの）")
    else:
        if saved is not None:
            print("控えに走行の一覧が無い（古い形式）ので集め直します")
        jobs = build_jobs(a.dqn_run, a.dqn_last)
    dq = sorted({j[2] for j in jobs if j[0] == "dqn"})
    print(f"停止のモード（決まった方策）: {STOP_MODE} / 走らせる走行 {len(jobs)} 本（01 の決まった方策 {sum(j[0] == 'p01' for j in jobs)}・"
          f"02 の決まった方策 {sum(j[0] == 'p02' for j in jobs)}・DQN の再生 {sum(j[0] == 'dqn' for j in jobs)}"
          f"〔{os.path.basename(a.dqn_run)} の {dq}〕） / 並列 {a.workers}（GPU は使わない）", flush=True)
    if not (isinstance(saved, dict) and "jobs" in saved):
        cands, n, parts = [], 0, a.workers * 4
        for part in _pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 6 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態", flush=True)
        os.makedirs(os.path.dirname(cand_path), exist_ok=True)
        import time
        joblib.dump({"jobs": jobs, "cands": cands, "made": time.strftime("%Y-%m-%d %H:%M")}, cand_path)
    if not cands:
        print("候補がありませんでした")
        return

    train = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
                       for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))], ignore_index=True)
    Xt = rf.build_state_matrix(train)[0]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    want = {"01": a.states01, "02": a.states02}
    plans = {}
    for g in GROUPS:
        sub = [c for c in cands if c[0] == g]
        if not sub:
            print(f"\n[{g}] 候補なし")
            continue
        cd = pd.DataFrame([c[3] for c in sub])
        cd["_job"] = [c[1] for c in sub]
        cd["_k"] = [c[2] for c in sub]
        cd["_src"] = [c[5] for c in sub]
        cd["_ext"] = [c[4] for c in sub]
        cd["_trial"] = [c[6] for c in sub]
        cd["_stratum"] = [stratum01(c[3], c[4], c[5]) if g == "01" else stratum02(c[3], c[4], c[5]) for c in sub]
        cd = cd.drop_duplicates(["_job", "_k"]).reset_index(drop=True)
        X0 = rf.build_state_matrix(cd.drop(columns=["_ext", "_trial"]))[0]
        _u, first = np.unique(np.round(X0, 5), axis=0, return_index=True)
        keep = np.sort(first)
        cd, X0 = cd.iloc[keep].reset_index(drop=True), X0[keep]
        sc = StandardScaler().fit(np.vstack([Xt, X0]))
        X = sc.transform(X0)
        d_train = NearestNeighbors(n_neighbors=1).fit(sc.transform(Xt)).kneighbors(X)[0][:, 0]
        print(f"\n[{g}] {FNAME[g]}: 候補 {len(cd):,} 状態（特徴量が同じものをまとめたあと）")
        if g == "02":
            sc_ = [score(t) for t in cd["_trial"]]
            cd["_score"] = [s[0] for s in sc_]
            cd["_gap"] = [s[1] for s in sc_]
            cd["_flip"] = [s[2] for s in sc_]
            print(f"  報酬NN とルール報酬の差の最大: 平均 {cd['_gap'].mean():.3f} / 0.3以上 {int((cd['_gap'] >= 0.3).sum())} 状態 / "
                  f"最も高いノッチが違う {int(cd['_flip'].sum())} 状態")
            picks, tab = select_02(cd, X, d_train, want[g])
        else:
            picks, tab = select_01(cd, X, d_train, want[g])
        print(tab.to_string())
        print(f"  区分 {len(tab)} 個・選ぶ状態 {int(tab['選ぶ'].sum())}")
        plans[g] = (cd, picks, tab)
    if a.plan:
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    total = 0
    for g, (cd, picks, tab) in plans.items():
        states = []
        base = cd.drop(columns=["_ext", "_trial"])
        if g == "02":
            for i, s, _rank in picks:
                ji, k = int(cd.at[i, "_job"]), int(cd.at[i, "_k"])
                states.append((base.iloc[i].to_dict(), rows_from(g, jobs[ji], k, cd.at[i, "_trial"], s)))
        else:
            wantk = defaultdict(dict)
            for i, s, _rank in picks:
                wantk[int(cd.at[i, "_job"])][int(cd.at[i, "_k"])] = (i, s)
            items = [(ji, jobs[ji], set(ks)) for ji, ks in sorted(wantk.items())]
            got = {}
            for part in _pool_map(_variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
                for ji, k, trial, pos in part:
                    got[(ji, k)] = (trial, pos)
            miss = moved = 0
            for ji, ks in wantk.items():
                for k, (i, s) in ks.items():
                    trial, pos = got.get((ji, k), (None, None))
                    if not trial:
                        miss += 1
                        continue
                    if abs(pos - float(cd.at[i, "position"])) > 1e-6:      # 選んだ状態と同じ所まで作り直せたか
                        moved += 1
                        continue
                    states.append((base.iloc[i].to_dict(), rows_from(g, jobs[ji], k, trial, s)))
            if miss or moved:
                print(f"[{g}] 作り直せなかった状態 {miss}・選んだ状態と位置が食い違った状態 {moved}（どちらも書かない）")
        states = order_states(states)
        rows = [r for _s0, rs in states for r in rs]
        print(f"[{g}] {len(states)} 状態・{len(rows):,} 行", flush=True)
        V8.write_rows(a.out_dir, FNAME[g], rows)
        reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FNAME[g]}"), index=False, encoding="utf-8-sig")
        tab.to_csv(os.path.join(a.out_dir, "参考", f"区分の表_{FNAME[g]}"), encoding="utf-8-sig")
        total += len(rows)
    sc_rows = [{"用途": "01", "シナリオ": n, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in kw.items()}}
               for n, kw in scenarios_01()]
    sc_rows += [{"用途": "02", "シナリオ": n, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in kw.items()}}
                for n, kw in scenarios_02()]
    pd.DataFrame(sc_rows).to_csv(os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False, encoding="utf-8-sig")
    print(f"合計 {total:,} 行 → {a.out_dir}/")


if __name__ == "__main__":
    main()
