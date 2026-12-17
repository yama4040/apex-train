# -*- coding: utf-8 -*-
"""
5駅（ext5: 羽前成田→白兎→蚕桑→鮎貝→四季の郷）の LLM 評価用CSV を、**今の報酬NN の学習データから遠い状態**で作る
（2026-11-20・利用者の判断・docs_マルチエージェント_設計.md §17。プロンプトは v25）。

今の学習データ（train_reward_csv_direct_Yamagata・今の2区間の29,666行）の範囲に入る状態は今のラベルをそのまま使える。
範囲の外（蚕桑→鮎貝の急な下り・3.3km の長い区間・鮎貝→四季の郷の短い区間・中間駅になった蚕桑と鮎貝の発車判断など）だけを LLM に評価させる。
作りは generate_eval_csv_tozai.py・generate_eval_csv_coverage_ymulti.py と同じ:

  1. 候補を集める: 5駅の環境（YMULTI_ROUTE=ext5）を、場面（下）× 走らせ方（標準運転〔v_std・＋3・−5km/h〕・規則どおり〔v25 の1歩貪欲〕・
     今の2区間で学んだ DQN〔data_ymulti/20261117105142_split の 23,000〕・駅間停車防止・遅延回復・負例〔過剰力行・早すぎる惰行・無駄な制動・
     ノコギリ・制動の遅早・ちんたら運転〕× 停車の長さ）で走らせ、走行中は3歩ごと（駅手前100m 以内は10歩ごと）、停車中は決まった経過秒の状態を候補にする。
  2. 範囲の外を測る: 学習データの行と候補を今の特徴量（reward_features_ymulti・166列）にし、学習データで標準化して、最も近い学習データの行までの
     距離を測る。学習データどうしの最近傍距離の95%点より遠ければ範囲の外。
  3. 区分ごとに配る: 範囲の外の状態を、区分（走行中は 区間×フェーズ×モード×列車、停車中は 駅×状況の余裕×列車×指令）ごとに √件数で配り、
     区分の中では互いに離れた順に選ぶ。v25 の急な下りの抑速・短い区間の発車直後・中間駅になった蚕桑と鮎貝の発車判断は最低数を足す。
  4. 選んだ状態で許される各ノッチを1歩進めた行を書く（停車中は待機・発車）。

出力: 評価用csv_Yamagata_ext5/（評価ランナーはファイル名の順に処理する）
  00_試し評価.csv                 … 区分ごとに少しずつ（v25 の規則に当たる状態を多めに。まずこれだけ評価して規則どおりかを確かめる）
  01_急な下り_蚕桑→鮎貝.csv      … 区間2（3,283m・−10〜−12.5‰ が1.7km）の走行
  02_短い区間_鮎貝→四季の郷.csv   … 区間3（704m・運転時分78秒）の走行
  03_駅停車中の発車判断.csv       … 蚕桑・鮎貝（中間駅になった）と白兎・羽前成田の停車
  04_区間0・1.csv                 … 羽前成田→蚕桑の走行で範囲の外になった状態（2駅先までの残りが変わった所など）
  参考/                           … 区分の表・場面と走らせ方の一覧・選んだ状態の一覧

使い方（CPU だけ・学習中の DQN の GPU を取らない）:
  cd /home/haru1/apex-train
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_ext5_ymulti.py --plan               # 候補を集めて区分の表だけ（候補は控えに残る）
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_ext5_ymulti.py --reuse-candidates   # 書き出す
  YMULTI_ROUTE=ext5 uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_ext5 --out-dir 評価済ログ_Yamagata_ext5 --dry-run
"""
import os
os.environ.setdefault("YMULTI_ROUTE", "ext5")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import io
import csv
import glob
import json
import math
import time
import argparse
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
import prompt_versions_ymulti as PV
from actions import Actions

assert CFG.ROUTE == "ext5", "YMULTI_ROUTE=ext5 で動かすこと"
C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
TAG = {C_: "C", P_: "P", B_: "B"}
OUT_DIR_DEFAULT = "評価用csv_Yamagata_ext5"
CACHE_DIR = "coverage_ymulti_ext5"
CAND_PATH = os.path.join(CACHE_DIR, "candidates_ext5.pkl")
TRAIN_FEAT_PATH = os.path.join(CACHE_DIR, "train_features_ext5.npz")
TRAIN_DIR = "train_reward_csv_direct_Yamagata"           # 今の2区間の学習データ（読むだけ）
STOP_MODE = "rough"                                       # DQN と同じ（駅手前でも1秒刻み）
DQN_RUN = os.path.join("data_ymulti", "20261117105142_split")
DQN_CYCLE = 23000
DWELL_CHECK = {30, 31, 32, 35, 40, 45, 50, 60, 75, 90, 120, 150, 180, 240, 300, 360, 420}
EXCLUDE_FEATURES = ["standard_headway"]
NAMES = [CFG.STATION_NAMES_JA[i] for i in CFG.STATION_INDICES]       # 羽前成田・白兎・蚕桑・鮎貝・四季の郷


# =============================================================================
# 場面と走らせ方
# =============================================================================
def scenarios():
    """(名前, reset の引数) の並び。区間1〜3から始め、先行・後続・指令・遅れを組み合わせる。"""
    f = CFG.f_train_csv
    sc = []

    def add(name, kw):
        sc.append((name, kw))
    for s in (1, 2, 3):
        for d in (0, 30, 75, 150):
            add(f"s{s}_solo_d{d}", {"start_section": s, "delay": float(d)})
        for v in (65, 55, 45):
            for hw in (120.0, 90.0):
                add(f"s{s}_v{v}_hw{int(hw)}", {"start_section": s, "f_train_csv": f(v, 30, 30), "headway": hw})
        for v1, v2 in ((50, 40), (55, 45), (45, 35)):
            add(f"s{s}_slow{v1}to{v2}", {"start_section": s, "f_train_csv": CFG.f_train_slow_csv(v1, v2), "headway": 110.0})
        for bd in (0.0, 60.0):
            add(f"s{s}_v60_bw{int(bd)}", {"start_section": s, "f_train_csv": f(60, 30, 30), "headway": 120.0, "backward_delay": bd})
        add(f"s{s}_d45_v65_hw120", {"start_section": s, "delay": 45.0, "f_train_csv": f(65, 30, 30), "headway": 120.0})
        add(f"s{s}_d90_bw0", {"start_section": s, "delay": 90.0, "f_train_csv": f(60, 30, 30), "headway": 120.0, "backward_delay": 0.0})
        # 先行の突発的な遅延（次駅・その次の駅で停車が延びる）。次駅なら停車から始めて発車判断も見る
        for st in (s + 1, s + 2):
            if st <= len(NAMES) - 1:
                for x in (60.0, 90.0):
                    kw = {"start_section": s, "f_train_csv": f(60, 30, 30), "headway": 120.0, "forward_dwell": {st: x}}
                    if st == s + 1:
                        kw["start_dwell"] = True
                    add(f"s{s}_v60_fd{st}_{int(x)}", kw)
    # 指令（当該駅が蚕桑・鮎貝・四季の郷）。当該駅の1つ手前から停車で始める場面と、2つ手前から走る場面
    for dtype in ("sick", "door", "emergency", "adjust", "accident"):
        info = CFG.DISPATCH_TYPES[dtype]
        fdw = float(info["forward_dwell"]) if info["forward_dwell"] else 45.0
        for st in (2, 3, 4):
            for s in (st - 1, st - 2):
                if s < 0:
                    continue
                kw = {"start_section": s, "f_train_csv": f(60, 30, 30), "headway": 120.0,
                      "dispatch": {"type": dtype, "station": st}, "forward_dwell": {st: fdw}}
                if s == st - 1:
                    kw["start_dwell"] = True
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
        return "03_駅停車中の発車判断"
    sec = int(_num(r, "section"))
    if sec == 2:
        return "01_急な下り_蚕桑→鮎貝"
    if sec == 3:
        return "02_短い区間_鮎貝→四季の郷"
    return "04_区間0・1"


def special(r):
    """最低数を足す局面（00_試し評価にも多めに入れる）。"""
    t = steep_tag(r)
    if t:
        return "v25_" + t
    if _num(r, "is_dwelling") < 0.5 and int(_num(r, "section")) == 3 and phase_group(r) == "出発直後":
        return "短い区間の出発直後"
    if _num(r, "is_dwelling") >= 0.5 and int(_num(r, "section")) in (2, 3):
        return f"{NAMES[int(_num(r, 'section'))]}の発車判断"
    return ""


SPECIAL_QUOTA = {"v25_急な下りの抑速・制限速度の手前": 25, "v25_急な下りの抑速・制限速度 −5km/h まで落としている途中": 20,
                 "v25_急な下りの抑速・制限速度 −5km/h 以上で惰行": 30, "v25_急な下りを出た直後・1歩前が抑速の制動": 10,
                 "短い区間の出発直後": 30, "蚕桑の発車判断": 40, "鮎貝の発車判断": 40}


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
            if "CBTC停止限界" not in msg:            # 始めた時点で先行がすぐ前にいる場面（遅い先行と区間3など）は数えるだけ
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
            forb = list(env.forbidden_action)            # 禁止は元の状態で1回だけ取る
            for b in trial:
                if forb[b]:
                    continue
                env.restore(snap)
                with contextlib.redirect_stdout(io.StringIO()):
                    env.step(b)
                raw = dict(env.last_raw_state)
                fname = ks[k][1]
                raw["run_id"] = f"ext5_{fname[:2]}__{job_tag(job)}__k{k}__{TAG[b]}"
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
# 範囲の外と選び方
# =============================================================================
def train_features(workers):
    if os.path.exists(TRAIN_FEAT_PATH):
        z = np.load(TRAIN_FEAT_PATH, allow_pickle=True)
        if list(z["cols"]) == [c for c in rf.STATE_FEATURE_COLS if c not in EXCLUDE_FEATURES]:
            return z["X"]
    rows = []
    for f in sorted(glob.glob(os.path.join(TRAIN_DIR, "*.csv"))):
        rows += pd.read_csv(f, low_memory=False).to_dict("records")
    print(f"  学習データ {len(rows):,} 行の特徴量を作る", flush=True)
    chunks = [rows[i::workers * 4] for i in range(workers * 4)]
    parts = _pool_map(_feat_chunk, chunks, workers)
    X = np.vstack(parts)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(TRAIN_FEAT_PATH, X=X, cols=np.array([c for c in rf.STATE_FEATURE_COLS if c not in EXCLUDE_FEATURES]))
    return X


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
    ap = argparse.ArgumentParser(description="5駅（ext5）の LLM 評価用CSV（今の学習データから遠い状態）")
    ap.add_argument("--plan", action="store_true", help="候補を集めて区分の表だけ出す（候補は控えに残す）")
    ap.add_argument("--reuse-candidates", action="store_true", help="前回集めた候補を使う")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--run-states", type=int, default=780, help="走行中の状態の数（各ノッチで約2.8行）")
    ap.add_argument("--dwell-states", type=int, default=260, help="停車中の状態の数（待機・発車で2行）")
    ap.add_argument("--trial-states", type=int, default=50, help="00_試し評価の状態の数")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    a = ap.parse_args()
    t0 = time.time()
    sc = scenarios()
    scen = dict(sc)
    jobs = build_jobs(sc)
    print(f"場面 {len(sc)}・走らせ方を合わせて {len(jobs)} 本（{CFG.ROUTE}・プロンプト {PV.CURRENT}）", flush=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    if a.reuse_candidates and os.path.exists(CAND_PATH):
        cands = joblib.load(CAND_PATH)
        print(f"候補を読み込んだ: {len(cands):,} 状態", flush=True)
    else:
        print("候補を集める", flush=True)
        items = list(enumerate(jobs))
        chunks = [items[i::a.workers * 3] for i in range(a.workers * 3)]
        cands = [c for part in _pool_map(_collect_chunk, chunks, a.workers) for c in part]
        skipped = sorted({jobs[c[0]][-1] for c in cands if c[1] < 0})
        cands = [c for c in cands if c[1] >= 0]
        print(f"  始めた時点で先行がすぐ前にいて走らせられなかった場面 {len(skipped)}: {skipped}", flush=True)
        joblib.dump(cands, CAND_PATH)
        print(f"  候補 {len(cands):,} 状態（{time.time() - t0:.0f}秒）", flush=True)

    # 範囲の外
    Xtr = train_features(a.workers)
    rows = [c[2] for c in cands]
    chunks = [rows[i::a.workers * 4] for i in range(a.workers * 4)]
    print(f"  候補の特徴量を作る", flush=True)
    Xc = np.vstack(_pool_map(_feat_chunk, chunks, a.workers))
    # 並びを戻す（i::n で分けたので）
    order = np.concatenate([np.arange(len(rows))[i::a.workers * 4] for i in range(a.workers * 4)])
    Xc_sorted = np.empty_like(Xc)
    Xc_sorted[order] = Xc
    Xc = Xc_sorted
    sc_ = StandardScaler().fit(Xtr)
    Ztr, Zc = sc_.transform(Xtr), sc_.transform(Xc)
    nn = NearestNeighbors(n_neighbors=2).fit(Ztr)
    dtr = nn.kneighbors(Ztr, n_neighbors=2)[0][:, 1]
    thr = float(np.percentile(dtr, 95))
    dc = nn.kneighbors(Zc, n_neighbors=1)[0][:, 0]
    out_mask = dc > thr
    df = pd.DataFrame({"ji": [c[0] for c in cands], "k": [c[1] for c in cands], "dist": dc, "out": out_mask})
    df["stratum"] = [stratum(r) for r in rows]
    df["file"] = [out_file(r) for r in rows]
    df["special"] = [special(r) for r in rows]
    df["section"] = [int(_num(r, "section")) for r in rows]
    df["dwell"] = [_num(r, "is_dwelling") >= 0.5 for r in rows]
    print(f"\n範囲の外のしきい値（学習データどうしの最近傍距離の95%点）: {thr:.2f}", flush=True)
    for (dw, sec), g in df.groupby(["dwell", "section"]):
        print(f"  {'停車中' if dw else '走行中'}・{('区間' if not dw else '駅') + str(sec)}: 候補 {len(g):6,} ・範囲の外 {g.out.mean():5.1%}", flush=True)
    ref = os.path.join(a.out_dir, "参考")
    os.makedirs(ref, exist_ok=True)
    tab = df[df.out].groupby(["file", "stratum"]).size().rename("範囲の外の候補").reset_index()
    tab.to_csv(os.path.join(ref, "区分の表.csv"), index=False, encoding="utf-8-sig")
    print("\n範囲の外の特別な局面:", df[df.out & (df.special != "")].special.value_counts().to_dict(), flush=True)
    if a.plan:
        print(tab.groupby("file")["範囲の外の候補"].agg(["count", "sum"]).to_string())
        return 0

    # 選ぶ
    pick = []                                 # (候補の番号, 区分, ファイル)
    taken = set()
    # 特別な局面の最低数（範囲の外を優先、足りなければ範囲の内も）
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
    # 00_試し評価: 特別な局面から少しずつ・区分から少しずつ
    trial = set()
    by_sp = defaultdict(list)
    for i, s, f in pick:
        by_sp[df.special[i] or s.split("|")[0] + "|" + s.split("|")[1]].append(i)
    keys = sorted(by_sp)
    while len(trial) < a.trial_states and any(by_sp[k] for k in keys):
        for k in keys:
            if by_sp[k] and len(trial) < a.trial_states:
                trial.add(by_sp[k].pop(0))
    plan = defaultdict(dict)                   # ji → {k: (区分, ファイル)}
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
