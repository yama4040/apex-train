# -*- coding: utf-8 -*-
"""
v15（2026-10-29・利用者の判断）の評価用CSV（設計メモ §10.65）。

v15 の規則: 間隔調整で前が詰まっている（乖離が負）とき、駅を出たあとは目安の速度（40km/h 程度。駅間に停車しない程度）まで加速してから
惰行で間隔を調整し、惰行で駅に届かないまま下限（30km/h 程度）まで落ちたら力行し直す。先行が次駅に着いて所定の停車時間を過ぎても
止まっていれば、その時点で惰行する（5km/h 以下に落ちたら這う速度まで力行）。値は目安で、先行・後続の状況に応じて LLM が調整してよい
（rule_reward_ymulti.spacing_front_case）。v14 までの LLM は、駅を出た直後の力行も「前詰まりなのに加速」と平均0.25 で付けていた
（ルール報酬は0.90。10/29 の報酬NN の健全性チェックの不合格⑤⑥の原因）。

出力: 評価用csv_Yamagata_v15/（評価ランナーはファイル名の順に処理する）
  01_基準変更_v15.csv     学習データのうち v15 で基準が変わった行（prompt_versions_ymulti.changed_in_v15_parts）と、v15 の規則から大きく
                          外れたラベル（label_checks_ymulti の「前詰まりで目安の速度に届く前の力行が低い（v15）」）。元の run_id に "01__" を付ける
                          （同じ状態の古いラベルと置き換わる）。A案（v10）の値と v13 の乖離に直して書く
  02_前詰まりの加速.csv    v15 の局面（spacing_front_case）に当たる走行中の状態。3ノッチの組
  参考/                   状態の一覧（区分・v15 のルール報酬・報酬NN）・区分の表・シナリオの一覧

02 の候補の走らせ方（決まった方策はざっくり停止。DQN の再生は記録したときの停止のモード）
  シナリオ  先行65km/h（白兎・蚕桑30秒）× 出発間隔90・120秒 × 後続の遅れ60・120・240・360秒、先行の団子（50→40km/h・出発間隔90秒）×
            後続の遅れ60・120・240秒、先行が蚕桑に120・180秒止まる × 後続の遅れ120・240秒（前詰まりで先行が所定の停車時間を過ぎる局面）
  走らせ方  ideal（目安どおり: 40km/h まで加速して惰行・30km/h で再力行。check_reward_sanity_ymulti.spacing_front_ideal）／
            noaccel（前詰まりなので加速しない: 5〜15km/h で這う＝v14 までの LLM の読み方）／std（標準運転）／greedy（v15 のルール貪欲）／
            coastearly（45km/h まで加速して惰行し、15km/h まで落ちたら25km/h まで力行）
  DQN の再生  20261028120056_split（10/29 に止めた run）の直近10回のテストの全42ケース
選び方  区分（区間 × フェーズ × 先行の状況〔未着・停車中（所定内）・発車済み・所定の停車時間を過ぎて停車中〕× 目安の速度との関係
        〔下限より遅い・範囲・上限以上〕× 走らせ方の種類）ごとに √件数で配り、区分の中は学習データから遠い順・互いに離れた順に選ぶ（v14 と同じ）

**GPU は使わない**（CUDA_VISIBLE_DEVICES=""）。候補の控えには走行の一覧も入れる（generate_eval_csv_v14b_ymulti と同じ）。

使い方:
    uv run python generate_eval_csv_v15_ymulti.py --plan              # 候補の数と配り方だけ（候補は coverage_ymulti/candidates_v15.pkl に控える）
    uv run python generate_eval_csv_v15_ymulti.py --reuse-candidates  # 書き出す（--states02 状態の数・--workers 並列数）
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""              # GPU は使わない（10/29）
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import io
import re
import json
import glob
import math
import time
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
import prompt_versions_ymulti as PV
import label_checks_ymulti as LCK
import check_reward_sanity_ymulti as CK
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
import generate_eval_csv_v11_ymulti as V11
from generate_eval_csv_visited_ymulti import farthest_points

OUT_DIR = "評価用csv_Yamagata_v15"
STOP_MODE = "rough"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261028120056_split")
C_, P_, B_ = COV.C_, COV.P_, COV.B_
CHECKS = ("前詰まりで目安の速度に届く前の力行が低い（v15）",)
FNAME01 = "01_基準変更_v15.csv"
FNAME02 = "02_前詰まりの加速.csv"
POLICIES = ("ideal", "noaccel", "std", "greedy", "coastearly")
COAST_EARLY_KMH = 45.0

_NNP = None


def nn_predictor():
    """報酬NN（今の本番のモデル。参考の列だけに使う）。ワーカーごとに1回だけ CPU で読む。"""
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
    return {k: raw.get(k) for k in rf.RAW_COLS}


# =============================================================================
# シナリオと走らせ方
# =============================================================================
def build_scenarios():
    out = []
    for hw in (90.0, 120.0):
        for bd in (60, 120, 240, 360):
            out.append((f"fwd65_hw{int(hw)}_bwd{bd}", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": hw,
                                                        "backward_delay": float(bd)}))
    for bd in (60, 120, 240):
        out.append((f"slow50to40_hw90_bwd{bd}", {"f_train_csv": CFG.f_train_slow_csv(50, 40), "headway": 90.0,
                                                  "backward_delay": float(bd), "forward_dwell": {1: 30.0, 2: 30.0}}))
    for c in (120, 180):
        for bd in (120, 240):
            out.append((f"fwd65_c{c}_hw120_bwd{bd}", {"f_train_csv": CFG.f_train_csv(65, 30, c), "headway": 120.0,
                                                      "backward_delay": float(bd)}))
    return out


def dqn_cycles(run, last):
    cyc = sorted(int(re.match(r"(\d+)_summary", os.path.basename(p)).group(1))
                 for p in glob.glob(os.path.join(run, "*_summary.json")))
    return [c for c in cyc if c > 0][-last:]


def build_jobs(dqn_run, last):
    jobs = [("pol", name, post) for name, _kw in build_scenarios() for post in POLICIES]
    if dqn_run:
        run = os.path.basename(os.path.normpath(dqn_run))
        for cyc in dqn_cycles(dqn_run, last):
            for p in sorted(glob.glob(os.path.join(dqn_run, f"{cyc}_*_meta.json"))):
                meta = json.load(open(p, encoding="utf-8"))
                jobs.append(("dqn", run, int(cyc), int(meta["case"])))
    return jobs


def job_tag(job):
    return f"{job[1]}__c{job[2]}__ci{job[3]}" if job[0] == "dqn" else f"{job[1]}__{job[2]}"


def job_mode(job):
    if job[0] == "dqn":
        cfg = os.path.join("data_ymulti", job[1], "run_config.json")
        return json.load(open(cfg, encoding="utf-8")).get("stop_mode", "precise") if os.path.exists(cfg) else "precise"
    return STOP_MODE


def _make_env(mode):
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=mode, long_dwell_obs=True)


def coastearly(env, st):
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


def policy(post):
    return {"ideal": CK.spacing_front_ideal, "noaccel": CK.spacing_no_accel, "std": CK.follow(),
            "greedy": CK.rule_greedy, "coastearly": coastearly}[post]


def walk(env, job, scen, on_state, max_steps=6000):
    """job を走らせ、走行中の各歩の手前で on_state(k) を呼ぶ（on_state は状態を変えない）。"""
    if job[0] == "dqn":
        _, run, cyc, ci = job
        meta = json.load(open(os.path.join("data_ymulti", run, f"{cyc}_{ci}_meta.json"), encoding="utf-8"))
        log = pd.read_csv(os.path.join("data_ymulti", run, f"{cyc}_{ci}.csv"), low_memory=False, usecols=["current_notch"])
        env.reset(**meta["kw"])
        for k, nt in enumerate(log["current_notch"]):
            if not env.is_dwelling:
                on_state(k)
            _o, _r, done = env.step(COV.NOTCH[nt])
            if done:
                break
        return
    _, name, post = job
    env.reset(**scen[name])
    st, pol = {"braking": False}, policy(post)
    for k in range(max_steps):
        if not env.is_dwelling:
            on_state(k)
        a = pol(env, st)
        a = CK.apply_forbid(env, st, a) if post in ("std", "ideal", "noaccel") else V8.safe(env, a)
        _o, _r, done = env.step(a)
        if done:
            break


# =============================================================================
# 候補の条件・区分
# =============================================================================
def fwd_status(r):
    if RR.forward_overstaying(r):
        return "所定の停車時間を過ぎて停車中"
    if _s(r, "forward_departed_next") == "発車済み":
        return "次駅を発車済み"
    if _f(r, "forward_dwell_elapsed") > 0.0:
        return "停車中（所定内）"
    return "未着"


def stratum(r, src):
    sec = int(_f(r, "section"))
    ph = "駅出発直後" if _s(r, "phase").startswith("駅出発直後") else "巡航"
    fs = fwd_status(r)
    if fs == "所定の停車時間を過ぎて停車中":
        band = "這う局面"
    else:
        low, top = RR.spacing_front_band(r)
        v = _f(r, "current_speed")
        band = "下限より遅い" if v < low else ("上限以上" if v >= top else "範囲")
    return f"区間{sec}|{ph}|{fs}|{band}|{'DQN' if src == 'DQN' else '決まった方策'}"


def probe(env):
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


def _collect_chunk(items):
    scen = dict(build_scenarios())
    envs, cands = {}, []
    for ji, job in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]
        src = "DQN" if job[0] == "dqn" else job[2]

        def on_state(k, ji=ji, env=env, src=src):
            r = env.last_raw_state
            if r is not None and RR.spacing_front_case(r) is not None:
                cands.append((ji, k, _slim(r), src))
        walk(env, job, scen, on_state)
    return cands


def _variants_chunk(items):
    scen = dict(build_scenarios())
    envs, out = {}, []
    for ji, job, ks in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]

        def on_state(k, ks=ks, env=env, ji=ji):
            if k in ks:
                out.append((ji, k, probe(env), float(env.last_raw_state.get("position") or 0.0)))
        walk(env, job, scen, on_state)
    return out


def _pool_map(fn, items, workers, parts):
    from concurrent.futures import ProcessPoolExecutor
    chunks = [c for c in (items[i::parts] for i in range(parts)) if c]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(fn, chunks)


# =============================================================================
# 01: 学習データのうち v15 で基準が変わった行・v15 の規則から大きく外れたラベル
# =============================================================================
def changed_rows():
    from refresh_train_data_ymulti import state_key
    rows, seen = [], set()
    for p in sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))):
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)].reset_index(drop=True)
        if d.empty:
            continue
        parts = {k: v.fillna(False) for k, v in PV.changed_in_v15_parts(d).items()}
        cp = LCK.contradiction_parts(d)
        bad = pd.Series(False, index=d.index)
        for c in CHECKS:
            bad |= cp.get(c, pd.Series(False, index=d.index)).fillna(False)
        names = list(parts)
        for i, (r, b) in enumerate(zip(d.to_dict("records"), bad)):
            hit = [n for n in names if parts[n].iloc[i]]
            if not (hit or b):
                continue
            k = state_key(r)
            if k in seen:
                continue
            seen.add(k)
            q = PV.v10_row(r)
            q = dict(PV.v13_row(dict(q if q is not None else r)))     # A案（v10）の値と v13 の乖離に直して書く
            why = ("v15 基準変更・" + hit[0].split("（")[0] + "（" + hit[0].split("（")[1]) if hit else "v15 規則から外れたラベル"
            q["cov_stratum"] = f"R|{why}|{os.path.basename(p)}"
            rows.append(q)
    return rows


# =============================================================================
def rows_from(job, k, trial, s):
    rows = []
    for b, raw, nn, ru in trial:
        r = dict(raw)
        r["run_id"] = f"v15_02__{job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = s
        r["_nn"], r["_rule"] = nn, ru
        rows.append(r)
    return rows


def reference_table(rows):
    out = []
    for r in rows:
        sf = RR.spacing_front_case(r)
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": r.get("current_notch"),
                    "モード": rf.decide_mode(r), "v15のルール報酬": round(RR.evaluate(r), 3),
                    "報酬NN（今の本番）": round(r["_nn"], 3) if "_nn" in r else "",
                    "前詰まりの局面": sf[0] if sf else "", "速度": round(_f(r, "current_speed"), 2), "v_std": round(_f(r, "v_std"), 2),
                    "目安の速度": ("{:g}〜{:g}".format(*RR.spacing_front_band(r)) if sf and not RR.forward_overstaying(r) else ""),
                    "先行": fwd_status(r) if _f(r, "is_dwelling") < 0.5 else "", "乖離[s]": r.get("headway_deviation"),
                    "後続の遅延[s]": r.get("backward_train_delay"), "惰行で届く": r.get("coast_reachable"),
                    "駅まで[m]": round(_f(r, "dist_to_next_station"), 1), "区間": int(_f(r, "section"))})
    return pd.DataFrame(out)


def order_states(states):
    if len(states) <= 2:
        return states
    X = StandardScaler().fit_transform(rf.build_state_matrix(pd.DataFrame([s[0] for s in states]))[0])
    sel = farthest_points(X, len(X), np.linalg.norm(X - X.mean(axis=0), axis=1))
    chosen = set(sel)
    return [states[i] for i in sel] + [states[i] for i in range(len(states)) if i not in chosen]


def main():
    ap = argparse.ArgumentParser(description="v15（間隔調整で前が詰まっているときの加速の目安）の評価用CSVを作る")
    ap.add_argument("--states02", type=int, default=110, help="02 前詰まりの加速 の状態の数（1状態あたり3行まで）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-last", type=int, default=10)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    cand_path = os.path.join("coverage_ymulti", "candidates_v15.pkl")
    saved = joblib.load(cand_path) if a.reuse_candidates and os.path.exists(cand_path) else None
    if isinstance(saved, dict) and "jobs" in saved:
        jobs, cands = saved["jobs"], saved["cands"]
        print(f"前回集めた候補を使います: {len(cands):,} 状態（{saved.get('made', '')} に集めたもの）")
    else:
        jobs, cands = build_jobs(a.dqn_run, a.dqn_last), None
    dq = sorted({j[2] for j in jobs if j[0] == "dqn"})
    print(f"停止のモード（決まった方策）: {STOP_MODE} / シナリオ {len(build_scenarios())} 本 / 走らせる走行 {len(jobs)} 本"
          f"（決まった方策 {sum(j[0] == 'pol' for j in jobs)}・DQN の再生 {sum(j[0] == 'dqn' for j in jobs)}"
          f"〔{os.path.basename(a.dqn_run)} の {dq}〕） / 並列 {a.workers}（GPU は使わない）", flush=True)

    rows_01 = changed_rows()
    by01 = pd.Series([str(r["cov_stratum"]).split("|")[1] for r in rows_01]).value_counts().to_dict() if rows_01 else {}
    print(f"01 基準変更・規則から外れたラベル: {len(rows_01)} 行 {by01}", flush=True)

    if cands is None:
        cands, n, parts = [], 0, a.workers * 3
        for part in _pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 6 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態", flush=True)
        os.makedirs(os.path.dirname(cand_path), exist_ok=True)
        joblib.dump({"jobs": jobs, "cands": cands, "made": time.strftime("%Y-%m-%d %H:%M")}, cand_path)
    if not cands:
        print("候補がありませんでした")
        return
    train = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
                       for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))], ignore_index=True)
    Xt = rf.build_state_matrix(train)[0]
    cd = pd.DataFrame([c[2] for c in cands])
    cd["_job"] = [c[0] for c in cands]
    cd["_k"] = [c[1] for c in cands]
    cd["_src"] = [c[3] for c in cands]
    cd["_stratum"] = [stratum(c[2], c[3]) for c in cands]
    cd = cd.drop_duplicates(["_job", "_k"]).reset_index(drop=True)
    X0 = rf.build_state_matrix(cd)[0]
    _u, first = np.unique(np.round(X0, 5), axis=0, return_index=True)
    keep = np.sort(first)
    cd, X0 = cd.iloc[keep].reset_index(drop=True), X0[keep]
    sc = StandardScaler().fit(np.vstack([Xt, X0]))
    X = sc.transform(X0)
    d_train = NearestNeighbors(n_neighbors=1).fit(sc.transform(Xt)).kneighbors(X)[0][:, 0]
    counts = cd["_stratum"].value_counts()
    q = V8.alloc_sqrt(counts, a.states02, floor=1)
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = np.where(cd["_stratum"].values == s)[0]
        sel = farthest_points(X[sub], int(qq), d_train[sub])
        picks += [(int(sub[j]), s, rank) for rank, j in enumerate(sel)]
    tab = pd.DataFrame({"候補": counts, "選ぶ": q}).fillna(0).astype(int).sort_values("選ぶ", ascending=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    src = np.array(["DQN" if jobs[j][0] == "dqn" else jobs[j][2] for j in cd["_job"]])
    print(f"\n[02] {FNAME02}: 候補 {len(cd):,} 状態（特徴量が同じものをまとめたあと）")
    print(pd.crosstab(cd["_stratum"], src).to_string())
    print(tab.to_string())
    print(f"  区分 {len(tab)} 個・選ぶ状態 {int(tab['選ぶ'].sum())}")
    if a.plan:
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    if rows_01:
        rows_01 = V11.renumber(V11.order_spread(rows_01), 1)
        V8.write_rows(a.out_dir, FNAME01, rows_01)
        ref01 = reference_table(rows_01)
        ref01.to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FNAME01}"), index=False, encoding="utf-8-sig")
    wantk = defaultdict(dict)
    for i, s, _rank in picks:
        wantk[int(cd.at[i, "_job"])][int(cd.at[i, "_k"])] = (i, s)
    items = [(ji, jobs[ji], set(ks)) for ji, ks in sorted(wantk.items())]
    got = {}
    for part in _pool_map(_variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
        for ji, k, trial, pos in part:
            got[(ji, k)] = (trial, pos)
    states, miss, moved = [], 0, 0
    for ji, ks in wantk.items():
        for k, (i, s) in ks.items():
            trial, pos = got.get((ji, k), (None, None))
            if not trial:
                miss += 1
                continue
            if abs(pos - float(cd.at[i, "position"])) > 1e-6:
                moved += 1
                continue
            states.append((cd.iloc[i].to_dict(), rows_from(jobs[ji], k, trial, s)))
    if miss or moved:
        print(f"[02] 作り直せなかった状態 {miss}・選んだ状態と位置が食い違った状態 {moved}（どちらも書かない）")
    states = order_states(states)
    rows = [r for _s0, rs in states for r in rs]
    print(f"[02] {len(states)} 状態・{len(rows):,} 行", flush=True)
    V8.write_rows(a.out_dir, FNAME02, rows)
    reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FNAME02}"), index=False, encoding="utf-8-sig")
    tab.to_csv(os.path.join(a.out_dir, "参考", f"区分の表_{FNAME02}"), encoding="utf-8-sig")
    pd.DataFrame([{"シナリオ": n, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in kw.items()}}
                  for n, kw in build_scenarios()]).to_csv(os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False,
                                                          encoding="utf-8-sig")
    print(f"合計 {len(rows_01) + len(rows):,} 行 → {a.out_dir}/")


if __name__ == "__main__":
    main()
