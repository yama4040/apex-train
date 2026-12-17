# -*- coding: utf-8 -*-
"""
v17（2026-11-01〜02・利用者の判断）の評価用CSV（設計メモ §10.74・§10.75）。

v17 の規則（rule_reward_ymulti・prompt_ymulti）:
  ①駅間停車の見込みの判定を「駅間で止められる」から「止められるか、信号（CBTC）に3秒を超えて抑えられる」に広げ、上限を
    「信号に抑えられない速度の上限」にした（stop_forecast_ymulti.risk）。帯の規則が当たる局面は運転モードを駅間停車防止だけにして示す
  ②団子運転の帯は先行の状態で続ける（先行が自列車の次駅を発車するまで。見込みが「抑えられない」に戻ったら上端を1秒に1km/h ずつ緩める。
    環境が1歩ごとに fc_band_* の列を書く。stop_forecast_ymulti.band_next）
  ③帯の中で先行の突発的な遅延（次駅で標準停車30秒を過ぎても止まっている）を観測したら、その時点で惰行し、追いついたら CBTC の信号に従って
    停止限界で止まってよい（v11 の這う規則の値。rule_reward_ymulti.observed_delay_case）

出力: 評価用csv_Yamagata_v17/（評価ランナーはファイル名の順に処理する。重要な順）
  01_帯と観測した遅延の新しい状態.csv   v17 の帯（見込みで抑えられる・先行の状態で続けている）と、帯の中で突発的な遅延を観測した局面・避けられない
                                        見込みの新しい状態（3ノッチの組）。環境が帯の状態（fc_band_*）を書いた行（学習データに無い局面なので最初に評価する）
  02_基準変更_v17.csv                   v16 の評価済みの行と学習データ置き場の行（v16 で基準が変わった行・v16 で評価し直した状態は除く）のうち、
                                        v17 で基準が変わった行（全行。元の run_id に "02__"）。A案（v10）の値・v13 の乖離に直し、v17 の形にして書く
  03_帯の矛盾したラベル_v16.csv         v16 の評価済みの行のうち、v17 の規則から大きく外れたラベル（label_checks_ymulti の矛盾。01 の行は除く。"03__"）。
                                        v16 は帯の規則が当たる局面でも運転モードを複数並べて示し、LLM が遅延回復の考え方で確定値を外していた
  参考/                                 状態の一覧（区分・v17 のルール報酬）・区分の表・シナリオの一覧

01 の候補の走らせ方（決まった方策はざっくり停止。DQN の再生は記録したときの停止のモード）
  シナリオ  slowfwd_experiment_ymulti の団子の98本（先行の団子 d30/45/60・先行65km/h の突発的な遅延 15〜30秒・後続の有無）と
            後続を考えた加速の25本（spacing_scenarios）
  走らせ方  greedy（v17 のルール貪欲）／greedy_old（帯を続けず突発的な遅延でも惰行しない v17 前のルール貪欲。帯の出入りの状態を集める）／
            std（標準運転）／coastearly（45km/h まで加速して惰行し、15km/h まで落ちたら25km/h まで力行）
  DQN の再生  直近の run（既定 20261031123205_split。24,700 サイクルで止まった）の直近10回のテストの全ケース
選び方  区分（規則の局面〔帯（見込み）・帯（続ける）の5つの局面・観測した遅延の4つの局面・避けられない〕× 区間 × 走らせ方の種類）ごとに
        √件数で配り、区分の中は学習データから遠い順・互いに離れた順に選ぶ（v16 と同じ）

**GPU は使わない**（CUDA_VISIBLE_DEVICES=""）。候補の控え（coverage_ymulti/candidates_v17.pkl）には走行の一覧も入れる。
**v17 は作業用の写し（v16_staging/）で作っている**（本体のモジュールは v15 のまま。設計メモ §10.72）。写しから動かす:
    cd /home/haru1/apex-train
    uv run python v16_staging/generate_eval_csv_v17_ymulti.py --plan              # 候補の数と配り方だけ（候補は控えに残る）
    uv run python v16_staging/generate_eval_csv_v17_ymulti.py --reuse-candidates  # 書き出す（--states01 状態の数・--workers 並列数）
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
import check_reward_sanity_ymulti as CK
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
import generate_eval_csv_v11_ymulti as V11
import slowfwd_experiment_ymulti as X
from generate_eval_csv_visited_ymulti import farthest_points

OUT_DIR = "評価用csv_Yamagata_v17"
V16_OUT = os.path.join("評価済ログ_Yamagata_v16", "llm_evaluated_dataset_ymulti.csv")
STOP_MODE = "rough"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261031123205_split")
C_, P_, B_ = COV.C_, COV.P_, COV.B_
FNAME01 = "01_帯と観測した遅延の新しい状態.csv"
FNAME02 = "02_基準変更_v17.csv"
FNAME03 = "03_帯の矛盾したラベル_v16.csv"
POLICIES = ("greedy", "greedy_old", "std", "coastearly")
COAST_EARLY_KMH = 45.0


def _f(r, k, default=0.0):
    return rf._f(r, k, default)


def _slim(raw):
    return {k: raw.get(k) for k in rf.RAW_COLS}


# =============================================================================
# シナリオと走らせ方
# =============================================================================
def build_scenarios():
    out = [(n, kw) for n, _g, kw in X.scenarios()]
    names = {n for n, _kw in out}
    out += [(n, kw) for n, _g, kw in X.spacing_scenarios() if n not in names]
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
        return X._std_dwell(env, st)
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


def greedy_old(env, st):
    """帯を続けず、突発的な遅延を観測しても惰行しない（v17 の帯を続ける前の）ルール貪欲。選ぶときだけ規則を差し替える
    （環境は帯の状態を書き続けるので、帯の出入りを繰り返す走りの状態が v17 の列つきで集まる）。"""
    import stop_forecast_ymulti as SF
    hb, ob = SF.has_band, RR.observed_delay_case
    SF.has_band = lambda raw: False
    RR.observed_delay_case = lambda raw: None
    try:
        return CK.rule_greedy(env, st)
    finally:
        SF.has_band, RR.observed_delay_case = hb, ob


_POL = {}


def policy(post):
    if post not in _POL:
        _POL[post] = {"greedy": CK.rule_greedy, "greedy_old": greedy_old, "std": X.standard, "coastearly": coastearly}[post]
    return _POL[post]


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
        a = V8.safe(env, a) if post in ("greedy", "greedy_old") else X.safe_action(env, st, a)
        _o, _r, done = env.step(a)
        if done:
            break


# =============================================================================
# 候補の条件・区分
# =============================================================================
_OBS_KIND = (("以下（このままでは駅間で止まる", "観測・5km/h以下で力行"), ("惰行に移った直後", "観測・惰行に移った直後"),
             ("力行している途中", "観測・力行の途中"), ("加速をやめて惰行", "観測・惰行"))
_BAND_KIND = (("制動で落とす", "制動で落とす"), ("上端以上", "上端以上"), ("下端より遅い", "下端より遅い"),
              ("加速している途中", "加速の途中"), ("惰行している途中", "惰行の途中"))


def rule_kind(r):
    """v17 の駅間停車の見込みの規則の局面（当たらなければ None）。"""
    fc = RR.forecast_case(r)
    if fc is None:
        return None
    n = fc[0]
    if RR.observed_delay_case(r) is not None:
        return next((lab for key, lab in _OBS_KIND if key in n), "観測・そのほか")
    if "どの速度でも止められる" in n:
        return "避けられない・" + ("力行して近づく" if "力行する" in n else "惰行で近づく")
    head = "帯（続ける）・" if "帯を続けている" in n else "帯（見込み）・"
    return head + next((lab for key, lab in _BAND_KIND if key in n), "そのほか")


def stratum(r, src):
    return f"{rule_kind(r)}|区間{int(_f(r, 'section'))}|{'DQN' if src == 'DQN' else '決まった方策'}"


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
        out.append((b, _slim(raw), float(RR.evaluate(dict(raw)))))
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
            if r is not None and rule_kind(r) is not None:
                cands.append((ji, k, _slim(r), src))
        try:
            walk(env, job, scen, on_state)
        except Exception as e:              # 1本の走行の失敗で全体を止めない
            print(f"  走行の失敗 {job_tag(job)}: {e}", flush=True)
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
# 02: v17 で基準が変わった行・03: v16 の帯の矛盾したラベル
# =============================================================================
def _read_eval(path):
    d = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
    return d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)].reset_index(drop=True)


def _changed_file(args):
    """1ファイルの (v16 で基準が変わったか, v17 で基準が変わった理由) を行ごとに返す（並列）。"""
    path, is_v16 = args
    d = _read_eval(path)
    if d.empty:
        return path, [], []
    p17 = {k: v.fillna(False) for k, v in PV.changed_in_v17_parts(d).items()}
    hit17 = [next((n for n in p17 if p17[n].iloc[i]), None) for i in range(len(d))]
    if is_v16:
        return path, [False] * len(d), hit17
    p16 = PV.changed_in_v16(d).fillna(False).tolist()
    return path, p16, hit17


def changed_rows(workers):
    from concurrent.futures import ProcessPoolExecutor
    from refresh_train_data_ymulti import state_key
    import label_checks_ymulti as LC
    files = [(V16_OUT, True)] + [(p, False) for p in sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")))]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = {p: (a, b) for p, a, b in ex.map(_changed_file, files)}
    d16 = _read_eval(V16_OUT)
    keys16 = {state_key(r) for r in d16.to_dict("records")}
    rows01, seen, stat = [], set(), defaultdict(int)
    for path, is_v16 in files:
        d = d16 if is_v16 else _read_eval(path)
        p16, hit17 = res[path]
        for i, r in enumerate(d.to_dict("records")):
            k = state_key(r)
            if k in seen or (not is_v16 and k in keys16):
                continue                       # v16 で評価し直した状態は v16 の行で見る
            if p16 and p16[i]:
                continue                       # v16 で基準が変わった行（v16 で評価し直した。学習から外れる）
            if hit17[i] is None:
                continue
            seen.add(k)
            q = r if is_v16 else (PV.v10_row(r) or r)
            q = PV.v17_row(dict(q))             # v13 の乖離に直し、v17 の形（見込みの列）にして書く
            q["cov_stratum"] = f"R|v17 基準変更・{hit17[i]}|{'v16 の評価' if is_v16 else os.path.basename(path)}"
            rows01.append(q)
            stat[(hit17[i], "v16 の評価" if is_v16 else "学習データ")] += 1
    # 03: v16 の評価済みの行のうち、v17 の規則から大きく外れたラベル（01 の行は除く）
    parts = LC.contradiction_parts(d16.copy())
    rows03 = []
    for i, r in enumerate(d16.to_dict("records")):
        k = state_key(r)
        if k in seen:
            continue
        why = [n for n, m in parts.items() if bool(m.iloc[i])]
        if not why:
            continue
        seen.add(k)
        q = PV.v17_row(dict(r))
        q["cov_stratum"] = f"C|v16 の矛盾したラベル・{why[0]}|v16 の評価"
        rows03.append(q)
        stat[(why[0], "03 矛盾")] += 1
    return rows01, rows03, stat


# =============================================================================
def rows_from(job, k, trial, s):
    rows = []
    for b, raw, ru in trial:
        r = dict(raw)
        r["run_id"] = f"v17_01__{job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = s
        r["_rule"] = ru
        rows.append(r)
    return rows


def reference_table(rows):
    out = []
    for r in rows:
        q = dict(r)
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": q.get("current_notch"),
                    "モード": rf.decide_mode(dict(q)), "v17のルール報酬": round(RR.evaluate(dict(q)), 3),
                    "規則の局面": rule_kind(dict(q)) or "", "速度": round(_f(q, "current_speed"), 2), "v_std": round(_f(q, "v_std"), 2),
                    "帯": q.get("fc_band_on"), "帯の下端": q.get("fc_band_low"), "帯の上端": q.get("fc_band_top"),
                    "信号に抑えられない速度の上限": q.get("fc_cap_max"), "延びたら止められる秒": q.get("fc_stop_max"),
                    "延びたら抑えられる秒": q.get("fc_held_max"), "先行の停車経過[s]": q.get("forward_dwell_elapsed"),
                    "先行の発車まで（所定）": q.get("fc_dep_nom"), "乖離[s]": q.get("headway_deviation"),
                    "駅まで[m]": round(_f(q, "dist_to_next_station"), 1), "区間": int(_f(q, "section"))})
    return pd.DataFrame(out)


def order_states(states):
    if len(states) <= 2:
        return states
    X0 = StandardScaler().fit_transform(rf.build_state_matrix(pd.DataFrame([s[0] for s in states]))[0])
    sel = farthest_points(X0, len(X0), np.linalg.norm(X0 - X0.mean(axis=0), axis=1))
    chosen = set(sel)
    return [states[i] for i in sel] + [states[i] for i in range(len(states)) if i not in chosen]


def main():
    ap = argparse.ArgumentParser(description="v17（帯を先行の状態で続ける・帯の中で突発的な遅延を観測したら惰行）の評価用CSVを作る")
    ap.add_argument("--states01", type=int, default=200, help="01 新しい状態の数（1状態あたり3行まで）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-last", type=int, default=10)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    cand_path = os.path.join("coverage_ymulti", "candidates_v17.pkl")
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

    t0 = time.time()
    rows02, rows03, stat = changed_rows(a.workers)
    print(f"02 基準変更 {len(rows02)} 行・03 v16 の矛盾したラベル {len(rows03)} 行（{time.time() - t0:.0f} 秒）", flush=True)
    for (why, src), n in sorted(stat.items(), key=lambda x: -x[1]):
        print(f"   {src:10s} {why}: {n}")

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
                       for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))] + [_read_eval(V16_OUT)], ignore_index=True)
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
    Xs = sc.transform(X0)
    d_train = NearestNeighbors(n_neighbors=1).fit(sc.transform(Xt)).kneighbors(Xs)[0][:, 0]
    counts = cd["_stratum"].value_counts()
    q = V8.alloc_sqrt(counts, a.states01, floor=1)
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = np.where(cd["_stratum"].values == s)[0]
        sel = farthest_points(Xs[sub], int(qq), d_train[sub])
        picks += [(int(sub[j]), s, rank) for rank, j in enumerate(sel)]
    tab = pd.DataFrame({"候補": counts, "選ぶ": q}).fillna(0).astype(int).sort_values("選ぶ", ascending=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    src = np.array(["DQN" if jobs[j][0] == "dqn" else jobs[j][2] for j in cd["_job"]])
    print(f"\n[01] {FNAME01}: 候補 {len(cd):,} 状態（特徴量が同じものをまとめたあと）")
    print(pd.crosstab(cd["_stratum"], src).to_string())
    print(tab.to_string())
    print(f"  区分 {len(tab)} 個・選ぶ状態 {int(tab['選ぶ'].sum())}")
    if a.plan:
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    for fn, num, rows in ((FNAME02, 2, rows02), (FNAME03, 3, rows03)):
        if not rows:
            continue
        rows = V11.renumber(V11.order_spread(rows), num)
        V8.write_rows(a.out_dir, fn, rows)
        reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{fn}"), index=False, encoding="utf-8-sig")
        print(f"[{num:02d}] {fn}: {len(rows)} 行", flush=True)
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
        print(f"[01] 作り直せなかった状態 {miss}・選んだ状態と位置が食い違った状態 {moved}（どちらも書かない）")
    states = order_states(states)
    rows = [r for _s0, rs in states for r in rs]
    print(f"[01] {len(states)} 状態・{len(rows):,} 行", flush=True)
    V8.write_rows(a.out_dir, FNAME01, rows)
    reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FNAME01}"), index=False, encoding="utf-8-sig")
    tab.to_csv(os.path.join(a.out_dir, "参考", f"区分の表_{FNAME01}"), encoding="utf-8-sig")
    pd.DataFrame([{"シナリオ": n, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in kw.items()}}
                  for n, kw in build_scenarios()]).to_csv(os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False,
                                                          encoding="utf-8-sig")


if __name__ == "__main__":
    main()
