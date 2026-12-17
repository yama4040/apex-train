# -*- coding: utf-8 -*-
"""
v16（2026-10-30・利用者の判断）の評価用CSV（設計メモ §10.68〜§10.72）。

v16 の規則（rule_reward_ymulti・prompt_ymulti）:
  ①駅間停車の見込み（stop_forecast_ymulti）: 先行が次駅を塞いでいて、停車が突発的な遅延の上限（30秒）まで延びたら標準運転では駅間で止められる
    見込みのとき（駅間停車防止モード）は、団子運転の帯（50km/h 程度まで加速・30km/h 程度で力行し直す）の上端を「止められない速度の上限」で抑える
    （上限を超えていて惰行で落とせなければ制動）。どの速度でも止められるなら惰行で停止限界へ近づき、止まってしまうなら20km/h 程度まで力行（確定値）。
    現示回避速度は見込みの上限に置き換えた（forecast_case）
  ②先行の発車後、後続がいて乖離が −45〜0秒・駅まで600m 以内の巡航は間隔調整モードで、30〜40km/h 出ていれば加速しなくてよい（確定値・力行0.4。
    approach_case）。乖離が −45秒以下は v15 の前詰まりの目安。どちらも v13 の再加速より優先する

出力: 評価用csv_Yamagata_v16/（評価ランナーはファイル名の順に処理する。重要な順）
  01_基準変更_駅接近と再加速.csv      学習データのうち v16 で基準が変わった行の、駅接近の目安・v13 の再加速を譲った局面・避けられない見込み（全行）
  02_見込みと駅接近の新しい状態.csv   v16 の確定値の規則（①②）に当たる新しい状態。3ノッチの組
  03_基準変更_団子運転の帯.csv        学習データのうち v16 で基準が変わった行の、団子運転の帯（互いに離れた順。途中で止めてよい）
  04_基準変更_モードの判定とそのほか.csv  同じく、駅間停車防止モードの判定が変わった行・止められない速度の上限への置き換えで値が動いた行
  01・03・04 は元の run_id に番号を付ける（同じ状態の古いラベルと置き換わる）。A案（v10）の値・v13 の乖離に直し、v16 の形（fc_* の列・見込みの上限）にして書く
  参考/                               状態の一覧（区分・v16 のルール報酬）・区分の表・シナリオの一覧

02 の候補の走らせ方（決まった方策はざっくり停止。DQN の再生は記録したときの停止のモード）
  シナリオ  slowfwd_experiment_ymulti の団子の98本（先行の団子 d30/45/60・先行65km/h の突発的な遅延 15〜30秒・指令・後続の有無）と
            後続を考えた加速の25本（spacing_scenarios）
  走らせ方  hybrid（v16 の理想: 利用者の帯を最大60秒の見込みの上限で抑える）／approach（v16 の理想＋駅接近の目安）／std（標準運転）／
            greedy（v16 のルール貪欲）／coastearly（45km/h まで加速して惰行し、15km/h まで落ちたら25km/h まで力行）
  DQN の再生  学習中の run（既定 20261029235641_split）の直近10回のテストの全ケース
選び方  区分（規則の局面〔帯の下端より遅い・加速の途中・惰行の途中・上端以上・制動で落とす・避けられない・駅接近の3つ〕× 区間 × 走らせ方の種類）ごとに
        √件数で配り、区分の中は学習データから遠い順・互いに離れた順に選ぶ（v15 と同じ）

**GPU は使わない**（CUDA_VISIBLE_DEVICES=""）。候補の控えには走行の一覧も入れる（学習中の run はテストが増え続けるため）。
**v16 は作業用の写し（v16_staging/）で作っている**（学習中の DQN が本体のモジュールを読み直すため。設計メモ §10.72）。写しから動かす:
    cd /home/haru1/apex-train
    uv run python v16_staging/generate_eval_csv_v16_ymulti.py --plan              # 候補の数と配り方だけ（候補は coverage_ymulti/candidates_v16.pkl に控える）
    uv run python v16_staging/generate_eval_csv_v16_ymulti.py --reuse-candidates  # 書き出す（--states02 状態の数・--workers 並列数）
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

OUT_DIR = "評価用csv_Yamagata_v16"
STOP_MODE = "rough"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261029235641_split")
C_, P_, B_ = COV.C_, COV.P_, COV.B_
FNAME01 = "01_基準変更_駅接近と再加速.csv"
FNAME02 = "02_見込みと駅接近の新しい状態.csv"
FNAME03 = "03_基準変更_団子運転の帯.csv"
FNAME04 = "04_基準変更_モードの判定とそのほか.csv"
POLICIES = ("hybrid", "approach", "std", "greedy", "coastearly")
COAST_EARLY_KMH = 45.0
# changed_in_v16_parts の理由 → 書き出すファイル
FILE_OF_REASON = {"先行の発車後の駅接近の目安": FNAME01, "v13 の再加速を後続を考えた規則に譲った": FNAME01,
                  "駅間停車の見込み（避けられない）": FNAME01, "駅間停車の見込み（団子運転の帯）": FNAME03,
                  "駅間停車防止モードの判定（見込み）": FNAME04, "そのほか（止められない速度の上限への置き換えなど）": FNAME04}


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


_POL = {}


def policy(post):
    if post not in _POL:
        _POL[post] = {"hybrid": X.hybrid_policy("最大"), "approach": X.adopted_with_approach_coast(0.0, CFG.APPROACH_M),
                      "std": X.standard, "greedy": CK.rule_greedy, "coastearly": coastearly}[post]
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
        a = V8.safe(env, a) if post == "greedy" else X.safe_action(env, st, a)
        _o, _r, done = env.step(a)
        if done:
            break


# =============================================================================
# 候補の条件・区分
# =============================================================================
def rule_kind(r):
    """v16 の確定値の規則の局面（当たらなければ None）。"""
    fc = RR.forecast_case(r)
    if fc is not None:
        n = fc[0]
        if "どの速度でも止められる" in n:
            return "避けられない・" + ("力行して近づく" if "力行する" in n else "惰行で近づく")
        for key, lab in (("制動で落とす", "帯・制動で落とす"), ("上端以上", "帯・上端以上"), ("下端より遅い", "帯・下端より遅い"),
                         ("加速している途中", "帯・加速の途中"), ("惰行している途中", "帯・惰行の途中")):
            if key in n:
                return lab
        return "帯・そのほか"
    ap = RR.approach_case(r)
    if ap is not None:
        v = _f(r, "current_speed")
        return ("駅接近・30km/h 未満" if v < CFG.APPROACH_LOW_KMH else
                ("駅接近・30〜40km/h" if v <= CFG.APPROACH_TOP_KMH else "駅接近・40km/h 超"))
    return None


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
# 01・03・04: 学習データのうち v16 で基準が変わった行
# =============================================================================
def changed_rows():
    from refresh_train_data_ymulti import state_key
    by_file, seen = defaultdict(list), set()
    for p in sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))):
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)].reset_index(drop=True)
        if d.empty:
            continue
        parts = {k: v.fillna(False) for k, v in PV.changed_in_v16_parts(d).items()}
        names = list(parts)
        for i, r in enumerate(d.to_dict("records")):
            hit = [n for n in names if parts[n].iloc[i]]
            if not hit:
                continue
            k = state_key(r)
            if k in seen:
                continue
            seen.add(k)
            q = PV.v10_row(r)
            q = PV.v16_row(dict(q if q is not None else r))    # A案（v10）の値・v13 の乖離に直し、v16 の形にして書く
            q["cov_stratum"] = f"R|v16 基準変更・{hit[0]}|{os.path.basename(p)}"
            by_file[FILE_OF_REASON[hit[0]]].append(q)
    return by_file


# =============================================================================
def rows_from(job, k, trial, s):
    rows = []
    for b, raw, ru in trial:
        r = dict(raw)
        r["run_id"] = f"v16_02__{job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = s
        r["_rule"] = ru
        rows.append(r)
    return rows


def reference_table(rows):
    out = []
    for r in rows:
        q = dict(r)
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": r.get("current_notch"),
                    "モード": rf.decide_mode(q), "v16のルール報酬": round(RR.evaluate(dict(q)), 3),
                    "規則の局面": rule_kind(q) or "", "速度": round(_f(q, "current_speed"), 2), "v_std": round(_f(q, "v_std"), 2),
                    "止められない速度の上限": q.get("fc_cap_max"), "延びたら止められる秒": q.get("fc_stop_max"),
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
    ap = argparse.ArgumentParser(description="v16（駅間停車の見込み・先行の発車後の駅接近の目安）の評価用CSVを作る")
    ap.add_argument("--states02", type=int, default=150, help="02 新しい状態の数（1状態あたり3行まで）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-last", type=int, default=10)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    cand_path = os.path.join("coverage_ymulti", "candidates_v16.pkl")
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

    by_file = changed_rows()
    print("01・03・04 基準変更: " + " / ".join(f"{fn} {len(v)} 行" for fn, v in sorted(by_file.items())), flush=True)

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
    Xs = sc.transform(X0)
    d_train = NearestNeighbors(n_neighbors=1).fit(sc.transform(Xt)).kneighbors(Xs)[0][:, 0]
    counts = cd["_stratum"].value_counts()
    q = V8.alloc_sqrt(counts, a.states02, floor=1)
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
    print(f"\n[02] {FNAME02}: 候補 {len(cd):,} 状態（特徴量が同じものをまとめたあと）")
    print(pd.crosstab(cd["_stratum"], src).to_string())
    print(tab.to_string())
    print(f"  区分 {len(tab)} 個・選ぶ状態 {int(tab['選ぶ'].sum())}")
    if a.plan:
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    for fn, num in ((FNAME01, 1), (FNAME03, 3), (FNAME04, 4)):
        rows = by_file.get(fn, [])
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


if __name__ == "__main__":
    main()
