# -*- coding: utf-8 -*-
"""
v19 の評価用CSV（2026-11-04・利用者の判断・設計メモ §10.80）。**作業用の写し v19_staging/ から動かす**。

v19 の中身（利用者の判断 11/04「②を修正するデータの作成を行い、LLMによる評価を行いましょう」）
  通常運転で定刻に遅れそうなときの惰行。巡航・次駅への減速フェーズで、今惰行すると次駅に定刻（後続がいて目標の遅れがあるときは目標の着時刻）から
  3秒以上遅れる見込みのまま v_std を2km/h 以上下回っているなら、惰行は早すぎる惰行（0.4。駅に届かないなら0.2）、力行で v_std まで戻す（0.9）、
  制動0.1（rule_reward_ymulti.normal_late_coast_case）。DQN（20261103004057_split）は区間1で加速が終わるとすぐ v_std−3〜5km/h で惰行し、
  蚕桑に6〜15秒遅れていた（報酬NN 0.82〜0.92・v18 までの規則 0.84〜0.93。設計メモ §10.79）

出力: 評価用csv_Yamagata_v19/（評価ランナーはファイル名の順に処理する。重要な順）
  01_基準変更_v19.csv            学習データのうち v19 で規則の値が0.15以上動く行と、v19 の矛盾の判定で新しく矛盾になる行（元の run_id に "01__"）
  02_定刻に遅れそうな惰行.csv     規則が当たる状態（3ノッチの組）と、境目の状態（遅れ1〜3秒・v_std との差0.5〜2km/h・力行の余地15秒未満）。
                                 DQN のテストの再生と、通常運転のシナリオを 加速区間の終わりの50・100m手前で惰行・v_std−2〜5km/h に沿う・標準運転・v19 のルール貪欲 で走らせて集める
  参考/                          状態の一覧（v18 と v19 のルール報酬）・区分の表・シナリオの一覧

    cd /home/haru1/apex-train
    uv run python v19_staging/generate_eval_csv_v19_ymulti.py --plan              # 件数だけ（候補は coverage_ymulti/candidates_v19.pkl に控える）
    uv run python v19_staging/generate_eval_csv_v19_ymulti.py --reuse-candidates  # 書き出す
    uv run python v19_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v19 --out-dir 評価済ログ_Yamagata_v19 --dry-run
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""              # GPU は使わない
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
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
import check_reward_sanity_ymulti as CK
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
import generate_eval_csv_v17_ymulti as G17
import generate_eval_csv_v17b_ymulti as G17B
import label_checks_ymulti as LC
import prompt_versions_ymulti as PV
from generate_eval_csv_visited_ymulti import farthest_points

OUT_DIR = "評価用csv_Yamagata_v19"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261103004057_split")
DQN_CYCLES = [30000, 31500, 33000, 34500, 36000, 37400, 38100]
C_, P_, B_ = COV.C_, COV.P_, COV.B_
NM = {C_: "惰行", P_: "力行", B_: "制動"}
FILES = {"01": "01_基準変更_v19.csv", "02": "02_定刻に遅れそうな惰行.csv", "03": "03_乖離の二重の直しで外れた行.csv"}
# 区分の重み（√件数に掛ける。DQN の通常運転の区間1は遅れ3〜20秒の所で早めに惰行していた）
BAND_WEIGHT = {"〜10秒": 2.0, "遅れ10〜20秒": 1.5, "遅れ20秒以上": 1.0, "駅に届かない": 0.5}
LABEL_COLS = ("reward", "reason", "llm_mode", "checks", "llm_raw", "eval_seconds", "prompt_version", "除外理由", "世代", "_src")


def _f(r, k, default=0.0):
    return rf._f(r, k, default)


# =============================================================================
# 01 学習データのうち v19 で基準が変わる行・新しく矛盾になる行
# =============================================================================
def _parts_chunk(df):
    # 学習データ置き場の行は、作り直しのときに今の形（v13 の乖離・v17 の見込み・v18 のモード）に直してあるので、v13 以降の行として比べる
    p = PV.changed_in_v19_parts(df, gen="v18")
    return pd.DataFrame({k: v.values for k, v in p.items()}, index=df.index)


def rows_01(workers=8):
    fs = sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")))
    d = pd.concat([pd.read_csv(f, low_memory=False, encoding="utf-8-sig").assign(_src=os.path.basename(f)) for f in fs],
                  ignore_index=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = pd.concat(list(ex.map(_parts_chunk, [d.iloc[i::workers * 2] for i in range(workers * 2)]))).reindex(d.index)
    parts = {k: res[k] for k in res.columns}
    ch = pd.Series(False, index=d.index)
    why = pd.Series("", index=d.index)
    for k, m in parts.items():
        m = m.fillna(False)
        why[m & (why == "")] = k
        ch |= m
    e = d.copy()
    run = pd.to_numeric(e["is_dwelling"], errors="coerce").fillna(0) < 0.5
    e.loc[run, "mode"] = [rf.decide_mode(dict(r)) for r in e[run].to_dict("records")]
    cp = LC.contradiction_parts(e)
    con = pd.Series(False, index=d.index)
    for k, m in cp.items():
        m = m.fillna(False)
        why[m & (why == "")] = "v19 の矛盾: " + k
        con |= m
    sel = d[ch | con].copy()
    sel["cov_stratum"] = why[ch | con]
    order = {k: i for i, k in enumerate(PV.V19_KEYS)}
    sel["_o"] = sel["cov_stratum"].map(lambda s: order.get(s, 9))
    sel = sel.sort_values(["_o"], kind="stable").drop(columns=["_o"])
    out = []
    for r in sel.to_dict("records"):
        q = {k: v for k, v in r.items() if k not in LABEL_COLS}
        q["run_id"] = "01__" + re.sub(r"^\d\d__", "", str(r.get("run_id", "")))
        out.append(q)
    print(f"[01] 学習データ {len(d):,} 行のうち 基準変更 {int(ch.sum()):,}・新しく矛盾 {int((con & ~ch).sum()):,} → {len(out):,} 行")
    print("     " + pd.Series(why[ch | con]).value_counts().to_string().replace("\n", "\n     "))
    return out


def rows_03():
    """v16・v17 の基準変更の判定を直して新しく「基準変更」になった行のうち、新しい世代で評価し直していない行（【2026-11-04】）。

    v18 を本体へ写すとき、changed_in_v16・v17 が v13 以降に評価した行にも乖離の直し（v13_row）を当てて、後続がこれから駅に止まる行の乖離を
    ずらしていたのを直した（prompt_versions_ymulti._current_form に世代を渡す）。直す前の判定（世代を渡さない）と比べて新しく外れる行を、
    今の形（見込みの列・v19 のモード）に直して v19 で評価し直す（学習データから外れるだけでは、その状態のラベルが無くなるため）。"""
    import refresh_train_data_ymulti as RT
    rank = {src: (PV.ORDER[gen], i) for i, (src, gen) in enumerate(RT.SOURCES)}
    loaded, newest = {}, {}
    for src, gen in RT.SOURCES:
        d = RT.load_source(src)
        if d is None:
            continue
        d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0) & d["mode"].isin(rf.MODE_CLASSES)].copy()
        d["_key"] = [RT.state_key(r) for r in d.to_dict("records")]
        loaded[src] = (d, gen)
        for k in d["_key"]:
            newest[k] = max(newest.get(k, (0, -1)), rank[src])
    out = []
    for src, (d, gen) in loaded.items():
        if not (PV.ORDER["v13"] <= PV.ORDER[gen] < PV.ORDER["v17"]):
            continue
        new = pd.Series(False, index=d.index)
        old = pd.Series(False, index=d.index)
        for v, fn in (("v16", PV.changed_in_v16), ("v17", PV.changed_in_v17)):
            if PV.ORDER[v] <= PV.ORDER[gen]:
                continue
            new |= fn(d, gen).fillna(False)
            old |= fn(d).fillna(False)          # 世代を渡さない＝直す前の判定
        sel = d[new & ~old]
        sel = sel[[newest[k] <= rank[src] for k in sel["_key"]]]
        print(f"[03] {src}（{gen}）: 直したあと新しく基準変更 {int((new & ~old).sum())} 行・うち評価し直していない {len(sel)} 行")
        if sel.empty:
            continue
        sel = RT.patch_mode_v18(RT.patch_v16(sel.drop(columns=["_key"])))
        for r in sel.to_dict("records"):
            q = {k: v for k, v in r.items() if k not in LABEL_COLS}
            q["run_id"] = "01__" + re.sub(r"^\d\d__", "", str(r.get("run_id", "")))
            q["cov_stratum"] = f"乖離の二重の直しで外れた（{gen}）"
            out.append(q)
    print(f"[03] 合計 {len(out)} 行")
    return out


# =============================================================================
# 02 新しい状態（規則が当たる状態と境目）
# =============================================================================
def scenarios02():
    """通常運転のシナリオ（遅れ10秒未満）。(名前, reset の引数)"""
    f65 = CFG.f_train_csv(65, CFG.STD_DWELL, CFG.STD_DWELL)
    out = []
    for d in (0.0, 3.0, 6.0, 9.0):
        out.append((f"単独_遅れ{int(d)}", {"delay": d}))
        out.append((f"単独_区間1_遅れ{int(d)}", {"delay": d, "start_section": 1}))
    for d in (0.0, 5.0):
        out.append((f"先行定時_後続定時_遅れ{int(d)}", {"delay": d, "f_train_csv": f65, "headway": 120.0, "backward_delay": 0.0}))
        out.append((f"先行定時_遅れ{int(d)}", {"delay": d, "f_train_csv": f65, "headway": 120.0}))
    return out


def _greedy_v19(env, st):
    return CK.rule_greedy(env, st)


POLICIES02 = {"加速区間の終わりの50m手前で惰行": CK.early_coast(50.0),
              "加速区間の終わりの100m手前で惰行": CK.early_coast(100.0),
              "v_std−2km/h に沿う": lambda env, st: SP.follow_action(env, st, -2.0),
              "v_std−3.5km/h に沿う": lambda env, st: SP.follow_action(env, st, -3.5),
              "v_std−5km/h に沿う": lambda env, st: SP.follow_action(env, st, -5.0),
              "標準運転": lambda env, st: SP.follow_action(env, st),
              "ルール貪欲v19": _greedy_v19}


def build_jobs(dqn_run, cycles):
    jobs = [("pol", name, post) for name, _kw in scenarios02() for post in POLICIES02]
    run = os.path.basename(os.path.normpath(dqn_run))
    for cyc in cycles:
        for p in sorted(glob.glob(os.path.join(dqn_run, f"{cyc}_*_meta.json")),
                        key=lambda q: int(re.search(r"_(\d+)_meta", q).group(1))):
            meta = json.load(open(p, encoding="utf-8"))
            jobs.append(("dqn", run, int(cyc), int(meta["case"])))
    return jobs


def job_tag(job):
    return f"{job[1]}__c{job[2]}__ci{job[3]}" if job[0] == "dqn" else f"{job[1]}__{job[2]}"


def walk(env, job, scen, on_state, max_steps=6000):
    if job[0] == "dqn":
        _, run, cyc, ci = job
        meta = json.load(open(os.path.join("data_ymulti", run, f"{cyc}_{ci}_meta.json"), encoding="utf-8"))
        log = pd.read_csv(os.path.join("data_ymulti", run, f"{cyc}_{ci}.csv"), low_memory=False, usecols=["current_notch"])
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset(**meta["kw"])
        for k, nt in enumerate(log["current_notch"]):
            if not env.is_dwelling:
                on_state(k)
            _o, _r, done = env.step(COV.NOTCH[nt])
            if done:
                break
        return
    _, name, post = job
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(**scen[name])
    st, pol = {"braking": False}, POLICIES02[post]
    for k in range(max_steps):
        if env.is_dwelling:
            a = CK.rule_greedy(env, {"braking": False})
            st = {"braking": False}
        else:
            on_state(k)
            a = pol(env, st)
        a = V8.safe(env, a)
        _o, _r, done = env.step(a)
        if done:
            break


def _values18(raw):
    """v18 の控え（_frozen_v18）のルール報酬とモード。"""
    rf18, rr18 = PV._frozen_v18()
    q = PV._current_form(raw, "v18")
    import stop_forecast_ymulti as SF
    SF.upgrade_row_v16(q)
    m = rf18.decide_mode(dict(q))
    return float(rr18.evaluate(dict(q), mode=m)), m


def probe(env):
    """許される各ノッチを1歩試す。返り値 [(ノッチ, 生の状態, v19 の値, v18 の値, v19 のモード)]"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    out = []
    for b in (C_, P_, B_):
        if forb[b]:
            continue
        env.restore(snap)
        env.step(b)
        raw = G17B._slim(dict(env.last_raw_state))
        v19 = float(RR.evaluate(dict(raw)))
        v18, _m18 = _values18(raw)
        out.append((b, raw, v19, v18, rf.decide_mode(dict(raw))))
    env.restore(snap)
    return out


def _late_band(late):
    if late == float("inf"):
        return "駅に届かない"
    return f"遅れ{CFG.NORMAL_LATE_COAST_S:g}〜10秒" if late < 10 else ("遅れ10〜20秒" if late < 20 else "遅れ20秒以上")


def classify(tr):
    """この判断点の区分（入れなければ None）。判定は惰行を試した行（無ければ最初の行）で行う。"""
    if len(tr) < 2:
        return None
    t = next((x for x in tr if x[0] == C_), tr[0])
    raw, m19 = t[1], t[4]
    if RR._effective_mode(raw, m19) != "normal":
        return None
    phase = RR._s(raw, "phase")
    if not (phase.startswith("巡航") or phase.startswith("次駅への減速")):
        return None
    ph = "巡航" if phase.startswith("巡航") else "減速"
    sec = int(_f(raw, "section"))
    if RR.normal_late_coast_case(raw, m19) is not None:
        late = RR.projected_coast_delay(raw) - RR.normal_late_target(raw)
        return f"当たる|区間{sec}|{ph}|{_late_band(late)}"
    under = _f(raw, "v_std") - _f(raw, "current_speed")
    if under >= CFG.V_STD_UNDER_TOL or RR.waiting_at_limit(raw) or _f(raw, "delta_stop_eff", 1e9) <= 15.0:
        return None
    late = RR.projected_coast_delay(raw) - RR.normal_late_target(raw)
    if under >= CFG.NORMAL_LATE_UNDER_KMH and CFG.NORMAL_LATE_COAST_S - 2.0 <= late < CFG.NORMAL_LATE_COAST_S:
        return f"境目|遅れ{CFG.NORMAL_LATE_COAST_S - 2.0:g}〜{CFG.NORMAL_LATE_COAST_S:g}秒|{ph}"
    if late >= CFG.NORMAL_LATE_COAST_S and 0.5 <= under < CFG.NORMAL_LATE_UNDER_KMH:
        return f"境目|v_std との差0.5〜2km/h|{ph}"
    if late >= CFG.NORMAL_LATE_COAST_S and under >= CFG.NORMAL_LATE_UNDER_KMH:
        # 【2026-11-05】力行の余地が足りないのか、先に当たる規則（加速区間・値が確定の局面など）があるのかを分ける
        room, _d = RR.power_room(raw, max_s=CFG.NORMAL_LATE_ROOM_S)
        if room >= CFG.NORMAL_LATE_ROOM_S:
            return f"境目|先に当たる規則|{ph}"
        return f"境目|力行の余地{CFG.NORMAL_LATE_ROOM_S}秒未満|{ph}"
    return None


def _collect_chunk(items):
    scen = dict(scenarios02())
    env = G17B._make_env("rough")
    cands = []
    for ji, job in items:
        states = []

        def on_state(k, env=env, states=states, job=job):
            if k % 2:
                return                       # 2歩おき
            # 1歩前の状態で、通常運転の巡航・減速フェーズでなければ試さない（試すのは重いので先にふるう）
            raw0 = env.last_raw_state or {}
            ph = str(raw0.get("phase", ""))
            if not (ph.startswith("巡航") or ph.startswith("次駅への減速")):
                return
            if RR._effective_mode(raw0, raw0.get("mode") or rf.decide_mode(dict(raw0))) != "normal":
                return
            tr = probe(env)
            s = classify(tr)
            if s is not None:
                states.append((k, float(env.position), s, tr))
        try:
            walk(env, job, scen, on_state)
        except Exception as e:
            print(f"  走行の失敗 {job_tag(job)}: {e}", flush=True)
            continue
        for k, pos, s, tr in states:
            cands.append(dict(ji=ji, k=k, pos=pos, cat=s, src=job[0],
                              vals={NM[t[0]]: (round(t[3], 3), round(t[2], 3)) for t in tr},
                              raw=next((t for t in tr if t[0] == C_), tr[0])[1]))
    return cands


def _variants_chunk(items):
    scen = dict(scenarios02())
    env = G17B._make_env("rough")
    out = []
    for ji, job, ks in items:
        def on_state(k, ks=ks, ji=ji):
            if k in ks:
                out.append((ji, k, probe(env), float(env.position)))
        walk(env, job, scen, on_state)
    return out


def rows_from(job, k, trial, stratum):
    rows = []
    for b, raw, v19, v18, m19 in trial:
        r = dict(raw)
        r["run_id"] = f"v19_02__{job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = stratum
        r["_v19"], r["_v18"] = v19, v18
        rows.append(r)
    return rows


def reference_table(rows):
    out = []
    for r in rows:
        q = {k: v for k, v in r.items() if not k.startswith("_")}
        late = RR.projected_coast_delay(q) - RR.normal_late_target(q) if q.get("phase") else float("nan")
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": q.get("current_notch"),
                    "モード": rf.decide_mode(dict(q)), "v19のルール報酬": round(float(r.get("_v19", RR.evaluate(dict(q)))), 3),
                    "v18のルール報酬": (round(float(r["_v18"]), 3) if r.get("_v18") is not None else ""),
                    "フェーズ": str(q.get("phase", ""))[:8], "速度": round(_f(q, "current_speed"), 2), "v_std": round(_f(q, "v_std"), 2),
                    "今惰行したときの遅れ[s]": (round(late, 1) if late == late and late != float("inf") else late),
                    "通算の遅れ[s]": round(_f(q, "total_delay"), 1), "駅まで[m]": round(_f(q, "dist_to_next_station"), 0),
                    "区間": int(_f(q, "section"))})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="v19（通常運転で定刻に遅れそうなときの惰行）の評価用CSVを作る（v19_staging から動かす）")
    ap.add_argument("--states-hit", type=int, default=75, help="02 のうち規則が当たる状態の数（1状態あたり3行まで）")
    ap.add_argument("--states-edge", type=int, default=35, help="02 のうち境目の状態の数")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=DQN_CYCLES)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    ap.add_argument("--skip-01", action="store_true", help="01・03 を数えない（02 だけ確かめるとき）")
    a = ap.parse_args()
    t0 = time.time()
    r01 = [] if a.skip_01 else rows_01(a.workers)
    r03 = [] if a.skip_01 else rows_03()

    cand_path = os.path.join("coverage_ymulti", "candidates_v19.pkl")
    saved = joblib.load(cand_path) if a.reuse_candidates and os.path.exists(cand_path) else None
    if isinstance(saved, dict) and "jobs" in saved:
        jobs, cands = saved["jobs"], saved["cands"]
        print(f"前回集めた候補を使います: {len(cands):,} 状態（{saved.get('made', '')}）")
    else:
        jobs, cands = build_jobs(a.dqn_run, a.dqn_cycles), []
        print(f"シナリオ {len(scenarios02())} 本 × 走らせ方 {len(POLICIES02)}・DQN の再生 {sum(j[0] == 'dqn' for j in jobs)} 本 / 並列 {a.workers}",
              flush=True)
        n, parts = 0, a.workers * 4
        for part in G17B._pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 8 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態  {time.time() - t0:.0f} 秒", flush=True)
        os.makedirs(os.path.dirname(cand_path), exist_ok=True)
        joblib.dump({"jobs": jobs, "cands": cands, "made": time.strftime("%Y-%m-%d %H:%M")}, cand_path)
    cd = pd.DataFrame(cands)
    if cd.empty:
        print("新しい状態の候補がありませんでした")
        return
    cols = list(G17B.nn_predictor().state_cols)
    X0 = np.vstack([rf.state_vector(r, cols) for r in cd["raw"]])
    _u, first = np.unique(np.round(X0, 5), axis=0, return_index=True)
    keep = np.sort(first)
    cd, X0 = cd.iloc[keep].reset_index(drop=True), X0[keep]
    train = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
                       for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))], ignore_index=True)
    Xt = rf.build_state_matrix(train, cols)[0]
    sc = StandardScaler().fit(np.vstack([Xt, X0]))
    Xs = sc.transform(X0)
    d_train = NearestNeighbors(n_neighbors=1).fit(sc.transform(Xt)).kneighbors(Xs)[0][:, 0]
    cd["d_train"] = d_train
    cd["gap"] = [max(abs(v[1] - v[0]) for v in vals.values()) for vals in cd["vals"]]
    pd.set_option("display.width", 220)
    picks, tabs = [], {}
    for grp, want in (("当たる", a.states_hit), ("境目", a.states_edge)):
        sub_all = np.where(cd["cat"].str.startswith(grp).values)[0]
        if len(sub_all) == 0:
            tabs[grp] = pd.DataFrame()
            continue
        strata = cd["cat"].values[sub_all]
        counts = pd.Series(strata).value_counts()
        # DQN が出会う遅れ（3〜20秒）を厚く、駅に届かない・20秒以上を薄く配る（√件数に重みを掛ける）
        wts = pd.Series([BAND_WEIGHT.get(next((b for b in BAND_WEIGHT if b in s), ""), 1.0) for s in counts.index], index=counts.index)
        q = V8.alloc_sqrt((counts * wts ** 2).round().astype(int), want, floor=1)
        q = np.minimum(q, counts.reindex(q.index)).astype(int)     # 候補の数は超えない
        for s, qq in q.items():
            if qq <= 0:
                continue
            sub = sub_all[strata == s]
            # DQN が通った状態を少し優先する（学習データからの遠さに上乗せ）
            seed = d_train[sub] + 0.5 * (cd["src"].values[sub] == "dqn") + cd["gap"].values[sub]
            sel = farthest_points(Xs[sub], int(qq), seed)
            picks += [(int(sub[j]), s) for j in sel]
        tabs[grp] = pd.DataFrame({"候補": counts, "選ぶ": q}).fillna(0).astype(int).sort_values("選ぶ", ascending=False)
        print(f"\n[{FILES['02']}・{grp}] 候補 {len(sub_all):,} 状態（DQN の再生 {int((cd['src'].values[sub_all] == 'dqn').sum()):,}）")
        print(tabs[grp].to_string())
    if a.plan:
        print(f"\n（{time.time() - t0:.0f} 秒）")
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    if r01:
        V8.write_rows(a.out_dir, FILES["01"], r01)
        G = [{k: v for k, v in r.items()} for r in r01]
        reference_table(G).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FILES['01']}"), index=False, encoding="utf-8-sig")
    if r03:
        V8.write_rows(a.out_dir, FILES["03"], r03)
    wantk = defaultdict(dict)
    for i, s in picks:
        wantk[int(cd.at[i, "ji"])][int(cd.at[i, "k"])] = (i, s)
    items = [(ji, jobs[ji], set(ks)) for ji, ks in sorted(wantk.items())]
    got = {}
    for part in G17B._pool_map(_variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
        for ji, k, trial, pos in part:
            got[(ji, k)] = (trial, pos)
    states = []
    miss = moved = 0
    for ji, ks in wantk.items():
        for k, (i, s) in ks.items():
            trial, pos = got.get((ji, k), (None, None))
            if not trial:
                miss += 1
                continue
            if abs(pos - float(cd.at[i, "pos"])) > 1e-6:
                moved += 1
                continue
            rs = rows_from(jobs[ji], k, trial, s)
            rep = next((r for r in rs if r["run_id"].endswith("__C")), rs[0])
            states.append((rep, rs))
    if miss or moved:
        print(f"作り直せなかった状態 {miss}・位置が食い違った状態 {moved}（どちらも書かない）")
    st = G17.order_states(states) if len(states) > 2 else states
    rows = [r for _s0, rs in st for r in rs]
    print(f"[{FILES['02']}] {len(st)} 状態・{len(rows):,} 行", flush=True)
    if rows:
        V8.write_rows(a.out_dir, FILES["02"], [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
        reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FILES['02']}"), index=False, encoding="utf-8-sig")
        pd.concat([t.assign(グループ=g) for g, t in tabs.items() if len(t)]).to_csv(
            os.path.join(a.out_dir, "参考", f"区分の表_{FILES['02']}"), encoding="utf-8-sig")
    pd.DataFrame([{"シナリオ": n, **{k: v for k, v in kw.items()}} for n, kw in scenarios02()]).to_csv(
        os.path.join(a.out_dir, "参考", "シナリオの一覧_02.csv"), index=False, encoding="utf-8-sig")
    print(f"合計 {len(r01) + len(rows) + len(r03):,} 行 → {a.out_dir}/（{time.time() - t0:.0f} 秒）")


if __name__ == "__main__":
    main()
