# -*- coding: utf-8 -*-
"""
v18 の評価用CSV（2026-11-04・利用者の判断・設計メモ §10.78）。**作業用の写し v18_staging/ から動かす**（学習中の DQN が本体のモジュールを読み直すため）。

v18 の中身（利用者の判断 11/04）
  ①ノコギリ運転の上限は「5秒未満の相を終わらせて切り替えた歩」（今のノッチの継続が1秒以下）だけに当てる（案2）。短い相のあとでも今のノッチを
    続ける歩には当てない（往復から抜け出す操作に、続けた1歩目から基準の値が付く）
  ②後ろが詰まっている（乖離が正）ときは、自列車に遅れが無ければ通常運転（標準運転曲線に従う）、遅れていれば遅延回復。後続がいるときに取り戻すのは
    前後の到着間隔がそろうところまで（目標の遅れ＝max(0, 自列車の遅れ − 乖離÷2)。先行も後続も定時なら0＝定刻まで）

出力: 評価用csv_Yamagata_v18/（評価ランナーはファイル名の順に処理する。重要な順）
  01_基準変更_v18.csv            学習データのうち v18 で規則の値が0.15以上動く行と、v18 の矛盾の判定で新しく矛盾になる行（元の run_id に "01__"）
  02_遅延回復の局面.csv          評価用csv_Yamagata_v17b/01（11/03 に出した報酬NN の穴。v18 のプロンプトで評価する）
  03_帯の中の脚.csv              評価用csv_Yamagata_v17b/02
  04_速すぎと減速しすぎほか.csv   評価用csv_Yamagata_v17b/03
  05_案2_短い相のあと.csv         学習中の DQN のテストの再生で、5秒未満の相のあと（直前の相も今の相も5秒未満）の判断点。今のノッチを続ける行・切り替える行
                                 （3ノッチの組）。v17 では続けても切り替えても上限で、v18 では続ける行が基準の値になる
  06_後ろ詰まりと目標の遅れ.csv   後続がいて自列車が遅れているシナリオ（先行が定時・遅れている・後続が遅れている・早い）を、v18 のルール貪欲・定刻まで取り戻す走り
                                 （遅延回復の理想）・標準運転で走らせ、後ろ詰まりの通常運転（遅れが無い）・目標の遅れがある遅延回復の各局面の状態（3ノッチの組）
  参考/                          状態の一覧（v17 と v18 のルール報酬）・区分の表・シナリオの一覧

    cd /home/haru1/apex-train
    uv run python v18_staging/generate_eval_csv_v18_ymulti.py --plan              # 件数だけ（候補は coverage_ymulti/candidates_v18.pkl に控える）
    uv run python v18_staging/generate_eval_csv_v18_ymulti.py --reuse-candidates  # 書き出す
    uv run python v18_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v18 --out-dir 評価済ログ_Yamagata_v18 --dry-run
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""              # GPU は使わない（学習中の DQN と取り合わない）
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

OUT_DIR = "評価用csv_Yamagata_v18"
V17B_DIR = "評価用csv_Yamagata_v17b"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261103004057_split")
DQN_CYCLES = [21600, 22000, 22400, 22800, 23200, 23600, 24000]
C_, P_, B_ = COV.C_, COV.P_, COV.B_
NM = {C_: "惰行", P_: "力行", B_: "制動"}
FILES = {"01": "01_基準変更_v18.csv", "02": "02_遅延回復の局面.csv", "03": "03_帯の中の脚.csv", "04": "04_速すぎと減速しすぎほか.csv",
         "05": "05_案2_短い相のあと.csv", "06": "06_後ろ詰まりと目標の遅れ.csv"}
V17B_FILES = {"02": "01_遅延回復の局面.csv", "03": "02_帯の中の脚.csv", "04": "03_速すぎと減速しすぎほか.csv"}
LABEL_COLS = ("reward", "reason", "llm_mode", "checks", "llm_raw", "eval_seconds", "prompt_version", "除外理由", "世代", "_src")


def _f(r, k, default=0.0):
    return rf._f(r, k, default)


# =============================================================================
# 01 学習データのうち v18 で基準が変わる行・新しく矛盾になる行
# =============================================================================
def _parts_chunk(df):
    # 学習データ置き場の行は、作り直しのときに今の形（v13 の乖離・v17 の見込み）に直してあるので、v13 以降の行として比べる
    p = PV.changed_in_v18_parts(df, gen="v17")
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
        why[m & (why == "")] = "v18 の矛盾: " + k
        con |= m
    sel = d[ch | con].copy()
    sel["cov_stratum"] = why[ch | con]
    order = {k: i for i, k in enumerate(PV.V18_KEYS)}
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


# =============================================================================
# 05・06 新しい状態
# =============================================================================
def scenarios06():
    """後続がいて自列車が遅れている・後ろが詰まっているシナリオ。(名前, reset の引数)"""
    f65 = CFG.f_train_csv(65, CFG.STD_DWELL, CFG.STD_DWELL)
    out = []
    for d in (20.0, 30.0, 45.0, 60.0, 90.0):
        for hw, fn in ((120.0, "先行定時"), (90.0, "先行30遅れ"), (60.0, "先行60遅れ")):
            for bd, bn in ((0.0, "後続定時"), (30.0, "後続30遅れ")):
                out.append((f"自{int(d)}_{fn}_{bn}", {"delay": d, "f_train_csv": f65, "headway": hw, "backward_delay": bd}))
        out.append((f"区間1_自{int(d)}_先行定時_後続定時", {"delay": d, "start_section": 1, "f_train_csv": f65, "headway": 120.0,
                                                       "backward_delay": 0.0}))
    for bd in (-30.0, -60.0, -90.0):
        out.append((f"自定時_先行定時_後続{int(-bd)}早い", {"f_train_csv": f65, "headway": 120.0, "backward_delay": bd}))
    for dw in (30, 45, 60):
        out.append((f"団子d{dw}_後続定時", {"f_train_csv": CFG.f_train_slow_csv(50, 40), "headway": 90.0, "backward_delay": 0.0,
                                         "forward_dwell": {1: float(dw), 2: float(dw)}}))
    return out


def _greedy_v18(env, st):
    return CK.rule_greedy(env, st)


POLICIES06 = {"ルール貪欲v18": _greedy_v18, "定刻まで取り戻す": CK.recover_near_limit,
              "標準運転": lambda env, st: SP.follow_action(env, st)}


def build_jobs(dqn_run, cycles):
    jobs = [("pol", name, post) for name, _kw in scenarios06() for post in POLICIES06]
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
    st, pol = {"braking": False}, POLICIES06[post]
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


def _values17(raw):
    """v17 の控え（_frozen_v17）のルール報酬とモード。"""
    sf17, rf17, rr17 = PV._frozen_v17()
    q = PV._current_form(raw, "v17")          # 今の環境の行は v13 以降の形（乖離を直し直さない）
    sf17.upgrade_row_v16(q)
    m = rf17.decide_mode(dict(q))
    return float(rr17.evaluate(dict(q), mode=m)), m, float(rr17.sawtooth_cap(dict(q)))


def probe(env):
    """許される各ノッチを1歩試す。返り値 [(ノッチ, 生の状態, v18 の値, v17 の値, v18 のモード, v17 のモード, v17 の上限)]"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    out = []
    for b in (C_, P_, B_):
        if forb[b]:
            continue
        env.restore(snap)
        env.step(b)
        raw = G17B._slim(dict(env.last_raw_state))
        v18 = float(RR.evaluate(dict(raw)))
        v17, m17, cap17 = _values17(raw)
        out.append((b, raw, v18, v17, rf.decide_mode(dict(raw)), m17, cap17))
    env.restore(snap)
    return out


def classify(job, env, k, log_prev, tr):
    """この判断点を 05（案2）・06（後ろ詰まり）のどちらに入れるか・区分。入れなければ (None, None)。"""
    if len(tr) < 2:
        return None, None
    # 05: DQN の再生で、直前の相も今の相も5秒未満の判断点（どこかのノッチで v17 と v18 の値が0.15以上違う）
    if job[0] == "dqn" and log_prev is not None:
        hold, prevd, cur = log_prev
        if hold < 5.0 and prevd < 5.0 and any(abs(t[2] - t[3]) >= 0.15 for t in tr):
            cont = next((t for t in tr if t[0] == cur), None)
            right = cont is not None and cont[2] >= max(t[2] for t in tr) - 1e-9
            m = tr[0][4]
            return "05", f"{m}|今のノッチ{NM.get(cur, '?')}|{'続けるのが最良' if right else '切り替えるのが最良'}"
        return None, None
    if job[0] != "pol":
        return None, None
    # 06: 後続がいる走行中の状態で、後ろ詰まりの通常運転（遅れが無い）か、目標の遅れがある遅延回復（v18）
    raw = tr[0][1]
    if rf.extract_backward_info(RR._s(raw, "backward_info"))[0] < 0.5:
        return None, None
    m18 = tr[0][4]
    dev = _f(raw, "headway_deviation")
    tgt = rf.recovery_target_delay(raw)
    if m18 == "delay_recovery" and tgt > 3.0:
        name = RR.delay_recovery_case(dict(raw))[0]
        key = ("加速は不要" if "加速は不要" in name else "必要な速度に届いていない" if "届いていない" in name
               else "張り付き・維持帯" if "維持帯" in name else "張り付き・ぎりぎり" if "ぎりぎり" in name else "その他")
        return "06", f"目標の遅れがある遅延回復|{key}|区間{int(_f(raw, 'section'))}"
    if m18 == "normal" and dev >= CFG.SPACING_DEVIATION_S and _f(raw, "total_delay") < rf.DELAY_RECOVERY_MIN_DELAY:
        return "06", f"後ろ詰まり・遅れなし（通常運転）|区間{int(_f(raw, 'section'))}"
    if any(abs(t[2] - t[3]) >= 0.15 for t in tr) and (m18 != tr[0][5] or m18 == "delay_recovery"):
        return "06", f"モードか目標で値が変わる|{tr[0][5]}→{m18}|区間{int(_f(raw, 'section'))}"
    return None, None


def _collect_chunk(items):
    scen = dict(scenarios06())
    env = G17B._make_env("rough")
    cands = []
    for ji, job in items:
        states = []
        logp = None
        if job[0] == "dqn":
            _, run, cyc, ci = job
            logp = pd.read_csv(os.path.join("data_ymulti", run, f"{cyc}_{ci}.csv"), low_memory=False,
                               usecols=["current_notch", "holding_time", "prev_notch_duration"])

        def on_state(k, env=env, states=states, logp=logp):
            lp = None
            if logp is not None and k > 0:
                lp = (float(logp.holding_time[k - 1]), float(logp.prev_notch_duration[k - 1]), COV.NOTCH[logp.current_notch[k - 1]])
                if not (lp[0] < 5.0 and lp[1] < 5.0):
                    return
            elif job[0] == "dqn":
                return
            elif k % 2:
                return                       # 決まった方策は2歩おき
            tr = probe(env)
            f, s = classify(job, env, k, lp, tr)
            if f is not None:
                states.append((k, float(env.position), f, s, tr))
        try:
            walk(env, job, scen, on_state)
        except Exception as e:
            print(f"  走行の失敗 {job_tag(job)}: {e}", flush=True)
            continue
        for k, pos, f, s, tr in states:
            cands.append(dict(ji=ji, k=k, pos=pos, file=f, cat=s,
                              vals={NM[t[0]]: (round(t[3], 3), round(t[2], 3)) for t in tr},
                              raw=tr[0][1]))
    return cands


def _variants_chunk(items):
    scen = dict(scenarios06())
    env = G17B._make_env("rough")
    out = []
    for ji, job, ks in items:
        def on_state(k, ks=ks, ji=ji):
            if k in ks:
                out.append((ji, k, probe(env), float(env.position)))
        walk(env, job, scen, on_state)
    return out


def rows_from(fileno, job, k, trial, stratum):
    rows = []
    for b, raw, v18, v17, m18, m17, cap17 in trial:
        r = dict(raw)
        r["run_id"] = f"v18_{fileno}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = stratum
        r["_v18"], r["_v17"], r["_m17"] = v18, v17, m17
        rows.append(r)
    return rows


def reference_table(rows):
    out = []
    for r in rows:
        q = {k: v for k, v in r.items() if not k.startswith("_")}
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": q.get("current_notch"),
                    "v18のモード": rf.decide_mode(dict(q)), "v17のモード": r.get("_m17", ""),
                    "v18のルール報酬": round(float(r.get("_v18", RR.evaluate(dict(q)))), 3),
                    "v17のルール報酬": (round(float(r["_v17"]), 3) if r.get("_v17") is not None else ""),
                    "継続[s]": q.get("holding_time"), "直前の相[s]": q.get("prev_notch_duration"),
                    "速度": round(_f(q, "current_speed"), 2), "v_std": round(_f(q, "v_std"), 2),
                    "通算の遅れ[s]": round(_f(q, "total_delay"), 1), "乖離[s]": round(_f(q, "headway_deviation"), 1),
                    "目標の遅れ[s]": round(rf.recovery_target_delay(q), 1), "区間": int(_f(q, "section"))})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="v18（案2・後ろ詰まりと目標の遅れ）の評価用CSVを作る（v18_staging から動かす）")
    ap.add_argument("--states05", type=int, default=70, help="05 案2 の状態の数（1状態あたり3行まで）")
    ap.add_argument("--states06", type=int, default=70, help="06 後ろ詰まりと目標の遅れの状態の数")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=DQN_CYCLES)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    r01 = rows_01(a.workers)
    v17b = {}
    for fn, src in V17B_FILES.items():
        p = os.path.join(V17B_DIR, src)
        v17b[fn] = pd.read_csv(p, low_memory=False, encoding="utf-8-sig") if os.path.exists(p) else pd.DataFrame()
        print(f"[{fn}] {V17B_DIR}/{src} {len(v17b[fn]):,} 行")

    cand_path = os.path.join("coverage_ymulti", "candidates_v18.pkl")
    saved = joblib.load(cand_path) if a.reuse_candidates and os.path.exists(cand_path) else None
    if isinstance(saved, dict) and "jobs" in saved:
        jobs, cands = saved["jobs"], saved["cands"]
        print(f"前回集めた候補を使います: {len(cands):,} 状態（{saved.get('made', '')}）")
    else:
        jobs, cands = build_jobs(a.dqn_run, a.dqn_cycles), []
        print(f"シナリオ {len(scenarios06())} 本 × 走らせ方 {len(POLICIES06)}・DQN の再生 {sum(j[0] == 'dqn' for j in jobs)} 本 / 並列 {a.workers}",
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
    # 特徴量（報酬NN の並び）で学習データからの遠さ・互いの遠さを測る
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
    want = {"05": a.states05, "06": a.states06}
    picks, tabs = {}, {}
    for fileno in ("05", "06"):
        sub_all = np.where(cd["file"].values == fileno)[0]
        if len(sub_all) == 0:
            picks[fileno], tabs[fileno] = [], pd.DataFrame()
            continue
        strata = cd["cat"].values[sub_all]
        counts = pd.Series(strata).value_counts()
        q = V8.alloc_sqrt(counts, want[fileno], floor=1)
        pk = []
        for s, qq in q.items():
            if qq <= 0:
                continue
            sub = sub_all[strata == s]
            seed = cd["gap"].values[sub] + 0.05 * d_train[sub]
            sel = farthest_points(Xs[sub], int(qq), seed)
            pk += [(int(sub[j]), s) for j in sel]
        picks[fileno] = pk
        tabs[fileno] = pd.DataFrame({"候補": counts, "選ぶ": q}).fillna(0).astype(int).sort_values("選ぶ", ascending=False)
        print(f"\n[{FILES[fileno]}] 候補 {len(sub_all):,} 状態")
        print(tabs[fileno].to_string())
    if a.plan:
        print(f"\n（{time.time() - t0:.0f} 秒）")
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    # 01・02〜04
    V8.write_rows(a.out_dir, FILES["01"], r01)
    reference_table(r01).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FILES['01']}"), index=False, encoding="utf-8-sig")
    for fn in ("02", "03", "04"):
        if len(v17b[fn]):
            V8.write_rows(a.out_dir, FILES[fn], v17b[fn].to_dict("records"))
    # 05・06
    wantk = defaultdict(dict)
    for fileno in ("05", "06"):
        for i, s in picks[fileno]:
            wantk[int(cd.at[i, "ji"])][int(cd.at[i, "k"])] = (i, f"{fileno}|{s}", fileno)
    items = [(ji, jobs[ji], set(ks)) for ji, ks in sorted(wantk.items())]
    got = {}
    for part in G17B._pool_map(_variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
        for ji, k, trial, pos in part:
            got[(ji, k)] = (trial, pos)
    states = {"05": [], "06": []}
    miss = moved = 0
    for ji, ks in wantk.items():
        for k, (i, s, fileno) in ks.items():
            trial, pos = got.get((ji, k), (None, None))
            if not trial:
                miss += 1
                continue
            if abs(pos - float(cd.at[i, "pos"])) > 1e-6:
                moved += 1
                continue
            rs = rows_from(fileno, jobs[ji], k, trial, s)
            rep = next((r for r in rs if r["run_id"].endswith("__C")), rs[0])
            states[fileno].append((rep, rs))
    if miss or moved:
        print(f"作り直せなかった状態 {miss}・位置が食い違った状態 {moved}（どちらも書かない）")
    total = len(r01) + sum(len(v) for v in v17b.values())
    for fileno in ("05", "06"):
        st = G17.order_states(states[fileno]) if len(states[fileno]) > 2 else states[fileno]
        rows = [r for _s0, rs in st for r in rs]
        total += len(rows)
        print(f"[{FILES[fileno]}] {len(st)} 状態・{len(rows):,} 行", flush=True)
        if not rows:
            continue
        V8.write_rows(a.out_dir, FILES[fileno], [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
        reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FILES[fileno]}"), index=False, encoding="utf-8-sig")
        tabs[fileno].to_csv(os.path.join(a.out_dir, "参考", f"区分の表_{FILES[fileno]}"), encoding="utf-8-sig")
    pd.DataFrame([{"シナリオ": n, **{k: v for k, v in kw.items()}} for n, kw in scenarios06()]).to_csv(
        os.path.join(a.out_dir, "参考", "シナリオの一覧_06.csv"), index=False, encoding="utf-8-sig")
    print(f"合計 {total:,} 行 → {a.out_dir}/（{time.time() - t0:.0f} 秒）")


if __name__ == "__main__":
    main()
