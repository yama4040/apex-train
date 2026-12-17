# -*- coding: utf-8 -*-
"""
v20 の評価用CSV（2026-11-05・利用者の判断・設計メモ §10.83）。**作業用の写し v20_staging/ から動かす**（学習中の DQN が本体を読み直すため）。

v20 の中身（利用者の判断 11/05「案Aについて、標準停車時間を超えた停車を観測したらその時点で惰行するという認識でよいでしょうか？その認識でよければ
適用してください。（追いつく見込みがあるときだけで構いません）その他案Cと案Bについてもプロンプトに組み込み、必要なデータに対してLLMによる評価を
開始してください。」）
  案A: 駅間停車の見込みは「所定（30秒・遅れていれば45秒・指令の時間）＋観測した延び」（v19 までは最大60秒）。延びを観測して追いつく見込みに
       なったら、その時点で惰行（観測した遅延の規則）。stop_forecast_ymulti.fields_from_raw
  案C: 後続がいて到着間隔がそろう着時刻（定刻＋目標の遅れ）が定刻より5秒以上遅いとき、判断の時点から惰行を続けても目標の着時刻から3秒以上
       遅れないなら 惰行0.9・力行0.3・制動0.2（目標より早く着かない）。rule_reward_ymulti.balance_case
  案B: 信号（CBTC）が先行で下がっているとき、信号に従って減速（制動0.9）・信号のすぐ下は惰行0.9・先行がまだ次駅を発車していないあいだは
       信号が今の速度＋10km/h 未満なら力行し直さない（力行0.2）。信号を+0.5km/h 超えたら制動0.5・惰行0.2・力行0.0。
       ノコギリ運転の「信号現示の低下への対応」は減速する側の切り替えだけ。rule_reward_ymulti.signal_follow_case

出力: 評価用csv_Yamagata_v20/（評価ランナーはファイル名の順に処理する。重要な順）
  01_案C_到着間隔.csv          後続がいて案C が当たる状態と境目（判断の時点から惰行を続けると目標の着時刻から3〜8秒遅れる）
  02_案A_駅間停車の見込み.csv   v20 の見込みで団子運転の帯・観測した遅延の規則が当たる状態と、v19 では帯だったが v20 では帯が外れる状態
  03_案B_信号に従う.csv         案B が当たる状態（信号との差・制動している途中か）と、信号を+0.5km/h 超えた状態
  04_基準変更_v20.csv           学習データのうち v20 で規則の値が0.15以上動く行と、v20 の矛盾の判定で新しく矛盾になる行（元の run_id に "04__"。
                                 互いに離れた順に並べたので、途中で止めても偏らない）
  参考/                         状態の一覧（v19 と v20 のルール報酬）・区分の表・シナリオの一覧
状態は、先行の団子・先行65/50（突発的な遅延0・15・30秒）・後続ありのシナリオ（試算と同じ101本）を v20 のルール貪欲・標準運転・v_std+10km/h まで
加速（信号に近づく）・v_std−5km/h に沿う で走らせたものと、学習中の DQN（20261105142901_split）と前の DQN（20261103004057_split）のテストの再生から集め、
区分ごとに √件数で配って、学習データから遠い順・互いに離れた順に選ぶ（各状態で許される3ノッチの組）。

    cd /home/haru1/apex-train
    uv run python v20_staging/generate_eval_csv_v20_ymulti.py --plan              # 件数だけ（候補は coverage_ymulti/candidates_v20.pkl に控える）
    uv run python v20_staging/generate_eval_csv_v20_ymulti.py --reuse-candidates  # 書き出す
    uv run python v20_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v20 --out-dir 評価済ログ_Yamagata_v20 --dry-run
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""              # GPU は使わない（学習中の DQN の学習器と取り合わない）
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

OUT_DIR = "評価用csv_Yamagata_v20"
DQN_JOBS_DEFAULT = [("20261105142901_split", [6000, 6500, 7000, 7500]), ("20261103004057_split", [34500, 37400])]
C_, P_, B_ = COV.C_, COV.P_, COV.B_
NM = {C_: "惰行", P_: "力行", B_: "制動"}
FILES = {"C": "01_案C_到着間隔.csv", "A": "02_案A_駅間停車の見込み.csv", "B": "03_案B_信号に従う.csv",
         "01": "04_基準変更_v20.csv"}
LABEL_COLS = ("reward", "reason", "llm_mode", "checks", "llm_raw", "eval_seconds", "prompt_version", "除外理由", "世代", "_src")


def _f(r, k, default=0.0):
    return rf._f(r, k, default)


# =============================================================================
# 04 学習データのうち v20 で基準が変わる行・新しく矛盾になる行
# =============================================================================
def _parts_chunk(df):
    # 学習データ置き場の行は、作り直しのときに今の形（v13 の乖離・v17 の見込み・v18 のモード）に直してあるので、v13 以降の行として比べる
    p = PV.changed_in_v20_parts(df, gen="v19")
    return pd.DataFrame({k: v.values for k, v in p.items()}, index=df.index)


def _contra_chunk(df):
    e = df.copy()
    run = pd.to_numeric(e["is_dwelling"], errors="coerce").fillna(0) < 0.5
    e.loc[run, "mode"] = [rf.decide_mode(dict(r)) for r in e[run].to_dict("records")]
    cp = LC.contradiction_parts(e)
    return pd.DataFrame({k: v.reindex(df.index).values for k, v in cp.items()}, index=df.index)


def rows_01(workers=8):
    fs = sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")))
    d = pd.concat([pd.read_csv(f, low_memory=False, encoding="utf-8-sig").assign(_src=os.path.basename(f)) for f in fs],
                  ignore_index=True)
    chunks = [d.iloc[i::workers * 2] for i in range(workers * 2)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = pd.concat(list(ex.map(_parts_chunk, chunks))).reindex(d.index)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        cres = pd.concat(list(ex.map(_contra_chunk, chunks))).reindex(d.index)
    ch = pd.Series(False, index=d.index)
    why = pd.Series("", index=d.index)
    for k in res.columns:
        m = res[k].fillna(False).astype(bool)
        why[m & (why == "")] = k
        ch |= m
    con = pd.Series(False, index=d.index)
    for k in cres.columns:
        m = cres[k].fillna(False).astype(bool)
        if not ("v20" in k or "信号現示" in k):
            continue                                  # v20 で新しく足した判定（案B・案C）だけを「新しく矛盾」とする
        why[m & (why == "")] = "v20 の矛盾: " + k
        con |= m
    sel = d[ch | con].copy()
    sel["cov_stratum"] = why[ch | con]
    out = []
    for r in sel.to_dict("records"):
        q = {k: v for k, v in r.items() if k not in LABEL_COLS}
        q["run_id"] = "04__" + re.sub(r"^\d\d__", "", str(r.get("run_id", "")))
        out.append(q)
    print(f"[04] 学習データ {len(d):,} 行のうち 基準変更 {int(ch.sum()):,}・新しく矛盾 {int((con & ~ch).sum()):,} → {len(out):,} 行")
    print("     " + pd.Series(why[ch | con]).value_counts().to_string().replace("\n", "\n     "))
    return out


# =============================================================================
# 01〜03 新しい状態
# =============================================================================
def scenarios():
    """(名前, reset の引数)。試算（slowfwd_experiment_ymulti/v20案_20261105）と同じ101本。"""
    with contextlib.redirect_stdout(io.StringIO()):
        import slowfwd_experiment_ymulti as SX
        import apex_ymulti as AX
    out = [(n, kw) for n, _k, kw in SX.scenarios()]
    for ci in (32, 34, 36):
        tc = AX.TEST_CASES[ci]
        out.append((tc["desc"], dict(tc["kw"])))
    return out


POLICIES = {"ルール貪欲v20": lambda env, st: CK.rule_greedy(env, st),
            "標準運転": lambda env, st: SP.follow_action(env, st),
            "v_std+10km/h まで加速": lambda env, st: SP.follow_action(env, st, 10.0),
            "v_std−5km/h に沿う": lambda env, st: SP.follow_action(env, st, -5.0)}


def build_jobs(dqn_jobs):
    jobs = [("pol", name, post) for name, _kw in scenarios() for post in POLICIES]
    for run, cycles in dqn_jobs:
        for cyc in cycles:
            for p in sorted(glob.glob(os.path.join("data_ymulti", run, f"{cyc}_*_meta.json")),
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
            a = V8.safe(env, COV.NOTCH[nt])
            _o, _r, done = env.step(a)
            if done:
                break
        return
    _, name, post = job
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(**scen[name])
    st, pol = {"braking": False}, POLICIES[post]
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


def _values19(raw):
    """v19 の控え（_frozen_v19）のルール報酬・モード・帯（帯の列は外して、その行の最大60秒の見込みだけで決める）。"""
    sf19, rf19, rr19 = PV._frozen_v19()
    q = PV._current_form(raw, "v20")
    for k in ("fc_band_on", "fc_band_top", "fc_band_low", "fc_band_ver"):
        q.pop(k, None)
    sf19.upgrade_row_v16(q)
    m = rf19.decide_mode(dict(q))
    return float(rr19.evaluate(dict(q), mode=m)), m, bool(sf19.band_from_raw(dict(q))[0])


def probe(env):
    """許される各ノッチを1歩試す。返り値 [(ノッチ, 生の状態, v20 の値, v19 の値, v20 のモード, v19 の帯)]"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    out = []
    for b in (C_, P_, B_):
        if forb[b]:
            continue
        env.restore(snap)
        env.step(b)
        raw = G17B._slim(dict(env.last_raw_state))
        v20 = float(RR.evaluate(dict(raw)))
        v19, _m19, band19 = _values19(raw)
        out.append((b, raw, v20, v19, rf.decide_mode(dict(raw)), band19))
    env.restore(snap)
    return out


def _gap_band(gap):
    return "差1km/h未満" if gap < CFG.SIGNAL_FOLLOW_KMH else ("差1〜3km/h" if gap < CFG.SIGNAL_NEAR_KMH else "差3〜10km/h")


def _late_band(late):
    if late == float("inf"):
        return "届かない"
    return "目標より5秒以上早い" if late < -5 else ("目標より0〜5秒早い" if late < 0 else "目標から0〜3秒遅い")


def classify(tr):
    """この判断点の区分（入れなければ None）。判定は惰行を試した行（無ければ最初の行）で行う（案B・案C は判断の時点の値で判定するので、
    3ノッチの行で同じ局面になる）。"""
    if len(tr) < 2:
        return None
    t = next((x for x in tr if x[0] == C_), tr[0])
    raw, m20, band19 = t[1], t[4], t[5]
    phase = RR._s(raw, "phase")
    if phase.startswith(("駅停車完了", "駅出発直後")):
        return None
    ph = "巡航" if phase.startswith("巡航") else "減速"
    sec = int(_f(raw, "section"))
    sg = RR.signal_follow_case(raw)
    if sg is not None:
        gap = _f(raw, "signal_speed") - RR.pre_step_speed(raw)
        leg = "制動している途中" if RR.recovery_leg(raw) == "ブレ" else "そのほか"
        return f"B|{_gap_band(gap)}|{leg}"
    speed, sig = _f(raw, "current_speed"), _f(raw, "signal_speed")
    if RR.signal_lowered(raw) and sig + 0.5 < speed <= sig + 2.0:
        return "B|信号を0.5km/h超え"
    fc = RR.forecast_case(raw)
    if fc is not None:
        if RR.observed_delay_case(raw) is not None:
            return f"A|観測した遅延|区間{sec}"
        return f"A|帯|区間{sec}"
    st = RR.fc_state(raw)
    if band19 and st is not None and st[0] and not RR.band_state(raw)[0]:
        return f"A|帯が外れた（v19は帯）|区間{sec}|{ph}"
    bal = RR.balance_case(raw, m20)
    tgt = rf.recovery_target_delay(raw)
    if bal is not None:
        late = RR.projected_coast_delay_pre(raw) - tgt
        return f"C|{_late_band(late)}|{ph}"
    if (tgt >= CFG.BALANCE_MIN_TARGET_S and RR._effective_mode(raw, m20) in ("normal", "spacing")
            and phase.startswith(("巡航", "次駅への減速")) and _f(raw, "delta_stop_eff", 1e9) > 15.0):
        late = RR.projected_coast_delay_pre(raw) - tgt
        if CFG.BALANCE_SLACK_S < late <= CFG.BALANCE_SLACK_S + 5.0:
            return f"C|境目（目標から3〜8秒遅い）|{ph}"
    return None


def _quick(raw0):
    """試す前のふるい（重い probe を減らす）。1歩前の行で、案A・案B・案C のどれかに関わりそうか。"""
    if not raw0 or float(raw0.get("is_dwelling") or 0) >= 0.5:
        return False
    ph = str(raw0.get("phase", ""))
    if ph.startswith(("駅停車完了", "駅出発直後")):
        return False
    try:
        sig, lim, spd = float(raw0.get("signal_speed") or 0), float(raw0.get("speed_limit") or 0), float(raw0.get("current_speed") or 0)
    except (TypeError, ValueError):
        return False
    if 0 < sig < lim - 1.0 and spd >= CFG.SIGNAL_MIN_KMH - 3.0 and sig - spd < CFG.SIGNAL_REPOWER_KMH + 3.0:
        return True
    try:
        if float(raw0.get("fc_dep_nom") or 0) > 0:
            return True
    except (TypeError, ValueError):
        pass
    return rf.extract_backward_info(str(raw0.get("backward_info", "")))[0] >= 0.5 and rf.recovery_target_delay(raw0) >= CFG.BALANCE_MIN_TARGET_S - 2


def _collect_chunk(items):
    scen = dict(scenarios())
    env = G17B._make_env("rough")
    cands = []
    for ji, job in items:
        states = []

        def on_state(k, env=env, states=states):
            if k % 2:
                return                       # 2歩おき
            if not _quick(env.last_raw_state):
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
    scen = dict(scenarios())
    env = G17B._make_env("rough")
    out = []
    for ji, job, ks in items:
        def on_state(k, ks=ks, ji=ji):
            if k in ks:
                out.append((ji, k, probe(env), float(env.position)))
        walk(env, job, scen, on_state)
    return out


def rows_from(job, k, trial, stratum, tag):
    rows = []
    for b, raw, v20, v19, _m20, _b19 in trial:
        r = dict(raw)
        r["run_id"] = f"v20_{tag}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = stratum
        r["_v20"], r["_v19"] = v20, v19
        rows.append(r)
    return rows


def reference_table(rows):
    out = []
    for r in rows:
        q = {k: v for k, v in r.items() if not k.startswith("_")}
        tgt = rf.recovery_target_delay(q)
        late = RR.projected_coast_delay_pre(q) - tgt if q.get("phase") else float("nan")
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": q.get("current_notch"),
                    "モード": rf.decide_mode(dict(q)), "v20のルール報酬": round(float(r.get("_v20", RR.evaluate(dict(q)))), 3),
                    "v19のルール報酬": (round(float(r["_v19"]), 3) if r.get("_v19") is not None else ""),
                    "フェーズ": str(q.get("phase", ""))[:8], "速度": round(_f(q, "current_speed"), 2), "v_std": round(_f(q, "v_std"), 2),
                    "信号": round(_f(q, "signal_speed"), 1), "目標の遅れ[s]": round(tgt, 1),
                    "判断の時点から惰行したときの目標からの遅れ[s]": (round(late, 1) if late == late and late != float("inf") else late),
                    "通算の遅れ[s]": round(_f(q, "total_delay"), 1), "駅まで[m]": round(_f(q, "dist_to_next_station"), 0),
                    "区間": int(_f(q, "section"))})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="v20（案A・案C・案B）の評価用CSVを作る（v20_staging から動かす）")
    ap.add_argument("--states-c", type=int, default=75, help="01 案C の状態の数（1状態あたり3行まで）")
    ap.add_argument("--states-a", type=int, default=70, help="02 案A の状態の数")
    ap.add_argument("--states-b", type=int, default=60, help="03 案B の状態の数")
    ap.add_argument("--max-01", type=int, default=600, help="04 基準変更の行の上限（互いに離れた順に選ぶ。0 なら全部）")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    ap.add_argument("--skip-01", action="store_true", help="04 基準変更を数えない（新しい状態だけ確かめるとき）")
    a = ap.parse_args()
    t0 = time.time()
    r01 = [] if a.skip_01 else rows_01(a.workers)

    cand_path = os.path.join("coverage_ymulti", "candidates_v20.pkl")
    saved = joblib.load(cand_path) if a.reuse_candidates and os.path.exists(cand_path) else None
    if isinstance(saved, dict) and "jobs" in saved:
        jobs, cands = saved["jobs"], saved["cands"]
        print(f"前回集めた候補を使います: {len(cands):,} 状態（{saved.get('made', '')}）")
    else:
        jobs, cands = build_jobs(DQN_JOBS_DEFAULT), []
        print(f"シナリオ {len(scenarios())} 本 × 走らせ方 {len(POLICIES)}・DQN の再生 {sum(j[0] == 'dqn' for j in jobs)} 本 / 並列 {a.workers}",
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
    picks, tabs = {"A": [], "B": [], "C": []}, {}
    for grp, want in (("C", a.states_c), ("A", a.states_a), ("B", a.states_b)):
        sub_all = np.where(cd["cat"].str.startswith(grp + "|").values)[0]
        if len(sub_all) == 0:
            tabs[grp] = pd.DataFrame()
            continue
        strata = cd["cat"].values[sub_all]
        counts = pd.Series(strata).value_counts()
        q = V8.alloc_sqrt(counts, want, floor=1)
        q = np.minimum(q, counts.reindex(q.index)).astype(int)     # 候補の数は超えない
        for s, qq in q.items():
            if qq <= 0:
                continue
            sub = sub_all[strata == s]
            # DQN が通った状態を少し優先し、v19 と v20 の値の差が大きい状態を優先する（学習データからの遠さに上乗せ）
            seed = d_train[sub] + 0.5 * (cd["src"].values[sub] == "dqn") + cd["gap"].values[sub]
            sel = farthest_points(Xs[sub], int(qq), seed)
            picks[grp] += [(int(sub[j]), s) for j in sel]
        tabs[grp] = pd.DataFrame({"候補": counts, "選ぶ": q}).fillna(0).astype(int).sort_values("選ぶ", ascending=False)
        print(f"\n[{FILES[grp]}] 候補 {len(sub_all):,} 状態（DQN の再生 {int((cd['src'].values[sub_all] == 'dqn').sum()):,}）")
        print(tabs[grp].to_string())
    if r01 and a.max_01 and len(r01) > a.max_01:
        # 互いに離れた順に並べて上限まで（学習から外れるだけの行も、新しい状態の評価で埋まる）
        X1 = sc.transform(np.vstack([rf.state_vector(r, cols) for r in r01]))
        order = farthest_points(X1, a.max_01, np.zeros(len(r01)))
        print(f"[04] 基準変更 {len(r01):,} 行のうち、互いに離れた順に {len(order):,} 行を書く（残りは学習から外れる）")
        r01 = [r01[i] for i in order]
    if a.plan:
        print(f"\n（{time.time() - t0:.0f} 秒）")
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    wantk = defaultdict(dict)
    for grp, lst in picks.items():
        for i, s in lst:
            wantk[int(cd.at[i, "ji"])][int(cd.at[i, "k"])] = (i, s, grp)
    items = [(ji, jobs[ji], set(ks)) for ji, ks in sorted(wantk.items())]
    got = {}
    for part in G17B._pool_map(_variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
        for ji, k, trial, pos in part:
            got[(ji, k)] = (trial, pos)
    states = {"A": [], "B": [], "C": []}
    miss = moved = 0
    for ji, ks in wantk.items():
        for k, (i, s, grp) in ks.items():
            trial, pos = got.get((ji, k), (None, None))
            if not trial:
                miss += 1
                continue
            if abs(pos - float(cd.at[i, "pos"])) > 1e-6:
                moved += 1
                continue
            rs = rows_from(jobs[ji], k, trial, s, grp)
            rep = next((r for r in rs if r["run_id"].endswith("__C")), rs[0])
            states[grp].append((rep, rs))
    if miss or moved:
        print(f"作り直せなかった状態 {miss}・位置が食い違った状態 {moved}（どちらも書かない）")
    total = 0
    for grp in ("C", "A", "B"):
        st = G17.order_states(states[grp]) if len(states[grp]) > 2 else states[grp]
        rows = [r for _s0, rs in st for r in rs]
        print(f"[{FILES[grp]}] {len(st)} 状態・{len(rows):,} 行", flush=True)
        if not rows:
            continue
        V8.write_rows(a.out_dir, FILES[grp], [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
        reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FILES[grp]}"), index=False, encoding="utf-8-sig")
        if len(tabs.get(grp, [])):
            tabs[grp].to_csv(os.path.join(a.out_dir, "参考", f"区分の表_{FILES[grp]}"), encoding="utf-8-sig")
        total += len(rows)
    if r01:
        V8.write_rows(a.out_dir, FILES["01"], r01)
        reference_table(r01).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FILES['01']}"), index=False, encoding="utf-8-sig")
        total += len(r01)
    pd.DataFrame([{"シナリオ": n, **{k: v for k, v in kw.items()}} for n, kw in scenarios()]).to_csv(
        os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False, encoding="utf-8-sig")
    print(f"合計 {total:,} 行 → {a.out_dir}/（{time.time() - t0:.0f} 秒）")


if __name__ == "__main__":
    main()
