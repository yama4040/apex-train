# -*- coding: utf-8 -*-
"""
v12（2026-10-23・利用者の判断）で必要になる LLM 評価用CSVを作る（設計メモ §10.53）。

v12 の規則（利用者の判断）
  ・後続列車がいて遅延回復モードが成立しているとき、後続のことを考えて遅れを取り戻す必要があるかを LLM が判断する
    （必要がなければ通常運転として評価する。材料として「遅れをすべて取り戻したときの乖離の見込み」を状況欄に示す）
  ・エピソードが失敗で終わる操作は LLM が評価する（状況欄に失敗の理由と、ほかのノッチなら避けられたかを示す）

出力: 評価用csv_Yamagata_v12/（評価ランナーはファイル名の順に処理する）
  01_失敗で終わる操作.csv            失敗した歩の1歩前の状態で、許される各ノッチを1歩進めた行（失敗した行には episode_result と
                                      fail_avoidable〔ほかのノッチなら避けられたか〕が入る）。失敗は次の走り方と、DQN のテスト走行の失敗の再生で作る
                                        ホームで止まったまま（羽前成田・白兎）／駅の途中で止まる／先行の停車延長で惰行したまま駅間で止まる／
                                        極低速で這う（停滞）／駅から発車しない
  02_後続がいるときの遅延回復.csv    後続列車がいて遅延回復が成立している走行中の状態（3ノッチの組）。「遅れをすべて取り戻したときの乖離の見込み」の帯
                                      × 区間 × フェーズに配り、区分の中では互いに離れた順に選ぶ。走らせ方は標準運転・遅延回復の理想・ルール貪欲と、
                                      DQN の後続ありのテスト走行の再生
  03_v12で基準が変わった行.csv        学習データのうち v12 で基準が変わった行（prompt_versions_ymulti.changed_in_v12。run_id に番号を付けただけなので、
                                      同じ状態の古いラベルと置き換わる）
  参考/  状態の一覧（v12 のルール報酬・失敗・乖離の見込み）

使い方:
    uv run python generate_eval_csv_v12_ymulti.py --plan    # 候補の数だけ
    uv run python generate_eval_csv_v12_ymulti.py           # 書き出す
"""
import os
import io
import json
import glob
import math
import argparse
import contextlib
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config_ymulti as CFG
import reward_features_ymulti as rf
import rule_reward_ymulti as RR
import standard_policy_ymulti as SP
import prompt_versions_ymulti as PV
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
import generate_eval_csv_v10_ymulti as V10
from generate_eval_csv_visited_ymulti import farthest_points, available_cycles

OUT_DIR = "評価用csv_Yamagata_v12"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261022153520_split")
STOP_MODE = "rough"
C_, P_, B_ = COV.C_, COV.P_, COV.B_
_num = V10._num
f_tr = CFG.f_train_csv
FWD = {"f_train_csv": f_tr(65, 30, 30), "headway": 120.0}
BASE = [("Sim1", {}), ("Sim2_d30", {"delay": 30.0}), ("Sim5_b0", {**FWD, "backward_delay": 0.0}),
        ("Sim5_b120", {**FWD, "backward_delay": 120.0}), ("Sim3_v65_hw120_c30", dict(FWD)),
        ("Sim3_v50_hw150_c30", {"f_train_csv": f_tr(50, 30, 30), "headway": 150.0})]
PROJ_BANDS = [(-1e9, -90.0, "見込み−90秒より負"), (-90.0, -45.0, "見込み−90〜−45秒"), (-45.0, 0.0, "見込み−45〜0秒"),
              (0.0, 1e9, "見込み0秒以上")]


def _make_env():
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=STOP_MODE)


# =============================================================================
# 01: 失敗で終わる操作
# =============================================================================
def _sec_frac(env):
    """今の区間の中での位置（0〜1）。"""
    a, b = env.departure_station["position"], env.arrival_station["position"]
    return (env.position - a) / max(b - a, 1e-9)


def pol_stall_start(env, st):
    """起点（羽前成田）のホームで止まったまま（発車したのに走り出さない）。"""
    return B_


def pol_stall_mid(env, st):
    """白兎まで標準運転、発車予定に発車し、白兎のホームで止まったまま。"""
    if env.is_dwelling:
        st["braking"] = False
        dt = CFG.DWELL_TIME_STEP
        sd = env.sched_departure[env.dwell_station_index]
        plan = max(sd if sd is not None else 0.0, env.t - env.dwell_elapsed + CFG.STD_DWELL)
        st["left"] = env.t + dt >= plan - 1e-6 and env.dwell_elapsed + dt >= CFG.STD_DWELL
        return P_ if st["left"] else B_
    if env.section == 1:
        return B_
    return SP.follow_action(env, st)


def pol_midstop(sec, frac):
    """区間 sec の frac の位置で止まるまで制動し、止まったまま（駅の途中で止まる）。"""
    def pol(env, st):
        if env.is_dwelling:
            return SP.follow_action(env, st)
        if env.section == sec and (st.get("stop") or _sec_frac(env) >= frac):
            st["stop"] = True
            return B_
        return SP.follow_action(env, st)
    return pol


def pol_crawl(sec, frac):
    """区間 sec の frac の位置から、1〜2km/h で這う（停滞）。"""
    def pol(env, st):
        if env.is_dwelling:
            return SP.follow_action(env, st)
        if env.section == sec and (st.get("crawl") or _sec_frac(env) >= frac):
            st["crawl"] = True
            if env.speed > 2.0:
                return B_
            return P_ if env.speed < 1.0 else C_
        return SP.follow_action(env, st)
    return pol


def pol_never_depart(env, st):
    """白兎まで標準運転し、白兎から発車しない（駅から発車しない）。"""
    if env.is_dwelling:
        return B_
    return SP.follow_action(env, st)


def pol_coast_stop(env, st):
    import check_reward_sanity_ymulti as S
    return S.overstay_policy("coast_stop")(env, st)


def fail_jobs():
    jobs = []
    for name, kw in BASE:
        jobs.append((f"ホームで止まる_羽前成田__{name}", kw, pol_stall_start))
        jobs.append((f"ホームで止まる_白兎__{name}", kw, pol_stall_mid))
        for sec in (0, 1):
            for frac in (0.3, 0.6, 0.85):
                jobs.append((f"駅の途中で止まる_区間{sec}_{frac}__{name}", kw, pol_midstop(sec, frac)))
        jobs.append((f"這う_区間0_0.4__{name}", kw, pol_crawl(0, 0.4)))
        jobs.append((f"這う_区間1_0.5__{name}", kw, pol_crawl(1, 0.5)))
        jobs.append((f"発車しない_白兎__{name}", kw, pol_never_depart))
    for b, c, hw, nm in ((30, 300, 120, "蚕桑300秒"), (30, 420, 120, "蚕桑420秒"), (300, 30, 120, "白兎300秒"), (420, 30, 90, "白兎420秒")):
        jobs.append((f"惰行で駅間に止まる__先行が{nm}", {"f_train_csv": f_tr(65, b, c), "headway": float(hw)}, pol_coast_stop))
    return jobs


def run_until_failure(env, kw, policy, max_steps=8000):
    """走らせて、失敗した歩の1歩前の環境（スナップショット）と歩の番号を返す（失敗しなければ None）。"""
    env.reset(**kw)
    st = {}
    for k in range(max_steps):
        snap = env.snapshot()
        a = V8.safe(env, policy(env, st))
        _o, _r, done = env.step(a)
        if done:
            return (snap, k) if env.failed else (None, k)
    return None, max_steps


def dqn_failure_snapshots(env, run, cycles):
    """DQN のテスト走行のうち失敗したものを記録どおり再生し、失敗した歩の1歩前の環境を返す。"""
    out = []
    for c in cycles:
        for mp in sorted(glob.glob(os.path.join(run, f"{c}_*_meta.json"))):
            m = json.load(open(mp, encoding="utf-8"))
            if not m.get("failed"):
                continue
            log = pd.read_csv(mp[:-len("_meta.json")] + ".csv", low_memory=False, usecols=["current_notch", "position"])
            env.reset(**m.get("kw", {}))
            snap, ok = None, True
            for row in log.itertuples(index=False):
                snap = env.snapshot()
                _o, _r, done = env.step(COV.NOTCH[row.current_notch])
                if abs(env.last_raw_state["position"] - row.position) > 1e-6:
                    ok = False
                    break
                if done:
                    break
            if ok and env.failed and snap is not None:
                out.append((f"DQN_{os.path.basename(run)}__c{c}__{m['desc']}", snap))
    return out


def failure_variants(env, name, snap):
    """失敗した歩の1歩前の状態で、許される各ノッチを1歩進めた行。失敗した行に fail_avoidable を書く。"""
    env.restore(snap)
    forb = list(env.forbidden_action)
    trial = [B_, P_] if env.is_dwelling else [C_, P_, B_]
    rows = []
    for b in trial:
        if forb[b]:
            continue
        env.restore(snap)
        env.step(b)
        raw = dict(env.last_raw_state)
        raw["_failed"] = bool(env.failed)
        raw["run_id"] = f"v12F__{name}__{COV.TAG[b]}"
        rows.append(raw)
    env.restore(snap)
    avoidable = any(not r["_failed"] for r in rows)
    for r in rows:
        if r["_failed"]:
            r["fail_avoidable"] = "避けられた" if avoidable else "避けられなかった"
        kind = rf.failure_type(r) if r["_failed"] else "失敗しない"
        r["cov_stratum"] = f"F|{rf.failure_type([x for x in rows if x['_failed']][0]) if any(x['_failed'] for x in rows) else '?'}|{kind}"
    return rows


# =============================================================================
# 02: 後続列車がいるときの遅延回復
# =============================================================================
def recovery_scenarios():
    sc = []
    for d in (20.0, 40.0, 70.0):
        for bd in (0.0, 40.0, 80.0, 150.0):
            for hw in (120.0, 150.0):
                sc.append((f"R_d{int(d)}_bw{int(bd)}_hw{int(hw)}", {"delay": d, "f_train_csv": f_tr(65, 30, 30), "headway": hw,
                                                                     "backward_delay": bd}))
    return sc


def recovery_jobs(dqn_run, cycles):
    jobs = [("pol", pol, "on_time", sname) for sname, _ in recovery_scenarios() for pol in ("std", "recover", "greedy")]
    if dqn_run and os.path.isdir(dqn_run):
        for c in cycles:
            for mp in sorted(glob.glob(os.path.join(dqn_run, f"{c}_*_meta.json"))):
                m = json.load(open(mp, encoding="utf-8"))
                if m.get("kw", {}).get("backward_delay") is not None:
                    jobs.append(("dqn", os.path.basename(os.path.normpath(dqn_run)), c, int(m["case"])))
    return jobs


def proj_band(r):
    p = RR.projected_deviation_after_recovery(r)
    return next(lab for lo, hi, lab in PROJ_BANDS if lo <= p < hi)


def recovery_stratum(r):
    ph = str(r.get("phase", ""))[:4]
    return f"R|{proj_band(r)}|区間{int(_num(r, 'section'))}|{ph}"


def collect_recovery(env, jobs, scenarios):
    cands = []
    for ji, job in enumerate(jobs):
        last = [-1e9]

        def after(k, a, ji=ji, last=last):
            r = env.last_raw_state
            if not RR.backward_recovery_choice(r) or env.t - last[0] < 3.0 - 1e-9:
                return
            last[0] = env.t
            cands.append((ji, k, dict(r)))
        V10.walk(env, job, scenarios, after=after)
    return cands


def recovery_variants(env, jobs, scenarios, want):
    """選んだ状態（ジョブ番号 → {歩: 区分}）の直前まで作り直し、許される各ノッチを1歩進めた行。"""
    out = []
    for ji, ks in sorted(want.items()):
        job = jobs[ji]

        def before(k, ks=ks, job=job):
            if k not in ks:
                return
            snap = env.snapshot()
            forb = list(env.forbidden_action)
            for b in (C_, P_, B_):
                if forb[b]:
                    continue
                env.restore(snap)
                env.step(b)
                raw = dict(env.last_raw_state)
                raw["run_id"] = f"v12R__{V10.job_tag(job)}__k{k}__{COV.TAG[b]}"
                raw["cov_stratum"] = ks[k]
                raw["_key"] = (ji, k)
                out.append(raw)
            env.restore(snap)
        V10.walk(env, job, scenarios, before=before)
    return out


# =============================================================================
# 03: v12 で基準が変わった行
# =============================================================================
def changed_rows():
    from refresh_train_data_ymulti import state_key
    out, seen = [], set()
    for p in sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))):
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
        if d.empty:
            continue
        m = PV.changed_in_v12(d)
        for r in d[m.values].to_dict("records"):
            k = state_key(r)
            if k in seen:
                continue
            seen.add(k)
            q = dict(r)
            q["run_id"] = "03__" + str(q.get("run_id", ""))
            q["cov_stratum"] = f"C|後続がいるときの遅延回復の選択|{os.path.basename(p)}"
            out.append(q)
    return out


def reference_table(rows):
    out = []
    for r in rows:
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": r.get("current_notch"),
                     "v12のルール報酬": round(RR.evaluate(r), 3), "失敗": rf.failure_reason(r), "避けられたか": r.get("fail_avoidable", ""),
                     "モード": rf.decide_mode(r), "後続がいる遅延回復": bool(RR.backward_recovery_choice(r)),
                     "取り戻したときの乖離の見込み": round(RR.projected_deviation_after_recovery(r), 0) if RR.backward_recovery_choice(r) else "",
                     "速度": round(_num(r, "current_speed"), 1), "駅まで[m]": round(_num(r, "dist_to_next_station"), 0),
                     "遅れ[s]": round(_num(r, "total_delay"), 0), "後続の遅れ[s]": r.get("backward_train_delay"),
                     "乖離[s]": round(_num(r, "headway_deviation"), 0), "停車中": _num(r, "is_dwelling") >= 0.5})
    return pd.DataFrame(out)


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="v12（後続がいるときの遅延回復の選択・失敗で終わる操作）の評価用CSVを作る")
    ap.add_argument("--recovery-states", type=int, default=80, help="02 で選ぶ状態の数（3ノッチの組）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=None, help="DQN のテスト走行のサイクル（既定は最新の10回）")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    env = _make_env()
    cycles = a.dqn_cycles or (available_cycles(a.dqn_run)[-10:] if os.path.isdir(a.dqn_run) else [])

    # --- 01 失敗 ---
    rows_f, n_fail_jobs = [], 0
    for name, kw, pol in fail_jobs():
        snap, _k = run_until_failure(env, kw, pol)
        if snap is None:
            continue
        n_fail_jobs += 1
        rows_f += failure_variants(env, name, snap)
    dq = dqn_failure_snapshots(env, a.dqn_run, cycles) if cycles else []
    # 同じ失敗の状態（同じテストケースの同じ失敗）が続く回は1つにまとめる
    seen = set()
    for name, snap in dq:
        env.restore(snap)
        key = (name.split("__")[-1], round(env.t), round(env.position, 4))
        if key in seen:
            continue
        seen.add(key)
        rows_f += failure_variants(env, name, snap)
    # 特徴量が同じ行は1つに
    if rows_f:
        X = np.round(rf.build_state_matrix(pd.DataFrame(rows_f))[0], 5)
        _u, first = np.unique(X, axis=0, return_index=True)
        rows_f = [rows_f[i] for i in sorted(first)]
    print(f"01 失敗で終わる操作: 決まった走り方で失敗 {n_fail_jobs} 本・DQN の失敗 {len(dq)} 本（重なりを除いて {len(seen)}）→ {len(rows_f)} 行")
    print("   ", pd.Series([r["cov_stratum"] for r in rows_f]).value_counts().to_dict())

    # --- 02 後続がいるときの遅延回復 ---
    scenarios = dict(recovery_scenarios())
    jobs = recovery_jobs(a.dqn_run, cycles)
    cands = collect_recovery(env, jobs, scenarios)
    cd = pd.DataFrame([r for _, _, r in cands])
    cd["_job"] = [j for j, _, _ in cands]
    cd["_k"] = [k for _, k, _ in cands]
    cd["_raw"] = [r for _, _, r in cands]
    X0 = rf.build_state_matrix(cd.drop(columns=["_raw"]))[0]
    _u, first = np.unique(np.round(X0, 5), axis=0, return_index=True)
    keep = np.sort(first)
    cd, X0 = cd.iloc[keep].reset_index(drop=True), X0[keep]
    cd["_stratum"] = [recovery_stratum(r) for r in cd["_raw"]]
    counts = cd["_stratum"].value_counts()
    q = V8.alloc_sqrt(counts, a.recovery_states, floor=2)
    print(f"02 後続がいるときの遅延回復: 走らせた {len(jobs)} 本・候補 {len(cd):,} 状態")
    print(pd.DataFrame({"候補": counts, "選ぶ": q}).fillna(0).astype(int).to_string())
    rows_c = changed_rows()
    print(f"03 v12 で基準が変わった行: {len(rows_c)} 行")
    if a.plan:
        return
    X = StandardScaler().fit_transform(X0)
    want = defaultdict(dict)
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = np.where(cd["_stratum"].values == s)[0]
        sel = farthest_points(X[sub], int(qq), np.linalg.norm(X[sub] - X[sub].mean(axis=0), axis=1))
        for j in sel:
            i = int(sub[j])
            want[int(cd.at[i, "_job"])][int(cd.at[i, "_k"])] = s
    rows_r = recovery_variants(env, jobs, scenarios, want)
    rows_r = sorted(rows_r, key=lambda r: (str(r["cov_stratum"]), str(r["run_id"])))

    for fname, rr in (("01_失敗で終わる操作.csv", rows_f), ("02_後続がいるときの遅延回復.csv", rows_r),
                      ("03_v12で基準が変わった行.csv", rows_c)):
        V8.write_rows(a.out_dir, fname, rr)
        ref = reference_table(rr)
        ref.to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{fname}"), index=False, encoding="utf-8-sig")
        print(f"  → {fname}: {len(rr)} 行")
    print(f"合計 {len(rows_f) + len(rows_r) + len(rows_c)} 行")


if __name__ == "__main__":
    main()
