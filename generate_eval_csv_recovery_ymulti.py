# -*- coding: utf-8 -*-
"""
遅延回復の局面に絞った LLM 評価用CSVを作る（2026-10-21・利用者の依頼・設計メモ §10.45）。

v9（利用者の判断）で、遅延回復で必要な速度が天井に張り付いているときは「天井ぎりぎり（−1.5km/h）まで加速し、5km/h 程度落ちたら
（−6.5km/h）再度加速する」往復を高く評価するようにした。あわせて、DQN（20261020235321_split）は遅れ60秒のテストで天井近くまで
加速したあと、白兎の約1km手前から48km/h まで惰行していた（再力行すべき局面の惰行。規則は0.2だが報酬NNは0.53〜0.66）。
この局面を報酬NNに覚えさせるため、遅延回復の走り方とそこから外れた走り方が通る状態を集める。

シナリオ: 先行・後続なし（遅れ15・30・45・60・90秒）・先行が離れている（惰行ポイント65・出発間隔120秒。遅れ30・60・90秒）
走らせ方: ①理想の往復（v9 の帯: 天井−1.5km/h まで加速・−6.5km/h で再力行） ②加速しきったら駅まで惰行（DQN の外れ方）
          ③加速を途中でやめる（−4.5km/h まで） ④帯を狭くして頻繁に切り替える（−3.5〜−1.5km/h） ⑤速すぎ（v_std＋5km/h）
          ⑥標準運転 ⑦DQN（--dqn-run）の遅れのあるテストの最後の2サイクルの再生
候補: 走行中で遅延回復が成立し、次駅への減速フェーズでない状態（2秒ごと）。区分は 遅延回復の局面（rule_reward_ymulti.delay_recovery_case。
      維持帯のどちらの途中か・端での切り替えを含む）× 区間 × 列車。区分ごとに√件数で配り（1区分2状態以上）、互いに離れた順に選ぶ。
各状態で許される3ノッチを1歩ずつ試す（禁止のフラグは元の状態で1回だけ取る）。決まった方策は --stop-mode（既定 rough）、DQN の再生は
記録したときのモード。

出力: 評価用csv_Yamagata_v9_recovery/01_遅延回復.csv と 参考/状態の一覧.csv（v9 のルール報酬つき）・参考/区分の表.csv

使い方:
    uv run python generate_eval_csv_recovery_ymulti.py --plan      # 区分の表と件数だけ
    uv run python generate_eval_csv_recovery_ymulti.py             # 書き出す（既定 350行）
"""
import os
import io
import json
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
import check_reward_sanity_ymulti as S
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
from generate_eval_csv_visited_ymulti import farthest_points, available_cycles

OUT_DIR_DEFAULT = "評価用csv_Yamagata_v9_recovery"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261021185307_split")
STOP_MODE = "rough"
C_, P_, B_ = COV.C_, COV.P_, COV.B_
_num = V8._num
SAMPLE_GAP_S = 2.0


def build_scenarios():
    sc = []
    for d in (15, 30, 45, 60, 90):
        sc.append((f"rS_d{d}", {"delay": float(d)}))
    for d in (30, 60, 90):
        sc.append((f"rF_d{d}", {"delay": float(d), "f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0}))
    return sc


POLICIES = {                      # 名前: (維持帯の下端, 上端) または特別な走り方
    "往復": (RR.RECOVERY_BAND_LOW, RR.RECOVERY_BAND_HIGH),
    "加速しきったら惰行": (40.0, RR.RECOVERY_BAND_HIGH),
    "加速を途中でやめる": (RR.RECOVERY_BAND_LOW, 4.5),
    "頻繁に切り替える": (3.5, RR.RECOVERY_BAND_HIGH),
    "速すぎ": "fast",
    "標準運転": "std",
}


def build_jobs(dqn_run, dqn_cycles):
    jobs = [("pol", name, sname) for sname, _kw in build_scenarios() for name in POLICIES]
    if dqn_run and os.path.isdir(dqn_run):
        cfgs = json.load(open(os.path.join(dqn_run, "run_config.json"), encoding="utf-8")).get("test_cases", [])
        cases = [i for i, n in enumerate(cfgs) if str(n).startswith("Sim2_")]
        for c in (dqn_cycles or available_cycles(dqn_run)[-2:]):
            for ci in cases:
                p = os.path.join(dqn_run, f"{c}_{ci}.csv")
                if os.path.exists(p) and os.path.exists(p[:-4] + "_meta.json"):
                    jobs.append(("dqn", os.path.basename(os.path.normpath(dqn_run)), c, ci))
    return jobs


def job_tag(job):
    return f"{job[1]}__{job[2]}" if job[0] == "pol" else f"{job[1]}__c{job[2]}__ci{job[3]}"


def standard_action(env, st):
    """標準運転（加速区間は全力で力行し、その先は v_std に沿う）。"""
    if not env.is_dwelling and env.position < S.STD_ACCEL_END[env.section]:
        return P_
    return SP.follow_action(env, st)


def policy_action(env, st, name):
    if env.is_dwelling:
        st["braking"] = False
        return P_ if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B_
    spec = POLICIES[name]
    if spec == "std":
        return standard_action(env, st)
    if spec == "fast":
        return SP.follow_action(env, st, 5.0)
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B_
    raw = env.last_raw_state or {}
    late = _num(raw, "total_delay") >= 10.0 and not str(raw.get("phase", "")).startswith("次駅への減速")
    if not late:
        return standard_action(env, st)
    low, high = spec
    speed, req, ceil = env.speed, _num(raw, "required_speed"), RR.recovery_ceiling(raw)
    if RR.projected_coast_delay(raw) <= RR.RECOVERY_ONTIME_SLACK_S:
        x = C_
    elif req < ceil - RR.RECOVERY_PIN_TOL or speed < ceil - low:
        x = P_
    elif speed >= ceil - high:
        x = C_
    else:
        x = st.get("last") if st.get("last") in (P_, C_) else P_
    st["last"] = x
    return x


def walk(env, job, scenarios, before=None, after=None, max_steps=20000):
    if job[0] == "dqn":
        return V8.walk(env, job, scenarios, before=before, after=after)
    _, name, sname = job
    env.reset(**scenarios[sname])
    st, done, k = {"braking": False}, False, 0
    while not done and k < max_steps:
        if before:
            before(k)
        a = V8.safe(env, policy_action(env, st, name))
        _o, _r, done = env.step(a)
        if after:
            after(k, a)
        k += 1


def is_candidate(r):
    if _num(r, "is_dwelling") >= 0.5 or str(r.get("phase", "")).startswith(("次駅への減速", "駅停車")):
        return False
    return "delay_recovery" in [m[0] for m in rf.active_modes(r)]


def case_of(r):
    name, _vals = RR.delay_recovery_case(r)
    return name.replace("必要な速度が制限速度に張り付き・", "張付・")


def _make_env(mode):
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=mode)


def job_mode(job):
    if job[0] == "dqn":
        cfg = os.path.join("data_ymulti", job[1], "run_config.json")
        return json.load(open(cfg, encoding="utf-8")).get("stop_mode", "precise") if os.path.exists(cfg) else "precise"
    return STOP_MODE


def _collect_chunk(items):
    scenarios = dict(build_scenarios())
    envs, out = {}, []
    for ji, job in items:
        mode = job_mode(job)
        env = envs.get(mode) or envs.setdefault(mode, _make_env(mode))
        last = {"t": -1e9}

        def after(k, a, ji=ji, env=env, last=last):
            r = env.last_raw_state
            if not is_candidate(r) or env.t - last["t"] < SAMPLE_GAP_S - 1e-9:
                return
            last["t"] = env.t
            out.append((ji, k, case_of(r), dict(r)))
        walk(env, job, scenarios, after=after)
    return out


def _variants_chunk(items):
    scenarios = dict(build_scenarios())
    envs, out = {}, []
    for ji, job, ks in items:
        mode = job_mode(job)
        env = envs.get(mode) or envs.setdefault(mode, _make_env(mode))

        def before(k, ks=ks, job=job, env=env, ji=ji):
            if k not in ks:
                return
            snap = env.snapshot()
            forb = list(env.forbidden_action)          # 禁止のフラグは元の状態で1回だけ取る
            for b in (C_, P_, B_):
                if forb[b]:
                    continue
                env.restore(snap)
                env.step(b)
                raw = dict(env.last_raw_state)
                raw["run_id"] = f"v9r__{job_tag(job)}__k{k}__{COV.TAG[b]}"
                raw["cov_stratum"] = ks[k]
                raw["_key"] = (ji, k)
                out.append(raw)
            env.restore(snap)
        walk(env, job, scenarios, before=before)
    return out


def main():
    global STOP_MODE
    ap = argparse.ArgumentParser(description="遅延回復の局面に絞った LLM 評価用CSVを作る")
    ap.add_argument("--rows", type=int, default=350)
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=None)
    ap.add_argument("--stop-mode", default="rough", choices=["rough", "precise"])
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    STOP_MODE = a.stop_mode
    jobs = build_jobs(a.dqn_run, a.dqn_cycles)
    print(f"停止のモード（決まった方策）: {STOP_MODE} / 走らせる走行 {len(jobs)} 本"
          f"（決まった方策 {sum(j[0] == 'pol' for j in jobs)}・DQN {sum(j[0] == 'dqn' for j in jobs)}）")
    cands = []
    for part in V8._pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, a.workers * 2):
        cands += part
    cd = pd.DataFrame([r for *_x, r in cands])
    cd["_job"] = [x[0] for x in cands]
    cd["_k"] = [x[1] for x in cands]
    cd["_case"] = [x[2] for x in cands]
    cd["_raw"] = [x[3] for x in cands]
    cd = cd.drop_duplicates(["_job", "_k"]).reset_index(drop=True)
    X = rf.build_state_matrix(cd.drop(columns=["_raw"]))[0]
    _u, first = np.unique(np.round(X, 5), axis=0, return_index=True)
    keep = np.sort(first)
    cd = cd.iloc[keep].reset_index(drop=True)
    X = StandardScaler().fit_transform(X[keep])
    cd["_trains"] = [V8.trains_label(r) for r in cd["_raw"]]
    cd["_stratum"] = [f"{c}|区間{int(_num(r, 'section'))}|{t}" for c, r, t in zip(cd["_case"], cd["_raw"], cd["_trains"])]
    print(f"候補 {len(cands):,} 状態 → 特徴量が同じものをまとめて {len(cd):,} 状態")
    counts = cd["_stratum"].value_counts()
    want = int(math.ceil(a.rows / 2.9 * 1.1))
    q = V8.alloc_sqrt(counts, want, floor=2)
    tab = pd.DataFrame({"候補": counts, "選ぶ（削る前）": q}).fillna(0).astype(int).sort_values("選ぶ（削る前）", ascending=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_colwidth", 90)
    print(tab.to_string())
    print(f"区分 {len(tab)} 個・選ぶ状態（削る前）{int(tab['選ぶ（削る前）'].sum())}")
    if a.plan:
        return
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = np.where(cd["_stratum"].values == s)[0]
        Xs = X[sub]
        sel = farthest_points(Xs, int(qq), np.linalg.norm(Xs - Xs.mean(axis=0), axis=1))
        picks += [(int(sub[j]), s, rank) for rank, j in enumerate(sel)]
    keys = {i: (int(j), int(k)) for i, (j, k) in enumerate(zip(cd["_job"], cd["_k"]))}
    want_k = defaultdict(dict)
    for i, s, _rank in picks:
        want_k[int(cd.at[i, "_job"])][int(cd.at[i, "_k"])] = s
    items = [(ji, jobs[ji], ks) for ji, ks in sorted(want_k.items())]
    rows = []
    for part in V8._pool_map(_variants_chunk, items, a.workers, a.workers * 2):
        rows += part
    n0 = len(rows)
    rows, n_drop = V8.trim_rows(rows, picks, a.rows, keys)
    print(f"作った行 {n0:,} → {n_drop} 状態を外して {len(rows):,} 行")
    rows.sort(key=lambda r: (str(r["cov_stratum"]), str(r["run_id"])))
    V8.write_rows(a.out_dir, "01_遅延回復.csv", rows)
    ref = pd.DataFrame([{"run_id": r["run_id"], "区分": r["cov_stratum"], "ノッチ": str(r.get("current_notch"))[:2],
                         "v9のルール報酬": round(RR.evaluate(r, mode="delay_recovery"), 3),
                         "速度": round(_num(r, "current_speed"), 2), "天井": round(RR.recovery_ceiling(r), 1),
                         "required_speed": round(_num(r, "required_speed"), 1),
                         "今惰行したときの遅れ": round(RR.projected_coast_delay(r), 1),
                         "継続": r.get("holding_time"), "直前": str(r.get("prev_notch"))[:2]} for r in rows])
    ref.to_csv(os.path.join(a.out_dir, "参考", "状態の一覧.csv"), index=False, encoding="utf-8-sig")
    tab.to_csv(os.path.join(a.out_dir, "参考", "区分の表.csv"), encoding="utf-8-sig")
    print("局面ごとの行:", ref["区分"].str.split("|").str[0].value_counts().to_dict())


if __name__ == "__main__":
    main()
