# -*- coding: utf-8 -*-
"""
v13（2026-10-26・利用者の判断）の評価用CSV（設計メモ §10.62）。

v13 の規則（利用者の判断）: 先行が停車を延ばしたあと次駅を発車したら、加速して駅に向かってよい。ただし加速しすぎるとすぐ減速に
移らないといけないので、加速する速度は 40〜50km/h 程度（駅が近ければ、力行してから5秒惰行しても制動を始めなくてよい速度まで下げる。
rule_reward_ymulti.reaccel_band）。値は確定（rule_reward_ymulti.after_overstay_reaccel_case）。v12 まではこの局面を LLM が判断しており、
間隔調整（前詰まり）と重なると「前が詰まっているのに加速」と力行を低く付け、DQN が先行の発車後も這い続けた（設計メモ §10.61）。

出力: 評価用csv_Yamagata_v13/（評価ランナーはファイル名の順に処理する）
  01_基準変更_v13.csv      学習データのうち、v13 で基準が変わった行（prompt_versions_ymulti.changed_in_v13_parts の3区分: 再加速・
                           這う規則の範囲〔A案〕・乖離の定義）と、v13 の確定値から大きく外れたラベル（label_checks_ymulti の
                           「停車延長後の再加速の値から大きく外れる」）。元の run_id に "01__" を付けるので、refresh_train_data_ymulti の
                           「同じ状態は最も新しいラベルだけ」で古いラベルと置き換わる。A案（v10）の値と v13 の乖離に直してから書く
  02_v13の新しい状態.csv    再加速の規則に当たる新しい状態。先行が蚕桑（区間1）か白兎（区間0）で標準停車を過ぎても止まるシナリオ
                           （先行の団子・惰行ポイント65km/h の先行。後続は定時かなし）を、10/24 の DQN と同じ道筋（前の駅をダイヤより遅れて発車し、
                           V km/h まで力行して惰行し、先行の停車延長中は v11 の理想どおりに這う）で近づき、先行が発車したあとは
                             band 目安の速度の上限−1km/h まで加速して惰行（v13 の理想）  crawl 這い続ける（10/24 の DQN）
                             over 制限速度−2km/h まで加速（加速しすぎ）               std 標準運転（v_std に沿う）
                             low 目安の下限−8km/h までしか加速しない                    repower 目安の範囲で惰行してから再び力行
                             greedy ルール貪欲（1歩ごとに v13 のルール報酬が最も高いノッチ）
                           で走らせる。DQN のテスト走行（先行の団子の3ケース）の再生も加える。局面（目安より遅い・範囲で加速中・範囲で惰行中・
                           上限以上）× 駅までの距離 × モード × 区間 の区分に √件数で配り、区分の中では学習データから最も遠い状態から始めて
                           互いに離れた順に選ぶ。走行中なので3ノッチ（禁止された行動は除く）
  参考/                    状態の一覧（局面・目安の速度・v13 のルール報酬）・区分の表・シナリオの一覧

使い方:
    uv run python generate_eval_csv_v13_ymulti.py --plan              # 候補の数と配り方だけ（候補は控えに残る）
    uv run python generate_eval_csv_v13_ymulti.py --reuse-candidates  # 書き出す（--states 状態の数・--workers 並列数）
"""
import os
import io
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
import prompt_versions_ymulti as PV
import label_checks_ymulti as LCK
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
import generate_eval_csv_v10_ymulti as V10
import generate_eval_csv_v11_ymulti as V11
from generate_eval_csv_visited_ymulti import farthest_points

OUT_DIR = "評価用csv_Yamagata_v13"
STOP_MODE = "rough"                 # 決まった方策の停止のモード（次の DQN と同じ）。DQN の再生は記録したときのモード
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261024144417_split")
DQN_CYCLES_DEFAULT = (34300, 13300, 4100)
C_, P_, B_ = COV.C_, COV.P_, COV.B_
CHECK_NAME = "停車延長後の再加速の値から大きく外れる"
# 近づき方: (前の駅をダイヤより遅れて発車する秒〔区間1のシナリオだけ〕, 惰行に移る速度 km/h)
APPROACHES = {1: [(0.0, 48.0), (15.0, 48.0), (27.0, 48.0), (27.0, 40.0), (15.0, 55.0), (0.0, 40.0)],
              0: [(0.0, 45.0), (0.0, 55.0), (0.0, 62.0)]}
POSTS = ("band", "crawl", "over", "std", "low", "repower", "greedy")
DIST_BANDS = [(100.0, 200.0), (200.0, 350.0), (350.0, 600.0), (600.0, 1e9)]
# 局面ごとの割合（√件数だけで配ると「目安より遅い」が7割を占め、目安の上限側の境目〔範囲で惰行中・上限以上〕が各10状態前後しか入らない）。
# 候補が足りない局面の残りは「目安より遅い」に回す
CASE_SHARE = {"目安より遅い": 0.50, "範囲で加速中": 0.20, "範囲で惰行中": 0.15, "上限以上": 0.15}


def _f(r, k, default=0.0):
    return rf._f(r, k, default)


# =============================================================================
# シナリオと走らせ方
# =============================================================================
def build_scenarios():
    """(名前, reset引数, 先行が停車を延ばす駅へ向かう自列車の区間)。"""
    out = []
    for v1, v2 in ((50, 40), (45, 35), (55, 45)):
        for hw in (90, 110):
            for db, dc in ((30, 60), (45, 45), (45, 75), (60, 90)):
                for bwd in (0.0, None):
                    kw = {"f_train_csv": CFG.f_train_slow_csv(v1, v2), "headway": float(hw),
                          "forward_dwell": {1: float(db), 2: float(dc)}}
                    if bwd is not None:
                        kw["backward_delay"] = bwd
                    out.append((f"slow{v1}to{v2}_hw{hw}_b{db}_c{dc}_{'bwd0' if bwd is not None else 'nobwd'}", kw, 1))
    for sec, st_idx in ((1, 2), (0, 1)):
        for dw in (60, 90, 120):
            for hw in (90, 120):
                for bwd in (0.0, None):
                    kw = {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": float(hw), "forward_dwell": {st_idx: float(dw)}}
                    if bwd is not None:
                        kw["backward_delay"] = bwd
                    out.append((f"v65_hw{hw}_{'c' if st_idx == 2 else 'b'}{dw}_{'bwd0' if bwd is not None else 'nobwd'}", kw, sec))
    return out


def build_jobs(dqn_run, dqn_cycles):
    jobs = []
    for name, _kw, sec in build_scenarios():
        for ai in range(len(APPROACHES[sec])):
            for post in POSTS:
                jobs.append(("pol", name, ai, post))
    if dqn_run:
        run = os.path.basename(os.path.normpath(dqn_run))
        for cyc in dqn_cycles:
            for p in sorted(glob.glob(os.path.join(dqn_run, f"{cyc}_*_meta.json"))):
                meta = json.load(open(p, encoding="utf-8"))
                if str(meta.get("desc", "")).startswith("Sim3_slow"):
                    jobs.append(("dqn", run, int(cyc), int(meta["case"])))
    return jobs


def job_tag(job):
    if job[0] == "dqn":
        return f"{job[1]}__c{job[2]}__ci{job[3]}"
    return f"{job[1]}__a{job[2]}__{job[3]}"


def post_action(env, st, r, reac, post):
    """先行が発車して再加速の規則に当たってからの走り方（一度当たったら、その区間の終わりまで続ける）。"""
    if post == "std":
        return SP.follow_action(env, st)
    if post == "greedy":
        return V10.greedy_action(env, st)
    if reac is not None:
        st["low"], st["top"] = RR.reaccel_band(r)
    low, top = st.get("low", 30.0), st.get("top", 40.0)
    v = env.speed
    if post == "crawl":
        ctop = RR.crawl_top_speed(r)
        if v <= CFG.CRAWL_RESTART_KMH:
            st["leg"] = "P"
        elif st.get("leg") == "P" and v >= ctop - 0.5:
            st["leg"] = "C"
        return P_ if st.get("leg") == "P" else C_
    if post in ("band", "over", "low"):
        tgt = {"band": top - 1.0, "over": _f(r, "speed_limit", 70.0) - 2.0, "low": max(low - 8.0, 15.0)}[post]
        if not st.get("done") and v < tgt:
            return P_
        st["done"] = True
        return C_
    # repower: 上限−1まで加速 → 惰行して下限＋1まで落ちるか8秒たったら、また上限−1まで加速して惰行
    ph = st.setdefault("ph", "P1")
    if ph in ("P1", "P2"):
        if v < top - 1.0:
            return P_
        st["ph"], st["t_c"] = ("C1" if ph == "P1" else "C2"), env.t
        return C_
    if ph == "C1" and (v <= low + 1.0 or env.t - st.get("t_c", env.t) >= 8.0):
        st["ph"] = "P2"
        return P_
    return C_


def policy_action(env, st, sec, dep_late, v_coast, post):
    """近づき方（前の駅を遅れて発車・V km/h で惰行・先行の停車延長中は v11 の理想どおりに這う）と、先行の発車後の走り方。"""
    r = env.last_raw_state or {}
    if env.is_dwelling:
        for k in ("braking", "coast", "leg", "cleg", "post", "done", "ph", "t_c", "low", "top"):
            st.pop(k, None)
        k = env.dwell_station_index
        dt = CFG.DWELL_TIME_STEP
        late = dep_late if (sec == 1 and k == 1) else 0.0
        dep = CFG.scheduled_departure_times()[k] + late
        return P_ if (env.dwell_elapsed + dt >= CFG.STD_DWELL and env.t + dt >= dep - 1e-9) else B_
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B_
    if _f(r, "delta_stop_eff", 1e9) <= 15.0:
        return B_                                        # CBTC の停止限界の手前で止まる
    in_target = env.section == sec
    reac = RR.after_overstay_reaccel_case(r) if in_target else None
    if in_target and (reac is not None or st.get("post")):
        st["post"] = True
        return post_action(env, st, r, reac, post)
    if RR.forward_overstaying(r):                        # v11 の理想: 加速をやめて惰行・5km/h 以下で這う目安の速度まで力行
        ctop = RR.crawl_top_speed(r)
        if env.speed <= CFG.CRAWL_RESTART_KMH:
            st["cleg"] = "P"
        elif st.get("cleg") == "P" and env.speed >= ctop - 0.5:
            st["cleg"] = "C"
        return P_ if st.get("cleg") == "P" else C_
    if in_target:
        if not st.get("coast") and env.speed < v_coast:
            return P_
        st["coast"] = True
        return C_
    return SP.follow_action(env, st)


def _make_env(mode):
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=mode)


def job_mode(job):
    if job[0] == "dqn":
        cfg = os.path.join("data_ymulti", job[1], "run_config.json")
        return json.load(open(cfg, encoding="utf-8")).get("stop_mode", "precise") if os.path.exists(cfg) else "precise"
    return STOP_MODE


def walk(env, job, scen, before=None, after=None, max_steps=6000):
    """job を走らせる。区間0のシナリオは白兎に、区間1のシナリオは蚕桑に着いたら終わる。"""
    if job[0] == "dqn":
        _, run, cyc, ci = job
        meta = json.load(open(os.path.join("data_ymulti", run, f"{cyc}_{ci}_meta.json"), encoding="utf-8"))
        log = pd.read_csv(os.path.join("data_ymulti", run, f"{cyc}_{ci}.csv"), low_memory=False, usecols=["current_notch"])
        env.reset(**meta["kw"])
        for k, nt in enumerate(log["current_notch"]):
            if before:
                before(k)
            a = COV.NOTCH[nt]
            _o, _r, done = env.step(a)
            if after:
                after(k, a)
            if done:
                break
        return
    _, name, ai, post = job
    kw, sec = scen[name]
    dep_late, v_coast = APPROACHES[sec][ai]
    env.reset(**kw)
    st = {}
    for k in range(max_steps):
        if before:
            before(k)
        a = V8.safe(env, policy_action(env, st, sec, dep_late, v_coast, post))
        _o, _r, done = env.step(a)
        if after:
            after(k, a)
        if done or (env.is_dwelling and env.dwell_station_index == sec + 1):
            break


# =============================================================================
# 候補・区分
# =============================================================================
def case_kind(name):
    if "より遅い" in name:
        return "目安より遅い"
    if "加速している途中" in name:
        return "範囲で加速中"
    if "惰行している途中" in name:
        return "範囲で惰行中"
    return "上限以上"


def stratum(r):
    c = RR.after_overstay_reaccel_case(r)
    dist = _f(r, "dist_to_next_station")
    band = next((f"{int(a)}〜{int(b) if b < 1e8 else ''}m" for a, b in DIST_BANDS if a <= dist < b), "その他")
    m = rf.decide_mode(r)
    mg = m if m in ("spacing", "normal", "delay_recovery") else "その他"
    return f"{case_kind(c[0]) if c else '外'}|{band}|{mg}|区間{int(_f(r, 'section'))}"


def _collect_chunk(items):
    scen = {n: (kw, sec) for n, kw, sec in build_scenarios()}
    envs, cands = {}, []
    for ji, job in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]

        def after(k, a, ji=ji, env=env, job=job):
            r = env.last_raw_state
            if env.is_dwelling or RR.after_overstay_reaccel_case(r) is None:
                return
            if job[0] == "pol" and int(_f(r, "section")) != scen[job[1]][1]:
                return
            cands.append((ji, k + 1, dict(r)))          # 次の歩（k+1）の手前で各ノッチを試す
        walk(env, job, scen, after=after)
    return cands


def _variants_chunk(items):
    """選んだ状態（歩 k の手前）まで作り直し、許される各ノッチを1歩進めた行を返す。"""
    scen = {n: (kw, sec) for n, kw, sec in build_scenarios()}
    envs, out = {}, []
    for ji, job, ks in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]

        def before(k, ks=ks, job=job, env=env, ji=ji):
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
                raw["run_id"] = f"v13n__{job_tag(job)}__k{k}__{COV.TAG[b]}"
                raw["cov_stratum"] = ks[k]
                raw["_key"] = (ji, k)
                out.append(raw)
            env.restore(snap)
        walk(env, job, scen, before=before)
    return out


def _pool_map(fn, items, workers, parts):
    from concurrent.futures import ProcessPoolExecutor
    chunks = [items[i::parts] for i in range(parts)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(fn, chunks)


def reference_table(rows):
    out = []
    for r in rows:
        c = RR.after_overstay_reaccel_case(r) if _f(r, "is_dwelling") < 0.5 else None
        low, top = RR.reaccel_band(r) if c else ("", "")
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": r.get("current_notch"),
                    "モード": rf.decide_mode(r), "v13のルール報酬": round(RR.evaluate(r), 3),
                    "再加速の局面": c[0] if c else "", "目安の下限": low, "目安の上限": top,
                    "速度": round(_f(r, "current_speed"), 2), "v_std": round(_f(r, "v_std"), 2),
                    "駅まで[m]": round(_f(r, "dist_to_next_station"), 1), "乖離[s]": r.get("headway_deviation"),
                    "遅れ[s]": round(_f(r, "total_delay"), 1), "区間": int(_f(r, "section"))})
    return pd.DataFrame(out)


# =============================================================================
# 01: 学習データのうち v13 で基準が変わった行・確定値から大きく外れたラベル
# =============================================================================
def changed_rows():
    from refresh_train_data_ymulti import state_key
    rows, seen = [], set()
    for p in sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))):
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)].reset_index(drop=True)
        if d.empty:
            continue
        parts = {k: v.fillna(False) for k, v in PV.changed_in_v13_parts(d).items()}
        bad = LCK.contradiction_parts(d).get(CHECK_NAME, pd.Series(False, index=d.index)).fillna(False)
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
            q = PV.v13_row(dict(q if q is not None else r))     # 乖離も v13 の定義に直して書く
            q = dict(q)
            why = ("v13 基準変更・" + hit[0].split("（")[0]) if hit else "v13 確定値から外れたラベル"
            q["cov_stratum"] = f"R|{why}|{os.path.basename(p)}"
            rows.append(q)
    return rows


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="v13（先行が停車を延ばしたあと発車した直後の再加速）の評価用CSVを作る")
    ap.add_argument("--states", type=int, default=130, help="02 の状態の数（既定130。1状態あたり3行まで）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=list(DQN_CYCLES_DEFAULT))
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    cand_path = os.path.join("coverage_ymulti", "candidates_v13.pkl")
    scenarios = build_scenarios()
    jobs = build_jobs(a.dqn_run, a.dqn_cycles)
    print(f"停止のモード（決まった方策）: {STOP_MODE} / シナリオ {len(scenarios)} 本 / 走らせる走行 {len(jobs)} 本"
          f"（決まった方策 {sum(j[0] == 'pol' for j in jobs)}・DQN の再生 {sum(j[0] == 'dqn' for j in jobs)}） / 並列 {a.workers}")

    rows_01 = changed_rows()
    by01 = pd.Series([str(r["cov_stratum"]).split("|")[1] for r in rows_01]).value_counts().to_dict() if rows_01 else {}
    print(f"01 基準変更・確定値から外れたラベル: {len(rows_01)} 行 {by01}")

    if a.reuse_candidates and os.path.exists(cand_path):
        cands = joblib.load(cand_path)
        print(f"前回集めた候補を使います: {len(cands):,} 状態")
    else:
        cands, n, parts = [], 0, a.workers * 4
        for part in _pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 10 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態", flush=True)
        os.makedirs(os.path.dirname(cand_path), exist_ok=True)
        joblib.dump(cands, cand_path)
    if not cands:
        print("再加速の規則に当たる状態がありませんでした")
        return
    cd = pd.DataFrame([r for _, _, r in cands])
    cd["_job"] = [j for j, _, _ in cands]
    cd["_k"] = [k for _, k, _ in cands]
    cd["_raw"] = [r for _, _, r in cands]
    del cands
    cd = cd.drop_duplicates(["_job", "_k"]).reset_index(drop=True)
    X0 = rf.build_state_matrix(cd.drop(columns=["_raw"]))[0]
    _u, first = np.unique(np.round(X0, 5), axis=0, return_index=True)
    keep = np.sort(first)
    print(f"候補 {len(cd):,} 状態のうち、特徴量が同じものをまとめて {len(keep):,} 状態")
    cd = cd.iloc[keep].reset_index(drop=True)
    X0 = X0[keep]
    cd["_stratum"] = [stratum(r) for r in cd["_raw"]]
    src = np.array(["DQN" if jobs[j][0] == "dqn" else jobs[j][3] for j in cd["_job"]])
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    print("\n局面 × 走らせ方（状態の数）")
    print(pd.crosstab(cd["_stratum"].str.split("|").str[0], src).to_string())

    # 学習データから遠い順に始め、区分の中で互いに離れた順に選ぶ
    train = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
                       for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))], ignore_index=True)
    Xt = rf.build_state_matrix(train)[0]
    sc = StandardScaler().fit(np.vstack([Xt, X0]))
    d_train = NearestNeighbors(n_neighbors=1).fit(sc.transform(Xt)).kneighbors(sc.transform(X0))[0][:, 0]
    X = sc.transform(X0)
    counts = cd["_stratum"].value_counts()
    total = int(math.ceil(a.states * 1.1))
    case_of = pd.Series([str(x).split("|")[0] for x in counts.index], index=counts.index)
    n_case = counts.groupby(case_of).sum()
    want_case = {c: min(int(round(total * sh)), int(n_case.get(c, 0))) for c, sh in CASE_SHARE.items()}
    want_case["目安より遅い"] += total - sum(want_case.values())
    q = pd.concat([V8.alloc_sqrt(counts[case_of == c], w, floor=1) for c, w in want_case.items() if w > 0 and (case_of == c).any()])
    tab = pd.DataFrame({"候補": counts, "選ぶ（削る前）": q}).fillna(0).astype(int).sort_values("選ぶ（削る前）", ascending=False)
    print("\n[02] 区分の表")
    print(tab.to_string())
    print(f"  区分 {len(tab)} 個・選ぶ状態（削る前）{int(tab['選ぶ（削る前）'].sum())}")
    if a.plan:
        return
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = np.where(cd["_stratum"].values == s)[0]
        sel = farthest_points(X[sub], int(qq), d_train[sub])
        picks += [(int(sub[j]), s, rank) for rank, j in enumerate(sel)]
    keys = {i: (int(cd.at[i, "_job"]), int(cd.at[i, "_k"])) for i, _s, _r in picks}
    want = defaultdict(dict)
    for i, s, _rank in picks:
        want[int(cd.at[i, "_job"])][int(cd.at[i, "_k"])] = s
    items = [(ji, jobs[ji], ks) for ji, ks in sorted(want.items())]
    rows = []
    for part in _pool_map(_variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
        rows += part
    rows, nd = V8.trim_rows(rows, picks, a.states * 3, keys)
    rows = sorted(rows, key=lambda r: (str(r["cov_stratum"]).split("|")[0], str(r["run_id"])))
    print(f"[02] 作った行 → {nd} 状態を外して {len(rows):,} 行")
    rows_01 = V11.renumber(V11.order_spread(rows_01), 1)
    for fname, rr in (("01_基準変更_v13.csv", rows_01), ("02_v13の新しい状態.csv", rows)):
        if not rr:
            continue
        V8.write_rows(a.out_dir, fname, rr)
        reference_table(rr).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{fname}"), index=False, encoding="utf-8-sig")
    tab.to_csv(os.path.join(a.out_dir, "参考", "区分の表.csv"), encoding="utf-8-sig")
    pd.DataFrame([{"シナリオ": n, "区間": sec, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in kw.items()}}
                  for n, kw, sec in scenarios]).to_csv(os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False,
                                                       encoding="utf-8-sig")
    print(f"合計 {len(rows_01) + len(rows):,} 行（01 {len(rows_01)}・02 {len(rows)}）")


if __name__ == "__main__":
    main()
