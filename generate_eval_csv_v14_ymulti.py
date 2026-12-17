# -*- coding: utf-8 -*-
"""
v14（2026-10-28・利用者の判断）の評価用CSV（設計メモ §10.63）。

v14 の規則（利用者の判断・案2）: 次駅への減速フェーズの「減速しすぎ」（力行0.40・惰行0.15・制動0.05）を当てない除外は
駅間停車防止モードだけ（v13 までは間隔調整モードも除外し、後続がすぐ後ろにいるのに駅手前を這う惰行に0.95が付いた）。
あわせて、間隔調整で乖離が正（後ろが詰まっている）の巡航で v_std を5km/h より多く下回っていたら力行0.85・惰行0.3（変更B）。

10/27 の分析（DQN 20261027021528_split）で、報酬NN の穴は3つあった。v14 の規則の変更だけでは足りず、DQN が通った状態
（学習データの範囲の外）を評価して足す必要がある:
  ① 後続が迫る駅手前を這う惰行に報酬NN が0.89〜0.94（学習データの同じ局面は約0.25。DQN の状態は区間1・長い惰行・先行が遠い・指令あり）
  ② 指令の先行が当該駅を発車したあとの待機に報酬NN が0.90（規則は0.0。学習データは145行）。DQN は先行の発車後も71〜213秒待った
  ③ 区間0の巡航で v_std を2〜5km/h 上回る惰行に報酬NN が0.89（規則は0.8〜0.6）。DQN は白兎に11〜17秒早く着き、早発した

出力: 評価用csv_Yamagata_v14/（評価ランナーはファイル名の順に処理する）
  01_基準変更_v14.csv          学習データのうち v14 で基準が変わった行（prompt_versions_ymulti.changed_in_v14_parts）と、v14 の規則から
                               大きく外れたラベル（label_checks_ymulti の「減速しすぎの上限を大きく超える」「間隔調整（後ろが詰まっている）で
                               遅いのに惰行が高い」）。元の run_id に "01__" を付ける（同じ状態の古いラベルと置き換わる）
  02_駅手前を這う.csv           減速フェーズで v_std より8km/h 以上遅い状態と、間隔調整の巡航で v_std より3km/h 以上遅い状態（駅間停車防止・
                               値が確定の局面は除く）。3ノッチの組
  03_指令の先行発車後の待ち.csv   指令で長く止まった先行が当該駅（次駅）を発車したあとの駅停車（待機・発車の組）
  04_巡航の速すぎ.csv           通常運転の巡航で v_std を1.5〜12km/h 上回る状態。3ノッチの組
  参考/                        状態の一覧（区分・v14 のルール報酬）・区分の表・シナリオの一覧

候補は、次の走らせ方で集める（決まった方策はざっくり停止。DQN の再生は記録したときのモード）:
  決まった方策  std 標準運転 / greedy ルール貪欲（1歩ごとに v14 のルール報酬が最も高いノッチ）/ crawl 駅手前700m から惰行して4km/h 以下で
               7km/h まで力行（DQN の這い）/ coastearly 45km/h で惰行に移る / wait30・wait90・wait180 指令の先行が当該駅を出てから30・90・
               180秒待って発車 / over3・over5・over7 v_std＋3・5・7km/h まで力行して v_std−1km/h まで惰行（DQN の行き過ぎてから惰行）
  シナリオ     先行が定時で後続の遅れ0〜360秒（出発間隔90・120秒）・先行の団子＋後続・指令（車内急病人・非常停止ボタン〔白兎〕、
               ドア点検・車内急病人〔蚕桑〕。実際の停車が指令どおり／120秒長い）×後続なし・0・120・360秒・先行も後続もいない通常運転
  DQN の再生   最新の run の直近のテスト（--dqn-last 回）と 18,500・20,000・21,000 サイクルの全42ケース
区分ごとに √件数で配り、区分の中では学習データから最も遠い状態から始めて互いに離れた順に選ぶ（v13 と同じ）。

使い方:
    uv run python generate_eval_csv_v14_ymulti.py --plan              # 候補の数と配り方だけ（候補は控えに残る）
    uv run python generate_eval_csv_v14_ymulti.py --reuse-candidates  # 書き出す（--states02/03/04 状態の数・--workers 並列数）
"""
import os
import io
import re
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

OUT_DIR = "評価用csv_Yamagata_v14"
STOP_MODE = "rough"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261027021528_split")
DQN_EXTRA_CYCLES = (18500, 20000, 21000)
C_, P_, B_ = COV.C_, COV.P_, COV.B_
CHECKS = ("減速しすぎの上限を大きく超える", "間隔調整（後ろが詰まっている）で遅いのに惰行が高い")
GROUPS = ("02", "03", "04")
FNAME = {"02": "02_駅手前を這う.csv", "03": "03_指令の先行発車後の待ち.csv", "04": "04_巡航の速すぎ.csv"}
POLICIES = {"02": ("std", "greedy", "crawl", "coastearly"),
            "03": ("greedy", "wait30", "wait90", "wait180"),
            "04": ("std", "over3", "over5", "over7")}
CRAWL_FROM_M = 700.0       # crawl: 駅手前この距離から惰行する
CRAWL_LOW, CRAWL_HIGH = 4.0, 7.0
COAST_EARLY_KMH = 45.0


def _f(r, k, default=0.0):
    return rf._f(r, k, default)


# =============================================================================
# シナリオと走らせ方
# =============================================================================
def build_scenarios():
    """(名前, reset引数, 用途の組)。後続だけ（先行なし）の場面は入れない（乖離が＋400秒前後に張り付く作り物の状態になる）。"""
    out = []
    for hw in (90.0, 120.0):
        for bd in (0, 60, 120, 240, 360):
            out.append((f"fwd65_hw{int(hw)}_bwd{bd}", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": hw,
                                                        "backward_delay": float(bd)}, ("02", "04")))
    for d in (30, 45, 60):
        out.append((f"slow50to40_hw90_d{d}_bwd0", {"f_train_csv": CFG.f_train_slow_csv(50, 40), "headway": 90.0,
                                                   "backward_delay": 0.0, "forward_dwell": {1: float(d), 2: float(d)}}, ("02",)))
    for typ, st in (("sick", 1), ("emergency", 1), ("door", 2), ("sick", 2)):
        base = float(CFG.DISPATCH_TYPES[typ]["forward_dwell"])
        for extra in (0.0, 120.0):
            for bd in (None, 0.0, 120.0, 360.0):
                kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(65, typ, st), "headway": 120.0,
                      "dispatch": {"type": typ, "station": st}}
                if st == 1:
                    kw["start_dwell"] = True
                if extra:
                    kw["forward_dwell"] = {st: base + extra}
                if bd is not None:
                    kw["backward_delay"] = bd
                out.append((f"{typ}_st{st}_x{int(extra)}_{'nobwd' if bd is None else f'bwd{int(bd)}'}", kw, ("02", "03")))
    out.append(("normal", {}, ("04",)))
    return out


def dqn_cycles(dqn_run, last):
    cyc = sorted(int(re.match(r"(\d+)_summary", os.path.basename(p)).group(1))
                 for p in glob.glob(os.path.join(dqn_run, "*_summary.json")))
    pick = set(cyc[-last:]) | {c for c in DQN_EXTRA_CYCLES if c in cyc}
    return sorted(pick)


def build_jobs(dqn_run, last):
    jobs = []
    for name, _kw, groups in build_scenarios():
        posts = []
        for g in groups:
            posts += [p for p in POLICIES[g] if p not in posts]
        for post in posts:
            jobs.append(("pol", name, post))
    if dqn_run:
        run = os.path.basename(os.path.normpath(dqn_run))
        for cyc in dqn_cycles(dqn_run, last):
            for p in sorted(glob.glob(os.path.join(dqn_run, f"{cyc}_*_meta.json"))):
                meta = json.load(open(p, encoding="utf-8"))
                jobs.append(("dqn", run, int(cyc), int(meta["case"])))
    return jobs


def job_tag(job):
    if job[0] == "dqn":
        return f"{job[1]}__c{job[2]}__ci{job[3]}"
    return f"{job[1]}__{job[2]}"


def dwell_policy(env, st, post):
    """駅停車中。wait{W}: 指令の先行が当該駅を発車してから W 秒待って発車（それ以外の駅停車はルール貪欲）。std: 標準停車30秒。"""
    if post == "std":
        return SP.follow_action(env, st)
    r = env.last_raw_state or {}
    if post.startswith("wait") and (_s(r, "dispatch_type") or "none") in CFG.DISPATCH_HOLD_TYPES \
            and _f(r, "dispatch_station_ahead", -1.0) == 1.0:
        if env.dwell_elapsed + CFG.DWELL_TIME_STEP < CFG.DWELL_MIN or env.forward_departed_next != "発車済み":
            return B_
        return P_ if env.forward_since_departed_next >= float(post[4:]) else B_
    return V10.greedy_action(env, st)


def _s(r, k):
    return rf._s(r, k)


def running_policy(env, st, post):
    r = env.last_raw_state or {}
    if post == "std":
        return SP.follow_action(env, st)
    if post in ("greedy",) or post.startswith("wait"):
        return V10.greedy_action(env, st)
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B_
    if _f(r, "delta_stop_eff", 1e9) <= 15.0:
        return B_                                         # CBTC の停止限界の手前で止まる
    v = env.speed
    if post == "crawl":
        if _f(r, "dist_to_next_station", 1e9) > CRAWL_FROM_M:
            return V10.greedy_action(env, st)
        if v <= CRAWL_LOW:
            st["cleg"] = "P"
        elif v >= CRAWL_HIGH:
            st["cleg"] = "C"
        return P_ if st.get("cleg") == "P" else C_
    if post == "coastearly":
        if not st.get("coast") and v < COAST_EARLY_KMH:
            return P_
        st["coast"] = True
        if v < 15.0:                                       # 失速して駅間で止まらないよう 25km/h まで戻す
            st["rp"] = True
        if st.get("rp") and v < 25.0:
            return P_
        st["rp"] = False
        return C_
    if post.startswith("over"):
        x = float(post[4:])
        v_std = env.v_std_table.v_std(env.section, env.position)
        if v_std < 8.0:
            return P_
        if not st.get("oc") and v < v_std + x:
            return P_
        st["oc"] = True
        if v <= v_std - 1.0:
            st["oc"] = False
            return P_
        return C_
    return SP.follow_action(env, st)


def policy_action(env, st, post):
    if env.is_dwelling:
        for k in ("braking", "coast", "rp", "oc", "cleg"):
            st.pop(k, None)
        return dwell_policy(env, st, post)
    return running_policy(env, st, post)


def _make_env(mode):
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=mode, long_dwell_obs=True)


def job_mode(job):
    if job[0] == "dqn":
        cfg = os.path.join("data_ymulti", job[1], "run_config.json")
        return json.load(open(cfg, encoding="utf-8")).get("stop_mode", "precise") if os.path.exists(cfg) else "precise"
    return STOP_MODE


def walk(env, job, scen, before=None, after=None, max_steps=6000):
    """job を走らせる（終点まで・失敗・打ち切りまで）。"""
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
    _, name, post = job
    kw, _groups = scen[name]
    env.reset(**kw)
    st = {}
    for k in range(max_steps):
        if before:
            before(k)
        a = V8.safe(env, policy_action(env, st, post))
        _o, _r, done = env.step(a)
        if after:
            after(k, a)
        if done:
            break


# =============================================================================
# 候補の条件と区分
# =============================================================================
def _confirmed(r):
    """値が確定の局面（先行待ち・先行の停車延長で這う・停車延長後の再加速・信号開通後の再加速）。"""
    return (RR.waiting_at_limit(r) or RR.restart_after_clear(r) or RR.overstay_crawl_case(r) is not None
            or RR.after_overstay_reaccel_case(r) is not None)


def is_02(r):
    if _f(r, "is_dwelling") >= 0.5:
        return False
    phase = _s(r, "phase")
    gap = _f(r, "v_std") - _f(r, "current_speed")
    dec = phase.startswith("次駅への減速")
    if dec:
        if not (_f(r, "dist_to_next_station") > CFG.FINAL_APPROACH_M and gap >= 8.0):
            return False
    elif phase.startswith("巡航"):
        if not (gap >= 3.0 and _f(r, "current_speed") >= 5.0):
            return False
    else:
        return False
    m = rf.decide_mode(r)
    if RR._effective_mode(r, m) == "anti_mid_stop":
        return False
    if not dec and m != "spacing":
        return False
    return not _confirmed(r)


def is_03(r, env):
    return (env.is_dwelling and (_s(r, "dispatch_type") or "none") in CFG.DISPATCH_HOLD_TYPES
            and _f(r, "dispatch_station_ahead", -1.0) == 1.0 and env.forward_departed_next == "発車済み"
            and _f(r, "dwell_elapsed") >= CFG.DWELL_MIN)


def is_04(r):
    if _f(r, "is_dwelling") >= 0.5 or not _s(r, "phase").startswith("巡航"):
        return False
    over = _f(r, "current_speed") - _f(r, "v_std")
    if not (1.5 <= over <= 12.0):
        return False
    if rf.decide_mode(r) != "normal":
        return False
    return not _confirmed(r)


def stratum(g, r, ext):
    sec = int(_f(r, "section"))
    if g == "02":
        dec = _s(r, "phase").startswith("次駅への減速")
        m = rf.decide_mode(r)
        dev = _f(r, "headway_deviation")
        sign = ("後ろが詰まっている" if dev >= 0 else "後ろが空いている") if m == "spacing" else ("通常" if m == "normal" else m)
        gap = _f(r, "v_std") - _f(r, "current_speed")
        band = (("8〜15" if gap < 15 else ("15〜25" if gap < 25 else "25〜")) if dec
                else ("3〜5" if gap < 5 else ("5〜10" if gap < 10 else "10〜")))
        return f"{'減速' if dec else '巡航'}|{sign}|{band}km/h遅い|区間{sec}"
    if g == "03":
        stn = "羽前成田" if ext.get("dstn") == 0 else "白兎"
        bwd = "後続なし" if "後続列車なし" in _s(r, "backward_info") else "後続あり"
        s = ext.get("since", 0.0)
        tb = "0〜30" if s < 30 else ("30〜90" if s < 90 else ("90〜180" if s < 180 else "180〜"))
        return f"{stn}で待つ|{bwd}|先行の発車から{tb}秒"
    over = _f(r, "current_speed") - _f(r, "v_std")
    band = "1.5〜3" if over < 3 else ("3〜5" if over < 5 else ("5〜8" if over < 8 else "8〜12"))
    return f"+{band}km/h|{_s(r, 'current_notch')[:2]}の歩|区間{sec}"


def _collect_chunk(items):
    scen = {n: (kw, g) for n, kw, g in build_scenarios()}
    envs, cands = {}, []
    for ji, job in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]
        groups = GROUPS if job[0] == "dqn" else scen[job[1]][1]

        def after(k, a, ji=ji, env=env, groups=groups):
            r = env.last_raw_state
            if r is None:
                return
            for g in groups:
                ok = is_03(r, env) if g == "03" else (is_02(r) if g == "02" else is_04(r))
                if ok:
                    ext = {"since": float(env.forward_since_departed_next), "dstn": env.dwell_station_index}
                    cands.append((g, ji, k + 1, dict(r), ext))      # 次の歩（k+1）の手前で各ノッチを試す
        walk(env, job, scen, after=after)
    return cands


def _variants_chunk(items):
    """選んだ状態（歩 k の手前）まで作り直し、許される各ノッチを1歩進めた行を返す。"""
    scen = {n: (kw, g) for n, kw, g in build_scenarios()}
    envs, out = {}, []
    for ji, job, ks in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]

        def before(k, ks=ks, job=job, env=env, ji=ji):
            if k not in ks:
                return
            g, s = ks[k]
            snap = env.snapshot()
            forb = list(env.forbidden_action)
            for b in (C_, P_, B_):
                if forb[b]:
                    continue
                env.restore(snap)
                env.step(b)
                raw = dict(env.last_raw_state)
                raw["run_id"] = f"v14_{g}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
                raw["cov_stratum"] = s
                raw["_key"] = (ji, k)
                raw["_group"] = g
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
        dw = _f(r, "is_dwelling") >= 0.5
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": r.get("current_notch"),
                    "モード": rf.decide_mode(r), "v14のルール報酬": round(RR.evaluate(r), 3),
                    "減速しすぎ": bool(RR.overslow_case(r)) if not dw else "",
                    "速度": round(_f(r, "current_speed"), 2), "v_std": round(_f(r, "v_std"), 2),
                    "v_stdとの差": round(_f(r, "current_speed") - _f(r, "v_std"), 2),
                    "駅まで[m]": round(_f(r, "dist_to_next_station"), 1), "乖離[s]": r.get("headway_deviation"),
                    "停車経過[s]": round(_f(r, "dwell_elapsed"), 1) if dw else "", "指令": r.get("dispatch_type"),
                    "先行": r.get("forward_departed_next"), "遅れ[s]": round(_f(r, "total_delay"), 1), "区間": int(_f(r, "section"))})
    return pd.DataFrame(out)


# =============================================================================
# 01: 学習データのうち v14 で基準が変わった行・v14 の規則から大きく外れたラベル
# =============================================================================
def changed_rows():
    from refresh_train_data_ymulti import state_key
    rows, seen = [], set()
    for p in sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))):
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)].reset_index(drop=True)
        if d.empty:
            continue
        parts = {k: v.fillna(False) for k, v in PV.changed_in_v14_parts(d).items()}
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
            why = ("v14 基準変更・" + hit[0].split("（")[0]) if hit else "v14 規則から外れたラベル"
            q["cov_stratum"] = f"R|{why}|{os.path.basename(p)}"
            rows.append(q)
    return rows


# =============================================================================
def select_group(g, cd, X0, sc_fit, Xt_s, n_states):
    """区分ごとに √件数で配り、区分の中では学習データから遠い順・互いに離れた順に選ぶ。返り値: picks, 区分の表"""
    X = sc_fit.transform(X0)
    d_train = NearestNeighbors(n_neighbors=1).fit(Xt_s).kneighbors(X)[0][:, 0]
    counts = cd["_stratum"].value_counts()
    q = V8.alloc_sqrt(counts, int(math.ceil(n_states * 1.1)), floor=1)
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = np.where(cd["_stratum"].values == s)[0]
        sel = farthest_points(X[sub], int(qq), d_train[sub])
        picks += [(int(sub[j]), s, rank) for rank, j in enumerate(sel)]
    tab = pd.DataFrame({"候補": counts, "選ぶ（削る前）": q}).fillna(0).astype(int).sort_values("選ぶ（削る前）", ascending=False)
    return picks, tab


def main():
    ap = argparse.ArgumentParser(description="v14（減速しすぎの範囲・指令の先行発車後の待ち・巡航の速すぎ）の評価用CSVを作る")
    ap.add_argument("--states02", type=int, default=100, help="02 駅手前を這う の状態の数（1状態あたり3行まで）")
    ap.add_argument("--states03", type=int, default=80, help="03 指令の先行発車後の待ち の状態の数（1状態あたり2行）")
    ap.add_argument("--states04", type=int, default=50, help="04 巡航の速すぎ の状態の数（1状態あたり3行まで）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-last", type=int, default=10, help="再生する DQN のテスト（最新から何回分か）")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    cand_path = os.path.join("coverage_ymulti", "candidates_v14.pkl")
    scenarios = build_scenarios()
    jobs = build_jobs(a.dqn_run, a.dqn_last)
    print(f"停止のモード（決まった方策）: {STOP_MODE} / シナリオ {len(scenarios)} 本 / 走らせる走行 {len(jobs)} 本"
          f"（決まった方策 {sum(j[0] == 'pol' for j in jobs)}・DQN の再生 {sum(j[0] == 'dqn' for j in jobs)}"
          f"〔{os.path.basename(a.dqn_run)} の {dqn_cycles(a.dqn_run, a.dqn_last)}〕） / 並列 {a.workers}", flush=True)

    rows_01 = changed_rows()
    by01 = pd.Series([str(r["cov_stratum"]).split("|")[1] for r in rows_01]).value_counts().to_dict() if rows_01 else {}
    print(f"01 基準変更・規則から外れたラベル: {len(rows_01)} 行 {by01}", flush=True)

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
        print("候補がありませんでした")
        return

    train = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
                       for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))], ignore_index=True)
    Xt = rf.build_state_matrix(train)[0]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    want_n = {"02": a.states02, "03": a.states03, "04": a.states04}
    plans = {}
    for g in GROUPS:
        sub = [(ji, k, r, ext) for gg, ji, k, r, ext in cands if gg == g]
        if not sub:
            print(f"\n[{g}] 候補なし")
            continue
        cd = pd.DataFrame([r for _, _, r, _ in sub])
        cd["_job"] = [ji for ji, _, _, _ in sub]
        cd["_k"] = [k for _, k, _, _ in sub]
        cd["_raw"] = [r for _, _, r, _ in sub]
        cd["_stratum"] = [stratum(g, r, ext) for _, _, r, ext in sub]
        cd = cd.drop_duplicates(["_job", "_k"]).reset_index(drop=True)
        X0 = rf.build_state_matrix(cd.drop(columns=["_raw"]))[0]
        _u, first = np.unique(np.round(X0, 5), axis=0, return_index=True)
        keep = np.sort(first)
        cd, X0 = cd.iloc[keep].reset_index(drop=True), X0[keep]
        src = np.array(["DQN" if jobs[j][0] == "dqn" else jobs[j][2] for j in cd["_job"]])
        print(f"\n[{g}] {FNAME[g]}: 候補 {len(cd):,} 状態（特徴量が同じものをまとめたあと）")
        print(pd.crosstab(cd["_stratum"], src).to_string())
        sc = StandardScaler().fit(np.vstack([Xt, X0]))
        picks, tab = select_group(g, cd, X0, sc, sc.transform(Xt), want_n[g])
        print(f"  区分 {len(tab)} 個・選ぶ状態（削る前）{int(tab['選ぶ（削る前）'].sum())}")
        plans[g] = (cd, picks, tab)
    if a.plan:
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    rows_01 = V11.renumber(V11.order_spread(rows_01), 1) if rows_01 else []
    if rows_01:
        V8.write_rows(a.out_dir, "01_基準変更_v14.csv", rows_01)
        reference_table(rows_01).to_csv(os.path.join(a.out_dir, "参考", "状態の一覧_01_基準変更_v14.csv"), index=False,
                                         encoding="utf-8-sig")
    total = len(rows_01)
    for g, (cd, picks, tab) in plans.items():
        keys = {i: (int(cd.at[i, "_job"]), int(cd.at[i, "_k"])) for i, _s, _r in picks}
        want = defaultdict(dict)
        for i, s, _rank in picks:
            want[int(cd.at[i, "_job"])][int(cd.at[i, "_k"])] = (g, s)
        items = [(ji, jobs[ji], ks) for ji, ks in sorted(want.items())]
        rows = []
        for part in _pool_map(_variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
            rows += part
        per = 2 if g == "03" else 3
        rows, nd = V8.trim_rows(rows, picks, want_n[g] * per, keys)
        rows = sorted(rows, key=lambda r: (str(r["cov_stratum"]), str(r["run_id"])))
        print(f"[{g}] 作った行 → {nd} 状態を外して {len(rows):,} 行", flush=True)
        V8.write_rows(a.out_dir, FNAME[g], rows)
        reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FNAME[g]}"), index=False, encoding="utf-8-sig")
        tab.to_csv(os.path.join(a.out_dir, "参考", f"区分の表_{FNAME[g]}"), encoding="utf-8-sig")
        total += len(rows)
    pd.DataFrame([{"シナリオ": n, "用途": "・".join(g), **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v
                                                         for k, v in kw.items()}}
                  for n, kw, g in scenarios]).to_csv(os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False,
                                                     encoding="utf-8-sig")
    print(f"合計 {total:,} 行")


if __name__ == "__main__":
    main()
