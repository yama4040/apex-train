# -*- coding: utf-8 -*-
"""
v22 の評価用CSV（2026-11-14・利用者の判断・設計メモ §10.108）。**作業用の写し v22_staging/ から動かす**（本体の山形のモジュールは変えない）。

v22 の中身（利用者の判断 11/14「再力行の上限は今まで通り50km/hでもよいと思います。しかし、先行に接近しすぎる場合や、先行がまだ駅を出発していないような
状況下では、45km/hにするのが良いと思います。重なった部分はLLMに判断させたいですが、先行が駅に到着していないような状況下で自列車出発した場合、通常速度では
列車に追いついて駅間に停車する恐れがあることを教えたいです。ただし駅間距離によっても異なるため、先行列車の発車見込みにを参考にして判断させたいです。」）
  ① 団子運転の帯の上端は50km/h のまま。先行が自列車の次駅に止まっている（まだ発車していない）か、先行の停止限界まで300m 以内なら45km/h
     （stop_forecast_ymulti.band_target_top）
  ② 遅れていて遅延回復が要るときの駅間停車の見込みは、遅延回復の規則どおりの走り（目標の着時刻に間に合わない間は天井−1.5km/h まで力行）で計算する（K）。
     遅延回復の走りでは追いつくが標準運転では追いつかない局面は、駅間停車防止と遅延回復の両方を示し、どちらで走るかを LLM が判断する（rec_overlap）。
     状況欄に「先行が次駅を発車するまでの見込み」と「自列車が停止限界の位置に着くまでの見込み（標準運転・遅延回復の走り）」を示す
  ③ 先行の発車後の再加速（v13）で、駅まで600m 以内・30km/h 以上で惰行で駅に届くなら、加速せず惰行で駅に入る（A。rule_reward_ymulti.coast_in_case）

出力: 評価用csv_Yamagata_v22/（評価ランナーはファイル名の順に処理する。重要な順）
  00_試し評価.csv                 01〜03 の区分から少しずつ（最初の約1時間で規則どおりに付くかを確かめる。01〜03 とは重ならない）
  01_重なる局面と遅れているときの見込み.csv  駅間停車防止と遅延回復が重なる状態（先行の発車の見込みと先行に追いつく見込みの差の帯ごと）と、
                                  遅れているときの見込みで帯の出入り・上端が v20 から変わる状態
  02_帯の上端45km_h.csv           帯の上端が45km/h になる状態（先行が次駅に止まっている・停止限界まで300m 以内 × 速度と上端・下端の関係）
  03_駅の近くは惰行で入る.csv     A が当たる状態（駅までの距離 × 速度）と、境目（600〜700m・25〜30km/h）
  04_基準変更_v22.csv             学習データのうち v22 で規則の値が0.15以上動く行（元の run_id に "04__"。互いに離れた順に --max-04 行まで）
  参考/                           状態の一覧（v20 と v22 のルール報酬）・区分の表・シナリオの一覧

状態は、試算と同じシナリオ（先行の団子・先行65/50・後続あり・テストケースの先行あり）に「自列車も遅れている」シナリオを足し、v22 のルール貪欲・標準運転・
v_std+10km/h まで加速・帯の上端より5km/h 上まで加速 で走らせたものと、止まった学習 20261112215850_split のテストの再生から集め、区分ごとに √件数で配って、
学習データから遠い順・互いに離れた順に選ぶ（各状態で許される3ノッチの組）。GPU は使わない。

    cd /home/haru1/apex-train
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v22_staging/generate_eval_csv_v22_ymulti.py --plan              # 件数だけ（候補は coverage_ymulti/candidates_v22.pkl）
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v22_staging/generate_eval_csv_v22_ymulti.py --reuse-candidates  # 書き出す
    uv run python v22_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v22 --out-dir 評価済ログ_Yamagata_v22 --dry-run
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
import stop_forecast_ymulti as SF
import standard_policy_ymulti as SP
import check_reward_sanity_ymulti as CK
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
import generate_eval_csv_v17_ymulti as G17
import generate_eval_csv_v17b_ymulti as G17B
import prompt_versions_ymulti as PV
from generate_eval_csv_visited_ymulti import farthest_points

assert os.path.basename(os.path.dirname(os.path.abspath(SF.__file__))) == "v22_staging", "写し v22_staging から動かすこと"

OUT_DIR = "評価用csv_Yamagata_v22"
DQN_JOBS_DEFAULT = [("20261112215850_split", [20000, 21500, 23000, 24000, 24500, 24700])]
C_, P_, B_ = COV.C_, COV.P_, COV.B_
NM = {C_: "惰行", P_: "力行", B_: "制動"}
GROUPS = ("O", "N", "A")
FILES = {"pilot": "00_試し評価.csv", "O": "01_重なる局面と遅れているときの見込み.csv", "N": "02_帯の上端45km_h.csv",
         "A": "03_駅の近くは惰行で入る.csv", "04": "04_基準変更_v22.csv"}
LABEL_COLS = ("reward", "reason", "llm_mode", "checks", "llm_raw", "eval_seconds", "prompt_version", "除外理由", "世代", "_src")
BAND_COLS = ("fc_band_on", "fc_band_top", "fc_band_low", "fc_band_ver")


def _f(r, k, default=0.0):
    return rf._f(r, k, default)


# =============================================================================
# 04 学習データのうち v22 で基準が変わる行
# =============================================================================
def _parts_chunk(df):
    # 学習データ置き場の行は、作り直しのときに今の形（v13 の乖離・v20 の見込み）に直してあるので、v20 の行として比べる
    p = PV.changed_in_v22_parts(df, gen="v20")
    return pd.DataFrame({k: v.values for k, v in p.items()}, index=df.index)


def rows_04(workers=8):
    fs = sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")))
    d = pd.concat([pd.read_csv(f, low_memory=False, encoding="utf-8-sig").assign(_src=os.path.basename(f)) for f in fs],
                  ignore_index=True)
    chunks = [d.iloc[i::workers * 2] for i in range(workers * 2)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = pd.concat(list(ex.map(_parts_chunk, chunks))).reindex(d.index)
    ch = pd.Series(False, index=d.index)
    why = pd.Series("", index=d.index)
    for k in res.columns:
        m = res[k].fillna(False).astype(bool)
        why[m & (why == "")] = k
        ch |= m
    sel = d[ch].copy()
    sel["cov_stratum"] = why[ch]
    out = []
    for r in sel.to_dict("records"):
        q = {k: v for k, v in r.items() if k not in LABEL_COLS}
        q["run_id"] = "04__" + re.sub(r"^\d\d__", "", str(r.get("run_id", "")))
        out.append(q)
    print(f"[04] 学習データ {len(d):,} 行のうち 基準変更 {int(ch.sum()):,} 行")
    print("     " + pd.Series(why[ch]).value_counts().to_string().replace("\n", "\n     "))
    return out


# =============================================================================
# 00〜03 新しい状態
# =============================================================================
LATE_FWD = (("先行65_c30", "input/f_train_ymulti/coast65_b30_c30.csv", None),
            ("先行65_c45", "input/f_train_ymulti/coast65_b30_c45.csv", None),
            ("先行50_c30", "input/f_train_ymulti/coast50_b30_c30.csv", None),
            ("団子_d30", "input/f_train_ymulti/slow50to40_b30_c30.csv", {1: 30.0, 2: 30.0}),
            ("団子_d45", "input/f_train_ymulti/slow50to40_b30_c30.csv", {1: 45.0, 2: 45.0}))


def scenarios():
    """(名前, reset の引数)。試算（slowfwd_experiment_ymulti/v22案_20261113）のシナリオ（先行の団子・先行65/50・後続あり）と、
    後続ありのテストケース3本に、自列車も遅れているシナリオ（先行5種 × 出発間隔75・90・105秒 × 自列車の遅れ15・30・45秒）を足したもの。"""
    with contextlib.redirect_stdout(io.StringIO()):
        import slowfwd_experiment_ymulti as SX
        import apex_ymulti as AX
    out = [(n, kw) for n, _k, kw in SX.scenarios()]
    for ci in (32, 34, 36):
        tc = AX.TEST_CASES[ci]
        out.append((tc["desc"], dict(tc["kw"])))
    for nm, csv, dw in LATE_FWD:
        if not os.path.exists(csv):
            continue
        for hw in (75.0, 90.0, 105.0):
            for dl in (15.0, 30.0, 45.0):
                kw = {"f_train_csv": csv, "headway": hw, "delay": dl}
                if dw:
                    kw["forward_dwell"] = dict(dw)
                out.append((f"遅れ{dl:.0f}_{nm}_hw{hw:.0f}", kw))
    return out


def _band_plus5(env, st):
    """帯の中では上端より5km/h 上まで力行し（v20 の上端50km/h の走りに近い）、帯の外では v22 のルール貪欲（帯の上端45km/h の対照の状態を作る）。"""
    raw = env.last_raw_state or {}
    if _f(raw, "fc_band_on") >= 0.5 and raw.get("fc_band_top") not in (None, ""):
        top, low = _f(raw, "fc_band_top") + 5.0, _f(raw, "fc_band_low")
        v = env.speed
        if v >= top:
            st["leg"] = C_
        elif v < low:
            st["leg"] = P_
        return st.get("leg", P_)
    st.pop("leg", None)
    return CK.rule_greedy(env, st)


POLICIES = {"ルール貪欲v22": lambda env, st: CK.rule_greedy(env, st),
            "標準運転": lambda env, st: SP.follow_action(env, st),
            "v_std+10km/h まで加速": lambda env, st: SP.follow_action(env, st, 10.0),
            "帯の上端+5km/h まで加速": _band_plus5}


def build_jobs(dqn_jobs):
    jobs = [("pol", name, post) for name, _kw in scenarios() for post in POLICIES]
    for run, cycles in dqn_jobs:
        for cyc in cycles:
            for p in sorted(glob.glob(os.path.join("data_ymulti", run, f"{cyc}_*_meta.json")),
                            key=lambda q: int(re.search(r"_(\d+)_meta", q).group(1))):
                meta = json.load(open(p, encoding="utf-8"))
                if not os.path.exists(os.path.join("data_ymulti", run, f"{cyc}_{int(meta['case'])}.csv")):
                    continue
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


def _values20(raw):
    """v20 の控え（_frozen_v20）のルール報酬・モード・帯（帯の列は外して、その行の見込みだけで帯を決める）。"""
    sf20, rf20, rr20 = PV._frozen_v20()
    q = PV._current_form(raw, "v22")
    for k in BAND_COLS:
        q.pop(k, None)
    sf20.upgrade_row_v16(q)
    m = rf20.decide_mode(dict(q))
    b = sf20.band_from_raw(dict(q))
    return float(rr20.evaluate(dict(q), mode=m)), m, bool(b[0]), b[2]


def probe(env):
    """許される各ノッチを1歩試す。返り値 [(ノッチ, 生の状態, v22 の値, v20 の値, v22 のモード, v20 の帯, v20 の上端)]"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    out = []
    for b in (C_, P_, B_):
        if forb[b]:
            continue
        env.restore(snap)
        env.step(b)
        raw = G17B._slim(dict(env.last_raw_state))
        v22 = float(RR.evaluate(dict(raw)))
        v20, _m20, band20, top20 = _values20(raw)
        out.append((b, raw, v22, v20, rf.decide_mode(dict(raw)), band20, top20))
    env.restore(snap)
    return out


def _gap_band(g):
    """先行が次駅を発車する見込み − 先行に追いつく見込み（判定に使う走り）の帯。"""
    if g is None:
        return "追いつかない"
    return ("発車の20秒超前に追いつく" if g > 20 else "発車の5〜20秒前に追いつく" if g > 5 else "発車の直前に追いつく" if g >= 0 else
            "発車のあとに追いつく")


def _speed_vs_band(speed, top, low):
    if speed >= CFG.FC_BAND_TOP_NEAR_KMH and speed < CFG.FC_BAND_TOP_KMH and top <= CFG.FC_BAND_TOP_NEAR_KMH + 1e-6:
        return "45〜50km/h（v20 なら範囲の中）"
    if speed >= top:
        return "上端以上"
    if speed < low:
        return "下端より遅い"
    return "範囲の中"


def classify(tr):
    """この判断点の区分（入れなければ None）。判定は惰行を試した行（無ければ最初の行）で行う。"""
    if len(tr) < 2:
        return None
    t = next((x for x in tr if x[0] == C_), tr[0])
    raw, m22, band20 = t[1], t[4], t[5]
    phase = RR._s(raw, "phase")
    if phase.startswith(("駅停車完了", "駅出発直後")):
        return None
    sec = int(_f(raw, "section"))
    speed = _f(raw, "current_speed")
    # A: 先行の発車後、駅の近くは惰行で入る（と境目）
    reac = RR.after_overstay_reaccel_case(dict(raw))
    if reac is not None:
        if "惰行で駅に入る" in reac[0]:
            d = _f(raw, "dist_to_next_station")
            return f"A|駅まで{'300m以内' if d <= 300 else '300〜600m'}|{'30〜40km/h' if speed < 40 else '40km/h以上'}"
        d = _f(raw, "dist_to_next_station")
        if 600.0 < d <= 700.0 or (d <= 600.0 and 25.0 <= RR.pre_step_speed(raw) < 30.0):
            return "A|境目（600〜700m・25〜30km/h）"
        return None
    on, low, top, _risk = SF.band_from_raw(dict(raw))
    # N: 帯の上端が45km/h になる状態
    if on and SF.band_target_top(dict(raw)) < CFG.FC_BAND_TOP_KMH - 1e-9 and top is not None and top > CFG.FC_BAND_LOW_KMH:
        why = "先行が次駅に停車" if SF.forward_stopped_at_next(dict(raw)) else "停止限界まで300m以内"
        return f"N|{why}|{_speed_vs_band(speed, float(top), float(low))}"
    # O: 重なる局面
    if SF.rec_overlap(dict(raw)):
        where = "駅" if _f(raw, "fc_catch_st_rec", -1.0) >= 0.5 else "走行中"
        return f"O|重なる|{_gap_band(rf.fc_dep_catch_gap(raw))}|{where}|区間{sec}"
    # O: 遅れているときの見込みで帯の出入り・上端が v20 から変わる
    if _f(raw, "fc_rec_on") >= 0.5 and SF.fc_state(dict(raw)) is not None:
        diff = max(abs(x[2] - x[3]) for x in tr)
        if on != band20 or diff >= 0.15:
            how = "帯に入る（v20 は帯でない）" if on and not band20 else ("帯から出る" if band20 and not on else "帯の上端が変わる")
            return f"O|遅れて{how}|区間{sec}"
    return None


def _quick(raw0):
    """試す前のふるい（重い probe を減らす）。1歩前の行で、先行が次駅を塞いでいるか、発車した直後で駅まで700m 以内か。"""
    if not raw0 or float(raw0.get("is_dwelling") or 0) >= 0.5:
        return False
    ph = str(raw0.get("phase", ""))
    if ph.startswith(("駅停車完了", "駅出発直後")):
        return False
    if not rf.extract_forward_info(str(raw0.get("forward_info", "")))[0] >= 0.5:
        return False
    try:
        if float(raw0.get("fc_dep_nom") or 0) > 0:
            return True
    except (TypeError, ValueError):
        pass
    return str(raw0.get("forward_departed_next", "")) == "発車済み" and _f(raw0, "dist_to_next_station", 1e9) <= 750.0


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
    for b, raw, v22, v20, _m22, _b20, _t20 in trial:
        r = dict(raw)
        r["run_id"] = f"v22_{tag}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = stratum
        r["_v22"], r["_v20"] = v22, v20
        rows.append(r)
    return rows


def reference_table(rows):
    out = []
    for r in rows:
        q = {k: v for k, v in r.items() if not k.startswith("_")}
        running = _f(q, "is_dwelling") < 0.5
        on, low, top, _risk = SF.band_from_raw(dict(q)) if running else (False, None, None, False)
        gap = rf.fc_dep_catch_gap(q) if running else None
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": q.get("current_notch"),
                    "モード（既定）": rf.decide_mode(dict(q)), "選べるモード": "・".join(m[0] for m in rf.active_modes(dict(q))),
                    "v22のルール報酬": round(float(r.get("_v22", RR.evaluate(dict(q)))), 3),
                    "v20のルール報酬": (round(float(r["_v20"]), 3) if r.get("_v20") is not None else ""),
                    "フェーズ": str(q.get("phase", ""))[:8], "速度": round(_f(q, "current_speed"), 2), "v_std": round(_f(q, "v_std"), 2),
                    "帯": bool(on), "帯の上端": (round(float(top), 1) if top is not None else ""),
                    "上端の目標": (SF.band_target_top(dict(q)) if running else ""),
                    "遅延回復の走りで見込む": bool(_f(q, "fc_rec_on") >= 0.5), "重なる": bool(running and SF.rec_overlap(dict(q))),
                    "先行の発車まで[s]": round(_f(q, "fc_dep_nom"), 1),
                    "追いつく_標準[s]": q.get("fc_catch_std"), "追いつく_遅延回復[s]": q.get("fc_catch_rec"),
                    "発車の見込み−追いつく見込み[s]": (round(gap, 1) if gap is not None else ""),
                    "停止限界に着く_標準[s]": q.get("fc_reach_std"), "停止限界に着く_遅延回復[s]": q.get("fc_reach_rec"),
                    "通算の遅れ[s]": round(_f(q, "total_delay"), 1), "駅まで[m]": round(_f(q, "dist_to_next_station"), 0),
                    "停止限界まで[m]": round(_f(q, "dist_to_stop_limit"), 0), "区間": int(_f(q, "section"))})
    return pd.DataFrame(out)


def _pilot(picks, n_per_group):
    """各グループの選んだ状態から、区分を順に回して n_per_group 個ずつ試し評価に回す（残りは各ファイルへ）。"""
    pilot = []
    for grp in GROUPS:
        by = defaultdict(list)
        for i, s in picks[grp]:
            by[s].append((i, s))
        order, keys = [], list(by)
        while len(order) < n_per_group and any(by[k] for k in keys):
            for k in keys:
                if by[k] and len(order) < n_per_group:
                    order.append(by[k].pop(0))
        pilot += [(grp, i, s) for i, s in order]
        picks[grp] = [x for k in keys for x in by[k]]
    return pilot


def main():
    ap = argparse.ArgumentParser(description="v22（帯の上端45km/h・遅れているときの見込みと重なる局面・駅の近くは惰行で入る）の評価用CSVを作る（v22_staging から動かす）")
    ap.add_argument("--states-o", type=int, default=70, help="01 重なる局面と遅れているときの見込みの状態の数（1状態あたり3行まで）")
    ap.add_argument("--states-n", type=int, default=60, help="02 帯の上端45km/h の状態の数")
    ap.add_argument("--states-a", type=int, default=40, help="03 駅の近くは惰行で入るの状態の数")
    ap.add_argument("--pilot", type=int, default=8, help="00 試し評価に回す状態の数（グループごと）")
    ap.add_argument("--max-04", type=int, default=500, help="04 基準変更の行の上限（互いに離れた順に選ぶ。0 なら全部）")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    ap.add_argument("--skip-04", action="store_true", help="04 基準変更を数えない（新しい状態だけ確かめるとき）")
    a = ap.parse_args()
    t0 = time.time()
    r04 = [] if a.skip_04 else rows_04(a.workers)

    cand_path = os.path.join("coverage_ymulti", "candidates_v22.pkl")
    saved = joblib.load(cand_path) if a.reuse_candidates and os.path.exists(cand_path) else None
    if isinstance(saved, dict) and "jobs" in saved:
        jobs, cands = saved["jobs"], saved["cands"]
        print(f"前回集めた候補を使います: {len(cands):,} 状態（{saved.get('made', '')}）")
    else:
        jobs, cands = build_jobs(DQN_JOBS_DEFAULT), []
        print(f"シナリオ {len(scenarios())} 本 × 走らせ方 {len(POLICIES)}・DQN の再生 {sum(j[0] == 'dqn' for j in jobs)} 本 / 並列 {a.workers}",
              flush=True)
        for sec in (0, 1):
            SF.coast_table(sec)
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
    want = {"O": a.states_o, "N": a.states_n, "A": a.states_a}
    picks, tabs = {g: [] for g in GROUPS}, {}
    for grp in GROUPS:
        sub_all = np.where(cd["cat"].str.startswith(grp + "|").values)[0]
        if len(sub_all) == 0:
            tabs[grp] = pd.DataFrame()
            print(f"\n[{FILES[grp]}] 候補なし")
            continue
        strata = cd["cat"].values[sub_all]
        counts = pd.Series(strata).value_counts()
        q = V8.alloc_sqrt(counts, want[grp] + a.pilot, floor=1)
        q = np.minimum(q, counts.reindex(q.index)).astype(int)     # 候補の数は超えない
        for s, qq in q.items():
            if qq <= 0:
                continue
            sub = sub_all[strata == s]
            # DQN が通った状態を少し優先し、v20 と v22 の値の差が大きい状態を優先する（学習データからの遠さに上乗せ）
            seed = d_train[sub] + 0.5 * (cd["src"].values[sub] == "dqn") + cd["gap"].values[sub]
            sel = farthest_points(Xs[sub], int(qq), seed)
            picks[grp] += [(int(sub[j]), s) for j in sel]
        tabs[grp] = pd.DataFrame({"候補": counts, "選ぶ": q}).fillna(0).astype(int).sort_values("選ぶ", ascending=False)
        print(f"\n[{FILES[grp]}] 候補 {len(sub_all):,} 状態（DQN の再生 {int((cd['src'].values[sub_all] == 'dqn').sum()):,}）")
        print(tabs[grp].to_string())
    pilot = _pilot(picks, a.pilot)
    print(f"\n[{FILES['pilot']}] {len(pilot)} 状態（グループごとに最大 {a.pilot}）")
    if r04 and a.max_04 and len(r04) > a.max_04:
        X1 = sc.transform(np.vstack([rf.state_vector(r, cols) for r in r04]))
        order = farthest_points(X1, a.max_04, np.zeros(len(r04)))
        print(f"[04] 基準変更 {len(r04):,} 行のうち、互いに離れた順に {len(order):,} 行を書く（残りは学習から外れる）")
        r04 = [r04[i] for i in order]
    if a.plan:
        print(f"\n（{time.time() - t0:.0f} 秒）")
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    wantk = defaultdict(dict)
    for grp, lst in picks.items():
        for i, s in lst:
            wantk[int(cd.at[i, "ji"])][int(cd.at[i, "k"])] = (i, s, grp)
    for grp, i, s in pilot:
        wantk[int(cd.at[i, "ji"])][int(cd.at[i, "k"])] = (i, s, "pilot")
    items = [(ji, jobs[ji], set(ks)) for ji, ks in sorted(wantk.items())]
    got = {}
    for part in G17B._pool_map(_variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
        for ji, k, trial, pos in part:
            got[(ji, k)] = (trial, pos)
    states = {g: [] for g in GROUPS + ("pilot",)}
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
    for grp in ("pilot",) + GROUPS:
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
    if r04:
        V8.write_rows(a.out_dir, FILES["04"], r04)
        reference_table(r04).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FILES['04']}"), index=False, encoding="utf-8-sig")
        total += len(r04)
    pd.DataFrame([{"シナリオ": n, **{k: v for k, v in kw.items()}} for n, kw in scenarios()]).to_csv(
        os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False, encoding="utf-8-sig")
    print(f"合計 {total:,} 行 → {a.out_dir}/（{time.time() - t0:.0f} 秒）")


if __name__ == "__main__":
    main()
