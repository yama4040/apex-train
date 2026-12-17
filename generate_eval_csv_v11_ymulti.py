# -*- coding: utf-8 -*-
"""
v11（2026-10-22・利用者の判断）で必要になる評価用データと、まだ解決できていない局面の網羅性を高めるデータを
LLM 評価用CSVにする（設計メモ §10.51）。v10 の評価用データ（評価用csv_Yamagata_v10/・未評価）はこれで置き換える。

v11 の規則（利用者の判断）
  ・先行が予告なく次駅で標準停車を過ぎても止まっている → 加速をやめて惰行。惰行で駅間に止まるのは好ましくないので、
    5km/h以下に落ちたら目安の速度（勾配を考えた20〜30km/h）まで力行してまた惰行し、這って駅に近づく（値は確定）
  ・先行が停車を延ばしたあと発車した直後 → 加速して遅れを取り戻すか惰行のままかは LLM が判断する（力行の余地を示す）
  ・指令で先行が長く止まる → 先行が運転を再開する（当該駅を発車する）まで駅で待つ。指令の時間は目安で、学習では ±120秒ばらつかせる

出力: 評価用csv_Yamagata_v11/（評価ランナーはファイル名の順に処理する。**重要な順に並べてある**）
  01_指令の待ちと発車直後_基準変更.csv  学習データのうち v11 で基準が変わった行のうち、指令で待つ駅停車と、先行が停車を延ばしたあと
                                         発車した直後の走行（全行）
  02_v11の新しい状態.csv                 v11 で新しく出会う状態。予告なしに先行が次駅で長く止まるシナリオと、指令の時間がずれるシナリオを、
                                         標準運転（力行⇔制動の繰り返しになる）・ルール貪欲（1歩ごとにルール報酬が最も高いノッチ＝v11 の理想に近い）・
                                         這う運転・惰行で駅間に止まる運転・停止限界で這い寄る運転・運転再開まで待つ／目安で発車する停車・
                                         DQN のテスト走行の再生で走らせて選ぶ
                                           N1 先行の停車延長・這う局面（rule_reward_ymulti.overstay_crawl_case が当たる。局面の名前で区分）
                                           N2 先行の停車延長・這う規則の外（信号の速度付近・停止限界の手前の制動。先行待ちは除く）
                                           N3 先行が停車を延ばしたあと発車した直後（LLM が判断する局面）
                                           N4 駅停車中・先行が見込みを超えて止まっている（指令で運転再開まで待つ／指令なし）
                                           N5 駅停車中・指令で止まっていた先行が運転を再開した直後
  03_まだ解決できていない局面.csv        U1 発車した駅のホームで止まっている  U2 停止限界の手前で這う（先行がまだ次駅・延長なし）
                                         U3 前後に列車がいるときの遅延回復   U4 DQN のテスト走行のうち学習データから遠い状態
  04_停車延長とA案_基準変更.csv          学習データのうち v10（A案）か v11（停車延長中の走行）で基準が変わった残りの行。
                                         互いに離れた順に並べてあるので、途中で止めても偏らない（時間がなければ評価しなくてよい）
  参考/  状態の一覧（局面・主な数値・v11 のルール報酬）・区分の表・シナリオの一覧

01・04 の行は元の run_id に番号（"01__"・"04__"）を付けただけなので、refresh_train_data_ymulti の「同じ状態は最も新しいラベルだけ」で
古いラベルと置き換わる。v10 で値が変わる行（先行の停車の延長の見込み＝A案）は、A案の先行クリア残時間・目標速度・現示回避速度に直す。

選び方（02・03）: 局面 × 区間 × 列車 × 指令 の区分に √件数で配り、区分の中では互いに離れた順に選ぶ（特徴量を標準化した距離）。
U4 だけは学習データ置き場からの最近傍距離が、学習データどうしの最近傍距離の95%点より遠い状態から選ぶ。走行中は3ノッチ、
停車中は待機と発車の組（禁止された行動は除く）。多めに選んでから、区分の中で後に選んだ状態を外して行数を合わせる。

使い方:
    uv run python generate_eval_csv_v11_ymulti.py --plan              # 候補の数と配り方だけ
    uv run python generate_eval_csv_v11_ymulti.py                     # 書き出す
    uv run python generate_eval_csv_v11_ymulti.py --reuse-candidates  # 前回集めた候補を使い回す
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
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_trains_ymulti as TR
import generate_eval_csv_v8_ymulti as V8
import generate_eval_csv_v10_ymulti as V10
from generate_eval_csv_visited_ymulti import farthest_points, available_cycles

DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261022153520_split")
OUT_DIR = "評価用csv_Yamagata_v11"
STOP_MODE = "rough"            # 決まった方策の停止のモード（次の DQN と同じ）。DQN の再生は記録したときのモード
C_, P_, B_ = COV.C_, COV.P_, COV.B_
_num = TR._num
GROUP_LABEL = {
    "N1": "先行の停車延長・這う局面",
    "N2": "先行の停車延長・這う規則の外（信号の速度付近・停止限界の手前）",
    "N3": "先行が停車を延ばしたあと発車した直後（LLM が判断）",
    "N4": "駅停車中・先行が見込みを超えて止まっている",
    "N5": "駅停車中・指令で止まっていた先行が運転を再開した直後",
    "U1": "発車した駅のホームで止まっている",
    "U2": "停止限界の手前で這う（先行がまだ次駅・延長なし）",
    "U3": "前後に列車がいるときの遅延回復",
    "U4": "DQN が通った状態のうち学習データから遠いもの",
}
SAMPLE_GAP = {"N1": 3.0, "N2": 2.0, "N3": 2.0, "N4": 5.0, "N5": 2.0, "U1": 1.0, "U2": 1.0, "U3": 3.0, "U4": 3.0}
SHARE_N = {"N1": 0.34, "N2": 0.12, "N3": 0.22, "N4": 0.20, "N5": 0.12}
SHARE_U = {"U1": 0.25, "U2": 0.25, "U3": 0.25}       # U4 は残り（--far-share）
ROWS_PER_STATE = {"N1": 3.0, "N2": 2.8, "N3": 3.0, "N4": 2.0, "N5": 2.0,
                  "U1": 2.6, "U2": 2.6, "U3": 3.0, "U4": 2.7}
RESUME_NEAR_M = 1000.0         # N5: 運転を再開した先行が、自列車の次駅からこの距離以内にいる間を「直後」とする
DISPATCH_SHIFTS = (-120.0, -60.0, 0.0, 60.0, 120.0)   # 指令の時間（目安）からの実際の停車のずれ（学習のばらつき ±120秒）


# =============================================================================
# シナリオと走らせ方
# =============================================================================
def build_scenarios():
    f = CFG.f_train_csv
    sc = []
    # O: 予告なしに先行が次駅で長く止まる（区間1: 蚕桑に120〜420秒／区間0: 白兎に300・420秒）。v10 と同じ
    for coast in (50, 65):
        for b, c in ((30, 120), (30, 180), (30, 300), (30, 420), (300, 30), (420, 30)):
            for hw in (90, 120):
                for d in (0.0, 30.0):
                    for bd in (None, 120.0):
                        kw = {"f_train_csv": f(coast, b, c), "headway": float(hw)}
                        if d:
                            kw["delay"] = d
                        if bd is not None:
                            kw["backward_delay"] = bd
                        sc.append((f"O_v{coast}_b{b}_c{c}_hw{hw}_d{int(d)}_bw{'なし' if bd is None else int(bd)}", kw))
        # 白兎で長く止まる先行を、起点駅の停車から待つ（予告なし）
        for b in (300, 420):
            for hw in (90, 120):
                sc.append((f"Os_v{coast}_b{b}_hw{hw}", {"f_train_csv": f(coast, b, 30), "headway": float(hw), "start_dwell": True}))
    # D: 指令で先行が長く止まり、実際の停車が指令の時間（目安）からずれる（apex_ymulti の学習・テストの Sim6 と同じ作り）
    for dtype in CFG.DISPATCH_HOLD_TYPES:
        exp = CFG.DISPATCH_TYPES[dtype]["forward_dwell"]
        if not exp or CFG.DISPATCH_TYPES[dtype].get("terminate_after_dwell") is not None:
            continue                                       # 人身事故は停車120秒で運転見合わせとして終わるので、ずれを試す意味がない
        for st in (1, 2):
            for shift in DISPATCH_SHIFTS:
                for bd in (None, 120.0):
                    kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(65, dtype, st), "headway": 120.0,
                          "dispatch": {"type": dtype, "station": st},
                          "forward_dwell": {st: max(60.0, exp + shift)}}
                    if st == 1:
                        kw["start_dwell"] = True
                    if bd is not None:
                        kw["backward_delay"] = bd
                    sc.append((f"D_{dtype}_st{st}_{int(shift):+d}_bw{'なし' if bd is None else int(bd)}", kw))
    # R: 前後に列車がいるときの遅延回復（v10 と同じ）
    for d in (30.0, 60.0):
        for hw in (120.0, 150.0):
            for bd in (0.0, 120.0):
                sc.append((f"R_d{int(d)}_hw{int(hw)}_bw{int(bd)}",
                           {"delay": d, "f_train_csv": f(65, 30, 30), "headway": hw, "backward_delay": bd}))
    # H: 発車した駅のホーム（先行が近くて塞いでいる／先行なし。v10 と同じ）
    for coast in (50, 65):
        for hw in (60, 90):
            sc.append((f"H_v{coast}_hw{hw}", {"f_train_csv": f(coast, 30, 30), "headway": float(hw)}))
    sc.append(("H_solo", {}))
    names = [n for n, _ in sc]
    assert len(names) == len(set(names)), "シナリオの名前が重なっている"
    for n, kw in sc:
        if kw.get("f_train_csv"):
            assert os.path.exists(kw["f_train_csv"]), f"先行列車のCSVがありません: {kw['f_train_csv']}（{n}）"
    return sc


def latest_cycles(run, n=2):
    """テストが最後まで終わった最新の n サイクル。"""
    return available_cycles(run)[-n:]


def build_jobs(dqn_run, dqn_cycles):
    """(種類, 方策, 停車の方策, シナリオ名) または ("dqn", run, cycle, case) のリスト。"""
    jobs = []
    for sname, _kw in build_scenarios():
        if sname.startswith("O_"):
            for pol, dk in (("std", "on_time"), ("std", "until_fwd"), ("greedy", "greedy"), ("crawl", "on_time"),
                            ("coast_stop", "on_time"), ("creep", "on_time")):
                jobs.append(("pol", pol, dk, sname))
        elif sname.startswith("Os_"):
            for pol, dk in (("std", "until_fwd"), ("greedy", "greedy"), ("crawl", "wait_for_forward")):
                jobs.append(("pol", pol, dk, sname))
        elif sname.startswith("D_"):
            for pol, dk in (("std", "resume"), ("std", "estimate"), ("greedy", "greedy")):
                jobs.append(("pol", pol, dk, sname))
        elif sname.startswith("R_"):
            for pol, dk in (("recover", "on_time"), ("std", "on_time"), ("greedy", "greedy")):
                jobs.append(("pol", pol, dk, sname))
        else:
            for pol in ("hes2", "hes5", "hes_blocked"):
                jobs.append(("pol", pol, "on_time", sname))
    if dqn_run and os.path.isdir(dqn_run):
        for c in (dqn_cycles or latest_cycles(dqn_run)):
            for ci in range(64):
                p = os.path.join(dqn_run, f"{c}_{ci}.csv")
                if os.path.exists(p) and os.path.exists(p[:-4] + "_meta.json"):
                    jobs.append(("dqn", os.path.basename(os.path.normpath(dqn_run)), c, ci))
    return jobs


def overstay_action(env, st, kind):
    """先行が予告なく停車を延ばしているときの走行（check_reward_sanity_ymulti.overstay_policy と同じ）。延長の前・発車後は標準運転。"""
    import check_reward_sanity_ymulti as S
    return S.overstay_policy(kind)(env, st)


def dispatch_dwell_action(env, kind):
    """指令で長く止まる先行を待つ駅停車（check_reward_sanity_ymulti.dispatch_hold_policy と同じ）。
    resume＝運転再開まで待つ・estimate＝指令の時間（目安）で見込んだ先行クリア残時間で発車を決める。"""
    import check_reward_sanity_ymulti as S
    return S.dispatch_hold_policy(kind)(env, {})


def run_action(env, st, pol):
    if pol in ("crawl", "coast_stop"):
        return overstay_action(env, st, pol)
    return V10.run_action(env, st, pol)


def walk(env, job, scenarios, before=None, after=None, max_steps=30000):
    """job を走らせる（generate_eval_csv_v10_ymulti.walk に、v11 の走り方と停車の方策を足したもの）。"""
    if job[0] == "dqn":
        return V10.walk(env, job, scenarios, before=before, after=after, max_steps=max_steps)
    _, pol, dk, sname = job
    env.reset(**scenarios[sname])
    st = {}
    done, k = False, 0
    while not done and k < max_steps:
        if before:
            before(k)
        if env.is_dwelling:
            st["braking"] = False
            if dk == "greedy":
                a = V10.greedy_action(env, st)
            elif dk == "until_fwd":
                a = V8.safe(env, V10.until_fwd_action(env))
            elif dk in ("resume", "estimate"):
                a = V8.safe(env, dispatch_dwell_action(env, dk))
            else:
                a = V8.safe(env, V8.dwell_act(env, dk))
        else:
            a = V8.safe(env, run_action(env, st, pol))
        _o, _r, done = env.step(a)
        if after:
            after(k, a)
        k += 1


# =============================================================================
# 局面
# =============================================================================
def crawl_name(r):
    """這う局面の短い名前（overstay_crawl_case の局面の名前から）。"""
    c = RR.overstay_crawl_case(r)
    if c is None:
        return None
    name = c[0]
    for key, short in (("km/h以下", "5km/h以下"), ("力行している途中", "力行の途中"), ("惰行に移った直後", "惰行に移った直後"),
                       ("加速をやめて惰行", "惰行")):
        if key in name:
            return short
    return "その他"


def resumed_after_dispatch(r):
    """駅停車中、指令で長く止まっていた先行が当該駅（自列車の次駅）を発車した直後か（N5）。"""
    dtype = str(r.get("dispatch_type") or "none")
    if not (_num(r, "is_dwelling") >= 0.5 and dtype in CFG.DISPATCH_HOLD_TYPES
            and _num(r, "dispatch_station_ahead", -1.0) == 1.0 and str(r.get("forward_departed_next") or "") == "発車済み"):
        return False
    f_exist, f_dist, _fv = rf.extract_forward_info(str(r.get("forward_info", "")))
    return f_exist >= 0.5 and f_dist - _num(r, "dist_to_next_station") <= RESUME_NEAR_M


def group_of(r, env):
    dwell = _num(r, "is_dwelling") >= 0.5
    if str(r.get("phase", "")).startswith("駅停車完了"):
        return None
    if dwell:
        if _num(r, "dwell_elapsed") < _num(r, "dwell_min", CFG.DWELL_MIN) - 1e-6:
            return None                                    # 最低停車の前は発車を選べない（待機の1行だけになる）
        if RR.dispatch_hold_waiting(r) or V10.beyond_expected(r) > CFG.OBSERVED_DWELL_LOOKAHEAD_S:
            return "N4"
        if resumed_after_dispatch(r):
            return "N5"
        return "U4"
    if RR.forward_overstaying(r):
        if RR.waiting_at_limit(r):
            return None                                    # 先行待ちはどのノッチも0.5（v11 で値が変わらない）
        return "N1" if crawl_name(r) is not None else "N2"
    if RR.after_overstay_departure(r):
        return "N3"
    if env.speed <= 0.5 and V10.at_platform(env):
        return "U1"
    if (env.forward_clear_remaining_time > 0.0 and 0.5 < _num(r, "current_speed") <= 10.0
            and _num(r, "dist_to_stop_limit", 1e9) <= 40.0 and _num(r, "dist_to_next_station") > 20.0):
        return "U2"
    has_train = TR.trains(r) is not None
    if has_train and "delay_recovery" in [m[0] for m in rf.active_modes(r)]:
        return "U3"
    return "U4"


def stratum(g, r):
    disp = "指令なし" if str(r.get("dispatch_type") or "none") == "none" else "指令あり"
    sec = int(_num(r, "section"))
    s = f"{g}|区間{sec}|{TR.trains(r) or '列車なし'}|{disp}"
    if g == "N1":
        s += f"|{crawl_name(r)}"
    return s


# =============================================================================
# 並列の1単位
# =============================================================================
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
    envs, cands = {}, []
    for ji, job in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]
        last = {}

        def after(k, a, ji=ji, env=env, last=last, job=job):
            r = env.last_raw_state
            g = group_of(r, env)
            if g is None or (g == "U4" and job[0] != "dqn"):
                return
            departing = _num(r, "is_dwelling") >= 0.5 and a == P_
            if not departing and env.t - last.get(g, -1e9) < SAMPLE_GAP[g] - 1e-9:
                return
            last[g] = env.t
            cands.append((ji, k, g, dict(r)))
        walk(env, job, scenarios, after=after)
    return cands


def _variants_chunk(items):
    """選んだ状態の直前まで作り直し、許される各ノッチを1歩進めた行を返す。"""
    scenarios = dict(build_scenarios())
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
            forb = list(env.forbidden_action)              # 禁止のフラグは元の状態で1回だけ取る
            trial = [B_, P_] if env.is_dwelling else [C_, P_, B_]
            for b in trial:
                if forb[b]:
                    continue
                env.restore(snap)
                env.step(b)
                raw = dict(env.last_raw_state)
                s, part = ks[k]
                raw["run_id"] = f"v11{part}__{V10.job_tag(job)}__k{k}__{COV.TAG[b]}"
                raw["cov_stratum"] = s
                raw["_part"] = part
                raw["_key"] = (ji, k)
                out.append(raw)
            env.restore(snap)
        walk(env, job, scenarios, before=before)
    return out


def _pool_map(fn, items, workers, parts):
    from concurrent.futures import ProcessPoolExecutor
    chunks = [items[i::parts] for i in range(parts)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(fn, chunks)


# =============================================================================
# 選び方（generate_eval_csv_v10_ymulti と同じ。局面の割合と1状態あたりの行数だけ v11 のもの）
# =============================================================================
def pick_spread(cd, X, ix, rows_target, share):
    """局面ごとの割合で状態を配り、局面の中の区分に √件数で配ってから、区分の中で互いに離れた順に選ぶ。"""
    strata = cd["_stratum"].values[ix]
    groups = cd["_g"].values[ix]
    rps = np.mean([ROWS_PER_STATE[g] for g in share])
    want = int(math.ceil(rows_target / rps * 1.15))
    qg = V10.alloc_groups(pd.Series(groups).value_counts(), want, share)
    counts = pd.Series(strata).value_counts()
    q = pd.concat([V8.alloc_sqrt(counts[[s for s in counts.index if s.split("|")[0] == g]], int(qg[g]))
                   for g in qg.index if qg[g] > 0]).astype(int) if (qg > 0).any() else pd.Series(dtype=int)
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = ix[np.where(strata == s)[0]]
        Xs = X[sub]
        sel = farthest_points(Xs, int(qq), np.linalg.norm(Xs - Xs.mean(axis=0), axis=1))
        picks += [(int(sub[j]), s, rank) for rank, j in enumerate(sel)]
    tab = pd.DataFrame({"候補": counts, "選ぶ（削る前）": q}).fillna(0).astype(int).sort_values("選ぶ（削る前）", ascending=False)
    return picks, tab


def reference_table(rows):
    out = []
    for r in rows:
        g = str(r.get("cov_stratum", "R")).split("|")[0]
        crawl = RR.overstay_crawl_case(r) if _num(r, "is_dwelling") < 0.5 else None
        out.append({
            "run_id": r.get("run_id"), "局面": g, "局面の説明": GROUP_LABEL.get(g, "v10・v11 で基準が変わった行"),
            "区分": r.get("cov_stratum", ""), "ノッチ": r.get("current_notch"),
            "モード": rf.decide_mode(r), "v11のルール報酬": round(RR.evaluate(r), 3),
            "這う局面": crawl[0] if crawl else "", "這う目安の速度": RR.crawl_top_speed(r) if crawl else "",
            "発車直後": bool(RR.after_overstay_departure(r)), "指令で待つ": bool(RR.dispatch_hold_waiting(r)),
            "速度": round(_num(r, "current_speed"), 2), "停止限界まで[m]": round(_num(r, "dist_to_stop_limit", 0.0), 1),
            "先行クリア残[s]": round(_num(r, "forward_clear_remaining_time"), 1),
            "先行の停車経過[s]": round(_num(r, "forward_dwell_elapsed"), 1),
            "先行の見込み超過[s]": round(V10.beyond_expected(r), 1), "現示回避速度": r.get("signal_free_speed"),
            "停車経過[s]": round(_num(r, "dwell_elapsed"), 1),
            "状況の余裕[s]": round(_num(r, "time_to_stop_limit") - 30.0 - _num(r, "forward_clear_remaining_time"), 1),
            "遅れ[s]": round(_num(r, "total_delay"), 1), "指令": r.get("dispatch_type"),
            "列車": TR.trains(r) or "なし",
        })
    return pd.DataFrame(out)


# =============================================================================
# 01・04: 学習データのうち v10・v11 で基準が変わった行
# =============================================================================
PART_HOLD = "指令で長く止まる先行の運転再開まで駅で待つ"
PART_AFTER = "先行が停車を延ばしたあと発車した直後"
PART_CRAWL = "先行の停車延長中の惰行・這って近づく運転"


def changed_rows():
    """(01 の行, 04 の行)。01＝v11 の指令の待ち・発車直後、04＝v10（A案）か v11 の停車延長中の走行で基準が変わった残り。
    同じ状態（refresh_train_data_ymulti.state_key）は1回だけ。A案で値が変わる行は A案の値に直す。"""
    from refresh_train_data_ymulti import state_key
    first, rest, seen = [], [], set()
    for p in sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))):
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
        if d.empty:
            continue
        m10 = PV.changed_in_v10(d).fillna(False)
        p11 = {k: v.fillna(False) for k, v in PV.changed_in_v11_parts(d).items()}
        for r, a10, hold, after, crawl in zip(d.to_dict("records"), m10, p11[PART_HOLD], p11[PART_AFTER], p11[PART_CRAWL]):
            if not (a10 or hold or after or crawl):
                continue
            k = state_key(r)
            if k in seen:
                continue
            seen.add(k)
            q = PV.v10_row(r)
            q = dict(q if q is not None else r)
            why = ("v11 指令の待ち" if hold else "v11 発車直後" if after else
                   "v11 停車延長中の走行" + ("・v10 A案" if a10 else "") if crawl else "v10 A案")
            q["cov_stratum"] = f"R|{why}|{os.path.basename(p)}"
            (first if (hold or after) else rest).append(q)
    return first, rest


def order_spread(rows):
    """行を、状態の特徴量で互いに離れた順に並べる（途中で評価を止めても偏らないように）。"""
    if len(rows) <= 2:
        return rows
    X = StandardScaler().fit_transform(rf.build_state_matrix(pd.DataFrame(rows))[0])
    sel = farthest_points(X, len(X), np.linalg.norm(X - X.mean(axis=0), axis=1))
    chosen = set(sel)
    return [rows[i] for i in sel] + [rows[i] for i in range(len(rows)) if i not in chosen]


def renumber(rows, num):
    """元の run_id に番号を付ける（"01__"。state_key は番号を外して元の行と同じ状態とみなす）。"""
    for r in rows:
        r["run_id"] = f"{num:02d}__" + str(r.get("run_id", ""))
    return rows


# =============================================================================
def main():
    global STOP_MODE
    ap = argparse.ArgumentParser(description="v11 で必要な評価用データと、まだ解決できていない局面の網羅性の評価用CSVを作る")
    ap.add_argument("--new-rows", type=int, default=450, help="02 v11 の新しい状態の行数（既定450）")
    ap.add_argument("--open-rows", type=int, default=300, help="03 まだ解決できていない局面の行数（既定300）")
    ap.add_argument("--far-share", type=float, default=0.30, help="03 のうち U4（学習データから遠い状態）に回す割合")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=None, help="DQN のテストを再生するサイクル（既定は最新の2つ）")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    cand_path = os.path.join("coverage_ymulti", f"candidates_v11_{os.path.basename(os.path.normpath(a.dqn_run or 'none'))}.pkl")
    scenarios = build_scenarios()
    jobs = build_jobs(a.dqn_run, a.dqn_cycles)
    cyc = sorted({j[2] for j in jobs if j[0] == "dqn"})
    print(f"停止のモード（決まった方策）: {STOP_MODE} / シナリオ {len(scenarios)} 本 / 走らせる走行 {len(jobs)} 本"
          f"（決まった方策 {sum(j[0] != 'dqn' for j in jobs)}・DQN {sum(j[0] == 'dqn' for j in jobs)}〔{a.dqn_run} の {cyc}〕）"
          f" / 並列 {a.workers}")

    # --- 0. v10・v11 で基準が変わった行（学習データ置き場から） ---
    rows_01, rows_04 = changed_rows()
    by01 = pd.Series([str(r["cov_stratum"]).split("|")[1] for r in rows_01]).value_counts().to_dict()
    by04 = pd.Series([str(r["cov_stratum"]).split("|")[1] for r in rows_04]).value_counts().to_dict()
    print(f"01 指令の待ちと発車直後（基準変更）: {len(rows_01)} 行 {by01}")
    print(f"04 停車延長と A案（基準変更）: {len(rows_04)} 行 {by04}")

    # --- 1. 候補を集める ---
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
    cd = pd.DataFrame([r for _, _, _, r in cands])
    cd["_job"] = [j for j, _, _, _ in cands]
    cd["_k"] = [k for _, k, _, _ in cands]
    cd["_g"] = [g for _, _, g, _ in cands]
    cd["_raw"] = [r for _, _, _, r in cands]
    del cands
    cd = cd.drop_duplicates(["_job", "_k"]).reset_index(drop=True)
    X0 = rf.build_state_matrix(cd.drop(columns=["_raw"]))[0]
    _u, first = np.unique(np.round(X0, 5), axis=0, return_index=True)
    keep = np.sort(first)
    print(f"候補 {len(cd):,} 状態のうち、特徴量が同じものをまとめて {len(keep):,} 状態")
    cd = cd.iloc[keep].reset_index(drop=True)
    X0 = X0[keep]
    cd["_stratum"] = [stratum(g, r) for g, r in zip(cd["_g"], cd["_raw"])]
    src = np.array(["DQN" if jobs[j][0] == "dqn" else "決まった方策" for j in cd["_job"]])
    tab_g = pd.crosstab(cd["_g"], src)
    tab_g["説明"] = [GROUP_LABEL[g] for g in tab_g.index]
    print("\n局面ごとの候補（状態の数）")
    print(tab_g.to_string())

    # --- 2. 選ぶ ---
    X = StandardScaler().fit_transform(X0)
    keys = {i: (int(j), int(k)) for i, (j, k) in enumerate(zip(cd["_job"], cd["_k"]))}
    isN = cd["_g"].isin(list(SHARE_N)).values
    isU = cd["_g"].isin(list(SHARE_U)).values
    isU4 = (cd["_g"] == "U4").values
    picks_n, tab_n = pick_spread(cd, X, np.where(isN)[0], a.new_rows, SHARE_N)
    rows_u_far = int(round(a.open_rows * a.far_share))
    picks_u, tab_u = pick_spread(cd, X, np.where(isU)[0], a.open_rows - rows_u_far, SHARE_U)
    cov = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
                     for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))], ignore_index=True)
    Xcov = rf.build_state_matrix(cov)[0]
    sc = StandardScaler().fit(Xcov)
    picks_f, tab_f = V10.pick_far(cd, sc.transform(Xcov), sc.transform(X0), np.where(isU4)[0],
                                  int(math.ceil(rows_u_far / ROWS_PER_STATE["U4"] * 1.2)))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    for lab, tab in (("02 v11 の新しい状態", tab_n), ("03 U1〜U3", tab_u), ("03 U4 学習データから遠い", tab_f)):
        print(f"\n[{lab}] 区分の表")
        print(tab.to_string())
        print(f"  区分 {len(tab)} 個・選ぶ状態（削る前）{int(tab['選ぶ（削る前）'].sum())}")
    if a.plan:
        return

    # --- 3. 作り直して、選んだ状態で各ノッチを1歩進めた行を作る ---
    want = defaultdict(dict)
    for part, picks in (("n", picks_n), ("u", picks_u), ("f", picks_f)):
        for i, s, _rank in picks:
            want[int(cd.at[i, "_job"])][int(cd.at[i, "_k"])] = (s, part)
    items = [(ji, jobs[ji], ks) for ji, ks in sorted(want.items())]
    rows = []
    for part in _pool_map(_variants_chunk, items, a.workers, a.workers * 2):
        rows += part
    by_part = defaultdict(list)
    for r in rows:
        by_part[r["_part"]].append(r)
    rows_n, nd_n = V8.trim_rows(by_part["n"], picks_n, a.new_rows, keys)
    rows_u, nd_u = V8.trim_rows(by_part["u"], picks_u, a.open_rows - rows_u_far, keys)
    rows_f, nd_f = V8.trim_rows(by_part["f"], picks_f, rows_u_far, keys)
    print(f"[02] 作った行 {len(by_part['n']):,} → {nd_n} 状態を外して {len(rows_n):,} 行 / "
          f"[03 U1〜U3] {len(by_part['u']):,} → {nd_u} 状態を外して {len(rows_u):,} 行 / "
          f"[03 U4] {len(by_part['f']):,} → {nd_f} 状態を外して {len(rows_f):,} 行")

    rows_open = sorted(rows_u + rows_f, key=lambda r: (str(r["cov_stratum"]).split("|")[0], str(r["run_id"])))
    rows_n = sorted(rows_n, key=lambda r: (str(r["cov_stratum"]).split("|")[0], str(r["run_id"])))
    rows_01 = renumber(order_spread(rows_01), 1)
    rows_04 = renumber(order_spread(rows_04), 4)
    for fname, rr in (("01_指令の待ちと発車直後_基準変更.csv", rows_01), ("02_v11の新しい状態.csv", rows_n),
                      ("03_まだ解決できていない局面.csv", rows_open), ("04_停車延長とA案_基準変更.csv", rows_04)):
        V8.write_rows(a.out_dir, fname, rr)
        ref = reference_table(rr)
        ref.to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{fname}"), index=False, encoding="utf-8-sig")
        print(f"     局面ごとの行数: {ref['局面'].value_counts().sort_index().to_dict()}")
    pd.concat([tab_n.assign(部="02"), tab_u.assign(部="03 U1〜U3"), tab_f.assign(部="03 U4")]).to_csv(
        os.path.join(a.out_dir, "参考", "区分の表.csv"), encoding="utf-8-sig")
    pd.DataFrame([{"シナリオ": n, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in kw.items()}}
                  for n, kw in scenarios]).to_csv(os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False,
                                                  encoding="utf-8-sig")
    n123 = len(rows_01) + len(rows_n) + len(rows_open)
    print(f"合計 {n123 + len(rows_04):,} 行（01 {len(rows_01)}・02 {len(rows_n)}・03 {len(rows_open)}・04 {len(rows_04)}）"
          f" / 01〜03 で {n123:,} 行")


if __name__ == "__main__":
    main()
