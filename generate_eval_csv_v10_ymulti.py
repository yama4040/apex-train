# -*- coding: utf-8 -*-
"""
v10（2026-10-22・利用者の判断＝A案）で必要になる評価用データと、まだ解決できていない局面の網羅性を高めるデータを、
合わせて約1,000行の LLM 評価用CSVにする（設計メモ §10.49）。

A案: 見込み（標準停車・指令の停車時間）を超えて先行が止まっている分は、超えた時間と同じくらいはまだ止まると見込む（最低15秒）。
以前は「超過＋15秒」で、予告のない長い停車でも先行クリア残時間が15秒に張り付いた（設計メモ §10.48）。

出力: 評価用csv_Yamagata_v10/（評価ランナーはファイル名の順に処理する）
  01_A案で基準が変わった行.csv   学習データのうち v10 で基準が変わった行（prompt_versions_ymulti.changed_in_v10）を、A案の
                                  先行クリア残・目標速度・現示回避速度に直したもの（run_id は元のまま）
  02_先行の停車の延長.csv          A案で新しく出会う状態。予告なしに先行が次駅で長く止まるシナリオを、標準運転・ルール貪欲
                                  （1歩ごとにルール報酬が最も高いノッチ＝A案での理想に近い走り方）・停止限界で這う走り方・
                                  駅で先行の発車まで待つ停車・DQN のテスト走行の再生で走らせ、先行が見込みを15秒より長く超えて
                                  止まっている状態を選ぶ
                                    N1 走行中・停止限界まで300mより遠い   N2 走行中・停止限界まで300m以内（先行待ちを除く）
                                    N3 駅停車中（最低停車のあと）
  03_まだ解決できていない局面.csv  U1 発車した駅のホームで止まっている（先行が塞いでいる／いない。起点のためらい）
                                  U2 停止限界の手前で這う（先行がまだ次駅にいる・0.5〜10km/h・停止限界まで40m以内）
                                  U3 前後に列車がいるときの遅延回復
                                  U4 DQN のテスト走行のうち学習データから遠い状態（上のどれにも当たらないもの）
  参考/  状態の一覧（局面・主な数値・v10 のルール報酬）・区分の表・シナリオの一覧

選び方: 局面 × 区間 × 列車 × 指令 の区分に √件数で配り、区分の中では互いに離れた順に選ぶ（特徴量106列を標準化した距離）。
U4 だけは学習データ置き場からの最近傍距離が、学習データどうしの最近傍距離の95%点より遠い状態から選ぶ。走行中は3ノッチ、
停車中は待機と発車の組（禁止された行動は除く）。多めに選んでから、区分の中で後に選んだ状態を外して行数を合わせる。

使い方:
    uv run python generate_eval_csv_v10_ymulti.py --plan              # 候補の数と配り方だけ
    uv run python generate_eval_csv_v10_ymulti.py                     # 書き出す
    uv run python generate_eval_csv_v10_ymulti.py --reuse-candidates  # 前回集めた候補を使い回す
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
import generate_eval_csv_ymulti as G
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_trains_ymulti as TR
import generate_eval_csv_v8_ymulti as V8
from generate_eval_csv_visited_ymulti import farthest_points, available_cycles

DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261021185307_split")
OUT_DIR = "評価用csv_Yamagata_v10"
STOP_MODE = "rough"            # 決まった方策の停止のモード（次の DQN と同じ）。DQN の再生は記録したときのモード
C_, P_, B_ = COV.C_, COV.P_, COV.B_
_num = TR._num
GROUP_LABEL = {
    "N1": "先行の停車の延長・走行中・停止限界まで300mより遠い",
    "N2": "先行の停車の延長・走行中・停止限界まで300m以内",
    "N3": "先行の停車の延長・駅停車中",
    "U1": "発車した駅のホームで止まっている",
    "U2": "停止限界の手前で這う（先行がまだ次駅）",
    "U3": "前後に列車がいるときの遅延回復",
    "U4": "DQN が通った状態のうち学習データから遠いもの",
}
SAMPLE_GAP = {"N1": 5.0, "N2": 2.0, "N3": 5.0, "U1": 1.0, "U2": 1.0, "U3": 3.0, "U4": 3.0}
SHARE_N = {"N1": 0.35, "N2": 0.35, "N3": 0.30}
SHARE_U = {"U1": 0.25, "U2": 0.25, "U3": 0.25}       # U4 は残り（--far-share）
ROWS_PER_STATE = {"N1": 3.0, "N2": 2.8, "N3": 2.0, "U1": 2.6, "U2": 2.6, "U3": 3.0, "U4": 2.7}


# =============================================================================
# シナリオと走らせ方
# =============================================================================
def build_scenarios():
    f = CFG.f_train_csv
    sc = []
    # O: 予告なしに先行が次駅で長く止まる（区間1: 蚕桑に120〜420秒／区間0: 白兎に300・420秒）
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
    # R: 前後に列車がいるときの遅延回復
    for d in (30.0, 60.0):
        for hw in (120.0, 150.0):
            for bd in (0.0, 120.0):
                sc.append((f"R_d{int(d)}_hw{int(hw)}_bw{int(bd)}",
                           {"delay": d, "f_train_csv": f(65, 30, 30), "headway": hw, "backward_delay": bd}))
    # H: 発車した駅のホーム（先行が近くて塞いでいる／先行なし）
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


def build_jobs(dqn_run, dqn_cycles):
    """(種類, 方策, 停車の方策, シナリオ名) または ("dqn", run, cycle, case) のリスト。"""
    jobs = []
    for sname, _kw in build_scenarios():
        if sname.startswith("O_"):
            for pol, dk in (("std", "on_time"), ("std", "wait_for_forward"), ("std", "until_fwd"), ("greedy", "greedy"),
                            ("creep", "on_time")):
                jobs.append(("pol", pol, dk, sname))
        elif sname.startswith("Os_"):
            for pol, dk in (("std", "wait_for_forward"), ("std", "until_fwd"), ("greedy", "greedy"), ("hes5", "on_time")):
                jobs.append(("pol", pol, dk, sname))
        elif sname.startswith("R_"):
            for pol, dk in (("recover", "on_time"), ("std", "on_time"), ("greedy", "greedy")):
                jobs.append(("pol", pol, dk, sname))
        else:
            for pol in ("hes2", "hes5", "hes_blocked"):
                jobs.append(("pol", pol, "on_time", sname))
    if dqn_run and os.path.isdir(dqn_run):
        for c in (dqn_cycles or available_cycles(dqn_run)[-2:]):
            for ci in range(64):
                p = os.path.join(dqn_run, f"{c}_{ci}.csv")
                if os.path.exists(p) and os.path.exists(p[:-4] + "_meta.json"):
                    jobs.append(("dqn", os.path.basename(os.path.normpath(dqn_run)), c, ci))
    return jobs


def job_tag(job):
    if job[0] == "dqn":
        return f"{job[1]}__c{job[2]}__ci{job[3]}"
    return f"{job[1]}__{job[2]}__{job[3]}"


def greedy_action(env, st):
    """ルール貪欲: 許される各ノッチを1歩試し、ルール報酬が最も高いノッチ（同点なら今のノッチ）。停車中は待機と発車。"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    trial = [B_, P_] if env.is_dwelling else [C_, P_, B_]
    cur = st.get("last")
    order = ([cur] if cur in trial else []) + [a for a in trial if a != cur]
    best, bv = None, -1e9
    for a in order:
        if forb[a]:
            continue
        env.restore(snap)
        env.step(a)
        v = env.last_llm_reward
        if v > bv + 1e-9:
            best, bv = a, v
    env.restore(snap)
    st["last"] = best
    return best if best is not None else B_


def until_fwd_action(env):
    """駅停車中、先行が次駅を発車するまで待つ（標準停車30秒は必ず・最大停車の手前まで）。A案で先行の停車の延長中の判断を集めるため。"""
    e = env.dwell_elapsed + CFG.DWELL_TIME_STEP
    if e < CFG.STD_DWELL:
        return B_
    if env.fowerd_train is not None and env.forward_departed_next != "発車済み" and e < CFG.DWELL_MAX - 1.0:
        return B_
    return P_


def creep_action(env, st):
    """標準運転。ただし先行がまだ次駅にいて停止限界の手前40m以内で止まったら、3秒に1回だけ1秒力行して這い寄る。"""
    r = env.last_raw_state or {}
    if (not env.is_dwelling and _num(r, "dist_to_stop_limit", 1e9) <= 40.0 and env.forward_clear_remaining_time > 0.0
            and _num(r, "dist_to_next_station") > 20.0):
        st["braking"] = False
        st["cnt"] = st.get("cnt", 0) + 1
        if env.speed <= 0.5 and st["cnt"] % 3 == 0 and not env.forbidden_action[P_]:
            return P_
        return B_
    return SP.follow_action(env, st, 0.0)


def at_platform(env):
    return (env.position - env.departure_station["position"]) * 1000.0 <= CFG_DEPART_PLATFORM_M()


def CFG_DEPART_PLATFORM_M():
    import environment_ymulti as E
    return E.DEPART_PLATFORM_M


def hes_action(env, st, n):
    """発車した駅のホームでためらう: n 秒（区間の始まりから）止まってから標準運転。n=None なら先行が塞いでいる間だけ待つ。"""
    if not env.is_dwelling and env.speed <= 0.5 and at_platform(env):
        if n is None:
            if env._departure_blocked():
                return B_
        elif env.t - env.section_start_t < n:
            return B_
    return SP.follow_action(env, st, 0.0)


def run_action(env, st, pol):
    if pol == "std":
        return SP.follow_action(env, st, 0.0)
    if pol == "greedy":
        return greedy_action(env, st)
    if pol == "creep":
        return creep_action(env, st)
    if pol == "recover":
        import check_reward_sanity_ymulti as S
        return S.recover_near_limit(env, st)
    if pol == "hes2":
        return hes_action(env, st, 2.0)
    if pol == "hes5":
        return hes_action(env, st, 5.0)
    if pol == "hes_blocked":
        return hes_action(env, st, None)
    raise ValueError(pol)


def walk(env, job, scenarios, before=None, after=None, max_steps=30000):
    """job を走らせる。before(k) は歩 k を進める前、after(k, a) は進めた後に呼ぶ。"""
    if job[0] == "dqn":
        _, run, c, ci = job
        p = os.path.join("data_ymulti", run, f"{c}_{ci}.csv")
        meta = json.load(open(p[:-4] + "_meta.json", encoding="utf-8"))
        log = pd.read_csv(p, low_memory=False, usecols=["current_notch", "position"])
        env.reset(**meta.get("kw", {}))
        for k, row in enumerate(log.itertuples(index=False)):
            if before:
                before(k)
            a = COV.NOTCH[row.current_notch]
            _o, _r, done = env.step(a)
            if abs(env.last_raw_state["position"] - row.position) > 1e-6:
                return                           # 走行ログと一致しなくなったら打ち切る
            if after:
                after(k, a)
            if done:
                return
        return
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
                a = greedy_action(env, st)
            elif dk == "until_fwd":
                a = V8.safe(env, until_fwd_action(env))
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
def beyond_expected(r):
    """先行が見込み（標準停車・前駅の遅れが30秒以上なら45秒・指令の停車時間）を超えて止まっている秒数（いなければ −1）。"""
    if str(r.get("forward_departed_next") or "") != "未発車":
        return -1.0
    elapsed = _num(r, "forward_dwell_elapsed")
    if elapsed < CFG.STD_DWELL:
        return -1.0
    base = 45.0 if _num(r, "forward_train_delay") >= 30.0 else CFG.STD_DWELL
    if _num(r, "dispatch_station_ahead", -1.0) == 1.0 and _num(r, "dispatch_expected_dwell") > 0.0:
        base = max(base, _num(r, "dispatch_expected_dwell"))
    return elapsed - base


def group_of(r, env):
    dwell = _num(r, "is_dwelling") >= 0.5
    if str(r.get("phase", "")).startswith("駅停車完了"):
        return None
    over = beyond_expected(r)
    if over > CFG.OBSERVED_DWELL_LOOKAHEAD_S:              # A案で値が変わる（以前は15秒に張り付いた）
        if dwell:
            return "N3" if _num(r, "dwell_elapsed") >= _num(r, "dwell_min", CFG.DWELL_MIN) - 1e-6 else None
        if RR.waiting_at_limit(r):
            return None                                    # 先行待ちはどのノッチも0.5（A案で値が変わらない）
        return "N1" if _num(r, "dist_to_stop_limit", 1e9) > 300.0 else "N2"
    if dwell:
        return "U4"
    if env.speed <= 0.5 and at_platform(env):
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
    return f"{g}|区間{sec}|{TR.trains(r) or '列車なし'}|{disp}"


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
                raw["run_id"] = f"v10{part}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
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
# 選び方
# =============================================================================
def alloc_groups(n_by_group, want, share):
    """局面ごとの候補の数に、合計 want 状態を share の割合で配る（候補の数を超えない。余りは残っている局面へ）。"""
    n = pd.Series(n_by_group).astype(int)
    q = pd.Series(0, index=n.index)
    left = want
    for _ in range(20):
        open_g = [g for g in n.index if q[g] < n[g]]
        if left <= 0 or not open_g:
            break
        w = pd.Series({g: share.get(g, 0.1) for g in open_g})
        add = (left * w / w.sum()).apply(math.ceil)
        for g in open_g:
            q[g] += int(min(add[g], n[g] - q[g]))
        left = want - int(q.sum())
    return q


def pick_spread(cd, X, ix, rows_target, share):
    """局面ごとの割合で状態を配り、局面の中の区分に √件数で配ってから、区分の中で互いに離れた順に選ぶ。"""
    strata = cd["_stratum"].values[ix]
    groups = cd["_g"].values[ix]
    want_by_g = {}
    rps = np.mean([ROWS_PER_STATE[g] for g in share])
    want = int(math.ceil(rows_target / rps * 1.15))
    qg = alloc_groups(pd.Series(groups).value_counts(), want, share)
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


def pick_far(cd, Xs_cov, X_cand, ix, n_states):
    """学習データ置き場から遠い状態を、区分ごとに √件数で配って選ぶ（U4）。"""
    nn = NearestNeighbors(n_neighbors=2).fit(Xs_cov)
    d_cov = nn.kneighbors(Xs_cov)[0][:, 1]
    dist = nn.kneighbors(X_cand[ix], n_neighbors=1)[0][:, 0]
    for pct in (95, 90, 85, 80, 70):
        thr = float(np.percentile(d_cov, pct))
        far = dist > thr
        if far.sum() >= n_states:
            break
    strata = cd["_stratum"].values[ix]
    n_out = pd.Series(strata[far]).value_counts()
    q = V8.alloc_sqrt(n_out, n_states, floor=1) if len(n_out) else pd.Series(dtype=int)
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = np.where(far & (strata == s))[0]
        sel = farthest_points(X_cand[ix[sub]], int(qq), dist[sub])
        picks += [(int(ix[sub[j]]), s, rank) for rank, j in enumerate(sel)]
    tab = pd.DataFrame({"候補": pd.Series(strata).value_counts(), "範囲外": n_out, "選ぶ（削る前）": q}).fillna(0).astype(int)
    tab = tab[tab["範囲外"] > 0].sort_values("選ぶ（削る前）", ascending=False)
    print(f"  U4: 範囲外の基準 学習データどうしの最近傍距離の{pct}%点 {thr:.2f} → 範囲外 {int(far.sum()):,} 状態")
    return picks, tab


def reference_table(rows):
    out = []
    for r in rows:
        g = str(r.get("cov_stratum", "R")).split("|")[0]
        out.append({
            "run_id": r.get("run_id"), "局面": g, "局面の説明": GROUP_LABEL.get(g, "A案で基準が変わった行"),
            "区分": r.get("cov_stratum", ""), "ノッチ": r.get("current_notch"),
            "モード": rf.decide_mode(r), "v10のルール報酬": round(RR.evaluate(r), 3),
            "速度": round(_num(r, "current_speed"), 2), "停止限界まで[m]": round(_num(r, "dist_to_stop_limit", 0.0), 1),
            "先行クリア残[s]": round(_num(r, "forward_clear_remaining_time"), 1),
            "先行の見込み超過[s]": round(beyond_expected(r), 1), "現示回避速度": r.get("signal_free_speed"),
            "停車経過[s]": round(_num(r, "dwell_elapsed"), 1),
            "状況の余裕[s]": round(_num(r, "time_to_stop_limit") - 30.0 - _num(r, "forward_clear_remaining_time"), 1),
            "遅れ[s]": round(_num(r, "total_delay"), 1), "指令": r.get("dispatch_type"),
            "列車": TR.trains(r) or "なし",
        })
    return pd.DataFrame(out)


def trim(rows, picks, target, keys):
    rows2, nd = V8.trim_rows(rows, picks, target, keys)
    return rows2, nd


# =============================================================================
def part_r_rows():
    """学習データのうち v10 で基準が変わった行を、A案の値に直して返す。"""
    out = []
    for p in sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))):
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        m = PV.changed_in_v10(d)
        for r in d[m.values].to_dict("records"):
            q = PV.v10_row(r)
            if q is None:
                continue
            q["cov_stratum"] = f"R|{os.path.basename(p)}"
            out.append(q)
    return out


def main():
    global STOP_MODE
    ap = argparse.ArgumentParser(description="v10（A案）で必要な評価用データと、まだ解決できていない局面の網羅性の評価用CSVを作る")
    ap.add_argument("--new-rows", type=int, default=330, help="02 先行の停車の延長の行数（既定330）")
    ap.add_argument("--open-rows", type=int, default=370, help="03 まだ解決できていない局面の行数（既定370）")
    ap.add_argument("--far-share", type=float, default=0.30, help="03 のうち U4（学習データから遠い状態）に回す割合")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=None)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    cand_path = os.path.join("coverage_ymulti", f"candidates_v10_{os.path.basename(os.path.normpath(a.dqn_run or 'none'))}.pkl")
    scenarios = build_scenarios()
    jobs = build_jobs(a.dqn_run, a.dqn_cycles)
    print(f"停止のモード（決まった方策）: {STOP_MODE} / シナリオ {len(scenarios)} 本 / 走らせる走行 {len(jobs)} 本"
          f"（決まった方策 {sum(j[0] != 'dqn' for j in jobs)}・DQN {sum(j[0] == 'dqn' for j in jobs)}）/ 並列 {a.workers}")

    # --- 0. A案で基準が変わった行（学習データ置き場から） ---
    rows_r = part_r_rows()
    print(f"01 A案で基準が変わった行: {len(rows_r)} 行")

    # --- 1. 候補を集める ---
    if a.reuse_candidates and os.path.exists(cand_path):
        cands = joblib.load(cand_path)
        print(f"前回集めた候補を使います: {len(cands):,} 状態")
    else:
        cands, n, parts = [], 0, a.workers * 4
        for part in _pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 12 == 0 or n == parts:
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
    isN = cd["_g"].str.startswith("N").values
    isU = cd["_g"].isin(list(SHARE_U)).values
    isU4 = (cd["_g"] == "U4").values
    picks_n, tab_n = pick_spread(cd, X, np.where(isN)[0], a.new_rows, SHARE_N)
    rows_u_far = int(round(a.open_rows * a.far_share))
    picks_u, tab_u = pick_spread(cd, X, np.where(isU)[0], a.open_rows - rows_u_far, SHARE_U)
    cov = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
                     for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))], ignore_index=True)
    sc = StandardScaler().fit(rf.build_state_matrix(cov)[0])
    Xc = sc.transform(rf.build_state_matrix(cov)[0])
    Xd = sc.transform(X0)
    picks_f, tab_f = pick_far(cd, Xc, Xd, np.where(isU4)[0], int(math.ceil(rows_u_far / ROWS_PER_STATE["U4"] * 1.2)))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    for lab, tab in (("02 先行の停車の延長", tab_n), ("03 U1〜U3", tab_u), ("03 U4 学習データから遠い", tab_f)):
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
    rows_n, nd_n = trim(by_part["n"], picks_n, a.new_rows, keys)
    rows_u, nd_u = trim(by_part["u"], picks_u, a.open_rows - rows_u_far, keys)
    rows_f, nd_f = trim(by_part["f"], picks_f, rows_u_far, keys)
    print(f"[02] 作った行 {len(by_part['n']):,} → {nd_n} 状態を外して {len(rows_n):,} 行 / "
          f"[03 U1〜U3] {len(by_part['u']):,} → {nd_u} 状態を外して {len(rows_u):,} 行 / "
          f"[03 U4] {len(by_part['f']):,} → {nd_f} 状態を外して {len(rows_f):,} 行")

    rows_open = sorted(rows_u + rows_f, key=lambda r: (str(r["cov_stratum"]).split("|")[0], str(r["run_id"])))
    rows_n = sorted(rows_n, key=lambda r: (str(r["cov_stratum"]).split("|")[0], str(r["run_id"])))
    for fname, rr in (("01_A案で基準が変わった行.csv", rows_r), ("02_先行の停車の延長.csv", rows_n),
                      ("03_まだ解決できていない局面.csv", rows_open)):
        V8.write_rows(a.out_dir, fname, rr)
        ref = reference_table(rr)
        ref.to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{fname}"), index=False, encoding="utf-8-sig")
        print(f"     局面ごとの行数: {ref['局面'].value_counts().sort_index().to_dict()}")
    pd.concat([tab_n.assign(部="02"), tab_u.assign(部="03 U1〜U3"), tab_f.assign(部="03 U4")]).to_csv(
        os.path.join(a.out_dir, "参考", "区分の表.csv"), encoding="utf-8-sig")
    pd.DataFrame([{"シナリオ": n, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in kw.items()}}
                  for n, kw in scenarios]).to_csv(os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False,
                                                  encoding="utf-8-sig")
    total = len(rows_r) + len(rows_n) + len(rows_open)
    print(f"合計 {total:,} 行（01 {len(rows_r)}・02 {len(rows_n)}・03 {len(rows_open)}）")


if __name__ == "__main__":
    main()
