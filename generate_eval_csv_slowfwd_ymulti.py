# -*- coding: utf-8 -*-
"""
先行の団子の評価用CSV（2026-10-23・利用者の判断・設計メモ §10.57）。

検証したいこと: 先行が団子になっている（先行がさらに前の列車に詰まって 50km/h で惰行し 40km/h 前後で走り続ける・各駅の停車が
30〜60秒に延びる・後続は定時）とき、LLM による報酬で、標準運転曲線より低い速度で早めに惰行する走り方を DQN が覚えられるか。
報酬NN がこの局面を学べるよう、自列車が先行に追いつきかける状態を集め、学習データから遠いものを選んで3ノッチ（停車中は待機・発車）の組で書く。

  シナリオ: 先行の速さのパターン（V1 で惰行・V2 前後で走る）3種 × 出発間隔 120・90・75秒 × 先行の停車（白兎, 蚕桑）4組 × 後続（定時・なし）
  走り方  : 標準運転（v_std に沿う）・v_std＋3km/h・v_std−5km/h・ルール貪欲（規則どおりに早めに惰行）・這う（v11）・今の DQN
            （停車は、ルール貪欲はルール報酬・DQN は停車用の網・ほかはダイヤどおり）
  状態    : 走行中で先行が効いている（先行が自列車の次駅をまだ出ていない・信号を下げている・停止限界まで1.5km 以内のどれか）状態と、
            白兎の停車中の発車判断（先行がいる）を3秒おきに集め、区分（走行中は 区間×フェーズ×モード×v_std との差×停止限界までの距離、
            停車中は状況の余裕）ごとに √件数で配り、学習データ（と評価待ちの v12 の入力）から遠い順・互いに離れた順に選ぶ

出力: 評価用csv_Yamagata_v12/00_先行の団子.csv（v12 の評価とまとめて評価する。SOURCES の 評価済ログ_Yamagata_v12 に入る）・
      評価用csv_Yamagata_v12/参考/状態の一覧_00_先行の団子.csv（v12 のルール報酬・モード・v_std との差など）

使い方:
  uv run python generate_eval_csv_slowfwd_ymulti.py --plan        # 候補の数と区分だけ
  uv run python generate_eval_csv_slowfwd_ymulti.py               # → 評価用csv_Yamagata_v12/00_先行の団子.csv（既定 走行中140状態・停車中20状態）
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")      # DQN の推論は CPU（学習と GPU を取り合わない）
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import io
import re
import glob
import argparse
import contextlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

import config_ymulti as CFG
import reward_features_ymulti as rf
import rule_reward_ymulti as RR
import standard_policy_ymulti as SP
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
import generate_eval_csv_v10_ymulti as V10
from generate_eval_csv_visited_ymulti import farthest_points

OUT_DIR = "評価用csv_Yamagata_v12"
FNAME = "00_先行の団子.csv"           # 先に評価して LLM のラベルを早く確かめるため 00（2026-10-23）
STOP_MODE = "rough"                                       # 次の DQN と同じ（ざっくり停止）
DQN_RUN_DEFAULT = os.path.join(CFG.DATA_DIR, "20261022153520_split")
PATTERNS = [(50, 40), (45, 35), (55, 45)]                 # 先行の (V1 惰行を始める速さ, V2 走り続ける速さ)[km/h]
HEADWAYS = [120.0, 90.0, 75.0]
DWELLS = [(30, 30), (45, 45), (60, 60), (60, 30)]          # 先行の (白兎, 蚕桑) の停車[秒]
BACKWARD = [0.0, None]                                    # 後続（定時・なし）
POLICIES = ["std", "fast3", "slow5", "greedy", "crawl", "dqn"]
POLICY_JA = {"std": "標準運転", "fast3": "v_std＋3km/h", "slow5": "v_std−5km/h", "greedy": "ルール貪欲",
             "crawl": "這う（v11）", "dqn": "今のDQN"}
SAMPLE_GAP_S = 3.0
C_, P_, B_ = COV.C_, COV.P_, COV.B_
_num = V10._num


def build_scenarios():
    out = {}
    for v1, v2 in PATTERNS:
        for hw in HEADWAYS:
            for db, dc in DWELLS:
                for bd in BACKWARD:
                    name = f"SF{v1}to{v2}_hw{int(hw)}_b{db}_c{dc}_{'bwd0' if bd is not None else 'nobwd'}"
                    kw = {"f_train_csv": CFG.f_train_slow_csv(v1, v2), "headway": hw,
                          "forward_dwell": {1: float(db), 2: float(dc)}}
                    if bd is not None:
                        kw["backward_delay"] = bd
                    out[name] = kw
    return out


SCEN = build_scenarios()

# --- ワーカーごとの環境・DQN（並列のワーカーで1回だけ作る） ---
_ENV = None
_DQN = None
_DQN_ARGS = None
_CRAWL = None


def _init(dqn_args):
    global _DQN_ARGS
    _DQN_ARGS = dqn_args


def _env():
    global _ENV
    if _ENV is None:
        with contextlib.redirect_stdout(io.StringIO()):
            from environment_ymulti import EnvironmentYMulti
            _ENV = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=STOP_MODE)
    return _ENV


def _dqn():
    global _DQN
    if _DQN is None:
        import line_cascade_ymulti as LC
        _DQN = LC.DQNPolicy(*_DQN_ARGS)
    return _DQN


def _crawl(env, st):
    global _CRAWL
    if _CRAWL is None:
        import check_reward_sanity_ymulti as SAN
        _CRAWL = SAN.overstay_policy("crawl")
    return _CRAWL(env, st)


def timetable_dwell(env):
    """標準停車（30秒）が済み、ダイヤの発車時刻になったら発車（line_cascade_ymulti.timetable_dwell と同じ）。"""
    e = env.dwell_elapsed + CFG.DWELL_TIME_STEP
    sd = env.sched_departure[env.dwell_station_index]
    return P_ if (e >= CFG.STD_DWELL and (sd is None or env.t + CFG.DWELL_TIME_STEP >= sd)) else B_


def act(env, st, pol, state):
    if pol == "dqn":
        return _dqn().act(env, state)
    if pol == "greedy":
        return V10.greedy_action(env, st)
    if pol == "crawl":
        return _crawl(env, st)
    if env.is_dwelling:
        st["braking"] = False
        return timetable_dwell(env)
    return SP.follow_action(env, st, {"std": 0.0, "fast3": 3.0, "slow5": -5.0}[pol])


def walk(job, before=None, after=None, max_steps=3000):
    """job＝(シナリオ名, 走り方) を走らせる。before(env, k) は歩 k を進める前、after(env, k) は進めた後に呼ぶ。"""
    env = _env()
    sname, pol = job
    state = env.reset(**SCEN[sname])
    st = {}
    for k in range(max_steps):
        if before:
            before(env, k)
        a = V8.safe(env, act(env, st, pol, state))
        state, _r, done = env.step(a)
        if after:
            after(env, k)
        if done:
            break


# =============================================================================
# 候補と区分
# =============================================================================
def relevant(r):
    """先行が効いている状態か（先行がいて、自列車の次駅をまだ出ていない・信号を下げている・停止限界まで1.5km 以内のどれか）。"""
    f_exist, _d, _v = rf.extract_forward_info(str(r.get("forward_info", "")))
    if f_exist < 0.5:
        return False
    if _num(r, "is_dwelling") >= 0.5:
        return True
    if str(r.get("phase", "")).startswith("駅停車完了"):
        return False
    return (str(r.get("forward_departed_next") or "") == "未発車"
            or _num(r, "signal_speed") < _num(r, "speed_limit") - 5.0
            or _num(r, "dist_to_stop_limit", 1e9) < 1500.0)


# 走行中のモードの組ごとの割合。早めに惰行するかを判断する局面（駅間停車防止が成立している）に半分を配る
GROUP_SHARE = {"駅間停車防止": 0.5, "間隔調整": 0.2, "遅延回復": 0.15, "通常": 0.15}


def mode_group(r):
    keys = {k for k, _, _ in rf.active_modes(r)}
    for k, g in (("anti_mid_stop", "駅間停車防止"), ("spacing", "間隔調整"), ("delay_recovery", "遅延回復")):
        if k in keys:
            return g
    return "通常"


def stratum(r):
    if _num(r, "is_dwelling") >= 0.5:
        m = _num(r, "time_to_stop_limit") - CFG.STD_DWELL - _num(r, "forward_clear_remaining_time")
        band = "余裕−20秒未満" if m < -20.0 else ("余裕−20〜+20秒" if m < 20.0 else "余裕+20秒以上")
        return f"停車|白兎|{band}"
    sec = int(_num(r, "section"))
    ph = str(r.get("phase", ""))[:4]
    dv = _num(r, "current_speed") - _num(r, "v_std")
    vb = "v_std−3以下" if dv <= -3.0 else ("v_std−3〜+1" if dv <= 1.0 else "v_std+1超")
    return f"走行|{mode_group(r)}|区間{sec}|{ph}|{vb}"


def _collect(job):
    out, last = [], [-1e9]

    def after(env, k):
        r = env.last_raw_state
        if env.t - last[0] < SAMPLE_GAP_S - 1e-9 or not relevant(r):
            return
        last[0] = env.t
        out.append((job, k, dict(r)))
    try:
        walk(job, after=after)
    except Exception as e:                       # 1本の失敗で全体を止めない
        print(f"  [スキップ] {job}: {e}", flush=True)
    return out


def _variants(item):
    """選んだ状態（job → {歩: 区分}）の直前まで作り直し、許される各ノッチを1歩進めた行。"""
    job, ks = item
    out = []

    def before(env, k):
        if k not in ks:
            return
        snap = env.snapshot()
        forb = list(env.forbidden_action)
        trial = [B_, P_] if env.is_dwelling else [C_, P_, B_]
        for b in trial:
            if forb[b]:
                continue
            env.restore(snap)
            env.step(b)
            raw = dict(env.last_raw_state)
            raw["run_id"] = f"v12SF__{job[0]}__{job[1]}__k{k}__{COV.TAG[b]}"
            raw["cov_stratum"] = ks[k]
            raw["_key"] = (job, k)
            out.append(raw)
        env.restore(snap)
    walk(job, before=before)
    return out


def latest_cycle(run):
    cs = sorted(int(m.group(1)) for p in glob.glob(os.path.join(run, "*_dwell.weights.h5"))
                if (m := re.match(r"(\d+)_dwell\.weights\.h5$", os.path.basename(p))))
    return cs[-1] if cs else None


def reference_table(rows):
    out = []
    for r in rows:
        f_exist, f_dist, f_v = rf.extract_forward_info(str(r.get("forward_info", "")))
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": r.get("current_notch"),
                    "モード": "+".join(k for k, _, _ in rf.active_modes(r)), "v12のルール報酬": round(RR.evaluate(r), 3),
                    "速度": round(_num(r, "current_speed"), 1), "v_std": round(_num(r, "v_std"), 1),
                    "v_stdとの差": round(_num(r, "current_speed") - _num(r, "v_std"), 1),
                    "停止限界まで[m]": round(_num(r, "dist_to_stop_limit", 0.0), 0), "駅まで[m]": round(_num(r, "dist_to_next_station"), 0),
                    "先行の速度": round(f_v, 1), "先行までの距離[m]": round(f_dist, 0),
                    "先行クリア残[s]": round(_num(r, "forward_clear_remaining_time"), 1), "現示回避速度": r.get("signal_free_speed"),
                    "信号": round(_num(r, "signal_speed"), 1), "遅れ[s]": round(_num(r, "total_delay"), 1),
                    "停車中": _num(r, "is_dwelling") >= 0.5})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="先行の団子の評価用CSVを作る（v12 の評価とまとめて評価する）")
    ap.add_argument("--running-states", type=int, default=140, help="走行中に選ぶ状態の数（3ノッチの組）")
    ap.add_argument("--dwell-states", type=int, default=20, help="白兎の停車中に選ぶ状態の数（待機・発車の組）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT, help="候補を集める走り方に使う DQN の run（観測59次元・63次元のどちらでも）")
    ap.add_argument("--dqn-cycle", type=int, default=None, help="重みのサイクル（既定は最新）")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--plan", action="store_true", help="候補の数と区分だけ表示して書き出さない")
    ap.add_argument("--reuse-candidates", action="store_true", help="候補の控え（coverage_ymulti/candidates_slowfwd_*.pkl）を使い回す")
    a = ap.parse_args()

    pols = list(POLICIES)
    dqn_args = None
    cyc = a.dqn_cycle or (latest_cycle(a.dqn_run) if a.dqn_run and os.path.isdir(a.dqn_run) else None)
    if cyc is None:
        pols.remove("dqn")
        print("DQN の重みが見つからないので、DQN の走りは使いません")
    else:
        dqn_args = (a.dqn_run, cyc)
        print(f"DQN: {os.path.basename(os.path.normpath(a.dqn_run))} の {cyc}")
    jobs = [(s, p) for s in SCEN for p in pols]
    print(f"シナリオ {len(SCEN)} 本 × 走り方 {len(pols)} = {len(jobs)} 本を走らせて候補を集めます（並列 {a.workers}）")

    cache = os.path.join("coverage_ymulti", f"candidates_slowfwd_{os.path.basename(os.path.normpath(a.dqn_run)) if dqn_args else 'nodqn'}"
                         f"_{cyc or 0}.pkl")
    if a.reuse_candidates and os.path.exists(cache):
        cands = pd.read_pickle(cache)
        print(f"候補は控えを使います: {cache}")
    else:
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(dqn_args,)) as ex:
            cands = [c for part in ex.map(_collect, jobs, chunksize=2) for c in part]
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        pd.to_pickle(cands, cache)
    cd = pd.DataFrame([r for _, _, r in cands])
    cd["_job"] = [j for j, _, _ in cands]
    cd["_k"] = [k for _, k, _ in cands]
    raws = [r for _, _, r in cands]
    X0 = rf.build_state_matrix(cd.drop(columns=["_job", "_k"]))[0]
    _u, first = np.unique(np.round(X0, 5), axis=0, return_index=True)       # 特徴量が同じ候補は1つに
    keep = np.sort(first)
    cd, X0 = cd.iloc[keep].reset_index(drop=True), X0[keep]
    raws = [raws[i] for i in keep]
    cd["_stratum"] = [stratum(r) for r in raws]
    dwell = cd["_stratum"].str.startswith("停車").values
    groups = cd["_stratum"].str.split("|").str[1]
    qs = [V8.alloc_sqrt(cd["_stratum"][dwell].value_counts(), a.dwell_states, floor=1)]
    for g, share in GROUP_SHARE.items():
        m = (~dwell) & (groups == g).values
        qs.append(V8.alloc_sqrt(cd["_stratum"][m].value_counts(), int(round(a.running_states * share)), floor=1))
    q = pd.concat([x for x in qs if len(x)])
    tab = pd.DataFrame({"候補": cd["_stratum"].value_counts(), "選ぶ": q}).fillna(0).astype(int).sort_index()
    by_pol = pd.Series([j[1] for j in cd["_job"]]).map(POLICY_JA).value_counts()
    print(f"候補 {len(cd):,} 状態（走行中 {int((~dwell).sum()):,}・停車中 {int(dwell.sum()):,}）。走り方ごと: {by_pol.to_dict()}")
    pd.set_option("display.width", 220)
    print(tab.to_string())
    if a.plan:
        return

    # 学習データ（と評価待ちの v12 の入力）から遠い順に選ぶ
    cov_files = glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")) + [
        p for p in glob.glob(os.path.join(a.out_dir, "*.csv")) if os.path.basename(p) != FNAME]
    cov = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig") for p in cov_files], ignore_index=True)
    Xc0 = rf.build_state_matrix(cov)[0]
    sc = StandardScaler().fit(Xc0)
    Xc, X = sc.transform(Xc0), sc.transform(X0)
    dist = NearestNeighbors(n_neighbors=1).fit(Xc).kneighbors(X)[0][:, 0]
    d_cov = NearestNeighbors(n_neighbors=2).fit(Xc).kneighbors(Xc)[0][:, 1]
    thr = float(np.percentile(d_cov, 95))
    print(f"学習データ（と v12 の入力）{len(cov):,} 行から遠い候補（学習データどうしの最近傍距離の95%点 {thr:.2f} 超）: "
          f"{int((dist > thr).sum()):,} / {len(cd):,}")
    want = defaultdict(dict)
    n_sel, n_far = 0, 0
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = np.where(cd["_stratum"].values == s)[0]
        sel = farthest_points(X[sub], int(qq), dist[sub])
        for j in sel:
            i = int(sub[j])
            want[cd.at[i, "_job"]][int(cd.at[i, "_k"])] = s
            n_sel += 1
            n_far += int(dist[i] > thr)
    print(f"選んだ {n_sel} 状態（うち学習データから遠い {n_far}）")
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(dqn_args,)) as ex:
        rows = [r for part in ex.map(_variants, list(want.items()), chunksize=1) for r in part]
    rows = sorted(rows, key=lambda r: (str(r["cov_stratum"]), str(r["run_id"])))
    V8.write_rows(a.out_dir, FNAME, rows)
    ref = reference_table(rows)
    ref.to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FNAME}"), index=False, encoding="utf-8-sig")
    n_state = len({r["_key"] for r in rows})
    print(f"→ {os.path.join(a.out_dir, FNAME)}: {len(rows)} 行・{n_state} 状態")
    print(ref.groupby("ノッチ")["v12のルール報酬"].agg(["mean", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()
