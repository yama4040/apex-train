# -*- coding: utf-8 -*-
"""
5駅（ext5）の報酬NN の穴を埋める LLM 評価用CSV（2026-11-21・利用者の依頼「山形路線の穴を埋めるようLLMに追加の評価をお願いします」・
docs_マルチエージェント_設計.md §17.6〜§17.8）。評価は YMULTI_ROUTE=ext5・プロンプト v26（11/21 夜に v26 へ上げた。行は状態だけで、ラベルは評価のときの版）。
v26 で基準が変わった今の学習データの16行（logs/ext5_20261121/count_v26_changed.py）は 00_基準変更_v26.csv に元の鍵のまま置いた（作り直しで古いラベルと置き換わる）。

穴（5駅の報酬NN reward_nn_ext5_ymulti＝種42。6つの種のうち5つで同じ向き）:
  健全性チェック【v15】Sim5_Bwd120s 区間0（後続が120秒遅れて前が詰まる・羽前成田→白兎）で、前詰まりなので加速しない走り
  （15km/h まで力行して 5km/h まで惰行するのを繰り返す）が、目安どおり（40km/h まで加速・30km/h で力行し直す）より得
  （区間の割引収益 50.1 > 41.5。今の本番 v24 種42 は 44.7 < 47.6 で合格）。1歩ごとの比べ（logs/ext5_20261121/probe_bwd120_crawl.py）:
    ①巡航で 20〜30km/h を惰行する歩が 0.20 → 0.41（規則 0.20）  ②目安どおりの帯（30〜40km/h）の惰行が 0.75 → 0.70（規則 0.98）。
  区間0の低速・前詰まりの状態に、5駅の評価の行は1つも無い（今の2区間の行から汎化した値）。

作り:
  1. 場面: 5駅の環境（YMULTI_ROUTE=ext5）の区間0〜1（羽前成田→白兎→蚕桑。区間0・1の特徴量は今の2区間と同じ値）で、後続が遅れて前が詰まる場面
     （先行の惰行65・55km/h × 出発間隔120・105秒 × 後続の遅れ 60・90・120・180・360秒。自列車15秒遅れを少し）。
  2. 走らせ方: 前詰まりの局面（rule_reward_ymulti.spacing_front_case が当たる）で
     這う（15→5km/h）・這う25（25→15km/h）・帯35（35→25km/h）・目安どおり（40→30km/h）・帯50（50→40km/h）、ほかは標準運転。
     ほかに規則どおり（v25 の1歩貪欲）・標準運転。蚕桑に着くまで。
  3. 候補: 走行中の状態を2歩ごと。各状態で許される3ノッチを1歩ずつ試し、5駅の報酬NN（--nn-dir）と規則の値を比べる。
     点数 ＝ ノッチの中の |報酬NN − 規則| の最大 ＋ 0.3 ×（最も高いノッチが違う。規則の1番目と2番目の差が0.1未満なら数えない）。
  4. 選び方: 区分（区間 × フェーズ × 速度の帯 × 走らせ方の系統）ごとに √件数 ×（0.5＋点数の平均）×（区間0は2倍）で --states 状態を配り、
     区分の中は点数の高い状態から互いに離れた順に選ぶ（特徴量は報酬NN と同じ列・候補で標準化）。
  5. 選んだ状態で許される各ノッチを1歩進めた行を書く（1状態で最大3行）。

出力: 評価用csv_Yamagata_ext5b/01_前詰まりの走行_区間0・1.csv（--part 01）・02_前詰まりの走行_区間2・3.csv（--part 02）と
      参考/（区分の表・選んだ状態・健全性チェック【v15】と同じ比べを5駅の4区間で）
  02 を足した理由（11/21）: 5駅の設定で【v15】の比べを4区間ですると、区間3（鮎貝→四季の郷）で標準が目安どおりより得（報酬NN だけ。規則は目安どおりが得）、
  区間2（蚕桑→鮎貝）で後続360秒遅れのとき這う走りが得（規則でも得。「目安より遅いが惰行で駅に届く」惰行を規則が0.9 にし、長い下りで5〜15km/h の惰行が続く）。
  logs/ext5_20261121/v15_rule_compare.py

  cd /home/haru1/apex-train
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_ext5b_ymulti.py --plan    # 比べと区分の表だけ
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_ext5b_ymulti.py           # 書き出す（01 区間0〜1）
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_ext5b_ymulti.py --part 02 --states 40 --skip-compare  # 02 区間2〜3
  YMULTI_ROUTE=ext5 uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_ext5b --out-dir 評価済ログ_Yamagata_ext5b --dry-run
  YMULTI_ROUTE=ext5 uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_ext5b --out-dir 評価済ログ_Yamagata_ext5b --workers 3 --resume --verbose
"""
import os
os.environ.setdefault("YMULTI_ROUTE", "ext5")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import io
import csv
import json
import math
import time
import argparse
import contextlib
from collections import defaultdict

import numpy as np
import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf
import rule_reward_ymulti as RR
import standard_policy_ymulti as SP
import check_reward_sanity_ymulti as CK
from actions import Actions

assert CFG.ROUTE == "ext5", "YMULTI_ROUTE=ext5 で動かすこと"
C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
TAG = {C_: "C", P_: "P", B_: "B"}
NM = {C_: "惰行", P_: "力行", B_: "制動"}
OUT_DIR_DEFAULT = "評価用csv_Yamagata_ext5b"
NN_DIR_DEFAULT = "reward_nn_ext5_ymulti"
STOP_MODE = "rough"                 # DQN・健全性チェックと同じ
# 書き出す部分（--part）。01＝羽前成田から区間0〜1（蚕桑に着いたら終わり）・02＝蚕桑から区間2〜3（四季の郷まで）。
# 区間0 は穴の本体なので配分を2倍にする。02 は、区間3（鮎貝→四季の郷）で標準が目安どおりより得になる報酬NN の小さな穴と、
# 区間2（蚕桑→鮎貝・長い下り）で「目安より遅いが惰行で駅に届く」惰行を規則が0.9 にして這う走りが得になる局面の LLM の見方を確かめる（11/21）
# 02 も羽前成田から走らせて区間2〜3 の状態だけを集める（蚕桑から始めると後続が遠すぎて「後続列車なし」になり、間隔調整の局面にならない）
# ensure: 区分（正規表現）ごとの最低数。02 は区間2 の長い下りを目安より遅く惰行する状態（規則は「惰行で駅に届く」なら0.9）を LLM がどう見るかを確かめる
PARTS = {"01": {"file": "01_前詰まりの走行_区間0・1", "start": 0, "collect": 0, "last": 1, "weight": {0: 2.0}, "ensure": []},
         "02": {"file": "02_前詰まりの走行_区間2・3", "start": 0, "collect": 2, "last": 3, "weight": {},
                "ensure": [(r"^区間2\|巡航\|(0〜10|10〜20|20〜30)km/h\|這う系$", 3)]}}
EVERY = 2                           # 候補は2歩ごと
TIE_RULE = 0.1                      # 規則の1番目と2番目の差がこれ未満なら、最も高いノッチの違いを数えない
EXCLUDE_FEATURES = ["standard_headway"]


# =============================================================================
# 場面と走らせ方
# =============================================================================
def scenarios(part="01"):
    f = CFG.f_train_csv
    st = PARTS[part]["start"]
    base = {"start_section": st} if st else {}
    sc = []
    for v in (65, 55):
        for hw in (120.0, 105.0):
            for bd in (60.0, 90.0, 120.0, 180.0, 360.0):
                sc.append((f"s{st}_v{v}_hw{int(hw)}_bwd{int(bd)}" if st else f"v{v}_hw{int(hw)}_bwd{int(bd)}",
                           {**base, "f_train_csv": f(v, 30, 30), "headway": hw, "backward_delay": bd}))
    for bd in (120.0, 360.0):
        sc.append((f"s{st}_v65_hw120_bwd{int(bd)}_d15" if st else f"v65_hw120_bwd{int(bd)}_d15",
                   {**base, "f_train_csv": f(65, 30, 30), "headway": 120.0, "backward_delay": bd, "delay": 15.0}))
    return sc


def band(lo, hi):
    """前詰まりの局面（RR.spacing_front_case が当たる）で hi km/h まで力行して lo km/h まで惰行するのを繰り返す。当たらなければ標準運転。
    （check_reward_sanity_ymulti.spacing_no_accel の速度を変えたもの）"""
    def pol(env, st):
        if env.is_dwelling:
            st["braking"], st["bleg"] = False, None
            return P_ if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B_
        if st.get("braking") or SP.brake_needed(env):
            st["braking"] = True
            return B_
        r = env.last_raw_state or {}
        if RR.spacing_front_case(r) is None:
            st["bleg"] = None
            return SP.follow_action(env, st)
        leg = st.get("bleg") or "P"
        if leg == "P" and env.speed >= hi:
            leg = "C"
        elif leg == "C" and env.speed <= lo:
            leg = "P"
        st["bleg"] = leg
        return P_ if leg == "P" else C_
    return pol


def _rule(env, st):
    return CK.rule_greedy(env, {"braking": False} if env.is_dwelling else st)


POLICIES = {"這う": CK.spacing_no_accel, "這う25": band(15.0, 25.0), "帯35": band(25.0, 35.0),
            "目安どおり": CK.spacing_front_ideal, "帯50": band(40.0, 50.0), "規則どおり": _rule, "標準": CK.follow()}
FAMILY = {"這う": "這う系", "這う25": "這う系", "帯35": "帯系", "目安どおり": "帯系", "帯50": "帯系", "規則どおり": "標準系", "標準": "標準系"}


def build_jobs(sc):
    return [(name, pol) for name, _kw in sc for pol in POLICIES]


def job_tag(job):
    return f"{job[1]}__{job[0]}"


# =============================================================================
# 候補（各ノッチを1歩試して、報酬NN と規則の値を控える）
# =============================================================================
_P = {}


def _predictor(nn_dir):
    if nn_dir not in _P:
        with contextlib.redirect_stdout(io.StringIO()):
            from direct_reward_predictor_ymulti import DirectRewardPredictorYMulti
            _P[nn_dir] = DirectRewardPredictorYMulti(
                model_path=f"{nn_dir}/direct_reward_model_ymulti.h5", scaler_path=f"{nn_dir}/direct_reward_scaler_ymulti.pkl",
                gate_path=f"{nn_dir}/direct_reward_gate_ymulti.h5", manifest_path=f"{nn_dir}/direct_reward_manifest_ymulti.json")
        assert _P[nn_dir].is_loaded, nn_dir
    return _P[nn_dir]


def _make_env():
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=STOP_MODE, long_dwell_obs=True)


def _collect_chunk(args):
    items, nn_dir, part = args              # 部分の設定は引数で渡す（ワーカーは spawn で読み直すので、main で変えた値は届かない）
    scen = dict(scenarios(part))
    last, first = PARTS[part]["last"], PARTS[part]["collect"]
    env = _make_env()
    pred = _predictor(nn_dir)
    out = []
    for ji, job in items:
        name, pname = job
        pol = POLICIES[pname]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                env.reset(**scen[name])
        except Exception as e:
            print(f"  [始められない] {job_tag(job)}: {str(e)[:100]}", flush=True)
            continue
        st, done, k = {"braking": False}, False, 0
        while not done and k < 3000 and env.section <= last:
            if not env.is_dwelling and env.section >= first and k % EVERY == 0:
                snap = env.snapshot()
                forb = list(env.forbidden_action)
                trial = []
                for b in (C_, P_, B_):
                    if forb[b]:
                        continue
                    env.restore(snap)
                    with contextlib.redirect_stdout(io.StringIO()):
                        env.step(b)
                    raw = dict(env.last_raw_state)
                    trial.append((b, raw, float(RR.evaluate(raw)), float(pred.predict_reward(raw))))
                env.restore(snap)
                if trial:
                    out.append((ji, k, trial))
            a = CK.apply_forbid(env, st, pol(env, st))
            with contextlib.redirect_stdout(io.StringIO()):
                _s, _r, done = env.step(a)
            k += 1
    return out


def _pool_map(fn, chunks, workers):
    from concurrent.futures import ProcessPoolExecutor
    out = []
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as ex:      # 差し替えが次の仕事に残らないように
        for n, part in enumerate(ex.map(fn, chunks), 1):
            out.append(part)
            if n % max(1, len(chunks) // 6) == 0:
                print(f"    {n}/{len(chunks)}", flush=True)
    return out


# =============================================================================
# 健全性チェック【v15】と同じ比べを5駅の4区間で（報酬NN の報酬で走らせる）
# =============================================================================
def v15_compare(nn_dir):
    os.environ["YMULTI_REWARD_NN_DIR"] = nn_dir
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        env = EnvironmentYMulti(load_reward_predictor=True, reward_mode="auto", stop_mode=STOP_MODE)
    env.reward_predictor = _predictor(nn_dir)          # --nn-dir の報酬NN で採点する（設定の既定と違うときのため）
    env.reward_mode = "nn"
    rows = []
    for bd in (120.0, 360.0):
        kw = {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": bd}
        with contextlib.redirect_stdout(io.StringIO()):
            starts = CK.section_starts(env, kw)
        for k, snap in sorted(starts.items()):
            with contextlib.redirect_stdout(io.StringIO()):
                res = {"目安どおり": CK.run_section(env, snap, CK.spacing_front_ideal),
                       "這う（5〜15km/h）": CK.run_section(env, snap, CK.spacing_no_accel),
                       "標準": CK.run_section(env, snap, CK.follow())}
            bad = [n for n in res if n != "目安どおり" and res[n] > res["目安どおり"] + 1e-6]
            rows.append({"場面": f"Sim5_Bwd{int(bd)}s 区間{k}", **{n: round(v, 2) for n, v in res.items()},
                         "判定": "合格" if not bad else "不合格: " + "・".join(f"{n}が得" for n in bad)})
    return pd.DataFrame(rows)


# =============================================================================
# 区分と選び方
# =============================================================================
def _num(r, k, d=0.0):
    try:
        v = float(r.get(k, d))
        return d if math.isnan(v) else v
    except (TypeError, ValueError):
        return d


def speed_band(v):
    for hi in (10, 20, 30, 40, 50):
        if v <= hi:
            return f"{hi - 10}〜{hi}km/h"
    return "50km/h〜"


def phase_short(r):
    p = str(r.get("phase", ""))
    for key, name in (("駅出発直後", "出発直後"), ("巡航", "巡航"), ("次駅への減速", "減速")):
        if p.startswith(key):
            return name
    return p[:6] or "?"


def score(trial):
    rule = {b: v for b, _r, v, _n in trial}
    nn = {b: n for b, _r, _v, n in trial}
    gap = max(abs(nn[b] - rule[b]) for b in rule)
    rv = sorted(rule.values(), reverse=True)
    flip = (max(nn, key=nn.get) != max(rule, key=rule.get)) and (len(rv) < 2 or rv[0] - rv[1] >= TIE_RULE)
    return gap + 0.3 * float(flip), gap, flip


def farthest(X, k, seed):
    n = len(X)
    if k >= n:
        return list(range(n))
    picks = [int(np.argmax(seed))]
    d = np.linalg.norm(X - X[picks[0]], axis=1)
    while len(picks) < k:
        # 点数の高いものを少し優先する（離れ具合 × (1 + 点数)）
        i = int(np.argmax(d * (1.0 + seed)))
        picks.append(i)
        d = np.minimum(d, np.linalg.norm(X - X[i], axis=1))
    return picks


def main():
    ap = argparse.ArgumentParser(description="5駅の報酬NN の穴（前詰まりで這う走り）を埋める LLM 評価用CSV")
    ap.add_argument("--plan", action="store_true", help="比べと区分の表だけ出す")
    ap.add_argument("--states", type=int, default=100, help="選ぶ状態の数（1状態で最大3行）")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--nn-dir", default=NN_DIR_DEFAULT, help="穴を判定する報酬NN（既定は5駅の本番＝種42）")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--part", choices=sorted(PARTS), default="01", help="01＝区間0〜1・02＝区間2〜3")
    ap.add_argument("--skip-compare", action="store_true", help="健全性チェック【v15】と同じ比べを省く")
    a = ap.parse_args()
    t0 = time.time()
    part = PARTS[a.part]
    sc = scenarios(a.part)
    jobs = build_jobs(sc)
    print(f"場面 {len(sc)}・走らせ方を合わせて {len(jobs)} 本（{CFG.ROUTE}・区間{part['start']}〜{part['last']}・報酬NN {a.nn_dir}）", flush=True)
    ref = os.path.join(a.out_dir, "参考")
    os.makedirs(ref, exist_ok=True)

    if not a.skip_compare:
        print("健全性チェック【v15】と同じ比べ（5駅の4区間・区間の割引収益）", flush=True)
        cmp_df = v15_compare(a.nn_dir)
        print(cmp_df.to_string(index=False), flush=True)
        cmp_df.to_csv(os.path.join(ref, "健全性チェックv15の比べ_5駅.csv"), index=False, encoding="utf-8-sig")

    print("候補を集める（各ノッチを1歩試す）", flush=True)
    items = list(enumerate(jobs))
    n_chunks = a.workers * 2
    chunks = [(items[i::n_chunks], a.nn_dir, a.part) for i in range(n_chunks)]
    cands = [c for part in _pool_map(_collect_chunk, chunks, a.workers) for c in part]
    print(f"  候補 {len(cands):,} 状態（{time.time() - t0:.0f}秒）", flush=True)

    recs = []
    for ci, (ji, k, trial) in enumerate(cands):
        r0 = trial[0][1]
        sc_, gap, flip = score(trial)
        sec = int(_num(r0, "section"))
        pname = jobs[ji][1]
        rule = {b: v for b, _r, v, _n in trial}
        nn = {b: n for b, _r, _v, n in trial}
        recs.append({"ci": ci, "ji": ji, "k": k, "区間": sec, "フェーズ": phase_short(r0), "速度": speed_band(_num(r0, "current_speed")),
                     "系統": FAMILY[pname], "走らせ方": pname, "乖離": round(_num(r0, "headway_deviation"), 1),
                     "前詰まりの目安": RR.spacing_front_case(r0) is not None,
                     "点数": sc_, "差": gap, "最も高いノッチが違う": flip,
                     **{f"規則_{NM[b]}": round(rule.get(b, np.nan), 2) for b in (C_, P_, B_)},
                     **{f"NN_{NM[b]}": round(nn.get(b, np.nan), 2) for b in (C_, P_, B_)}})
    df = pd.DataFrame(recs)
    df["区分"] = "区間" + df["区間"].astype(str) + "|" + df["フェーズ"] + "|" + df["速度"] + "|" + df["系統"]
    tab = df.groupby("区分").agg(候補=("ci", "size"), 点数の平均=("点数", "mean"), 差の平均=("差", "mean"),
                               ノッチが違う=("最も高いノッチが違う", "mean"), 前詰まりの目安=("前詰まりの目安", "mean")).round(3)
    tab.to_csv(os.path.join(ref, f"区分の表_{a.part}.csv"), encoding="utf-8-sig")
    print("\n区分ごとの候補（点数の平均の高い順・上位30）", flush=True)
    print(tab.sort_values("点数の平均", ascending=False).head(30).to_string(), flush=True)
    if a.plan:
        return 0

    # 配る: √件数 ×（0.5＋点数の平均）×（区間0は2倍）
    w = {s: math.sqrt(len(g)) * (0.5 + g["点数"].mean()) * part["weight"].get(int(g["区間"].iloc[0]), 1.0) for s, g in df.groupby("区分")}
    keys = list(w)
    share = np.array([w[s] for s in keys])
    share = share / share.sum() * a.states
    cnt = np.array([int((df["区分"] == s).sum()) for s in keys])
    base = np.minimum(np.floor(share).astype(int), cnt)            # 最大剰余法（件数を超えない）
    rest = a.states - int(base.sum())
    order = np.argsort(-(share - np.floor(share)))
    while rest > 0 and (base < cnt).any():
        for j in order:
            if rest <= 0:
                break
            if base[j] < cnt[j]:
                base[j] += 1
                rest -= 1
    alloc = {s: int(n) for s, n in zip(keys, base) if n > 0}
    import re
    for pat, m in part["ensure"]:
        for s_ in keys:
            if re.match(pat, s_):
                alloc[s_] = max(alloc.get(s_, 0), min(m, int((df["区分"] == s_).sum())))
    cols = [c for c in rf.STATE_FEATURE_COLS if c not in EXCLUDE_FEATURES]
    X = np.vstack([rf.state_vector(cands[i][2][0][1], cols) for i in range(len(cands))]).astype(np.float64)
    sd = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / np.where(sd > 1e-9, sd, 1.0)
    picks = []
    for s, n in alloc.items():
        idx = df.index[df["区分"] == s].tolist()
        sel = farthest(Z[idx], n, df["点数"].values[idx])
        picks += [idx[j] for j in sel]
    sel_df = df.loc[picks].copy()
    sel_df["走らせ方の名前"] = [job_tag(jobs[j]) for j in sel_df["ji"]]
    sel_df.to_csv(os.path.join(ref, f"選んだ状態_{a.part}.csv"), index=False, encoding="utf-8-sig")
    print(f"\n選んだ状態 {len(picks)}（区間ごと {sel_df['区間'].value_counts().sort_index().to_dict()}・"
          f"点数の平均 {sel_df['点数'].mean():.2f}・候補全体 {df['点数'].mean():.2f}）", flush=True)
    print(sel_df.groupby(["区間", "フェーズ", "速度"]).size().rename("状態").to_string(), flush=True)

    rows = []
    for i in picks:
        ji, k, trial = cands[i]
        for b, raw, _v, _n in trial:
            r = dict(raw)
            r["run_id"] = f"ext5b_{a.part}__{job_tag(jobs[ji])}__k{k}__{TAG[b]}"
            r["cov_stratum"] = df.at[i, "区分"]
            rows.append(r)
    rows.sort(key=lambda r: r["run_id"])
    out_cols = list(rf.RAW_COLS) + ["cov_stratum"]
    path = os.path.join(a.out_dir, part["file"] + ".csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=out_cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({c: (json.dumps(r.get(c, ""), ensure_ascii=False) if isinstance(r.get(c, ""), (dict, list)) else r.get(c, ""))
                         for c in out_cols})
    print(f"\n{path}: {len(rows)} 行（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
