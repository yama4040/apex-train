# -*- coding: utf-8 -*-
"""
東西線（YMULTI_ROUTE=tozai）の報酬NN の穴を埋める LLM 評価用CSV（2026-12-02・利用者の依頼「東西線で不足と思われる報酬の穴を見つけ、
評価データを作成後、LLMによる評価を追加で行ってください」・docs_東西線_設計.md）。

これまでの東西線の評価用データ（1回目 3,823行・2回目 3,335行）は「評価済みの行から遠い状態」で選んだ。今回は山形の5駅の穴埋め
（generate_eval_csv_ext5b_ymulti.py・docs_マルチエージェント_設計.md §17.7）と同じく、**報酬NN と規則の食い違い**で選ぶ。
規則は rule_reward_ymulti（東西線の行は t27 と同じ基準。v27〜v29 の分岐は東西線では切れている）。
穴は2回目の評価まで学んだ報酬NN（reward_nn_tozai_ymulti_2回目_seed42・1・2）で判定する（古い報酬NN で探すと、評価済みの所を選び直す）。

作り:
  1. 場面: 東西線のテスト75ケース（apex_ymulti.TEST_CASES）。
  2. 走らせ方: 規則どおり・標準・速すぎ（+5km/h）・遅すぎ（−8km/h）・這う300m・加速の終わりに1秒制動（logs/tozai_20261123/policy_compare.py と同じ）・
     前詰まりで目安どおり・前詰まりで這う（健全性チェック【v15】の2つ。山形の5駅で穴が出た比べ・§17.7）と、報酬NN の貪欲（1歩ずつ、報酬NN〔3つの種の平均〕が一番高い操作を選ぶ。走行中も停車中も）。報酬NN の貪欲のほかは、停車中は規則どおり。
     報酬NN の貪欲は、DQN が報酬NN の穴に引っぱられて行き着く状態を集めるためのもの。
  3. 候補: 走行中は3歩ごと・停車中は2歩ごと（許される操作が2つ以上の状態）。各状態で許される操作を1歩ずつ試し、規則と報酬NN（3つの種）の値を控える。
     点数 ＝ 操作の中の |報酬NN の平均 − 規則| の最大（選ぶときは、規則か報酬NN のどちらかで1番から0.2以内の操作の差だけ。
             どちらでも低い操作の差〔例: 遅延回復の出発直後の制動 規則0.30・報酬NN 0.06〕は走り方を変えないので数えない）
           ＋ 0.3 ×（報酬NN と規則で一番高い操作が違う。規則の1番目と2番目の差が0.1未満なら数えない）
           ＋ 0.3 ×（報酬NN の一番高い操作が、規則では一番高い操作より0.2以上低い＝報酬NN で選ぶと規則で損な操作に引っぱられる）
  4. LLM のラベルとの照らし合わせ: 差が一番大きい操作の行について、東西線の学習データ（同じ操作・停車中かどうかが同じ行）で一番近い行を探す。
     すぐ近く（その組の学習データどうしの最近傍距離の中央値より近い）にあり、その LLM のラベルが規則より報酬NN に近いなら
     「LLM のラベルどおり」（聞き直しても直らない。プロンプトと規則の食い違い）として点数を0.3倍にし、別に数える。
  5. 選び方: 点数0.3以上の候補を、区分（走行中は 区間×フェーズ×モード×速度の帯、停車中は 区間×モード×停車の経過の帯）ごとに
     √件数 ×（0.5＋点数の平均）で --states 状態を配り（最大剰余法）、区分の中は点数の高い状態から互いに離れた順に選ぶ（ext5b と同じ）。
  6. 選んだ状態で許される各操作を1歩進めた行を書く（走行中は最大3行・停車中は待機と発車の2行）。

出力: 評価用csv_Tozai_ymulti_3回目_穴/（評価のランナーはファイル名の順に処理する）
  01_走行中の穴.csv・02_駅停車中の穴.csv
  参考/ 区分の表・穴の向き（規則の1番→報酬NN の1番）・LLM のラベルどおりの食い違い・走らせ方ごとの結果・選んだ状態
候補の控え: coverage_ymulti_tozai/holes_20261202/（--reuse で集め直さずに選び直す）

  cd /home/haru1/apex-train
  YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_holes_ymulti.py --plan            # 候補を集めて表だけ
  YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_holes_ymulti.py --reuse --states 200  # 書き出す
  YMULTI_ROUTE=tozai uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Tozai_ymulti_3回目_穴 --out-dir 評価済ログ_Tozai_ymulti_3回目_穴 --dry-run
"""
import os
os.environ.setdefault("YMULTI_ROUTE", "tozai")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import io
import re
import csv
import glob
import json
import math
import time
import pickle
import argparse
import contextlib

import numpy as np
import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf
import rule_reward_ymulti as RR
import check_reward_sanity_ymulti as CK
from actions import Actions

assert CFG.LINE == "tozai", "YMULTI_ROUTE=tozai で動かすこと"
C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
TAG = {C_: "C", P_: "P", B_: "B"}
NM_RUN = {C_: "惰行", P_: "力行", B_: "制動"}
NM_DW = {P_: "発車", B_: "待機"}
NOTCH_STR = {C_: "惰行中", P_: "力行（加速）中", B_: "ブレーキ（減速）中"}     # 学習データの current_notch（停車中は 制動＝待機・力行＝発車）
OUT_DIR_DEFAULT = "評価用csv_Tozai_ymulti_3回目_穴"
NN_DIRS_DEFAULT = [f"reward_nn_tozai_ymulti_2回目_seed{s}" for s in (42, 1, 2)]
CACHE = os.environ.get("YMULTI_HOLES_CACHE") or os.path.join("coverage_ymulti_tozai", "holes_20261202")      # 【2026-12-04】--cache で変えられる
STOP_MODE = "rough"                 # DQN・健全性チェック・policy_compare と同じ
EVERY_RUN, EVERY_DWELL = 3, 2
TIE_RULE, PULL_RULE = 0.1, 0.2
MIN_SCORE = 0.3
LABEL_DOWN = 0.3
CONTENDER = 0.2                     # 選ぶときの値の差は、規則か報酬NN で1番からこの差以内の操作だけ
EXCLUDE_FEATURES = ["standard_headway"]
NN_GREEDY = "報酬NNの貪欲"
VARIANTS = ["規則どおり", "標準", "速すぎ", "遅すぎ", "這う300m", "加速の終わりに1秒制動", "前詰まりで目安どおり", "前詰まりで這う", NN_GREEDY]
MAX_STEPS = 8000
FEAT_COLS = [c for c in rf.STATE_FEATURE_COLS if c not in EXCLUDE_FEATURES]


# =============================================================================
# ワーカー（場面を走らせて候補を集める）
# =============================================================================
_W = {}


def _load_pred(nn_dir):
    from direct_reward_predictor_ymulti import DirectRewardPredictorYMulti
    p = DirectRewardPredictorYMulti(model_path=f"{nn_dir}/direct_reward_model_ymulti.h5",
                                    scaler_path=f"{nn_dir}/direct_reward_scaler_ymulti.pkl",
                                    gate_path=f"{nn_dir}/direct_reward_gate_ymulti.h5",
                                    manifest_path=f"{nn_dir}/direct_reward_manifest_ymulti.json")
    assert p.is_loaded, nn_dir
    return p


def _init(nn_dirs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import apex_ymulti as A
        from environment_ymulti import EnvironmentYMulti
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=STOP_MODE, long_dwell_obs=True)
        preds = [_load_pred(d) for d in nn_dirs]

    def brake_at_accel_end(env, st):
        a = CK.rule_greedy(env, st)
        prev, st["prev_a"] = st.get("prev_a"), a
        if prev == CK.P and a == CK.C and st.get("inj_sec") != env.section:
            st["inj_sec"] = env.section
            st["prev_a"] = CK.B
            return CK.B
        return a
    pols = {"規則どおり": CK.rule_greedy, "標準": CK.follow(), "速すぎ": CK.follow(+5.0), "遅すぎ": CK.follow(-8.0),
            "這う300m": CK.crawl_from(300.0), "加速の終わりに1秒制動": brake_at_accel_end,
            # 健全性チェック【v15】の2つ（前詰まりの局面＝RR.spacing_front_case が当たる所だけ。ほかは標準運転）。山形の5駅で穴が出た比べ（§17.7）
            "前詰まりで目安どおり": CK.spacing_front_ideal, "前詰まりで這う": CK.spacing_no_accel}
    _W.update(A=A, env=env, preds=preds, pols=pols)


def _num(r, k, d=0.0):
    try:
        v = float(r.get(k, d))
        return d if math.isnan(v) else v
    except (TypeError, ValueError):
        return d


def phase_short(r):
    p = str(r.get("phase", ""))
    for key, name in (("駅出発直後", "出発直後"), ("巡航", "巡航"), ("次駅への減速", "減速"), ("駅停車中", "停車中"), ("駅停車完了", "停車完了")):
        if p.startswith(key):
            return name
    return p[:6] or "?"


def _trial(env, preds):
    """許される操作を1歩ずつ試す: [(操作, 1歩後の生の状態, 規則, [報酬NN の種ごと])]。"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    acts = (B_, P_) if env.is_dwelling else (C_, P_, B_)
    out = []
    for b in acts:
        if forb[b]:
            continue
        env.restore(snap)
        with contextlib.redirect_stdout(io.StringIO()):
            env.step(b)
        raw = dict(env.last_raw_state)
        out.append((b, raw, float(RR.evaluate(raw)), [float(p.predict_reward(raw)) for p in preds]))
    env.restore(snap)
    return out


def score(trial):
    rule = {b: v for b, _r, v, _n in trial}
    nn = {b: float(np.mean(n)) for b, _r, _v, n in trial}
    gap_b = max(rule, key=lambda b: abs(nn[b] - rule[b]))
    gap = abs(nn[gap_b] - rule[gap_b])
    rv = sorted(rule.values(), reverse=True)
    clear = len(rv) < 2 or rv[0] - rv[1] >= TIE_RULE
    rtop, ntop = max(rule, key=rule.get), max(nn, key=nn.get)
    flip = (ntop != rtop) and clear
    pull = rule[rtop] - rule[ntop] >= PULL_RULE
    n_seed = len(trial[0][3])
    seed_flip = sum(1 for i in range(n_seed) if max(trial, key=lambda t: t[3][i])[0] != rtop) if clear else 0
    return gap + 0.3 * float(flip) + 0.3 * float(pull), gap, gap_b, flip, pull, rtop, ntop, seed_flip


def _run_chunk(args):
    cid, jobs = args
    A, env, preds, pols = (_W[k] for k in ("A", "env", "preds", "pols"))
    light, heavy, summ = [], [], []
    for ci, vname in jobs:
        case = A.TEST_CASES[ci]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                env.reset(**case["kw"])
        except Exception as e:
            summ.append({"ci": ci, "名前": case["desc"], "走らせ方": vname, "到着": False, "失敗": f"始められない: {str(e)[:80]}"})
            continue
        st, gs = {"braking": False}, {"braking": False}
        done, k = False, 0
        while not done and k < MAX_STEPS:
            dw = bool(env.is_dwelling)
            take = k % (EVERY_DWELL if dw else EVERY_RUN) == 0
            trial = _trial(env, preds) if (take or vname == NN_GREEDY) else None
            if take and trial and len(trial) >= 2:
                sc, gap, gap_b, flip, pull, rtop, ntop, sflip = score(trial)
                r0 = trial[0][1]
                rec = {"ci": ci, "名前": case["desc"], "走らせ方": vname, "k": k, "t": round(float(env.t), 1), "停車中": dw,
                       "区間": int(_num(r0, "section")), "フェーズ": phase_short(r0), "モード": str(r0.get("mode", "")),
                       "速度": round(_num(r0, "current_speed"), 1), "経過": round(float(env.dwell_elapsed), 1) if dw else np.nan,
                       "乖離": round(_num(r0, "headway_deviation"), 1),
                       "点数": round(sc, 4), "差": round(gap, 4), "差の操作": gap_b, "1番が違う": flip, "引っぱる": pull,
                       "規則の1番": rtop, "NNの1番": ntop, "種で1番が違う数": sflip}
                for b, _r, v, n in trial:
                    rec[f"規則_{b}"] = round(v, 3)
                    rec[f"NN_{b}"] = round(float(np.mean(n)), 3)
                    rec[f"NN種_{b}"] = [round(x, 3) for x in n]
                light.append(rec)
                if sc >= MIN_SCORE:
                    h = dict(rec)
                    h["feats"] = {b: rf.state_vector(raw, FEAT_COLS).astype(np.float32) for b, raw, _v, _n in trial}
                    h["trial"] = [(b, {c: raw.get(c) for c in rf.RAW_COLS}, v, n) for b, raw, v, n in trial]
                    heavy.append(h)
            if vname == NN_GREEDY:
                a = max(trial, key=lambda t: float(np.mean(t[3])))[0] if trial else (B_ if dw else C_)
                if dw:
                    st["braking"] = False
            elif dw:
                a = CK.rule_greedy(env, gs)
                st["braking"] = False
            else:
                a = pols[vname](env, st)
            a = CK.apply_forbid(env, st, a)
            with contextlib.redirect_stdout(io.StringIO()):
                _s, _r, done = env.step(int(a))
            k += 1
        summ.append({"ci": ci, "名前": case["desc"], "走らせ方": vname, "到着": bool(env.goal_reached), "失敗": env.fail_reason or "",
                     "着いた時刻": round(float(env.t), 1) if env.goal_reached else np.nan, "歩": k})
    with open(os.path.join(CACHE, f"chunk_{cid:03d}.pkl"), "wb") as f:
        pickle.dump([{"k": h["k"], "ci": h["ci"], "走らせ方": h["走らせ方"], "trial": h["trial"]} for h in heavy], f)
    hv = [{k: v for k, v in h.items() if k != "trial"} | {"chunk": cid} for h in heavy]
    return light, hv, summ


def collect(nn_dirs, workers, cases, variants):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(CACHE, exist_ok=True)
    for p in glob.glob(os.path.join(CACHE, "chunk_*.pkl")):
        os.remove(p)
    jobs = [(ci, v) for v in variants for ci in cases]
    # 報酬NN の貪欲（毎歩3つの操作を試すので重い）が1つのワーカーに偏らないよう、混ぜて配る
    n_chunks = max(1, min(len(jobs), workers * 3))
    chunks = [(i, jobs[i::n_chunks]) for i in range(n_chunks)]
    light, heavy, summ = [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(nn_dirs,)) as ex:
        for n, (l, h, s) in enumerate(ex.map(_run_chunk, chunks), 1):
            light += l
            heavy += h
            summ += s
            if n % max(1, n_chunks // 8) == 0:
                print(f"    {n}/{n_chunks}（候補 {len(light):,}・点数{MIN_SCORE}以上 {len(heavy):,}・{time.time() - t0:.0f}秒）", flush=True)
    L, S = pd.DataFrame(light), pd.DataFrame(summ)
    L.to_pickle(os.path.join(CACHE, "light.pkl"))
    S.to_csv(os.path.join(CACHE, "summ.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(CACHE, "heavy_index.pkl"), "wb") as f:
        pickle.dump(heavy, f)
    json.dump({"nn_dirs": nn_dirs, "cases": list(cases), "variants": list(variants), "every_run": EVERY_RUN, "every_dwell": EVERY_DWELL,
               "min_score": MIN_SCORE, "made": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(CACHE, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return L, heavy, S


# =============================================================================
# LLM のラベルとの照らし合わせ（東西線の学習データで一番近い行）
# =============================================================================
def label_check(heavy):
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    tr = pd.concat([pd.read_csv(f, encoding="utf-8-sig", low_memory=False) for f in sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")))],
                   ignore_index=True)
    rows = tr.to_dict("records")
    with contextlib.redirect_stdout(io.StringIO()):
        X = np.nan_to_num(np.vstack([rf.state_vector(r, FEAT_COLS) for r in rows]).astype(np.float64))
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    grp = (tr["is_dwelling"].astype(float) >= 0.5).astype(int).astype(str) + "|" + tr["current_notch"].astype(str)
    models = {}
    for g in grp.unique():
        idx = np.where(grp.values == g)[0]
        if len(idx) < 3:
            continue
        nnm = NearestNeighbors(n_neighbors=2).fit(Z[idx])
        d, _ = nnm.kneighbors(Z[idx])
        models[g] = (nnm, idx, float(np.median(d[:, 1])))
    y = tr["reward"].astype(float).values
    out = []
    for h in heavy:
        b = h["差の操作"]
        g = f"{int(h['停車中'])}|{NOTCH_STR[b]}"
        if g not in models:
            out.append((np.nan, np.nan, np.nan, False))
            continue
        nnm, idx, thr = models[g]
        z = sc.transform(np.nan_to_num(h["feats"][b].astype(np.float64))[None, :])
        d, j = nnm.kneighbors(z, n_neighbors=1)
        lab = float(y[idx[int(j[0, 0])]])
        nnv, rv = h[f"NN_{b}"], h[f"規則_{b}"]
        near = float(d[0, 0]) < thr
        out.append((float(d[0, 0]), thr, lab, bool(near and abs(lab - nnv) < abs(lab - rv))))
    return out, len(tr)


# =============================================================================
# 選び方と書き出し
# =============================================================================
def speed_band(v):
    for hi in (10, 20, 30, 40, 50, 60):
        if v <= hi:
            return f"{hi - 10}〜{hi}km/h"
    return "60km/h〜"


def dwell_band(s):
    if s <= 60:
        return "〜60秒"
    if s <= 90:
        return "60〜90秒"
    if s <= 180:
        return "90〜180秒"
    return "180秒〜"


def category(r):
    if r["停車中"]:
        return f"停車|区間{r['区間']}|{r['モード']}|{dwell_band(r['経過'])}"
    return f"走行|区間{r['区間']}|{r['フェーズ']}|{r['モード']}|{speed_band(r['速度'])}"


def farthest(X, k, w):
    n = len(X)
    if k >= n:
        return list(range(n))
    picks = [int(np.argmax(w))]
    d = np.linalg.norm(X - X[picks[0]], axis=1)
    while len(picks) < k:
        i = int(np.argmax(d * (1.0 + w)))       # 離れ具合 ×（1＋点数）
        picks.append(i)
        d = np.minimum(d, np.linalg.norm(X - X[i], axis=1))
    return picks


def allocate(df, states):
    w = {s: math.sqrt(len(g)) * (0.5 + g["点数2"].mean()) for s, g in df.groupby("区分")}
    keys = list(w)
    share = np.array([w[s] for s in keys])
    share = share / share.sum() * states
    cnt = np.array([int((df["区分"] == s).sum()) for s in keys])
    base = np.minimum(np.floor(share).astype(int), cnt)            # 最大剰余法（件数を超えない）
    rest = states - int(base.sum())
    order = np.argsort(-(share - np.floor(share)))
    while rest > 0 and (base < cnt).any():
        for j in order:
            if rest <= 0:
                break
            if base[j] < cnt[j]:
                base[j] += 1
                rest -= 1
    return {s: int(n) for s, n in zip(keys, base) if n > 0}


def contender_score(r):
    """選ぶときの点数: 値の差は、規則か報酬NN のどちらかで1番から CONTENDER 以内の操作だけで測る（どちらでも低い操作の差は数えない）。"""
    acts = [b for b in (C_, P_, B_) if f"規則_{b}" in r and r[f"規則_{b}"] == r[f"規則_{b}"]]
    rule = {b: float(r[f"規則_{b}"]) for b in acts}
    nn = {b: float(r[f"NN_{b}"]) for b in acts}
    rt, nt = max(rule.values()), max(nn.values())
    gaps = [abs(nn[b] - rule[b]) for b in acts if rule[b] >= rt - CONTENDER or nn[b] >= nt - CONTENDER]
    return (max(gaps) if gaps else 0.0) + 0.3 * float(r["1番が違う"]) + 0.3 * float(r["引っぱる"])


def nm(b, dw):
    return (NM_DW if dw else NM_RUN).get(int(b), str(b))


def main():
    ap = argparse.ArgumentParser(description="東西線の報酬NN の穴を埋める LLM 評価用CSV")
    ap.add_argument("--plan", action="store_true", help="候補を集めて表だけ出す（書き出さない）")
    ap.add_argument("--reuse", action="store_true", help="控えた候補（coverage_ymulti_tozai/holes_20261202/）を使う")
    ap.add_argument("--states", type=int, default=200, help="選ぶ状態の数（走行中は1状態で最大3行・停車中は2行）")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--nn-dirs", nargs="+", default=NN_DIRS_DEFAULT, help="穴を判定する報酬NN（平均を使う）")
    ap.add_argument("--cases", default="", help="ケース番号（カンマ区切り。既定は75ケースすべて）")
    ap.add_argument("--variants", default="", help="走らせ方（カンマ区切り。既定は " + "・".join(VARIANTS) + "）")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--cache", default=None, help="候補の控えの置き場（既定 coverage_ymulti_tozai/holes_20261202。2026-12-04 の4回目は holes_20261204）")
    a = ap.parse_args()
    if a.cache:
        global CACHE
        CACHE = a.cache
        os.environ["YMULTI_HOLES_CACHE"] = a.cache          # ワーカー（spawn）にも引き継ぐ
    t0 = time.time()
    ref = os.path.join(a.out_dir, "参考")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)

    if a.reuse:
        meta = json.load(open(os.path.join(CACHE, "meta.json"), encoding="utf-8"))
        assert meta["nn_dirs"] == a.nn_dirs, f"控えの報酬NN が違う: {meta['nn_dirs']}"
        L = pd.read_pickle(os.path.join(CACHE, "light.pkl"))
        S = pd.read_csv(os.path.join(CACHE, "summ.csv"), encoding="utf-8-sig")
        heavy = pickle.load(open(os.path.join(CACHE, "heavy_index.pkl"), "rb"))
        print(f"控えを使う（{meta['made']}・候補 {len(L):,}・点数{MIN_SCORE}以上 {len(heavy):,}）", flush=True)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            import apex_ymulti as A
        cases = [int(x) for x in a.cases.split(",") if x] or list(range(len(A.TEST_CASES)))
        variants = [x for x in a.variants.split(",") if x] or VARIANTS
        print(f"テスト{len(cases)}ケース × 走らせ方{len(variants)}通り（報酬NN {'・'.join(a.nn_dirs)}・ワーカー {a.workers}）", flush=True)
        L, heavy, S = collect(a.nn_dirs, a.workers, cases, variants)
        print(f"  候補 {len(L):,} 状態・点数{MIN_SCORE}以上 {len(heavy):,}（{time.time() - t0:.0f}秒）", flush=True)
    os.makedirs(ref, exist_ok=True)

    # ---- 走らせ方ごとの結果（報酬NN の貪欲が規則どおりより悪い走りに行き着くか）----
    rule_t = S[S["走らせ方"] == "規則どおり"].set_index("ci")["着いた時刻"]
    S["規則どおりとの到着の差"] = S["着いた時刻"] - S["ci"].map(rule_t)
    g = S.groupby("走らせ方").agg(本数=("ci", "size"), 到着=("到着", "mean"), 規則どおりとの到着の差の平均=("規則どおりとの到着の差", "mean"),
                                失敗=("失敗", lambda s: int((s.astype(str).str.len() > 0).sum())))
    print(f"\n走らせ方ごとの結果（{S['ci'].nunique()}ケース。到着の差は秒・正は遅い）", flush=True)
    print(g.round(2).to_string(), flush=True)
    fails = S[S["失敗"].astype(str).str.len() > 0].groupby(["走らせ方", "失敗"]).size().rename("本数")
    if len(fails):
        print(fails.to_string(), flush=True)
    S.to_csv(os.path.join(ref, "走らせ方ごとの結果.csv"), index=False, encoding="utf-8-sig")

    # ---- 候補全体の食い違い ----
    L["区分"] = [category(r) for r in L.to_dict("records")]
    print(f"\n候補 {len(L):,}（走行中 {int((~L['停車中']).sum()):,}・停車中 {int(L['停車中'].sum()):,}）: "
          f"1番が違う {L['1番が違う'].mean():.1%}・引っぱる {L['引っぱる'].mean():.1%}・点数{MIN_SCORE}以上 {(L['点数'] >= MIN_SCORE).mean():.1%}", flush=True)
    by_var = L.groupby("走らせ方").agg(候補=("k", "size"), 点数の平均=("点数", "mean"), 引っぱる=("引っぱる", "mean")).round(3)
    print(by_var.to_string(), flush=True)

    # ---- 穴の向き（引っぱる状態: 規則の1番 → 報酬NN の1番）----
    P = L[L["引っぱる"]].copy()
    P["向き"] = [f"{nm(r, d)}→{nm(n, d)}" for r, n, d in zip(P["規則の1番"], P["NNの1番"], P["停車中"])]
    n_seed = len(a.nn_dirs)
    P["種"] = P["種で1番が違う数"]
    dirs = P.groupby(["停車中", "モード", "フェーズ", "向き"]).agg(状態=("k", "size"), ケース=("ci", "nunique"),
                                                         点数の平均=("点数", "mean"), すべての種で同じ=("種", lambda s: (s >= n_seed).mean())).round(3)
    dirs = dirs.sort_values("状態", ascending=False)
    dirs.to_csv(os.path.join(ref, "穴の向き.csv"), encoding="utf-8-sig")
    print(f"\n報酬NN の1番が規則では0.2以上損な状態（引っぱる）: {len(P):,}（{P['ci'].nunique()}ケース）。向きの多い順:", flush=True)
    print(dirs.head(25).to_string(), flush=True)

    # ---- LLM のラベルとの照らし合わせ ----
    chk, n_tr = label_check(heavy)
    H = pd.DataFrame([{k: v for k, v in h.items() if k not in ("feats",)} for h in heavy])
    H["近い行の距離"], H["近いとみなす距離"], H["近い行のラベル"], H["LLMのラベルどおり"] = zip(*chk) if len(chk) else ([], [], [], [])
    H["点数_集めたとき"] = H["点数"]
    H["点数"] = [contender_score(r) for r in H.to_dict("records")]
    H["点数2"] = np.where(H["LLMのラベルどおり"], H["点数"] * LABEL_DOWN, H["点数"])
    H["区分"] = [category(r) for r in H.to_dict("records")]
    lab = H[H["LLMのラベルどおり"]]
    print(f"\n点数{MIN_SCORE}以上の {len(H):,} 状態のうち、すぐ近くの評価済みの行（東西線の学習データ {n_tr:,}行）の LLM のラベルが"
          f"報酬NN の側: {len(lab):,}（{len(lab) / max(1, len(H)):.1%}。点数を{LABEL_DOWN}倍にした）", flush=True)
    if len(lab):
        vals = []
        for (dw, md, op), gg in lab.assign(操作=[nm(b, d) for b, d in zip(lab["差の操作"], lab["停車中"])]).groupby(["停車中", "モード", "操作"]):
            b = gg["差の操作"].iloc[0]
            vals.append({"停車中": dw, "モード": md, "操作": op, "状態": len(gg),
                         "規則": round(float(np.mean([r[f"規則_{x}"] for r, x in zip(gg.to_dict("records"), gg["差の操作"])])), 2),
                         "報酬NN": round(float(np.mean([r[f"NN_{x}"] for r, x in zip(gg.to_dict("records"), gg["差の操作"])])), 2),
                         "近い行のLLMのラベル": round(float(gg["近い行のラベル"].mean()), 2)})
        lt = pd.DataFrame(vals).sort_values("状態", ascending=False)
        lt.to_csv(os.path.join(ref, "LLMのラベルどおりの食い違い.csv"), index=False, encoding="utf-8-sig")
        print(lt.head(15).to_string(index=False), flush=True)

    # ---- 区分の表 ----
    E = H[H["点数2"] >= MIN_SCORE].copy()
    tab = E.groupby("区分").agg(候補=("k", "size"), 点数の平均=("点数2", "mean"), 引っぱる=("引っぱる", "mean"),
                              一番が違う=("1番が違う", "mean"), 報酬NNの貪欲=("走らせ方", lambda s: (s == NN_GREEDY).mean())).round(3)
    tab.to_csv(os.path.join(ref, "区分の表.csv"), encoding="utf-8-sig")
    print(f"\n選ぶ対象（照らし合わせのあとも点数{MIN_SCORE}以上）: {len(E):,} 状態・{tab.shape[0]} 区分。点数の平均の高い順（上位25）", flush=True)
    print(tab.sort_values("点数の平均", ascending=False).head(25).to_string(), flush=True)
    if a.plan:
        print(f"\n（--plan なので書き出さない。{time.time() - t0:.0f}秒）", flush=True)
        return 0

    # ---- 選ぶ ----
    E = E.reset_index(drop=True)
    alloc = allocate(E, a.states)
    feats = {(h["chunk"], h["ci"], h["走らせ方"], h["k"]): h["feats"] for h in heavy}
    Xs = []
    for r in E.to_dict("records"):
        f = feats[(r["chunk"], r["ci"], r["走らせ方"], r["k"])]
        Xs.append(f[min(f)])                       # 状態の代表は一番小さい操作の行（走行中は惰行・停車中は発車があれば発車）
    X = np.vstack(Xs).astype(np.float64)
    sd = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / np.where(sd > 1e-9, sd, 1.0)
    picks = []
    for s, n in alloc.items():
        idx = E.index[E["区分"] == s].tolist()
        sel = farthest(Z[idx], n, E["点数2"].values[idx])
        picks += [idx[j] for j in sel]
    sel_df = E.loc[picks].copy()
    sel_df.drop(columns=[c for c in sel_df.columns if c.startswith("NN種_")]).to_csv(
        os.path.join(ref, "選んだ状態.csv"), index=False, encoding="utf-8-sig")
    print(f"\n選んだ状態 {len(sel_df)}（走行中 {int((~sel_df['停車中']).sum())}・停車中 {int(sel_df['停車中'].sum())}・"
          f"点数の平均 {sel_df['点数2'].mean():.2f}・選ぶ対象全体 {E['点数2'].mean():.2f}・報酬NN の貪欲から {int((sel_df['走らせ方'] == NN_GREEDY).sum())}）", flush=True)
    print(sel_df.groupby(["停車中", "区間", "モード"]).size().rename("状態").to_string(), flush=True)

    # ---- 書き出す（選んだ状態の生の状態を控えから読む）----
    need = {}
    for r in sel_df.to_dict("records"):
        need.setdefault(int(r["chunk"]), set()).add((int(r["ci"]), r["走らせ方"], int(r["k"])))
    trials = {}
    for cid, keys in need.items():
        for h in pickle.load(open(os.path.join(CACHE, f"chunk_{cid:03d}.pkl"), "rb")):
            key = (int(h["ci"]), h["走らせ方"], int(h["k"]))
            if key in keys:
                trials[(cid,) + key] = h["trial"]
    out = {"01_走行中の穴": [], "02_駅停車中の穴": []}
    for r in sel_df.to_dict("records"):
        tr_ = trials[(int(r["chunk"]), int(r["ci"]), r["走らせ方"], int(r["k"]))]
        for b, raw, _v, _n in tr_:
            row = dict(raw)
            row["run_id"] = f"tozai_holes__{r['走らせ方']}__c{int(r['ci']):02d}__k{int(r['k'])}__{TAG[b]}"
            row["cov_stratum"] = r["区分"]
            out["02_駅停車中の穴" if r["停車中"] else "01_走行中の穴"].append(row)
    out_cols = list(rf.RAW_COLS) + ["cov_stratum"]
    for name, rows in out.items():
        rows.sort(key=lambda x: x["run_id"])
        path = os.path.join(a.out_dir, name + ".csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.DictWriter(fh, fieldnames=out_cols, extrasaction="ignore")
            wr.writeheader()
            for row in rows:
                wr.writerow({c: (json.dumps(row.get(c, ""), ensure_ascii=False) if isinstance(row.get(c, ""), (dict, list)) else row.get(c, ""))
                             for c in out_cols})
        print(f"{path}: {len(rows)} 行", flush=True)
    print(f"（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
