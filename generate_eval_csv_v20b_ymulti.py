# -*- coding: utf-8 -*-
"""
報酬NN の穴を埋める評価用CSV（2026-11-06・利用者の依頼・設計メモ §10.85）。**プロンプト・規則は v20 のまま**。

利用者の依頼（11/06）: 「現在DQN学習中です。その間に、LLMによる評価を追加で実施したいと思います。報酬NNの穴を埋めるように追加のデータ出力をお願いします。」
**学習中の DQN（20261106115032_split）のワーカーが1000サイクルごとに本体のモジュールと報酬NN を読み直すので、山形のモジュールは読むだけ**（GPU も使わない）。
11/03 の v17b（generate_eval_csv_v17b_ymulti.py）と同じ考え方で、

  1. 学習データ（train_reward_csv_direct_Yamagata）で、局面（case_of・v20 の規則の判定の順）× ノッチごとに |LLM − v20 の規則| を測り、
     LLM のラベルが規則どおりの局面 × ノッチ（LLM_OK 以下）を「データを足せば直る」とする（規則から外れるノッチはデータを足しても直らない）
  2. 学習中の DQN のテスト（最近の DQN_N_CYCLES サイクル × 42ケース）の再生と、テストケース42本のルール貪欲・標準運転で、2歩おきに各状態の
     許される3ノッチを試し、報酬NN（今の本番＝v20・種1。CPU でまとめて推論）と v20 のルール報酬を比べる
  3. 報酬NN と規則の差が GAP_MIN 以上のノッチ（か、最も高いノッチの入れ替わり）が 1. の「データを足せば直る」ノッチにある状態（fillable）を、局面ごとに
     √件数 ×（0.5＋その割合）×（学習データが少なければ1.5倍）で配り、食い違いの大きさ・学習データからの遠さ・DQN の再生を優先して、
     特徴量で互いに離れた順に選ぶ
  4. 11/06 の作り直しで外れた「v20 で基準が変わったのに評価し直していない行」（v20 の 04 に入れなかった残り）を、互いに離れた順に並べて足す

出力: 評価用csv_Yamagata_v20b/（評価ランナーはファイル名の順に処理する。重要な順）
  01_通常運転と遅延回復.csv     通常運転・遅延回復・案C（到着間隔がそろう着時刻）・v19（定刻に遅れそうなときの惰行）・標準運転曲線の加速区間・出発直後
  02_先行に近い局面.csv         団子運転の帯・観測した遅延・案B（信号に従う）・這う・停車延長後の再加速・駅接近の目安・駅間停車防止・間隔調整
  03_減速と停車.csv             次駅への減速フェーズ・停車完了の手前・低速からの再加速・先行待ち・そのほか
  04_基準変更の残り.csv         上の4.
  参考/                         局面ごとの |LLM − 規則|（学習データ）と 報酬NN と規則の食い違い（DQN が通った状態）の表・状態の一覧・ジョブの一覧

    cd /home/haru1/apex-train
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20b_ymulti.py --plan              # 表と件数だけ（候補は coverage_ymulti/candidates_v20b.pkl に控える）
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20b_ymulti.py --reuse-candidates  # 書き出す
    uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v20b --out-dir 評価済ログ_Yamagata_v20b --dry-run
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""              # GPU は使わない（学習中の DQN の学習器と取り合わない。10/29）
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
import standard_policy_ymulti as SP
import check_reward_sanity_ymulti as CK
import prompt_versions_ymulti as PV
import label_checks_ymulti as LC
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
import generate_eval_csv_v17_ymulti as G17
import generate_eval_csv_v17b_ymulti as G17B
from generate_eval_csv_visited_ymulti import farthest_points

OUT_DIR = "評価用csv_Yamagata_v20b"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261106115032_split")
DQN_N_CYCLES = 6               # 最近のテストのうち、等間隔に選ぶサイクルの数
V20_EVAL_CSV = "評価用csv_Yamagata_v20/04_基準変更_v20.csv"
TRAIN_BEFORE_V20 = "train_reward_csv_direct_Yamagata_backup_20261106_before_v20"
C_, P_, B_ = COV.C_, COV.P_, COV.B_
NM = {C_: "惰行", P_: "力行", B_: "制動"}
FILES = {"01": "01_通常運転と遅延回復.csv", "02": "02_先行に近い局面.csv", "03": "03_減速と停車.csv", "04": "04_基準変更の残り.csv"}
LLM_OK = 0.12        # 学習データで |LLM − 規則| の平均がこれ以下の局面だけ（LLM のラベルが規則どおり＝データを足せば報酬NN が直る）
LLM_MIN_ROWS = 20    # その局面の学習データがこれ未満なら、LLM が規則どおりかは「足りない」（入れる。1行も無い局面は穴そのもの）
GAP_MIN = 0.2        # 報酬NN と規則の差（ノッチの中の最大）がこれ以上か、最も高いノッチが違えば候補
TIE_RULE = 0.1       # 規則の値の1番目と2番目の差がこれ未満なら、報酬NN の最も高いノッチが違っても食い違いに数えない
SCARCE_ROWS = 100    # その局面の学習データがこれ未満なら、配る状態を1.5倍にする
LABEL_COLS = ("reward", "reason", "llm_mode", "checks", "llm_raw", "eval_seconds", "prompt_version", "除外理由", "世代", "_src")


def _f(r, k, default=0.0):
    return rf._f(r, k, default)


# =============================================================================
# 局面の名前（rule_reward_ymulti._evaluate_running_base の v20 の順。v17b の case_of に 案B・案C・v19 を足した）
# =============================================================================
def case_of(raw):
    """(局面の名前, ノコギリ運転の上限が当たるか)。停車中は '停車中'。"""
    if _f(raw, "is_dwelling") >= 0.5:
        return "停車中", False
    mode = RR._mode_of(raw)
    cap = RR.sawtooth_cap(raw) < 1.0
    speed, signal, limit = _f(raw, "current_speed"), _f(raw, "signal_speed"), _f(raw, "speed_limit")
    phase = RR._s(raw, "phase")
    brake = RR._s(raw, "current_notch").startswith("ブレ")
    dist = _f(raw, "dist_to_next_station")
    delta_eff = _f(raw, "delta_stop_eff", dist - _f(raw, "req_stop_dist"))
    if signal > 0.0 and speed > signal + 2.0:
        return "即0.0・信号超過", cap
    if speed > 0.5 and ((not brake and delta_eff <= 0.0) or (brake and delta_eff < -5.0)):
        return "即0.0・止まれない", cap
    if (limit > 0.0 and speed > limit + 0.5) or (signal > 0.0 and speed > signal + 0.5):
        return "制限・現示をわずかに超過", cap
    if phase.startswith("駅停車完了"):
        return "停車完了", False
    if RR.waiting_at_limit(raw):
        return "先行待ち", cap
    sg = RR.signal_follow_case(raw)
    if sg is not None:
        n = sg[0]
        return "案B・" + ("信号に従って制動" if "ぶつかりそう" in n else ("信号のすぐ下" if "すぐ下" in n else "力行し直さない")), cap
    k = G17.rule_kind(raw)
    if k is not None:
        return "見込み・" + k, cap
    if RR.overstay_crawl_case(raw) is not None:
        return "這う（v11）", cap
    bal = RR.balance_case(raw, mode)
    if bal is not None:
        return "案C・到着間隔がそろう着時刻より早く着かない", cap
    if RR.after_overstay_reaccel_case(raw) is not None:
        return "停車延長後の再加速（v13）", cap
    if RR.approach_case(raw) is not None:
        return "駅接近の目安（v16）", cap
    if speed < 5.0 and dist > 30.0 and signal > 5.0:
        if RR.restart_after_clear(raw) or not phase.startswith("次駅への減速"):
            return "低速・再加速（ちんたら）", cap
    if phase.startswith("次駅への減速"):
        if RR.overslow_core(raw, mode):
            return "減速・減速しすぎ", cap
        if RR.normal_late_coast_case(raw, mode) is not None:
            return "減速・定刻に遅れそうなときの惰行（v19）", cap
        b = "余裕0以下" if delta_eff <= 0 else ("余裕15m以下" if delta_eff <= 15 else ("余裕60m以下" if delta_eff <= 60 else "余裕60m超"))
        return "減速・" + b, cap
    name, cap2 = G17B.case_of(raw)
    if name.startswith("通常・") and RR.normal_late_coast_case(raw, mode) is not None:
        return "通常・定刻に遅れそうなときの惰行（v19）", cap
    return name, cap


def file_of(cat):
    """局面 → ファイル番号。"""
    if cat.startswith(("通常・", "遅延回復・", "案C・", "出発直後・")):
        return "01"
    if cat.startswith(("見込み・", "案B・", "這う", "停車延長後", "駅接近", "駅間停車防止", "間隔調整")):
        return "02"
    return "03"


# =============================================================================
# 1. 学習データで LLM のラベルが規則どおりか（局面 × ノッチ）
# =============================================================================
def _agree_chunk(df):
    out = []
    for r in df.to_dict("records"):
        if _f(r, "is_dwelling") >= 0.5:
            continue
        try:
            cat, _cap = case_of(dict(r))
            v = float(RR.evaluate(dict(r)))
        except Exception:
            continue
        out.append((cat, str(r.get("current_notch", ""))[:2], float(r["reward"]), v))
    return out


def llm_rule_agreement(workers):
    fs = sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")))
    d = pd.concat([pd.read_csv(f, low_memory=False, encoding="utf-8-sig") for f in fs], ignore_index=True)
    d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [x for part in ex.map(_agree_chunk, [d.iloc[i::workers * 2] for i in range(workers * 2)]) for x in part]
    a = pd.DataFrame(rows, columns=["局面", "ノッチ", "LLM", "規則"])
    a["差"] = (a["LLM"] - a["規則"]).abs()
    by_case = a.groupby("局面").agg(学習の行=("差", "size"), LLMと規則の差=("差", "mean"))
    by_notch = a.groupby(["局面", "ノッチ"]).agg(行=("差", "size"), LLM=("LLM", "mean"), 規則=("規則", "mean"), 差=("差", "mean"))
    return by_case, by_notch


# =============================================================================
# 2. 候補（DQN の再生・テストケースのルール貪欲と標準運転）
# =============================================================================
def latest_cycles(run, n):
    cyc = sorted({int(re.match(r"(\d+)_0_meta\.json$", os.path.basename(p)).group(1))
                  for p in glob.glob(os.path.join(run, "*_0_meta.json"))})
    if not cyc:
        return []
    if len(cyc) <= n:
        return cyc
    idx = np.linspace(len(cyc) * 0.5, len(cyc) - 1, n).round().astype(int)    # 後ろ半分から等間隔（最近の DQN が通る状態）
    return sorted({cyc[i] for i in idx})


POLICIES = {"ルール貪欲v20": lambda env, st: CK.rule_greedy(env, st),
            "標準運転": lambda env, st: SP.follow_action(env, st)}


def build_jobs(dqn_run, cycles):
    with contextlib.redirect_stdout(io.StringIO()):
        import apex_ymulti as AX
    jobs = [("pol", ci, post) for ci in range(len(AX.TEST_CASES)) for post in POLICIES]
    run = os.path.basename(os.path.normpath(dqn_run))
    for cyc in cycles:
        for p in sorted(glob.glob(os.path.join(dqn_run, f"{cyc}_*_meta.json")),
                        key=lambda q: int(re.search(r"_(\d+)_meta", q).group(1))):
            meta = json.load(open(p, encoding="utf-8"))
            jobs.append(("dqn", run, int(cyc), int(meta["case"])))
    return jobs


def job_tag(job):
    return f"{job[1]}__c{job[2]}__ci{job[3]}" if job[0] == "dqn" else f"test{job[1]}__{job[2]}"


def walk(env, job, on_state, max_steps=6000):
    if job[0] == "dqn":
        _, run, cyc, ci = job
        meta = json.load(open(os.path.join("data_ymulti", run, f"{cyc}_{ci}_meta.json"), encoding="utf-8"))
        log = pd.read_csv(os.path.join("data_ymulti", run, f"{cyc}_{ci}.csv"), low_memory=False, usecols=["current_notch"])
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset(**meta["kw"])
        for k, nt in enumerate(log["current_notch"]):
            if not env.is_dwelling:
                on_state(k)
            _o, _r, done = env.step(V8.safe(env, COV.NOTCH[nt]))
            if done:
                break
        return
    with contextlib.redirect_stdout(io.StringIO()):
        import apex_ymulti as AX
        env.reset(**dict(AX.TEST_CASES[job[1]]["kw"]))
    st, pol = {"braking": False}, POLICIES[job[2]]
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


def probe(env):
    """許される各ノッチを1歩試す。返り値 [(ノッチ, 1歩後の生の状態, v20 のルール報酬, 局面, 上限)]（状態は元に戻す）。"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    out = []
    for b in (C_, P_, B_):
        if forb[b]:
            continue
        env.restore(snap)
        env.step(b)
        raw = G17B._slim(dict(env.last_raw_state))
        cs, cap = case_of(raw)
        out.append((b, raw, float(RR.evaluate(dict(raw))), cs, cap))
    env.restore(snap)
    return out


def _collect_chunk(items):
    env = G17B._make_env("rough")
    cands = []
    for ji, job in items:
        src = "DQN" if job[0] == "dqn" else "決まった方策"
        states = []

        def on_state(k, env=env, states=states):
            if k % 2:
                return                       # 2歩おき
            states.append((k, float(env.position), probe(env)))
        try:
            walk(env, job, on_state)
        except Exception as e:              # 1本の走行の失敗で全体を止めない
            print(f"  走行の失敗 {job_tag(job)}: {e}", flush=True)
            continue
        raws = [t[1] for _k, _p, tr in states for t in tr]
        if not raws:
            continue
        nn, Xs = G17B.nn_batch(raws)
        i = 0
        for k, pos, tr in states:
            n = len(tr)
            v_nn, v_ru = np.array(nn[i:i + n]), np.array([t[2] for t in tr])
            xs = Xs[i:i + n]
            i += n
            if n < 2:
                continue                     # 1ノッチしか許されない状態（強制制動など）は比べられない
            j0 = next((j for j, t in enumerate(tr) if t[0] == C_), 0)
            gap = float(np.max(np.abs(v_nn - v_ru)))
            srt = np.sort(v_ru)
            flip = (srt[-1] - srt[-2]) >= TIE_RULE and int(np.argmax(v_nn)) != int(np.argmax(v_ru))
            cands.append(dict(ji=ji, k=k, pos=pos, src=src, cat=tr[j0][3], sec=int(_f(tr[j0][1], "section")), gap=gap, flip=bool(flip),
                              cap=bool(any(t[4] for t in tr)), x=xs[j0].astype(np.float32),
                              vals={NM[t[0]]: (round(float(a), 3), round(float(b), 3)) for t, a, b in zip(tr, v_nn, v_ru)}))
    return cands


NOTCH2 = {"惰行": "惰行", "力行": "力行", "制動": "ブレ"}     # 候補の値の名前 → 学習データのノッチ（current_notch の先頭2文字）


def fillable(cat, vals, flip, ok_notch):
    """データを足せば直る食い違いか。報酬NN と規則の差が GAP_MIN 以上のノッチのうち、学習データで LLM がそのノッチを規則どおりに
    付けている（局面 × ノッチの |LLM − 規則| が LLM_OK 以下か、行が LLM_MIN_ROWS 未満）ものがあるか、最も高いノッチが違い、
    報酬NN と規則それぞれの最も高いノッチで LLM が規則どおりか。"""
    ok = {n: ok_notch.get((cat, NOTCH2[n]), True) for n in vals}
    if any(abs(a - b) >= GAP_MIN and ok[n] for n, (a, b) in vals.items()):
        return True
    if flip:
        nn_best = max(vals, key=lambda n: vals[n][0])
        ru_best = max(vals, key=lambda n: vals[n][1])
        return ok[nn_best] and ok[ru_best]
    return False


def _variants_chunk(items):
    env = G17B._make_env("rough")
    out = []
    for ji, job, ks in items:
        def on_state(k, ks=ks, ji=ji):
            if k in ks:
                out.append((ji, k, probe(env), float(env.position)))
        walk(env, job, on_state)
    return out


# =============================================================================
# 4. 基準変更の残り（v20 の 04 に入れなかった行）
# =============================================================================
def _parts_chunk(df):
    p = PV.changed_in_v20_parts(df, gen="v19")
    return pd.DataFrame({k: v.values for k, v in p.items()}, index=df.index)


def rows_04(workers, sc, cols):
    """作り直す前（v19）の学習データのうち v20 で基準が変わった行から、v20 の 04 に入れた行を除いた残り（互いに離れた順）。"""
    fs = sorted(glob.glob(os.path.join(TRAIN_BEFORE_V20, "*.csv")))
    d = pd.concat([pd.read_csv(f, low_memory=False, encoding="utf-8-sig").assign(_src=os.path.basename(f)) for f in fs],
                  ignore_index=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = pd.concat(list(ex.map(_parts_chunk, [d.iloc[i::workers * 2] for i in range(workers * 2)]))).reindex(d.index)
    why = pd.Series("", index=d.index)
    ch = pd.Series(False, index=d.index)
    for k in res.columns:
        m = res[k].fillna(False).astype(bool)
        why[m & (why == "")] = k
        ch |= m
    done = pd.read_csv(V20_EVAL_CSV, low_memory=False, encoding="utf-8-sig")
    key_done = {(re.sub(r"^\d\d__", "", str(r)), str(t)) for r, t in zip(done["run_id"], done["time"])}
    sel = d[ch].copy()
    sel["cov_stratum"] = why[ch]
    keys = [(re.sub(r"^\d\d__", "", str(r)), str(t)) for r, t in zip(sel["run_id"], sel["time"])]
    sel = sel[[k not in key_done for k in keys]]
    out = []
    for r in sel.to_dict("records"):
        q = {k: v for k, v in r.items() if k not in LABEL_COLS}
        q["run_id"] = "04__" + re.sub(r"^\d\d__", "", str(r.get("run_id", "")))
        out.append(q)
    if out:
        X1 = sc.transform(np.vstack([rf.state_vector(r, cols) for r in out]))
        order = farthest_points(X1, len(out), np.zeros(len(out)))
        out = [out[i] for i in order]
    print(f"[04] v20 で基準が変わった {int(ch.sum()):,} 行のうち、v20 の 04 で評価し直していない {len(out):,} 行")
    if out:
        print("     " + pd.Series([r["cov_stratum"] for r in out]).value_counts().to_string().replace("\n", "\n     "))
    return out


# =============================================================================
def rows_from(job, k, trial, stratum, tag):
    rows = []
    for b, raw, v_rule, cat, _cap in trial:
        r = dict(raw)
        r["run_id"] = f"v20b_{tag}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = stratum
        r["_rule"] = v_rule
        rows.append(r)
    return rows


def reference_table(rows):
    if not rows:
        return pd.DataFrame()
    nn, _x = G17B.nn_batch([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    out = []
    for r, v in zip(rows, nn):
        q = {k: v2 for k, v2 in r.items() if not k.startswith("_")}
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": q.get("current_notch"),
                    "局面": case_of(dict(q))[0], "モード": rf.decide_mode(dict(q)),
                    "v20のルール報酬": round(float(r.get("_rule", RR.evaluate(dict(q)))), 3), "報酬NN": round(float(v), 3),
                    "フェーズ": str(q.get("phase", ""))[:8], "速度": round(_f(q, "current_speed"), 2), "v_std": round(_f(q, "v_std"), 2),
                    "信号": round(_f(q, "signal_speed"), 1), "通算の遅れ[s]": round(_f(q, "total_delay"), 1),
                    "駅まで[m]": round(_f(q, "dist_to_next_station"), 0), "区間": int(_f(q, "section"))})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="報酬NN の穴を埋める評価用CSV（v20 のまま。学習中の DQN に触れない）")
    ap.add_argument("--states", type=int, default=210, help="01〜03 の状態の数の合計（1状態あたり3行まで）")
    ap.add_argument("--max-04", type=int, default=0, help="04 基準変更の残りの行の上限（0 なら全部）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=None, help="再生する DQN のテストのサイクル（既定は最近の後ろ半分から等間隔に6つ）")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 200)

    print("[1] 学習データで局面ごとに LLM のラベルが規則どおりかを測ります", flush=True)
    by_case, by_notch = llm_rule_agreement(a.workers)

    cand_path = os.path.join("coverage_ymulti", "candidates_v20b.pkl")
    saved = joblib.load(cand_path) if a.reuse_candidates and os.path.exists(cand_path) else None
    if isinstance(saved, dict) and "jobs" in saved:
        jobs, cands, cycles = saved["jobs"], saved["cands"], saved.get("cycles")
        print(f"前回集めた候補を使います: {len(cands):,} 状態（{saved.get('made', '')}・DQN のサイクル {cycles}）")
    else:
        cycles = a.dqn_cycles or latest_cycles(a.dqn_run, DQN_N_CYCLES)
        jobs, cands = build_jobs(a.dqn_run, cycles), []
        print(f"[2] テストケース × 走らせ方 {sum(j[0] == 'pol' for j in jobs)} 本・DQN の再生 {sum(j[0] == 'dqn' for j in jobs)} 本"
              f"（{os.path.basename(a.dqn_run)} のサイクル {cycles}）/ 並列 {a.workers}", flush=True)
        n, parts = 0, a.workers * 4
        for part in G17B._pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 8 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態  {time.time() - t0:.0f} 秒", flush=True)
        os.makedirs(os.path.dirname(cand_path), exist_ok=True)
        joblib.dump({"jobs": jobs, "cands": cands, "cycles": cycles, "made": time.strftime("%Y-%m-%d %H:%M")}, cand_path)
    cd = pd.DataFrame(cands)
    if cd.empty:
        print("候補がありませんでした")
        return

    # 局面ごとの食い違い（DQN が通った状態で）と、LLM が規則どおりか。
    # 【11/06】LLM が規則どおりかは局面 × ノッチで見る（局面の平均では通っても、報酬NN が外れるノッチで LLM も規則から外れていれば、
    # データを足しても LLM と同じ値を覚えるだけで直らない。例: 前詰まりの目安の上限以上の惰行〔LLM と規則の差0.22〕・減速フェーズの余裕60m超の力行〔0.15〕）
    ok_notch = {(c, n): bool(r["行"] < LLM_MIN_ROWS or r["差"] <= LLM_OK) for (c, n), r in by_notch.iterrows()}
    cd["hit"] = (cd["gap"] >= GAP_MIN) | cd["flip"]
    cd["fill"] = [fillable(cat, vals, flip, ok_notch) for cat, vals, flip in zip(cd["cat"], cd["vals"], cd["flip"])]
    tab = cd.groupby("cat").agg(状態=("gap", "size"), DQNの状態=("src", lambda s: int((s == "DQN").sum())),
                               差の平均=("gap", "mean"), 食い違い=("hit", "sum"), 最良が違う=("flip", "sum"), データで直る=("fill", "sum"))
    tab = tab.join(by_case, how="left")
    tab["学習の行"] = tab["学習の行"].fillna(0).astype(int)
    tab["LLMは規則どおり"] = (tab["LLMと規則の差"] <= LLM_OK) | (tab["学習の行"] < LLM_MIN_ROWS)
    tab["対象"] = (tab["データで直る"] >= 3) & ~tab.index.str.startswith(("即0.0", "停車完了", "先行待ち"))
    tab = tab.sort_values(["対象", "データで直る"], ascending=False)
    print("\n[3] 局面ごとの 報酬NN と規則の食い違い（2歩おきの状態・3ノッチの差の最大）と、学習データの |LLM − 規則|")
    print(tab.round(3).to_string())

    targets = set(tab.index[tab["対象"]])
    cols = list(G17B.nn_predictor().state_cols)
    X0 = np.vstack(cd["x"].values)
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
    pool = np.where(cd["cat"].isin(targets).values & cd["fill"].values)[0]
    strata = cd["cat"].values[pool]
    counts = pd.Series(strata).value_counts()
    # 配り方: √件数 ×（0.5 ＋ その局面でデータで直る食い違いの状態の割合）×（学習データが SCARCE_ROWS 行未満なら ×1.5）。
    # 件数の多い局面（遅延回復で維持帯より遅い〔DQN が長く通る・食い違い12%〕）に偏らず、報酬NN がほとんど外す局面
    # （帯を続けているあいだ〔学習データ 0〜13行・食い違い 40〜88%〕）を厚くする
    rate = (tab["データで直る"] / tab["状態"]).reindex(counts.index).fillna(0.0)
    scarce = (tab["学習の行"].reindex(counts.index).fillna(0) < SCARCE_ROWS).astype(float)
    w = np.sqrt(counts.astype(float)) * (0.5 + rate) * (1.0 + 0.5 * scarce)
    q = (w / w.sum() * a.states).round().astype(int).clip(lower=1)
    q = np.minimum(q, counts.reindex(q.index)).astype(int)
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = pool[strata == s]
        seed = cd["gap"].values[sub] + 0.3 * cd["flip"].values[sub] + 0.3 * (cd["src"].values[sub] == "DQN") + 0.2 * np.minimum(d_train[sub], 3.0)
        sel = farthest_points(Xs[sub], int(qq), seed)
        picks += [(int(sub[j]), s) for j in sel]
    alloc = pd.DataFrame({"候補": counts, "選ぶ": q}).fillna(0).astype(int)
    alloc["ファイル"] = [file_of(c) for c in alloc.index]
    alloc = alloc.sort_values(["ファイル", "選ぶ"], ascending=[True, False])
    print(f"\n[3] 食い違う状態 {len(pool):,} から {len(picks)} 状態を選ぶ")
    print(alloc.to_string())

    r04 = rows_04(a.workers, sc, cols)
    if a.max_04 and len(r04) > a.max_04:
        r04 = r04[:a.max_04]
    if a.plan:
        print(f"\n（{time.time() - t0:.0f} 秒）")
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    tab.to_csv(os.path.join(a.out_dir, "参考", "局面ごとの食い違い.csv"), encoding="utf-8-sig")
    by_notch.round(3).to_csv(os.path.join(a.out_dir, "参考", "局面とノッチごとのLLMと規則（学習データ）.csv"), encoding="utf-8-sig")
    alloc.to_csv(os.path.join(a.out_dir, "参考", "区分の表.csv"), encoding="utf-8-sig")
    pd.DataFrame([{"no": i, "job": job_tag(j)} for i, j in enumerate(jobs)]).to_csv(
        os.path.join(a.out_dir, "参考", "ジョブの一覧.csv"), index=False, encoding="utf-8-sig")
    wantk = defaultdict(dict)
    for i, s in picks:
        wantk[int(cd.at[i, "ji"])][int(cd.at[i, "k"])] = (i, s)
    items = [(ji, jobs[ji], set(ks)) for ji, ks in sorted(wantk.items())]
    got = {}
    for part in G17B._pool_map(_variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
        for ji, k, trial, pos in part:
            got[(ji, k)] = (trial, pos)
    states = defaultdict(list)
    miss = moved = 0
    for ji, ks in wantk.items():
        for k, (i, s) in ks.items():
            trial, pos = got.get((ji, k), (None, None))
            if not trial:
                miss += 1
                continue
            if abs(pos - float(cd.at[i, "pos"])) > 1e-6:
                moved += 1
                continue
            fno = file_of(s)
            rs = rows_from(jobs[ji], k, trial, s, fno)
            rep = next((r for r in rs if r["run_id"].endswith("__C")), rs[0])
            states[fno].append((rep, rs))
    if miss or moved:
        print(f"作り直せなかった状態 {miss}・位置が食い違った状態 {moved}（どちらも書かない）")
    total = 0
    for fno in ("01", "02", "03"):
        st = G17.order_states(states[fno]) if len(states[fno]) > 2 else states[fno]
        rows = [r for _s0, rs in st for r in rs]
        print(f"[{FILES[fno]}] {len(st)} 状態・{len(rows):,} 行", flush=True)
        if not rows:
            continue
        V8.write_rows(a.out_dir, FILES[fno], [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
        reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FILES[fno]}"), index=False, encoding="utf-8-sig")
        total += len(rows)
    if r04:
        V8.write_rows(a.out_dir, FILES["04"], r04)
        total += len(r04)
    print(f"合計 {total:,} 行 → {a.out_dir}/（{time.time() - t0:.0f} 秒）")


if __name__ == "__main__":
    main()
