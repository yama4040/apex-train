# -*- coding: utf-8 -*-
"""
報酬NN の穴を埋める評価用CSV その2（2026-11-08・利用者の依頼・設計メモ §10.88）。**プロンプト・規則は v20 のまま**。

利用者の依頼（11/08）: 「DQN学習中に評価データを追加しましょう。合計で2000行程度で評価用データを作成しLLMによる評価を開始してください。」
**学習中の DQN（20261108212916_split）のワーカーが1000サイクルごとに本体のモジュールと報酬NN を読み直すので、山形のモジュールは読むだけ**（GPU も使わない）。
11/08 の確かめ（§10.87）で残った穴を埋める。

  A. 古い世代（v2〜v17）のラベルで、今の規則から外れているものを今のプロンプト（v20）で評価し直す。
     元の run_id（番号を外したもの）・時刻・ノッチ・位置のまま書くので、作り直し（refresh_train_data_ymulti.py）で古いラベルと置き換わる
     （書き出したあと読み直して、作り直しの鍵が元の行と一致するかを確かめる）。
     01: 駅出発直後に続けて力行する歩（通常運転・遅延回復）で、ラベルが規則より0.1以上低い行
         （古い世代 LLM 0.83／規則 0.97・1,000行近く。v18〜v20 は 0.94〜0.98 で規則どおり。報酬NN が発車の力行を0.8前後と低く付け、
          制動を挟んだあとの力行〔0.95〕より低いので、発車の力行⇔制動が報酬NN で得になっていた）
     04: そのほかの局面 × ノッチで、v18〜v20 のラベルは規則どおり（|LLM − 規則| の平均0.12以下・10行以上）なのに、古い世代の行が
         0.15以上（低速での再加速・出発直後は0.10以上）外れているもの。
     旧世代の再利用分（reuse_old_solo.csv）の行は、作り直しの state_key ではなく reuse_old_solo_ymulti.py の reeval_key で置き換わるので、
     reeval_key の列を付けて書く（reuse_old_solo_ymulti.py が見る出力先に 評価済ログ_Yamagata_v20c を足した）
  B〜D. 新しい状態（許される3ノッチの組）。テストケース42本と先行が近いシナリオ（先行65・50km/h × 出発間隔60・75・90秒 × 突発的な遅延、
     先行の団子、自列車の遅れ）を、規則の1歩貪欲・標準運転・発車をためらう走り方（10秒 力行⇔制動・5秒制動して待つ・1秒惰行）で走らせ、
     前の DQN（20261106115032_split）のテストを再生して（今の DQN はテストがまだ無い）、今の本番の報酬NN（v20b・種1・157列）と
     v20 の規則が食い違い、そのノッチを LLM が規則どおりに付ける（最近の世代 v18〜v20 で確かめる・行が少なければ全世代）状態を選ぶ
     02: 帯（続ける・見込み）の局面（先行が近い発車〜帯。11/08 に test19〜21 の区間1・test33 の区間0 で低く付けていた）
     03: 駅出発直後・低速からの再加速・標準運転曲線の加速区間（差0.1以上で拾う）
     05: そのほかの局面

出力: 評価用csv_Yamagata_v20c/（評価ランナーはファイル名の順に処理する。重要な順）と 参考/（表・状態の一覧）

    cd /home/haru1/apex-train
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20c_ymulti.py --plan              # 表と件数だけ（候補は coverage_ymulti/candidates_v20c.pkl に控える）
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20c_ymulti.py --reuse-candidates  # 書き出す
    uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v20c --out-dir 評価済ログ_Yamagata_v20c --dry-run
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""              # GPU は使わない（学習中の DQN の学習器と取り合わない。10/29）
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import io
import re
import csv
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
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
import generate_eval_csv_v17_ymulti as G17
import generate_eval_csv_v17b_ymulti as G17B
import generate_eval_csv_v20b_ymulti as G20B
from generate_eval_csv_visited_ymulti import farthest_points
from refresh_train_data_ymulti import SOURCES, state_key

OUT_DIR = "評価用csv_Yamagata_v20c"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261106115032_split")
DQN_N_CYCLES = 6
CAND_PATH = os.path.join("coverage_ymulti", "candidates_v20c.pkl")
C_, P_, B_ = COV.C_, COV.P_, COV.B_
NM = G20B.NM
NOTCH2 = G20B.NOTCH2
FILES = {"01": "01_古い世代の出発直後の力行.csv", "02": "02_帯と先行に近い局面.csv", "03": "03_出発直後の新しい状態.csv",
         "04": "04_古い世代のラベル.csv", "05": "05_そのほかの食い違い.csv"}
RECENT = ("v18", "v19", "v20")   # 今のプロンプトに近い世代（LLM が規則どおりかはこの世代のラベルで見る）
LLM_OK = G20B.LLM_OK             # 0.12
RECENT_MIN = 10                  # 最近の世代の行がこれ以上ある局面 × ノッチは、最近の世代で LLM が規則どおりかを決める
OLD_DEV = 0.15                   # 04: 古い世代の行が規則からこれ以上外れていれば評価し直す
OLD_DEV_LOW = 0.10               # 04: 低速からの再加速・出発直後の局面はこれ以上
DEP_DEV = 0.10                   # 01: 出発直後の力行のラベルが規則よりこれ以上低い
GAP_MIN = G20B.GAP_MIN           # 0.2
GAP_DEP = 0.10                   # 03: 出発直後の局面は 報酬NN と規則の差0.1以上で拾う（発車の力行を0.15ほど低く付けている）
TIE_RULE = G20B.TIE_RULE
SCARCE_ROWS = G20B.SCARCE_ROWS
LABEL_COLS = G20B.LABEL_COLS
DEP_CATS = ("出発直後・", "低速・再加速", "通常・標準曲線の加速区間")
BAND_CATS = ("見込み・帯（続ける）", "見込み・帯（見込み）")
SKIP_CATS = ("即0.0", "停車完了", "先行待ち", "停車中")
VARIANTS = ("発車力制10秒", "発車5秒待つ", "発車1秒惰行")     # 発車をためらう走り方（発車から60歩だけ状態を集める）
POLICIES = ("ルール貪欲v20", "標準運転") + VARIANTS
DENSE_STEPS = 30                 # 発車から30歩は毎歩、それ以外は2歩おきに状態を集める
GEN = dict(SOURCES)
_PREFIX = re.compile(r"^(\d\d__|P\d?__|R\d\d__)+")


def _f(r, k, default=0.0):
    return rf._f(r, k, default)


# =============================================================================
# A. 学習データのラベル（局面・ノッチ・世代ごと）
# =============================================================================
def gen_of(fname):
    m = re.match(r"snap__(.+?)__\d+rows\.csv$", fname)
    if m:
        return GEN.get(m.group(1), "?")
    return "旧世代の再利用" if fname == "reuse_old_solo.csv" else "?"


def _label_chunk(df):
    out = []
    for r in df.to_dict("records"):
        if _f(r, "is_dwelling") >= 0.5:
            continue
        try:
            cat, _cap = G20B.case_of(dict(r))
            v = float(RR.evaluate(dict(r)))
        except Exception:
            continue
        out.append((int(r["_i"]), cat, str(r.get("current_notch", ""))[:2], float(r["reward"]), v))
    return out


def label_table(workers):
    """学習データ（今の置き場）の走行中の行ごとの 局面・ノッチ・LLM・v20 の規則・世代。返り値 (学習データ, 表)"""
    fs = sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")))
    d = pd.concat([pd.read_csv(f, low_memory=False, encoding="utf-8-sig").assign(_f=os.path.basename(f)) for f in fs],
                  ignore_index=True)
    d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)].reset_index(drop=True)
    d["_i"] = np.arange(len(d))
    d["_gen"] = [gen_of(f) for f in d["_f"]]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [x for part in ex.map(_label_chunk, [d.iloc[i::workers * 2] for i in range(workers * 2)]) for x in part]
    a = pd.DataFrame(rows, columns=["_i", "局面", "ノッチ", "LLM", "規則"]).set_index("_i").sort_index()
    a["世代"] = d.loc[a.index, "_gen"].values
    a["モード"] = d.loc[a.index, "mode"].astype(str).values
    a["差"] = a["LLM"] - a["規則"]
    a["絶対差"] = a["差"].abs()
    return d, a


def agreement(a):
    """局面 × ノッチごとの |LLM − 規則|（全世代・最近の世代）と、新しい状態を選ぶときの「LLM がそのノッチを規則どおりに付けるか」。"""
    agg = dict(行=("絶対差", "size"), LLM=("LLM", "mean"), 規則=("規則", "mean"), 差=("絶対差", "mean"))
    by_all = a.groupby(["局面", "ノッチ"]).agg(**agg)
    by_rec = a[a["世代"].isin(RECENT)].groupby(["局面", "ノッチ"]).agg(**agg)
    ok = {}
    for k in set(by_all.index) | set(by_rec.index):
        if k in by_rec.index and by_rec.loc[k, "行"] >= RECENT_MIN:
            ok[k] = bool(by_rec.loc[k, "差"] <= LLM_OK)
        elif k in by_all.index and by_all.loc[k, "行"] >= G20B.LLM_MIN_ROWS:
            ok[k] = bool(by_all.loc[k, "差"] <= LLM_OK)
        else:
            ok[k] = True                       # 行が少ない局面は穴そのもの（入れる）
    for m in ("normal", "delay_recovery"):
        ok[(f"出発直後・{m}", "力行")] = True  # 最近の世代は規則どおり（遅延回復 0.98／0.98・通常運転 0.94／0.95。11/08）
    return by_all, by_rec, ok


def _vec(rows, cols):
    return np.vstack([rf.state_vector(dict(r), cols) for r in rows])


def pick_old(d, s, n, sc, cols, fno):
    """古い世代の行 s（a の一部）から n 行を、局面 × ノッチごとに √件数 × 外れの大きさで配って互いに離れた順に選ぶ。"""
    if s.empty or n <= 0:
        return []
    key = (s["局面"] + "・" + s["ノッチ"]).values
    cnt = pd.Series(key).value_counts()
    if len(s) <= n:
        idx = list(s.index)
    else:
        dev = s.groupby(key)["絶対差"].mean().reindex(cnt.index)
        w = np.sqrt(cnt.astype(float)) * dev
        q = np.minimum((w / w.sum() * n).round().astype(int).clip(lower=1), cnt).astype(int)
        idx = []
        for k, qq in q.items():
            sub = s.index[key == k]
            X = sc.transform(rf.build_state_matrix(d.loc[sub], cols)[0])
            sel = farthest_points(X, int(qq), s.loc[sub, "絶対差"].values)
            idx += [sub[j] for j in sel]
        if len(idx) < n:                       # 端数の分は外れの大きい順に足す
            rest = s.drop(index=idx).sort_values("絶対差", ascending=False)
            idx += list(rest.index[:n - len(idx)])
    out = []
    for i in idx:
        src = d.loc[i].to_dict()
        r = {k: v for k, v in src.items() if k not in LABEL_COLS and not str(k).startswith("_")}
        r["run_id"] = f"{fno}__" + _PREFIX.sub("", str(src.get("run_id", "")))
        r["cov_stratum"] = f"古い世代（{s.at[i, '世代']}）・{s.at[i, '局面']}・{s.at[i, 'ノッチ']}"
        r["_old_key"] = state_key(src)
        r["reeval_key"] = ""                   # 学習データの行に残っている前の評価し直しの鍵は書かない
        if s.at[i, "世代"] == "旧世代の再利用":
            # 旧世代の再利用分は reuse_old_solo_ymulti.py が reeval_key の列で「評価し直し済み」を見分ける（元のファイルの run_id・時刻・ノッチ・位置。
            # 作り直しの state_key と違い run_id の番号は外さない）
            r["reeval_key"] = (f"{src.get('run_id')}|{src.get('time')}|{src.get('current_notch')}|"
                               f"{float(src.get('position') or 0):.4f}")
        r["_rule"] = float(s.at[i, "規則"])
        r["_llm_old"] = float(s.at[i, "LLM"])
        r["_gen"] = s.at[i, "世代"]
        out.append(r)
    return out


def old_label_rows(d, a, by_rec, sc, cols, n01, n04):
    rok = {k: bool(r["行"] >= RECENT_MIN and r["差"] <= LLM_OK) for k, r in by_rec.iterrows()}
    old = a[~a["世代"].isin(RECENT + ("?",))]
    dep_pow = old["局面"].isin(["出発直後・normal", "出発直後・delay_recovery"]) & (old["ノッチ"] == "力行")
    s01 = old[dep_pow & ((old["規則"] - old["LLM"]) >= DEP_DEV)]
    low = old["局面"].str.startswith(("低速・再加速", "出発直後・"))
    thr = np.where(low, OLD_DEV_LOW, OLD_DEV)
    cell_ok = np.array([rok.get((c, n), False) for c, n in zip(old["局面"], old["ノッチ"])], dtype=bool)
    s04 = old[~dep_pow & cell_ok & (old["絶対差"].values >= thr) & ~old["局面"].str.startswith(SKIP_CATS)]
    return pick_old(d, s01, n01, sc, cols, "01"), pick_old(d, s04, n04, sc, cols, "04"), s01, s04


# =============================================================================
# B〜D. 新しい状態の候補（シナリオ × 走らせ方・前の DQN の再生）
# =============================================================================
def scenarios():
    with contextlib.redirect_stdout(io.StringIO()):
        import apex_ymulti as AX
    sc = {f"test{ci}": dict(tc["kw"]) for ci, tc in enumerate(AX.TEST_CASES)}
    extra = {}
    for coast in (65, 50):                       # 先行が近い（出発間隔60〜90秒）× 突発的な遅延（白兎, 蚕桑）× 後続
        for hw in (60.0, 75.0, 90.0):
            for s1, s2 in ((0, 0), (15, 15), (30, 0), (0, 30)):
                for bwd in (None, 0.0):
                    kw = {"f_train_csv": CFG.f_train_csv(coast, 30, 30), "headway": hw,
                          "forward_dwell": {1: 30.0 + s1, 2: 30.0 + s2}}
                    if bwd is not None:
                        kw["backward_delay"] = bwd
                    extra[f"近v{coast}_hw{int(hw)}_遅{s1}_{s2}_{'後0' if bwd is not None else '後なし'}"] = kw
    for v1, v2 in ((45, 35), (50, 40), (55, 45)):  # 先行の団子
        for hw in (75.0, 100.0):
            for dw in (30.0, 45.0, 60.0):
                extra[f"団子{v1}to{v2}_hw{int(hw)}_d{int(dw)}"] = {"f_train_csv": CFG.f_train_slow_csv(v1, v2), "headway": hw,
                                                                "backward_delay": 0.0, "forward_dwell": {1: dw, 2: dw}}
    for dl in (15.0, 30.0):                      # 自列車も遅れている
        extra[f"近v65_hw90_自遅{int(dl)}"] = {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 90.0, "delay": dl}
    miss = [k for k, v in extra.items() if not os.path.exists(v["f_train_csv"])]
    if miss:
        print(f"先行の走行表が無いシナリオを除く: {len(miss)}（例 {miss[:3]}）")
    return sc, {k: v for k, v in extra.items() if k not in miss}


def build_jobs(sc, extra, dqn_run, cycles):
    jobs = [("pol", name, pol, kw) for name, kw in sc.items() for pol in POLICIES]
    jobs += [("pol", name, pol, kw) for name, kw in extra.items() for pol in ("ルール貪欲v20", "標準運転", "発車力制10秒", "発車5秒待つ")]
    run = os.path.basename(os.path.normpath(dqn_run))
    for cyc in cycles:
        for p in sorted(glob.glob(os.path.join(dqn_run, f"{cyc}_*_meta.json")),
                        key=lambda q: int(re.search(r"_(\d+)_meta", q).group(1))):
            meta = json.load(open(p, encoding="utf-8"))
            jobs.append(("dqn", run, int(cyc), int(meta["case"])))
    return jobs


def job_tag(job):
    return f"{job[1]}__c{job[2]}__ci{job[3]}" if job[0] == "dqn" else f"{job[1]}__{job[2]}"


def action(pol, env, st, since):
    if pol == "標準運転":
        return SP.follow_action(env, st)
    if pol == "発車力制10秒" and since < 10:
        return P_ if since % 2 == 0 else B_
    if pol == "発車5秒待つ" and since < 5:
        return B_
    if pol == "発車1秒惰行" and since < 1:
        return C_
    return CK.rule_greedy(env, st)


def walk(env, job, on_state, max_steps=6000):
    """job を走らせ、走行中の各歩の手前で on_state(k, 発車からの歩) を呼ぶ（on_state は状態を変えない）。"""
    if job[0] == "dqn":
        _, run, cyc, ci = job
        meta = json.load(open(os.path.join("data_ymulti", run, f"{cyc}_{ci}_meta.json"), encoding="utf-8"))
        log = pd.read_csv(os.path.join("data_ymulti", run, f"{cyc}_{ci}.csv"), low_memory=False, usecols=["current_notch"])
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset(**meta["kw"])
        since = -1
        for k, nt in enumerate(log["current_notch"]):
            if env.is_dwelling:
                since = -1
            else:
                since += 1
                on_state(k, since)
            _o, _r, done = env.step(V8.safe(env, COV.NOTCH[nt]))
            if done:
                break
        return
    _, _name, pol, kw = job
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(**dict(kw))
    st, since = {"braking": False}, -1
    for k in range(max_steps):
        if env.is_dwelling:
            a = CK.rule_greedy(env, {"braking": False})
            st, since = {"braking": False}, -1
        else:
            since += 1
            on_state(k, since)
            a = action(pol, env, st, since)
        a = V8.safe(env, a)
        _o, _r, done = env.step(a)
        if done:
            break


def _want(job, k, since):
    """この歩の状態を集めるか（発車から DENSE_STEPS 歩は毎歩・ほかは2歩おき。ためらう走り方は発車から60歩だけ）。"""
    dense = since < DENSE_STEPS
    if job[0] == "pol" and job[2] in VARIANTS and since >= 60:
        return False
    return dense or k % 2 == 0


def _collect_chunk(items):
    env = G17B._make_env("rough")
    cands = []
    for ji, job in items:
        src = "DQN" if job[0] == "dqn" else ("ためらい" if job[2] in VARIANTS else "決まった方策")
        states = []

        def on_state(k, since, env=env, states=states, job=job):
            if _want(job, k, since):
                states.append((k, float(env.position), since, G20B.probe(env)))
        try:
            walk(env, job, on_state)
        except Exception as e:              # 1本の走行の失敗で全体を止めない
            print(f"  走行の失敗 {job_tag(job)}: {e}", flush=True)
            continue
        raws = [t[1] for _k, _p, _s, tr in states for t in tr]
        if not raws:
            continue
        nn, Xs = G17B.nn_batch(raws)
        i = 0
        for k, pos, since, tr in states:
            n = len(tr)
            v_nn, v_ru = np.array(nn[i:i + n]), np.array([t[2] for t in tr])
            xs = Xs[i:i + n]
            i += n
            if n < 2:
                continue                     # 1ノッチしか許されない状態（強制制動など）は比べられない
            j0 = next((j for j, t in enumerate(tr) if t[0] == C_), 0)
            srt = np.sort(v_ru)
            flip = (srt[-1] - srt[-2]) >= TIE_RULE and int(np.argmax(v_nn)) != int(np.argmax(v_ru))
            cands.append(dict(ji=ji, k=k, pos=pos, since=since, src=src, cat=tr[j0][3], sec=int(_f(tr[j0][1], "section")),
                              gap=float(np.max(np.abs(v_nn - v_ru))), flip=bool(flip), x=xs[j0].astype(np.float32),
                              vals={NM[t[0]]: (round(float(a), 3), round(float(b), 3)) for t, a, b in zip(tr, v_nn, v_ru)}))
    return cands


def fillable(cat, vals, flip, ok, gap_min):
    """データを足せば直る食い違いか（generate_eval_csv_v20b_ymulti.fillable と同じ考え方・差のしきい値を渡せる）。"""
    okn = {n: ok.get((cat, NOTCH2[n]), True) for n in vals}
    if any(abs(a - b) >= gap_min and okn[n] for n, (a, b) in vals.items()):
        return True
    if flip:
        nn_best = max(vals, key=lambda n: vals[n][0])
        ru_best = max(vals, key=lambda n: vals[n][1])
        return okn[nn_best] and okn[ru_best]
    return False


def select_part(cd, Xs, d_train, mask, n_states, train_rows, even=False):
    """mask の候補から n_states 状態を、局面ごとに √件数 ×（0.5＋その局面の直る割合）×（学習データが少なければ1.5倍）で配って選ぶ
    （even なら局面ごとに等しく配る）。"""
    pool = np.where(mask)[0]
    if not len(pool) or n_states <= 0:
        return [], pd.DataFrame()
    strata = cd["cat"].values[pool]
    counts = pd.Series(strata).value_counts()
    tot = cd.groupby("cat").size()
    rate = (counts / tot.reindex(counts.index)).fillna(0.0)
    scarce = (train_rows.reindex(counts.index).fillna(0) < SCARCE_ROWS).astype(float)
    w = pd.Series(1.0, index=counts.index) if even else np.sqrt(counts.astype(float)) * (0.5 + rate) * (1.0 + 0.5 * scarce)
    q = np.minimum((w / w.sum() * n_states).round().astype(int).clip(lower=1), counts).astype(int)
    picks = []
    for s, qq in q.items():
        sub = pool[strata == s]
        seed = (cd["gap"].values[sub] + 0.3 * cd["flip"].values[sub] + 0.3 * (cd["src"].values[sub] == "DQN")
                + 0.2 * (cd["src"].values[sub] == "ためらい") + 0.2 * np.minimum(d_train[sub], 3.0))
        sel = farthest_points(Xs[sub], int(qq), seed)
        picks += [(int(sub[j]), s) for j in sel]
    alloc = pd.DataFrame({"候補": counts, "選ぶ": q, "学習の行": train_rows.reindex(counts.index).fillna(0).astype(int)})
    return picks, alloc.sort_values("選ぶ", ascending=False)


def _variants_chunk(items):
    env = G17B._make_env("rough")
    out = []
    for ji, job, ks in items:
        def on_state(k, since, ks=ks, ji=ji):
            if k in ks:
                out.append((ji, k, G20B.probe(env), float(env.position)))
        walk(env, job, on_state)
    return out


def rows_from(job, k, trial, stratum, fno):
    rows = []
    for b, raw, v_rule, _cat, _cap in trial:
        r = dict(raw)
        r["run_id"] = f"v20c_{fno}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = stratum
        r["_rule"] = v_rule
        rows.append(r)
    return rows


# =============================================================================
# 書き出し
# =============================================================================
def write_rows(out_dir, fname, rows):
    """V8.write_rows と同じ列で書く。ただし時刻は元の値をそのまま（repr）書き、欠けた値（NaN）は空欄にする
    （作り直しは run_id・時刻・ノッチ・位置〔小数4桁〕で同じ状態を見分けるので、時刻を丸めると古いラベルと置き換わらない）。"""
    os.makedirs(os.path.join(out_dir, "参考"), exist_ok=True)
    cols = list(rf.RAW_COLS) + ["cov_stratum", "reeval_key"]      # reeval_key は旧世代の再利用分の行だけ（評価ランナーはそのまま出力に写す）
    with open(os.path.join(out_dir, fname), "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            o = {}
            for c in cols:
                v = r.get(c, "")
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    v = ""
                elif isinstance(v, (float, np.floating)):
                    v = repr(float(v)) if c == "time" else f"{float(v):.4f}"
                o[c] = v
            for c in rf.LLM_OUTPUT_COLS:
                o[c] = ""
            wr.writerow(o)


def check_keys(out_dir, fname, rows):
    """書いた行を読み直し、作り直しの鍵（番号を外した run_id・時刻・ノッチ・位置）が元の行と一致するか。"""
    w = pd.read_csv(os.path.join(out_dir, fname), low_memory=False, encoding="utf-8-sig")
    got = [state_key(r) for r in w.to_dict("records")]
    bad = sum(1 for g, r in zip(got, rows) if g != r["_old_key"])
    print(f"   作り直しの鍵の一致: {len(rows) - bad}/{len(rows)}" + ("" if not bad else "  ← 一致しない行は古いラベルと置き換わりません"))
    reuse = [(str(k), r["reeval_key"]) for k, r in zip(w.get("reeval_key", pd.Series([""] * len(w))), rows)
             if r.get("_gen") == "旧世代の再利用"]
    if reuse:
        # reuse_old_solo_ymulti.py が元のファイルから作る鍵（run_id・時刻・ノッチ・位置〔小数4桁〕）と同じか
        from reuse_old_solo_ymulti import OLD_DIRS_DEFAULT
        old = []
        for p in [q for dd in OLD_DIRS_DEFAULT for q in sorted(glob.glob(os.path.join(dd, "*.csv"))) if "failed" not in os.path.basename(q)]:
            o = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
            if "position" not in o or "time" not in o:
                continue
            old.append(o.get("run_id", pd.Series([""] * len(o), index=o.index)).astype(str) + "|" + o["time"].astype(str) + "|"
                       + o["current_notch"].astype(str) + "|" + o["position"].astype(float).map(lambda x: f"{x:.4f}"))
        known = set(pd.concat(old).values) if old else set()
        bad2 = sum(1 for k, e in reuse if k != e or e not in known)
        print(f"   旧世代の再利用分の reeval_key（元のファイルの鍵と一致）: {len(reuse) - bad2}/{len(reuse)}")
        bad += bad2
    return bad


def old_reference(rows):
    if not rows:
        return pd.DataFrame()
    nn, _x = G17B.nn_batch([{k: v for k, v in r.items() if not str(k).startswith("_")} for r in rows])
    return pd.DataFrame([{"run_id": r["run_id"], "区分": r["cov_stratum"], "世代": r["_gen"], "ノッチ": r.get("current_notch"),
                          "古いLLM": round(r["_llm_old"], 3), "v20のルール報酬": round(r["_rule"], 3), "報酬NN": round(float(v), 3),
                          "フェーズ": str(r.get("phase", ""))[:8], "速度": round(_f(r, "current_speed"), 2),
                          "継続": r.get("holding_time"), "駅まで[m]": round(_f(r, "dist_to_next_station"), 0)}
                         for r, v in zip(rows, nn)])


def main():
    ap = argparse.ArgumentParser(description="報酬NN の穴を埋める評価用CSV その2（v20 のまま。学習中の DQN に触れない）")
    ap.add_argument("--n01", type=int, default=400, help="01 古い世代の出発直後の力行の行の上限")
    ap.add_argument("--n04", type=int, default=600, help="04 古い世代のそのほかのラベルの行数")
    ap.add_argument("--states02", type=int, default=150, help="02 帯と先行に近い局面の状態の数（1状態あたり3行まで）")
    ap.add_argument("--states03", type=int, default=100, help="03 出発直後の新しい状態の数（4つの局面に等しく配る）")
    ap.add_argument("--states05", type=int, default=170, help="05 そのほかの食い違いの状態の数")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=None)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 300)

    print("[1] 学習データのラベルを局面 × ノッチ × 世代ごとに測ります", flush=True)
    d, lab = label_table(a.workers)
    by_all, by_rec, ok = agreement(lab)
    train_rows = lab.groupby("局面").size()
    cols = list(G17B.nn_predictor().state_cols)
    Xt = rf.build_state_matrix(d, cols)[0]

    # ---- 候補（新しい状態） ----
    saved = joblib.load(CAND_PATH) if a.reuse_candidates and os.path.exists(CAND_PATH) else None
    if isinstance(saved, dict) and "jobs" in saved:
        jobs, cands, cycles = saved["jobs"], saved["cands"], saved.get("cycles")
        print(f"前回集めた候補を使います: {len(cands):,} 状態（{saved.get('made', '')}・DQN のサイクル {cycles}）")
    else:
        sc_, extra = scenarios()
        cycles = a.dqn_cycles or G20B.latest_cycles(a.dqn_run, DQN_N_CYCLES)
        jobs, cands = build_jobs(sc_, extra, a.dqn_run, cycles), []
        print(f"[2] テストケース {len(sc_)}・先行が近いシナリオ {len(extra)} × 走らせ方 {sum(j[0] == 'pol' for j in jobs)} 本・"
              f"DQN の再生 {sum(j[0] == 'dqn' for j in jobs)} 本（{os.path.basename(a.dqn_run)} のサイクル {cycles}）/ 並列 {a.workers}", flush=True)
        n, parts = 0, a.workers * 6
        for part in G17B._pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 8 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態  {time.time() - t0:.0f} 秒", flush=True)
        os.makedirs(os.path.dirname(CAND_PATH), exist_ok=True)
        joblib.dump({"jobs": jobs, "cands": cands, "cycles": cycles, "made": time.strftime("%Y-%m-%d %H:%M")}, CAND_PATH)
    cd = pd.DataFrame(cands)
    X0 = np.vstack(cd["x"].values)
    _u, first = np.unique(np.round(X0, 5), axis=0, return_index=True)
    keep = np.sort(first)
    cd, X0 = cd.iloc[keep].reset_index(drop=True), X0[keep]
    sc = StandardScaler().fit(np.vstack([Xt, X0]))
    Xs = sc.transform(X0)
    d_train = NearestNeighbors(n_neighbors=1).fit(sc.transform(Xt)).kneighbors(Xs)[0][:, 0]
    is_dep = cd["cat"].str.startswith(DEP_CATS).values
    is_band = cd["cat"].str.startswith(BAND_CATS).values
    skip = cd["cat"].str.startswith(SKIP_CATS).values
    fill = np.array([fillable(c, v, f, ok, GAP_MIN) for c, v, f in zip(cd["cat"], cd["vals"], cd["flip"])], dtype=bool)
    fill_dep = np.array([fillable(c, v, f, ok, GAP_DEP) for c, v, f in zip(cd["cat"], cd["vals"], cd["flip"])], dtype=bool)
    tab = cd.assign(直る=fill, 直る_差0_1=fill_dep).groupby("cat").agg(
        状態=("gap", "size"), DQN=("src", lambda s: int((s == "DQN").sum())), ためらい=("src", lambda s: int((s == "ためらい").sum())),
        差の平均=("gap", "mean"), 最良が違う=("flip", "sum"), データで直る=("直る", "sum"), 差0_1で直る=("直る_差0_1", "sum"))
    tab["学習の行"] = train_rows.reindex(tab.index).fillna(0).astype(int)
    print(f"\n[3] 新しい状態の候補 {len(cd):,}（重複を除いた数）。局面ごとの 報酬NN と規則の食い違い")
    print(tab.sort_values("データで直る", ascending=False).round(3).to_string())
    n_fill = pd.Series(cd["cat"].values[fill]).value_counts()
    m05 = fill & ~is_dep & ~is_band & ~skip & cd["cat"].map(lambda c: n_fill.get(c, 0) >= 3).values
    p02, al02 = select_part(cd, Xs, d_train, fill & is_band, a.states02, train_rows)
    # 03 は4つの局面（出発直後の通常運転・遅延回復・低速からの再加速・標準運転曲線の加速区間）に等しく配る（件数で配ると
    # 加速区間とちんたらに寄り、11/08 に穴だった駅出発直後の力行〔報酬NN 0.78〜0.84・規則 0.95〜1.00〕の状態が少なくなる）
    p03, al03 = select_part(cd, Xs, d_train, fill_dep & is_dep, a.states03, train_rows, even=True)
    p05, al05 = select_part(cd, Xs, d_train, m05, a.states05, train_rows)
    for fno, al in (("02", al02), ("03", al03), ("05", al05)):
        print(f"\n[{FILES[fno]}] {int(al['選ぶ'].sum()) if len(al) else 0} 状態")
        print(al.to_string() if len(al) else "（候補なし）")

    # ---- 古い世代のラベル ----
    r01, r04, s01, s04 = old_label_rows(d, lab, by_rec, sc, cols, a.n01, a.n04)
    print(f"\n[A] 古い世代の出発直後の力行（規則より{DEP_DEV}以上低い）: 候補 {len(s01):,} 行 → {len(r01)} 行")
    print(s01.groupby(["世代"]).size().to_string())
    print(f"[A] 古い世代のそのほかのラベル（最近の世代は規則どおりの局面で {OLD_DEV}〔低速・出発直後 {OLD_DEV_LOW}〕以上外れる）: 候補 {len(s04):,} 行 → {len(r04)} 行")
    t04 = s04.groupby(["局面", "ノッチ"]).agg(行=("絶対差", "size"), 古いLLM=("LLM", "mean"), 規則=("規則", "mean"))
    print(t04.sort_values("行", ascending=False).round(3).head(30).to_string())
    est = len(r01) + len(r04) + 3 * (len(p02) + len(p03) + len(p05))
    print(f"\n見込みの行数（新しい状態は1状態3行まで・禁止されたノッチの分だけ減る）: 約 {est:,} 行")
    if a.plan:
        print(f"（{time.time() - t0:.0f} 秒）")
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    tab.to_csv(os.path.join(a.out_dir, "参考", "局面ごとの食い違い.csv"), encoding="utf-8-sig")
    by_all.join(by_rec, rsuffix="_最近の世代").round(3).to_csv(os.path.join(a.out_dir, "参考", "局面とノッチごとのLLMと規則（学習データ）.csv"),
                                                          encoding="utf-8-sig")
    pd.concat([al02.assign(ファイル="02"), al03.assign(ファイル="03"), al05.assign(ファイル="05")]).to_csv(
        os.path.join(a.out_dir, "参考", "区分の表.csv"), encoding="utf-8-sig")
    pd.DataFrame([{"no": i, "job": job_tag(j)} for i, j in enumerate(jobs)]).to_csv(
        os.path.join(a.out_dir, "参考", "ジョブの一覧.csv"), index=False, encoding="utf-8-sig")

    # 新しい状態を作り直す（選んだ状態の位置が候補と同じかを確かめる）
    wantk = defaultdict(dict)
    for fno, picks in (("02", p02), ("03", p03), ("05", p05)):
        for i, s in picks:
            wantk[int(cd.at[i, "ji"])][int(cd.at[i, "k"])] = (i, s, fno)
    items = [(ji, jobs[ji], set(ks)) for ji, ks in sorted(wantk.items())]
    got = {}
    for part in G17B._pool_map(_variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
        for ji, k, trial, pos in part:
            got[(ji, k)] = (trial, pos)
    states = defaultdict(list)
    miss = moved = 0
    for ji, ks in wantk.items():
        for k, (i, s, fno) in ks.items():
            trial, pos = got.get((ji, k), (None, None))
            if not trial:
                miss += 1
                continue
            if abs(pos - float(cd.at[i, "pos"])) > 1e-6:
                moved += 1
                continue
            rs = rows_from(jobs[ji], k, trial, s, fno)
            rep = next((r for r in rs if r["run_id"].endswith("__C")), rs[0])
            states[fno].append((rep, rs))
    if miss or moved:
        print(f"作り直せなかった状態 {miss}・位置が食い違った状態 {moved}（どちらも書かない）")

    total = 0
    for fno in ("01", "02", "03", "04", "05"):
        if fno in ("01", "04"):
            rows = r01 if fno == "01" else r04
            if not rows:
                continue
            write_rows(a.out_dir, FILES[fno], rows)
            print(f"[{FILES[fno]}] {len(rows):,} 行", flush=True)
            check_keys(a.out_dir, FILES[fno], rows)
            old_reference(rows).to_csv(os.path.join(a.out_dir, "参考", f"行の一覧_{FILES[fno]}"), index=False, encoding="utf-8-sig")
        else:
            st = G17.order_states(states[fno]) if len(states[fno]) > 2 else states[fno]
            rows = [r for _s0, rs in st for r in rs]
            print(f"[{FILES[fno]}] {len(st)} 状態・{len(rows):,} 行", flush=True)
            if not rows:
                continue
            write_rows(a.out_dir, FILES[fno], rows)
            G20B.reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FILES[fno]}"), index=False, encoding="utf-8-sig")
        total += len(rows)
    print(f"合計 {total:,} 行 → {a.out_dir}/（{time.time() - t0:.0f} 秒）")


if __name__ == "__main__":
    main()
