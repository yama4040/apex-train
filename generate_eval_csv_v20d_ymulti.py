# -*- coding: utf-8 -*-
"""
報酬NN の穴を埋める評価用CSV その3（2026-11-09 夜・利用者の依頼・設計メモ §10.90）。**プロンプト・規則は v20 のまま**。

利用者の依頼（11/09）: 「現時点、報酬NNがLLMの評価値を模倣できていない状況はあるか調査してください。もしある場合は、それを埋めるように
LLM評価用のデータを作成し、評価を開始してください。各テストケースで判明した穴などを改善できるようにしてください。」
**学習中の DQN（20261109233131_split）のワーカーが1000サイクルごとに本体のモジュールと報酬NN を読み直すので、山形のモジュールは読むだけ**（GPU も使わない）。
部品は generate_eval_csv_v20c_ymulti.py のものを使う（局面の判定・LLM が規則どおりかの表・候補の集め方・選び方・書き出し）。

今の本番の報酬NN（v20c 種2・157列）を、テストケース42本の状態で 許される3ノッチを1歩ずつ試して v20 の規則と比べ、
そのノッチを LLM が規則どおりに付ける（最近の世代 v18〜v20 で確かめる・行が少なければ全世代で |LLM − 規則| 0.12 以下）のに
報酬NN が外れる状態（差0.2以上か最も高いノッチが違う）を「データで埋まる穴」として選ぶ。状態は
  テストケース42本 × 走らせ方（規則の1歩貪欲・標準運転・発車をためらう3通り・速すぎ往復・速すぎ惰行）、先行が近いシナリオ、
  前の DQN（20261108212916_split・区間途中の制動を繰り返した学習）の最後の8サイクルのテストの再生
から集める。「速すぎ往復」は v_std+6km/h まで力行して v_std+2km/h まで惰行し、また力行する（直前が惰行の力行を報酬NN が 0.28〔LLM 0.06〕と
高く付ける局面）・「速すぎ惰行」は v_std+8km/h まで力行してから惰行で駅まで。

  01: テストケースごとの穴（テストケースごとに穴のある状態から最大 --per-case 状態。DQN が通った状態・差の大きい状態から互いに離れた順）
  02: 局面ごとの穴（01 で選ばなかった穴を、局面ごとに √件数 ×（0.5＋直る割合）で配る。11/09 に学習データのテストの行で外れていた局面
      〔帯（見込み・続ける）・観測した遅延・這う・速すぎ・v_std 付近・低速の再加速〕は1.5倍）
  03: 古い世代（v2〜v17・旧世代の再利用分）のラベルで、最近の世代は規則どおりの局面 × ノッチなのに0.15以上外れている行の評価し直し
      （v20c の 04 に入れなかった残り。元の run_id・時刻・ノッチ・位置のまま書き、作り直しで古いラベルと置き換わる）

出力: 評価用csv_Yamagata_v20d/（評価ランナーはファイル名の順に処理する）と 参考/（テストケースごとの穴・局面ごとの表・状態の一覧）

    cd /home/haru1/apex-train
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20d_ymulti.py --plan              # 表と件数だけ（候補は coverage_ymulti/candidates_v20d.pkl に控える）
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20d_ymulti.py --reuse-candidates  # 書き出す
    uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v20d --out-dir 評価済ログ_Yamagata_v20d --dry-run
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""              # GPU は使わない（学習中の DQN の学習器と取り合わない）
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import re
import time
import argparse
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

import reward_features_ymulti as rf
import standard_policy_ymulti as SP
import check_reward_sanity_ymulti as CK
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v17_ymulti as G17
import generate_eval_csv_v17b_ymulti as G17B
import generate_eval_csv_v20b_ymulti as G20B
import generate_eval_csv_v20c_ymulti as G20C
from generate_eval_csv_visited_ymulti import farthest_points

OUT_DIR = "評価用csv_Yamagata_v20d"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261108212916_split")
DQN_CYCLES_DEFAULT = (20000, 21500, 23000, 24000, 25000, 25500, 26000, 26600)
CAND_PATH = os.path.join("coverage_ymulti", "candidates_v20d.pkl")
C_, P_, B_ = COV.C_, COV.P_, COV.B_
NM = G20B.NM
FILES = {"01": "01_テストケースごとの穴.csv", "02": "02_局面ごとの穴.csv", "03": "03_古い世代のラベル.csv"}
OVER_POLS = ("速すぎ往復", "速すぎ惰行")
POLICIES = G20C.POLICIES + OVER_POLS
SKIP_CATS = G20C.SKIP_CATS
# 11/09 に学習データを学習のときと同じ分け方で分けて、テストの行で外れていた局面（LLM は規則どおり・分析_20261109_報酬NNの穴/fit.log）
WEAK_CATS = ("見込み・帯（続ける）", "見込み・帯（見込み）", "見込み・観測", "這う（v11）", "通常・速すぎ", "通常・v_std付近",
             "低速・再加速")
OVER_HI, OVER_LO, OVER_COAST = 6.0, 2.0, 8.0         # 速すぎ往復は v_std+6 まで力行・+2 まで惰行、速すぎ惰行は +8 まで力行してから惰行


# =============================================================================
# 走らせ方（v20c の走らせ方に「速すぎ」の2つを足す）
# =============================================================================
_v20c_action = G20C.action


def action(pol, env, st, since):
    if pol not in OVER_POLS:
        return _v20c_action(pol, env, st, since)
    # 駅まで300m を切った・駅の制動曲線に乗った・制動を始めたあとは規則の1歩貪欲（駅に止まる）
    if st.get("braking") or SP.brake_needed(env) or (env.arrival_station["position"] - env.position) < 0.3:
        return CK.rule_greedy(env, st)
    v_std = env.v_std_table.v_std(env.section, env.position)
    v = env.speed
    try:
        lim = float((getattr(env, "last_raw_state", None) or {}).get("signal_speed") or 70.0)
    except (TypeError, ValueError):
        lim = 70.0
    if pol == "速すぎ惰行":           # v_std+8（信号の速度−2 まで）まで力行してから、駅まで惰行
        if not st.get("over_coast") and v < min(v_std + OVER_COAST, lim - 2.0):
            return P_
        st["over_coast"] = True
        return C_
    # 速すぎ往復: 力行の途中は v_std+6（信号の速度−1 まで）まで、惰行の途中は v_std+2 まで
    leg = st.get("over_leg", P_)
    if leg == P_ and v >= min(v_std + OVER_HI, lim - 1.0):
        leg = C_
    elif leg == C_ and v <= v_std + OVER_LO:
        leg = P_
    st["over_leg"] = leg
    return leg


G20C.action = action                  # walk（G20C の中）がこの走らせ方を使う（ワーカーは fork で引き継ぐ）


def build_jobs(sc, extra, dqn_run, cycles):
    jobs = [("pol", name, pol, kw) for name, kw in sc.items() for pol in POLICIES]
    jobs += [("pol", name, pol, kw) for name, kw in extra.items() for pol in ("ルール貪欲v20", "標準運転", "発車力制10秒", "速すぎ往復")]
    jobs += [j for j in G20C.build_jobs({}, {}, dqn_run, cycles) if j[0] == "dqn"]
    return jobs


def case_no(job):
    """テストケースの番号（テストケースでなければ -1）"""
    if job[0] == "dqn":
        return int(job[3])
    m = re.match(r"test(\d+)$", str(job[1]))
    return int(m.group(1)) if m else -1


def rows_from(job, k, trial, stratum, fno):
    rows = []
    for b, raw, v_rule, _cat, _cap in trial:
        r = dict(raw)
        r["run_id"] = f"v20d_{fno}__{G20C.job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = stratum
        r["_rule"] = v_rule
        rows.append(r)
    return rows


def _alloc(counts, q):
    """q 個を局面に √件数で配る（最大剰余法・件数を超えない）。"""
    cnt = counts.values.astype(int)
    w = np.sqrt(cnt.astype(float))
    raw = w / w.sum() * q
    base = np.minimum(np.floor(raw).astype(int), cnt)
    rest = q - int(base.sum())
    order = np.argsort(-(raw - np.floor(raw)))
    while rest > 0 and (base < cnt).any():
        for j in order:
            if rest <= 0:
                break
            if base[j] < cnt[j]:
                base[j] += 1
                rest -= 1
    return pd.Series(base, index=counts.index)


def select_per_case(cd, Xs, d_train, mask, per_case):
    """テストケースごとに、穴のある状態から最大 per_case 状態を選ぶ。そのテストケースの穴の局面に √件数で配り、
    局面の中は DQN が通った状態・差の大きい状態から互いに離れた順に選ぶ。"""
    picks, rec = [], []
    for ci in sorted(set(cd["case"].values[mask]) - {-1}):
        sub = np.where(mask & (cd["case"].values == ci))[0]
        if not len(sub):
            continue
        q = min(per_case, len(sub))
        cats_all = cd["cat"].values[sub]
        alloc = _alloc(pd.Series(cats_all).value_counts(), q)
        chosen = []
        for c, qq in alloc.items():
            if qq <= 0:
                continue
            ss = sub[cats_all == c]
            seed = (cd["gap"].values[ss] + 0.3 * cd["flip"].values[ss] + 0.4 * (cd["src"].values[ss] == "DQN")
                    + 0.1 * np.minimum(d_train[ss], 3.0))
            sel = farthest_points(Xs[ss], int(qq), seed)
            chosen += [int(ss[j]) for j in sel]
        cats = pd.Series(cd["cat"].values[chosen]).value_counts()
        picks += [(i, f"test{ci}・{cd['cat'].values[i]}") for i in chosen]
        rec.append({"テストケース": ci, "穴のある状態": len(sub), "DQN が通った": int((cd["src"].values[sub] == "DQN").sum()),
                    "選ぶ": len(chosen), "選んだ局面": "・".join(f"{k}({v})" for k, v in cats.items())})
    return picks, pd.DataFrame(rec)


def main():
    ap = argparse.ArgumentParser(description="報酬NN の穴を埋める評価用CSV その3（v20 のまま。学習中の DQN に触れない）")
    ap.add_argument("--per-case", type=int, default=6, help="01 テストケースごとの状態の上限（1状態あたり3行まで）")
    ap.add_argument("--states02", type=int, default=200, help="02 局面ごとの穴の状態の数")
    ap.add_argument("--n03", type=int, default=400, help="03 古い世代のラベルの評価し直しの行数")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=list(DQN_CYCLES_DEFAULT))
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 400)

    print("[1] 学習データのラベルを局面 × ノッチ × 世代ごとに測ります", flush=True)
    d, lab = G20C.label_table(a.workers)
    by_all, by_rec, ok = G20C.agreement(lab)
    train_rows = lab.groupby("局面").size()
    cols = list(G17B.nn_predictor().state_cols)
    Xt = rf.build_state_matrix(d, cols)[0]

    saved = joblib.load(CAND_PATH) if a.reuse_candidates and os.path.exists(CAND_PATH) else None
    if isinstance(saved, dict) and "jobs" in saved:
        jobs, cands, cycles = saved["jobs"], saved["cands"], saved.get("cycles")
        print(f"前回集めた候補を使います: {len(cands):,} 状態（{saved.get('made', '')}・DQN のサイクル {cycles}）")
    else:
        sc_, extra = G20C.scenarios()
        cycles = a.dqn_cycles
        jobs, cands = build_jobs(sc_, extra, a.dqn_run, cycles), []
        print(f"[2] テストケース {len(sc_)}・先行が近いシナリオ {len(extra)} × 走らせ方 {sum(j[0] == 'pol' for j in jobs)} 本・"
              f"DQN の再生 {sum(j[0] == 'dqn' for j in jobs)} 本（{os.path.basename(a.dqn_run)} のサイクル {cycles}）/ 並列 {a.workers}", flush=True)
        n, parts = 0, a.workers * 6
        for part in G17B._pool_map(G20C._collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 8 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態  {time.time() - t0:.0f} 秒", flush=True)
        os.makedirs(os.path.dirname(CAND_PATH), exist_ok=True)
        joblib.dump({"jobs": jobs, "cands": cands, "cycles": cycles, "made": time.strftime("%Y-%m-%d %H:%M")}, CAND_PATH)
    cd = pd.DataFrame(cands)
    cd["case"] = [case_no(jobs[j]) for j in cd["ji"]]
    cd["pol"] = [jobs[j][2] if jobs[j][0] == "pol" else "DQN" for j in cd["ji"]]
    X0 = np.vstack(cd["x"].values)
    _u, first = np.unique(np.round(X0, 5), axis=0, return_index=True)
    keep = np.sort(first)
    cd, X0 = cd.iloc[keep].reset_index(drop=True), X0[keep]
    sc = StandardScaler().fit(np.vstack([Xt, X0]))
    Xs = sc.transform(X0)
    d_train = NearestNeighbors(n_neighbors=1).fit(sc.transform(Xt)).kneighbors(Xs)[0][:, 0]
    skip = cd["cat"].str.startswith(SKIP_CATS).values
    fill = np.array([G20C.fillable(c, v, f, ok, G20C.GAP_MIN) for c, v, f in zip(cd["cat"], cd["vals"], cd["flip"])], dtype=bool) & ~skip
    cd["穴"] = fill

    # ---- 表: 局面ごと・テストケースごと ----
    tab = cd.groupby("cat").agg(状態=("gap", "size"), DQN=("src", lambda s: int((s == "DQN").sum())), 差の平均=("gap", "mean"),
                                最良が違う=("flip", "sum"), データで埋まる穴=("穴", "sum"))
    tab["学習の行"] = train_rows.reindex(tab.index).fillna(0).astype(int)
    print(f"\n[3] 状態の候補 {len(cd):,}（重複を除いた数）。局面ごとの 報酬NN と規則の食い違い（データで埋まる穴＝LLM がそのノッチを規則どおりに付ける局面で差0.2以上か最良が違う）")
    print(tab.sort_values("データで埋まる穴", ascending=False).round(3).to_string())
    tc = cd[cd["case"] >= 0]
    pc = tc.groupby("case").agg(**{"状態": ("gap", "size"), "穴": ("穴", "sum"),
                                   "DQNの状態": ("src", lambda s: int((s == "DQN").sum())),
                                   "DQNの穴": ("穴", lambda s: int(s[tc.loc[s.index, "src"] == "DQN"].sum()))})
    pc["穴の割合"] = (pc["穴"] / pc["状態"]).round(3)
    with __import__("contextlib").redirect_stdout(__import__("io").StringIO()):
        import apex_ymulti as AX
    pc["テストケース"] = [AX.TEST_CASES[i]["desc"] if i < len(AX.TEST_CASES) else "" for i in pc.index]
    top = tc[tc["穴"]].groupby("case")["cat"].agg(lambda s: "・".join(f"{k}({v})" for k, v in s.value_counts().head(3).items()))
    pc["主な穴の局面"] = top.reindex(pc.index).fillna("")
    print("\n[4] テストケースごとの穴（テストケースの走らせ方と DQN の再生の状態）")
    print(pc.to_string())

    # ---- 選ぶ ----
    p01, al01 = select_per_case(cd, Xs, d_train, fill, a.per_case)
    chosen = np.zeros(len(cd), dtype=bool)
    chosen[[i for i, _s in p01]] = True
    weak = cd["cat"].str.startswith(WEAK_CATS).values
    n_fill = pd.Series(cd["cat"].values[fill & ~chosen]).value_counts()
    m02 = fill & ~chosen & cd["cat"].map(lambda c: n_fill.get(c, 0) >= 3).values
    # 局面ごとの重み: 11/09 にテストの行で外れていた局面は1.5倍（select_part の学習データが少ない局面の重みとして渡す）
    train_rows_w = train_rows.copy().astype(float)
    for c in train_rows_w.index:
        if c.startswith(WEAK_CATS):
            train_rows_w[c] = 0.0
    p02, al02 = G20C.select_part(cd, Xs, d_train, m02, a.states02, train_rows_w)
    print(f"\n[{FILES['01']}] {len(p01)} 状態（テストケース {len(al01)} 本・1本あたり最大 {a.per_case}）")
    print(al01.to_string(index=False) if len(al01) else "（なし）")
    print(f"\n[{FILES['02']}] {len(p02)} 状態")
    print(al02.to_string() if len(al02) else "（なし）")

    # ---- 古い世代のラベル（v20c の 04 の残り） ----
    _r01, r03, _s01, s03 = G20C.old_label_rows(d, lab, by_rec, sc, cols, 0, a.n03)
    for r in r03:
        r["run_id"] = "03__" + G20C._PREFIX.sub("", r["run_id"])
    print(f"\n[{FILES['03']}] 候補 {len(s03):,} 行 → {len(r03)} 行")
    t03 = s03.groupby(["局面", "ノッチ"]).agg(行=("絶対差", "size"), 古いLLM=("LLM", "mean"), 規則=("規則", "mean"))
    print(t03.sort_values("行", ascending=False).round(3).head(25).to_string())
    est = len(r03) + 3 * (len(p01) + len(p02))
    print(f"\n見込みの行数（新しい状態は1状態3行まで・禁止されたノッチの分だけ減る）: 約 {est:,} 行")
    if a.plan:
        print(f"（{time.time() - t0:.0f} 秒）")
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    tab.to_csv(os.path.join(a.out_dir, "参考", "局面ごとの食い違い.csv"), encoding="utf-8-sig")
    pc.to_csv(os.path.join(a.out_dir, "参考", "テストケースごとの穴.csv"), encoding="utf-8-sig")
    by_all.join(by_rec, rsuffix="_最近の世代").round(3).to_csv(os.path.join(a.out_dir, "参考", "局面とノッチごとのLLMと規則（学習データ）.csv"),
                                                          encoding="utf-8-sig")
    pd.concat([al01.assign(ファイル="01"), al02.reset_index().rename(columns={"index": "局面"}).assign(ファイル="02")]).to_csv(
        os.path.join(a.out_dir, "参考", "区分の表.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([{"no": i, "job": G20C.job_tag(j)} for i, j in enumerate(jobs)]).to_csv(
        os.path.join(a.out_dir, "参考", "ジョブの一覧.csv"), index=False, encoding="utf-8-sig")

    # 選んだ状態を作り直す（位置が候補と同じかを確かめる）
    wantk = defaultdict(dict)
    for fno, picks in (("01", p01), ("02", p02)):
        for i, s in picks:
            wantk[int(cd.at[i, "ji"])][int(cd.at[i, "k"])] = (i, s, fno)
    items = [(ji, jobs[ji], set(ks)) for ji, ks in sorted(wantk.items())]
    got = {}
    for part in G17B._pool_map(G20C._variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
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
    for fno in ("01", "02", "03"):
        if fno == "03":
            rows = r03
            if not rows:
                continue
            G20C.write_rows(a.out_dir, FILES[fno], rows)
            print(f"[{FILES[fno]}] {len(rows):,} 行", flush=True)
            G20C.check_keys(a.out_dir, FILES[fno], rows)
            G20C.old_reference(rows).to_csv(os.path.join(a.out_dir, "参考", f"行の一覧_{FILES[fno]}"), index=False, encoding="utf-8-sig")
        else:
            st = G17.order_states(states[fno]) if len(states[fno]) > 2 else states[fno]
            rows = [r for _s0, rs in st for r in rs]
            print(f"[{FILES[fno]}] {len(st)} 状態・{len(rows):,} 行", flush=True)
            if not rows:
                continue
            G20C.write_rows(a.out_dir, FILES[fno], rows)
            G20B.reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{FILES[fno]}"), index=False, encoding="utf-8-sig")
        total += len(rows)
    print(f"合計 {total:,} 行 → {a.out_dir}/（{time.time() - t0:.0f} 秒）")


if __name__ == "__main__":
    main()
