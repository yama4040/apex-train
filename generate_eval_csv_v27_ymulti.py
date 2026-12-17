# -*- coding: utf-8 -*-
"""
v27（制限速度を超えないための制動）の LLM 評価用CSV（2026-11-24・利用者の依頼「制限速度を超えそうな場合に制動をかけられるようにしたい。
前方の制限速度に当たりそうな場合、または、下り勾配で次のステップで制限速度をオーバーしてしまうような状況の時」・docs_マルチエージェント_設計.md §17.10）。
評価は YMULTI_ROUTE=ext5・プロンプト v27（行は状態だけで、ラベルは評価のときの版）。

背景: 5駅の DQN（data_ymulti_ext5/20261123001506_split・42,800）は蚕桑→鮎貝の −10〜−12.5‰ で制限70km/h を最大79.5km/h まで超えて惰行した
（遅延回復1,001歩・通常運転87歩）。今の学習データ（32,576行）でこの局面に当たる行は15行だけで、LLM は下りで制限の手前の制動を平均0.29、
上り勾配で71.4km/h の惰行を1.0 と付けていた（logs/v27_20261124/count_changed.py）。

作り:
  1. DQN のテストの走り（記録のノッチ）を再生し（テストの条件は決定的・75ケースとも記録と一致）、走行中の判断の時点の状態を候補にする。
  2. 候補の区分（判断の時点の速度 v・惰行の加速度 a・制限速度 L）:
       超えそう      : 下り勾配（a＞0）で v ≤ L＋0.5 かつ v＋a ＞ L−0.5（1秒惰行すると超える境目の両側）
       超えている下り : 下り勾配で v ＞ L＋0.5
       超えている平坦 : 平坦・上り勾配（a ≤ 0）で v ＞ L＋0.5（下りを出たあと）
       制動のあと    : 1歩前が制動で、下り勾配（今か2秒前あたり）・v ≥ L−5（制動⇔惰行の切り替え。ノコギリ運転の除外）
       手前の惰行    : 下り勾配で L−5 ≤ v ≤ L−1.5 の惰行（超える前。v27 は当たらない。今までの表のまま）
  3. 選び方: 区分 × モードの組ごとに順に配り、同じケースでは5歩以上離す（--states 状態）。
  4. 選んだ状態で許される各ノッチを1歩進めた行を書く（1状態で最大3行）。
  5. --with-changed: v27 で規則の値が動く今の学習データの行（logs/v27_20261124/changed_rows.csv）を、元の鍵のまま 00_基準変更_v27.csv に置く
     （作り直しで古いラベルと置き換わる）。
  6. 【2026-11-24 夜】--extra: 別のサイクル（既定 41,000・41,400・41,800・42,000・42,200）から、区分 × モードごとに決めた数（EXTRA_QUOTA）の状態を選び
     03_制限速度の超過と制動のあと_DQN41000-42200.csv に書く。今の5駅の報酬NN（v27 の前）は、学習データに入れていないサイクル（42,400・42,600）で
     「下りを出たあとの平坦で制限速度を超えている」状態22のすべてで惰行を一番高く見ていた（規則は制動0.5・惰行0.2）。01 はこの区分が10状態・
     「制動のあと」が1状態だけなので足す。確かめに使う 42,400・42,600 と 01 の 42,800 は使わない（logs/v27_20261124/nn_v27_check.py）。

  cd /home/haru1/apex-train
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v27_ymulti.py --states 40 [--out-dir 評価用csv_Yamagata_v27] [--with-changed]
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v27_ymulti.py --extra [--extra-cycles 41000 41400 41800 42000 42200]
"""
import os
import io
import sys
import csv
import json
import argparse
import contextlib
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(ROOT, "data_ymulti_ext5", "20261123001506_split")
CATS = ("超えそう", "超えている下り", "超えている平坦", "制動のあと", "手前の惰行")
TAG = {0: "C", 1: "P", 2: "B"}
# 【2026-11-24 夜】--extra の区分 × モードごとの状態の数（候補が足りなければある分だけ）
EXTRA_QUOTA = {("超えている平坦", "delay_recovery"): 8, ("超えている平坦", "normal"): 4,
               ("超えている下り", "delay_recovery"): 4, ("超えている下り", "normal"): 3,
               ("制動のあと", "delay_recovery"): 8,
               ("超えそう", "normal"): 4, ("超えそう", "delay_recovery"): 3,
               ("手前の惰行", "anti_mid_stop"): 3, ("手前の惰行", "normal"): 2}


def _category(prev_row, row_notch_prev, rsm):
    """判断の時点（1歩前の記録の行）の状態から区分を決める（当たらなければ None）。"""
    v, lim = float(prev_row["current_speed"]), float(prev_row["speed_limit"])
    if lim <= 0.0 or v < lim - 6.0:
        return None
    pos = float(prev_row["position"])
    a = rsm.coast_accel(pos, v)
    a_back = rsm.coast_accel(pos - max(v, 0.0) / 3600.0 * 2.0, v)
    if a > 0.0 and v > lim + 0.5:
        return "超えている下り"
    if a <= 0.0 and v > lim + 0.5:
        return "超えている平坦"
    if a > 0.0 and v + a > lim - 0.5:
        return "超えそう"
    if row_notch_prev == "ブレ" and (a > 0.0 or a_back > 0.0) and v >= lim - 5.0:
        return "制動のあと"
    if a > 0.0 and lim - 5.0 <= v <= lim - 1.5 and row_notch_prev == "惰行":
        return "手前の惰行"
    return None


def candidates(cycle):
    import pandas as pd
    import required_speed_ymulti as rsm
    out = []
    for ci in range(75):
        p = os.path.join(RUN, f"{cycle}_{ci}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        for k in range(1, len(d)):
            pr = d.iloc[k - 1]
            if pr["is_dwelling"] >= 0.5 or d.iloc[k]["is_dwelling"] >= 0.5:
                continue
            cat = _category(pr, str(pr["current_notch"])[:2], rsm)
            if cat is not None:
                out.append({"ケース": ci, "k": k, "区分": cat, "モード": str(pr["mode"]), "速度": float(pr["current_speed"]),
                            "区間": int(pr["section"])})
    return out


def select(cands, n_states):
    """区分 × モードの組ごとに順に配る。同じケースでは5歩以上離す。"""
    groups = defaultdict(list)
    for c in cands:
        groups[(c["区分"], c["モード"])].append(c)
    for g in groups.values():
        g.sort(key=lambda c: (c["ケース"], c["k"]))
    order = sorted(groups, key=lambda g: (CATS.index(g[0]), g[1]))
    picked, used = [], defaultdict(list)
    idx = {g: 0 for g in order}
    stride = {g: max(1, len(groups[g]) // 7) for g in order}   # 組の中はケースと位置が散らばるよう間引いて回る
    while len(picked) < n_states and any(idx[g] < len(groups[g]) for g in order):
        for g in order:
            while idx[g] < len(groups[g]):
                c = groups[g][idx[g]]
                idx[g] += stride[g] if stride[g] > 1 and idx[g] + stride[g] < len(groups[g]) else 1
                if all(abs(c["k"] - k) >= 5 for k in used[c["ケース"]]):
                    picked.append(c)
                    used[c["ケース"]].append(c["k"])
                    break
            if len(picked) >= n_states:
                break
    return picked


def select_quota(cands, quota):
    """【2026-11-24 夜】区分 × モードごとに quota の数だけ、候補の並び（サイクル・ケース・位置）から等間隔に選ぶ。
    同じサイクル・ケースでは5歩以上離し、できるだけ別のケースから選ぶ。"""
    groups = defaultdict(list)
    for c in cands:
        groups[(c["区分"], c["モード"])].append(c)
    picked, used = [], defaultdict(list)
    for g, n in quota.items():
        lst = sorted(groups.get(g, []), key=lambda c: (c["cycle"], c["ケース"], c["k"]))
        if not lst:
            continue
        got, cases = [], set()
        for pass_ in (0, 1):                     # 1回目は別のケースだけ・2回目は同じケースも
            step = max(1.0, len(lst) / float(n))
            i = 0.0
            while len(got) < n and int(i) < len(lst):
                c = lst[int(i)]
                i += step
                key = (c["cycle"], c["ケース"])
                if pass_ == 0 and key in cases:
                    continue
                if any(abs(c["k"] - k) < 5 for k in used[key]) or c in got:
                    continue
                got.append(c); cases.add(key); used[key].append(c["k"])
            if len(got) >= n:
                break
        picked += got
    return picked


def branch_rows(picks, cycle):
    import pandas as pd
    import apex_ymulti as A
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)
    notch = {"惰行中": 0, "力行（加速）中": 1, "ブレーキ（減速）中": 2}
    rows = []
    by_case = defaultdict(list)
    for c in picks:
        by_case[c["ケース"]].append(c)
    for ci, cs in sorted(by_case.items()):
        log = pd.read_csv(os.path.join(RUN, f"{cycle}_{ci}.csv"), low_memory=False, encoding="utf-8-sig")
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset(**A.TEST_CASES[ci]["kw"])
        k_now = 0
        for c in sorted(cs, key=lambda c: c["k"]):
            while k_now < c["k"]:
                with contextlib.redirect_stdout(io.StringIO()):
                    env.step(notch[log["current_notch"].iloc[k_now]])
                k_now += 1
            v_log = float(log["current_speed"].iloc[c["k"] - 1])
            assert abs(env.speed - v_log) < 1e-3, f"再生が記録とずれた: ケース{ci} k{c['k']} {env.speed} vs {v_log}"
            snap = env.snapshot()
            forb = list(env.forbidden_action)
            for b in (0, 1, 2):
                if forb[b]:
                    continue
                env.restore(snap)
                with contextlib.redirect_stdout(io.StringIO()):
                    env.step(b)
                r = dict(env.last_raw_state)
                r["run_id"] = f"v27_dqn{cycle}__case{ci:02d}__k{c['k']}__{TAG[b]}"
                r["cov_stratum"] = f"{c['区分']}|{c['モード']}"
                rows.append(r)
            env.restore(snap)
    return rows


def write_csv(rows, path, cols):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({c: (json.dumps(r.get(c, ""), ensure_ascii=False) if isinstance(r.get(c, ""), (dict, list)) else r.get(c, ""))
                         for c in cols})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, default=42800)
    ap.add_argument("--states", type=int, default=40)
    ap.add_argument("--out-dir", default="評価用csv_Yamagata_v27")
    ap.add_argument("--with-changed", action="store_true")
    ap.add_argument("--extra", action="store_true", help="別のサイクルから区分 × モードごとに決めた数の状態を選ぶ（03_…）")
    ap.add_argument("--extra-cycles", type=int, nargs="*", default=[41000, 41400, 41800, 42000, 42200])
    a = ap.parse_args()
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()):
        import config_ymulti as CFG
        import reward_features_ymulti as rf
        import rule_reward_ymulti as RR
    assert CFG.ROUTE == "ext5", "YMULTI_ROUTE=ext5 で実行する"
    assert hasattr(RR, "limit_guard_case"), "v27 の規則で実行する"
    os.makedirs(a.out_dir, exist_ok=True)
    if a.extra:
        return main_extra(a, pd, rf, RR)
    cands = candidates(a.cycle)
    cdf = pd.DataFrame(cands)
    print("候補（区分 × モード）:\n" + cdf.groupby(["区分", "モード"]).size().to_string(), flush=True)
    picks = select(cands, a.states)
    pdf = pd.DataFrame(picks)
    print(f"\n選んだ状態 {len(picks)}:\n" + pdf.groupby(["区分", "モード"]).size().to_string(), flush=True)
    rows = branch_rows(picks, a.cycle)
    cols = list(rf.RAW_COLS) + ["cov_stratum"]
    path = os.path.join(a.out_dir, "01_制限速度の手前と超過_DQN42800.csv")
    write_csv(rows, path, cols)
    # 規則の値（v27）の内訳
    vals = []
    for r in rows:
        q = dict(r)
        vals.append({"区分": r["cov_stratum"].split("|")[0], "ノッチ": str(r["current_notch"])[:2], "規則": RR.evaluate(dict(q), mode=rf.decide_mode(dict(q))),
                     "確定": "超えそう" if RR.limit_guard_case(dict(q)) else ("超えている" if RR.limit_over_case(dict(q)) else "")})
    print(f"\n{path}: {len(rows)} 行\n" + pd.DataFrame(vals).groupby(["区分", "ノッチ", "確定"]).agg(n=("規則", "size"), 規則=("規則", "mean")).round(2).to_string(), flush=True)
    if a.with_changed:
        ch = pd.read_csv(os.path.join(ROOT, "logs", "v27_20261124", "changed_rows.csv"), encoding="utf-8-sig")
        out = []
        for f, g in ch.groupby("file"):
            src = pd.read_csv(os.path.join(ROOT, "train_reward_csv_direct_Yamagata_ext5", f), low_memory=False, encoding="utf-8-sig")
            for i in g["row"]:
                r = src.loc[int(i)].to_dict()
                r["cov_stratum"] = "基準変更_v27"
                out.append(r)
        # 列は v26 の 00_基準変更_v26.csv と同じ形（RAW_COLS ＋ 終わり方・元のモードとラベル ＋ 区分）
        cols0 = list(rf.RAW_COLS) + [c for c in ("episode_result", "fail_avoidable", "mode", "reward", "reason") if c in out[0]] + ["cov_stratum"]
        p0 = os.path.join(a.out_dir, "00_基準変更_v27.csv")
        write_csv(out, p0, cols0)
        print(f"{p0}: {len(out)} 行（元の鍵のまま）", flush=True)
    return 0


def main_extra(a, pd, rf, RR):
    """【2026-11-24 夜】--extra: 別のサイクルから EXTRA_QUOTA の数の状態を選び、許される各ノッチを1歩進めた行を 03_… に書く。"""
    assert not set(a.extra_cycles) & {42400, 42600, 42800}, "42,400・42,600（確かめ）と 42,800（01）は使わない"
    cands = []
    for cyc in a.extra_cycles:
        for c in candidates(cyc):
            c["cycle"] = cyc
            cands.append(c)
    cdf = pd.DataFrame(cands)
    print("候補（区分 × モード）:\n" + cdf.groupby(["区分", "モード"]).size().to_string(), flush=True)
    picks = select_quota(cands, EXTRA_QUOTA)
    pdf = pd.DataFrame(picks)
    print(f"\n選んだ状態 {len(picks)}:\n" + pdf.groupby(["区分", "モード"]).agg(状態=("k", "size"), ケース=("ケース", "nunique")).to_string(), flush=True)
    rows = []
    for cyc in sorted(set(c["cycle"] for c in picks)):
        rows += branch_rows([c for c in picks if c["cycle"] == cyc], cyc)
    cols = list(rf.RAW_COLS) + ["cov_stratum"]
    path = os.path.join(a.out_dir, f"03_制限速度の超過と制動のあと_DQN{min(a.extra_cycles)}-{max(a.extra_cycles)}.csv")
    write_csv(rows, path, cols)
    vals = []
    for r in rows:
        q = dict(r)
        vals.append({"区分": r["cov_stratum"].split("|")[0], "ノッチ": str(r["current_notch"])[:2], "規則": RR.evaluate(dict(q), mode=rf.decide_mode(dict(q))),
                     "確定": "超えそう" if RR.limit_guard_case(dict(q)) else ("超えている" if RR.limit_over_case(dict(q)) else "")})
    print(f"\n{path}: {len(rows)} 行\n" + pd.DataFrame(vals).groupby(["区分", "ノッチ", "確定"]).agg(n=("規則", "size"), 規則=("規則", "mean")).round(2).to_string(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
