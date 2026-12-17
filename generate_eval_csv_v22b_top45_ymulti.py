# -*- coding: utf-8 -*-
"""
報酬NN の穴「先行が自列車の次駅に止まっている間に、ノッチオフ速度の上端（45km/h）を超える力行を 0.96 と付ける」を狙って埋める評価用CSV
（2026-11-15・利用者の依頼・設計メモ §10.112。プロンプトは v22 のまま。generate_eval_csv_v22b_ymulti.py の 01・02 に足す 00 のファイル）。

学習中の DQN `20261114220352_split` のテストの再生（分析_20261115 の fwd_react.py の結果: fwd_直近.pkl〔17,000〜21,100〕・fwd_最新.pkl〔23,900〜24,400〕）から、
  先行が自列車の次駅に止まっている・帯の中・上端45km/h・速度が上端−2〜+8km/h
の歩を拾い、報酬NN（本番 v22 種3）が力行を惰行と同じか高く付けた歩（穴）を優先して、ケース × 区間 × 速度の帯に配って選ぶ。
選んだ歩の前の状態を記録どおりに作り直し、3ノッチを1歩ずつ進めた行を書く（run_id は v22b_00__…）。

    cd /home/haru1/apex-train
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v22b_top45_ymulti.py --plan
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v22b_top45_ymulti.py --states 50
"""
import os
import sys
import io
import json
import argparse
import contextlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import pandas as pd

RUN = os.path.join("data_ymulti", "20261114220352_split")
ANA = os.path.join(RUN, "分析_20261115", "スクリプト")
OUT = os.path.join("評価用csv_Yamagata_v22b", "00_上端45km超えの力行.csv")


def load():
    xs = []
    for nm in ("fwd_直近.pkl", "fwd_最新.pkl"):
        p = os.path.join(ANA, nm)
        if os.path.exists(p):
            xs.append(pd.read_pickle(p))
    d = pd.concat(xs, ignore_index=True).drop_duplicates(["cycle", "case", "k"])
    m = ((d.fph == "先行は次駅に停車中") & d.band_on & (d.band_top.round() == 45) & (d.v >= d.band_top - 2.0) & (d.v <= d.band_top + 8.0)
         & d["N力"].notna() & d["N惰"].notna())
    x = d[m].copy()
    x["穴"] = x["N力"] >= x["N惰"] - 0.05
    x["vb"] = pd.cut(x.v - x.band_top, [-2.1, 0, 2, 4, 8.1], labels=["上端−2〜0", "0〜+2", "+2〜+4", "+4〜+8"]).astype(str)
    return x


def _alloc(df, m):
    """区分ごとに √件数で m 個を配り（端数は大きい順に1つずつ）、区分の中は時刻で離れた順に選ぶ。"""
    if m <= 0 or not len(df):
        return df.iloc[0:0]
    cnt = df.groupby("区分").size()
    w = np.sqrt(cnt)
    raw = m * w / w.sum()
    q = np.floor(raw).astype(int)
    for key in (raw - q).sort_values(ascending=False).index[:max(0, m - int(q.sum()))]:
        q[key] += 1
    out = []
    for key, g in df.groupby("区分"):
        k = min(int(q[key]), len(g))
        if k <= 0:
            continue
        g = g.sort_values(["cycle", "t"])
        idx = np.unique(np.round(np.linspace(0, len(g) - 1, k)).astype(int))
        out.append(g.iloc[idx])
    return pd.concat(out) if out else df.iloc[0:0]


def pick(x, n, hole_share=0.7):
    """穴（報酬NN が力行を惰行と同じか高く付けた歩）を n の7割、残りを上端付近の穴でない歩にして、ケース × 区間 × 速度の帯に配る。"""
    x = x.copy()
    x["区分"] = "test" + x.case.astype(str) + "・区間" + x.sec.astype(str) + "・" + x.vb + np.where(x["穴"], "・穴", "")
    # 同じ状態（テスト16〜18・19〜21 の区間0 は先行の停車が効く前まで同じ）を1つにまとめる
    x = x.drop_duplicates(["sec", "v", "dist", "fdist", "R惰", "R力", "N惰", "N力"])
    hs = _alloc(x[x["穴"]], min(int(round(n * hole_share)), int(x["穴"].sum())))
    ns = _alloc(x[~x["穴"]], n - len(hs))
    return pd.concat([hs, ns]).sort_values(["cycle", "case", "k"]).reset_index(drop=True)


def rows_for(sel):
    import generate_eval_csv_coverage_ymulti as COV
    import generate_eval_csv_v8_ymulti as V8
    from environment_ymulti import EnvironmentYMulti
    C_, P_, B_ = COV.C_, COV.P_, COV.B_
    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)
    rows = []
    for (cyc, ci), g in sel.groupby(["cycle", "case"]):
        meta = json.load(open(os.path.join(RUN, f"{cyc}_{ci}_meta.json"), encoding="utf-8"))
        log = list(pd.read_csv(os.path.join(RUN, f"{cyc}_{ci}.csv"), usecols=["current_notch"], encoding="utf-8-sig").current_notch)
        ks = {int(r.k): r for r in g.itertuples()}
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset(**meta["kw"])
        for k in range(len(log)):
            if k in ks:
                r = ks[k]
                if abs(float(env.speed) - float(r.v)) > 0.05:
                    print(f"  再生がずれた: {cyc}_{ci} k={k} 速度 {env.speed:.2f} 記録 {r.v:.2f}（飛ばす）")
                else:
                    snap = env.snapshot()
                    forb = list(env.forbidden_action)
                    for b in (C_, P_, B_):
                        if forb[b]:
                            continue
                        env.restore(snap)
                        env.step(b)
                        raw = dict(env.last_raw_state)
                        raw["run_id"] = f"v22b_00__{os.path.basename(RUN)}__c{cyc}__ci{ci}__k{k}__{COV.TAG[b]}"
                        raw["cov_stratum"] = r.区分
                        rows.append(raw)
                    env.restore(snap)
            a = V8.safe(env, COV.NOTCH[log[k]])
            _o, _r, done = env.step(a)
            if done:
                break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--states", type=int, default=50)
    a = ap.parse_args()
    x = load()
    print(f"候補 {len(x):,} 歩（うち報酬NN が力行を惰行と同じか高く付けた穴 {int(x['穴'].sum()):,}）")
    print(x.groupby(["case", "sec", "vb"]).agg(歩=("k", "size"), 穴=("穴", "sum"), 報酬NN力行=("N力", "mean"), 報酬NN惰行=("N惰", "mean"),
                                               規則力行=("R力", "mean"), 規則惰行=("R惰", "mean")).round(2).to_string())
    sel = pick(x, a.states)
    print(f"選んだ状態 {len(sel)}（穴 {int(sel['穴'].sum())}）")
    if a.plan:
        return
    rows = rows_for(sel)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{OUT}: {len(df)} 行")


if __name__ == "__main__":
    main()
