# -*- coding: utf-8 -*-
"""
先行の団子の評価済みラベル（評価済ログ_Yamagata_v12 のうち 00_先行の団子.csv の行）を、規則（v12 のルール報酬）と照らし合わせる
（2026-10-23・設計メモ §10.57）。評価の途中でも、評価済みの行だけで集計する。プロンプトを直す必要があるかを、本評価の早い段階で判断するために使う。

  ① モードの組（駅間停車防止・間隔調整・遅延回復・通常・停車中）× ノッチごとの LLM と規則の平均と、差が0.25を超える行の数
  ② 状態ごとに最も高いノッチが LLM と規則で一致する割合（早めに惰行する局面で LLM も惰行を最も高くしているか）
  ③ LLM が選んだモード（llm_mode）の内訳
  ④ 矛盾の判定（label_checks_ymulti）に当たる行の数
  ⑤ 差が大きい行の理由文（--show 行）

使い方:
  uv run python check_slowfwd_labels_ymulti.py              # 評価済みの行だけで集計
  uv run python check_slowfwd_labels_ymulti.py --show 20    # 差が大きい行の理由文を20行
"""
import os
import argparse

import numpy as np
import pandas as pd

import rule_reward_ymulti as RR
import label_checks_ymulti as LCK

OUT = os.path.join("評価済ログ_Yamagata_v12", "llm_evaluated_dataset_ymulti.csv")
SRC = "00_先行の団子.csv"
TOL = 0.25


def main():
    ap = argparse.ArgumentParser(description="先行の団子の評価済みラベルを規則と照らし合わせる")
    ap.add_argument("--path", default=OUT)
    ap.add_argument("--show", type=int, default=10, help="差が大きい行の理由文を何行見せるか")
    a = ap.parse_args()
    if not os.path.exists(a.path):
        raise SystemExit(f"{a.path} がまだありません（評価を始めてから使ってください）")
    d = pd.read_csv(a.path, low_memory=False)
    d = d[d["source_file"] == SRC].copy()
    d["reward"] = pd.to_numeric(d["reward"], errors="coerce")
    d = d[d["reward"].between(0.0, 1.0)]
    if d.empty:
        raise SystemExit(f"{SRC} の行はまだ評価されていません")
    n_all = len(pd.read_csv(os.path.join("評価用csv_Yamagata_v12", SRC), usecols=[0]))
    d["規則"] = [RR.evaluate(r) for r in d.to_dict("records")]
    d["差"] = d["reward"] - d["規則"]
    d["組"] = d["cov_stratum"].astype(str).str.split("|").str[1]
    d["状態"] = d["run_id"].astype(str).str.replace(r"__[CPB]$", "", regex=True)
    d["ノッチ"] = d["current_notch"].astype(str).str[:2]
    print(f"評価済み {len(d)} / {n_all} 行（{d['状態'].nunique()} 状態）")
    pd.set_option("display.width", 220)

    print("\n① モードの組 × ノッチ（LLM と規則の平均・差が0.25を超える行）")
    g = d.groupby(["組", "ノッチ"]).agg(行=("reward", "size"), LLM=("reward", "mean"), 規則=("規則", "mean"),
                                       差の絶対値の平均=("差", lambda x: x.abs().mean()),
                                       外れ=("差", lambda x: int((x.abs() > TOL).sum())))
    print(g.round(2).to_string())

    print("\n② 状態ごとの最も高いノッチ（3ノッチ・2ノッチとも評価済みの状態だけ）")
    full = d.groupby("状態").filter(lambda x: len(x) >= 2)
    agree = []
    for s, x in full.groupby("状態"):
        llm_best = set(x.loc[x["reward"] == x["reward"].max(), "ノッチ"])
        rule_best = set(x.loc[x["規則"] == x["規則"].max(), "ノッチ"])
        agree.append({"組": x["組"].iloc[0], "一致": bool(llm_best & rule_best),
                      "規則で最も高い": "・".join(sorted(rule_best)), "LLMで最も高い": "・".join(sorted(llm_best))})
    ag = pd.DataFrame(agree)
    if len(ag):
        print(ag.groupby("組")["一致"].agg(["mean", "size"]).rename(columns={"mean": "一致の割合", "size": "状態"}).round(2).to_string())
        print("  規則で惰行が最も高い状態の LLM の最も高いノッチ:",
              ag[ag["規則で最も高い"].str.contains("惰行")]["LLMで最も高い"].value_counts().to_dict())

    print("\n③ LLM が選んだモード（llm_mode）")
    if "llm_mode" in d:
        print(pd.crosstab(d["組"], d["llm_mode"].fillna("")).to_string())

    print("\n④ 矛盾の判定に当たる行")
    parts = LCK.contradiction_parts(d)
    hit = parts[parts.astype(str).str.len() > 0] if hasattr(parts, "astype") else pd.Series(dtype=str)
    print(f"  {len(hit)} 行", hit.value_counts().head(10).to_dict() if len(hit) else "")

    if a.show > 0:
        print(f"\n⑤ 差が大きい行（先頭 {a.show} 行）")
        big = d.reindex(d["差"].abs().sort_values(ascending=False).index).head(a.show)
        for r in big.itertuples():
            print(f"  [{r.組}] {r.ノッチ} LLM {r.reward:.2f}／規則 {r.規則:.2f}（mode={getattr(r, 'llm_mode', '')}）"
                  f" 速度{float(r.current_speed):.1f} v_std{float(r.v_std):.1f} 現示回避速度 {r.signal_free_speed}")
            print(f"      {str(r.reason)[:220]}")


if __name__ == "__main__":
    main()
