# -*- coding: utf-8 -*-
"""
対比較（評価用csv_Yamagata_v6_paired/）の結果を集計する（2026-10-09・設計メモ §10.30）。

基準が変わっていない行を v6 のプロンプトで評価し直したラベル（reward）と、元のラベル（paired_old_reward）を比べ、
文面の整理だけでラベルが動いていないかを確かめる。判断の目安は、同じプロンプトで同じ行を2回評価したときの
ばらつき（実験04・1行あたりの差の標準偏差 σ=0.117）。

    平均の差（v6 − 元）が 0 に近く、平均絶対差が σ 前後 → 残りの行は評価し直さなくてよい
    特定のフェーズだけ平均の差が大きい → そのフェーズの行を評価し直しに回す

使い方:
    uv run python compare_paired_v6_ymulti.py
    uv run python compare_paired_v6_ymulti.py --in 評価済ログ_Yamagata_v6_paired/llm_evaluated_dataset_ymulti.csv
    uv run python compare_paired_v6_ymulti.py --in 評価済ログ_Yamagata_v6_paired2/llm_evaluated_dataset_ymulti.csv
        # 2回目（文面を直したあと）。1回目の v6 のラベル（paired_v6a_reward）とも比べる
    uv run python compare_paired_v6_ymulti.py --in 評価済ログ_Yamagata_v6_paired3/llm_evaluated_dataset_ymulti.csv
        # 停止位置の調整の確認（除外に当たる30行・対照10行）
    uv run python compare_paired_v6_ymulti.py --in 評価済ログ_Yamagata_v6_reeval2/llm_evaluated_dataset_ymulti.csv
        # v6 で評価したのに矛盾した行の評価し直し（算出済みの規則の欄つき）。規則の区分ごとに、まだ矛盾する行を数える

あわせて、v6 のルール報酬（rule_reward_ymulti.py＝プロンプトの規則の実行できる下書き）との差も出す。
規則どおりに評価できていれば、v6 のラベルの方がルール報酬に近くなるはずである。
"""
import argparse

import numpy as np
import pandas as pd

RETEST_SIGMA = 0.117


def main():
    ap = argparse.ArgumentParser(description="v5 以前と v6 の対比較を集計する")
    ap.add_argument("--in", dest="path", default="評価済ログ_Yamagata_v6_paired/llm_evaluated_dataset_ymulti.csv")
    a = ap.parse_args()
    d = pd.read_csv(a.path, low_memory=False, encoding="utf-8-sig")
    new = pd.to_numeric(d["reward"], errors="coerce")
    old = pd.to_numeric(d["paired_old_reward"], errors="coerce")
    ok = new.notna() & old.notna()
    d, diff = d[ok], (new - old)[ok]
    print(f"対比較 {len(d)} 行（同じプロンプトでの評価し直しのばらつき σ={RETEST_SIGMA}）")
    # 対応のある差の平均の95%信頼区間（t分布の近似として1.96を使う）
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    print(f"  平均の差（v6 − 元） {diff.mean():+.3f}（95%区間 {diff.mean() - 1.96 * se:+.3f}〜{diff.mean() + 1.96 * se:+.3f}）")
    print(f"  平均絶対差 {diff.abs().mean():.3f} ／ 差の標準偏差 {diff.std(ddof=1):.3f}")
    print(f"  差が0.3を超えた行 {int((diff.abs() > 0.3).sum())}（{(diff.abs() > 0.3).mean():.0%}）")
    g = d.assign(差=diff, 絶対差=diff.abs(), フェーズ=d["phase"].astype(str).str[:8])
    print(g.groupby(["フェーズ"]).agg(行=("差", "size"), 平均の差=("差", "mean"), 平均絶対差=("絶対差", "mean"))
          .round(3).to_string())
    # ルール報酬（v6 の規則）との近さ。v6 のラベルの方が近ければ、ずれは規則に沿う方向に動いたもの
    import rule_reward_ymulti as RR
    rule = pd.Series([RR.evaluate(r) for r in d.to_dict("records")], index=d.index)
    cmp = {"元のラベル": old[ok], "今回の v6": new[ok]}
    if "paired_v6a_reward" in d.columns:
        cmp = {"元のラベル": old[ok], "1回目の v6": pd.to_numeric(d["paired_v6a_reward"], errors="coerce"),
               "今回の v6": new[ok]}
    print("\nルール報酬（v6 の規則）との差（平均絶対値）:")
    for k, v in cmp.items():
        print(f"  {k:10s} 全体 {(v - rule).abs().mean():.3f}  "
              + "  ".join(f"{p_}:{(v[g['フェーズ'] == p_] - rule[g['フェーズ'] == p_]).abs().mean():.3f}"
                          for p_ in sorted(g["フェーズ"].unique())))
    if "paired_v6a_reward" in d.columns:
        a1 = pd.to_numeric(d["paired_v6a_reward"], errors="coerce")
        print(f"  （1回目→今回の v6 の差の平均絶対値 {(new[ok] - a1).abs().mean():.3f}）")
    if d["run_id"].astype(str).str.match(r"R\d\d__").all():
        # 矛盾した行の評価し直し（_v6_reeval2）: 規則の区分（ファイル）ごとに、元のラベル・今回・ルール報酬と、
        # 今回のラベルでもまだ矛盾の判定に当たる行を数える（2026-10-11）
        from label_checks_ymulti import contradiction_mask
        still, _ = contradiction_mask(d)
        print("\n規則の区分（ファイル）ごと:")
        print(f"  {'区分':34s} {'行':>4s} {'元':>5s} {'今回':>5s} {'ルール':>6s} {'ルールとの差 元→今回':>16s} {'まだ矛盾':>8s}")
        for k, gg in d.groupby("source_file"):
            i = gg.index
            print(f"  {k[:-4][:34]:34s} {len(gg):4d} {old[i].mean():5.2f} {new[i].mean():5.2f} {rule[i].mean():6.2f} "
                  f"{(old[i] - rule[i]).abs().mean():9.3f}→{(new[i] - rule[i]).abs().mean():.3f} "
                  f"{int(still[i].sum()):5d}（{still[i].mean():.0%}）")
    if "check_group" in d.columns:
        # 停止位置の調整の確認（_v6_paired3）: 除外に当たる行が0.3未満（とくにノコギリを理由に）になっていないか
        print("\n確認の組ごと:")
        for k, gg in g.groupby(d["check_group"]):
            nw = new[gg.index]
            saw_lo = (nw < 0.3) & gg["reason"].astype(str).str.contains("ノコギリ")
            print(f"  {k:16s} {len(gg):3d} 行  平均 元 {old[gg.index].mean():.2f} → v6 {nw.mean():.2f}  "
                  f"0.3未満 {int((nw < 0.3).sum())} 行（うちノコギリを理由に {int(saw_lo.sum())} 行）")
    big = g[g["絶対差"] > 0.3].sort_values("絶対差", ascending=False)
    if len(big):
        print("\n差が大きい行（上位10）:")
        cols = [c for c in ["フェーズ", "mode", "current_notch", "paired_old_gen", "paired_old_reward", "reward", "reason"]
                if c in big.columns]
        print(big[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
