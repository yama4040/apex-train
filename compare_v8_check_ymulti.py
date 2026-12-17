# -*- coding: utf-8 -*-
"""
v8 のプロンプトの確認（評価用csv_Yamagata_v8_check/ を v8 で評価した結果）を集計する（2026-10-20・設計メモ §10.43）。

確かめること（利用者の依頼 D）: A 先行の発車後の再加速・C 早着したときの発車 の局面で、LLM が v8 の規則どおりに評価できるか。
規則の値は rule_reward_ymulti.py（プロンプトの規則の実行できる下書き）で行ごとに求めて比べる。判断の目安は
label_checks_ymulti の許容幅 0.25（同じプロンプトで同じ行を2回評価したときのばらつき σ=0.117 の約2倍）。

局面（generate_eval_csv_v8_ymulti.py の表）ごとに、
  ① 規則からの平均の差・平均絶対差
  ② 0.25 を超えて外れた行の数と、label_checks_ymulti の矛盾の判定に当たる行の数
  ③ 状態ごとに LLM が最も高く評価したノッチが、規則で最も高いノッチと同じか（同点はどちらでもよい）
を出し、外れた行は LLM の理由文を並べる。比べた表は <評価の出力先>/v8の確認_比較.csv に書く。

使い方:
    uv run python compare_v8_check_ymulti.py
    uv run python compare_v8_check_ymulti.py --in 評価済ログ_Yamagata_v8_check/llm_evaluated_dataset_ymulti.csv
"""
import os
import argparse

import numpy as np
import pandas as pd

import reward_features_ymulti as rf
import rule_reward_ymulti as RR
import label_checks_ymulti as LC
from generate_eval_csv_v8_ymulti import GROUP_LABEL

TOL = LC.TOL
NOTCH_SHORT = {"惰行中": "惰行", "力行（加速）中": "力行", "ブレーキ（減速）中": "制動"}


def main():
    ap = argparse.ArgumentParser(description="v8 のプロンプトの確認を集計する")
    ap.add_argument("--in", dest="path", default=os.path.join("評価済ログ_Yamagata_v8_check", "llm_evaluated_dataset_ymulti.csv"))
    a = ap.parse_args()
    d = pd.read_csv(a.path, low_memory=False, encoding="utf-8-sig")
    d["llm"] = pd.to_numeric(d["reward"], errors="coerce")
    d = d[d["llm"].between(0.0, 1.0)].reset_index(drop=True)
    recs = d.to_dict("records")
    d["rule"] = [RR.evaluate(r, mode=rf.decide_mode(r)) for r in recs]
    d["diff"] = d["llm"] - d["rule"]
    d["局面"] = d["cov_stratum"].astype(str).str.split("|").str[0]
    d["ノッチ"] = d["current_notch"].map(NOTCH_SHORT).fillna(d["current_notch"])
    d["状態"] = d["run_id"].astype(str).str.replace(r"__[CPB]$", "", regex=True)
    m, why = LC.contradiction_mask(d)
    d["矛盾"] = m.values
    d["矛盾の理由"] = why.values
    print(f"評価済み {len(d)} 行・{d['状態'].nunique()} 状態（{a.path}）")

    # ③ 状態ごとの最も高いノッチ（同点はどちらでもよい）
    best = []
    for s, g in d.groupby("状態"):
        if len(g) < 2:
            continue
        top_rule = set(g.loc[np.isclose(g["rule"], g["rule"].max(), atol=1e-6), "ノッチ"])
        top_llm = set(g.loc[np.isclose(g["llm"], g["llm"].max(), atol=1e-6), "ノッチ"])
        best.append({"状態": s, "局面": g["局面"].iloc[0], "規則の最良": "・".join(sorted(top_rule)),
                     "LLMの最良": "・".join(sorted(top_llm)), "一致": bool(top_rule & top_llm)})
    best = pd.DataFrame(best)

    rows = []
    for gname, g in d.groupby("局面"):
        b = best[best["局面"] == gname] if len(best) else best
        rows.append({"局面": gname, "説明": GROUP_LABEL.get(gname, ""), "行": len(g), "状態": g["状態"].nunique(),
                     "LLMの平均": round(g["llm"].mean(), 3), "規則の平均": round(g["rule"].mean(), 3),
                     "平均の差": round(g["diff"].mean(), 3), "平均絶対差": round(g["diff"].abs().mean(), 3),
                     "0.25超": int((g["diff"].abs() > TOL).sum()), "矛盾の判定": int(g["矛盾"].sum()),
                     "最良が一致": f"{int(b['一致'].sum())}/{len(b)}" if len(b) else "-"})
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 200)
    print("\n局面ごと（規則＝v8 のルール報酬）")
    print(tab.to_string(index=False))
    for part in ("A", "C"):
        g = d[d["局面"].str.startswith(part)]
        if len(g):
            print(f"  {part} 全体: {len(g)} 行  平均絶対差 {g['diff'].abs().mean():.3f}  0.25超 {int((g['diff'].abs() > TOL).sum())} 行  "
                  f"矛盾 {int(g['矛盾'].sum())} 行  最良が一致 {int(best[best['局面'].str.startswith(part)]['一致'].sum())}/"
                  f"{int(best['局面'].str.startswith(part).sum())} 状態")

    print("\n行ごと（局面・ノッチ・LLM・規則・主な数値）")
    show = ["局面", "ノッチ", "llm", "rule", "current_speed", "dist_to_stop_limit", "forward_clear_remaining_time",
            "signal_speed", "dwell_elapsed", "sched_dep_remaining", "headway_deviation", "dispatch_type"]
    show = [c for c in show if c in d.columns]
    out = d.sort_values(["局面", "状態", "ノッチ"])
    print(out[show].round(2).to_string(index=False))

    bad = d[(d["diff"].abs() > TOL) | d["矛盾"]]
    if len(bad):
        print(f"\n0.25を超えて外れた行・矛盾の判定に当たる行（{len(bad)} 行）")
        for _, r in bad.sort_values(["局面", "状態"]).iterrows():
            print(f"- [{r['局面']}] {r['ノッチ']}  LLM {r['llm']:.2f} / 規則 {r['rule']:.2f}"
                  f"{'（矛盾: ' + r['矛盾の理由'] + '）' if r['矛盾'] else ''}  {r['run_id']}")
            print(f"    理由: {str(r.get('reason', ''))[:300]}")
    if len(best):
        nb = best[~best["一致"]]
        if len(nb):
            print(f"\n最も高いノッチが規則と違う状態（{len(nb)} 状態）")
            print(nb.to_string(index=False))
    path = os.path.join(os.path.dirname(a.path), "v8の確認_比較.csv")
    d.drop(columns=[c for c in ("_src",) if c in d.columns]).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\n→ {path}")


if __name__ == "__main__":
    main()
