# -*- coding: utf-8 -*-
"""
知識を与えたプロンプトの変種 K0〜K3 の試験の結果を比べる（2026-10-16）。

`run_knowledge_experiment_ymulti.py` が書いた 評価済ログ_Yamagata_knowledge_<K>/ を読み、同じ行（run_id・time）どうしを並べて、
局面（kx_stratum）ごとに次を出す。状態（kx_group）は同じ状態の全ノッチの組（走行中3つ・駅停車中2つ）。

    ・K0 との差         … 行ごとの |reward − K0 の reward| の平均
    ・最良のノッチ       … 状態ごとに reward が最も高いノッチが K0 と同じ割合（同点はどれかが重なれば同じとする）
    ・重んじたモード     … LLM が選んだモード（llm_mode）が K0 と同じ割合、状態の全ノッチでモードがそろう割合
    ・ルール報酬との差   … |reward − ルール報酬（rule_reward_ymulti）|。数値の規則にどれだけ沿っているか
    ・K3 の normal       … 前後に列車がいて遅延回復だけが成立している行で、K3 が normal を選んだ割合
    ・K0 の評価し直しのばらつき … 元のラベルが v7（K0 と同じプロンプト）の行で |K0 − 元のラベル|。
                                    変種の差がこれより大きいかで、知識の効果を見分ける

出力: 評価済ログ_Yamagata_knowledge_比較/（行ごと・状態ごと・局面ごとのCSV）。評価の途中でも、評価済みの行だけで集計する。

使い方:
    uv run python compare_knowledge_variants_ymulti.py
    uv run python compare_knowledge_variants_ymulti.py --variants K0 K3
"""
import os
import argparse

import numpy as np
import pandas as pd

import evaluate_csv_with_llm_ymulti as EV
import prompt_knowledge_ymulti as PK
import rule_reward_ymulti as RR

OUT_PREFIX = "評価済ログ_Yamagata_knowledge_"
OUT_NAME = "llm_evaluated_dataset_ymulti.csv"
KEY = ["run_id", "time"]


def load(prefix, k):
    p = os.path.join(f"{prefix}{k}", OUT_NAME)
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
    return d.drop_duplicates(KEY, keep="last")


def main():
    ap = argparse.ArgumentParser(description="知識を与えたプロンプトの変種 K0〜K3 の試験の結果を比べる")
    ap.add_argument("--out-prefix", default=OUT_PREFIX)
    ap.add_argument("--variants", nargs="+", default=["K0", "K1", "K2", "K3"])
    ap.add_argument("--save-dir", default=None, help="集計の書き出し先（既定: <out-prefix>比較）")
    a = ap.parse_args()
    save = a.save_dir or f"{a.out_prefix}比較"
    vs = [k for k in a.variants if load(a.out_prefix, k) is not None]
    if "K0" not in vs:
        print("K0 の評価結果がありません（比べる基準が無い）。")
        return
    data = {k: load(a.out_prefix, k) for k in vs}

    # ---- 行ごとに並べる（K0 で評価済みの行が基準）----
    base = data["K0"].copy()
    keep = KEY + ["kx_group", "kx_stratum", "kx_old_reward", "kx_old_source", "current_notch", "is_dwelling"]
    wide = base[keep].copy()
    for k in vs:
        d = data[k][KEY + ["reward", "llm_mode", "reason"]].rename(
            columns={"reward": f"r_{k}", "llm_mode": f"m_{k}", "reason": f"why_{k}"})
        wide = wide.merge(d, on=KEY, how="left")
    for k in vs:
        wide[f"r_{k}"] = pd.to_numeric(wide[f"r_{k}"], errors="coerce")
    # ルール報酬（数値の規則）と、K3 で normal を選べる行か
    rule, k3_choice = [], []
    for r in base.to_dict("records"):
        f = EV.row_to_features(r)
        rule.append(RR.evaluate(f))
        k3_choice.append(PK.rush_recovery_choice(f))
    wide["r_rule"] = rule
    wide["k3_normal_ok"] = k3_choice
    wide["old"] = pd.to_numeric(wide["kx_old_reward"], errors="coerce")
    wide["old_v7"] = wide["kx_old_source"].str.contains("（v7）")
    os.makedirs(save, exist_ok=True)
    wide.to_csv(os.path.join(save, "行ごと.csv"), index=False, encoding="utf-8-sig")

    # ---- 状態ごと（最良のノッチ・モードのそろい方）----
    grows = []
    for g, d in wide.groupby("kx_group"):
        row = {"kx_group": g, "kx_stratum": d["kx_stratum"].iloc[0], "ノッチの数": len(d)}
        for k in vs:
            r = d[f"r_{k}"]
            if r.isna().any():
                row[f"best_{k}"] = None
                row[f"same_mode_{k}"] = None
                continue
            row[f"best_{k}"] = "・".join(sorted(d.loc[r == r.max(), "current_notch"].str[:2]))
            row[f"same_mode_{k}"] = d[f"m_{k}"].nunique() == 1
        r = d["r_rule"]
        row["best_rule"] = "・".join(sorted(d.loc[r == r.max(), "current_notch"].str[:2]))
        grows.append(row)
    grp = pd.DataFrame(grows)
    grp.to_csv(os.path.join(save, "状態ごと.csv"), index=False, encoding="utf-8-sig")

    def best_agree(x, y):
        if x is None or y is None or (isinstance(x, float) and np.isnan(x)) or (isinstance(y, float) and np.isnan(y)):
            return np.nan
        return float(bool(set(str(x).split("・")) & set(str(y).split("・"))))

    # ---- 局面ごと ----
    out = []
    for s, d in list(wide.groupby("kx_stratum")) + [("全体", wide)]:
        gd = grp if s == "全体" else grp[grp["kx_stratum"] == s]
        row = {"局面": s, "状態": d["kx_group"].nunique(), "行": len(d)}
        for k in vs:
            ok = d[f"r_{k}"].notna()
            row[f"{k} 評価済み"] = int(ok.sum())
            row[f"{k} 平均"] = d.loc[ok, f"r_{k}"].mean()
            row[f"{k} ルールとの差"] = (d.loc[ok, f"r_{k}"] - d.loc[ok, "r_rule"]).abs().mean()
            row[f"{k} 状態内でモードがそろう"] = gd[f"same_mode_{k}"].dropna().astype(float).mean()
            if k != "K0":
                both = ok & d["r_K0"].notna()
                row[f"{k} K0との差"] = (d.loc[both, f"r_{k}"] - d.loc[both, "r_K0"]).abs().mean()
                row[f"{k} モードがK0と同じ"] = (d.loc[both, f"m_{k}"] == d.loc[both, "m_K0"]).mean()
                row[f"{k} 最良のノッチがK0と同じ"] = np.nanmean([best_agree(x, y) for x, y in zip(gd[f"best_{k}"], gd["best_K0"])]) \
                    if len(gd) else np.nan
        v7 = d["old_v7"] & d["r_K0"].notna() & d["old"].notna()
        row["K0の評価し直しのばらつき"] = (d.loc[v7, "r_K0"] - d.loc[v7, "old"]).abs().mean()
        if "K3" in vs:
            m = d["k3_normal_ok"] & d["m_K3"].ne("")
            row["K3がnormalを選んだ"] = (d.loc[m, "m_K3"] == "normal").mean() if m.any() else np.nan
        out.append(row)
    summ = pd.DataFrame(out)
    summ.to_csv(os.path.join(save, "局面ごと.csv"), index=False, encoding="utf-8-sig")

    # ---- 表示 ----
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    show = ["局面", "状態"] + [f"{k} 評価済み" for k in vs] + [c for k in vs if k != "K0"
                                                         for c in (f"{k} K0との差", f"{k} 最良のノッチがK0と同じ", f"{k} モードがK0と同じ")]
    show += ["K0の評価し直しのばらつき"] + (["K3がnormalを選んだ"] if "K3" in vs else [])
    print(summ[show].round(2).to_string(index=False))
    print("\nルールとの差（|reward − ルール報酬|の平均）・状態内でモードがそろう割合:")
    print(summ[["局面"] + [f"{k} ルールとの差" for k in vs] + [f"{k} 状態内でモードがそろう" for k in vs]].round(2).to_string(index=False))
    print(f"\n→ {save}/（行ごと.csv・状態ごと.csv・局面ごと.csv）")


if __name__ == "__main__":
    main()
