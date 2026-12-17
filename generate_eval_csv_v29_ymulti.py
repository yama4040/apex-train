# -*- coding: utf-8 -*-
"""
v29（駅間停車防止と遅延回復が重なる局面は、遅れの取り戻しより駅間停車防止〔団子運転の帯〕を優先する）の LLM 評価用CSV
（2026-11-27・利用者の判断・docs_マルチエージェント_設計.md §18.14）。写し v29_staging のコード（規則・プロンプト v29）で作る。

利用者の判断（11/27）:「信号に当たる場合（先行列車がまだ先の駅についていない場合など）があれば、早めに惰行することとしましょう。
これはymultiにおけるテストケース21と同様な目安が良いと思います。…信号現示に当たる可能性があるときは駅間に停車することを避けるように
上記のルールを適用しましょう」「基本は所定の30秒のままでよいです。突発的遅延を観測したら、その時点で惰行に移る、先行列車が出発したら
状況に応じて再加速するといったところは既存と変わらずにお願いします」

作り:
  今の学習データ（train_reward_csv_direct_Yamagata_ext5）のうち、v29 で基準が変わった行（prompt_versions_ymulti.changed_in_v29:
  重なる局面〔stop_forecast_ymulti.rec_overlap〕で LLM が遅延回復を選んだ走行中の行）を、元の鍵のまま書く（作り直しで古いラベルと置き換わる）。
  行の世代は、ファイル名の評価済みの置き場（refresh_train_data_ymulti.SOURCES）から引く。
出力:
  評価用csv_Yamagata_v29_試し/00_試し評価.csv … ノッチごとに TRIAL 行（まずこれだけ評価して、帯を優先した値になるかを確かめる）
  評価用csv_Yamagata_v29/01_基準変更_v29.csv  … 残りの行

  cd /home/haru1/apex-train/v29_staging
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v29_ymulti.py
"""
import argparse
import contextlib
import csv
import glob
import io
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YMULTI_ROUTE", "ext5")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
TRAIN_DIR = "train_reward_csv_direct_Yamagata_ext5"
TRIAL = 8          # ノッチ（力行・惰行・制動）ごと


def _write(rows, path, cols):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({c: (json.dumps(r.get(c, ""), ensure_ascii=False) if isinstance(r.get(c, ""), (dict, list)) else r.get(c, ""))
                         for c in cols})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out-dir", default="評価用csv_Yamagata_v29")
    ap.add_argument("--trial-dir", default="評価用csv_Yamagata_v29_試し")
    a = ap.parse_args()
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import config_ymulti as CFG
        import reward_features_ymulti as rf
        import rule_reward_ymulti as RR
        import prompt_ymulti as PY
        import prompt_versions_ymulti as PV
        import refresh_train_data_ymulti as RT
    assert CFG.ROUTE == "ext5" and PY.PROMPT_VERSION == "v29" and RR.v29_overlap_band(), (CFG.ROUTE, PY.PROMPT_VERSION)
    gen_of = dict(RT.SOURCES)
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, TRAIN_DIR, "*.csv"))):
        m = re.match(r"^snap__(.+?)__\d+rows\.csv$", os.path.basename(path))
        gen = gen_of.get(m.group(1)) if m else None
        df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
        hit = PV.changed_in_v29(df, gen)
        for _, r in df[hit.values].iterrows():
            raw = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.to_dict().items()}
            raw["cov_stratum"] = f"基準変更_v29|{gen}"
            raw["_new_rule"] = RR.evaluate(dict(raw))
            raw["_file"] = os.path.basename(path)
            rows.append(raw)
    rng = random.Random(a.seed)
    by = {}
    for k, r in enumerate(rows):
        by.setdefault(str(r.get("current_notch"))[:2], []).append(k)
    trial = set()
    for notch, ks in sorted(by.items()):
        rng.shuffle(ks)
        trial |= set(ks[:TRIAL])
    cols = list(rf.RAW_COLS) + [c for c in ("episode_result", "fail_avoidable", "mode", "reward", "reason") if c in rows[0]] + ["cov_stratum"]
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.trial_dir, exist_ok=True)
    tr = [r for k, r in enumerate(rows) if k in trial]
    mn = [r for k, r in enumerate(rows) if k not in trial]
    _write(tr, os.path.join(a.trial_dir, "00_試し評価.csv"), cols)
    _write(mn, os.path.join(a.out_dir, "01_基準変更_v29.csv"), cols)
    for name, part in (("試し", tr), ("本評価", mn)):
        d = pd.DataFrame([{"ノッチ": str(r.get("current_notch"))[:2], "旧ラベル": pd.to_numeric(r.get("reward"), errors="coerce"),
                           "v29の規則": r["_new_rule"], "世代": r["cov_stratum"].split("|")[1]} for r in part])
        print(f"{name}: {len(part)} 行\n" + d.groupby("ノッチ").agg(n=("v29の規則", "size"), 旧ラベル=("旧ラベル", "mean"),
                                                                 v29の規則=("v29の規則", "mean")).round(3).to_string()
              + "\n世代: " + d["世代"].value_counts().to_dict().__repr__(), flush=True)
    print(f"出力: {os.path.join(a.trial_dir, '00_試し評価.csv')}・{os.path.join(a.out_dir, '01_基準変更_v29.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
