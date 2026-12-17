# -*- coding: utf-8 -*-
"""
報酬NN の穴を埋める評価用CSV（v22 のまま・2026-11-15・利用者の依頼「報酬の穴については、評価データを追加して、LLMによる評価を開始してください」・設計メモ §10.112）。

11/15 の分析（設計メモ §10.111・`data_ymulti/20261114220352_split/分析_20261115/` の README 6.）で見つかった報酬NN（本番＝v22 種3）の穴を埋める:
  - 先行が自列車の次駅（蚕桑）に止まっている間に、ノッチオフ速度の上端（45km/h）を超える 48km/h 前後の力行を報酬NN が 0.96 と付ける
    （規則 0.10・学習データの LLM ラベル 0.19。この組み合わせの学習データは27行しかない。test10〜12・17・18 の区間1）
  - 先行の発車直後に 24km/h・駅の158m 手前を惰行で入る歩で、報酬NN が力行 0.1（規則 0.9）（test18 区間0）
  ほか、今の学習（v22）の DQN が通る状態で、LLM が規則どおりに付ける局面なのに報酬NN が外れる状態。

generate_eval_csv_v20d_ymulti.py（その3）の部品をそのまま使い、次だけ差し替える:
  1. 穴を判定する報酬NN は本番（v22 種3・今の学習データ〔v22 まで〕で学習したもの）
  2. DQN の再生は今の学習 `20261114220352_split`（v22）の8サイクル
  3. 「LLM が規則どおりか」を見る最近の世代を v20・v22 にする（v21 の行は 11/12 の作り直しで学習データから外れている）
  4. 古い世代のラベルの評価し直し（03）は作らない（既定 --n03 0）

学習中の DQN のワーカーが本体のモジュールを読み直すので、山形のモジュールは読むだけ（GPU も使わない）。

出力: 評価用csv_Yamagata_v22b/（01 テストケースごとの穴・02 局面ごとの穴）と 参考/

    cd /home/haru1/apex-train
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v22b_ymulti.py --plan              # 表と件数だけ（候補は coverage_ymulti/candidates_v22b.pkl）
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v22b_ymulti.py --reuse-candidates  # 書き出す
    uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v22b --out-dir 評価済ログ_Yamagata_v22b --dry-run
    uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v22b --out-dir 評価済ログ_Yamagata_v22b --workers 3 --resume --verbose
"""
import os
import sys

# 穴を判定する報酬NN は本番（import より前に決める。config_ymulti が読む）
os.environ.setdefault("YMULTI_REWARD_NN_DIR", "")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import generate_eval_csv_v20c_ymulti as G20C
import generate_eval_csv_v20d_ymulti as G20D
import config_ymulti as CFG

G20C.RECENT = ("v20", "v22")
G20D.OUT_DIR = "評価用csv_Yamagata_v22b"
G20D.DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261114220352_split")
G20D.DQN_CYCLES_DEFAULT = (21100, 21300, 23300, 23900, 24100, 24300, 24500, 24700)
G20D.CAND_PATH = os.path.join("coverage_ymulti", "candidates_v22b.pkl")

_rows_from = G20D.rows_from


def rows_from(job, k, trial, stratum, fno):
    rows = _rows_from(job, k, trial, stratum, fno)
    for r in rows:
        r["run_id"] = r["run_id"].replace("v20d_", "v22b_", 1)
    return rows


G20D.rows_from = rows_from


if __name__ == "__main__":
    if "--n03" not in sys.argv:
        sys.argv += ["--n03", "0"]
    print(f"穴を判定する報酬NN: {CFG.REWARD_NN_DIR or '本番（v22 種3）'}・DQN: {G20D.DQN_RUN_DEFAULT} {G20D.DQN_CYCLES_DEFAULT}", flush=True)
    G20D.main()
