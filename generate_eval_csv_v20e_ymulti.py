# -*- coding: utf-8 -*-
"""
報酬NN の穴を埋める評価用CSV その4（2026-11-11 夜・利用者の依頼・設計メモ §10.100）。**プロンプト・規則は v20 のまま**。

利用者の依頼（11/11）: 「現状の学習状況を見て、追加でLLMに評価をさせる必要のある状況があれば、評価用スクリプトを出力して、
LLMによる評価を開始してください。」

generate_eval_csv_v20d_ymulti.py（その3）をそのまま使い、次の3点だけ差し替える。
  1. 穴を判定する報酬NN を **v20d 種1**（`reward_nn_v20d_ymulti_seed1/`・今の学習データ〔v20d まで〕で学習したもの）にする。
     本番（v20c 種2）は v20d の評価を学習していないので、本番で判定すると v20d で評価済みの穴まで選び直してしまう。
     次に報酬NN を学習し直すときに残る穴（＝今のデータでは埋まっていない穴）だけを拾うため。
  2. DQN の再生は今の学習 `20261110225957_split`（案1）の8サイクル（失敗がまとまって出たサイクル 21,200・22,400 と、
     失敗のない 23,800・24,100 などを混ぜる）。指令のあと大きく遅れた遅延回復・先行の発車後の再加速・白兎の手前の減速など、
     前の学習では通らなかった状態を含む。
  3. 学習データ置き場のうち v21（作業用の写しの規則・短い操作のあとで続けた歩の上限0.5）の行は、v20 の規則と比べる表から外す。

学習中の DQN のワーカーが1000サイクルごとに本体のモジュールを読み直すので、山形のモジュールは読むだけ（GPU も使わない）。
報酬NN の置き場は環境変数 YMULTI_REWARD_NN_DIR でこのプロセスの中だけ切り替える（学習中の DQN には効かない）。

出力: 評価用csv_Yamagata_v20e/（01 テストケースごとの穴・02 局面ごとの穴・03 古い世代のラベル）と 参考/

    cd /home/haru1/apex-train
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20e_ymulti.py --plan              # 表と件数だけ（候補は coverage_ymulti/candidates_v20e.pkl）
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20e_ymulti.py --reuse-candidates  # 書き出す
    uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v20e --out-dir 評価済ログ_Yamagata_v20e --dry-run
    uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v20e --out-dir 評価済ログ_Yamagata_v20e --workers 3 --resume --verbose
"""
import os
import sys

# 穴を判定する報酬NN（import より前に決める。config_ymulti が読む）
os.environ.setdefault("YMULTI_REWARD_NN_DIR", "reward_nn_v20d_ymulti_seed1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import generate_eval_csv_v20c_ymulti as G20C
import generate_eval_csv_v20d_ymulti as G20D
import config_ymulti as CFG

V21_PREFIX = "snap__評価済ログ_Yamagata_v21"

G20D.OUT_DIR = "評価用csv_Yamagata_v20e"
G20D.DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261110225957_split")
G20D.DQN_CYCLES_DEFAULT = (20000, 21200, 21800, 22400, 23000, 23800, 24100, 24400)
G20D.CAND_PATH = os.path.join("coverage_ymulti", "candidates_v20e.pkl")

_label_table = G20C.label_table


def label_table(workers):
    """学習データの表から v21（写しの規則）の行を外す（v20 の規則と比べるため）。行の番号（index）はそのまま"""
    d, a = _label_table(workers)
    keep = ~d["_f"].astype(str).str.startswith(V21_PREFIX)
    print(f"  学習データ {len(d):,} 行のうち v21 の行 {int((~keep).sum()):,} を v20 の規則との比べから外します", flush=True)
    d = d[keep]
    return d, a[a.index.isin(d.index)]


G20C.label_table = label_table

_rows_from = G20D.rows_from


def rows_from(job, k, trial, stratum, fno):
    rows = _rows_from(job, k, trial, stratum, fno)
    for r in rows:
        r["run_id"] = r["run_id"].replace("v20d_", "v20e_", 1)
    return rows


G20D.rows_from = rows_from


if __name__ == "__main__":
    nn_dir = CFG.REWARD_NN_DIR or "（本番の名前）"
    if not os.path.isdir(CFG.REWARD_NN_DIR or "."):
        sys.exit(f"報酬NN のフォルダがありません: {nn_dir}")
    print(f"穴を判定する報酬NN: {nn_dir}", flush=True)
    G20D.main()
