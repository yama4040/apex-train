# -*- coding: utf-8 -*-
"""**DQNが実際に陥った局面**をLLM評価用CSVとして切り出す（設計メモ §10.12）。

【なぜ必要か】2026-09-11 の実測
    DQNが羽前成田→白兎でノコギリ運転に崩れた局面（巡航中に v_std を大きく下回ったまま
    力行⇔制動を1秒周期で繰り返す）について、学習データがほぼ空だった。

      セル（走行中）                  計   惰行            力行            制動
      巡航×v_std偏差 −40〜−20      219   146(0.22)     73(0.78)      0 ←制動が1行も無い
      巡航×v_std偏差 ≦−40         171    79(0.20)     87(0.78)      5(0.22)
      巡航×速度20km/h未満          287   121(0.19)    161(0.78)      5(0.22)
      巡航×ノコギリ                376   144(0.80)    222(0.67)     10(0.92) ←制動が高評価

    **DQNの失敗そのものに当たる「巡航中の制動」が0〜10行**しかなく、しかも巡航のノコギリは
    制動が平均0.92と高く付いている（プロンプトのノコギリ規則が効いていない）。
    報酬NNはこの領域を外挿するしかなく、Q学習の誤りを正す力が無い。

【このスクリプトの方針】
    合成方策で作るのではなく、**`data_ymulti/` のTester出力から実際の訪問状態を抜き出す**。
    Tester出力の先頭54列は `reward_features_ymulti.RAW_COLS` と完全一致するので、
    `mode`/`reward`/`reason` を空にすればそのままLLM評価用CSVになる。
    こうすると「LLMが評価する状態」と「DQNが実際に踏んだ状態」が構造的に一致する
    （合成方策では届かない領域が埋まる）。

    抽出は `(走行フェーズ × v_std偏差帯 × ノッチ × ノコギリか)` で層化し、
    **既存の学習データで薄いセルほど多く**割り当てる（`--target` 行を目標に不足分を埋める）。

【使い方】
    uv run python generate_eval_csv_from_dqn_ymulti.py --plan            # 不足セルの一覧だけ
    uv run python generate_eval_csv_from_dqn_ymulti.py                   # → 評価用csv_Yamagata_dqn/
    uv run python generate_eval_csv_from_dqn_ymulti.py --run data_ymulti/<run> --cycles 12000 18000

    生成後のLLM評価:
    uv run python evaluate_csv_with_llm_ymulti.py \
        --in-dir 評価用csv_Yamagata_dqn --out-dir 評価済ログ_Yamagata_dqn \
        --resume --workers 4 --verbose
"""

import argparse
import csv
import glob
import os
import re
from collections import defaultdict, Counter

import pandas as pd
import numpy as np

import reward_features_ymulti as rf

OUT_DIR_DEFAULT = "評価用csv_Yamagata_dqn"
TRAIN_DIR_DEFAULT = "train_reward_csv_direct_Yamagata"

# v_std からの偏差帯[km/h]。DQNが壊れているのは −40〜−10 の帯。
DEV_EDGES = [-40.0, -20.0, -10.0, 0.0, 10.0, 20.0]
DEV_LABELS = ["≦−40", "−40〜−20", "−20〜−10", "−10〜0", "0〜+10", "+10〜+20", ">+20"]
SAW_HOLD = 2.0          # ノコギリ判定: 保持時間・直前保持時間がともにこれ以下[秒]


def _bucket(v, edges, labels):
    for i, e in enumerate(edges):
        if v < e:
            return labels[i]
    return labels[-1]


def phase_short(p):
    p = str(p)
    for k in ("巡航", "次駅への減速", "駅出発直後", "制限速度区間", "駅停車完了", "駅停車中"):
        if p.startswith(k):
            return k
    return "その他"


def cell_of(row):
    """走行中の1行の層（セル）。停車中は None（停車は generate_eval_csv_dwell_ymulti.py の担当）。"""
    if float(row["is_dwelling"]) >= 0.5:
        return None
    notch = str(row["current_notch"])[:4]
    saw = (float(row["holding_time"]) <= SAW_HOLD
           and float(row["prev_notch_duration"]) <= SAW_HOLD)
    return (phase_short(row["phase"]),
            _bucket(float(row["v_std_deviation"]), DEV_EDGES, DEV_LABELS),
            notch, "ノコギリ" if saw else "-")


def load_existing_counts(train_dir, exclude=()):
    """既存の学習データのセル別件数を数える（薄いセルを優先するため）。

    `exclude` に含まれる文字列を名前に持つファイルは数えない。
    **旧プロンプト世代（legacy）は既定で除外する**（ラベルの意味が違うため、
    「既に足りている」と数えてしまうと必要なセルに割り当てが回らない）。
    """
    cnt = Counter()
    for p in glob.glob(os.path.join(train_dir, "*.csv")):
        if any(x in os.path.basename(p) for x in exclude):
            continue
        try:
            d = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        except Exception:
            continue
        need = ("is_dwelling", "current_notch", "holding_time", "prev_notch_duration",
                "v_std_deviation", "phase", "reward")
        if any(c not in d.columns for c in need):
            continue
        d = d[pd.to_numeric(d["reward"], errors="coerce").notna()]
        for c in ("is_dwelling", "holding_time", "prev_notch_duration", "v_std_deviation"):
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
        for _, r in d.iterrows():
            k = cell_of(r)
            if k:
                cnt[k] += 1
    return cnt


def collect_pool(run_dir, cycles, cases):
    """Tester出力から走行中の行を集める。戻り値: {セル: [(行のdict, 並べ替えキー)]}"""
    pool = defaultdict(list)
    files = []
    for p in sorted(glob.glob(os.path.join(run_dir, "*_*.csv"))):
        m = re.match(r"^(\d+)_(\d+)$", os.path.splitext(os.path.basename(p))[0])
        if not m:
            continue
        c, ci = int(m.group(1)), int(m.group(2))
        if cycles and c not in cycles:
            continue
        if cases is not None and ci not in cases:
            continue
        files.append((c, ci, p))
    for c, ci, p in files:
        d = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        if "is_dwelling" not in d.columns:
            continue
        for col in ("is_dwelling", "holding_time", "prev_notch_duration", "v_std_deviation"):
            d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0.0)
        run_id = f"dqn__{os.path.basename(run_dir)}__{c}_{ci}"
        for i, r in d.iterrows():
            k = cell_of(r)
            if k is None:
                continue
            row = {col: r[col] for col in rf.RAW_COLS if col in d.columns}
            row["run_id"] = run_id
            pool[k].append(row)
    return pool, len(files)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="DQNの走行ログから、学習データが薄い局面を抜き出してLLM評価用CSVを作る")
    ap.add_argument("--run", default=None, help="学習フォルダ（既定: data_ymulti/ の最新）")
    ap.add_argument("--cycles", nargs="*", type=int, default=None,
                    help="対象cycle（既定: 最新から --last 個）")
    ap.add_argument("--last", type=int, default=8, help="--cycles 省略時に使う直近cycle数（既定8）")
    ap.add_argument("--cases", nargs="*", type=int, default=None, help="対象テストケース番号")
    ap.add_argument("--target", type=int, default=80,
                    help="1セルあたりの目標行数。既存データとの不足分を埋める（既定80）")
    ap.add_argument("--cap", type=int, default=60, help="1セルから抜く行数の上限（既定60）")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--train-dir", default=TRAIN_DIR_DEFAULT)
    ap.add_argument("--count-legacy", action="store_true",
                    help="旧プロンプト世代(legacy)も『既存』として数える（既定は除外）")
    ap.add_argument("--plan", action="store_true", help="不足セルの一覧を出して終了")
    a = ap.parse_args(argv)

    run_dir = a.run or sorted(glob.glob("data_ymulti/*/"))[-1].rstrip("/")
    cycles = set(a.cycles) if a.cycles else None
    if cycles is None:
        avail = sorted({int(re.match(r"^(\d+)_(\d+)$", os.path.splitext(os.path.basename(p))[0]).group(1))
                        for p in glob.glob(os.path.join(run_dir, "*_*.csv"))
                        if re.match(r"^(\d+)_(\d+)$", os.path.splitext(os.path.basename(p))[0])})
        cycles = set(avail[-a.last:])
    print(f"=== DQNの走行ログからLLM評価用CSVを作る ===")
    print(f"  学習フォルダ: {run_dir}")
    print(f"  対象cycle: {sorted(cycles)}")

    print("  既存の学習データを走査中…")
    existing = load_existing_counts(a.train_dir, () if a.count_legacy else ("legacy",))
    pool, nfiles = collect_pool(run_dir, cycles, set(a.cases) if a.cases is not None else None)
    print(f"  Tester出力 {nfiles} ファイルから {sum(len(v) for v in pool.values())} 行を候補化"
          f"（{len(pool)} セル）")

    # 不足の大きいセルから配分する
    plan = []
    for k, rows in pool.items():
        have = existing.get(k, 0)
        need = max(0, a.target - have)
        take = min(len(rows), a.cap, need)
        plan.append((need, have, len(rows), take, k))
    plan.sort(key=lambda x: -x[0])

    print(f"\n  {'不足':>6}{'既存':>6}{'候補':>6}{'採用':>6}  セル（フェーズ / v_std偏差 / ノッチ / ノコギリ）")
    for need, have, navail, take, k in plan[:28]:
        if need == 0 and take == 0:
            continue
        print(f"  {need:6d}{have:6d}{navail:6d}{take:6d}  {k[0]:<8} {k[1]:<9} {k[2]:<5} {k[3]}")
    total = sum(p[3] for p in plan)
    print(f"\n  採用合計 {total} 行")
    if a.plan:
        return 0

    # 等間隔で抜く（同一エピソードの連続行が固まらないように）
    out_rows = []
    for need, have, navail, take, k in plan:
        if take <= 0:
            continue
        rows = pool[k]
        step = max(1, len(rows) // take)
        out_rows.extend(rows[::step][:take])

    os.makedirs(a.out_dir, exist_ok=True)
    by_file = defaultdict(list)
    for r in out_rows:
        by_file[phase_short(r["phase"])].append(r)
    for key, rows in sorted(by_file.items()):
        path = os.path.join(a.out_dir, f"ymulti_dqn_{key}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=rf.RAW_COLS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                o = {c: r.get(c, "") for c in rf.RAW_COLS}
                for c in rf.LLM_OUTPUT_COLS:
                    o[c] = ""          # mode / reward / reason はLLMが埋める
                w.writerow(o)
        print(f"  → {path}  {len(rows)} 行")
    print(f"\n合計 {len(out_rows)} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
