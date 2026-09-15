# -*- coding: utf-8 -*-
"""評価済みCSVの `mode` 列を現在の `decide_mode()` で振り直す（設計メモ §10.14）。

【なぜ要るか】
    運転モードは**LLMに判定させず Python 側で確定させ、評価ランナーがCSVに上書きする**
    仕組みになっている（学習時のone-hotと実行時のone-hotを構造的に一致させるため）。
    したがって `decide_mode()` を変更したら、**過去に評価したCSVの mode 列も振り直さないと
    学習時と実行時がずれる**。

    2026-09-11 に遅延回復モードの判定を「required_speed の飽和」から
    「total_delay による実遅延」へ変えた結果、手元の学習データの **37.6%（20,207行）**が
    旧判定のままになっていた（ほぼ全てが delay_recovery → normal）。

    **ラベル（reward）は作り直す必要が無い**。モードは状態から決まる値であって
    LLMの評価対象ではないため、mode 列だけを振り直せばよい。

【使い方】
    uv run python recompute_mode_ymulti.py --dry-run    # 変化する行数を数えるだけ
    uv run python recompute_mode_ymulti.py              # 振り直し（元データは自動バックアップ）
    uv run python recompute_mode_ymulti.py --dir 評価済ログ_Yamagata_dqn
"""

import argparse
import datetime
import glob
import os
import shutil
from collections import Counter

import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf


def main(argv=None):
    ap = argparse.ArgumentParser(description="評価済みCSVの mode 列を現在の decide_mode で振り直す")
    ap.add_argument("--dir", default=CFG.TRAIN_CSV_DIR)
    ap.add_argument("--backup-dir", default=None, help="既定: <dir>_modebackup_YYYYmmdd_HHMM")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(a.dir, "*.csv")))
    if not files:
        raise SystemExit(f"CSVがありません: {a.dir}")
    print(f"=== mode 列の振り直し ===\n  対象: {a.dir}（{len(files)} ファイル）\n")
    print(f"  {'ファイル':<36}{'全行':>7}{'変化':>7}{'割合':>8}  内訳")
    print("  " + "-" * 86)
    plan, tot, ch_tot = [], 0, 0
    allchg = Counter()
    for p in files:
        d = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        if "mode" not in d.columns:
            print(f"  {os.path.basename(p):<36} mode列なし・対象外"); continue
        new = [rf.decide_mode(r) for r in d.to_dict("records")]
        old = d["mode"].astype(str).values
        chg = [(o, n) for o, n in zip(old, new) if o != n]
        allchg.update(chg)
        tot += len(d); ch_tot += len(chg)
        detail = " / ".join(f"{o}→{n}:{c}" for (o, n), c in Counter(chg).most_common(3))
        print(f"  {os.path.basename(p):<36}{len(d):7d}{len(chg):7d}{len(chg)/max(len(d),1)*100:7.1f}%  {detail}")
        plan.append((p, d, new))
    print("  " + "-" * 86)
    print(f"  合計 {tot} 行中 {ch_tot} 行（{ch_tot/max(tot,1)*100:.1f}%）が変化")
    print("\n  変化の内訳（全体）:")
    for (o, n), c in allchg.most_common():
        print(f"    {o:<16} → {n:<16} {c:6d}")
    if a.dry_run:
        print("\n  --dry-run のため書き換えていません。")
        return 0

    backup = a.backup_dir or (a.dir + "_modebackup_" + datetime.datetime.now().strftime("%Y%m%d_%H%M"))
    shutil.copytree(a.dir, backup)
    print(f"\n  元データを {backup} に控えました")
    for p, d, new in plan:
        d["mode"] = new
        d.to_csv(p, index=False, encoding="utf-8-sig")
        print(f"  {os.path.basename(p)}: 書き換え完了")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
