# -*- coding: utf-8 -*-
"""
LLM評価の**最適な並列数**を実測するベンチマーク。

`evaluate_csv_with_llm_ymulti.py --workers N` の N をいくつにすると
全体の所要時間が最短になるかは、**LLM APIサーバ側の同時処理能力**で決まる。
クライアント側は I/O 待ちなのでスレッドを増やすコストはほぼ無い。
自前サーバ（vLLM等）はリクエストをバッチにまとめて処理するため、
並列数を上げるとある点まではスループットが伸び、
それを超えると1件あたりの応答時間だけが伸びてスループットは頭打ちになる。
その折れ点を実測で見つけるのがこのスクリプトの目的。

同じ行を各並列数で投げ直して比較するので、行ごとの難易度の差は結果に影響しない。

使い方:
    uv run python bench_llm_workers_ymulti.py                      # 既定（1,2,4,8並列 × 8行）
    uv run python bench_llm_workers_ymulti.py --workers 1 2 4 8 16
    uv run python bench_llm_workers_ymulti.py --rows 12
"""
import os
import csv
import glob
import time
import argparse
import statistics
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

import config_ymulti as CFG
import prompt_ymulti as PY
import evaluate_csv_with_llm_ymulti as RUNNER

load_dotenv()


def load_sample_rows(in_dir, n):
    """評価用CSVから等間隔にn行を抜き出す（走行中・停車中が混ざるようにする）"""
    rows = []
    for p in sorted(glob.glob(os.path.join(in_dir, "*.csv"))):
        with open(p, encoding="utf-8-sig") as f:
            rows += list(csv.DictReader(f))
    if not rows:
        raise FileNotFoundError(f"'{in_dir}' にCSVがありません。")
    step = max(1, len(rows) // n)
    return [rows[i * step] for i in range(n)]


def run_once(prompt):
    t = time.perf_counter()
    try:
        RUNNER._call_once(prompt)
        return time.perf_counter() - t, None
    except Exception as e:
        return time.perf_counter() - t, f"{type(e).__name__}: {e}"


def bench(prompts, workers):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_once, prompts))
    wall = time.perf_counter() - t0
    lat = [r[0] for r in results if r[1] is None]
    errs = [r[1] for r in results if r[1] is not None]
    lat_mean = statistics.mean(lat) if lat else float("nan")
    return {
        "workers": workers,
        "wall": wall,
        "n": len(prompts),
        # 実測の壁時計スループット。件数が並列数の倍数でないと「最後の波が埋まらない」ぶん
        # 過小に出る（例: 6件を8並列で流すと1波しか流れず、壁時計＝1件の最大応答時間になる）。
        "throughput_wall": len(lat) / wall if wall > 0 else 0.0,
        # 定常スループット = 並列数 ÷ 1件あたりの平均応答時間。
        # 全行を流し続けたときに実際に効くのはこちら。数千行を処理する本番の見積りに使う。
        "throughput_steady": workers / lat_mean if lat and lat_mean > 0 else 0.0,
        "lat_mean": lat_mean,
        "lat_max": max(lat) if lat else float("nan"),
        "errors": errs,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="LLM評価の最適な並列数を実測する")
    ap.add_argument("--in-dir", default=CFG.EVAL_CSV_DIR)
    ap.add_argument("--rows", type=int, default=8, help="1条件あたりの送信件数")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8],
                    help="試す並列数のリスト")
    ap.add_argument("--total", type=int, default=None,
                    help="所要時間の見積りに使う総行数（既定は評価用CSVの実行数）")
    a = ap.parse_args(argv)

    rows = load_sample_rows(a.in_dir, a.rows)
    prompts = [PY.build_prompt(RUNNER.row_to_features(r)) for r in rows]
    total_rows = a.total
    if total_rows is None:
        total_rows = sum(1 for p in sorted(glob.glob(os.path.join(a.in_dir, "*.csv")))
                         for _ in csv.DictReader(open(p, encoding="utf-8-sig")))

    print(f"=== LLM評価の並列数ベンチマーク ===")
    print(f"  URL   : {os.getenv('LLM_API_URL')}")
    print(f"  モデル: {RUNNER.MODEL}")
    print(f"  1条件あたり {a.rows} 件 / プロンプト平均 {sum(len(p) for p in prompts)//len(prompts)} 文字")
    print(f"  評価対象の総行数: {total_rows} 行\n")
    print(f"  {'並列':>4} {'実測所要':>9} {'1件平均':>9} {'1件最大':>9} "
          f"{'定常スループット':>16} {'全'+str(total_rows)+'行の見積り':>18}  エラー")
    print("  " + "-" * 86)

    results = []
    for w in a.workers:
        r = bench(prompts, w)
        results.append(r)
        ts = r["throughput_steady"]
        eta = total_rows / ts / 3600.0 if ts > 0 else float("inf")
        print(f"  {w:>4} {r['wall']:>8.1f}s {r['lat_mean']:>8.2f}s {r['lat_max']:>8.2f}s "
              f"{ts:>13.4f} 件/秒 {eta:>15.1f} 時間  {len(r['errors'])}")
        for e in r["errors"][:2]:
            print(f"        ! {e[:110]}")

    ok = [r for r in results if r["throughput_steady"] > 0]
    if not ok:
        print("\n  すべて失敗しました。.env の LLM_API_URL / LLM_API_KEY を確認してください。")
        return 1
    base = next((r for r in ok if r["workers"] == 1), ok[0])
    print(f"\n  ※ 1件あたりの平均応答時間が並列数を上げても変わらない間は、"
          f"サーバに余力がある（＝並列数に比例して速くなる）。")
    print(f"  ※ 「実測所要」は件数({a.rows})が並列数の倍数でないと最後の波が埋まらず過小に出る。"
          f"本番の見積りには定常スループットを使うこと。")

    # 「並列数を r 倍にして定常スループットが 1+(r-1)*0.35 倍未満」になった手前を推奨値とする
    rec = ok[-1]["workers"]
    for prev, cur in zip(ok, ok[1:]):
        gain = cur["throughput_steady"] / prev["throughput_steady"]
        ratio = cur["workers"] / prev["workers"]
        if gain < 1 + (ratio - 1) * 0.35:
            rec = prev["workers"]
            break
    best = max(ok, key=lambda r: r["throughput_steady"])
    print(f"\n  定常スループット最大: {best['workers']} 並列"
          f"（{best['throughput_steady']:.4f} 件/秒 = 1並列の "
          f"{best['throughput_steady']/base['throughput_steady']:.2f} 倍 / "
          f"1件あたり {best['lat_mean']:.0f} 秒）")
    print(f"  推奨: **{rec} 並列**（これ以上増やしても伸びが鈍り、1件あたりの待ち時間だけ伸びる）")
    long = [r for r in ok if r["lat_max"] > 120.0]
    if long:
        print(f"  注意: 並列 {[r['workers'] for r in long]} では1件の最大応答時間が "
              f"evaluate_csv_with_llm_ymulti.py のタイムアウト(300秒)に近づく。"
              f"タイムアウトすると同じ行を投げ直すことになり、かえって遅くなる。")
    print(f"\n  → 実行例: uv run python evaluate_csv_with_llm_ymulti.py --workers {rec}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
