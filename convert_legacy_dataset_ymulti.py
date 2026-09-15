# -*- coding: utf-8 -*-
"""
既存（単一区間・羽前成田→白兎）のLLM評価済みデータセットを、
複数駅間版（`*_ymulti`）の状態スキーマへ変換する。

【なぜ変換が要るのか】
既存の `train_reward_csv_direct/` は `reward_features.py`（53次元）の世代で作られており、
`reward_features_ymulti.RAW_COLS`（54列）のうち **26列が存在しない**。
そのまま `train_reward_csv_direct_Yamagata/` にコピーすると、
`engineer_features()` は欠損キーを既定値で埋めるため**黙って壊れた特徴量**になる。

    v_std           = 0    → v_std_deviation が「現在速度そのもの」になる（例: +47.4）
    coast_reachable = 0    → 全行が「惰行では駅に届かない」扱いになる
    power_accel     = 0    → 勾配の効きが消える

既存データは 39,348 行あり、新規データ（6,959 行）の 5.7 倍なので、
この壊れた特徴量が学習データの 85% を占めることになる。

【何を復元できるか】
対象区間が既知（羽前成田 21.112 → 白兎 23.29 km・区間index 0）なので、
`dist_to_next_station` から位置を逆算でき、そこから物理量をすべて再計算できる。

    position            = 白兎 − dist_to_next_station        （逆算）
    v_std / v_std_deviation                                  （standard_curve_ymulti の表）
    coast_accel / power_accel                                （required_speed_ymulti）
    coast_reachable / coast_arrival_speed                    （required_speed_ymulti.coast_probe）
    delta_stop          = dist_to_next_station − req_stop_dist
    stations_remaining / total_remaining_* / total_delay     （単一区間なので次駅＝終着）
    is_dwelling / dwell_* / time_to_stop_limit               （走行中のみのデータなので0）
    dispatch_*                                               （指令なし）

【近似が入るもの（利用時に留意）】
    forward_dwell_elapsed … 旧データは「標準停車を超えた分」しか持たないため、
                             超過>0 のとき 標準停車30秒＋超過 で近似する。

【ラベルの世代について — 最重要】
**特徴量は復元できるが、reward ラベルは旧プロンプトで付けられたものである。**
新プロンプトとは以下が違う。

    ・通常運転モードの基準が required_speed → **v_std**
    ・CBTC停止限界が先行の先頭から50m → **70m**（列車長20mを織り込んだ）
    ・惰行到達可能性・ちんたら運転の明示規則・指令交信が**新規に追加**

ラベル世代の混在は本プロジェクトで過去にラベル矛盾の実害を出している。
`--check-labels` で、変換後の行を**新プロンプトで再評価**して旧ラベルとの一致度を測れる。
一致度が低ければ、混ぜずに使うか、再ラベル付けすること。

使い方:
    uv run python convert_legacy_dataset_ymulti.py --dry-run       # 変換せず統計だけ見る
    uv run python convert_legacy_dataset_ymulti.py                 # 変換して出力
    uv run python convert_legacy_dataset_ymulti.py --check-labels 16   # 新プロンプトで再評価して比較
"""
import os
import csv
import glob
import argparse

import numpy as np
import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf
import required_speed_ymulti as rsm
from standard_curve_ymulti import VStdTable

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_DIR = "train_reward_csv_direct"
OUT_DIR = CFG.TRAIN_CSV_DIR
OUT_NAME = "legacy_uzen-narita_shirousagi.csv"

# 既存データが走っていた区間（apex2.py の Tester は env.reset(11, ...) 固定）
SECTION = 0
DEPARTURE_KM = 21.112      # 羽前成田
ARRIVAL_KM = 23.29         # 白兎
SECTION_LEN_M = (ARRIVAL_KM - DEPARTURE_KM) * 1000.0   # 2178 m
# 逆算した位置が区間外になる行は捨てる（別区間・別条件のデータが混ざっているため）
OUT_OF_SECTION_TOL_M = 20.0


def _f(v, d=0.0):
    try:
        x = float(v)
        return d if np.isnan(x) else x
    except (TypeError, ValueError):
        return d


def load_legacy(in_dir):
    """既存CSVを読み込む。`退避_*` サブディレクトリは対象外（旧基準として隔離済み）。"""
    files = sorted(glob.glob(os.path.join(in_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"'{in_dir}' にCSVがありません。")
    dfs = []
    for p in files:
        d = pd.read_csv(p, encoding="utf-8-sig")
        if "reward" not in d.columns or "dist_to_next_station" not in d.columns:
            continue
        d["_src"] = os.path.basename(p)
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True), len(files)


def convert(df, vstd, verbose=True):
    """既存の行を ymulti の RAW_COLS スキーマへ変換する。"""
    out_rows = []
    dropped_range = 0
    dropped_reward = 0
    mode_kept = mode_changed = 0

    for i, src in enumerate(df.to_dict("records")):
        dist_m = _f(src.get("dist_to_next_station"))
        # 位置の逆算。区間外の行は物理量を再計算できないので捨てる
        if dist_m > SECTION_LEN_M + OUT_OF_SECTION_TOL_M or dist_m < -OUT_OF_SECTION_TOL_M:
            dropped_range += 1
            continue
        rw = src.get("reward")
        try:
            rw = float(rw)
        except (TypeError, ValueError):
            dropped_reward += 1
            continue
        if not (0.0 <= rw <= 1.0):
            dropped_reward += 1
            continue

        pos = ARRIVAL_KM - dist_m / 1000.0
        speed = _f(src.get("current_speed"))
        req_stop = _f(src.get("req_stop_dist"))
        observed = _f(src.get("forward_observed_delay"))
        v_std = vstd.v_std(SECTION, pos)
        reachable, coast_v = rsm.coast_probe(pos, speed, ARRIVAL_KM)

        r = {
            "run_id": f"legacy_{os.path.splitext(str(src.get('_src','')))[0]}",
            "time": _f(src.get("time")),
            "section": SECTION,
            "position": pos,
            "phase": str(src.get("phase", "")),
            "current_notch": str(src.get("current_notch", "")),
            "holding_time": _f(src.get("holding_time")),
            "prev_notch": str(src.get("prev_notch", "")),
            "prev_notch_duration": _f(src.get("prev_notch_duration")),
            "current_speed": speed,
            "speed_limit": _f(src.get("speed_limit")),
            "signal_speed": _f(src.get("signal_speed")),
            "required_speed": _f(src.get("required_speed")),
            "target_speed_no_stop": _f(src.get("target_speed_no_stop"), _f(src.get("required_speed"))),
            # --- ここから復元 ---
            "v_std": v_std,
            "v_std_deviation": speed - v_std,
            "dist_to_next_station": dist_m,
            "time_to_next_station": _f(src.get("time_to_next_station")),
            "req_stop_dist": req_stop,
            "delta_stop": dist_m - req_stop,
            "current_gradient": _f(src.get("current_gradient")),
            "coast_accel": rsm.coast_accel(pos, speed),
            "power_accel": rsm.power_accel(pos, speed),
            "next_limit_info": str(src.get("next_limit_info", "この先制限速度なし")),
            "next_gradient_info": str(src.get("next_gradient_info", "この先目立った勾配なし")),
            "coast_reachable": 1.0 if reachable else 0.0,
            "coast_arrival_speed": coast_v,
            "delay": _f(src.get("delay")),
            # 単一区間のデータなので、次駅＝終着駅。通算＝この駅間そのもの。
            "total_delay": _f(src.get("delay")),
            "stations_remaining": 1,
            "total_remaining_distance": dist_m,
            "total_remaining_time": _f(src.get("time_to_next_station")),
            # 走行中のみのデータなので停車フェーズの列は既定値
            "is_dwelling": 0.0,
            "dwell_elapsed": 0.0,
            "dwell_min": CFG.DWELL_MIN,
            "dwell_max": CFG.DWELL_MAX,
            "dwell_over_std": 0.0,
            "time_to_stop_limit": 0.0,
            "forward_info": str(src.get("forward_info", "先行列車なし")),
            "forward_train_delay": _f(src.get("forward_train_delay")),
            "standard_headway": _f(src.get("standard_headway")),
            "forward_clear_remaining_time": _f(src.get("forward_clear_remaining_time")),
            "forward_observed_delay": observed,
            # 旧データは「標準停車を超えた分」しか持たない。超過があるなら標準30秒＋超過で近似する。
            "forward_dwell_elapsed": (CFG.STD_DWELL + observed) if observed > 0 else 0.0,
            "forward_departed_next": str(src.get("forward_departed_next", "") or ""),
            "backward_info": "後続列車なし",
            # 指令交信は旧データには存在しない
            "dispatch_info": "指令なし",
            "dispatch_type": "none",
            "dispatch_station_ahead": -1.0,
            "dispatch_elapsed": 0.0,
            "dispatch_expected_dwell": 0.0,
            "reward": rw,
            "reason": str(src.get("reason", "")),
        }
        # モードは実行時と同じルールで決め直す。
        # 旧データのモードはLLMが判定したもので、実行時の decide_mode() と食い違うと
        # 「学習時のone-hot ≠ 実行時のone-hot」になる（§10.5.2 で実測した問題と同じ）。
        old_mode = str(src.get("mode", "") or "normal")
        r["mode"] = rf.decide_mode(r)
        if r["mode"] == old_mode:
            mode_kept += 1
        else:
            mode_changed += 1
        out_rows.append(r)

    if verbose:
        print(f"  変換 {len(out_rows)} 行 / 除外 {dropped_range} 行（区間外）"
              f" + {dropped_reward} 行（reward不正）")
        tot = mode_kept + mode_changed
        if tot:
            print(f"  モード再判定: 旧ラベルと一致 {mode_kept} 行 / 変更 {mode_changed} 行"
                  f"（{mode_changed/tot*100:.1f}%）")
    return out_rows


def check_labels(rows, n):
    """変換した行を**新プロンプトで再評価**し、旧ラベルとの一致度を測る。"""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from dotenv import load_dotenv
    load_dotenv()
    import prompt_ymulti as PY
    import evaluate_csv_with_llm_ymulti as R

    step = max(1, len(rows) // n)
    sample = [rows[i * step] for i in range(n)]
    prompts = [PY.build_prompt(R.row_to_features({k: str(v) for k, v in r.items()}))
               for r in sample]

    def call(pr):
        for a in range(3):
            try:
                return R._parse_json(R._call_once(pr)), None
            except Exception as e:
                if a == 2:
                    return None, str(e)
                time.sleep(3)

    print(f"\n=== 旧ラベル vs 新プロンプトの再評価（{len(sample)} 行・4並列）===")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(call, prompts))
    print(f"  完了 {time.time()-t0:.0f} 秒\n")
    print(f"  {'旧':>5}{'新':>6}{'差':>7}  {'mode':<16} phase / ノッチ")
    print("  " + "-" * 84)
    diffs = []
    for r, (d, err) in zip(sample, outs):
        if err:
            print(f"  失敗: {err[:60]}")
            continue
        new = float(d.get("reward"))
        old = float(r["reward"])
        diffs.append(new - old)
        print(f"  {old:>5.1f}{new:>6.1f}{new-old:>+7.1f}  {r['mode']:<16} "
              f"{r['phase'][:18]} / {r['current_notch']}")
    if diffs:
        a = np.array(diffs)
        print("  " + "-" * 84)
        print(f"  平均差 {a.mean():+.3f} / MAE {np.abs(a).mean():.3f} / "
              f"|差|>0.3 の割合 {(np.abs(a) > 0.3).mean()*100:.0f}%")
        print(f"\n  判断の目安: MAE が 0.15 未満なら混ぜてよい。0.3 超なら世代が違いすぎるので"
              f"混ぜず、再ラベル付けするか新データのみで学習すること。")
    return diffs


def main(argv=None):
    ap = argparse.ArgumentParser(description="既存データセットを複数駅間版のスキーマへ変換する")
    ap.add_argument("--in-dir", default=IN_DIR)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--out-name", default=OUT_NAME)
    ap.add_argument("--dry-run", action="store_true", help="書き出さず統計だけ表示する")
    ap.add_argument("--check-labels", type=int, default=0, metavar="N",
                    help="変換後のN行を新プロンプトで再評価し、旧ラベルとの一致度を測る（APIを使う）")
    a = ap.parse_args(argv)

    df, nfiles = load_legacy(a.in_dir)
    print(f"=== 既存データセットの変換 ===")
    print(f"  入力: {a.in_dir}/  {nfiles} ファイル / {len(df)} 行")
    print(f"  区間: 羽前成田({DEPARTURE_KM}) → 白兎({ARRIVAL_KM}) = {SECTION_LEN_M:.0f} m")

    vstd = VStdTable()
    rows = convert(df, vstd)
    if not rows:
        print("  変換できる行がありません。")
        return 1

    # 復元した特徴量の妥当性を確認する
    arr = {k: np.array([r[k] for r in rows], dtype=float)
           for k in ("v_std", "v_std_deviation", "coast_accel", "power_accel",
                     "coast_reachable", "position")}
    print(f"\n  復元した特徴量の範囲")
    print(f"    position        {arr['position'].min():.4f} 〜 {arr['position'].max():.4f} km")
    print(f"    v_std           {arr['v_std'].min():.1f} 〜 {arr['v_std'].max():.1f} km/h")
    print(f"    v_std_deviation {arr['v_std_deviation'].min():+.1f} 〜 {arr['v_std_deviation'].max():+.1f} km/h")
    print(f"    coast_accel     {arr['coast_accel'].min():+.3f} 〜 {arr['coast_accel'].max():+.3f} km/h/s")
    print(f"    power_accel     {arr['power_accel'].min():+.3f} 〜 {arr['power_accel'].max():+.3f} km/h/s")
    print(f"    coast_reachable 届く {int(arr['coast_reachable'].sum())} 行 / "
          f"届かない {int((1-arr['coast_reachable']).sum())} 行")
    from collections import Counter
    print(f"    モード分布      {dict(Counter(r['mode'] for r in rows))}")

    if a.check_labels:
        check_labels(rows, a.check_labels)

    if a.dry_run:
        print("\n  [dry-run] 書き出しは行いません。")
        return 0

    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, a.out_name)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rf.RAW_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in rf.RAW_COLS})
    print(f"\n  → {path}  ({len(rows)} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
