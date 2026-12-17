# -*- coding: utf-8 -*-
"""
東西線（`YMULTI_ROUTE=tozai`・東陽町→日本橋の4区間）の**標準運転曲線**を、山形の表と同じ形で書き出す（2026-11-20・docs_東西線_設計.md §8 T3）。

10/24 の standard_curve_tozai.py（7区間・80〜140秒の仮の時刻表）と同じ解き方（3ノッチ・ATC 現示 −1km/h を超えない・動的計画法とパターン探索の
良い方〔best〕）で、運転時分だけを config_ymulti の東西線の値（8時台の型 100・110・165・60秒）に替えて解く。

出力: CFG.STANDARD_CURVE_DIR（standard_curve_ymulti_tozai/）
  v_std_<駅の番号>.csv           位置（内部の座標 km）ごとの標準運転曲線の速度・通過時刻・その地点のノッチ（1m おき。山形の v_std 表＋notch の列）
                                 → standard_curve_ymulti.VStdTable が読む（notch の列があれば notch()・accel_end() が使える）
  standard_curve_<駅の番号>.csv  走行記録（time・position・speed・action〔Actions の数。0=惰行・1=力行・2=制動〕）
                                 → reward_features_ymulti.std_accel_end が読む（最初の力行が終わる位置）
  <区間>_<発駅>_<着駅>.png       区間ごとの標準運転曲線（10/24 と同じ図）
  meta.json                      山形の meta.json と同じ形（路線・駅・運転時分・駅ごとの停車・ダイヤ・区間ごとの結果）

使い方（研究室の DQN の学習とは別の CPU で。動的計画法で1区間あたり数分）:
  cd /home/haru1/apex-train
  YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python standard_curve_tozai_ymulti.py
  YMULTI_ROUTE=tozai uv run python standard_curve_tozai_ymulti.py --section 2      # 門前仲町→茅場町だけ（表は全区間そろってから使う）
"""
import os
import sys
import csv
import json
import argparse

os.environ.setdefault("YMULTI_ROUTE", "tozai")

import config_ymulti as CFG                     # noqa: E402
from actions import Actions                     # noqa: E402

if CFG.LINE != "tozai":
    raise SystemExit(f"東西線の路線（YMULTI_ROUTE=tozai）で動かしてください（今は {CFG.ROUTE}）")

import standard_curve_tozai as SCT              # noqa: E402  10/24 の解き方（読むだけ）
import standard_curve_dp_tozai as DPM           # noqa: E402
import generate_standard_curve_multi as GSM     # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, CFG.STANDARD_CURVE_DIR)
_ACTION = {"P1": int(Actions.acceleration), "C": int(Actions.coasting), "B1": int(Actions.deceleration)}


def v_std_rows_with_notch(sol, res, step_m=1.0):
    """1m おきの (位置[内部 km], v_std, t_std, ノッチ)。ノッチは、その位置に着くまでに使っていたノッチ（走行記録の次の行）。"""
    import numpy as np
    rows = res["rows"]
    xs = np.array([r[1] for r in rows])
    grid = np.arange(sol.x0, sol.x1 + 1e-9, step_m / 1000.0)
    idx = np.clip(np.searchsorted(xs, grid, side="left"), 0, len(xs) - 1)
    out = []
    for (x, _km, v, t), i in zip(SCT.v_std_rows(sol, res, step_m), idx):
        out.append((x, v, t, rows[int(i)][3]))
    return out


def solve_section(sec, method, mu, atc_margin, quiet):
    """区間 sec（STATION_INDICES 上の位置）を CFG.RUNNING_TIMES[sec] 秒で解く。戻り値 (sol, res, 採用した解き方, 比較, v_hold, 最短)"""
    sol = SCT.StandardCurve3(SCT.LINE, CFG.STATION_INDICES[sec], atc_margin=atc_margin)
    sol.target_time = float(CFG.RUNNING_TIMES[sec])           # 8時台の型の運転時分（10/24 の表は駅の CSV の rt）
    tmin = SCT.min_running_time(sol)
    print(f"\n=== [{sec}] {SCT.ja(sol.dep['name'])} → {SCT.ja(sol.arr['name'])}  {sol.distance_km * 1000:.1f} m / 運転時分 {sol.target_time:.0f} 秒"
          f" / 最短 {tmin:.1f} 秒 / 上限 現示−{atc_margin:g} ===", flush=True)
    cands, vh = {}, None
    if method in ("best", "pattern"):
        try:
            cands["pattern"], vh = sol.optimize(verbose=not quiet)
        except RuntimeError as e:
            print(f"  ✗ パターン探索: {e}")
            cands["pattern"] = None
    if method in ("best", "dp"):
        dp = DPM.TimeDP(sol)
        dp.check_physics()
        cands["dp"] = dp.optimize(mu=mu, verbose=not quiet)
        if cands["dp"] is None:
            print("  ✗ 動的計画法: 運転時分に間に合う運転曲線が見つかりません")
    chosen = SCT.choose(sol, cands, mu)
    if chosen is None:
        raise RuntimeError(f"区間{sec}: 運転時分 {sol.target_time:.0f} 秒に間に合う運転曲線が見つかりません")
    for k, r in cands.items():
        if r is None:
            continue
        sm = SCT.summarize(sol, r)
        print(f"  {'→ 採用 ' if k == chosen else '   比較 '}{SCT.METHOD_JA[k]:<6}: 到着 {r['time']:6.2f} 秒 / 停止位置誤差 {sm['stop_error_m']:+.3f} m"
              f" / 力行仕事 {sm['energy_kJ_per_t']:6.1f} kJ/t / ノッチ切替 {r['changes']:2d} 回 / 5秒未満の相 {sm['short_phases']}"
              f"（ノコギリ {sm['sawtooth']}）/ 最高 {sm['v_max']:.1f} km/h / 現示との差の最大 {sm['max_over_atc_kmh']:+.1f}", flush=True)
    alts = {k: r for k, r in cands.items() if k != chosen and r is not None}
    return sol, cands[chosen], chosen, alts, vh, tmin


def coast_point(rows):
    """走行記録から、最初に力行をやめる位置[km]とそのときの速度[km/h]（山形の標準運転曲線の「惰行開始点・定速保持の速度」に当たる値）"""
    for i in range(1, len(rows)):
        if rows[i][3] != "P1" and rows[i - 1][3] == "P1":
            return float(rows[i][1]), float(rows[i][2])
    return float(rows[-1][1]), float(max(r[2] for r in rows))


def write_section(sec, sol, res, method, alts, vh, tmin):
    idx = CFG.STATION_INDICES[sec]
    with open(os.path.join(OUT_DIR, f"v_std_{idx}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["position", "v_std", "t_std", "notch"])
        for x, v, t, n in v_std_rows_with_notch(sol, res):
            w.writerow([f"{x:.6f}", f"{v:.4f}", f"{t:.3f}", n])
    with open(os.path.join(OUT_DIR, f"standard_curve_{idx}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "position", "speed", "action"])
        for r in res["rows"]:
            w.writerow([f"{r[0]:.3f}", f"{r[1]:.6f}", f"{r[2]:.4f}", _ACTION[r[3]]])
    base = f"{sec}_{SCT.ja(sol.dep['name'])}_{SCT.ja(sol.arr['name'])}"
    dep0, arr0 = sol.dep, sol.arr
    sol.dep, sol.arr = {**dep0, "name": SCT.ja(dep0["name"])}, {**arr0, "name": SCT.ja(arr0["name"])}
    SCT.plot_section(sol, res, method, alts, os.path.join(OUT_DIR, base + ".png"), v_hold=vh)
    sol.dep, sol.arr = dep0, arr0
    sm = SCT.summarize(sol, res)
    cp, vh0 = coast_point(res["rows"])
    return {"section": sec, "departure_index": idx, "from": CFG.STATION_NAMES_JA[idx],
            # 山形の meta と同じ鍵（generate_eval_csv_ymulti の走らせ方が使う）: 最初に力行をやめる位置[km]とそのときの速度[km/h]
            "coast_position": cp, "v_hold_first": vh0,
            "to": CFG.STATION_NAMES_JA[CFG.STATION_INDICES[sec + 1]],
            "start_position": sol.x0, "end_position": sol.x1, "distance_m": round(sol.distance_km * 1000, 1),
            "target_time": sol.target_time, "min_time": round(tmin, 2) if tmin else None, "method": method,
            "v_hold": vh if method == "pattern" else vh0, "accel_end_m": None, **sm}


def main(argv=None):
    ap = argparse.ArgumentParser(description="東西線（東陽町→日本橋・8時台の運転時分）の標準運転曲線を山形の表の形で書く")
    ap.add_argument("--section", type=int, default=None, help="区間（0=東陽町→木場 … 3=茅場町→日本橋。省略で全区間）")
    ap.add_argument("--method", choices=("best", "dp", "pattern"), default="best")
    ap.add_argument("--mu", type=float, default=DPM.MU)
    ap.add_argument("--atc-margin", type=float, default=SCT.ATC_MARGIN)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    GSM.setup_japanese_font()
    os.makedirs(OUT_DIR, exist_ok=True)
    n = len(CFG.RUNNING_TIMES)
    secs = [a.section] if a.section is not None else list(range(n))
    metas = []
    for sec in secs:
        sol, res, method, alts, vh, tmin = solve_section(sec, a.method, a.mu, a.atc_margin, a.quiet)
        m = write_section(sec, sol, res, method, alts, vh, tmin)
        k = next((i for i in range(1, len(res["rows"])) if res["rows"][i][3] != res["rows"][0][3]), len(res["rows"]) - 1)
        m["accel_end_m"] = round((res["rows"][k][1] - sol.x0) * 1000.0, 1)
        metas.append(m)
    if a.section is None:
        meta = {"line": "東京メトロ東西線 B線（東陽町→日本橋）", "notches": 3, "atc_margin_kmh": a.atc_margin, "method": a.method,
                "station_indices": list(CFG.STATION_INDICES),
                "station_names": [CFG.STATION_NAMES_JA[i] for i in CFG.STATION_INDICES],
                "running_times": list(CFG.RUNNING_TIMES), "running_times_station_csv": list(CFG.RUNNING_TIMES_CSV),
                "std_dwell": [CFG.std_dwell(k) for k in range(n + 1)],
                "scheduled_arrival": CFG.scheduled_arrival_times(), "scheduled_departure": CFG.scheduled_departure_times(),
                "total_scheduled_time": CFG.total_scheduled_time(), "sections": metas}
        with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    print("\n================ まとめ ================")
    for m in metas:
        print(f"[{m['section']}] {m['from']}→{m['to']}: {m['distance_m']:.0f}m・運転時分 {m['target_time']:.0f}秒（最短 {m['min_time']}）"
              f"・到着 {m['arrival_time']:.1f}秒・最高 {m['v_max']:.1f}km/h・力行仕事 {m['energy_kJ_per_t']:.1f}kJ/t・切替 {m['notch_changes']}"
              f"・加速の終わり {m['accel_end_m']}m・{SCT.METHOD_JA[m['method']]}")
    print(f"→ {OUT_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
