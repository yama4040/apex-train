# -*- coding: utf-8 -*-
"""
東西線（`*_tozai` 系）の先行列車の走行表を作る（2026-10-24・設計メモ §10.60）。山形の generate_forward_train_ymulti と同じ形
（1秒ごとの time・position・speed・action。位置は内部座標〔東陽町=0〕）。

先行は東陽町を時刻0に発車し、木場〜九段下の各駅に標準停車時間（stay_a_time）だけ止まり、九段下を出たあとは仮想の線路
（九段下から F_RUNOFF_KM 先まで。平坦・九段下の現示のまま）を走り去る。停車時間を変えた先行は、環境の reset(forward_dwell=…) で作る。

走り方（kind）:
  std            … 標準運転（標準運転曲線どおり。standard_policy_tozai と同じ）
  coast{V}       … V km/h まで力行して惰行（惰行ポイント方式。上り勾配で V−12km/h〔25km/h 以上〕を下回ったら V まで力行し直す）
  slow{V1}to{V2} … 先行の団子（さらに前の列車に詰まっている）: V1 まで力行して惰行し、V2 前後（±2km/h）を保つ
どれも ATC の先読みの線−1km/h を超えない（超えそうなら制動）・駅の制動曲線に当たったら止まるまで制動。

出力: input/f_train_tozai/<kind>_std.csv

使い方:
  uv run python generate_forward_train_tozai.py            # 全パターン
"""
import os
import csv
import argparse

import config_tozai as CFG
import required_speed_tozai as rsm
from actions import Actions
from train_tozai import TrainTozai, get_vstd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, CFG.F_TRAIN_DIR)
CONTROL_DT = 0.01
DECIDE_DT = 0.5                     # ノッチを決め直す周期[秒]（駅の制動・ATC の線は 0.01秒ごとに見る）
KINDS = ["std"] + [f"coast{v}" for v in (35, 40, 45, 50, 55)] + ["slow45to35", "slow50to40", "slow55to45"]
C, P, B = Actions.coasting, Actions.acceleration, Actions.deceleration
_CODE = {"P1": P, "C": C, "B1": B}


def _decide(kind, x, v, sec, st):
    """走行中のノッチ（駅の制動・ATC の線の制動は呼び出し側で先に当てる）。"""
    if kind == "std":
        vt = get_vstd()
        v_std = vt.v_std(sec, x)
        if abs(v - v_std) <= 1.5 and v_std > 8.0:
            return _CODE[vt.notch(sec, x)]
        return P if v < max(v_std, 8.0) - 0.5 else (B if v > v_std + 1.0 and rsm.coast_accel(x, v) > -0.3 else C)
    if kind.startswith("coast"):
        V = float(kind[5:])
        if not st.get("cruised"):
            if v >= V - 0.2:
                st["cruised"] = True
                return C
            return P
        if v < max(V - 12.0, 25.0):
            st["cruised"] = False
            return P
        return C
    if kind.startswith("slow"):
        v1, v2 = (float(t) for t in kind[4:].split("to"))
        if not st.get("cruised"):
            if v >= v1 - 0.2:
                st["cruised"] = True
                return C
            return P
        if v < v2 - 2.0:
            return P
        if v > v2 + 4.0:
            return B
        if st.get("last") == P and v < v2 + 2.0:
            return P
        return C
    raise ValueError(kind)


def generate(kind, path):
    stations = [s["position"] for s in CFG.STATIONS] + [CFG.STATIONS[-1]["position"] + CFG.F_RUNOFF_KM]
    dwell = [CFG.std_dwell(k) for k in range(len(CFG.STATIONS))]
    tr = TrainTozai(stations[1], stations[0], 0.0)
    t, nxt, rows = 0.0, 1, []
    st, braking, dwell_left, last_decide, notch = {}, False, 0.0, -1.0, P
    next_rec = 0.0
    while t <= CFG.F_TOTAL_SECONDS + 1e-9:
        x, v = tr.position, tr.speed
        if t + 1e-9 >= next_rec:
            rows.append((int(round(t)), x, v, notch))
            next_rec += 1.0
        if dwell_left > 0.0:
            dwell_left -= CONTROL_DT
            notch = B
            t += CONTROL_DT
            if dwell_left <= 1e-9:
                st, braking, last_decide = {}, False, -1.0
            continue
        if nxt >= len(stations):
            t += CONTROL_DT
            continue
        stop = stations[nxt]
        bc = rsm.get_brake_curve(stop)
        if not braking and v >= bc.speed_at(x):
            braking = True
        sec = min(nxt - 1, CFG.N_SECTIONS - 1)
        if braking:
            notch = B
        elif v > rsm.atc_pattern_speed(x) - 0.5:
            notch = B
        elif t - last_decide >= DECIDE_DT - 1e-9:
            last_decide = t
            notch = _decide(kind, x, v, sec, st)
            if notch == P and v > rsm.atc_pattern_speed(x) - 1.5:
                notch = C
            st["last"] = notch
        tr.step(notch, CONTROL_DT)
        t += CONTROL_DT
        if braking and (tr.speed <= 1e-6 or tr.position >= stop):
            tr.set_states(0.0, stop)
            nxt += 1
            if nxt < len(stations):
                tr.TARGET_STATION = stations[nxt]
                dwell_left = dwell[nxt - 1] if nxt - 1 < len(dwell) else 0.0
            braking = False
            notch = B
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "position", "speed", "action"])
        for tt, x, v, a in rows:
            w.writerow([tt, f"{x:.6f}", f"{v:.4f}", f"Actions.{Actions(a).name}"])
    return rows


def summarize(kind, rows):
    """各駅の着・発の時刻（標準ダイヤとの差）と駅での停止位置を返す。"""
    arr = CFG.scheduled_arrival_times()
    out = []
    for k, s in enumerate(CFG.STATIONS[1:], start=1):
        stopped = [tt for tt, x, v, a in rows if abs(x - s["position"]) < 0.0005 and v < 0.5]
        if stopped:
            out.append(f"{s['name_ja']} 着{stopped[0]:4d}s（{stopped[0] - arr[k]:+4.0f}）")
    return " / ".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="東西線の先行列車の走行表を作る")
    ap.add_argument("--kinds", nargs="*", default=KINDS)
    a = ap.parse_args(argv)
    for kind in a.kinds:
        path = os.path.join(OUT_DIR, f"{kind}_std.csv")
        rows = generate(kind, path)
        print(f"  {kind:<11} → {os.path.relpath(path, BASE_DIR)}  {len(rows)} 行  {summarize(kind, rows)}")
    return 0


if __name__ == "__main__":
    main()
