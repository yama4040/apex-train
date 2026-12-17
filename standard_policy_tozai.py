# -*- coding: utf-8 -*-
"""
東西線（`*_tozai` 系）の**標準運転**（標準運転曲線に沿った運転）の操作（2026-10-24・設計メモ §10.60）。山形の standard_policy_ymulti と同じ役目。

  走行中 … 駅の制動曲線に乗ったら止まるまで制動。標準運転曲線どおりに走っている（v_std との差 1.5km/h 以内）ならその地点の
            標準運転曲線のノッチ（動的計画法で引いた力行・惰行・制動）をそのまま使う。ずれていれば v_std（＋offset）に寄せる:
            下回ったら力行・上回って惰行では落ちない（下り勾配など）なら制動・それ以外は惰行
  停車中 … 駅の標準停車時間（stay_a_time）を過ぎ、かつダイヤの発車時刻（仮の時刻表）になったら発車
  禁止された行動は制動（制動も禁止なら許される行動）に置き換える（CBTC・駅・ATC の先読み）
"""
import config_tozai as CFG
import required_speed_tozai as rsm
from actions import Actions

C, P, B = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
V_MIN_KMH = 8.0
BAND_KMH = 0.5
REPLAY_BAND_KMH = 1.5
_CODE = {"P1": P, "C": C, "B1": B}


def brake_needed(env, margin_m=0.5):
    arr = env.arrival_station["position"]
    return rsm.station_stop_distance_m(env.speed, arr) >= (arr - env.position) * 1000.0 - margin_m


def dwell_ready(env):
    """停車中に発車してよいか（標準停車を過ぎ、ダイヤの発車時刻になった）。"""
    k = env.dwell_station_index
    dt = CFG.DWELL_TIME_STEP
    dep = env.sched_departure[k] if k is not None else None
    return env.dwell_elapsed + dt >= CFG.std_dwell(k) and (dep is None or env.t + dt >= dep - 1e-9)


def follow_action(env, st, offset=0.0):
    if env.is_dwelling:
        st["braking"] = False
        return P if dwell_ready(env) else B
    if st.get("braking") or brake_needed(env):
        st["braking"] = True
        return B
    vt = env.v_std_table
    v_std = vt.v_std(env.section, env.position)
    v = env.speed
    if offset == 0.0 and abs(v - v_std) <= REPLAY_BAND_KMH and v_std > V_MIN_KMH:
        return _CODE[vt.notch(env.section, env.position)]
    tgt = max(v_std + offset, V_MIN_KMH)
    if v < tgt - BAND_KMH:
        return P
    if v > tgt + 1.0 and rsm.coast_accel(env.position, v) > -0.3:
        return B
    return C


def safe(env, a):
    f = env.forbidden_action
    if f[a]:
        a = B if not f[B] else [i for i in range(3) if not f[i]][0]
    return a
