# -*- coding: utf-8 -*-
"""
**標準運転**（v_std に沿った運転）の操作を返す共通部品（2026-10-07・設計メモ §10.29）。

車間の標準票（`headway_table_ymulti.py`）と報酬の健全性チェック（`check_reward_sanity_ymulti.py`）は、
どちらも「標準運転で走ったとき」を基準にする。両者が別々に書いた運転を使っていたため、標準票の基準の
自列車が「定速保持速度まで力行→あとは惰行」で v_std より遅く走り、v_std に沿って走ると
「後ろが詰まっている」と誤判定されていた（後続が定時でも区間1で乖離 ＋55〜＋94秒）。ここに一本化する。

    走行中  … 制動曲線に乗ったら止まるまで制動。それ以外は v_std（下限8km/h）−0.5km/h を下回ったら力行、
               上回ったら惰行（定速保持は力行と惰行の繰り返しになる）
    停車中  … 標準停車時間（30秒）で発車
    禁止された行動は制動（制動も禁止なら許される行動）に置き換える（CBTC・過走の先読み）
"""
import config_ymulti as CFG
import required_speed_ymulti as rsm
from actions import Actions

C, P, B = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
V_MIN_KMH = 8.0          # 出発直後は v_std が0なので、この速度までは力行する
BAND_KMH = 0.5           # 定速保持の幅（v_std − 0.5 を下回ったら力行）


def brake_needed(env, margin_m=0.5):
    """駅にちょうど止まる制動曲線に乗ったか（逆積分した制動距離で判定）。"""
    arr = env.arrival_station["position"]
    return rsm.station_stop_distance_m(env.speed, arr) >= (arr - env.position) * 1000.0 - margin_m


def follow_action(env, st, offset=0.0):
    """標準運転の操作。`st` は呼び出し側が持つ状態の辞書（制動を始めたかを覚える）。
    offset は v_std からのずれ（健全性チェックの「速すぎ」「遅すぎ」に使う）。"""
    if env.is_dwelling:
        st["braking"] = False
        if CFG.LINE == "tozai":
            # 【2026-11-20 東西線】駅ごとの標準停車で、ダイヤの発車時刻より前には出ない
            k = env.dwell_station_index
            ok = env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.std_dwell(k)
            dep = env.sched_departure[k] if k is not None and k < len(env.sched_departure) else None
            if dep is not None:
                ok = ok and env.t + CFG.DWELL_TIME_STEP >= dep - 1e-9
            return P if ok else B
        return P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B
    if st.get("braking") or brake_needed(env):
        st["braking"] = True
        return B
    tgt = max(env.v_std_table.v_std(env.section, env.position) + offset, V_MIN_KMH)
    if CFG.LINE == "tozai":
        # 【2026-11-20 東西線】標準運転曲線（動的計画法）は ±35‰ で区間の途中の制動・再力行を使う。v_std の近くでは曲線のノッチに従い、
        # 速すぎて惰行でも落ちない（下り勾配）なら制動する（10/24 の generate_forward_train_tozai の std と同じ）
        v_std = env.v_std_table.v_std(env.section, env.position) + offset
        if abs(env.speed - v_std) <= 1.5 and v_std > V_MIN_KMH:
            return {"P1": P, "C": C, "B1": B}[env.v_std_table.notch(env.section, env.position)]
        if env.speed > v_std + 1.0 and rsm.coast_accel(env.position, env.speed) > -0.3:
            return B
    return P if env.speed < tgt - BAND_KMH else C


def safe(env, a):
    """禁止された行動を置き換える（制動 → 許される行動）。"""
    f = env.forbidden_action
    if f[a]:
        a = B if not f[B] else [i for i in range(3) if not f[i]][0]
    return a
