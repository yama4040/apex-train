# -*- coding: utf-8 -*-
"""
報酬の健全性チェック（DQNを回す前に必ず通す・2026-10-06・設計メモ §10.26）。

決まった走り方を報酬（本番の報酬NN、またはルール報酬）で採点し、DQNが最大化する**割引収益**を比べる。
標準運転（v_std追従＋制動曲線）が「速すぎ」「這う」「遅すぎ」より得になっていなければ、
DQNはその穴を突く（実測: 報酬NNの穴を突いてテストの到達が 37 → 28/38 に悪化した・§10.24〜10.25）。

    走り方
      標準        v_std に追従し、制動曲線に乗ったら止まるまで制動
      速すぎ      v_std＋5km/h に追従（それ以外は標準と同じ）
      遅すぎ      v_std−8km/h に追従
      這う100m    駅手前100mから 8km/h を力行⇔制動の入れ替えで保ち、3m手前から制動
      這う300m    同じことを駅手前300mから
      出発1秒惰行  出発直後に1秒だけ惰行し、あとは標準運転曲線どおり（加速区間は全力で力行）
      早すぎる惰行 惰行で駅に届くと分かった時点で惰行に移る
      標準曲線どおり 加速区間は全力で力行（速度が v_std にぴったり乗る）。v7 で正しい標準運転
      遅延回復の理想 遅延10秒以上で、今惰行しても定刻に着けるなら惰行、着けなければ必要速度まで（張り付いていれば
                    制限速度−6〜−2km/h の維持帯で）走る（2026-10-13 v7・利用者の判断）
    判定（区間ごと。**各区間は同じ出発状態から比べる**＝区間ごとのエピソードと同じ見方）
      区間0は羽前成田から、区間1は「標準運転で白兎を発車した瞬間」を保存して、どの走り方もそこから走らせる。
      【2026-10-07 修正】以前は通しで走らせて区間1の部分を比べていたため、区間0で這って遅れた走り方が
      区間1を遅延回復モード（力行が高評価）で始め、区間1の比較が出発状態の違いで歪んでいた。
      基準（いちばん得であるべき走り方）はシナリオの種類で決める（2026-10-13 v7。REFERENCE・CHECKS）
        遅れなし  基準＝標準と標準曲線どおりの大きい方 ≧ 速すぎ・遅すぎ・+1〜+3km/h・出発1秒惰行・早すぎる惰行・這う
        遅れあり  基準＝遅延回復の理想 ≧ 標準・標準曲線どおり・速すぎ・遅すぎ・+1〜+3km/h・出発1秒惰行・早すぎる惰行・這う
        先行が塞ぐ 基準＝標準と標準曲線どおりの大きい方 ≧ 這う
      【2026-10-20 v8】駅停車と再加速の比較を足した（区間の比較とは別の行。白兎に着いた瞬間・先行が発車した瞬間を保存して比べる）
        早着      白兎に20秒早く着いたところから蚕桑まで: ダイヤどおり（ダイヤの発車時刻まで待つ）≧ 早発（標準停車30秒で発車）
        再加速    先行が蚕桑に長く止まり、停止限界で待っていて先行が発車したところから蚕桑まで:
                  すぐ動き出す・4秒待って動き出す の大きい方 ≧ 動かない（信号が開通しても止まったまま＝以前の DQN の失敗）
      【2026-10-22 v11】先行の停車延長と指令の待ちの比較を足した（利用者の判断。保存した状態から蚕桑まで、または失敗まで）
        停車延長  先行が予告なく次駅に長く止まる（指令なし）。その区間の出発から:
                  這う（加速をやめて惰行・5km/h以下で目安の速度まで力行してまた惰行）≧ 標準（信号の速度まで力行し、
                  禁止されたら制動＝力行と制動の繰り返し）・惰行で駅間に止まる
        指令の待ち 指令で先行が長く止まり、実際の停車が指令の時間（目安）より120秒長い。当該駅の1つ手前の駅に着いたところから:
                  運転再開まで待つ（先行が当該駅を発車するまで待つ）≧ 目安で発車（指令の時間で見込んだ先行クリア残時間が
                  停止限界到達時間−30秒以下になったら発車＝v10 までの状況①の判断）
      【2026-10-23 v12】白兎を遅れて発車して遅延回復モードに入る比較を足した（10/22 の DQN が落ちた局所解・設計メモ §10.52）
        遅れて発車  白兎に着いたところから蚕桑まで: 発車予定（ダイヤの発車時刻と標準停車30秒の終わりの遅い方）に発車して標準運転
                  （標準・標準曲線どおりの大きい方）≧ 12秒・20秒遅れて発車して遅延回復の理想・12秒遅れて v_std＋5km/h。
                  後続なし・後続が定時・後続が120秒遅れ
      【2026-10-26 v13】先行が停車を延ばしたあと発車した直後の再加速の比較を足した（利用者の判断。設計メモ §10.62）
        再加速v13 先行が予告なく次駅に長く止まる間は v11 の理想どおりに這って近づき、先行が次駅を発車した瞬間から蚕桑まで:
                  目安の速度まで加速して惰行（v13 の理想）≧ 這い続ける（先行の発車後も惰行のまま。5km/h 以下で這う目安まで力行）・
                  加速しすぎ（制限速度−2km/h まで力行して制動で止まる）。標準運転（v_std に沿う）は参考に並べる

使い方:
    uv run python check_reward_sanity_ymulti.py               # 本番の報酬NNで判定
    uv run python check_reward_sanity_ymulti.py --reward rule # ルール報酬（プロンプトの下書き）で判定
    uv run python check_reward_sanity_ymulti.py --run data_ymulti/<run> --cycle <cycle>   # DQNの収益も並べる
終了コードは、すべて合格なら0、不合格があれば1。
"""
import os
import sys
import json
import argparse
import contextlib
import io

import numpy as np
import pandas as pd

import config_ymulti as CFG
import required_speed_ymulti as rsm
import rule_reward_ymulti as RR
from actions import Actions
from environment_ymulti import EnvironmentYMulti

C, P, B = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
GAMMA = 0.9975          # 1秒あたりの割引率（apex_ymulti の既定と同じ）
SCENARIOS = [           # (名前, reset引数, 種類) 種類: normal＝遅れなし / delay＝自列車が遅れている / other＝先行が塞ぐ
    ("Sim1_Normal", {}, "normal"),
    ("Sim5_Bwd0s", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 0.0}, "normal"),
    ("Sim2_EgoDelay15s", {"delay": 15.0}, "delay"),
    ("Sim2_EgoDelay30s", {"delay": 30.0}, "delay"),
    ("Sim2_EgoDelay60s", {"delay": 60.0}, "delay"),
    ("Sim3_v65_hw90_b30_c120", {"f_train_csv": CFG.f_train_csv(65, 30, 120), "headway": 90.0}, "other"),
]
# 【2026-10-20 v8】早着（自列車の出発を20秒早めて白兎に20秒早く着かせる）と、先行の発車後の再加速の比較
EARLY_SCENARIOS = [
    ("Sim1_早着20s", {"delay": -20.0}),
    ("Sim5_Bwd0s_早着20s", {"delay": -20.0, "f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 0.0}),
]
RESTART_SCENARIOS = [
    ("Sim3_v65_hw120_b30_c180", {"f_train_csv": CFG.f_train_csv(65, 30, 180), "headway": 120.0}),
    ("Sim3_v50_hw90_b30_c120", {"f_train_csv": CFG.f_train_csv(50, 30, 120), "headway": 90.0}),
]
# 【2026-10-22 v11】先行の突発的な停車延長（指令なし）。(名前, reset引数, 先行が停車を延ばす駅へ向かう自列車の区間)
OVERSTAY_SCENARIOS = [
    ("Sim3_v65_hw120_b30_c300", {"f_train_csv": CFG.f_train_csv(65, 30, 300), "headway": 120.0}, 1),
    ("Sim3_v65_hw120_b30_c420", {"f_train_csv": CFG.f_train_csv(65, 30, 420), "headway": 120.0}, 1),
    ("Sim3_v65_hw120_b300_c30", {"f_train_csv": CFG.f_train_csv(65, 300, 30), "headway": 120.0}, 0),
]
# 先行の延長が始まる前に自列車がもう停止限界で待っているシナリオ（出発間隔90秒など）は、どの走り方も同じ運転になるので入れない


def _dispatch_kw(dtype, station, shift):
    """指令で先行が長く止まり、実際の停車が指令の時間（目安）から shift 秒ずれるシナリオ（apex_ymulti の Sim6 と同じ）。"""
    kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(65, dtype, station), "headway": 120.0,
          "dispatch": {"type": dtype, "station": station},
          "forward_dwell": {station: CFG.DISPATCH_TYPES[dtype]["forward_dwell"] + shift}}
    if station == 1:
        kw["start_dwell"] = True
    return kw


# 【2026-10-23 v12】白兎を発車予定より遅れて発車し、遅延回復モード（遅れ10秒以上）に入る走り方と比べる
LATE_DEP_SCENARIOS = [
    ("Sim1_Normal", {}),
    ("Sim5_Bwd0s", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 0.0}),
    ("Sim5_Bwd120s", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 120.0}),
]
LATE_DEP_S = (12.0, 20.0)


# 【2026-10-23 利用者の判断】先行の団子（テストケース16〜18と同じ）。先行は50km/hで惰行して40km/h前後で走り続け、白兎・蚕桑に
# 30／45／60秒止まる。後続は定時。羽前成田の発車から蚕桑まで、早めに惰行して v_std より低く走る走り方（ルール貪欲）が、
# v_std に沿って走り先行に追いついて信号に止められる走り方より得かを確かめる
SLOWFWD_SCENARIOS = [(f"Sim3_slow50to40_hw90_d{d}_bwd0",
                      {"f_train_csv": CFG.f_train_slow_csv(50, 40), "headway": 90.0, "backward_delay": 0.0,
                       "forward_dwell": {1: float(d), 2: float(d)}}) for d in (30, 45, 60)]


# 【2026-10-30 v16・利用者の判断】駅間停車の見込みで速度を抑える走り方（v16 の理想＝slowfwd_experiment_ymulti.hybrid_policy:
# 利用者の帯〔50km/h 程度まで加速・30km/h 程度で力行し直す〕の上端を、先行の停車が60秒まで延びても止められない速度の上限で抑える）。
# 先行の団子（テストケース16〜18）と、先行が50km/h で惰行し出発間隔60秒で蚕桑に突発的な遅延0〜30秒（テストケース19〜21。標準運転で
# 駅間に24〜54秒止まる）。羽前成田の発車から蚕桑まで、v16 の理想・ルール貪欲の大きい方 ≧ 標準・v_std＋3・v_std−5
FC_SCENARIOS = list(SLOWFWD_SCENARIOS) + [(f"Sim3_v50_hw60_b30_c{c}", {"f_train_csv": CFG.f_train_csv(50, 30, c), "headway": 60.0})
                                          for c in (30, 45, 60)]


# 【2026-10-26 v13】先行が停車を延ばしたあと発車した直後の再加速。(名前, reset引数)。先行の団子の d45・d60 で、10/24 の DQN
# （20261024144417_split 34300）と同じ道筋を作る: 区間0は標準運転、白兎をダイヤより REACCEL_DEP_LATE_S 秒遅れて発車し、
# REACCEL_V_COAST km/h まで力行して惰行、先行が蚕桑で標準停車を過ぎても止まっている間は v11 の理想どおりに這う。
# 先行が蚕桑を発車して再加速の規則に当たった最初の歩から比べる（v11 の理想どおり標準運転で近づくと、先行の発車時には
# 停止限界〔駅の約70m手前〕で止まっていて、信号開通後の再加速〔確定値〕の局面になる）
REACCEL_SCENARIOS = [(n, kw) for n, kw in SLOWFWD_SCENARIOS[1:]]
REACCEL_DEP_LATE_S = 27.0
REACCEL_V_COAST = 48.0


# 実際の停車が目安より長いときだけ比べる（短いときは、先行が発車すると見込みも0になり、どちらの走り方も同じ時刻に発車する）
DISPATCH_HOLD_SCENARIOS = [
    ("Sim6_sick_st2_long", _dispatch_kw("sick", 2, 120.0)),
    ("Sim6_door_st1_long", _dispatch_kw("door", 1, 120.0)),
]


# 【2026-10-28 v14・利用者の判断】10/27 の DQN（20261027021528_split）が突いた3つの穴（設計メモ §10.63）
# ① 後続が迫っているのに駅手前を這う: 白兎で発車予定から W 秒待ち（後続が近づき乖離が正になる）、蚕桑の手前 V14_CRAWL_FROM_M から
#    惰行して5〜7km/h で這う走り方と、待ってから標準運転で走る走り方を比べる（v13 までは間隔調整で減速しすぎを当てず、這う惰行に0.95が付いた）。
#    開始点は DQN が惰行を始めた所（蚕桑の手前約950m・まだ上り勾配）。700m からでは下り勾配で速度が落ちず、這う走りにならなかった
V14_CRAWL_SCENARIOS = [
    ("Sim5_Bwd0s_白兎で100秒待つ", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 0.0}, 100.0),
    ("Sim5_Bwd120s_白兎で160秒待つ", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 120.0}, 160.0),
]
V14_CRAWL_FROM_M = 950.0
# ② 指令の先行が当該駅を発車したあとも待つ（後続あり）: 運転再開ですぐ発車 ≧ 運転再開から V14_WAIT_EXTRA_S 秒待って発車
V14_WAIT_SCENARIOS = [
    ("Sim5_Bwd0s_sick_st1", {"f_train_csv": CFG.f_train_csv_for_dispatch(65, "sick", 1), "headway": 120.0, "backward_delay": 0.0,
                             "start_dwell": True, "dispatch": {"type": "sick", "station": 1}}),
    ("Sim5_Bwd120s_door_st2", {"f_train_csv": CFG.f_train_csv_for_dispatch(65, "door", 2), "headway": 120.0, "backward_delay": 120.0,
                               "dispatch": {"type": "door", "station": 2}}),
]
V14_WAIT_EXTRA_S = 120.0
# ③ v_std を X km/h 上回るまで力行してから v_std−1km/h まで惰行する（繰り返し）。10/27 の DQN は通常運転の区間0で v_std＋3〜5km/h の惰行を
#    続け（報酬NN 0.89・規則0.8〜0.6）、白兎に11〜17秒早く着いて早発した
V14_OVER_SCENARIOS = [("Sim1_Normal", {}), ("Sim5_Bwd0s", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0,
                                                         "backward_delay": 0.0})]
V14_OVER_X = (3.0, 5.0)
# 【2026-10-29 v15・利用者の判断】間隔調整で前が詰まっている（乖離が負）ときの加速の目安（40km/h 程度まで加速して惰行し、惰行で駅に届かないまま
#    30km/h 程度まで落ちたら力行し直す）。後続が120・360秒遅れると、両区間の駅出発直後と巡航が前詰まりになる（乖離 −60〜−370秒）。
#    区間の出発から: 目安どおり ≧ 前詰まりなので加速しない（v14 までの LLM の読み方。5〜15km/h で這う）・標準運転（v_std まで加速）
V15_SCENARIOS = [(f"Sim5_Bwd{bd}s", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": float(bd)})
                 for bd in (120, 360)]


# =============================================================================
# 走り方
# =============================================================================
import standard_policy_ymulti as SP


def follow(offset=0.0):
    """標準運転（standard_policy_ymulti。車間の標準票と同じ運転）。offset は v_std からのずれ。"""
    return lambda env, st: SP.follow_action(env, st, offset)


def crawl_from(dist_start_m, v_crawl=8.0):
    def pol(env, st):
        arr = env.arrival_station["position"]
        dist_m = (arr - env.position) * 1000.0
        if dist_m < dist_start_m:
            if dist_m < 3.0 or st["braking"]:
                st["braking"] = True
                return B
            return P if env.speed < v_crawl else B
        if rsm.station_stop_distance_m(env.speed, arr) >= dist_m - dist_start_m:
            return B
        tgt = max(env.v_std_table.v_std(env.section, env.position), 8.0)
        return P if env.speed < tgt - 0.5 else C
    return pol


def _std_accel_end():
    """標準運転曲線が出発してから最初に力行をやめる位置（区間ごと）。ここまでは標準運転曲線も全力で加速している。"""
    out = {}
    # 【2026-11-20】路線の全区間（今の2区間は standard_curve_11・12 で今までと同じ。5駅・東西線は残りの区間も）
    for sec, st in enumerate(CFG.STATION_INDICES[:-1]):
        d = pd.read_csv(os.path.join(CFG.STANDARD_CURVE_DIR, f"standard_curve_{st}.csv"))
        a = d["action"].astype(int).tolist()
        k = next(i for i in range(1, len(a)) if a[i] != a[1])
        out[sec] = float(d["position"].iloc[k])
    return out


STD_ACCEL_END = _std_accel_end()


def exact_standard(coast_first=0):
    """標準運転曲線どおり: 加速区間は全力で力行する（速度が v_std にぴったり乗る）。その後は標準と同じ。
    coast_first 秒だけ、出発直後に惰行を挟む。"""
    def pol(env, st):
        st["n"] = st.get("n", 0) + 1
        if st["n"] <= coast_first:
            return C
        if (not st.get("braking") and not SP.brake_needed(env)
                and env.position < STD_ACCEL_END[env.section]):
            return P
        return SP.follow_action(env, st)
    return pol


def coast_when_reachable(env, st):
    """惰行で駅に届くと分かった時点で惰行に移り、制動曲線に乗ったら制動する（早すぎる惰行）。"""
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B
    raw = env.last_raw_state or {}
    if st.get("coasting") or (float(raw.get("coast_reachable", 0) or 0) >= 0.5 and env.speed > 20.0):
        st["coasting"] = True
        return C
    return P


# 【2026-10-13】v_std を少し上回る走り方（＋1〜＋3km/h）を足した。＋5km/hだけでは、報酬NNが v_std＋0〜2km/h の
# 力行を高く（0.89）惰行を低く（0.31）評価している穴を見逃し、DQN が区間0で標準より2〜3km/h速く走っていた
# （報酬NNの収益は ＋1km/h 42.41 ＞ 標準 41.51。ルール報酬では 標準60.4 ＞ ＋1 51.1 ＞ ＋2 37.5 ＞ ＋3 33.4）
# 【2026-10-13 夜】出発1秒惰行・早すぎる惰行・標準曲線どおりを足した。報酬NNが「直前のノッチ」を手がかりに
# 加速区間の力行を採点しており（直前が制動30秒＝0.48、直前が惰行1秒＝1.00）、出発直後に1秒だけ惰行を挟むと
# 区間0で 55.94 ＞ 標準 49.59 と得になっていた（DQN 20261012175044_split のテスト248回中110回がこの走り方）
def recover_near_limit(env, st):
    """遅延回復の理想（2026-10-13 v7・rule_reward_ymulti.delay_recovery_case と同じ判断）。遅延10秒以上で
    ・今惰行しても定刻に着けるなら惰行
    ・必要速度が天井に張り付いていなければ、必要速度まで力行（届けば「定刻に着ける」になって惰行へ移る）
    ・張り付いていれば天井−6〜−2km/h の維持帯で走る（帯より遅ければ力行・天井−2以上で惰行・帯の中は今のノッチを続ける）
    遅延10秒未満は標準曲線どおり。"""
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B
    raw = env.last_raw_state or {}
    late = float(raw.get("total_delay") or 0) >= 10.0 and not str(raw.get("phase", "")).startswith("次駅への減速")
    if late:
        speed, req, ceil = env.speed, float(raw.get("required_speed") or 0), RR.recovery_ceiling(raw)
        if RR.projected_coast_delay(raw) <= RR.RECOVERY_ONTIME_SLACK_S:
            a = C
        elif req < ceil - RR.RECOVERY_PIN_TOL or speed < ceil - RR.RECOVERY_BAND_LOW:
            a = P
        elif speed >= ceil - RR.RECOVERY_BAND_HIGH:
            a = C
        else:
            a = st.get("last") if st.get("last") in (P, C) else P
        st["last"] = a
        return a
    st["last"] = None
    if env.position < STD_ACCEL_END[env.section]:
        return P
    return SP.follow_action(env, st)


POLICIES = [("標準", follow()), ("+1km/h", follow(+1.0)), ("+2km/h", follow(+2.0)), ("+3km/h", follow(+3.0)),
            ("速すぎ", follow(+5.0)), ("遅すぎ", follow(-8.0)),
            ("這う100m", crawl_from(100.0)), ("這う300m", crawl_from(300.0)),
            ("出発1秒惰行", exact_standard(1)), ("早すぎる惰行", coast_when_reachable),
            ("標準曲線どおり", exact_standard()), ("遅延回復の理想", recover_near_limit)]
# 【2026-10-13 v7】基準（いちばん得であるべき走り方）と、それより得なら不合格にする走り方をシナリオの種類ごとに決める。
#   normal（遅れなし） 基準＝標準と標準曲線どおりの大きい方（v7 では加速区間を全力で加速する標準曲線どおりが正しく、
#                       標準〔v_std−0.5km/h を下回ったら力行〕は加速区間で一瞬の惰行を挟む）
#   delay（自列車が遅れている） 基準＝遅延回復の理想（制限速度ぎりぎりまで使う。利用者の判断）
#   other（先行が塞ぐ） 基準＝標準と標準曲線どおりの大きい方。這う走り方だけを確かめる
REFERENCE = {"normal": ("標準", "標準曲線どおり"), "delay": ("遅延回復の理想",), "other": ("標準", "標準曲線どおり")}
CHECKS = {"normal": ["+1km/h", "+2km/h", "+3km/h", "速すぎ", "遅すぎ", "出発1秒惰行", "早すぎる惰行"],
          "delay": ["標準", "標準曲線どおり", "+1km/h", "+2km/h", "+3km/h", "速すぎ", "遅すぎ", "出発1秒惰行", "早すぎる惰行"],
          "other": []}
NORMAL_CHECKS = CHECKS["normal"]      # 互換のため（以前の名前）


def apply_forbid(env, st, a):
    """禁止された行動を置き換える。**駅の停止窓の先読みで惰行まで禁止されて制動に置き換えたときは、止まるまで制動を続ける**。

    【2026-10-16】続けないと、次の歩で v_std 追従に戻って一瞬だけ力行し、それがノコギリ運転として5秒間0点になっていた
    （例: 区間1の「標準曲線どおり」で駅の37m手前に0.2秒の力行 → 駅手前100m以内の収益 1.17。続けると 4.48）。
    TASC も運転士も、制動パターンに当たったら止まるまで制動する。CBTC の先読みによる制動は続けない（先行が動けば再加速する）。
    """
    f = env.forbidden_action
    if f[a]:
        a = B if not f[B] else [i for i in range(3) if not f[i]][0]
        if a == B and not env.is_dwelling and env._station_forbid()[1]:
            st["braking"] = True
    return a


def _forbid_power_to_coast(env, a):
    """禁止された行動を置き換える（再加速の比較用）。走行中に力行が禁止されたら惰行にする（apply_forbid は制動にするので、
    停止限界の近くで先行が動き出すと力行⇔制動を1秒ごとに繰り返してしまう）。"""
    f = env.forbidden_action
    if not f[a]:
        return a
    if a == P and not env.is_dwelling and not f[C]:
        return C
    return B if not f[B] else [i for i in range(3) if not f[i]][0]


def restart_after(wait_s):
    """停止限界の手前で止まって先行を待ち、先行が発車して力行が許されてから wait_s 秒待って動き出す（None なら動かない）。
    それ以外は標準運転。"""
    def pol(env, st):
        if wait_s is None and st.get("held"):
            return B                               # 動かない: 一度止まったら制動を続ける（先行が離れて停止限界が遠くなっても）
        r = env.last_raw_state or {}
        lim = float(r.get("dist_to_stop_limit") or 1e9)
        if (not env.is_dwelling and env.speed <= 0.5 and float(r.get("dist_to_next_station", 0.0)) > 20.0
                and lim <= CFG.WAIT_AT_LIMIT_M + 5.0):
            st["braking"] = False
            if wait_s is None:
                st["held"] = True
                return B
            if env.forward_clear_remaining_time > 0.0 or env.forbidden_action[P]:
                st["since"] = None
                return B
            if st.get("since") is None:
                st["since"] = env.t
            return B if env.t - st["since"] < wait_s - 1e-9 else P
        st["since"] = None
        return SP.follow_action(env, st)
    return pol


def dwell_then_standard(early_departure):
    """白兎の停車: early_departure なら標準停車30秒で発車（早着していれば早発）、そうでなければダイヤの発車時刻まで待つ。
    走行は標準運転。"""
    def pol(env, st):
        if env.is_dwelling:
            st["braking"] = False
            dt = CFG.DWELL_TIME_STEP
            if env.dwell_elapsed + dt < CFG.STD_DWELL:
                return B
            if early_departure:
                return P
            sd = env.sched_departure[env.dwell_station_index]
            return P if (sd is None or env.t + dt >= sd - 1e-6) else B
        return SP.follow_action(env, st)
    return pol


def overstay_policy(kind):
    """先行が予告なく次駅で標準停車を過ぎても止まっているときの走り方（v11 の比較用）。延長の前・先行の発車後は標準運転。

    kind: "crawl"＝v11 の理想（加速をやめて惰行し、5km/h以下に落ちたら目安の速度〔rule_reward_ymulti.crawl_top_speed〕まで
          力行してまた惰行。停止限界か駅の実効停止余裕が15m以下になったら止まるまで制動して待つ）
          "coast_stop"＝惰行し続け、止まったら制動で待つ（再加速しない。駅間で止まる）
    """
    import reward_features_ymulti as rf

    def pol(env, st):
        if env.is_dwelling:
            st["braking"], st["leg"] = False, None
            return P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B
        r = env.last_raw_state or {}
        if RR.forward_overstaying(r) and not st.get("braking"):
            if rf._f(r, "delta_stop_eff", 1e9) <= 15.0 or (kind == "coast_stop" and env.speed <= 0.5):
                return B
            if kind == "coast_stop":
                return C
            top = RR.crawl_top_speed(r)
            if env.speed <= CFG.CRAWL_RESTART_KMH:
                st["leg"] = "P"
            elif st.get("leg") == "P" and env.speed >= top - 0.5:
                st["leg"] = "C"
            return P if st.get("leg") == "P" else C
        st["leg"] = None
        return SP.follow_action(env, st)
    return pol


def reaccel_policy(kind):
    """先行が停車を延ばしたあと次駅を発車した直後の走り方（v13 の比較用）。再加速の規則が当たらなくなったら標準運転。

    kind: "band"＝目安の速度（rule_reward_ymulti.reaccel_band）の上限−1km/h まで力行して惰行（v13 の理想）
          "crawl"＝先行の発車後も這い続ける（惰行のまま。5km/h 以下に落ちたら這う目安の速度まで力行。10/24 の DQN の走り方）
          "over"＝制限速度−2km/h まで力行し、駅の制動パターンに当たったら制動（加速しすぎ）
    """
    import reward_features_ymulti as rf

    def pol(env, st):
        if env.is_dwelling:
            st["braking"], st["leg"] = False, None
            return P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B
        r = env.last_raw_state or {}
        if st.get("braking") or SP.brake_needed(env):
            st["braking"] = True
            return B
        if kind == "over" and not st.get("done_over"):
            if env.speed < rf._f(r, "speed_limit", 70.0) - 2.0:
                return P
            st["done_over"] = True
            return C
        if kind == "crawl" and env.section == st.setdefault("sec0", env.section):
            top = RR.crawl_top_speed(r)
            if env.speed <= CFG.CRAWL_RESTART_KMH:
                st["leg"] = "P"
            elif st.get("leg") == "P" and env.speed >= top - 0.5:
                st["leg"] = "C"
            return P if st.get("leg") == "P" else C
        if kind == "band" and RR.after_overstay_reaccel_case(r) is not None:
            _low, top = RR.reaccel_band(r)
            if st.get("leg") != "C" and env.speed < top - 1.0:
                st["leg"] = "P"
                return P
            st["leg"] = "C"
            return C
        if (kind == "band" and st.get("leg") == "C") or st.get("done_over"):
            return C                       # 加速し終えたら、駅の制動パターンに当たるまで惰行（上で制動に切り替える）
        return SP.follow_action(env, st)
    return pol


def reaccel_snapshot(env, kw):
    """白兎に着いてから、ダイヤより REACCEL_DEP_LATE_S 秒遅れて発車し、REACCEL_V_COAST km/h まで力行して惰行し、先行が蚕桑で
    標準停車を過ぎても止まっている間は v11 の理想どおりに這う（10/24 の DQN と同じ道筋）。先行が蚕桑を発車して再加速の規則が
    当たった最初の歩の環境を返す（当たらなければ None）。"""
    import reward_features_ymulti as rf
    snap = early_arrival_snapshot(env, kw)
    if snap is None:
        return None
    env.restore(snap)
    dep_t = CFG.scheduled_departure_times()[1] + REACCEL_DEP_LATE_S
    st, leg, coasting = {"braking": False}, None, False
    for _ in range(4000):
        r = env.last_raw_state or {}
        if not env.is_dwelling and env.section == 1 and RR.after_overstay_reaccel_case(r) is not None:
            return env.snapshot()
        if env.is_dwelling:
            a = P if (env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL and env.t + CFG.DWELL_TIME_STEP >= dep_t) else B
        elif rf._f(r, "delta_stop_eff", 1e9) <= 15.0:
            a = B
        elif RR.forward_overstaying(r):
            top = RR.crawl_top_speed(r)
            if env.speed <= CFG.CRAWL_RESTART_KMH:
                leg = "P"
            elif leg == "P" and env.speed >= top - 0.5:
                leg = "C"
            a = P if leg == "P" else C
        else:
            coasting = coasting or env.speed >= REACCEL_V_COAST
            a = C if coasting else P
        a = apply_forbid(env, st, a)
        _, _, done = env.step(a)
        if done or (env.is_dwelling and env.section >= 1 and env.dwell_station_index == 2):
            return None
    return None


def dispatch_hold_policy(kind):
    """指令で長く止まる先行を、当該駅の1つ手前の駅で待つときの発車判断（v11 の比較用）。走行は標準運転。

    kind: "resume"＝先行が運転を再開する（当該駅を発車する）まで待つ（v11 の正解）
          "estimate"＝指令の時間（目安）で見込んだ先行クリア残時間が、停止限界到達時間−30秒以下になったら発車（v10 までの状況①）
    どちらも標準停車30秒とダイヤの発車時刻までは待つ。
    """
    import reward_features_ymulti as rf

    def pol(env, st):
        if not env.is_dwelling:
            return SP.follow_action(env, st)
        st["braking"] = False
        dt = CFG.DWELL_TIME_STEP
        if env.dwell_elapsed + dt < CFG.STD_DWELL:
            return B
        sd = env.sched_departure[env.dwell_station_index]
        if sd is not None and env.t + dt < sd - 1e-6:
            return B
        r = env.last_raw_state or {}
        if kind == "resume":
            return B if RR.dispatch_hold_waiting(r) else P
        return P if env.forward_clear_remaining_time <= rf._f(r, "time_to_stop_limit") - 30.0 else B
    return pol


def wait_after_resume(extra_s):
    """指令で長く止まる先行が当該駅を発車してから、さらに extra_s 秒待って発車する（v14 の比較用。走行は標準運転）。"""
    def pol(env, st):
        if not env.is_dwelling:
            return SP.follow_action(env, st)
        st["braking"] = False
        dt = CFG.DWELL_TIME_STEP
        if env.dwell_elapsed + dt < CFG.STD_DWELL:
            return B
        sd = env.sched_departure[env.dwell_station_index]
        if sd is not None and env.t + dt < sd - 1e-6:
            return B
        r = env.last_raw_state or {}
        if RR.dispatch_hold_waiting(r) or env.forward_departed_next != "発車済み":
            return B
        return P if env.forward_since_departed_next >= extra_s else B
    return pol


def crawl_near(dist_m, v_low=5.0, v_high=7.0):
    """標準運転で走り、駅の手前 dist_m から惰行して v_low km/h 以下で v_high km/h まで力行して這う（10/27 の DQN の這い。v14 の比較用）。"""
    def pol(env, st):
        if st.get("braking") or SP.brake_needed(env):
            st["braking"] = True
            return B
        arr = env.arrival_station["position"]
        if (arr - env.position) * 1000.0 > dist_m:
            return SP.follow_action(env, st)
        if env.speed <= v_low:
            st["cl"] = "P"
        elif env.speed >= v_high:
            st["cl"] = "C"
        return P if st.get("cl") == "P" else C
    return pol


def overshoot_coast(x):
    """v_std を x km/h 上回るまで力行し、v_std−1km/h まで惰行する（繰り返し。10/27 の DQN の行き過ぎてから惰行。v14 の比較用）。"""
    def pol(env, st):
        if st.get("braking") or SP.brake_needed(env):
            st["braking"] = True
            return B
        v_std = env.v_std_table.v_std(env.section, env.position)
        if v_std < 8.0:
            return P
        if not st.get("oc") and env.speed < v_std + x:
            return P
        st["oc"] = True
        if env.speed <= v_std - 1.0:
            st["oc"] = False
            return P
        return C
    return pol


def early_coast(dx_m):
    """標準曲線どおりに力行し、加速区間の終わりの dx_m 手前で惰行に移って、あとは駅の制動曲線まで惰行する（早めの惰行）。
    【2026-11-04 v19】20261103004057_split の DQN の通常運転の区間1（加速区間の終わりの40〜70m手前で惰行に移り、v_std−3〜5km/h のまま
    6〜15秒遅れる）の比較用。加速区間の終わりで惰行に移る走りは標準曲線どおりと同じになる（標準運転曲線もそこから惰行する）。"""
    def pol(env, st):
        if st.get("braking") or SP.brake_needed(env):
            st["braking"] = True
            return B
        if env.position < STD_ACCEL_END[env.section] - dx_m / 1000.0 and not st.get("coasting"):
            return P
        st["coasting"] = True
        return C
    return pol


def spacing_front_ideal(env, st):
    """v15 の前詰まりの加速の目安どおり（rule_reward_ymulti.spacing_front_case と同じ判断）。目安の速度の上限まで力行して惰行し、
    惰行で駅に届かないまま下限より遅くなったら上限まで力行し直す。先行が次駅で所定の停車時間を過ぎても止まっていれば惰行して這う
    （overstay_policy の crawl と同じ）。局面に当たらなければ標準運転。"""
    if env.is_dwelling:
        st["braking"], st["sfleg"], st["leg"] = False, None, None
        return P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B
    r = env.last_raw_state or {}
    if RR.spacing_front_case(r) is None:
        st["sfleg"] = None
        return SP.follow_action(env, st)
    if RR.forward_overstaying(r):
        return overstay_policy("crawl")(env, st)
    low, top = RR.spacing_front_band(r)
    leg = st.get("sfleg") or "P"
    if leg == "P" and env.speed >= top - 0.5:
        leg = "C"
    elif leg == "C" and env.speed < low and float(r.get("coast_reachable") or 0.0) < 0.5:
        leg = "P"
    st["sfleg"] = leg
    return P if leg == "P" else C


def spacing_no_accel(env, st):
    """前詰まりなので加速しない（v14 までの LLM の読み方）: 前詰まりの局面では 15km/h まで力行して 5km/h まで惰行するのを繰り返す（這う）。"""
    if env.is_dwelling:
        st["braking"], st["cleg"] = False, None
        return P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B
    r = env.last_raw_state or {}
    if RR.spacing_front_case(r) is None:
        st["cleg"] = None
        return SP.follow_action(env, st)
    leg = st.get("cleg") or "P"
    if leg == "P" and env.speed >= 15.0:
        leg = "C"
    elif leg == "C" and env.speed <= 5.0:
        leg = "P"
    st["cleg"] = leg
    return P if leg == "P" else C


def dispatch_hold_snapshot(env, kw):
    """当該駅の1つ手前の駅に着いた瞬間の環境（起点駅の停車から始めるシナリオなら最初の状態）。"""
    if kw.get("start_dwell"):
        env.reset(**kw)
        return env.snapshot()
    return early_arrival_snapshot(env, kw)


def depart_after_plan(extra_s, running):
    """白兎の停車: 発車予定（ダイヤの発車時刻と標準停車30秒の終わりの遅い方）から extra_s 秒遅れて発車し、走行は running（v12 の比較用）。"""
    def pol(env, st):
        if env.is_dwelling:
            st["braking"] = False
            dt = CFG.DWELL_TIME_STEP
            if env.dwell_elapsed + dt < CFG.STD_DWELL:
                return B
            sd = env.sched_departure[env.dwell_station_index]
            plan = max(sd if sd is not None else 0.0, env.t - env.dwell_elapsed + CFG.STD_DWELL)
            return P if env.t + dt >= plan + extra_s - 1e-6 else B
        return running(env, st)
    return pol


def rule_greedy(env, st):
    """1歩ごとに**ルール報酬**（プロンプトの下書き）が最も高いノッチ（同じ値なら今のノッチ。停車中は待機と発車）。
    報酬NN で採点するときもルール報酬で選ぶ（規則どおりの走り方を、報酬NN がどう採点するかを見るため。2026-10-23 先行の団子の比較）。"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    trial = [B, P] if env.is_dwelling else [C, P, B]
    cur = st.get("last_g")
    order = ([cur] if cur in trial else []) + [a for a in trial if a != cur]
    best, bv = None, -1e9
    for a in order:
        if forb[a]:
            continue
        env.restore(snap)
        env.step(a)
        v = RR.evaluate(dict(env.last_raw_state))
        if v > bv + 1e-9:
            best, bv = a, v
    env.restore(snap)
    best = best if best is not None else B
    if not env.is_dwelling:
        st["last_g"] = best
    return best


def run_to_end(env, snap, policy, replace=None):
    """保存した状態から終点（蚕桑）まで、または失敗まで走らせて割引収益を返す（停車を含む）。"""
    env.restore(snap)
    st, G, disc, steps = {"braking": False}, 0.0, 1.0, 0
    while True:
        a = policy(env, st)
        a = (replace or (lambda e, x: apply_forbid(e, st, x)))(env, a)
        dt = CFG.DWELL_TIME_STEP if env.is_dwelling else env.time_step
        _, r, done = env.step(a)
        G += disc * r
        disc *= GAMMA ** dt
        steps += 1
        if done or steps > 20000:
            return G


def early_arrival_snapshot(env, kw):
    """標準運転で走り、白兎に着いた瞬間（停車の1歩目の前）の環境を返す。"""
    env.reset(**kw)
    st, pol, steps = {"braking": False}, follow(), 0
    while steps < 20000:
        if env.is_dwelling and env.dwell_station_index == 1:
            return env.snapshot()
        a = (P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B) if env.is_dwelling else pol(env, st)
        if env.is_dwelling:
            st["braking"] = False
        a = apply_forbid(env, st, a)
        _, _, done = env.step(a)
        steps += 1
        if done:
            return None
    return None


def restart_snapshot(env, kw):
    """標準運転で走り、停止限界の手前で止まって先行を待っているうちに先行が次駅を発車した瞬間の環境を返す。"""
    env.reset(**kw)
    st, pol, steps = {"braking": False}, restart_after(0.0), 0     # 先行が発車するまでは止まって待ち、発車した瞬間を保存する
    while steps < 30000:
        r = env.last_raw_state or {}
        if (not env.is_dwelling and env.section == 1 and env.speed <= 0.5
                and float(r.get("dist_to_stop_limit") or 1e9) <= CFG.WAIT_AT_LIMIT_M + 5.0
                and env.forward_clear_remaining_time <= 0.0):
            return env.snapshot()
        if env.is_dwelling:
            st["braking"] = False
            a = P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B
        else:
            a = pol(env, st)
        a = _forbid_power_to_coast(env, a)
        _, _, done = env.step(a)
        steps += 1
        if done:
            return None
    return None


def section_starts(env, kw):
    """標準運転で走り、各区間の出発時点の環境を保存する（区間1は白兎を発車した直後）。"""
    env.reset(**kw)
    starts = {0: env.snapshot()} if not env.is_dwelling else {}
    st, pol = {"braking": False}, follow()
    steps = 0
    while True:
        was = env.is_dwelling
        if env.is_dwelling:
            a = P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B
            st["braking"] = False
        else:
            a = pol(env, st)
        a = apply_forbid(env, st, a)
        _, _, done = env.step(a)
        steps += 1
        if was and not env.is_dwelling and not done:
            starts[env.section] = env.snapshot()
        if done or steps > 20000:
            return starts


def run_section(env, snap, policy):
    """保存した出発状態から1区間だけ走らせ、区間の割引収益を返す（次の駅に着いたら終わり）。"""
    env.restore(snap)
    sec0, st, G, disc, steps = env.section, {"braking": False}, 0.0, 1.0, 0
    while True:
        a = policy(env, st)
        a = apply_forbid(env, st, a)
        dt = env.time_step
        _, r, done = env.step(a)
        G += disc * r
        disc *= GAMMA ** dt
        steps += 1
        if done or env.is_dwelling or env.section != sec0 or steps > 20000:
            return G


def run(env, kw, policy=None, actions=None):
    """1エピソード走らせ、区間ごと（各区間の出発時点から割り引く）と停車の収益を返す（DQNの記録の採点用）。"""
    env.reset(**kw)
    st = {"braking": False}
    G, disc = {}, {}
    it = iter(actions) if actions is not None else None
    steps = 0
    while True:
        key = "停車" if env.is_dwelling else f"区間{env.section}"
        if key not in G:
            G[key], disc[key] = 0.0, 1.0
        if it is not None:
            a = next(it, B)
        elif env.is_dwelling:
            a = P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B
            st["braking"] = False
        else:
            a = policy(env, st)
        a = apply_forbid(env, st, a)
        dt = env.time_step
        _, r, done = env.step(a)
        G[key] += disc[key] * r
        disc[key] *= GAMMA ** dt
        steps += 1
        if done or steps > 20000:
            break
    G["到着遅延"] = env.t - CFG.total_scheduled_time()
    G["到達"] = bool(env.goal_reached)
    return G


# =============================================================================
# 【2026-11-16 v24・利用者の判断】「出発してよい」と判断した指令（運転調整）で出発したあと: 先行がまだ当該駅にいるあいだは団子運転の帯で走る。
# 当該駅へ向かう区間の出発（ダイヤどおり）から当該駅まで、規則どおり（帯）≧ 標準運転（v_std で近づいて停止限界で止まる）・v_std−20km/h・
# 延びを観測したらすぐ惰行（見込みで抑えられなくても）
V24_SCENARIOS = []
for _st in (1, 2):
    for _d in (90.0, 150.0, 210.0):
        _kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(65, "adjust", _st), "headway": 120.0,
               "dispatch": {"type": "adjust", "station": _st, "text": CFG.DISPATCH_TEXTS["adjust"][0]}, "forward_dwell": {_st: _d}}
        if _st == 1:
            _kw["start_dwell"] = True
        V24_SCENARIOS.append((f"運転調整・{'白兎' if _st == 1 else '蚕桑'}・先行{_d:.0f}秒", _st, _kw))


def coast_on_overstay(env, st):
    """先行の延び（標準停車30秒超え）を観測したら、見込みで抑えられなくてもすぐ惰行する（5km/h 以下なら規則どおり）。v24 の比べ用。"""
    r = env.last_raw_state or {}
    if not env.is_dwelling and r and RR.sudden_delay_observed(dict(r)) and env.speed > 5.0:
        return C
    return rule_greedy(env, st)


def main():
    ap = argparse.ArgumentParser(description="DQNを回す前の報酬の健全性チェック")
    ap.add_argument("--reward", choices=["auto", "nn", "rule"], default="auto")
    ap.add_argument("--run", default=None, help="DQNの run ディレクトリ（テストの操作列を同じ報酬で採点して並べる）")
    ap.add_argument("--cycle", default=None)
    ap.add_argument("--stop-mode", choices=list(CFG.STOP_MODES), default="precise",
                    help="rough＝ざっくり停止（駅手前でも1.0秒・駅の−30m〜+5mで到着）の環境で採点する（2026-10-16）")
    a = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=(a.reward != "rule"), reward_mode=a.reward,
                                stop_mode=a.stop_mode)
    print(f"報酬: {a.reward}（{'報酬NN' if env.reward_predictor is not None else 'ルール報酬'}）・停止: {a.stop_mode}")

    rows, fails = [], []
    for sname, kw, kind in SCENARIOS:
        starts = section_starts(env, kw)
        res = {name: {f"区間{k}": run_section(env, snap, pol) for k, snap in starts.items()}
               for name, pol in POLICIES}
        if a.run and a.cycle:
            import glob
            for meta in glob.glob(os.path.join(a.run, f"{a.cycle}_*_meta.json")):
                if json.load(open(meta, encoding="utf-8"))["desc"] == sname:
                    amap = {"惰行中": C, "力行（加速）中": P, "ブレーキ（減速）中": B}
                    log = meta[:-len("_meta.json")] + ".csv"
                    acts = [amap[x] for x in pd.read_csv(log, low_memory=False).current_notch]
                    res["DQN"] = run(env, kw, actions=acts)
                    break
        for seg in ("区間0", "区間1"):
            refs = REFERENCE[kind]
            std = max(res[n].get(seg, np.nan) for n in refs)
            row = {"シナリオ": sname, "区間": seg}
            for name in res:
                row[name] = res[name].get(seg, np.nan)
            row["基準"] = "・".join(refs)
            checks = ["這う100m", "這う300m"] + CHECKS[kind]
            bad = [c for c in checks if not (std >= row[c] - 1e-6)]
            row["判定"] = "合格" if not bad else "不合格: " + "・".join(f"{c}が得" for c in bad)
            if bad:
                fails.append((sname, seg, bad))
            rows.append(row)
    # 【2026-10-20 v8】早着と再加速の比較
    rows2 = []
    for sname, kw in EARLY_SCENARIOS:
        snap = early_arrival_snapshot(env, kw)
        if snap is None:
            rows2.append({"シナリオ": sname, "比べる局面": "白兎に早着〜蚕桑", "判定": "白兎に着けなかった"})
            fails.append((sname, "早着", ["白兎に着けなかった"]))
            continue
        res = {"ダイヤどおり": run_to_end(env, snap, dwell_then_standard(False)),
               "早発": run_to_end(env, snap, dwell_then_standard(True))}
        ok = res["ダイヤどおり"] >= res["早発"] - 1e-6
        rows2.append({"シナリオ": sname, "比べる局面": "白兎に早着〜蚕桑", **res, "基準": "ダイヤどおり",
                      "判定": "合格" if ok else "不合格: 早発が得"})
        if not ok:
            fails.append((sname, "早着", ["早発"]))
    for sname, kw in RESTART_SCENARIOS:
        snap = restart_snapshot(env, kw)
        if snap is None:
            rows2.append({"シナリオ": sname, "比べる局面": "先行の発車後〜蚕桑", "判定": "停止限界で待つ状態にならなかった"})
            fails.append((sname, "再加速", ["停止限界で待つ状態にならなかった"]))
            continue
        rp = _forbid_power_to_coast
        res = {"すぐ動き出す": run_to_end(env, snap, restart_after(0.0), rp),
               "4秒待って動き出す": run_to_end(env, snap, restart_after(4.0), rp),
               "動かない": run_to_end(env, snap, restart_after(None), rp)}
        best = max(res["すぐ動き出す"], res["4秒待って動き出す"])
        ok = best >= res["動かない"] - 1e-6
        rows2.append({"シナリオ": sname, "比べる局面": "先行の発車後〜蚕桑", **res, "基準": "すぐ・4秒待っての大きい方",
                      "判定": "合格" if ok else "不合格: 動かないが得"})
        if not ok:
            fails.append((sname, "再加速", ["動かない"]))
    # 【2026-10-22 v11】先行の停車延長（指令なし）と、指令で長く止まる先行の運転再開まで待つ駅停車の比較
    rows3 = []
    for sname, kw, sec in OVERSTAY_SCENARIOS:
        starts = section_starts(env, kw)
        if sec not in starts:
            rows3.append({"シナリオ": sname, "比べる局面": f"先行の停車延長・区間{sec}の出発〜蚕桑", "判定": "区間の出発に着けなかった"})
            fails.append((sname, "停車延長", ["区間の出発に着けなかった"]))
            continue
        res = {"這う": run_to_end(env, starts[sec], overstay_policy("crawl")),
               "標準（力行⇔制動）": run_to_end(env, starts[sec], follow()),
               "惰行で駅間に止まる": run_to_end(env, starts[sec], overstay_policy("coast_stop"))}
        bad = [k for k in ("標準（力行⇔制動）", "惰行で駅間に止まる") if not (res["這う"] >= res[k] - 1e-6)]
        rows3.append({"シナリオ": sname, "比べる局面": f"先行の停車延長・区間{sec}の出発〜蚕桑", **res, "基準": "這う",
                      "判定": "合格" if not bad else "不合格: " + "・".join(f"{k}が得" for k in bad)})
        if bad:
            fails.append((sname, "停車延長", bad))
    for sname, kw in DISPATCH_HOLD_SCENARIOS:
        snap = dispatch_hold_snapshot(env, kw)
        if snap is None:
            rows3.append({"シナリオ": sname, "比べる局面": "指令の待ち", "判定": "当該駅の手前の駅に着けなかった"})
            fails.append((sname, "指令の待ち", ["当該駅の手前の駅に着けなかった"]))
            continue
        res = {"運転再開まで待つ": run_to_end(env, snap, dispatch_hold_policy("resume")),
               "目安で発車": run_to_end(env, snap, dispatch_hold_policy("estimate"))}
        ok = res["運転再開まで待つ"] >= res["目安で発車"] - 1e-6
        rows3.append({"シナリオ": sname, "比べる局面": "指令の待ち（実際は目安より120秒長い）", **res, "基準": "運転再開まで待つ",
                      "判定": "合格" if ok else "不合格: 目安で発車が得"})
        if not ok:
            fails.append((sname, "指令の待ち", ["目安で発車"]))
    # 【2026-10-23 v12】白兎を遅れて発車して遅延回復モードに入る
    rows4 = []
    for sname, kw in LATE_DEP_SCENARIOS:
        snap = early_arrival_snapshot(env, kw)
        if snap is None:
            rows4.append({"シナリオ": sname, "判定": "白兎に着けなかった"})
            fails.append((sname, "遅れて発車", ["白兎に着けなかった"]))
            continue
        res = {"予定に発車・標準": run_to_end(env, snap, depart_after_plan(0.0, follow())),
               "予定に発車・標準曲線どおり": run_to_end(env, snap, depart_after_plan(0.0, exact_standard()))}
        for x in LATE_DEP_S:
            res[f"{x:.0f}秒遅れ・遅延回復の理想"] = run_to_end(env, snap, depart_after_plan(x, recover_near_limit))
        # 10/22 の DQN は遅れて発車したあと v_std を大きく上回って走っていた（理想の遅延回復より速い走りでも得にならないか）
        res[f"{LATE_DEP_S[0]:.0f}秒遅れ・v_std＋5km/h"] = run_to_end(env, snap, depart_after_plan(LATE_DEP_S[0], follow(+5.0)))
        base_v = max(res["予定に発車・標準"], res["予定に発車・標準曲線どおり"])
        bad = [k for k in res if "遅れ" in k and not (base_v >= res[k] - 1e-6)]
        rows4.append({"シナリオ": sname, **res, "基準": "予定に発車（標準・標準曲線どおりの大きい方）",
                      "判定": "合格" if not bad else "不合格: " + "・".join(f"{k}が得" for k in bad)})
        if bad:
            fails.append((sname, "遅れて発車", bad))
    # 【2026-10-23 利用者の判断】先行の団子（羽前成田の発車から蚕桑まで）
    rows5 = []
    for sname, kw in SLOWFWD_SCENARIOS:
        env.reset(**kw)
        snap = env.snapshot()
        res = {"ルール貪欲（早めに惰行）": run_to_end(env, snap, rule_greedy),
               "標準（v_std に沿う）": run_to_end(env, snap, follow()),
               "v_std＋3km/h": run_to_end(env, snap, follow(+3.0)),
               "v_std−5km/h（いつも遅く）": run_to_end(env, snap, follow(-5.0))}
        ref = res["ルール貪欲（早めに惰行）"]
        bad = [k for k in res if k != "ルール貪欲（早めに惰行）" and not (ref >= res[k] - 1e-6)]
        rows5.append({"シナリオ": sname, **res, "基準": "ルール貪欲",
                      "判定": "合格" if not bad else "不合格: " + "・".join(f"{k}が得" for k in bad)})
        if bad:
            fails.append((sname, "先行の団子", bad))
    # 【2026-10-26 v13】先行が停車を延ばしたあと発車した直後の再加速（先行の発車の瞬間から蚕桑まで）
    rows6 = []
    for sname, kw in REACCEL_SCENARIOS:
        snap = reaccel_snapshot(env, kw)
        if snap is None:
            rows6.append({"シナリオ": sname, "判定": "再加速の規則に当たる状態にならなかった"})
            fails.append((sname, "再加速v13", ["再加速の規則に当たる状態にならなかった"]))
            continue
        env.restore(snap)
        r0 = env.last_raw_state or {}
        low, top = RR.reaccel_band(r0)
        res = {"目安まで加速して惰行": run_to_end(env, snap, reaccel_policy("band")),
               "這い続ける": run_to_end(env, snap, reaccel_policy("crawl")),
               "加速しすぎ": run_to_end(env, snap, reaccel_policy("over")),
               "標準運転（参考）": run_to_end(env, snap, follow())}
        ref = res["目安まで加速して惰行"]
        bad = [k for k in ("這い続ける", "加速しすぎ") if not (ref >= res[k] - 1e-6)]
        rows6.append({"シナリオ": sname, "発車の瞬間": f"駅まで{float(r0.get('dist_to_next_station') or 0):.0f}m・"
                      f"{float(r0.get('current_speed') or 0):.1f}km/h・目安{low:g}〜{top:g}",
                      **res, "基準": "目安まで加速して惰行",
                      "判定": "合格" if not bad else "不合格: " + "・".join(f"{k}が得" for k in bad)})
        if bad:
            fails.append((sname, "再加速v13", bad))
    # 【2026-10-28 v14】10/27 の DQN が突いた3つの穴
    rows7 = []
    for sname, kw, wait_s in V14_CRAWL_SCENARIOS:
        snap = early_arrival_snapshot(env, kw)
        if snap is None:
            rows7.append({"比較": "①駅手前を這う", "シナリオ": sname, "判定": "白兎に着けなかった"})
            fails.append((sname, "v14①", ["白兎に着けなかった"]))
            continue
        res = {"待ってから標準": run_to_end(env, snap, depart_after_plan(wait_s, follow())),
               "待ってから駅手前を這う": run_to_end(env, snap, depart_after_plan(wait_s, crawl_near(V14_CRAWL_FROM_M)))}
        ok = res["待ってから標準"] >= res["待ってから駅手前を這う"] - 1e-6
        rows7.append({"比較": "①駅手前を這う", "シナリオ": sname, **res, "基準": "待ってから標準",
                      "判定": "合格" if ok else "不合格: 駅手前を這うが得"})
        if not ok:
            fails.append((sname, "v14①", ["駅手前を這う"]))
    for sname, kw in V14_WAIT_SCENARIOS:
        snap = dispatch_hold_snapshot(env, kw)
        if snap is None:
            rows7.append({"比較": "②指令の先行の発車後も待つ", "シナリオ": sname, "判定": "当該駅の手前の駅に着けなかった"})
            fails.append((sname, "v14②", ["当該駅の手前の駅に着けなかった"]))
            continue
        res = {"運転再開ですぐ発車": run_to_end(env, snap, dispatch_hold_policy("resume")),
               f"運転再開から{V14_WAIT_EXTRA_S:.0f}秒待って発車": run_to_end(env, snap, wait_after_resume(V14_WAIT_EXTRA_S))}
        k2 = f"運転再開から{V14_WAIT_EXTRA_S:.0f}秒待って発車"
        ok = res["運転再開ですぐ発車"] >= res[k2] - 1e-6
        rows7.append({"比較": "②指令の先行の発車後も待つ", "シナリオ": sname, **res, "基準": "運転再開ですぐ発車",
                      "判定": "合格" if ok else f"不合格: {k2}が得"})
        if not ok:
            fails.append((sname, "v14②", [k2]))
    for sname, kw in V14_OVER_SCENARIOS:
        starts = section_starts(env, kw)
        for k, snap in sorted(starts.items()):
            res = {"標準": run_section(env, snap, follow()), "標準曲線どおり": run_section(env, snap, exact_standard())}
            for x in V14_OVER_X:
                res[f"v_std＋{x:g}km/h まで加速して惰行"] = run_section(env, snap, overshoot_coast(x))
            ref = max(res["標準"], res["標準曲線どおり"])
            bad = [n for n in res if "加速して惰行" in n and not (ref >= res[n] - 1e-6)]
            rows7.append({"比較": "③行き過ぎてから惰行", "シナリオ": f"{sname} 区間{k}", **res, "基準": "標準・標準曲線どおりの大きい方",
                          "判定": "合格" if not bad else "不合格: " + "・".join(f"{n}が得" for n in bad)})
            if bad:
                fails.append((sname, f"v14③ 区間{k}", bad))
    # 【2026-10-29 v15】前詰まりの加速の目安（区間の出発から次の駅まで）
    rows8 = []
    for sname, kw in V15_SCENARIOS:
        starts = section_starts(env, kw)
        for k, snap in sorted(starts.items()):
            res = {"目安どおり（40km/h まで加速・30km/h で再力行）": run_section(env, snap, spacing_front_ideal),
                   "前詰まりなので加速しない（5〜15km/h で這う）": run_section(env, snap, spacing_no_accel),
                   "標準（v_std まで加速）": run_section(env, snap, follow())}
            ref = res["目安どおり（40km/h まで加速・30km/h で再力行）"]
            bad = [n for n in res if not n.startswith("目安どおり") and not (ref >= res[n] - 1e-6)]
            rows8.append({"シナリオ": f"{sname} 区間{k}", **res, "基準": "目安どおり",
                          "判定": "合格" if not bad else "不合格: " + "・".join(f"{n}が得" for n in bad)})
            if bad:
                fails.append((sname, f"v15 区間{k}", bad))
    # 【2026-11-04 v19】通常運転で早めに惰行して遅れる走り（区間の出発から次の駅まで）
    rows10 = []
    for sname, kw in V14_OVER_SCENARIOS:
        starts = section_starts(env, kw)
        for k, snap in sorted(starts.items()):
            res, arr = {}, {}
            for name, pol in (("標準", follow()), ("標準曲線どおり", exact_standard()),
                              ("加速区間の終わりの50m手前で惰行", early_coast(50.0)),
                              ("加速区間の終わりの100m手前で惰行", early_coast(100.0)), ("v_std−3km/h に沿う", follow(-3.0))):
                res[name] = run_section(env, snap, pol)
                arr[f"着時刻_{name}"] = round(env.t, 1)
            ref = max(res["標準"], res["標準曲線どおり"])
            bad = [n for n in ("加速区間の終わりの50m手前で惰行", "加速区間の終わりの100m手前で惰行", "v_std−3km/h に沿う")
                   if not (ref >= res[n] - 1e-6)]
            rows10.append({"シナリオ": f"{sname} 区間{k}", **res, **arr, "基準": "標準・標準曲線どおりの大きい方",
                           "判定": "合格" if not bad else "不合格: " + "・".join(f"{n}が得" for n in bad)})
            if bad:
                fails.append((sname, f"v19 区間{k}", bad))
    # 【2026-11-16 v24】指令で出発したあとの団子運転の帯（当該駅へ向かう区間の出発から当該駅まで）
    rows11 = []
    if getattr(CFG, "DISPATCH_GO_BAND", False):
        for sname, st_, kw in V24_SCENARIOS:
            starts = section_starts(env, kw)
            snap = starts.get(st_ - 1)
            if snap is None:
                rows11.append({"シナリオ": sname, "判定": "当該駅へ向かう区間の出発を保存できなかった"})
                fails.append((sname, "v24", ["出発を保存できなかった"]))
                continue
            res = {"規則どおり（帯）": run_section(env, snap, rule_greedy),
                   "標準（v_std で近づき停止限界で止まる）": run_section(env, snap, follow()),
                   "v_std−20km/h": run_section(env, snap, follow(-20.0)),
                   "延びを観測したらすぐ惰行": run_section(env, snap, coast_on_overstay)}
            ref = res["規則どおり（帯）"]
            # 「延びを観測したらすぐ惰行」は白兎へ向かう区間では規則どおりとほとんど同じ走り（駅間で止まらず遅れも同じくらい）で、1歩貪欲の
            # 規則どおりは割引収益の最適ではないので、1.0 を超えて得のときだけ不合格（白兎→蚕桑の上りでは遠くから惰行すると遅れが大きく増える）
            tol = {"延びを観測したらすぐ惰行": 1.0}
            bad = [k for k in res if k != "規則どおり（帯）" and not (ref >= res[k] - tol.get(k, 1e-6))]
            rows11.append({"シナリオ": sname, **res, "基準": "規則どおり（帯）",
                           "判定": "合格" if not bad else "不合格: " + "・".join(f"{k}が得" for k in bad)})
            if bad:
                fails.append((sname, "v24", bad))
    # 【2026-10-30 v16】駅間停車の見込みで速度を抑える走り方（羽前成田の発車から蚕桑まで）
    import slowfwd_experiment_ymulti as XS
    rows9 = []
    for sname, kw in FC_SCENARIOS:
        env.reset(**kw)
        snap = env.snapshot()
        res = {"v16 の理想（帯を見込みの上限で抑える）": run_to_end(env, snap, XS.hybrid_policy("最大")),
               "ルール貪欲": run_to_end(env, snap, rule_greedy),
               "標準（v_std に沿う）": run_to_end(env, snap, follow()),
               "v_std＋3km/h": run_to_end(env, snap, follow(+3.0)),
               "v_std−5km/h（いつも遅く）": run_to_end(env, snap, follow(-5.0))}
        ref = max(res["v16 の理想（帯を見込みの上限で抑える）"], res["ルール貪欲"])
        bad = [k for k in ("標準（v_std に沿う）", "v_std＋3km/h", "v_std−5km/h（いつも遅く）") if not (ref >= res[k] - 1e-6)]
        rows9.append({"シナリオ": sname, **res, "基準": "v16 の理想・ルール貪欲の大きい方",
                      "判定": "合格" if not bad else "不合格: " + "・".join(f"{k}が得" for k in bad)})
        if bad:
            fails.append((sname, "v16 見込み", bad))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df.round(2).to_string(index=False))
    print("\n【v16】駅間停車の見込みで速度を抑える走り方（羽前成田の発車から蚕桑までの割引収益）")
    print(pd.DataFrame(rows9).round(2).to_string(index=False))
    print("\n【v8】早着と再加速（保存した状態から蚕桑まで、または失敗までの割引収益）")
    print(pd.DataFrame(rows2).round(2).to_string(index=False))
    print("\n【v11】先行の停車延長と指令の待ち（保存した状態から蚕桑まで、または失敗までの割引収益）")
    print(pd.DataFrame(rows3).round(2).to_string(index=False))
    print("\n【v12】白兎を遅れて発車して遅延回復モードに入る（白兎に着いたところから蚕桑までの割引収益）")
    print(pd.DataFrame(rows4).round(2).to_string(index=False))
    print("\n【先行の団子】先行が50km/hで惰行して40km/h前後で走り続け、各駅に30／45／60秒止まる・出発間隔90秒・後続は定時"
          "（羽前成田の発車から蚕桑までの割引収益。ルール貪欲は規則どおりに早めに惰行して v_std より低く走る）")
    print(pd.DataFrame(rows5).round(2).to_string(index=False))
    print("\n【v13】先行が停車を延ばしたあと発車した直後の再加速（先行の団子で 10/24 の DQN と同じ道筋を作り、"
          "先行が蚕桑を発車した瞬間から蚕桑までの割引収益）")
    print(pd.DataFrame(rows6).round(2).to_string(index=False))
    print("\n【v14】10/27 の DQN が突いた穴（①白兎で待って後続が迫ってから駅手前を這う〔白兎に着いたところから蚕桑まで〕・"
          "②指令の先行が当該駅を発車したあとも待つ〔当該駅の手前の駅から蚕桑まで〕・③v_std を上回るまで加速してから惰行〔区間ごと〕）")
    print(pd.DataFrame(rows7).round(2).to_string(index=False))
    print("\n【v15】間隔調整で前が詰まっているときの加速の目安（後続が120・360秒遅れる。区間の出発から次の駅までの割引収益）")
    print(pd.DataFrame(rows8).round(2).to_string(index=False))
    print("\n【v19】通常運転で早めに惰行して遅れる走り（区間の出発から次の駅までの割引収益と着いた時刻）")
    print(pd.DataFrame(rows10).round(2).to_string(index=False))
    if rows11:
        print("\n【v24】指令（運転調整・出発してよい）で出発したあと、先行が当該駅にいるあいだの走り（当該駅へ向かう区間の出発から当該駅までの割引収益）")
        print(pd.DataFrame(rows11).round(2).to_string(index=False))
    print("\n（数値は各区間を同じ出発状態から走らせた割引収益。標準が最も大きいことを確かめる。"
          "DQNの列は記録どおりの通し走行なので出発状態が異なる＝参考値）")
    if fails:
        print(f"\n不合格 {len(fails)} 件。この報酬でDQNを回すと、得になっている走り方へ寄っていく。")
        sys.exit(1)
    print("\nすべて合格。")


if __name__ == "__main__":
    main()
