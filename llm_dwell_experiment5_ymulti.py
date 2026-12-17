# -*- coding: utf-8 -*-
"""
停車時間の判断を LLM に任せる試し その5: 先行列車がまだ次の駅にいるとき（状況②③）、駅であと何秒留まるかを、表なしで LLM が判断できるか
（2026-12-08・利用者「示す手順を実行したい。先日まで LLM が停車時間を表なしで判断できるかの実験を行っていた。その結果も考慮したうえで、
プロンプトを修正し新たに実験を行って」・分析 data_ma_ymulti_ext5/20261205053722_split/分析_20261208_M5_28/README.md §8.5）。

その1〜4（llm_dwell_experiment{,2,3,4}_ymulti.py・評価済ログ_Yamagata_停車時間の試し{,2,3,4}/）は、先行に塞がれていない停車（状況①）で
「後続のために留まって間隔をそろえるか」だけを扱い、規則（見込み＋均等化）で足りて LLM の上乗せは無かった。規則で取れなかったのは
「隣より先の列車の影響（S18）」と「指令」。今回は、その1〜4 で扱っていない「先行がまだ次の駅にいる（向かっている）ので、今出ると次の駅の手前で
信号に抑えられる・止められるおそれがある」停車（状況②③）を扱う。今の規則（v30）はここで固定の表（状況②: 発車0.5・待機0.6→0.35／
状況③: 待機0.9）で待ち、90秒間隔のケースでは遅れを後ろへ広げて、何もしない ATO より乗客の平均待ち時間 W が長かった
（M5_05: ATO 45.57・v30 48.63・v31 47.22・報酬NN の1歩貪欲 45.15 秒）。「駅間停車を避ける」と「遅れを後ろへ広げない」がぶつかり、
前の列車の遅れ・後ろの列車の近さ・自列車の遅れを合わせて決める必要がある所。

その1〜4 から直したこと（プロンプト）:
  1. 停車ごとに1回だけ聞く（その1: 行ごとに聞くと、評価する操作に合わせて判断を変えた）。
  2. 状況②③の表の値（確定値）は渡さない。先行の発車の見込みと、留まる秒ごとの「次の駅の手前で信号に抑えられる・止められる秒」の
     見込みを Python で算出して数で渡す（その2: 文で渡すと変化の無い所に変化を読み、逆に結びつけた。その3: 数で渡すと計算は正確）。
  3. 先行の発車の見込みは「目安（延び無し）」と「遅くとも（突発的な遅延が最大30秒）」の2つで示し、どちらに合わせるかは LLM に任せる
     （その4: 最悪に合わせると留まりすぎた）。
  4. 留まる損を方針に書く: 自列車の乗客の時間・この先の駅で待つ乗客の時間が延び、後ろの列車も詰まって次々に遅れる
     （その3: 乗車時間の延びと後続の連動が LLM の判断に入らなかった）。
  5. 後続だけでなく、さらに後ろの列車（2〜4本後ろ）の位置・遅れも渡す（その3・その4: 規則で取れないのは隣より先の列車の影響）。
  6. 正解（最良）は、駅間停車が最も少ない秒の中で W が最小の秒（その4: W だけで選ぶと駅間停車を招く秒が選ばれた）。

聞き方（停車ごとに1回）:
  L1  運用の方針 ＋ 自列車・先行・後ろの列車の様子 ＋ 先行の発車の見込み ＋ 今すぐ発車したときの見込み（信号に抑えられる・止められる秒）
      ＋ 抑えられずに走るにはあと何秒留まればよいか（目安・遅くとも）＋ 後続の到着見込み（その3 の follower_estimate）
  L2  L1 ＋ あと何秒留まるか（0〜90秒）ごとの見込みの表（信号に抑えられる・止められる秒〔目安／遅くとも〕・次の駅に着く遅れ・
      この駅の前後の間隔・後続が駅の手前で待つ秒・この駅の乗客の平均待ち時間）
  答え: 「秒数」か「先行の発車まで」（先行が次の駅を発車したのを確かめてから出る）・あと何秒・理由。

比べる決め方（どれも、その停車だけをその決め方にして、ほかの停車・ほかの列車は規則〔v30〕のまま最後まで走らせ直す）:
  すぐ発車（0秒）・規則 v30（今）・規則 v31・報酬NN の1歩貪欲・見込みの規則（目安／遅くとも: 抑えられずに走れる最短の秒）・
  先行の発車まで・LLM（L1・L2）
正解: その列車だけを 0・5・10・15・20・30・45・60・90 秒・先行の発車まで、と各決め方の秒だけ留めて走らせ直し、W（乗客の平均待ち時間）・
  J（待ち＋乗車時間）・遅れの合計・駅間停車・信号に抑えられた秒・ノッチの切り替えを測る。最良は、駅間停車が最も少ない秒の中で W が最小の秒。
閉じた走らせ方（closed）: ケース全体で、状況②③の停車をすべてその決め方で決め（LLM は停車のたびに聞く）、ほかは規則のまま走らせる。

使い方:
  cd /home/haru1/apex-train
  # 1. 状態を集める（協調のテスト M5_00〜M5_34 を規則どおりで走らせる・CPU・約5分）
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment5_ymulti.py make --workers 24
  # 2. 正解（走らせ直し・CPU）。v31・報酬NN の1歩貪欲の秒もここで決める
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment5_ymulti.py truth --workers 28
  # 3. LLM に聞く（順番待ちが動いていたら止め、終わったら動かし直す）。プロンプトを見るだけ: run --show "L2|M5_05_B2"
  nohup uv run python llm_dwell_experiment5_ymulti.py run --workers 3 > 評価済ログ_Yamagata_停車時間の試し5/run.log 2>&1 &
  # 4. まとめる（LLM の秒で足りない走らせ直しもする）
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment5_ymulti.py analyze --workers 28
  # 5. ケース全体を決め方ごとに走らせる（図も出す。LLM は停車のたびに聞く）
  nohup uv run python llm_dwell_experiment5_ymulti.py closed --methods v30 v31 h0 fc_nom nng L2 --workers 12 > 評価済ログ_Yamagata_停車時間の試し5/closed.log 2>&1 &
"""
import argparse
import contextlib
import io
import json
import math
import os
import re
import sys
import threading
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YMULTI_ROUTE", "ext5")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, ROOT)
import llm_dwell_experiment_ymulti as X1       # noqa: E402  1回目の部品（停車の判定・1歩試す・留める）
import llm_dwell_experiment2_ymulti as X2      # noqa: E402  その2 の部品（走らせ直し・J の物差し・列車の様子・順番待ち）
import llm_dwell_experiment3_ymulti as X3      # noqa: E402  その3 の部品（後続の到着見込み・前後の間隔）

IN_DIR = os.path.join(ROOT, "評価用csv_Yamagata_停車時間の試し5")
OUT_DIR = os.path.join(ROOT, "評価済ログ_Yamagata_停車時間の試し5")
HGRID = [0, 5, 10, 15, 20, 30, 45, 60]            # 正解を作るときに留める秒（それより長い待ちは「先行の発車まで」と各決め方の秒で）
TABLE_H = [0, 5, 10, 15, 20, 30, 45, 60, 90]      # L2 の表の「あと留まる秒」
OPT_L = "L"                                       # 先行が次の駅を発車するまで留まる
CONDS = ("L1", "L2")
HELD_TOL_S = 3.0          # 見込みの規則: 信号に抑えられる秒がこれ以下なら「抑えられない」（stop_forecast_ymulti.HOLD_TOL_S と同じ）
HOLD_CAP_S = 300
GROUPS = {"90秒（詰まり）": [1, 5, 6, 10, 11, 12, 13, 24, 25, 26, 28], "指令あり": [17, 18, 19, 20, 21, 22, 23, 32, 33],
          "日中300秒": [30, 31]}
_f = X1._f
_G = {}


def _mods():
    return X2._mods()


def group_of(case):
    n = int(str(case).split("_")[1])
    for g, ids in GROUPS.items():
        if n in ids:
            return g
    return "120秒・指令なし"


def case_scen(name):
    MSC = _mods()[4]
    if "cases" not in _G:
        _G["cases"] = {s["name"]: s for s in MSC.ma_cases()}
    return _G["cases"][name]


def _jsonable(x):
    import numpy as np
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


# =============================================================================
# 状況の判定（規則 v30 と同じ2つの数値）
# =============================================================================
def situation(raw):
    clear, tsl = _f(raw, "forward_clear_remaining_time"), _f(raw, "time_to_stop_limit")
    if clear > tsl:
        return "③"
    if clear > tsl - 30.0:
        return "②"
    return "①"


def first_gate(raw):
    """停車が「発車してよくなった」か（最低停車を満たし・ダイヤの発車時刻を過ぎ・指令で待っていない）。状況は問わない。"""
    CFG, rf, RR = _mods()[:3]
    if _f(raw, "is_dwelling") < 0.5 or _f(raw, "dwell_elapsed") < _f(raw, "dwell_min", CFG.DWELL_MIN):
        return False
    if rf.before_sched_dep(raw) or RR.dispatch_hold_waiting(raw):
        return False
    return True


# =============================================================================
# 見込み（先行が次の駅を発車する時刻と、自列車が留まってから走ったときに信号に抑えられる・止められる秒）
# =============================================================================
def _sf():
    import stop_forecast_ymulti as SF
    return SF


def leader_plan(env, mode):
    """(今からの秒 t → 先行の先頭の位置[km], 先行が自列車の次の駅を発車するまでの秒, 先行の様子)。mode: "nom"＝目安（延び無し。
    延びを観測していれば環境の見込み〔A案〕）／"max"＝遅くとも（突発的な遅延が最大30秒）。指令で止まっている先行は公開の目安だけ。"""
    SF = _sf()
    f = env.fowerd_train
    if f is None:
        return None, 0.0, "none"
    P = env.arrival_station["position"]
    xf, vf = f.position, f.speed
    if xf >= P + 0.002 or (getattr(env, "forward_departed_next", "") == "発車済み" and xf >= P - 0.0005):
        return (lambda t, x0=xf, v0=vf: SF._after_departure(t, x0, v0)), 0.0, "departed"
    if abs(xf - P) < 0.01 and vf < 0.5:
        el = float(env.forward_dwell_elapsed)
        a_rem = float(env.forward_clear_remaining_time)
        disp = bool(env.dispatch_active and env.dispatch_station_index == env.section + 1)
        if disp:
            nom = mx = a_rem
        elif el < SF.STD_DWELL - 1e-9:
            nom, mx = SF.STD_DWELL - el, SF.WORST_DWELL - el
        else:
            nom = a_rem
            mx = max(a_rem, SF.WORST_DWELL - el)
        td = nom if mode == "nom" else mx
        return (lambda t, td=td, P=P: P if t < td else SF._after_departure(t - td, P, 0.0)), td, "dwell"
    fpos, td = SF.forward_plan(env, "追加20秒" if mode == "nom" else "最大")    # 走っている先行: 次の駅で30秒（max は60秒）止まる
    return fpos, td, "running"


def rec_after(env, raw, hold, sched_arr_abs, T0):
    """hold 秒たってから発車したあとの走り方（stop_forecast_ymulti.rec_profile と同じ考え方を発車の瞬間で）。遅れていて取り戻す必要がある
    （発車したときの遅れ − 目標の遅れ ≧ 10秒）なら遅延回復の規則どおりの走り {"T": 発車から目標の着時刻までの秒, "ceil": 天井, "sec": 区間}、
    そうでなければ None（標準運転曲線どおり）。目標の遅れ（後続がいれば到着間隔がそろうところまで）は留まっても変わらない（遅れと乖離÷2 が同じだけ増える）。"""
    rf = _mods()[1]
    tgt = float(rf.recovery_target_delay(raw))
    d_dep = _f(raw, "total_delay") + max(0.0, float(hold) - 1.0)      # raw は T0+1 の行
    if d_dep < rf.DELAY_RECOVERY_MIN_DELAY or d_dep - tgt < rf.DELAY_RECOVERY_MIN_DELAY:
        return None
    lim = _f(raw, "speed_limit", 0.0)
    if lim <= 0.0:
        return None
    return {"T": float(sched_arr_abs) + tgt - (float(T0) + float(hold)), "ceil": lim, "sec": int(env.section)}


def _forecast(env, fpos, cap=None, rec=None, horizon=480.0, brake_above_cap=True):
    """stop_forecast_ymulti.forecast の写し（本体は変えない）。違いは1つだけ: 駅の制動で駅の手前 STOP_NEAR_KM 以内に止まったら着いたとみなす。
    本体は 0.5m 以内でないと着いたとみなさず、1秒刻みの制動で 0.8m 手前に止まると時間切れ（480秒）まで止まったままになり、
    先行が駅にいればその間を「信号に抑えられた秒」に数えていた（蚕桑→鮎貝・遅延回復の目標 229秒で再現）。fpos: 今からの秒 → 先行の先頭の位置。"""
    SF = _sf()
    CFG, rsm = SF.CFG, SF.rsm
    P = env.arrival_station["position"]
    bc = rsm.get_brake_curve(P)
    x, v, t = env.position, env.speed, 0.0
    held = stopped = 0.0
    sec = env.section
    braking = False
    while t < horizon:
        if x >= P - STOP_NEAR_KM and v <= 0.5:
            break
        tgt = max(env.v_std_table.v_std(sec, x), 8.0)
        if cap is not None:
            tgt = min(tgt, cap)
        atc = SF._atc_line(x)
        if atc is not None:
            tgt = min(tgt, atc - 1.0)
        cb = False
        if fpos is not None:
            lim = fpos(t) - CFG.CBTC_HEAD_MARGIN_KM          # 停止限界
            if lim < P + 0.001:
                need = rsm.moving_stop_distance_m(v, x)
                cb = (lim - x) * 1000.0 - need <= SF.GUARD_M + v / 3.6 * SF.DT
        if braking or v >= bc.speed_at(x) - 0.2:
            braking = True
            a = rsm.brake_accel(x, v)
        elif atc is not None and v > atc - 0.5:
            a = rsm.brake_accel(x, v)
        elif cb:
            a = rsm.brake_accel(x, v)
            held += SF.DT
        elif rec is not None:
            vmax = rec["ceil"] - CFG.FC_REC_CEIL_MARGIN_KMH
            if cap is not None:
                vmax = min(vmax, cap)
            if atc is not None:
                vmax = min(vmax, atc - 1.0)
            late = t + SF.coast_time(sec, x, v) > rec["T"] + CFG.FC_REC_SLACK_S
            if late and v < vmax - 0.5:
                a = rsm.power_accel(x, v)
            elif cap is not None and v > cap + 3.0 and brake_above_cap:
                a = rsm.brake_accel(x, v)
            else:
                a = rsm.coast_accel(x, v)
        elif v < tgt - 0.5:
            a = rsm.power_accel(x, v)
        elif cap is not None and v > cap + 3.0 and brake_above_cap:
            a = rsm.brake_accel(x, v)
        else:
            a = rsm.coast_accel(x, v)
        v2 = max(0.0, v + a * SF.DT)
        x += (v + v2) / 2.0 / 3600.0 * SF.DT
        v = v2
        t += SF.DT
        if v <= 0.5 and x < P - 0.02:
            stopped += SF.DT
            if not cb:
                v = max(v, 1.0)
    return {"stop": stopped, "held": held, "arr": t}


STOP_NEAR_KM = 0.003          # 駅の手前 3m 以内に止まったら着いたとみなす（_forecast）


def own_forecast(env, hold, mode, cap=None, rec=None):
    """自列車が今から hold 秒たってから発車し、標準運転曲線どおり（rec があれば遅延回復の規則どおり・cap があれば上限 cap）に走ったときの見込み
    （stop_forecast_ymulti.forecast と同じ走り方〔_forecast〕・先行の動きは leader_plan）。
    戻り値 {"stop": 駅間で止められる秒, "held": 信号（CBTC）に制動させられる秒, "arr": 発車から次の駅に着くまでの秒}"""
    fpos, _td, _kind = leader_plan(env, mode)
    fp = None if fpos is None else (lambda t: fpos(t + hold))
    r = _forecast(env, fp, cap=cap, rec=rec)
    return {"stop": float(r["stop"]), "held": float(r["held"]), "arr": float(r["arr"])}


def _clear(f):
    return f["stop"] <= 0.0 and f["held"] <= HELD_TOL_S + 1e-9


def free_run_arr(env, hold, rec=None):
    """先行に抑えられなかったときに、発車から次の駅に着くまでの秒（標準運転曲線どおり・rec があれば遅延回復の規則どおり）。"""
    return float(_forecast(env, None, rec=rec)["arr"])


def free_cap(env, hold, mode, rec=None, lo=5.0, hi=70.0, iters=8):
    """あと hold 秒たってから発車し、速度を落として（上限 cap km/h）走れば信号に抑えられない最大の上限（駅間停車防止の運転の見込み。
    stop_forecast_ymulti.stop_free_cap と同じ探し方）。戻り値 (上限, その上限で走ったときの見込み)。上限なしで抑えられなければ (None, 上限なしの見込み)、
    どの速度でも抑えられれば (0.0, 最も遅い上限の見込み)。"""
    f = own_forecast(env, hold, mode, rec=rec)
    if _clear(f):
        return None, f
    best, fb = None, None
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        g = own_forecast(env, hold, mode, cap=mid, rec=rec)
        if _clear(g):
            best, fb, lo = mid, g, mid
        else:
            hi = mid
    if best is None:
        return 0.0, own_forecast(env, hold, mode, cap=5.0, rec=rec)
    return best, fb


def hold_free(env, mode, rec_fn=lambda h: None, cap=HOLD_CAP_S):
    """見込みで、駅間で止められず信号に抑えられる秒も HELD_TOL_S 以下になる、最も短い「あと留まる秒」（今＝発車してよくなった秒の次の秒から数える）。
    rec_fn(hold) は発車したあとの走り方（rec_after）。"""
    def ok(h):
        f = own_forecast(env, h + 1.0, mode, rec=rec_fn(h + 1.0))
        return f["stop"] <= 0.0 and f["held"] <= HELD_TOL_S + 1e-9
    if ok(0):
        return 0
    lo, hi = 0, int(cap)
    if not ok(hi):
        return int(cap)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return int(hi)


# =============================================================================
# 1. 状態を集める（make）
# =============================================================================
def events_at(sim, T):
    """時刻 T までに起きた全列車の各駅の着発（経路の番号 1=羽前成田 … LAST=四季の郷）。LLM に渡すのはここまでの記録だけ。"""
    MS = _mods()[5]
    out = {}
    for un in sim.units:
        if un.kind in ("priv_fwd", "priv_bw"):
            continue
        ev = {"kind": un.kind, "D": float(getattr(un, "D", 0.0)), "arr": {}, "dep": {}}
        for r in range(1, MS.LAST + 1):
            a, d = un.event("arr", r, T), un.event("dep", r, T)
            if a is not None:
                ev["arr"][str(r)] = float(a)
            if d is not None:
                ev["dep"][str(r)] = float(d)
        try:
            ev["sched_dep"] = {str(r): float(un.sched_dep(r)) for r in range(1, MS.LAST + 1)}
        except Exception:
            ev["sched_dep"] = {}
        out[un.name] = ev
    return out


def snap_state(env, u, sim, case, raw, rows, margins, sit, with_fc=True):
    """発車してよくなった秒（T0）の状態を記録する（環境は T0 のまま。raw は「待機」を1歩試した T0+1 の行）。
    with_fc=False なら、留まる秒ごとの見込み（fc。重い）を作らない（【12/09】案A2 の判断は後続の到着見込みと間隔だけで決まる）。"""
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    T0 = float(sim.T)
    k = int(env.dwell_station_index)
    behind, f = [], u.follower
    while f is not None and len(behind) < 4:
        behind.append(X2.unit_info(f, T0, sim))
        f = getattr(f, "follower", None)
    F = behind[0] if behind else None
    st = {"sid": f"{case}_{u.name}{k}", "case": case, "group": group_of(case), "train": u.name, "station": k,
          "station_name": X1.station_name(CFG, k), "T0": T0, "T": T0,
          "day": _f(raw, "planned_interval", _f(raw, "standard_headway")) >= 240.0,
          "sit": sit, "leader_obs": bool(RR.leader_delay_observed(raw)), "raw": raw, "rows": rows,
          "ctx": {"leader": X2.unit_info(u.leader, T0, sim), "follower": F, "follower2": behind[1] if len(behind) > 1 else None,
                  "behind": behind,
                  "dispatches": [{"text": X2.dispatch_text(CFG, x), "train": x["unit"].name, "station": int(x["station"])}
                                 for x in getattr(sim, "dispatches", [])]},
          "hist": {"names": {"leader": None if u.leader is None else u.leader.name,
                             "follower": None if u.follower is None else u.follower.name,
                             "follower2": None if (u.follower is None or u.follower.follower is None) else u.follower.follower.name},
                   "events": events_at(sim, T0)},
          "rec_before": X2.recoverable_before(F, k, [float(m["margin"]) for m in margins], MS),
          "sched_arr_next": float(u.sched_arr(k + 2)), "sched_dep_here": float(u.sched_dep(k + 1)),
          "run_time_next": float(CFG.RUNNING_TIMES[k])}
    if not with_fc:
        return _jsonable(st)
    _fn, td_nom, kind = leader_plan(env, "nom")
    _fx, td_max, _k2 = leader_plan(env, "max")

    def rfn(hold):
        return rec_after(env, raw, hold, st["sched_arr_next"], T0)
    r0 = rfn(1.0)
    fc = {"leader_kind": kind, "dep_nom": td_nom, "dep_max": td_max, "el": float(getattr(env, "forward_dwell_elapsed", 0.0) or 0.0),
          "free_nom": hold_free(env, "nom", rfn), "free_max": hold_free(env, "max", rfn), "opts": {},
          "rec0": r0 is not None, "rec_tgt": float(_mods()[1].recovery_target_delay(raw)),
          "arr_free0": free_run_arr(env, 1.0, r0)}
    for h in TABLE_H:
        o = {}
        rc = rfn(h + 1.0)
        o["rec"] = rc is not None
        for md in ("nom", "max"):
            o[md] = own_forecast(env, h + 1.0, md, rec=rc)
            c, g = free_cap(env, h + 1.0, md, rec=rc)
            o[md + "_cap"] = c                               # None: 標準どおりで抑えられない・0: どの速度でも抑えられる
            o[md + "_cap_arr"] = g["arr"]                    # 上限で走ったときの発車から着くまでの秒
            o[md + "_cap_stop"] = g["stop"]
        fc["opts"][str(h)] = o
    st["fc"] = fc
    return _jsonable(st)


class Cap5:
    """規則どおりで走らせ、各列車の各駅の「最初に発車してよくなった秒」が状況②③なら状態を記録する。"""

    def __init__(self, base, store, case, margins, seen):
        self.base, self.name = base, base.name
        self.store, self.case, self.margins, self.seen = store, case, margins, seen

    def reset(self):
        self.base.reset()

    def act(self, env, u, sim):
        MS = _mods()[5]
        if env.is_dwelling and not getattr(u, "takeover", False):
            k = int(env.dwell_station_index)
            key = (u.name, k)
            if key not in self.seen and not env.forbidden_action[MS.P_]:
                rows = X1._try_rows(env, MS.B_, MS.P_)
                raw = rows["待機"]
                if raw and first_gate(raw):
                    self.seen.add(key)
                    sit = situation(raw)
                    self.seen_log.append({"case": self.case, "train": u.name, "station": k, "T0": float(sim.T), "sit": sit,
                                          "leader_obs": bool(_mods()[2].leader_delay_observed(raw)),
                                          "clear": _f(raw, "forward_clear_remaining_time"), "tsl": _f(raw, "time_to_stop_limit"),
                                          "dispatch": str(raw.get("dispatch_type") or "none")})
                    if sit != "①":
                        self.store.append(snap_state(env, u, sim, self.case, raw, rows, self.margins, sit))
        return self.base.act(env, u, sim)


def _make_case(task):
    sim = X2._setup()
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    scen = case_scen(task["case"])
    store, seen, log = [], set(), []
    drivers = []
    for _tr in scen["trains"]:
        d = Cap5(E.make_driver("rule"), store, task["case"], task["margins"], seen)
        d.seen_log = log
        drivers.append(d)
    sim.setup(scen, drivers)
    sim.run(until_tail=True)
    units = {u.name: u for u in sim.units if isinstance(u, MS.LifeUnit)}
    for st in store:
        dep = units[st["train"]].event("dep", st["station"] + 1, sim.T)
        st["v30_dep_T"] = None if dep is None else float(dep)
    return {"states": store, "log": log}


def make(a):
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(IN_DIR, exist_ok=True)
    mpath = os.path.join(IN_DIR, "route_margin.json")
    if os.path.exists(mpath):
        margins = json.load(open(mpath, encoding="utf-8"))
    else:
        margins = X2._measure_margins()
        json.dump(margins, open(mpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    MSC = _mods()[4]
    names = [s["name"] for s in MSC.ma_cases()]
    if a.cases:
        names = [n for n in names if n in a.cases]
    tasks = [{"case": n, "margins": margins} for n in names]
    t0 = time.time()
    states, logs = [], []
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        for n, r in zip(names, ex.map(_make_case, tasks)):
            states += r["states"]
            logs += r["log"]
            print(f"  {n}: 状況②③ {len(r['states'])}（停車の判断 {len(r['log'])}）  {time.time() - t0:.0f}秒", flush=True)
    with open(os.path.join(IN_DIR, "states.jsonl"), "w", encoding="utf-8") as fh:
        for st in states:
            fh.write(json.dumps(st, ensure_ascii=False) + "\n")
    import pandas as pd
    pd.DataFrame(logs).to_csv(os.path.join(IN_DIR, "停車の判断の一覧.csv"), index=False, encoding="utf-8-sig")
    write_list(states)
    print(f"状態 {len(states)}（{time.time() - t0:.0f}秒）→ {IN_DIR}", flush=True)
    return 0


def load_states(selected=True):
    """集めた状態（selected=True なら select で選んだものだけ。選んでいなければ全部）。"""
    states = [json.loads(l) for l in open(os.path.join(IN_DIR, "states.jsonl"), encoding="utf-8")]
    margins = json.load(open(os.path.join(IN_DIR, "route_margin.json"), encoding="utf-8"))
    sp = os.path.join(IN_DIR, "selected.json")
    if selected and os.path.exists(sp):
        keep = json.load(open(sp, encoding="utf-8"))["sids"]
        order = {sid: i for i, sid in enumerate(keep)}
        states = sorted([st for st in states if st["sid"] in order], key=lambda st: order[st["sid"]])
    return states, margins


def conflict_kind(st):
    """今すぐ発車してそのまま走ったときの見込み: "nom"＝目安でも信号に抑えられる／"max"＝遅くとも の場合だけ／"none"＝抑えられない。"""
    o = st["fc"]["opts"]["0"]
    if o["nom"]["stop"] > 0.0 or o["nom"]["held"] > HELD_TOL_S:
        return "nom"
    if o["max"]["stop"] > 0.0 or o["max"]["held"] > HELD_TOL_S:
        return "max"
    return "none"


def select(a):
    """正解を作る状態を選ぶ（走らせ直しは1本約4分なので全部はできない）。層＝群 × 始発駅か × 見込みの衝突 × 先行の遅れの観測 × 遅延回復。
    層ごとに √件数 で配り（各層1つ以上）、層の中はケースが偏らないように順に取る。"""
    import random
    states, _m = load_states(selected=False)
    rng = random.Random(a.seed)
    strata = defaultdict(list)
    for st in states:
        key = (st["group"], st["station"] == 0, conflict_kind(st), bool(st["leader_obs"]), bool(st["fc"].get("rec0")))
        strata[key].append(st)
    keys = sorted(strata, key=str)
    w = {k: math.sqrt(len(strata[k])) * (0.5 if k[1] else 1.0) for k in keys}      # 始発駅は似た状態が多いので半分
    tot = sum(w.values())
    quota = {k: max(1, int(round(a.n * w[k] / tot))) for k in keys}
    out = []
    for k in keys:
        by_case = defaultdict(list)
        for st in strata[k]:
            by_case[st["case"]].append(st)
        for v in by_case.values():
            rng.shuffle(v)
        cases = sorted(by_case)
        rng.shuffle(cases)
        picked = []
        while len(picked) < min(quota[k], len(strata[k])):
            for c in cases:
                if by_case[c] and len(picked) < quota[k]:
                    picked.append(by_case[c].pop())
        out += picked
    out.sort(key=lambda st: (int(st["case"].split("_")[1]), st["T0"], st["train"]))
    json.dump({"seed": a.seed, "n": len(out), "sids": [st["sid"] for st in out]},
              open(os.path.join(IN_DIR, "selected.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    import pandas as pd
    df = pd.DataFrame([{"group": k[0], "始発駅": k[1], "衝突": k[2], "先行の遅れを観測": k[3], "遅延回復": k[4],
                        "状態": len(strata[k]), "選んだ": sum(1 for st in out if st in strata[k])} for k in keys])
    df.to_csv(os.path.join(IN_DIR, "選んだ状態の層.csv"), index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print(f"選んだ状態 {len(out)} / {len(states)}")
    return 0


def write_list(states):
    import pandas as pd
    rows = []
    for st in states:
        raw, fc = st["raw"], st["fc"]
        L = st["ctx"]["leader"] or {}
        F = st["ctx"]["follower"] or {}
        rows.append({"sid": st["sid"], "case": st["case"], "group": st["group"], "train": st["train"], "station": st["station_name"],
                     "T0": st["T0"], "sit": st["sit"], "leader_obs": st["leader_obs"], "dispatch": raw.get("dispatch_type"),
                     "delay": _f(raw, "total_delay"), "clear": _f(raw, "forward_clear_remaining_time"), "tsl": _f(raw, "time_to_stop_limit"),
                     "hdev": _f(raw, "headway_deviation"), "leader": L.get("name"), "leader_where": "dwell" if L.get("dw") else "run",
                     "leader_delay": L.get("delay"), "follower": F.get("name"), "follower_delay": F.get("delay"),
                     "n_behind": len(st["ctx"]["behind"]), "leader_kind": fc["leader_kind"], "dep_nom": fc["dep_nom"], "dep_max": fc["dep_max"],
                     "free_nom": fc["free_nom"], "free_max": fc["free_max"],
                     "held0_nom": fc["opts"]["0"]["nom"]["held"], "stop0_nom": fc["opts"]["0"]["nom"]["stop"],
                     "held0_max": fc["opts"]["0"]["max"]["held"], "stop0_max": fc["opts"]["0"]["max"]["stop"],
                     "conflict": conflict_kind(st), "rec0": fc.get("rec0"), "rec_tgt": fc.get("rec_tgt"), "arr_free0": fc.get("arr_free0"),
                     "cap0_nom": fc["opts"]["0"].get("nom_cap"), "cap0_max": fc["opts"]["0"].get("max_cap"),
                     "v30_h": None if st.get("v30_dep_T") is None else held_s_of(st["v30_dep_T"], st["T0"])})
    pd.DataFrame(rows).to_csv(os.path.join(IN_DIR, "状態の一覧.csv"), index=False, encoding="utf-8-sig")


# =============================================================================
# 2. 走らせ直し（truth）: その停車だけ決め方を変え、ほかは規則のまま最後まで
# =============================================================================
class StopDriver:
    """1本の列車の1つの停車（駅 k・T0 から）だけ決め方を変える。ほかの秒は規則どおり。
    留める間も元の運転者（規則）の act を呼んで捨てる（規則の評価が引く近い状態のキャッシュの引き方を、規則どおりの走りとそろえるため。
    呼ばないと、留める秒が同じでも結果がわずかにずれる〔その2: 同じ発車でも J が最大 1.6 秒揺れた〕）。
    how: ("h", 秒) 今（T0+1）から h 秒留めて発車／("L",) 先行が次の駅を発車するまで／("v31",) この停車だけ規則 v31／("nng",) この停車だけ報酬NN の1歩貪欲／
         ("ask", 関数) T0 に関数（LLM など）で決める〔閉じた走らせ方〕"""

    def __init__(self, base, station, T0, how):
        self.base, self.name = base, base.name
        self.station, self.T0, self.how = int(station), float(T0), how
        self.dep_T = None

    def reset(self):
        self.base.reset()

    def _here(self, env, sim):
        return env.is_dwelling and int(env.dwell_station_index) == self.station and float(sim.T) >= self.T0 - 0.5 and self.dep_T is None

    def act(self, env, u, sim):
        CFG, rf, RR, E, MSC, MS, Actions = _mods()
        if not self._here(env, sim):
            return self.base.act(env, u, sim)
        T = float(sim.T)
        kind = self.how[0]
        if kind == "v31":
            old = CFG.HOLD_ONLY_IF_LEADER_DELAYED
            CFG.HOLD_ONLY_IF_LEADER_DELAYED = True
            try:
                a = self.base.act(env, u, sim)
            finally:
                CFG.HOLD_ONLY_IF_LEADER_DELAYED = old
        elif kind == "nng":
            self.base.act(env, u, sim)
            a = nn_greedy(env)
        else:
            self.base.act(env, u, sim)
            if kind == "h":
                a = MS.B_ if T < self.T0 + 1.0 + float(self.how[1]) - 0.5 else MS.P_
            elif kind == "L":
                ld = u.leader
                a = MS.P_ if (ld is None or ld.event("dep", self.station + 2, T) is not None) else MS.B_
            else:
                raise ValueError(self.how)
        if a == MS.P_ and env.forbidden_action[MS.P_]:
            a = MS.B_
        if a == MS.P_:
            self.dep_T = T
        return a


def nn_greedy(env):
    """報酬NN の1歩貪欲（sim.rule_greedy と同じ選び方を reward_mode="nn" で）。"""
    MS = _mods()[5]
    snap = env.snapshot()
    mode0 = env.reward_mode
    forb = list(env.forbidden_action)
    order = [MS.B_, MS.P_] if env.is_dwelling else [int(env.pre_action)] + [a for a in (MS.C_, MS.P_, MS.B_) if a != int(env.pre_action)]
    best, bv = None, -1e9
    for a in order:
        if forb[a]:
            continue
        env.restore(snap)
        env.reward_mode = "nn"
        env.begin_step(a)
        env.advance()
        env.finish_step()
        v = float(env.last_llm_reward)
        if v > bv + 1e-9:
            best, bv = a, v
    env.restore(snap)
    env.reward_mode = mode0
    return best if best is not None else MS.B_


def unit_events(sim):
    """【12/09 利用者の問い「到着間隔が一定になるのが望ましい」】全列車（走行表の先行・A〜E・後続モデル）の各駅の着・発の時刻と、
    W と同じ数え方で両端に置くダイヤどおりの仮想の列車の情報。前の記録（truth.jsonl・closed*.jsonl）はまとめの値だけで、着の間隔を数えられなかった。"""
    MS = _mods()[5]
    lives = [u for u in sim.units if isinstance(u, MS.LifeUnit)]
    units = []
    for u in sim.units:
        if u.kind in ("priv_fwd", "priv_bw"):
            continue
        d = {"name": u.name, "kind": u.kind, "D": float(u.D) if getattr(u, "D", None) is not None else None, "arr": {}, "dep": {}}
        for r in range(0, MS.LAST + 1):
            for kd in ("arr", "dep"):
                t = u.event(kd, r, sim.T)
                if t is not None:
                    d[kd][str(r)] = float(t)
        units.append(d)
    hw0 = (lives[-1].D - lives[0].D) / (len(lives) - 1) if len(lives) > 1 else None
    meta = {"has_pred": any(u.kind == "replay" for u in sim.units), "has_succ": any(u.kind == "tail" for u in sim.units),
            "hw0": hw0, "D_first": float(lives[0].D), "D_last": float(lives[-1].D), "last": int(MS.LAST),
            "arr_rel": {str(k): float(v) for k, v in MS.SCHED_ARR_REL.items()}, "dep_rel": {str(k): float(v) for k, v in MS.SCHED_DEP_REL.items()}}
    return {"units": units, "meta": meta}


def _outcome(sim, scen, train, station):
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    summ, trains, _stations = E.episode_metrics(sim, scen, "rule")
    pt = X2.passenger_time(sim)
    u = [x for x in sim.units if isinstance(x, MS.LifeUnit) and x.name == train][0] if train else None
    dep = None if u is None else u.event("dep", int(station) + 1, sim.T)
    tr = {r["train"]: r for r in trains}
    return {"W": float(summ["W_mean"]), "delay_sum": float(summ["delay_sum"]), "delay_max": float(summ["delay_max"]),
            "failures": int(summ["failures"]), "stop_mid_s": int(summ["stop_mid_s"]), "held_s": int(summ["held_s"]),
            "switches": int(summ["switches"]), "short_phases": int(summ["short_phases"]), "energy_kwh": float(summ["energy_kwh"]),
            "suspended": bool(summ["suspended"]), "dep_T": None if dep is None else float(dep),
            "train_stop_mid_s": None if u is None else int(tr[train]["stop_mid_s"]),
            "train_held_s": None if u is None else int(tr[train]["held_s"]), **pt, "ev": unit_events(sim)}


def _truth_one(task):
    sim = X2._setup()
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    scen = case_scen(task["case"])
    opt = task["opt"]
    drivers = []
    for tr in scen["trains"]:
        d = E.make_driver("rule")
        if opt != "v30" and tr["name"] == task["train"]:
            if opt in ("L", "v31", "nng"):
                how = (opt,)
            else:
                how = ("h", int(opt))
            d = StopDriver(d, task["station"], task["T0"], how)
        drivers.append(d)
    t0 = time.time()
    sim.setup(scen, drivers)
    sim.run(until_tail=True)
    out = _outcome(sim, scen, task["train"], task["station"])
    out.update({"sid": task["sid"], "opt": str(opt), "T0": float(task["T0"]), "wall_s": round(time.time() - t0, 1)})
    if out["dep_T"] is not None:
        out["h"] = held_s_of(out["dep_T"], task["T0"])
    return out


def held_s_of(dep_T, T0):
    """留まった秒（「今」＝状態の時刻 T0+1 から数える。プロンプトの「あと h 秒」・走らせ直しの h と同じ数え方）。
    発車の記録（dep）は発車を選んだ秒の1秒後に付くので dep − (T0+2)。規則は T0 に発車を選べるので −1（今より1秒早い）もある。
    【12/08 夜】始めは dep − (T0+1) で数えていて、h 秒留めた走らせ直しが h+1 秒と出ていた（走らせ直しそのものは正しい）。"""
    return float(dep_T) - (float(T0) + 2.0)


TRUTH_FILE = "truth.jsonl"
TRUTH_EV_FILE = "truth_ev.jsonl"         # 【12/09】着・発の時刻つきで走らせ直したもの（到着の間隔で比べ直すため）


def load_truth(fname=TRUTH_FILE):
    path = os.path.join(IN_DIR, fname)
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            if d.get("dep_T") is not None and d.get("T0") is not None:
                d["h"] = held_s_of(d["dep_T"], d["T0"])
            out[(d["sid"], d["opt"])] = d
    return out


def _truth_safe(task):
    """_truth_one の例外を値で返す（imap_unordered は例外で止まるため）。"""
    try:
        return _truth_one(task)
    except Exception as e:  # noqa: BLE001
        return {"__error__": f"{type(e).__name__}: {str(e)[:200]}", "sid": task.get("sid"), "opt": str(task.get("opt"))}


def run_truth(tasks, workers, fname=TRUTH_FILE):
    """足りない走らせ直しをする（tasks: [{"sid", "case", "train", "station", "T0", "opt"}]）。
    【12/09】ProcessPoolExecutor(max_tasks_per_child=4) は Python 3.11 で、仕事を終えたワーカーが抜けたときに代わりを立てないことがあり
    （空きの数え方の不具合）、約100本でワーカーが0になって止まった。multiprocessing.Pool（spawn・maxtasksperchild=4）にした。"""
    import multiprocessing as mp
    have = load_truth(fname)
    tasks = [t for t in tasks if (t["sid"], str(t["opt"])) not in have]
    seen, uniq = set(), []
    for t in tasks:
        key = (t["sid"], str(t["opt"]))
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    if not uniq:
        return 0
    path = os.path.join(IN_DIR, fname)
    t0 = time.time()
    print(f"{time.strftime('%H:%M:%S')} 走らせ直し {len(uniq)} 本（並列 {workers}・{fname}）", flush=True)
    n = 0
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(_truth_safe, uniq, chunksize=1):
            if "__error__" in r:
                print(f"  誤り: {r['sid']} {r['opt']}: {r['__error__']}", flush=True)
                continue
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(_jsonable(r), ensure_ascii=False) + "\n")
            n += 1
            if n % 20 == 0 or n == len(uniq):
                el = time.time() - t0
                print(f"  {n}/{len(uniq)}  {el / 60:.0f}分（残り約 {el / n * (len(uniq) - n) / 60:.0f}分）", flush=True)
    return n


# =============================================================================
# 【12/09 利用者の判断】案A2: 状況②③では、先行が詰まっていることを理由には留まらない（先行の様子に応じて走りながら早めに惰行すればよい）。
# ただし、遅れている列車より前を走る列車は、今までどおり駅で時間調整する（延発整理）。
# =============================================================================
A2_FILE = "a2_holds.json"
A2_NAME = "案A2（延発整理つき）"


def planned_ahead(st):
    """自列車とすぐ前の列車のダイヤの間隔（羽前成田の発車の差）。先頭（A）の前は走行表の先行（scen["replay"]["headway"]）。"""
    scen = case_scen(st["case"])
    names = [t["name"] for t in scen["trains"]]
    D = {t["name"]: float(t["D"]) for t in scen["trains"]}
    i = names.index(st["train"])
    if i > 0:
        return D[names[i]] - D[names[i - 1]]
    rp = scen.get("replay") or {}
    return float(rp["headway"]) if rp.get("headway") is not None else None


def planned_behind(st):
    """自列車とすぐ後ろの列車のダイヤの間隔（羽前成田の発車の差）。最後尾（E）の後ろは、すぐ前の列車との間隔と同じとみなす。"""
    scen = case_scen(st["case"])
    names = [t["name"] for t in scen["trains"]]
    D = {t["name"]: float(t["D"]) for t in scen["trains"]}
    i = names.index(st["train"])
    if i + 1 < len(names):
        return D[names[i + 1]] - D[names[i]]
    return D[names[i]] - D[names[i - 1]] if i > 0 else None


def a2_hold(st, margins):
    """案A2 の「あと留まる秒」（今＝T0+1 から）と根拠。
    間隔は、この駅を発車する時刻で数えた見込み（その3 の後続の到着見込み X3.follower_estimate と X3.intervals。誤差は約5秒）:
      a＝先行がこの駅を発車してから自列車が発車するまで・b＝自列車が発車してから後続がこの駅を発車するまで（見込み）。
    遅れはダイヤの間隔（前 Ha・後ろ Hb）からのずれで測る（【12/09 直し】始めは間隔そのものを比べ、ダイヤが不等間隔〔M5_10 の 90秒・150秒〕なのを
    後続の遅れと取り違えて留まっていた）。
    先行が遅れて前の間隔が詰まっている分は数えない: a' = max(a, Ha)（先行のための待ちは走りながらの早めの惰行に任せる）。
    留まり始めるのは、後続の遅れ（b − Hb）が自列車の遅れ（a' − Ha）より 60秒（rf.spacing_hold_threshold。日中は None で留まらない）以上大きいとき。
    留まるのは (a' + h − Ha) − (b(h) − Hb) が −10秒（CFG.SPACING_HOLD_END_S・v28）以上になるまで（留まる1秒ごとに a' は1秒広がり、b は1秒縮む）。
    後続が前の列車（自列車）を待って駅に止まっている（指令の待ち・発車すると停止限界で止まる）ときは留まらない（【12/09 直し】留まると後続も同じだけ
    遅れて後ろの間隔は縮まない。M5_20 の C で55秒留まり、W・到着の間隔とも悪くなった）。"""
    CFG, rf = _mods()[:2]
    raw = st["raw"]
    info = {"why": "", "a0": None, "b0": None, "Ha": None, "Hb": None, "excess": None, "th": None}
    if "後続列車なし" in str(raw.get("backward_info", "")):
        return 0, {**info, "why": "後続なし"}
    th = rf.spacing_hold_threshold(raw)
    if th is None:
        return 0, {**info, "why": "日中（駅の間隔調整なし）"}
    F = st["ctx"]["follower"]
    if F is not None and F.get("dw") and F.get("reason") in ("dispatch_wait", "blocked"):
        return 0, {**info, "why": f"後続は前の列車を待って停車中（{F.get('reason')}）"}
    ld = X3.leader_dep_here(st)
    if ld is None:
        return 0, {**info, "why": "先行の発車の記録なし"}
    Ha = planned_ahead(st)
    if Ha is None:
        Ha = _f(raw, "planned_interval", _f(raw, "standard_headway"))
    Hb = planned_behind(st)
    if Hb is None:
        return 0, {**info, "why": "後ろのダイヤの間隔なし"}
    est = X3.follower_estimate(st, margins)
    now = float(st["T"]) + 1.0
    if est.get("ok"):
        def b_of(h):
            return float(X3.intervals(st, est, float(h))["b"])
        a0 = float(X3.intervals(st, est, 0.0)["a"])
        src = "後続の到着見込み"
    elif F is not None and (str(F.get("phase")) == "approach" or not F.get("agent")):
        # 後続がまだあやめ公園から進入している途中（羽前成田の停車）か、運転者でない列車（後続モデル）: 後続のこの駅のダイヤの発車＋今の遅れで発車する見込み
        f_dep = float(st["sched_dep_here"]) + float(Hb) + max(0.0, float(F.get("delay") or 0.0))

        def b_of(h):
            return max(f_dep, now + h + X3.ENTER_AFTER_S + X2.STD_DWELL_S) - (now + h)
        a0 = now - float(ld)
        src = "後続の遅れとダイヤ（進入中・後続モデル）"
    else:
        return 0, {**info, "why": "見込みなし"}
    Ha, Hb = float(Ha), float(Hb)
    a0p = max(a0, Ha)
    b0 = b_of(0)
    ex = (b0 - Hb) - (a0p - Ha)                  # 後続の遅れ − 自列車の遅れ（ダイヤの間隔からのずれ）
    info = {"why": "", "a0": a0, "b0": b0, "Ha": Ha, "Hb": Hb, "excess": ex, "th": float(th), "src": src}
    if ex < float(th):
        return 0, {**info, "why": "後続の遅れが自列車より小さい（基準未満）"}
    for h in range(0, HOLD_CAP_S + 1):
        if (a0p + h - Ha) - (b_of(h) - Hb) >= -float(CFG.SPACING_HOLD_END_S):
            return int(h), {**info, "why": "延発整理"}
    return HOLD_CAP_S, {**info, "why": "延発整理（上限）"}


def a2_holds(states=None, margins=None, refresh=False):
    """全状態の案A2 の秒（控え a2_holds.json。sid → {"h", 根拠}）。"""
    path = os.path.join(IN_DIR, A2_FILE)
    if os.path.exists(path) and not refresh:
        return json.load(open(path, encoding="utf-8"))
    if states is None:
        states, margins = load_states(selected=False)
    out = {}
    for st in states:
        h, info = a2_hold(st, margins)
        out[st["sid"]] = {"h": int(h), **_jsonable(info)}
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


def method_opts(st, truth, answers):
    """各決め方が選んだ「あと留まる秒」（走らせ直しの選択肢の名前）。まだ決まっていない決め方は入れない。"""
    out = {"すぐ発車": "0", "見込みの規則（目安）": str(int(st["fc"]["free_nom"])), "見込みの規則（遅くとも）": str(int(st["fc"]["free_max"])),
           "先行の発車まで": "L", "規則 v30": "v30", "規則 v31": "v31", "報酬NN の1歩貪欲": "nng"}
    a2 = a2_holds()
    if st["sid"] in a2:
        out[A2_NAME] = str(int(a2[st["sid"]]["h"]))
    for cond in CONDS:
        a = answers.get(f"{cond}|{st['sid']}")
        if a and not a.get("error"):
            out[f"LLM {cond}"] = "L" if a["hold_type"] == "先行の発車まで" else str(int(a["hold_more_s"]))
    return out


def truth(a):
    states, _m = load_states()
    if a.sids:
        states = [st for st in states if st["sid"] in a.sids]
    answers = load_answers()
    passes = [[], [], []]           # 1: 確かめ（v30 と同じ秒）・2: 各決め方の秒・3: 残りの秒（先に終わった分でまとめを見られる順）
    for st in states:
        base = {"sid": st["sid"], "case": st["case"], "train": st["train"], "station": st["station"], "T0": st["T0"]}
        first = ["v30"]
        if st.get("v30_dep_T") is not None:            # 確かめ: 規則 v30 と同じ秒だけ留めた走らせ直しが「v30」と同じになるか
            hv = int(round(held_s_of(st["v30_dep_T"], st["T0"])))
            if hv >= 0:
                first.append(str(hv))
        second = [o for o in method_opts(st, {}, answers).values()]
        third = [str(h) for h in HGRID] + ["L", "v31", "nng"]
        seen = set()
        for i, group in enumerate((first, second, third)):
            for o in group:
                if o not in seen:
                    seen.add(o)
                    passes[i].append({**base, "opt": o})
    run_truth(passes[0] + passes[1] + passes[2], a.workers, TRUTH_EV_FILE if getattr(a, "ev", False) else TRUTH_FILE)
    print("終わり", flush=True)
    return 0


# =============================================================================
# 3. LLM に聞く（run）
# =============================================================================
HEAD5 = ("あなたは鉄道の運転士・運転整理の専門家です。山形鉄道（羽前成田→白兎→蚕桑→鮎貝→四季の郷の5駅）を、複数の列車が続いて走っています。"
         "ある列車が駅に停車していて、最低停車時間とダイヤの発車時刻を過ぎ、今すぐ発車できる状態です。ただし先行列車がまだ次の駅にいるか次の駅に向かって走っていて、"
         "今すぐ発車すると、次の駅の手前で信号（CBTC）に速度を抑えられたり、止められたり（駅間停車）するおそれがあります。"
         "前後の列車の様子と算出済みの見込みから、この列車が「あと何秒この駅に留まるのがよいか」を判断してください。"
         "数値の基準は与えないので、運用の方針と見込みから総合的に判断してください。")

POLICY5 = """# 運用の方針（この路線を運用する人の考え）
- 列車が一定の間隔で来ることは、乗客にとって定時性と同じくらい大切である。
- 駅と駅の間で信号に止められること（駅間停車）は、乗客に不安と不快を与えるので避けたい。信号に速度を抑えられて減速・加速を繰り返す運転も、
  乗り心地とエネルギーの点で望ましくない。
- 一方で、駅に留まると、自列車に乗っている乗客の時間が延び、この先の駅で自列車を待つ乗客の待ち時間も延びる。後ろの列車も自列車に詰まって
  駅を出るのが遅れ、遅れが後ろの列車へ次々に広がる。
- 次の駅に着く時刻が先行の発車で決まってしまうときは、駅に留まっても、発車して速度を落として走っても、着く時刻はほぼ同じになる。
  駅に留まれば、この駅で発車までに来た乗客が乗れる（その分、後続との間隔は縮む）。どちらがよいかは、この駅の前後の間隔による。
- ラッシュ時（運転間隔が約90〜120秒の時間帯）は列車が詰まっているので、駅に留まった影響が後ろの列車へ広がりやすい。"""


def _nm(d):
    if d is None:
        return "（いない）"
    return f"列車{d['name']}" if d.get("kind") == "life" else "ダイヤどおりに走る列車"


def _ego_block(st):
    CFG = _mods()[0]
    raw = st["raw"]
    pi = _f(raw, "planned_interval", _f(raw, "standard_headway"))
    k = int(st["station"])
    n_left = len(CFG.STATION_INDICES) - 1 - k
    over = max(-_f(raw, "sched_dep_remaining"), 0.0) + 0.0 if raw.get("sched_dep_remaining") not in (None, "") else 0.0
    disp = [x for x in st["ctx"].get("dispatches") or []]
    lines = [f"# 今の状況（自列車・列車{st['train']}）",
             f"- 時間帯: {'日中' if st['day'] else 'ラッシュ時'}（ダイヤの運転間隔 {pi:.0f} 秒）",
             f"- 駅: {st['station_name']}（羽前成田から{k + 1}駅目。終点の四季の郷まであと{n_left}駅）に停車中",
             f"- 停車してから {_f(raw, 'dwell_elapsed'):.0f} 秒。最低停車時間（{_f(raw, 'dwell_min', 30.0):.0f}秒）とダイヤの発車時刻を過ぎている"
             f"（ダイヤの発車時刻から {over:+.0f} 秒）。今すぐ発車できる",
             f"- 自列車の遅れ: {_f(raw, 'total_delay'):+.0f} 秒"]
    if disp:
        for x in disp:
            lines.append(f"- 指令: 列車{x['train']}について「{x['text']}」")
    else:
        lines.append("- 指令は出ていない")
    return "\n".join(lines)


def _leader_hist(st, name):
    """先行のこれまでの駅の停車で、標準より3秒以上長かったもの（突発的な遅延の観測）。"""
    CFG = _mods()[0]
    ev = (st["hist"]["events"] or {}).get(name) or {}
    out = []
    for r in range(2, 6):
        a, d = ev.get("arr", {}).get(str(r)), ev.get("dep", {}).get(str(r))
        if a is None or d is None:
            continue
        dw = d - a
        std = float(CFG.std_dwell(r - 1))
        sd = (ev.get("sched_dep") or {}).get(str(r))
        late_dep = (d - sd) if sd is not None else 0.0
        if dw >= std + 3.0 and late_dep >= 3.0:
            out.append((X1.station_name(CFG, r - 1), dw, dw - std))
    return out


def _leader_block(st):
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    L = st["ctx"]["leader"]
    fc = st["fc"]
    k = int(st["station"])
    here, nxt = st["station_name"], X1.station_name(CFG, k + 1)
    now = float(st["T"]) + 1.0
    lines = [f"# 先行列車（{_nm(L)}）の様子"]
    if L is None:
        lines.append("- いない")
        return "\n".join(lines)
    ld = X3.leader_dep_here(st)
    if ld is not None:
        lines.append(f"- この駅（{here}）を今から {now - ld:.0f} 秒前に発車した。")
    lines.append(f"- 今は{X2._where(CFG, MS, L)}。遅れ {L['delay']:+.0f} 秒。")
    if L.get("kind") == "life":
        hx = _leader_hist(st, L["name"])
        if hx:
            lines.append("- これまでの駅の停車: " + "、".join(f"{s}で {dw:.0f} 秒（標準より {ex:.0f} 秒長い）" for s, dw, ex in hx)
                         + "＝突発的な遅延を観測した。")
        else:
            lines.append("- これまでの駅で、停車の延び（突発的な遅延）は観測していない。")
    else:
        lines.append("- この列車はダイヤどおりに走っている（停車は標準どおり）。")
    lines.append(f"- {nxt}での停車: 標準は30秒。予告のない停車の延び（突発的な遅延）があると最大30秒長くなる（延びるかどうかは前もって分からない）。")
    kind = fc["leader_kind"]
    if kind == "dwell":
        el = fc["el"]
        if el > 30.5:
            lines.append(f"  今 {nxt}に停車してから {el:.0f} 秒で、標準の停車30秒を {el - 30.0:.0f} 秒過ぎても止まっている（延びを観測している）。")
        else:
            lines.append(f"  今 {nxt}に停車してから {el:.0f} 秒（延びはまだ観測していない）。")
    dn, dx = max(0.0, fc["dep_nom"] - 1.0), max(0.0, fc["dep_max"] - 1.0)
    base = "延びを観測した分から見込んだ値" if (kind == "dwell" and fc["el"] > 30.5) else "延びが無いとき"
    lines.append(f"- {_nm(L)}が{nxt}を発車する見込み: 目安は今から約 {dn:.0f} 秒後（{base}）、遅くとも約 {dx:.0f} 秒後（延びが最大のとき）。")
    return "\n".join(lines)


def _cap_text(o, md, run_free):
    """速度を落として抑えられずに走るときの見込みの文（md: nom・max）。"""
    c = o.get(md + "_cap")
    if c is None:
        return "速度を落とさなくても信号に抑えられない"
    if c <= 5.5:
        return f"速度を落としても信号に抑えられ、駅の手前で止められる（約 {o[md + '_cap_stop']:.0f} 秒）"
    return (f"上限 約 {c:.0f} km/h まで速度を落として走れば、信号に抑えられずに着く（抑えられないときより約 "
            f"{max(0.0, o[md + '_cap_arr'] - run_free):.0f} 秒遅く着く）")


def _run_how(st):
    """発車したあとの走り方の説明（遅れていて取り戻す必要があれば遅延回復の運転）。"""
    fc = st["fc"]
    if fc.get("rec0"):
        tgt = float(fc.get("rec_tgt") or 0.0)
        aim = "定刻" if tgt < 0.5 else f"ダイヤより約 {tgt:.0f} 秒遅れ"
        return f"遅れを取り戻す運転（遅延回復: 制限速度の少し下まで加速し、{aim}で着けるようになったら惰行する）"
    return "標準運転曲線どおりの運転（ダイヤどおりの速さ）"


def _own_block(st):
    CFG = _mods()[0]
    fc = st["fc"]
    k = int(st["station"])
    nxt = X1.station_name(CFG, k + 1)
    o = fc["opts"]["0"]
    rs = float(st["run_time_next"])
    af = float(fc.get("arr_free0") or rs)

    def need(x):
        return "今すぐ発車してよい" if int(x) <= 0 else f"あと約 {int(x)} 秒 この駅に留まる必要がある"
    lines = ["# 自列車の走行の見込み（算出済みの概算。先行の動きは上の見込みどおり、自列車は先行に近づいたら信号に従って減速するとした）",
             f"- 発車したあとは{_run_how(st)}で走る。先行に抑えられなければ、{nxt}まで約 {af:.0f} 秒で着く（標準の運転時分は {rs:.0f} 秒）。",
             f"- 今すぐ発車してこの走り方のまま走ると、{nxt}の手前で: 先行が目安どおりに発車すれば、信号に速度を抑えられるのは約 {o['nom']['held']:.0f} 秒・"
             f"止められる（駅間停車）のは約 {o['nom']['stop']:.0f} 秒。先行の発車が遅くとも の時刻になれば、抑えられるのは約 {o['max']['held']:.0f} 秒・"
             f"止められるのは約 {o['max']['stop']:.0f} 秒。",
             "- 自列車は発車したあとも先行の位置と見込みを毎秒見直し、信号に抑えられそうなら速度を落として（上限の速度で惰行して）走る"
             "（駅に留まる代わりに、走りながら時間を調整する運転。先行の停車の延びを途中で観測すれば、さらに速度を落とす）。"
             f"今すぐ発車した場合: 先行が目安どおりなら{_cap_text(o, 'nom', af)}。遅くとも の場合は{_cap_text(o, 'max', af)}。",
             f"- 速度を落とさずに、信号に抑えられずに走るには: 先行が目安どおりなら{need(fc['free_nom'])}。遅くとも の場合は{need(fc['free_max'])}。"]
    return "\n".join(lines)


def _behind_block(st, margins):
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    beh = st["ctx"]["behind"]
    here = st["station_name"]
    lines = ["# 後ろの列車の様子（CBTC と運行の記録で分かる量と、各列車が従う運転の規則から求めた概算）"]
    if not beh:
        lines.append("- 後ろに列車はいない")
        return "\n".join(lines), None
    F = beh[0]
    est = X3.follower_estimate(st, margins)
    if est.get("ok"):
        lines.append(f"## 後続列車（列車{F['name']}）")
        lines += X3._obs_lines(st, est, CFG, MS)
        lines += X3._mode_lines(st, est, CFG)
        lines.append(f"- 列車{F['name']}がこの駅（{here}）に着くのは今から約 {est['arr']:.0f} 秒後の見込み（ダイヤどおりの速さなら約 {est['std_arr']:.0f} 秒後）。")
        lines.append(f"- 自列車が今から約 {max(0.0, est['arr'] - X3.ENTER_AFTER_S):.0f} 秒より長く留まると、列車{F['name']}は駅の手前で止まって待つことになる"
                     "（自列車が発車してから約15秒で、すぐ後ろの列車が駅に入れる）。")
    else:
        lines.append(f"- 後続列車（{_nm(F)}）: {X2._where(CFG, MS, F)}。遅れ {F['delay']:+.0f} 秒。")
        est = None
    for j, B in enumerate(beh[1:], start=2):
        lines.append(f"- {j}本後ろ（{_nm(B)}）: {X2._where(CFG, MS, B)}。遅れ {B['delay']:+.0f} 秒。")
    lines.append(f"（後ろに続く列車は {len(beh)} 本。自列車が留まると、後続は自列車に詰まって駅を出るのが遅れ、その後ろの列車も順に遅れることがある）")
    return "\n".join(lines), est


def _interval_lines(st, est):
    if est is None or X3.leader_dep_here(st) is None:
        return []
    raw = st["raw"]
    H = _f(raw, "planned_interval", _f(raw, "standard_headway"))
    i0 = X3.intervals(st, est, 0.0)
    return ["# 今の前後の間隔（この駅を発車する時刻で数えた時間の間隔）",
            f"- 今すぐ発車すると: 先行との間隔 約 {i0['a']:.0f} 秒・後続との間隔 約 {i0['b']:.0f} 秒（ダイヤどおりならどちらも {H:.0f} 秒）",
            "- 自列車が1秒留まるごとに、先行との間隔は1秒広がり、後続との間隔は1秒縮む"]


def _table_block(st, est):
    CFG = _mods()[0]
    fc = st["fc"]
    k = int(st["station"])
    nxt = X1.station_name(CFG, k + 1)
    rs = float(st["run_time_next"])

    def cap_cell(o, md):
        c = o.get(md + "_cap")
        return "—" if c is None else ("止められる" if c <= 5.5 else f"{c:.0f}")
    lines = ["# あと何秒留まるかごとの見込み（算出済み。上の見込みと同じ前提）",
             f"| あと留まる秒 | 速度を落とさずに走ると信号に抑えられる秒（目安／遅くとも） | 同 駅間で止められる秒（目安／遅くとも） | "
             f"信号に抑えられずに走れる上限の速度 km/h（目安／遅くとも） | {nxt}に着く遅れ（目安。抑えられずに走れるならそう走ったとき） | 先行との間隔 | 後続との間隔 | "
             "後続が駅の手前で待つ秒 | この駅の乗客の平均待ち時間 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for h in TABLE_H:
        o = fc["opts"][str(h)]
        c0 = o.get("nom_cap")
        run = o["nom"]["arr"] if (c0 is None or c0 <= 5.5) else o["nom_cap_arr"]
        arr_delay = float(st["T0"]) + 1.0 + h + run - float(st["sched_arr_next"])
        if est is not None and X3.leader_dep_here(st) is not None:
            r = X3.intervals(st, est, float(h))
            iv = f"{r['a']:.0f} 秒 | {r['b']:.0f} 秒 | {r['bwait']:.0f} 秒 | {r['w']:.0f} 秒"
        else:
            iv = "— | — | — | —"
        lines.append(f"| {h} | {o['nom']['held']:.0f}／{o['max']['held']:.0f} | {o['nom']['stop']:.0f}／{o['max']['stop']:.0f} | "
                     f"{cap_cell(o, 'nom')}／{cap_cell(o, 'max')} | {arr_delay:+.0f} 秒 | {iv} |")
    lines.append("（上限の速度の「—」は速度を落とさなくても抑えられないこと、「止められる」は速度を落としても駅の手前で止められること。"
                 f"{nxt}に着く遅れはダイヤの到着時刻からの差。間隔はこの駅を発車する時刻で数えた。乗客の平均待ち時間は、この駅で先行の発車から自列車の発車までに来た乗客と、"
                 "自列車の発車から後続の発車までに来た乗客の平均で、前後2つの間隔 a・b から (a²＋b²)÷(2(a＋b)) で求めた。"
                 "留まると自列車に乗っている乗客と、この先の駅で自列車を待つ乗客の時間は延び、後ろの列車も遅れることがある（表には入っていない）。表に無い秒数を選んでもよい）")
    return "\n".join(lines)


ANSWER5 = """# 答え方
次の JSON だけを出力すること。
{"hold_type": "<「秒数」か「先行の発車まで」>",
 "hold_more_s": <hold_type が「秒数」のとき、あと何秒この駅に留まるのがよいか。0以上の整数。今すぐ発車するなら 0。「先行の発車まで」のときは 0 と書く>,
 "reason": "<判断の理由。日本語で2〜4文。どの見込み・どの列車の様子を重んじたか>"}
「先行の発車まで」は、先行が次の駅を発車したのを確かめてから発車すること（先行がいつ発車するかは、上の見込みのとおり前もっては分からない）。"""


def build_prompt5(st, cond, margins):
    beh, est = _behind_block(st, margins)
    parts = [HEAD5, POLICY5, _ego_block(st), _leader_block(st), _own_block(st), beh]
    iv = _interval_lines(st, est)
    if iv:
        parts.append("\n".join(iv))
    if cond == "L2":
        parts.append(_table_block(st, est))
    parts.append(ANSWER5)
    return "\n\n".join(parts)


def _parse5(text):
    t = text.strip().replace("```json", "").replace("```", "")
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        t = m.group(0)
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        d = json.loads(re.sub(r",(\s*[}\]])", r"\1", t))
    ht = str(d.get("hold_type", "")).strip().strip("「」")
    if "先行" in ht:
        ht = "先行の発車まで"
    elif "秒" in ht or ht.isdigit():
        ht = "秒数"
    else:
        raise ValueError(f"hold_type が 秒数・先行の発車まで でない: {ht}")
    h = int(round(float(d.get("hold_more_s", 0) or 0)))
    if h < 0 or h > HOLD_CAP_S:
        raise ValueError(f"hold_more_s が範囲外: {h}")
    if ht == "先行の発車まで":
        h = 0
    return {"hold_type": ht, "hold_more_s": h, "reason": str(d.get("reason", ""))}


def load_answers():
    return X2._load_done(os.path.join(OUT_DIR, "results.jsonl"))


def ask_llm(prompt, R, tries=3):
    last = ""
    for att in range(tries):
        try:
            return _parse5(R._call_once(prompt)), ""
        except Exception as e:
            last = str(e)[:300]
            time.sleep(3 * (att + 1))
    return None, last


def run(a):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import evaluate_csv_with_llm_ymulti as R
    os.makedirs(OUT_DIR, exist_ok=True)
    states, margins = load_states()
    by_id = {st["sid"]: st for st in states}
    if a.show:
        cond, sid = a.show.split("|")
        print(build_prompt5(by_id[sid], cond, margins))
        return 0
    res_path = os.path.join(OUT_DIR, "results.jsonl")
    done = load_answers()
    conds = a.conds or list(CONDS)
    ids = [st["sid"] for st in states if (not a.sids or st["sid"] in a.sids)]
    jobs = [(cond, sid) for sid in ids for cond in conds if f"{cond}|{sid}" not in done]
    if a.limit:
        jobs = jobs[:a.limit]
    if not jobs:
        print("残りなし", flush=True)
        return 0
    paused = X2.pause_queue() if not a.no_pause else False
    stop_file = os.path.join(OUT_DIR, "stop")
    try:
        print(f"{time.strftime('%H:%M:%S')} 始める: 残り {len(jobs)} 問（{'・'.join(conds)}。並列 {a.workers}・モデル {R.MODEL}）", flush=True)
        lock = threading.Lock()
        n_ok = [0]

        def one(job):
            cond, sid = job
            if os.path.exists(stop_file):
                return
            key = f"{cond}|{sid}"
            t0 = time.time()
            ans, err = ask_llm(build_prompt5(by_id[sid], cond, margins), R)
            out = {"key": key, "cond": cond, "sid": sid, **(ans or {}), "error": err, "sec": round(time.time() - t0, 1)}
            with lock:
                with open(res_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
                n_ok[0] += 1
                print(f"  [{n_ok[0]:3d}/{len(jobs)}] {key} " + (f"誤り {err}" if err else f"{out['hold_type']}・あと{out['hold_more_s']}秒")
                      + f"（{out['sec']}秒）", flush=True)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, jobs))
    finally:
        if paused:
            X2.resume_queue()
    left = [j for j in jobs if f"{j[0]}|{j[1]}" not in load_answers()]
    print(f"{time.strftime('%H:%M:%S')} 終わり（残り {len(left)} 問）", flush=True)
    return 0


# =============================================================================
# 4. まとめる（analyze）
# =============================================================================
METHODS = ["すぐ発車", "規則 v30", "規則 v31", "報酬NN の1歩貪欲", "見込みの規則（目安）", "見込みの規則（遅くとも）", "先行の発車まで",
           "LLM L1", "LLM L2"]
KEYS = ["W", "J", "delay_sum", "stop_mid_s", "held_s", "switches", "short_phases"]


def best_of(outs):
    """駅間停車が最も少ない選択肢の中で W が最小のもの（その4: W だけで選ぶと駅間停車を招く秒が選ばれた）。"""
    ok = [o for o in outs if o is not None and not o.get("failures")]
    if not ok:
        return None
    m = min(o["stop_mid_s"] for o in ok)
    return min((o for o in ok if o["stop_mid_s"] <= m), key=lambda o: (o["W"], o.get("h") or 0.0))


def analyze(a):
    import numpy as np
    import pandas as pd
    states, _m = load_states()
    answers = load_answers()
    if not a.no_run:
        truth(argparse.Namespace(workers=a.workers, sids=None))
    T = load_truth()
    rows = []
    for st in states:
        sid = st["sid"]
        grid = [T.get((sid, str(h))) for h in HGRID] + [T.get((sid, "L"))]
        mo = method_opts(st, T, answers)
        cand = grid + [T.get((sid, o)) for o in mo.values()]
        b = best_of(cand)
        bw = min((o for o in cand if o is not None and not o.get("failures")), key=lambda o: o["W"], default=None)
        if b is None:
            continue
        r = {"sid": sid, "case": st["case"], "group": st["group"], "train": st["train"], "station": st["station_name"], "sit": st["sit"],
             "leader_obs": st["leader_obs"], "delay": _f(st["raw"], "total_delay"), "hdev": _f(st["raw"], "headway_deviation"),
             "free_nom": st["fc"]["free_nom"], "free_max": st["fc"]["free_max"], "n_behind": len(st["ctx"]["behind"]),
             "conflict": conflict_kind(st), "rec0": bool(st["fc"].get("rec0")),
             "best_opt": b["opt"], "best_h": b.get("h"), "best_W": b["W"], "best_stop": b["stop_mid_s"],
             "bestW_opt": bw["opt"], "bestW_h": bw.get("h"), "bestW_W": bw["W"], "bestW_stop": bw["stop_mid_s"],
             "W_range": max(o["W"] for o in cand if o is not None) - min(o["W"] for o in cand if o is not None)}
        for m, o in mo.items():
            out = T.get((sid, o))
            if out is None:
                continue
            r[f"{m}|opt"] = o
            r[f"{m}|h"] = out.get("h")
            for k in KEYS:
                r[f"{m}|{k}"] = out.get(k)
                r[f"{m}|d{k}"] = (out.get(k) - b.get(k)) if (out.get(k) is not None and b.get(k) is not None) else None
        for cond in CONDS:
            ans = answers.get(f"{cond}|{sid}")
            if ans:
                r[f"LLM {cond}|reason"] = ans.get("reason")
                r[f"LLM {cond}|type"] = ans.get("hold_type")
        rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "状態ごと.csv"), index=False, encoding="utf-8-sig")
    report(df)
    try:
        figures(df)
    except Exception as e:
        print(f"図の誤り: {type(e).__name__}: {e}", flush=True)
    return 0


def _boot(x, n=4000, seed=1):
    import numpy as np
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def report(df):
    import numpy as np
    import pandas as pd
    lines = ["# 停車時間の試し その5 — まとめ（自動）", "",
             f"状態 {len(df)}（状況② {int((df.sit == '②').sum())}・③ {int((df.sit == '③').sum())}）。最良＝駅間停車が最も少ない秒の中で W が最小。", ""]

    def table(sub, title):
        out = [f"## {title}（{len(sub)}状態）", "",
               "| 決め方 | 状態 | 留まる秒（平均） | W 差 | 95% | 駅間停車 差 | 信号に抑えられた秒 差 | 遅れの合計 差 | 切り替え 差 | J 差 |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for m in METHODS:
            col = f"{m}|dW"
            if col not in sub or sub[col].notna().sum() == 0:
                continue
            s = sub[sub[col].notna()]
            mu, lo, hi = _boot(s[col].tolist())
            out.append(f"| {m} | {len(s)} | {s[f'{m}|h'].mean():.1f} | {mu:+.3f} | {lo:+.3f}〜{hi:+.3f} | {s[f'{m}|dstop_mid_s'].mean():+.1f} | "
                       f"{s[f'{m}|dheld_s'].mean():+.1f} | {s[f'{m}|ddelay_sum'].mean():+.1f} | {s[f'{m}|dswitches'].mean():+.1f} | {s[f'{m}|dJ'].mean():+.3f} |")
        out.append(f"| （最良） | {len(sub)} | {sub['best_h'].mean():.1f} | 0 | | 0 | | | | |")
        return out
    lines += table(df, "全体")
    for g in sorted(df.group.unique()):
        lines += [""] + table(df[df.group == g], g)
    for sit in ("②", "③"):
        lines += [""] + table(df[df.sit == sit], f"状況{sit}")
    cj = {"none": "今すぐ発車しても見込みでは信号に抑えられない", "max": "先行の停車が延びたときだけ抑えられる見込み",
          "nom": "先行が目安どおりでも抑えられる見込み"}
    for ck in ("none", "max", "nom"):
        if "conflict" in df and (df.conflict == ck).any():
            lines += [""] + table(df[df.conflict == ck], cj[ck])
    # 最良の秒にどれだけ近いか（±3秒以内を「同じ」とみなす）
    lines += ["", "## 最良の秒に近い割合（±3秒以内）と、最良より長く・短く留まった平均の秒", "",
              "| 決め方 | 状態 | ±3秒以内 | 長すぎ（平均・秒） | 短すぎ（平均・秒） |", "|---|---|---|---|---|"]
    for m in METHODS:
        col = f"{m}|h"
        if col not in df or df[col].notna().sum() == 0:
            continue
        s = df[df[col].notna() & df["best_h"].notna()]
        d = s[col] - s["best_h"]
        lines.append(f"| {m} | {len(s)} | {(d.abs() <= 3).mean() * 100:.0f}% | {d.clip(lower=0).mean():.1f} | {(-d).clip(lower=0).mean():.1f} |")
    # 比べ（ブートストラップ）
    lines += ["", "## 決め方どうしの差（W・正なら左が悪い）", "", "| 比べ | 状態 | 差 | 95% の範囲 |", "|---|---|---|---|"]
    for a_, b_ in (("LLM L2", "規則 v31"), ("LLM L2", "見込みの規則（目安）"), ("LLM L2", "見込みの規則（遅くとも）"), ("LLM L2", "LLM L1"),
                   ("LLM L1", "規則 v31"), ("LLM L2", "規則 v30"), ("LLM L2", "報酬NN の1歩貪欲"), ("LLM L2", "すぐ発車"),
                   ("規則 v31", "規則 v30"), ("見込みの規則（目安）", "規則 v31")):
        ca, cb = f"{a_}|W", f"{b_}|W"
        if ca not in df or cb not in df:
            continue
        s = df[df[ca].notna() & df[cb].notna()]
        mu, lo, hi = _boot((s[ca] - s[cb]).tolist())
        lines.append(f"| {a_} − {b_} | {len(s)} | {mu:+.3f} | {lo:+.3f}〜{hi:+.3f} |")
    with open(os.path.join(OUT_DIR, "まとめ.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def _font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in (os.path.expanduser("~/.cache/matplotlib/fonts_local/meiryo.ttc"), "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def figures(df):
    """図1: 決め方ごとの最良との差（W・駅間停車。95% の範囲つき）。図2: 最良の秒と選んだ秒（同じ軸・100秒を超えたものは上端の▲）。
    【12/09】「先行の発車まで」は桁が違って他の棒が見えなくなるので、図1 の棒から外して注に書く。"""
    import numpy as np
    plt = _font()
    ms_all = [m for m in METHODS if f"{m}|dW" in df and df[f"{m}|dW"].notna().any()]
    far = [m for m in ms_all if m == "先行の発車まで"]
    ms = [m for m in ms_all if m not in far]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    notes = []
    for ax, key, ttl, unit in ((axes[0], "dW", "最良との W の差 [秒]（小さいほど良い）", "秒"),
                               (axes[1], "dstop_mid_s", "最良との駅間停車の差 [秒]（全列車の合計）", "秒")):
        mus, los, his = [], [], []
        for m in ms:
            mu, lo, hi = _boot(df[f"{m}|{key}"].tolist())
            mus.append(mu), los.append(mu - lo), his.append(hi - mu)
        y = np.arange(len(ms))[::-1]
        cols = ["#f47230" if m.startswith("LLM") else "#257de0" for m in ms]
        ax.barh(y, mus, xerr=[los, his], color=cols, height=0.6, capsize=3, error_kw=dict(ecolor="#444", lw=1.0))
        ax.set_yticks(y)
        ax.set_yticklabels(ms)
        ax.axvline(0, color="#888", lw=0.8)
        ax.set_title(ttl, fontsize=11)
        ax.grid(axis="x", color="#e3e3e3", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        right = max(mu + h for mu, h in zip(mus, his)) if mus else 1.0
        for yy, v, h in zip(y, mus, his):
            ax.text(v + h + right * 0.02, yy, f"{v:+.2f}", va="center", fontsize=9, color="#333")
        ax.set_xlim(min(0.0, min(mus) * 1.2), right * 1.25)
        for m in far:
            mu, lo, hi = _boot(df[f"{m}|{key}"].tolist())
            notes.append(f"{m}: {ttl.split('[')[0].replace('最良との', '').strip()} {mu:+.1f}{unit}（95% {lo:+.1f}〜{hi:+.1f}）")
    fig.suptitle(f"停車時間の試し その5: 先行が次の駅にいる停車（{len(df)}状態）で、その停車だけ決め方を変えて走らせ直した結果（棒＝平均・ひげ＝95% の範囲）", fontsize=11.5)
    if notes:
        fig.text(0.01, 0.01, "図の外（桁が違うので棒から外した）: " + "　".join(notes), fontsize=8.5, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(os.path.join(OUT_DIR, "図1_決め方ごとのWと駅間停車.png"), dpi=150)
    plt.close(fig)
    # 図2: 最良の秒と各決め方の秒（全パネル同じ軸。選んだ秒が YCAP を超えたものは上端に▲）
    sel = [m for m in ("規則 v30", "規則 v31", "見込みの規則（目安）", "報酬NN の1歩貪欲", "LLM L1", "LLM L2") if f"{m}|h" in df]
    XCAP, YCAP = 65.0, 100.0
    fig, axes = plt.subplots(1, len(sel), figsize=(3.2 * len(sel), 3.9), sharey=True, sharex=True)
    rng = np.random.default_rng(0)
    for ax, m in zip(np.atleast_1d(axes), sel):
        s = df[df[f"{m}|h"].notna() & df["best_h"].notna()]
        bx = s["best_h"].astype(float).to_numpy()
        hy = s[f"{m}|h"].astype(float).to_numpy()
        col = "#f47230" if m.startswith("LLM") else "#257de0"
        jx = rng.uniform(-0.8, 0.8, len(bx))          # 0 秒に重なる点を少しずらす（値は変えない・見やすさのため）
        inside = hy <= YCAP
        ax.scatter(np.minimum(bx, XCAP) + jx, np.where(inside, hy, np.nan), s=13, alpha=0.55, color=col, edgecolor="none")
        over = ~inside
        if over.any():
            ax.scatter(np.minimum(bx[over], XCAP) + jx[over], [YCAP + 6] * int(over.sum()), marker="^", s=26, color=col, alpha=0.8)
        ax.plot([0, XCAP], [0, XCAP], color="#888", lw=0.8)
        ax.axhline(YCAP + 2.5, color="#ccc", lw=0.6, ls="--")
        near = np.abs(hy - bx) <= 3
        ax.set_title(m, fontsize=10)
        ax.text(0.97, 0.86, f"±3秒以内 {near.mean() * 100:.0f}%\n長すぎ（+3秒超） {int((hy - bx > 3).sum())}\n短すぎ（−3秒超） {int((bx - hy > 3).sum())}"
                + (f"\n▲ {YCAP:.0f}秒超 {int(over.sum())}" if over.any() else ""),
                transform=ax.transAxes, va="top", ha="right", fontsize=8, color="#333",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#dddddd", lw=0.6))
        ax.set_xlabel("最良の秒（走らせ直しで決まる）", fontsize=9)
        ax.set_xlim(-3, XCAP + 3)
        ax.set_ylim(-4, YCAP + 12)
        ax.grid(color="#eee", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("選んだ秒")
    fig.suptitle(f"最良の秒（横）と選んだ秒（縦）・{len(df)}状態。斜めの線＝最良と同じ。▲＝{YCAP:.0f}秒を超えて留まった状態", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT_DIR, "図2_最良の秒と選んだ秒.png"), dpi=150)
    plt.close(fig)


# =============================================================================
# 5. 閉じた走らせ方（closed）: 状況②③の停車をすべてその決め方で決める
# =============================================================================
class ClosedDriver:
    """状況②③の停車（最初に発車してよくなった秒）だけ method で決め、ほかは規則（v30）。method: v30・v31（停車の判断だけ v31）・h0・fc_nom・fc_max・L・nng・L1・L2。"""

    def __init__(self, base, method, case, margins, decisions, R=None, replay=None, notes=None):
        self.base, self.name = base, base.name
        self.method, self.case, self.margins, self.decisions, self.R = method, case, margins, decisions, R
        self.replay = replay or {}          # 【12/09】rp_<決め方>: 前に走らせた判断（"列車|駅" → how の文字）をそのまま使う（LLM に聞き直さない）
        self.notes = notes                  # 【12/09】状況①の停車（規則 v30 のまま）の記録: 発車してよくなった秒の乖離と規則の操作（延発整理を数える）
        self.seen = set()
        self.active = None          # (駅, how, T0)

    def reset(self):
        self.base.reset()

    def act(self, env, u, sim):
        CFG, rf, RR, E, MSC, MS, Actions = _mods()
        note = None
        if env.is_dwelling and not getattr(u, "takeover", False):
            k = int(env.dwell_station_index)
            if self.active is not None and self.active[0] != k:
                self.active = None
            key = (u.name, k)
            if key not in self.seen and not env.forbidden_action[MS.P_]:
                rows = X1._try_rows(env, MS.B_, MS.P_)
                raw = rows["待機"]
                if raw and first_gate(raw):
                    self.seen.add(key)
                    sit = situation(raw)
                    if sit != "①":
                        how, rec = self._decide(env, u, sim, raw, rows, sit)
                        self.decisions.append(rec)
                        if how is not None:
                            self.active = (k, how, float(sim.T))
                    elif self.notes is not None:
                        th = rf.spacing_hold_threshold(raw)
                        note = {"case": self.case, "method": self.method, "train": u.name, "station": k, "T0": float(sim.T), "sit": sit,
                                "dev": _f(raw, "headway_deviation"), "th": None if th is None else float(th),
                                "hf": _f(raw, "headway_forward"), "hb": _f(raw, "headway_backward"),
                                "hstd": _f(raw, "headway_std_imbalance"),
                                "no_follower": "後続列車なし" in str(raw.get("backward_info", ""))}
                        try:        # 留まる理由の見分け: 案A2 と同じ見込みで「後続の遅れ − 自列車の遅れ」（先行の遅れは数えない）
                            st = snap_state(env, u, sim, self.case, raw, rows, self.margins, sit, with_fc=False)
                            h2, info2 = a2_hold(st, self.margins)
                            note.update({"a2_h": int(h2), "a2_why": info2.get("why"), "a2_excess": info2.get("excess"),
                                         "a2_a0": info2.get("a0"), "a2_b0": info2.get("b0"), "a2_Ha": info2.get("Ha"), "a2_Hb": info2.get("Hb")})
                        except Exception as e:  # noqa: BLE001
                            note["a2_err"] = f"{type(e).__name__}: {str(e)[:120]}"
                        self.notes.append(note)
                        if self.method in ("A0", "A3"):
                            # 【12/09 参考】A0＝延発整理なし（状況①もすぐ発車）・A3＝状況①も案A2 と同じ判定（発車の間隔で見た延発整理）
                            # 留まらないときは今の秒（T0）に発車（h＝−1）。規則 v30 も留まらなければ T0 に出るので、h＝0（T0+1 に発車）だと停車のたびに1秒遅れる
                            h1 = 0 if self.method == "A0" else int(note.get("a2_h") or 0)
                            h1 = h1 if h1 > 0 else -1
                            note["how1"] = f"h{h1}"
                            self.active = (k, ("h", h1), float(sim.T))
            if self.active is not None and self.active[0] == k:
                return self._apply(env, u, sim)
        else:
            self.active = None
        a = self.base.act(env, u, sim)
        if note is not None:
            note["act0"] = "待機" if a == MS.B_ else "発車"
        return a

    def _decide(self, env, u, sim, raw, rows, sit):
        k = int(env.dwell_station_index)
        rec = {"case": self.case, "method": self.method, "train": u.name, "station": k, "T0": float(sim.T), "sit": sit}
        m = self.method
        if m == "v30":
            return None, {**rec, "how": "v30"}
        if m in ("h0", "A0"):
            return ("h", 0), {**rec, "how": "h0"}
        if m in ("v31", "nng", "L"):
            return (m,), {**rec, "how": m}
        if m in ("A2", "A3") or m.startswith("A2_"):
            st = snap_state(env, u, sim, self.case, raw, rows, self.margins, sit, with_fc=False)
            h, info = a2_hold(st, self.margins)
            return ("h", h), {**rec, "how": f"h{h}", "a2": _jsonable(info)}
        if m.startswith("rp_"):
            got = self.replay.get(f"{u.name}|{k}")
            if got is None:
                return ("h", 0), {**rec, "how": "h0", "rp_miss": True}
            hs, t0_orig = got
            rec = {**rec, "rp_T0_orig": t0_orig}
            if hs == "v30":
                return None, {**rec, "how": "v30"}
            if hs in ("v31", "nng", "L"):
                return (hs,), {**rec, "how": hs}
            return ("h", int(hs[1:])), {**rec, "how": hs}
        if m in ("fc_nom", "fc_max"):
            T0, sa = float(sim.T), float(u.sched_arr(k + 2))
            h = hold_free(env, m.split("_")[1], lambda hold: rec_after(env, raw, hold, sa, T0))
            return ("h", h), {**rec, "how": f"h{h}"}
        if m in CONDS:
            st = snap_state(env, u, sim, self.case, raw, rows, self.margins, sit)
            prompt = build_prompt5(st, m, self.margins)
            ans, err = ask_llm(prompt, self.R)
            if ans is None:
                return ("h", 0), {**rec, "how": "h0", "error": err}
            how = ("L",) if ans["hold_type"] == "先行の発車まで" else ("h", int(ans["hold_more_s"]))
            return how, {**rec, "how": "L" if how[0] == "L" else f"h{how[1]}", "reason": ans["reason"], "sid": st["sid"]}
        raise ValueError(m)

    def _apply(self, env, u, sim):
        CFG, rf, RR, E, MSC, MS, Actions = _mods()
        k, how, T0 = self.active
        T = float(sim.T)
        if how[0] == "v31":
            old = CFG.HOLD_ONLY_IF_LEADER_DELAYED
            CFG.HOLD_ONLY_IF_LEADER_DELAYED = True
            try:
                a = self.base.act(env, u, sim)
            finally:
                CFG.HOLD_ONLY_IF_LEADER_DELAYED = old
        elif how[0] == "nng":
            self.base.act(env, u, sim)
            a = nn_greedy(env)
        else:
            self.base.act(env, u, sim)
            if how[0] == "h":
                a = MS.B_ if T < T0 + 1.0 + float(how[1]) - 0.5 else MS.P_
            else:
                ld = u.leader
                a = MS.P_ if (ld is None or ld.event("dep", k + 2, T) is not None) else MS.B_
        if a == MS.P_ and env.forbidden_action[MS.P_]:
            a = MS.B_
        if a == MS.P_:
            self.active = None
        return a


def threshold_patch(method):
    """【12/10 利用者の問い「前の列車の発車から次の列車の到着までの時間を一定に」】案A2 の延発整理・走行中の間隔調整の基準を変えた版。
    "A2_<駅>"＝延発整理を始める乖離（CFG.SPACING_HOLD_DEVIATION_S・今は60秒）を <駅> 秒に・"A2_<駅>_<走行>"＝あわせて走行中の間隔調整に入る乖離
    （CFG.SPACING_DEVIATION_S・今は45秒）も <走行> 秒に。状況②③の停車は案A2 と同じ（a2_hold。基準は同じ設定を読む）・状況①は規則 v30（同じ設定を読む）。
    日中（300秒）は今までどおり駅で留まらない（CFG.DAYTIME_HOLD_DEVIATION_S）。"""
    parts = str(method).split("_")
    if parts[0] != "A2" or len(parts) < 2:
        return {}
    out = {"SPACING_HOLD_DEVIATION_S": float(parts[1])}
    if len(parts) >= 3:
        out["SPACING_DEVIATION_S"] = float(parts[2])
    return out


def _closed_one(task):
    sim = X2._setup()
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    for k, v in threshold_patch(task["method"]).items():      # 1つの走らせ直しは1つのプロセス（maxtasksperchild=1）なので、ほかの仕事に残らない
        setattr(CFG, k, v)
    R = None
    if task["method"] in CONDS:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            import evaluate_csv_with_llm_ymulti as R
    scen = case_scen(task["case"])
    decisions, notes = [], []
    drivers = [ClosedDriver(E.make_driver("rule"), task["method"], task["case"], task["margins"], decisions, R, task.get("replay"), notes)
               for _ in scen["trains"]]
    t0 = time.time()
    sim.setup(scen, drivers)
    sim.run(until_tail=True)
    units = {u.name: u for u in sim.units if isinstance(u, MS.LifeUnit)}
    for d in decisions + notes:
        dep = units[d["train"]].event("dep", int(d["station"]) + 1, sim.T)
        d["dep_T"] = None if dep is None else float(dep)
        d["h"] = None if dep is None else held_s_of(dep, d["T0"])
    summ, trains, stations = E.episode_metrics(sim, scen, f"closed_{task['method']}")
    pt = X2.passenger_time(sim)
    summ.update(pt)
    summ["method"] = task["method"]
    summ["wall_s"] = time.time() - t0
    if task.get("fig_dir"):
        ttl = METHOD_JA.get(task["method"], task["method"])
        os.makedirs(task["fig_dir"], exist_ok=True)
        E.plot_diagram(os.path.join(task["fig_dir"], f"{scen['name']}_{task['method']}_ダイヤ.png"), sim, scen, "rule", summ, ttl)
        E.plot_curves(os.path.join(task["fig_dir"], f"{scen['name']}_{task['method']}_運転曲線.png"), sim, scen, "rule", ttl)
    if task.get("dump_dir"):
        import pandas as pd
        os.makedirs(task["dump_dir"], exist_ok=True)
        rows = [r for u in sim.units if isinstance(u, MS.LifeUnit) for r in u.recs]
        pd.DataFrame(rows).to_csv(os.path.join(task["dump_dir"], f"{scen['name']}_{task['method']}_記録.csv"), index=False, encoding="utf-8-sig")
    return _jsonable({"summ": summ, "trains": trains, "stations": stations, "decisions": decisions, "notes": notes, "ev": unit_events(sim)})


def _closed_safe(task):
    try:
        return _closed_one(task)
    except Exception as e:  # noqa: BLE001
        return {"__error__": f"{type(e).__name__}: {str(e)[:200]}", "case": task.get("case"), "method": task.get("method")}


METHOD_JA = {"v30": "規則どおり v30（今）", "v31": "規則どおり v31", "h0": "状況②③ですぐ発車", "fc_nom": "見込みの規則（目安）",
             "fc_max": "見込みの規則（遅くとも）", "L": "先行の発車まで待つ", "nng": "停車の判断だけ報酬NN の1歩貪欲",
             "L1": "停車の判断だけ LLM（L1）", "L2": "停車の判断だけ LLM（L2）",
             "A2": "案A2（状況②③は先行のためには留まらない・延発整理は残す）",
             "A0": "（参考）延発整理なし（どの停車もすぐ発車）",
             "A3": "（参考）延発整理を発車の間隔で（状況①も案A2 と同じ判定）",
             "rp_L1": "停車の判断だけ LLM（L1・前の判断をそのまま）", "rp_L2": "停車の判断だけ LLM（L2・前の判断をそのまま）",
             "A2_30": "案A2・延発整理を始める基準を30秒に（今は60秒）", "A2_20": "案A2・延発整理を始める基準を20秒に",
             "A2_30_30": "案A2・延発整理を30秒・走行中の間隔調整を30秒に（今は60秒・45秒）"}


def closed(a):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import pandas as pd
    _states, margins = load_states()
    MSC = _mods()[4]
    names = [s["name"] for s in MSC.ma_cases()]
    if a.cases:
        names = [n for n in names if n in a.cases]
    out_dir = os.path.join(OUT_DIR, "ケース全体")
    os.makedirs(out_dir, exist_ok=True)
    import glob
    path = os.path.join(out_dir, f"closed{('_' + a.tag) if a.tag else ''}.jsonl")     # 同時に走らせるときは別の名前に（同じファイルへの書き込みが混ざらないように）
    have = set()
    for pth in glob.glob(os.path.join(out_dir, "closed*.jsonl")):
        for line in open(pth, encoding="utf-8"):
            d = json.loads(line)
            have.add((d["summ"]["case"], d["summ"]["method"]))
    tasks = [{"case": n, "method": m, "margins": margins, "fig_dir": None if a.no_fig else os.path.join(out_dir, "図"),
              "dump_dir": os.path.join(out_dir, "記録")}
             for m in a.methods for n in names if (n, m) not in have]
    llm_tasks = [t for t in tasks if t["method"] in CONDS]
    sim_tasks = [t for t in tasks if t["method"] not in CONDS]
    paused = X2.pause_queue() if (llm_tasks and not a.no_pause) else False
    t0 = time.time()
    try:
        for group, nw in ((sim_tasks, a.workers), (llm_tasks, min(a.workers, a.llm_workers))):
            if not group:
                continue
            print(f"{time.strftime('%H:%M:%S')} ケース全体 {len(group)} 本（並列 {nw}）", flush=True)
            with ProcessPoolExecutor(nw, max_tasks_per_child=1) as ex:
                futs = {ex.submit(_closed_one, t): t for t in group}
                for fu in as_completed(futs):
                    t = futs[fu]
                    try:
                        r = fu.result()
                    except Exception as e:
                        print(f"  誤り {t['case']} {t['method']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                        continue
                    with open(path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    s = r["summ"]
                    print(f"  {s['case']} {s['method']}: W {s['W_mean']:.2f}・遅れ {s['delay_sum']:.0f}・駅間停車 {s['stop_mid_s']}・"
                          f"抑え {s['held_s']}・切替 {s['switches']}・判断 {len(r['decisions'])}  ({time.time() - t0:.0f}秒)", flush=True)
    finally:
        if paused:
            X2.resume_queue()
    closed_report(out_dir)
    return 0


# =============================================================================
# 【12/09 利用者の問い「到着間隔が一定になるのが望ましい」】着・発の時刻つきの走らせ直し（ケース全体・前の協調のテスト）
# =============================================================================
EV_DIR = os.path.join(OUT_DIR, "ケース全体", "到着")


def _replay_dicts():
    """前に走らせたケース全体の判断: (ケース, 決め方) → {"列車|駅": (how, T0)}（rp_<決め方> で同じ判断をそのまま使う）。"""
    import glob
    out = {}
    for pth in glob.glob(os.path.join(OUT_DIR, "ケース全体", "closed*.jsonl")):
        for line in open(pth, encoding="utf-8"):
            d = json.loads(line)
            out[(d["summ"]["case"], d["summ"]["method"])] = {f"{x['train']}|{int(x['station'])}": (x["how"], x["T0"]) for x in d["decisions"]}
    return out


def closed_ev(a):
    """ケース全体を決め方ごとに走らせ直し、着・発の時刻を残す（→ ケース全体/到着/closed_ev.jsonl）。LLM（L1・L2）は前の判断をそのまま使う（rp_L1・rp_L2）。
    新しい決め方（A2）は図と記録も出し、ケース全体/closed_A2.jsonl にも書く（closed-report が読む）。"""
    import multiprocessing as mp
    _states, margins = load_states()
    rp = _replay_dicts()
    names = sorted({c for (c, m) in rp if m == "v30"})           # 前に走らせたケース（状況②③の停車があるケース）
    if a.cases:
        names = [n for n in names if n in a.cases]
    os.makedirs(EV_DIR, exist_ok=True)
    path = os.path.join(EV_DIR, "closed_ev.jsonl")
    have = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            have.add((d["summ"]["case"], d["summ"]["method"]))
    main_dir = os.path.join(OUT_DIR, "ケース全体")
    tasks = []
    for m in a.methods:
        for n in names:
            if (n, m) in have:
                continue
            t = {"case": n, "method": m, "margins": margins}
            if m.startswith("rp_"):
                src = rp.get((n, m[3:]))
                if src is None:
                    print(f"  前の判断なし: {n} {m}", flush=True)
                    continue
                t["replay"] = src
            if m == "A2":
                t["fig_dir"] = None if a.no_fig else os.path.join(main_dir, "図")
                t["dump_dir"] = os.path.join(main_dir, "記録")
            tasks.append(t)
    if not tasks:
        print("走らせる分はない", flush=True)
        return 0
    t0 = time.time()
    print(f"{time.strftime('%H:%M:%S')} ケース全体（着・発の時刻つき） {len(tasks)} 本（並列 {a.workers}）", flush=True)
    n = 0
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_closed_safe, tasks, chunksize=1):
            if "__error__" in r:
                print(f"  誤り {r['case']} {r['method']}: {r['__error__']}", flush=True)
                continue
            line = json.dumps(r, ensure_ascii=False) + "\n"
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line)
            if r["summ"]["method"] == "A2":
                with open(os.path.join(main_dir, "closed_A2.jsonl"), "a", encoding="utf-8") as fh:
                    fh.write(line)
            n += 1
            s = r["summ"]
            miss = sum(1 for x in r["decisions"] if x.get("rp_miss"))
            print(f"  {n}/{len(tasks)} {s['case']} {s['method']}: W {s['W_mean']:.2f}・遅れ {s['delay_sum']:.0f}・駅間停車 {s['stop_mid_s']}・"
                  f"判断 {len(r['decisions'])}{f'（前の判断なし {miss}）' if miss else ''}  ({time.time() - t0:.0f}秒)", flush=True)
    return 0


def _ref_cfg(folder):
    """前の協調のテストの設定（eval_ma_ymulti の main と同じ作り方）。"""
    E = _mods()[3]
    ar = json.load(open(os.path.join(REF_DIR, folder, "run_config.json"), encoding="utf-8"))["args"]
    return {"dqn_run": ar["dqn_run"], "dqn_cycle": ar["dqn_cycle"], "est": ar["est"], "rule_score": ar["rule_score"],
            "dqn_horizon": ar["dqn_horizon"], "clear_cache": not ar["keep_cache"], "hw_std": ar["hw_std"],
            "limit_obs": bool(ar["dqn_run"]) and E.dqn_num_states(ar["dqn_run"]) >= 65, "overspeed_fail": ar["overspeed_fail"],
            "rule_obs": bool(ar["dqn_run"]) and E.dqn_num_states(ar["dqn_run"]) >= 75}


def _ref_init(cfg):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    E = _mods()[3]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        E._init_worker(cfg)


def _ref_one(task):
    try:
        CFG, rf, RR, E, MSC, MS, Actions = _mods()
        if E._W.get("cfg", {}).get("clear_cache", True):
            E._reset_approx_caches()
        sim = E._W["sim"]
        scen = case_scen(task["case"])
        drivers = [E.make_driver(task["driver"], task.get("dqn_cycle")) for _ in scen["trains"]]
        t0 = time.time()
        sim.setup(scen, drivers)
        sim.run(until_tail=True)
        summ, trains, stations = E.episode_metrics(sim, scen, task["driver"])
        summ["wall_s"] = time.time() - t0
        summ["ref"] = task["ref"]
        return _jsonable({"summ": summ, "trains": trains, "stations": stations, "ev": unit_events(sim)})
    except Exception as e:  # noqa: BLE001
        return {"__error__": f"{type(e).__name__}: {str(e)[:200]}", "case": task.get("case"), "ref": task.get("ref")}


def ref_ev(a):
    """前の協調のテスト（ATO・規則どおり v30・DQN の全35ケース）を同じ設定で走らせ直し、着・発の時刻を残す（→ ケース全体/到着/ref_ev.jsonl）。
    まとめの値が前の出力と同じかも確かめる。"""
    import multiprocessing as mp
    import pandas as pd
    MSC = _mods()[4]
    names = [s["name"] for s in MSC.ma_cases()]
    if a.cases:
        names = [n for n in names if n in a.cases]
    os.makedirs(EV_DIR, exist_ok=True)
    path = os.path.join(EV_DIR, "ref_ev.jsonl")
    have = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            have.add((d["summ"]["case"], d["summ"]["ref"]))
    for ref in a.refs:
        folder, drv = REF_RUNS[ref]
        cfg = _ref_cfg(folder)
        old = pd.read_csv(os.path.join(REF_DIR, folder, "summary.csv"))
        old = old[old.driver == drv].set_index("case")
        tasks = [{"case": n, "driver": drv, "dqn_cycle": cfg["dqn_cycle"] if drv == "dqn" else None, "ref": ref}
                 for n in names if (n, ref) not in have]
        if not tasks:
            continue
        t0 = time.time()
        print(f"{time.strftime('%H:%M:%S')} {ref} {len(tasks)} 本（並列 {a.workers}）", flush=True)
        with mp.get_context("spawn").Pool(a.workers, initializer=_ref_init, initargs=(cfg,), maxtasksperchild=6) as pool:
            for r in pool.imap_unordered(_ref_one, tasks, chunksize=1):
                if "__error__" in r:
                    print(f"  誤り {r['case']} {r['ref']}: {r['__error__']}", flush=True)
                    continue
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                s = r["summ"]
                o = old.loc[s["case"]] if s["case"] in old.index else None
                same = "" if o is None else ("（前と同じ）" if abs(float(o["W_mean"]) - s["W_mean"]) < 1e-6 and abs(float(o["delay_sum"]) - s["delay_sum"]) < 1e-6
                                            else f"（前と違う: W {float(o['W_mean']):.3f}・遅れ {float(o['delay_sum']):.0f}）")
                print(f"  {s['case']} {ref}: W {s['W_mean']:.3f}・遅れ {s['delay_sum']:.0f}{same}  ({time.time() - t0:.0f}秒)", flush=True)
    return 0


# =============================================================================
# 【12/09】到着の間隔のばらつき（物差し）と、到着の間隔で選び直した最良
# =============================================================================
ARR_DIR = os.path.join(OUT_DIR, "到着間隔で比べ直し")


def interval_stats(ev):
    """着・発の時刻から、駅ごとの間隔のばらつき（標準偏差・母標準偏差）を求める。
    5本どうし＝A〜E の4つの間隔／前後を含む＝走行表の先行（いなければダイヤどおりの仮想の列車）と後続モデル（いなければ仮想の列車）を足した6つの間隔
    （W と同じ列車の組。W は発車の間隔〔終着は到着〕から求める）。
    戻り値 {"arr_sd5": {駅: sd}, "arr_sd7": {...}, "dep_sd5": {...}, "dep_sd7": {...}, "arr_iv7": {駅: [間隔]}, "dep_iv7": {...}, "arr_rng7": {...}}"""
    import numpy as np
    MS = _mods()[5]
    units, meta = ev["units"], ev["meta"]
    L = int(meta["last"])
    lives = [u for u in units if u["kind"] == "life"]
    pred = [u for u in units if u["kind"] == "replay"]
    succ = [u for u in units if u["kind"] == "tail"]
    out = {k: {} for k in ("arr_sd5", "arr_sd6", "arr_sd7", "dep_sd5", "dep_sd6", "dep_sd7", "arr_iv7", "dep_iv7", "arr_rng7", "arr_iv5")}
    for kd, rng in (("arr", range(2, L + 1)), ("dep", range(1, L))):
        rel = MS.SCHED_ARR_REL if kd == "arr" else MS.SCHED_DEP_REL      # 記録の arr_rel・dep_rel は誤って駅の番号が入っている（12/09）ので使わない
        for r in rng:
            nm = MS.ROUTE_NAMES[r]
            t5 = sorted(u[kd][str(r)] for u in lives if str(r) in u[kd])
            t7 = list(t5)
            if pred and str(r) in pred[0][kd]:
                t7.append(pred[0][kd][str(r)])
            elif not pred and meta["hw0"] is not None:
                t7.append(meta["D_first"] - meta["hw0"] + rel[r])
            t6 = sorted(t7)                      # 先行を含む（先頭の前の列車＋A〜E。後ろの仮想の列車は入れない）
            if succ and str(r) in succ[0][kd]:
                t7.append(succ[0][kd][str(r)])
            elif not succ and meta["hw0"] is not None:
                t7.append(meta["D_last"] + meta["hw0"] + rel[r])
            t7.sort()
            h5 = np.diff(t5)
            h7 = np.diff(t7)
            h6 = np.diff(t6)
            out[f"{kd}_sd6"][nm] = float(np.std(h6)) if len(h6) >= 2 else float("nan")
            out[f"{kd}_sd5"][nm] = float(np.std(h5)) if len(h5) >= 2 else float("nan")
            out[f"{kd}_sd7"][nm] = float(np.std(h7)) if len(h7) >= 2 else float("nan")
            out[f"{kd}_iv7"][nm] = [float(x) for x in h7]
            if kd == "arr":
                out["arr_rng7"][nm] = float(h7.max() - h7.min()) if len(h7) else float("nan")
                out["arr_iv5"][nm] = [float(x) for x in h5]
    return out


def _mean(d):
    import numpy as np
    v = [x for x in d.values() if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def arr_keys(o):
    """選び直しに使う値: 到着の間隔のばらつき（4駅〔白兎・蚕桑・鮎貝・四季の郷〕の平均）。"""
    st = interval_stats(o["ev"])
    return {"arr7": _mean(st["arr_sd7"]), "arr5": _mean(st["arr_sd5"]), "arr6": _mean(st["arr_sd6"]),
            "dep7": _mean(st["dep_sd7"]), "dep5": _mean(st["dep_sd5"]), "dep6": _mean(st["dep_sd6"]),
            "arr_rng7": _mean(st["arr_rng7"]), **{f"arr7|{k}": v for k, v in st["arr_sd7"].items()}}


def best_by(outs, key):
    """駅間停車が最も少ない選択肢の中で key が最小のもの（best_of の W を key に替えたもの）。"""
    ok = [o for o in outs if o is not None and not o.get("failures")]
    if not ok:
        return None
    m = min(o["stop_mid_s"] for o in ok)
    return min((o for o in ok if o["stop_mid_s"] <= m), key=lambda o: (o[key], o.get("h") or 0.0))


def arrival(a):
    """到着の間隔で比べ直す: ①停車ごとの最良（truth_ev.jsonl）②ケース全体（closed_ev.jsonl・ref_ev.jsonl）。"""
    import numpy as np
    import pandas as pd
    os.makedirs(ARR_DIR, exist_ok=True)
    states, _m = load_states()
    answers = load_answers()
    T = load_truth(TRUTH_EV_FILE)
    lines = []
    if T:
        rows, mrows = [], []
        for st in states:
            sid = st["sid"]
            grid = [T.get((sid, str(h))) for h in HGRID] + [T.get((sid, "L"))]
            mo = method_opts(st, T, answers)
            cand = [o for o in grid + [T.get((sid, o)) for o in mo.values()] if o is not None and o.get("ev")]
            if len(cand) < len(HGRID):
                continue
            uniq = {}
            for o in cand:
                o2 = dict(o)
                o2.update(arr_keys(o))
                uniq[o2["opt"]] = o2
            cand = list(uniq.values())
            bW = best_by(cand, "W")
            bA = best_by(cand, "arr7")
            bA5 = best_by(cand, "arr5")
            bA6 = best_by(cand, "arr6")
            r = {"sid": sid, "case": st["case"], "group": st["group"], "station": st["station_name"], "sit": st["sit"],
                 "bestW_opt": bW["opt"], "bestW_h": bW.get("h"), "bestW_W": bW["W"], "bestW_arr7": bW["arr7"], "bestW_arr5": bW["arr5"],
                 "bestW_arr6": bW["arr6"],
                 "bestA_opt": bA["opt"], "bestA_h": bA.get("h"), "bestA_W": bA["W"], "bestA_arr7": bA["arr7"], "bestA_arr5": bA["arr5"],
                 "bestA5_opt": bA5["opt"], "bestA5_h": bA5.get("h"), "bestA5_arr5": bA5["arr5"],
                 "bestA6_opt": bA6["opt"], "bestA6_h": bA6.get("h"), "bestA6_arr6": bA6["arr6"], "bestA6_W": bA6["W"],
                 "corr_W_arr7": float(np.corrcoef([o["W"] for o in cand], [o["arr7"] for o in cand])[0, 1])
                 if len(cand) >= 3 and np.std([o["arr7"] for o in cand]) > 1e-9 and np.std([o["W"] for o in cand]) > 1e-9 else float("nan")}
            for m, o in mo.items():
                out = uniq.get(o)
                if out is None:
                    continue
                r[f"{m}|h"] = out.get("h")
                for k in ("W", "arr7", "arr5", "stop_mid_s", "delay_sum"):
                    r[f"{m}|{k}"] = out.get(k)
                mrows.append({"sid": sid, "group": st["group"], "method": m, "h": out.get("h"), "W": out["W"], "arr7": out["arr7"], "arr5": out["arr5"],
                              "arr6": out["arr6"], "stop": out["stop_mid_s"], "delay": out["delay_sum"],
                              "dW_vs_bestW": out["W"] - bW["W"], "darr7_vs_bestA": out["arr7"] - bA["arr7"], "darr5_vs_bestA5": out["arr5"] - bA5["arr5"],
                              "darr6_vs_bestA6": out["arr6"] - bA6["arr6"],
                              "dstop_vs_bestA": out["stop_mid_s"] - bA["stop_mid_s"]})
            rows.append(r)
        df = pd.DataFrame(rows)
        md = pd.DataFrame(mrows)
        df.to_csv(os.path.join(ARR_DIR, "状態ごと.csv"), index=False, encoding="utf-8-sig")
        md.to_csv(os.path.join(ARR_DIR, "状態ごと_決め方.csv"), index=False, encoding="utf-8-sig")
        same = (df.bestW_opt == df.bestA_opt).mean() if len(df) else float("nan")
        same6 = (df.bestW_opt == df.bestA6_opt).mean() if len(df) else float("nan")
        lines.append(f"## 停車ごとの最良（{len(df)} 状態）")
        lines.append(f"- W で選んだ最良と到着の間隔（前後を含む）で選んだ最良が同じ選択肢: {same * 100:.0f}%（先行を含む: {same6 * 100:.0f}%）")
        lines.append(f"- W の最良の到着の間隔のばらつき − 到着の最良のばらつき: 平均 {(df.bestW_arr7 - df.bestA_arr7).mean():.2f} 秒・最大 {(df.bestW_arr7 - df.bestA_arr7).max():.2f} 秒"
                     f"（先行を含む: 平均 {(df.bestW_arr6 - df.bestA6_arr6).mean():.2f} 秒・最大 {(df.bestW_arr6 - df.bestA6_arr6).max():.2f} 秒）")
        lines.append(f"- 到着の最良の W − W の最良の W: 平均 {(df.bestA_W - df.bestW_W).mean():.3f} 秒・最大 {(df.bestA_W - df.bestW_W).max():.3f} 秒"
                     f"（先行を含む: 平均 {(df.bestA6_W - df.bestW_W).mean():.3f} 秒・最大 {(df.bestA6_W - df.bestW_W).max():.3f} 秒）")
        lines.append(f"- 選択肢どうしの W と到着の間隔のばらつきの相関（状態ごと）: 中央値 {df.corr_W_arr7.median():.2f}")
        g = md.groupby("method").agg(n=("sid", "size"), h=("h", "mean"), W=("dW_vs_bestW", "mean"), arr7=("darr7_vs_bestA", "mean"),
                                     arr6=("darr6_vs_bestA6", "mean"), arr5=("darr5_vs_bestA5", "mean"), stop=("dstop_vs_bestA", "mean"),
                                     a7=("arr7", "mean"), a6=("arr6", "mean"), a5=("arr5", "mean"))
        lines.append("")
        lines.append("到着の間隔のばらつき＝白兎・蚕桑・鮎貝・四季の郷の到着の間隔の標準偏差の平均。差はそれぞれの数え方で選び直した最良との差（括弧は値そのもの）。")
        lines.append("")
        lines.append("| 決め方 | 状態 | 平均の留まる秒 | W の最良との差 [秒] | 到着の間隔のばらつき: 前後を含む [秒] | 先行を含む | 5本どうし | 駅間停車の差 [秒] |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for m, x in g.sort_values("arr7").iterrows():
            lines.append(f"| {m} | {int(x.n)} | {x.h:.1f} | {x.W:+.2f} | {x.arr7:+.2f}（{x.a7:.1f}） | {x.arr6:+.2f}（{x.a6:.1f}） | {x.arr5:+.2f}（{x.a5:.1f}） | {x.stop:+.1f} |")
        lines.append("")
        lines.append(f"- 最良の値そのもの（平均）: 前後を含む {df.bestA_arr7.mean():.1f} 秒・先行を含む {df.bestA6_arr6.mean():.1f} 秒・5本どうし {df.bestA5_arr5.mean():.1f} 秒"
                     f"（W の最良の到着の間隔: 前後を含む {df.bestW_arr7.mean():.1f}・先行を含む {df.bestW_arr6.mean():.1f}・5本どうし {df.bestW_arr5.mean():.1f}）")
        for grp, gg in md.groupby("group"):
            lines.append("")
            lines.append(f"### {grp}")
            g2 = gg.groupby("method").agg(n=("sid", "size"), W=("dW_vs_bestW", "mean"), arr7=("darr7_vs_bestA", "mean"), arr6=("darr6_vs_bestA6", "mean"),
                                          arr5=("darr5_vs_bestA5", "mean"))
            for m, x in g2.sort_values("arr7").iterrows():
                lines.append(f"- {m}（{int(x.n)}）: W {x.W:+.2f}・到着（前後を含む）{x.arr7:+.2f}・（先行を含む）{x.arr6:+.2f}・（5本どうし）{x.arr5:+.2f}")
    # ケース全体
    recs = []
    for fn, kind in (("closed_ev.jsonl", "closed"), ("ref_ev.jsonl", "ref")):
        pth = os.path.join(EV_DIR, fn)
        if not os.path.exists(pth):
            continue
        for line in open(pth, encoding="utf-8"):
            d = json.loads(line)
            s = d["summ"]
            name = s.get("ref") if kind == "ref" else METHOD_JA.get(s["method"], s["method"])
            stt = interval_stats(d["ev"])
            row = {"case": s["case"], "group": group_of(s["case"]), "method": name, "W": s["W_mean"], "delay_sum": s["delay_sum"],
                   "stop_mid_s": s["stop_mid_s"], "switches": s["switches"], "energy_kwh": s["energy_kwh"], "failures": s["failures"],
                   "arr7": _mean(stt["arr_sd7"]), "arr5": _mean(stt["arr_sd5"]), "arr6": _mean(stt["arr_sd6"]),
                   "dep7": _mean(stt["dep_sd7"]), "dep5": _mean(stt["dep_sd5"])}
            for k in ("arr_sd7", "arr_sd6", "arr_sd5"):
                for nm, v in stt[k].items():
                    row[f"{k}|{nm}"] = v
            recs.append(row)
    if recs:
        cd = pd.DataFrame(recs)
        cd.to_csv(os.path.join(ARR_DIR, "ケースごと.csv"), index=False, encoding="utf-8-sig")
        lines.append("")
        lines.append("## ケース全体（ケースの平均）")
        c24 = set(cd[cd.method == METHOD_JA["v30"]].case)
        subs = [("状況②③の停車があるケース（24）", cd[cd.case.isin(c24)])]
        for grp in sorted(set(cd.group)):
            subs.append((f"同・{grp}", cd[cd.case.isin(c24) & (cd.group == grp)]))
        subs.append(("全35ケース（前の出力の3つ）", cd))
        for (nm, sub) in subs:
            g = sub.groupby("method").agg(n=("case", "size"), W=("W", "mean"), arr7=("arr7", "mean"), arr6=("arr6", "mean"), arr5=("arr5", "mean"),
                                          dep7=("dep7", "mean"), delay=("delay_sum", "mean"), stop=("stop_mid_s", "mean"))
            lines.append(f"### {nm}")
            lines.append("| 決め方 | ケース | W | 到着の間隔のばらつき: 前後を含む | 先行を含む | 5本どうし | 発車の間隔のばらつき（前後を含む） | 遅れの合計 | 駅間停車 |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for m, x in g.iterrows():
                lines.append(f"| {m} | {int(x.n)} | {x.W:.2f} | {x.arr7:.1f} | {x.arr6:.1f} | {x.arr5:.1f} | {x.dep7:.1f} | {x.delay:.0f} | {x.stop:.1f} |")
    txt = "\n".join(lines)
    open(os.path.join(ARR_DIR, "まとめ.md"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)
    return 0


# レジュメ用に並べる、前に走らせた協調のテスト（全35ケース・図つき）: 名前 → (フォルダ, 運転者)
REF_DIR = os.path.join(ROOT, "data_ma_ymulti_ext5")
REF_RUNS = {"ATO（今の自動運転を模したもの）": ("20261205162806_図_v30学習_ATOと規則どおり", "ato"),
            "規則どおり v30（前の出力）": ("20261205162806_図_v30学習_ATOと規則どおり", "rule"),
            "規則どおり v31（前の出力）": ("20261208194712_図_v31_規則どおり_先行の遅れを観測したときだけ駅で備える", "rule"),
            "DQN（M2 10,000 サイクル）": ("20261205170150_図_v30学習_10000", "dqn")}
SUMM_KEYS = ["W_mean", "delay_sum", "delay_max", "switches", "short_phases", "held_s", "stop_mid_s", "failures", "energy_kwh"]
SIG_KEYS = ["sig_low_s", "sig_brake_n"]


# レジュメ用: 信号現示の当たり具合（各列車の1秒ごとの記録から数える）
SIG_LOW_KMH = 5.0          # 信号現示（CBTC）が制限速度よりこれ以上低い＝先行に近づいて信号現示が下がっていた
SIG_BRAKE_FAR_KM = 0.15    # 次の駅までこれより遠い所で始めた制動だけを「信号で制動」と数える（駅に止まる制動を除く）


def rec_path(method_key, case, out_dir):
    """1秒ごとの記録の CSV。method_key は REF_RUNS の名前（前の出力）か、ケース全体の走らせ方の名前（v30・L2 など）。"""
    if method_key in REF_RUNS:
        d, drv = REF_RUNS[method_key]
        return os.path.join(REF_DIR, d, "記録", f"{case}_{drv}_記録.csv")
    return os.path.join(out_dir, "記録", f"{case}_{method_key}_記録.csv")


def signal_metrics(path):
    """信号現示が下がっていた秒（走行中・全列車の合計）と、信号で制動を始めた回数（駅から150m より遠い所・5km/h 超で
    先行に近づいて信号現示が下がっているときに制動を始めた回数）。信号待ち（停止限界の近くで抑えられた秒）は held_s。"""
    import numpy as np
    import pandas as pd
    if not os.path.exists(path):
        return {}
    MS = _mods()[5]
    d = pd.read_csv(path, encoding="utf-8-sig")
    run = d[d["dw"] == 0]
    st = np.array(MS.ROUTE[1:], dtype=float)
    n = 0
    for _tr, g in run.groupby("train", sort=False):
        a, T, x, v = g["a"].values, g["T"].values, g["x"].values, g["v"].values
        low = (g["sig"] < g["limit"] - SIG_LOW_KMH).values
        for i in range(1, len(a)):
            onset = int(a[i]) == MS.B_ and (int(a[i - 1]) != MS.B_ or T[i] - T[i - 1] > 1.5)
            if onset and low[i] and v[i] > 5.0:
                nxt = st[st > x[i] + 0.005]
                if len(nxt) and nxt[0] - x[i] > SIG_BRAKE_FAR_KM:
                    n += 1
    return {"sig_low_s": int((run["sig"] < run["limit"] - SIG_LOW_KMH).sum()), "sig_brake_n": n}


def train_rows(method_key, case, out_dir):
    """列車ごとの値（trains.csv か closed*.jsonl の trains）→ {列車: 行}。"""
    import glob
    import pandas as pd
    if method_key in REF_RUNS:
        d, drv = REF_RUNS[method_key]
        p = os.path.join(REF_DIR, d, "trains.csv")
        if not os.path.exists(p):
            return {}
        t = pd.read_csv(p)
        t = t[(t["case"] == case) & (t["driver"] == drv)]
        return {r["train"]: r.to_dict() for _, r in t.iterrows()}
    for path in sorted(glob.glob(os.path.join(out_dir, "closed*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            dd = json.loads(line)
            if dd["summ"]["case"] == case and dd["summ"]["method"] == method_key:
                return {r["train"]: r for r in dd["trains"]}
    return {}


def ref_summaries():
    """前に走らせた協調のテストの summary.csv（ATO・規則どおり・DQN）。"""
    import pandas as pd
    out = []
    for nm, (d, drv) in REF_RUNS.items():
        p = os.path.join(REF_DIR, d, "summary.csv")
        if not os.path.exists(p):
            continue
        s = pd.read_csv(p)
        s = s[s["driver"] == drv].copy()
        s["method"] = nm
        s["figs"] = os.path.join(REF_DIR, d, "図")
        out.append(s)
    return pd.concat(out, ignore_index=True) if out else None


def closed_report(out_dir):
    import glob
    import pandas as pd
    paths = sorted(glob.glob(os.path.join(out_dir, "closed*.jsonl")))
    if not paths:
        return
    summ, dec = [], []
    for path in paths:
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            summ.append(d["summ"])
            dec += d["decisions"]
    df = pd.DataFrame(summ)
    df["group"] = df["case"].map(group_of)
    df.to_csv(os.path.join(out_dir, "ケースごと.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(dec).to_csv(os.path.join(out_dir, "停車の判断.csv"), index=False, encoding="utf-8-sig")
    keys = ["W_mean", "J", "delay_sum", "stop_mid_s", "held_s", "switches", "short_phases", "failures"]
    g = df.groupby(["group", "method"])[keys].mean().round(2)
    g["cases"] = df.groupby(["group", "method"]).size()
    g.to_csv(os.path.join(out_dir, "群ごと.csv"), encoding="utf-8-sig")
    print(g.to_string(), flush=True)
    # レジュメ用: 前の出力（ATO・規則どおり・DQN）と、停車の判断だけ変えた走らせ方を同じケースで並べる
    ref = ref_summaries()
    if ref is not None:
        c = df.copy()
        c["method"] = c["method"].map(lambda m: METHOD_JA.get(m, m))
        both = pd.concat([ref[["case", "method"] + SUMM_KEYS], c[["case", "method"] + [k for k in SUMM_KEYS if k in c]]], ignore_index=True)
        cases = sorted(set(c["case"]))
        both = both[both["case"].isin(cases)].copy()
        # どの決め方も走り終えたケースだけで比べる（途中でまとめても平均が別のケースの組にならないように）
        per = both.groupby("case")["method"].nunique()
        common = sorted(per[per == both["method"].nunique()].index)
        print(f"レジュメ用: すべての決め方がそろったケース {len(common)} / {len(cases)}", flush=True)
        both = both[both["case"].isin(common)].copy()
        both["group"] = both["case"].map(group_of)
        ja2key = {v: k for k, v in METHOD_JA.items()}
        sig = [signal_metrics(rec_path(m if m in REF_RUNS else ja2key.get(m, m), cs, out_dir)) for cs, m in zip(both["case"], both["method"])]
        for k in SIG_KEYS:
            both[k] = [x.get(k, float("nan")) for x in sig]
        both.to_csv(os.path.join(out_dir, "レジュメ用_ケースごと.csv"), index=False, encoding="utf-8-sig")
        t = both.groupby(["group", "method"])[SUMM_KEYS + SIG_KEYS].mean().round(2)
        t["cases"] = both.groupby(["group", "method"]).size()
        t.to_csv(os.path.join(out_dir, "レジュメ用_群ごと.csv"), encoding="utf-8-sig")
        t2 = both.groupby(["method"])[SUMM_KEYS + SIG_KEYS].mean().round(2)
        t2["cases"] = both.groupby(["method"]).size()
        t2.to_csv(os.path.join(out_dir, "レジュメ用_全体.csv"), encoding="utf-8-sig")
        print(t.to_string(), flush=True)
        try:
            handout_figure(both, out_dir)
        except Exception as e:
            print(f"図の誤り: {type(e).__name__}: {e}", flush=True)
    try:
        ref_handout(out_dir)
    except Exception as e:
        print(f"35ケースの表の誤り: {type(e).__name__}: {e}", flush=True)
    try:
        handout_runcurves(out_dir, HANDOUT_RC_CASES)
    except Exception as e:
        print(f"運転曲線の図の誤り: {type(e).__name__}: {e}", flush=True)


HANDOUT_METHODS = [("ATO（今の自動運転を模したもの）", "ATO", "#9c9c9c"), ("規則どおり v30（今）", "規則どおり v30", "#257de0"),
                   ("規則どおり v31", "規則どおり v31", "#257de0"), ("状況②③ですぐ発車", "状況②③ですぐ発車", "#257de0"),
                   ("見込みの規則（目安）", "見込みの規則（目安）", "#257de0"),
                   ("DQN（M2 10,000 サイクル）", "DQN（M2 10,000）", "#00b894"),
                   ("停車の判断だけ LLM（L1）", "停車の判断だけ LLM（L1・表なし）", "#f47230"),
                   ("停車の判断だけ LLM（L2）", "停車の判断だけ LLM（L2・表あり）", "#f47230")]
HANDOUT_KEYS = [("W_mean", "乗客の平均待ち時間 W [秒]（点）"), ("delay_sum", "遅れの合計 [秒]"), ("switches", "ノッチの切り替え [回]"),
                ("sig_low_s", "信号現示が下がっていた [秒]"), ("held_s", "信号待ち（停止限界の近く）[秒]"), ("stop_mid_s", "駅間停車 [秒]")]


def handout_figure(both, out_dir, methods=None, fname="レジュメ用_群ごと.png", title=None):
    """レジュメ用: 群ごと（行）× 物差し（列）に、決め方ごとの平均を横棒で並べる（同じケースだけで比べる）。"""
    import numpy as np
    plt = _font()
    groups = [g for g in ("90秒（詰まり）", "120秒・指令なし", "指令あり", "日中300秒") if (both["group"] == g).any()] + ["全体"]
    ms = [m for m in (methods or HANDOUT_METHODS) if (both["method"] == m[0]).any()]
    fig, axes = plt.subplots(len(groups), len(HANDOUT_KEYS), figsize=(3.3 * len(HANDOUT_KEYS), 0.42 * len(ms) * len(groups) + 1.6),
                             squeeze=False)
    for i, g in enumerate(groups):
        sub = both if g == "全体" else both[both["group"] == g]
        cases = sorted(set(sub[sub["method"] == ms[0][0]]["case"])) if ms else []
        for j, (k, ttl) in enumerate(HANDOUT_KEYS):
            ax = axes[i, j]
            vals = [float(sub[(sub["method"] == m[0]) & sub["case"].isin(cases)][k].mean()) for m in ms]
            y = np.arange(len(ms))[::-1]
            fin = [v for v in vals if np.isfinite(v)]
            if k == "W_mean":
                # W は差が小さく、0 から始まる棒では見えない。軸を切った棒は差を大きく見せるので、点で示す（軸は0から始まらない）
                lo_, hi_ = (min(fin), max(fin)) if fin else (0.0, 1.0)
                pad = max(0.6, (hi_ - lo_) * 0.35)
                ax.hlines(y, lo_ - pad, vals, color="#e3e3e3", lw=1.0, zorder=1)
                ax.scatter(vals, y, s=46, color=[m[2] for m in ms], edgecolor="white", linewidth=1.0, zorder=3)
                for yy, v in zip(y, vals):
                    ax.text(v + pad * 0.12, yy + 0.18, f"{v:.1f}", va="bottom", ha="left", fontsize=8, color="#333")
                ax.set_xlim(lo_ - pad, hi_ + pad)
                ax.set_ylim(-0.6, len(ms) - 0.4)
            else:
                ax.barh(y, vals, color=[m[2] for m in ms], height=0.62)
                vmax = max(fin + [0.0])
                if vmax <= 1e-6:
                    vmax = 1.0                      # すべて0の欄（軸の目盛りが 1e-9 にならないように）
                for yy, v in zip(y, vals):
                    ax.text(v + vmax * 0.02, yy, f"{v:.1f}", va="center", fontsize=8, color="#333")
                ax.set_xlim(0, vmax * 1.22)
            ax.set_yticks(y)
            ax.set_yticklabels([m[1] for m in ms] if j == 0 else [], fontsize=8.5)
            ax.grid(axis="x", color="#e6e6e6", lw=0.6)
            ax.tick_params(axis="x", labelsize=8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(ttl, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{g}（{len(cases)}ケース）", fontsize=9.5)
    fig.suptitle(title or ("ケースごとの平均（5本の列車・山形の5駅）。ATO・DQN は前に走らせた協調のテスト、ほかは停車時間の試し その5 のケース全体の走らせ方\n"
                           "（LLM は先行が次の駅にいる停車〔規則の状況②③〕だけを判断し、ほかの運転は規則どおり）"), fontsize=10.5)
    # 【12/09】W の注意書き（指令ありで ATO の W が小さく見える理由）
    fig.text(0.01, 0.006, "W＝駅で列車を待つ乗客の平均待ち時間（各駅の発車間隔 h から Σh²/(2Σh)）。駅間で止まった列車の車内の待ちは入らない。"
             "指令ありで ATO の W が小さいのは、ATO が駅で待たずに出て駅間で止まり、その間の待ちが車内の待ちになって数えられないため。",
             fontsize=8, color="#555", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(os.path.join(out_dir, fname), dpi=150)
    plt.close(fig)


REF_HANDOUT_METHODS = [("ATO（今の自動運転を模したもの）", "ATO", "#9c9c9c"), ("規則どおり v30（前の出力）", "規則どおり v30", "#257de0"),
                       ("規則どおり v31（前の出力）", "規則どおり v31", "#257de0"), ("DQN（M2 10,000 サイクル）", "DQN（M2 10,000）", "#00b894")]


def ref_handout(out_dir):
    """レジュメ用: 前に走らせた協調のテスト（ATO・規則どおり v30・v31・DQN）だけで、35ケースすべての表と図（信号現示の物差しつき）。"""
    import pandas as pd
    ref = ref_summaries()
    if ref is None:
        return
    ref = ref[["case", "method"] + SUMM_KEYS].copy()
    per = ref.groupby("case")["method"].nunique()
    ref = ref[ref["case"].isin(per[per == ref["method"].nunique()].index)].copy()
    ref["group"] = ref["case"].map(group_of)
    sig = [signal_metrics(rec_path(m, cs, out_dir)) for cs, m in zip(ref["case"], ref["method"])]
    for k in SIG_KEYS:
        ref[k] = [x.get(k, float("nan")) for x in sig]
    ref.to_csv(os.path.join(out_dir, "レジュメ用_35ケース_ケースごと.csv"), index=False, encoding="utf-8-sig")
    t = ref.groupby(["group", "method"])[SUMM_KEYS + SIG_KEYS].mean().round(2)
    t["cases"] = ref.groupby(["group", "method"]).size()
    t.to_csv(os.path.join(out_dir, "レジュメ用_35ケース_群ごと.csv"), encoding="utf-8-sig")
    t2 = ref.groupby(["method"])[SUMM_KEYS + SIG_KEYS].mean().round(2)
    t2["cases"] = ref.groupby(["method"]).size()
    t2.to_csv(os.path.join(out_dir, "レジュメ用_35ケース_全体.csv"), encoding="utf-8-sig")
    print(t.to_string(), flush=True)
    handout_figure(ref, out_dir, methods=REF_HANDOUT_METHODS, fname="レジュメ用_35ケース_群ごと.png",
                   title=f"協調のテスト {ref['case'].nunique()} ケースの平均（5本の列車・山形の5駅）: ATO・規則どおり（v30・v31）・DQN（マルチの学習 10,000 サイクル）")


HANDOUT_RC_CASES = ["M5_11", "M5_12", "M5_14", "M5_17", "M5_26", "M5_28"]
HANDOUT_RC_SHORT = {"ATO": "ATO", "規則どおり v30": "規則 v30", "DQN": "DQN", "LLM（L1・表なし）": "LLM L1", "LLM（L2・表あり）": "LLM L2"}
HANDOUT_RC_METHODS = [("ATO（今の自動運転を模したもの）", "ATO", "#9c9c9c", "-"), ("規則どおり v30（前の出力）", "規則どおり v30", "#257de0", "-"),
                      ("DQN（M2 10,000 サイクル）", "DQN", "#00b894", "-")]
HANDOUT_RC_LLM = {"L1": ("LLM（L1・表なし）", "#f47230", "-"), "L2": ("LLM（L2・表あり）", "#f47230", (0, (5, 2)))}


def handout_runcurves(out_dir, cases, llm=("L1", "L2")):
    """レジュメ用: 1ケースの列車ごとの運転曲線（速度と位置）を、ATO・規則どおり・DQN・停車の判断だけ LLM で重ねる。
    点線＝その決め方で信号現示（CBTC）が先行に近づいて下がっていた所の現示、▼＝駅間で止まった所。右に列車ごとの値。"""
    import numpy as np
    import pandas as pd
    plt = _font()
    MS = _mods()[5]
    st_km, st_nm = list(MS.ROUTE[1:]), list(MS.ROUTE_NAMES[1:])
    for case in cases:
        meths = list(HANDOUT_RC_METHODS) + [(k, *HANDOUT_RC_LLM[k]) for k in llm if k in HANDOUT_RC_LLM]
        recs, trs = {}, {}
        for key, _lab, _col, _ls in meths:
            pth = rec_path(key, case, out_dir)
            if os.path.exists(pth):
                recs[key] = pd.read_csv(pth, encoding="utf-8-sig")
                trs[key] = train_rows(key, case, out_dir)
        meths = [m for m in meths if m[0] in recs]
        if not meths:
            continue
        trains = sorted(set(recs[meths[0][0]]["train"]))
        desc = case_scen(case).get("desc", "")
        fig, axes = plt.subplots(len(trains), 1, figsize=(15.5, 2.15 * len(trains) + 1.5), sharex=True, squeeze=False)
        for i, tr in enumerate(trains):
            ax = axes[i, 0]
            for x in st_km:
                ax.axvline(x, color="#d0d0d0", lw=0.8, zorder=0)
            g0 = recs[meths[0][0]]
            g0 = g0[(g0["train"] == tr) & (g0["dw"] == 0)]
            ax.plot(g0["x"], np.where(g0["vstd"] > 0, g0["vstd"], np.nan), color="#bdbdbd", lw=1.0, ls=(0, (3, 2)), zorder=1)
            lines = []
            for key, lab, col, ls in meths:
                g = recs[key]
                g = g[g["train"] == tr].sort_values("T")
                base = key.startswith("ATO")          # ATO は太く淡く下に敷く（ほかの線と重なっても見えるように）
                ax.plot(g["x"], g["v"], color=col, lw=3.0 if base else 1.5, ls=ls, zorder=2.5 if base else 3,
                        alpha=0.75 if base else 1.0, solid_capstyle="round")
                run = g[g["dw"] == 0]
                low = run["sig"] < run["limit"] - SIG_LOW_KMH
                ax.plot(run["x"], np.where(low, run["sig"], np.nan), color=col, lw=1.0, ls=":", zorder=2)
                stop = run[(run["v"] <= 0.5) & ~run["x"].apply(lambda z: any(P - 0.030 <= z <= P + 0.005 for P in st_km))]
                if len(stop):
                    xs = stop["x"].round(3).unique()
                    ax.plot(xs, [2.5] * len(xs), ls="none", marker="v", ms=7, color=col, mec="white", mew=0.8, zorder=4)
                r = trs.get(key, {}).get(tr, {})
                if r:
                    lines.append(f"{HANDOUT_RC_SHORT.get(lab, lab)}: 遅れ {r.get('arr5_delay', float('nan')):+.0f}秒・切替 {int(r.get('switches', 0))}回・"
                                 f"信号待ち {int(r.get('held_s', 0))}秒・駅間停車 {int(r.get('stop_mid_s', 0))}秒")
            ax.set_ylim(0, 80)
            ax.set_xlim(st_km[0] - 0.05, st_km[-1] + 0.05)
            ax.set_ylabel("速度 [km/h]", fontsize=9)
            ax.grid(axis="y", color="#eeeeee", lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=8.5)
            ax.text(0.006, 0.97, f"列車{tr}", transform=ax.transAxes, va="top", ha="left", fontsize=10.5, color="#222", fontweight="bold")
            ax.text(1.01, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=8.3, color="#333", linespacing=1.45)
            if i == 0:
                top = ax.secondary_xaxis("top")
                top.set_xticks(st_km)
                top.set_xticklabels(st_nm, fontsize=9, color="#444")
                top.tick_params(length=0)
                top.spines["top"].set_visible(False)
        axes[-1, 0].set_xlabel("位置 [km]", fontsize=9.5)
        from matplotlib.lines import Line2D
        hd = [Line2D([], [], color=col, lw=1.8, ls=ls, label=lab) for _k, lab, col, ls in meths]
        hd += [Line2D([], [], color="#bdbdbd", lw=1.2, ls=(0, (3, 2)), label="標準運転曲線"),
               Line2D([], [], color="#666", lw=1.0, ls=":", label="信号現示（先行に近づいて下がった所・色は決め方）"),
               Line2D([], [], color="#666", ls="none", marker="v", ms=7, label="駅間で止まった所")]
        H = fig.get_figheight()
        fig.subplots_adjust(left=0.05, right=0.725, top=1 - 1.25 / H, bottom=1.0 / H, hspace=0.18)
        fig.legend(handles=hd, loc="upper center", ncol=min(len(hd), 4), fontsize=9, frameon=False, bbox_to_anchor=(0.39, 1 - 0.38 / H))
        fig.suptitle(f"{case}　{desc}　— 列車ごとの運転曲線（ランカーブ）", fontsize=11.5, y=1 - 0.08 / H)
        fig.text(0.05, 0.08 / H, "ATO＝今の自動運転を模したもの（標準運転曲線に従い、信号現示が下がれば減速。回復運転・駅での間隔調整はしない）　"
                 "規則どおり＝ルール報酬で1歩ずつ最も高い操作を選ぶ運転（v30）\n"
                 "DQN＝マルチエージェントの学習 10,000 サイクル　LLM＝先行が次の駅にいる停車だけ LLM が留まる秒を決め、ほかは規則どおり　"
                 "右の値: 遅れ＝四季の郷の着の遅れ・切替＝走行中のノッチの切り替え・信号待ち＝停止限界の近くで抑えられた秒",
                 fontsize=7.8, color="#555", linespacing=1.5)
        fig.savefig(os.path.join(out_dir, f"レジュメ用_運転曲線_{case}.png"), dpi=150)
        plt.close(fig)
        print(f"  レジュメ用_運転曲線_{case}.png", flush=True)


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--workers", type=int, default=24)
    m.add_argument("--cases", nargs="*")
    t = sub.add_parser("truth")
    t.add_argument("--workers", type=int, default=28)
    t.add_argument("--sids", nargs="*")
    t.add_argument("--ev", action="store_true", help="着・発の時刻つきで走らせ直す（truth_ev.jsonl）")
    ce = sub.add_parser("closed-ev")
    ce.add_argument("--methods", nargs="+", default=["v30", "v31", "h0", "fc_nom", "fc_max", "nng", "rp_L1", "rp_L2", "A2"])
    ce.add_argument("--cases", nargs="*")
    ce.add_argument("--workers", type=int, default=24)
    ce.add_argument("--no-fig", action="store_true")
    re_ = sub.add_parser("ref-ev")
    re_.add_argument("--refs", nargs="+", default=["ATO（今の自動運転を模したもの）", "規則どおり v30（前の出力）", "DQN（M2 10,000 サイクル）"])
    re_.add_argument("--cases", nargs="*")
    re_.add_argument("--workers", type=int, default=24)
    sub.add_parser("arrival")
    a2p = sub.add_parser("a2")
    a2p.add_argument("--refresh", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--show")
    r.add_argument("--conds", nargs="*")
    r.add_argument("--sids", nargs="*")
    r.add_argument("--limit", type=int)
    r.add_argument("--no-pause", action="store_true")
    z = sub.add_parser("analyze")
    z.add_argument("--workers", type=int, default=28)
    z.add_argument("--no-run", action="store_true")
    c = sub.add_parser("closed")
    c.add_argument("--methods", nargs="+", default=["v30", "v31", "h0", "fc_nom", "nng", "L2"])
    c.add_argument("--cases", nargs="*")
    c.add_argument("--workers", type=int, default=12)
    c.add_argument("--llm-workers", type=int, default=3)
    c.add_argument("--no-fig", action="store_true")
    c.add_argument("--no-pause", action="store_true")
    c.add_argument("--tag", default="")
    cr = sub.add_parser("closed-report")
    sub.add_parser("handout-ref")
    hr = sub.add_parser("handout-rc")
    hr.add_argument("--cases", nargs="+", default=HANDOUT_RC_CASES)
    hr.add_argument("--llm", nargs="*", default=["L1", "L2"])
    sl = sub.add_parser("select")
    sl.add_argument("--n", type=int, default=80)
    sl.add_argument("--seed", type=int, default=5)
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "make":
        return make(a)
    if a.cmd == "truth":
        return truth(a)
    if a.cmd == "run":
        return run(a)
    if a.cmd == "analyze":
        return analyze(a)
    if a.cmd == "closed":
        return closed(a)
    if a.cmd == "select":
        return select(a)
    if a.cmd == "closed-ev":
        return closed_ev(a)
    if a.cmd == "arrival":
        return arrival(a)
    if a.cmd == "ref-ev":
        return ref_ev(a)
    if a.cmd == "a2":
        res = a2_holds(refresh=a.refresh)
        import collections
        c = collections.Counter((v["why"], v["h"] > 0) for v in res.values())
        for k, n in sorted(c.items(), key=lambda kv: -kv[1]):
            print(f"  {k[0]}: {n}")
        for sid, v in res.items():
            if v["h"] > 0 or (v.get("excess") is not None and v["excess"] >= 20):
                print(f"  {sid}: 留まる {v['h']}秒・後ろの開き {v['excess']:.0f}秒（a {v['a0']:.0f}・a' の基準 {v['Ha']:.0f}・b {v['b0']:.0f}）")
        return 0
    if a.cmd == "closed-report":
        closed_report(os.path.join(OUT_DIR, "ケース全体"))
        return 0
    if a.cmd == "handout-ref":
        ref_handout(os.path.join(OUT_DIR, "ケース全体"))
        return 0
    if a.cmd == "handout-rc":
        handout_runcurves(os.path.join(OUT_DIR, "ケース全体"), a.cases, a.llm)
        return 0
    if a.cmd == "list":
        write_list(load_states(selected=False)[0])
        return 0


if __name__ == "__main__":
    sys.exit(main())
