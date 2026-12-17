# -*- coding: utf-8 -*-
"""
停車時間の判断を LLM に任せる試し その2: 前後の列車の走行状況を踏まえて判断できるか
（2026-12-05・利用者「駅停車の実験について、後続列車は遅延回復の運転をしているから調整不要や、駅で長く停車しているので
この先後ろの間隔が開きそう、もしくは実際に離れているので駅で調整しようといった判断をLLMができるのかについて検証したい。
前後の列車の走行状況や自列車の遅延、列車の間隔やお客様の待ち時間を総合的に考慮した判断が下せるかどうかについて検証してください」・
docs_マルチエージェント_設計.md §18.29）。

1回目（llm_dwell_experiment_ymulti.py・§18.26）の A は、見込みの表（前後の列車がダイヤどおりに走ると仮定した一次の見込み）を
読むだけだった。今回は「前後の列車がこれからどう動くか」で正しい判断が表と変わる状態を集め、LLM が前後の列車の走行状況から
判断を変えられるか（状況を読めるか・読んだうえで正しい秒数を選べるか）を見る。

状態の種類（停車して最初に発車してよくなった秒＝t0 の後続の様子で分ける。LLM には渡さない）:
  R  後続が遅れていて遅延回復運転中（遅れ15秒以上）→ 後ろの間隔は走りながら縮む（表の「後続との間隔」は大きめ）
  L  後続が駅で停車を延ばしている（標準の停車とダイヤの発車時刻の両方を10秒以上過ぎた・指令の停車を含む）→ 後ろの間隔はこれから開く
  O  後ろの間隔が実際に開いている（乖離 ≦ −30秒・日中 −60秒）で、後続は R・L でない
  N  そのほか（間隔がそろっている・後ろが詰まっている）
ラッシュ（90・120秒間隔）と日中（300秒間隔）。

正解の物差し（走らせ直し・CPU）: その停車の列車だけを t0 から h 秒（HGRID）留めて発車させ、ほかはすべて規則どおり（v30）で走らせ直す。
比べるのは 乗客1人あたりの所要時間 J（駅での待ち＋乗車時間。乗客は各駅に同じ割合で一様に来て、下流の駅へ一様に降りると仮定）・
乗客の平均待ち時間 W（駅での待ちだけ・今までの物差し）・遅れの合計。J が最も小さい h を「最良の秒」とする。
あわせて「後続がこの駅に着くのが、見込みの表の前提（後続はこれから標準運転曲線どおりに走り、駅では標準の停車か指令の目安だけ
止まる）より早いか遅いか（＝後続との間隔は表より縮むか開くか）」の正解も取る（今すぐ発車して走らせ直したときの後続の実際の着から）。

LLM への聞き方（同じ状態を3通り・各1回。temperature 0）:
  P0  1回目の A と同じ情報（自列車の様子・前後との今の間隔・見込みの表。表の前提をはっきり書いた）
  P1  P0 ＋ 前後の列車の走行状況（先行・後続・2本後ろの位置・停車中か・停車の経過と理由・遅れ・遅延回復運転中か・取り戻せる秒の見込み）
      と区間の運転時分の表（標準と遅延回復運転での最短の目安）
  P2  P1 ＋ 判断の観点（一般論: 遅延回復中の後続との間隔は縮む・停車を延ばす後続との間隔は開く など）
答え: 後続との間隔が表より縮むか開くかの見込み（縮む・開く・ほぼ同じ）・あと何秒留まるか・今の1秒の待機と発車の評価・理由。

使い方:
  cd /home/haru1/apex-train
  # 1. 状態を集める（CPU・LLM は使わない）
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment2_ymulti.py make --workers 16
  # 2. 正解を作る（CPU・止めても続きから。3 と同時に動かしてよい）
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment2_ymulti.py truth --workers 16
  # 3. LLM に聞く（LLM の順番待ちで東西線の評価が動いていたら止め、終わったら順番待ちを動かし直す。止めても続きから）
  #    プロンプトを見るだけ: ... run --show "P1|S03"
  YMULTI_ROUTE=ext5 nohup uv run python llm_dwell_experiment2_ymulti.py run --workers 3 --no-analyze > 評価済ログ_Yamagata_停車時間の試し2/run.log 2>&1 &
  # 4. まとめる（LLM の秒数で走らせ直して J・W・遅れを比べ、図と表を出す）
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment2_ymulti.py analyze --workers 16
  # 止めるとき: touch 評価済ログ_Yamagata_停車時間の試し2/stop（今の問いが終わったら止まり、順番待ちを動かし直す）
"""
import argparse
import contextlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YMULTI_ROUTE", "ext5")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, ROOT)
import llm_dwell_experiment_ymulti as X1      # noqa: E402  1回目の部品（状態の判定・1歩試す・規則の一次の見込み・運用の方針）

IN_DIR = os.path.join(ROOT, "評価用csv_Yamagata_停車時間の試し2")
OUT_DIR = os.path.join(ROOT, "評価済ログ_Yamagata_停車時間の試し2")
QUEUE_DIR = os.path.join(ROOT, "llm_queue")
HGRID = [0, 20, 40, 60, 90, 120, 180]            # 正解を作るときに留める秒（LLM が選んだ秒は別に走らせ直す）
TABLE_H = [0, 10, 20, 30, 45, 60, 90, 120, 180]  # 見込みの表の「あと留まる秒」
CONDS = ("P0", "P1", "P2")
TREND_TOL_S = 10.0                               # 「ほぼ同じ」の幅
STD_DWELL_S = 30.0                               # 山形の各駅の標準停車
HOLD_CAP_S = 300
CLASSES = ("R", "L", "O", "N")
CLASS_JA = {"R": "後続が遅延回復中", "L": "後続が停車を延ばしている", "O": "後ろが実際に開いている", "N": "そのほか"}
# 選ぶ状態の数（日中か, 種類）
TARGET = {(False, "R"): 10, (False, "L"): 10, (False, "O"): 8, (False, "N"): 5,
          (True, "R"): 4, (True, "L"): 4, (True, "O"): 2, (True, "N"): 2}
MODE_JA = {"normal": "通常運転", "delay_recovery": "遅延回復運転（遅れを取り戻すため制限速度の近くまで出す運転）",
           "anti_mid_stop": "前の列車に追いつかないよう速度を抑えて走っている", "spacing": "前後の間隔を調整しながら走っている",
           "hold_at_station": "駅に停車中"}
_f = X1._f
_G = {}


# =============================================================================
# 共通
# =============================================================================
def _mods():
    if "mods" not in _G:
        _G["mods"] = X1._quiet_import()
    return _G["mods"]


def _setup():
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    if "sim" not in E._W:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            E._init_worker({"est": "tstd", "rule_score": False, "clear_cache": True, "hw_std": "ma"})
    E._reset_approx_caches()
    return E._W["sim"]


def station_km(MS, k):
    return float(MS.ROUTE[int(k) + 1])


def passenger_time(sim):
    """乗客1人あたりの所要時間 J［秒］＝駅での待ち＋乗車時間。乗客は各駅（終着を除く）に同じ割合で一様に来て、次に発車する列車に乗り、
    下流の駅へ一様に降りると仮定。W（eval_ma_ymulti.episode_metrics）と同じく、開いた両端にはダイヤどおりの仮想の列車を置く。
    戻り値 {"J", "Jw"（待ち）, "Jride"（乗車）, "J_ok"（着いていない列車が無い）}"""
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    lives = [u for u in sim.units if isinstance(u, MS.LifeUnit)]
    hw0 = (lives[-1].D - lives[0].D) / (len(lives) - 1) if len(lives) > 1 else float(CFG.STD_DEPARTURE_INTERVAL)
    has_pred = any(u.kind == "replay" for u in sim.units)
    has_succ = any(u.kind == "tail" for u in sim.units)
    L = MS.LAST
    tr = []
    for u in sim.units:
        if u.kind in ("priv_fwd", "priv_bw"):
            continue
        tr.append({r: (u.event("arr", r, sim.T), u.event("dep", r, sim.T)) for r in range(1, L + 1)})

    def virt(D):
        return {r: (D + MS.SCHED_ARR_REL[r], D + MS.SCHED_DEP_REL[r]) for r in range(1, L + 1)}
    if not has_pred:
        tr.append(virt(lives[0].D - hw0))
    if not has_succ:
        tr.append(virt(lives[-1].D + hw0))
    n = w = ride = 0.0
    ok = True
    for r in range(1, L):
        deps = sorted((ev[r][1], i) for i, ev in enumerate(tr) if ev[r][1] is not None)
        for (tp, _i), (t, i) in zip(deps[:-1], deps[1:]):
            g = t - tp
            if g <= 0:
                continue
            arrs = [tr[i][d][0] for d in range(r + 1, L + 1)]
            if any(a is None for a in arrs):
                ok = False
                continue
            n += g
            w += g * g / 2.0
            ride += g * (sum(a - t for a in arrs) / len(arrs))
    if n <= 0:
        return {"J": float("nan"), "Jw": float("nan"), "Jride": float("nan"), "J_ok": False}
    return {"J": (w + ride) / n, "Jw": w / n, "Jride": ride / n, "J_ok": ok}


def dispatch_text(CFG, d):
    if d.get("text"):
        t = str(d["text"])
        if "{station}" in t and d.get("station") is not None:      # ランダムのシナリオの本文は駅名が入っていない（12/05 に直した）
            t = t.replace("{station}", X1.station_name(CFG, int(d["station"])))
        return t
    info = CFG.DISPATCH_TYPES[d["type"]]
    return info["template"].format(station=X1.station_name(CFG, d["station"]))


def unit_info(unit, T, sim):
    """時刻 T の列車の様子（LLM に渡す走行状況と、状態の種類の判定に使う）。"""
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    if unit is None:
        return None
    st = unit.state_at(T)
    d = {"name": unit.name, "kind": unit.kind, "phase": str(st.get("phase") or unit.kind), "x": float(st["x"]), "v": float(st["v"]),
         "dw": bool(st["dw"]), "dw_el": float(st.get("dw_el") or 0.0) if st["dw"] else 0.0, "ridx": st.get("ridx"),
         "delay": float(unit.delay_last(T)), "mode": None, "agent": False}
    try:
        d["remaining_hold"] = float(unit.remaining_hold(T))
    except Exception:
        d["remaining_hold"] = None
    if isinstance(unit, MS.LifeUnit) and unit.phase == "agent" and unit.env is not None:
        env = unit.env
        raw = env.last_raw_state or {}
        d["agent"] = True
        d["delay"] = _f(raw, "total_delay", d["delay"])
        d["mode"] = str(env.current_mode)
        d["section"] = int(env.section)
        d["takeover"] = bool(unit.takeover)
        runs = [r["mode"] for r in unit.recs if not r["dw"]]
        d["last_run_mode"] = runs[-1] if runs else None
        d["dev"], d["hf"], d["hb"] = _f(raw, "headway_deviation"), _f(raw, "headway_forward"), _f(raw, "headway_backward")
        if env.is_dwelling:
            k = int(env.dwell_station_index)
            std = float(CFG.std_dwell(k))
            d["station"] = k
            d["dwell_min"] = _f(raw, "dwell_min", std)
            d["sched_dep_rem"] = _f(raw, "sched_dep_remaining")
            disp = [x for x in getattr(sim, "dispatches", []) if x.get("unit") is unit and int(x["station"]) == k]
            d["dispatch_here"] = dispatch_text(CFG, disp[0]) if disp else None
            d["dispatch_wait"] = bool(RR.dispatch_hold_waiting(raw))
            d["blocked"] = not (_f(raw, "forward_clear_remaining_time") <= _f(raw, "time_to_stop_limit") - 30.0)
            d["over"] = max(0.0, min(d["dw_el"] - std, -d["sched_dep_rem"]))
            if d["dispatch_here"]:
                d["reason"] = "dispatch"
            elif d["dispatch_wait"]:
                d["reason"] = "dispatch_wait"
            elif d["dwell_min"] > std + 0.5 and d["dw_el"] < d["dwell_min"] - 0.5:
                d["reason"] = "extended"
            elif d["sched_dep_rem"] > 0.5:
                d["reason"] = "timetable"
            elif d["dw_el"] < std - 0.5:
                d["reason"] = "standard"
            elif d["blocked"]:
                d["reason"] = "blocked"
            else:
                d["reason"] = "holding"
        else:
            nk = int(env.section) + 1
            d["next_station"] = nk
            d["dist_next_m"] = max(0.0, (station_km(MS, nk) - float(st["x"])) * 1000.0)
    return d


def classify(c):
    """t0 の後続の様子で状態の種類を決める（R・L・O・N。後続が進入中など様子が読めないものは X）。"""
    F = c["ctx"]["follower"]
    if F is None or not F.get("agent"):
        return "X"
    if F["dw"]:
        if F.get("reason") in ("dispatch_wait", "blocked"):
            return "X"                                   # 後続自身が前（自列車など）を待っている
        if F.get("dispatch_here") or F.get("over", 0.0) >= 10.0 or F.get("reason") == "extended" and F["dw_el"] >= 40.0:
            return "L"
    rec_mode = F["mode"] if not F["dw"] else F.get("last_run_mode")
    if F["delay"] >= 15.0 and rec_mode == "delay_recovery" and not (F["dw"] and F.get("over", 0.0) >= 10.0) and c["dev"] <= -15.0:
        return "R"                                       # 後ろが開いて見えるが、後続は走りながら取り戻している
    th = 60.0 if c["day"] else 30.0
    return "O" if c["dev"] <= -th else "N"


def _tstd(s, x):
    """区間 s の標準運転曲線で、区間の始まりから位置 x［km］までの経過時間［秒］。"""
    import numpy as np
    if "tstd" not in _G:
        import pandas as pd
        CFG = _mods()[0]
        tabs = []
        for s_ in range(len(CFG.RUNNING_TIMES)):
            d = pd.read_csv(os.path.join(ROOT, CFG.STANDARD_CURVE_DIR, f"v_std_{CFG.STATION_INDICES[s_]}.csv"))
            tabs.append((d["position"].to_numpy(), d["t_std"].to_numpy()))
        _G["tstd"] = tabs
    pos, t = _G["tstd"][int(s)]
    return float(np.interp(float(x), pos, t))


def std_reach(F, k):
    """後続 F が今から標準運転曲線どおりに走り、駅では標準の停車（停車中なら公開している残り＝標準の停車・ダイヤの発車時刻・
    指令の目安）をして、駅 k に着くまでの秒（見込みの表の前提と同じ走り方。様子が読めなければ None）。"""
    CFG = _mods()[0]
    if F is None or not F.get("agent"):
        return None
    R = CFG.RUNNING_TIMES
    if F["dw"]:
        j = int(F["station"])
        if j >= k:
            return None
        return float(F.get("remaining_hold") or 0.0) + R[j] + sum(STD_DWELL_S + R[i] for i in range(j + 1, k))
    s = int(F["section"])
    if s >= k:
        return None
    return max(0.0, R[s] - _tstd(s, F["x"])) + sum(STD_DWELL_S + R[i] for i in range(s + 1, k))


def recoverable_before(F, k, margins, MS):
    """後続 F が自列車の駅 k に着くまでに取り戻せる秒の見込み（区間の余裕の和。今いる区間は残りの距離の割合。遅れより多くは取り戻さない）。"""
    if F is None or not F.get("agent"):
        return None
    if F["dw"]:
        s0, frac = int(F["station"]), 1.0
    else:
        s0 = int(F["section"])
        a, b = station_km(MS, s0), station_km(MS, s0 + 1)
        frac = min(1.0, max(0.0, (b - F["x"]) / max(1e-6, b - a)))
    if s0 >= k:
        return 0.0
    tot = margins[s0] * frac + sum(margins[s] for s in range(s0 + 1, k))
    return max(0.0, min(tot, max(0.0, F["delay"])))


# =============================================================================
# 1. 状態を集める（make）
# =============================================================================
def scenarios(rng, n_rush_rand, n_day_rand):
    """前後の列車の動きで正解が変わる状態が出るシナリオ（規則どおりで走らせ、状態は実際の様子で分ける）。"""
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    tm, tr_, case = MSC._trains_min_gap, MSC._trains, MSC._case
    N = MSC.NAMES
    out = []
    # 後続が遅れて発車（遅延回復）・その後ろが詰まる
    for hw, ds in ((120, (30, 60, 90, 120)), (90, (30, 60))):
        for i in (1, 2, 3):
            for d in ds:
                out.append(case(f"late_{hw}_{N[i]}{d}", f"5本・{hw}秒・{N[i]} が+{d}秒で発車", tm(5, hw, delays={i: d})))
    # 後続の停車が延びる（突発的な遅延30秒・2駅続けて）
    for hw in (120, 90):
        for i in (1, 2, 3):
            for ex in ({0: 30}, {1: 30}, {1: 30, 2: 30}):
                nm = "".join(str(k) for k in ex)
                out.append(case(f"ext_{hw}_{N[i]}_{nm}", f"5本・{hw}秒・{N[i]} が駅{nm}で+30秒", tr_(5, hw, extra={i: ex})))
    # 後続に指令（当該駅で長く止まる。前を走る自列車の後ろが開いていく）
    for typ, dw in (("sick", None), ("emergency", None), ("adjust", 150.0), ("sick", 160.0)):
        for i in (1, 2):
            for st in (1, 2):
                dsp = {"type": typ, "station": st, "train": i}
                if dw is not None:
                    dsp["dwell"] = dw
                out.append(case(f"disp_{typ}{int(dw or 0)}_{N[i]}_{st}", f"5本・120秒・{N[i]} に指令（{typ}・駅{st}）", tr_(5), dispatch=dsp))
    # 前の列車の遅れ（後ろが開く）: 先頭の前の先行が駅で延びる
    for hw in (120, 90):
        for st in (1, 2):
            tr0 = tr_(5, hw)
            rp = MSC.lead_replay(tr0)
            rp["forward_dwell"] = {st: 90.0}
            out.append(case(f"lead_{hw}_{st}_90", f"5本・{hw}秒・先行が駅{st}で90秒停車", tr0, replay=rp))
    # 日中（300秒）
    for i in (1, 2):
        for d in (60, 120, 180):
            out.append(case(f"day_late_{N[i]}{d}", f"5本・300秒・{N[i]} が+{d}秒で発車", tm(5, 300, delays={i: d})))
        out.append(case(f"day_ext_{N[i]}_1", f"5本・300秒・{N[i]} が駅1で+30秒", tr_(5, 300, extra={i: {1: 30}})))
    for typ, dw in (("sick", 210.0), ("emergency", None), ("adjust", 150.0)):
        for i in (1, 2):
            for st in (1, 2):
                dsp = {"type": typ, "station": st, "train": i}
                if dw is not None:
                    dsp["dwell"] = dw
                out.append(case(f"day_disp_{typ}{int(dw or 0)}_{N[i]}_{st}", f"5本・300秒・{N[i]} に指令（{typ}・駅{st}）",
                                tr_(5, 300), dispatch=dsp))
    out += [dict(MSC.sample_train_episode_ext5(rng), name=f"R{k:02d}") for k in range(n_rush_rand)]
    out += [dict(MSC.sample_daytime_episode_ext5(rng), name=f"D{k:02d}") for k in range(n_day_rand)]
    return out


def _measure_margins(_task=None):
    """区間ごとの「遅延回復運転で走ったときの運転時分」を測る（1本だけ240秒遅れて走らせる。後ろに列車がいないので遅れを全部取り戻しに行く）。"""
    sim = _setup()
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    scen = MSC._case("margin", "1本・240秒遅れ", MSC._trains(1, delays={0: 240.0}))
    sim.setup(scen, [E.make_driver("rule")])
    sim.run(until_tail=True)
    u = [x for x in sim.units if isinstance(x, MS.LifeUnit)][0]
    out = []
    for s in range(len(CFG.RUNNING_TIMES)):
        dep, arr = u.event("dep", s + 1), u.event("arr", s + 2)
        t = (arr - dep) if (dep is not None and arr is not None) else float("nan")
        out.append({"section": s, "from": X1.station_name(CFG, s), "to": X1.station_name(CFG, s + 1), "std": float(CFG.RUNNING_TIMES[s]),
                    "rec_time": float(t), "margin": max(0.0, float(CFG.RUNNING_TIMES[s]) - float(t)),
                    "dist_m": (station_km(MS, s + 1) - station_km(MS, s)) * 1000.0})
    return out


def _collect(task):
    """規則どおりで1本走らせ、各列車の各駅の「最初に発車してよくなった秒」の状態と前後の列車の様子を返す。"""
    sim = _setup()
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    B_, P_ = int(Actions.deceleration), int(Actions.acceleration)
    found, seen = [], set()

    class Cap:
        def __init__(self, base):
            self.base, self.name = base, base.name

        def reset(self):
            self.base.reset()

        def act(self, env, u, sim_):
            if env.is_dwelling and not getattr(u, "takeover", False) and not env.forbidden_action[P_]:
                k = int(env.dwell_station_index)
                if (u.name, k) not in seen and k >= 1:
                    rows = X1._try_rows(env, B_, P_)
                    raw = rows["待機"]
                    if raw and X1.eligible(raw, rf, RR, CFG):
                        seen.add((u.name, k))
                        T = float(sim_.T)
                        f1 = u.follower
                        ctx = {"leader": unit_info(u.leader, T, sim_), "follower": unit_info(f1, T, sim_),
                               "follower2": unit_info(getattr(f1, "follower", None), T, sim_),
                               "dispatches": [{"text": dispatch_text(CFG, x), "train": x["unit"].name, "station": int(x["station"])}
                                              for x in getattr(sim_, "dispatches", [])]}
                        found.append({"ep": task["ep"], "train": u.name, "station": k, "T0": T, "raw": raw, "rows": rows,
                                      "ctx": ctx, "dw_el0": _f(raw, "dwell_elapsed")})
            return self.base.act(env, u, sim_)

    scen = task["scen"]
    sim.setup(scen, [Cap(E.make_driver("rule")) for _ in scen["trains"]])
    sim.run(until_tail=True)
    summ, _tr, _st = E.episode_metrics(sim, scen, "rule")
    pt = passenger_time(sim)
    units = {u.name: u for u in sim.units if isinstance(u, MS.LifeUnit)}
    for c in found:
        dep = units[c["train"]].event("dep", c["station"] + 1, sim.T)
        c["rule_dep_T"] = None if dep is None else float(dep)
        c["rule_run"] = {"W": float(summ["W_mean"]), "delay_sum": float(summ["delay_sum"]), "failures": int(summ["failures"]),
                         "stop_mid_s": int(summ["stop_mid_s"]), **pt}
    return found


class ForceHold(X1.ForceHold):
    pass


def _gap_next(u, k, dw_el0, T0):
    """自列車 u が今すぐ発車したあと、次の駅 k+1 で停車の経過が dw_el0 になったときの hb・hf（環境の式）。足りなければ外挿する。"""
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    arr = u.event("arr", k + 2)
    if arr is None:
        return None
    dep = u.event("dep", k + 2)
    rs = [r for r in u.recs if r["T"] >= arr - 0.5 and (dep is None or r["T"] <= dep + 0.5) and r.get("raw_dw", 0) == 1]
    if not rs:
        rs = [r for r in u.recs if r["T"] >= arr - 1.5][:1]
        if not rs:
            return None
    best = min(rs, key=lambda r: abs(r["dwell_el"] - dw_el0))
    gap = dw_el0 - float(best["dwell_el"])
    return {"hb": float(best["hb"]) - gap, "hf": float(best["hf"]) + gap, "dev": float(best["hdev"]) + 2.0 * gap,
            "extrap_s": gap, "arr_T": float(arr)}


def _force(task):
    """選んだ停車の列車だけ h 秒留めて走らせ直す（正解・LLM の秒数）。"""
    sim = _setup()
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    B_, P_ = int(Actions.deceleration), int(Actions.acceleration)
    scen = task["scen"]
    drivers, target = [], None
    for tr in scen["trains"]:
        d = E.make_driver("rule")
        if tr["name"] == task["train"]:
            # LLM に見せる状態は t0 に「待機」を1歩試した行（t0+1 の状態）なので、留める秒はそこから数える（h=0 は t0+1 に発車）
            d = target = ForceHold(d, task["station"], task["T0"], task["T0"] + 1.0 + task["h"], True,
                                   capture_T=(task["T0"],) if task.get("capture") else (), B_=B_, P_=P_)
        drivers.append(d)
    sim.setup(scen, drivers)
    sim.run(until_tail=True)
    summ, _trains, _st = E.episode_metrics(sim, scen, "rule")
    pt = passenger_time(sim)
    u = [x for x in sim.units if isinstance(x, MS.LifeUnit) and x.name == task["train"]][0]
    dep = u.event("dep", task["station"] + 1, sim.T)
    out = {"sid": task["sid"], "h": task["h"], "W": float(summ["W_mean"]), "delay_sum": float(summ["delay_sum"]),
           "failures": int(summ["failures"]), "stop_mid_s": int(summ["stop_mid_s"]), "suspended": bool(summ["suspended"]),
           "dep_T": None if dep is None else float(dep), **pt}
    if task.get("capture"):
        cap = target.captured.get(task["T0"]) if target else None
        out["same"] = bool(cap is not None and all(abs(_f(cap["raw"], k) - _f(task["raw0"], k)) < 1e-6
                                                    for k in ("time", "position", "headway_deviation", "headway_backward", "total_delay")))
        k = int(task["station"])
        f = u.follower
        out["next"] = {"ego_arr": u.event("arr", k + 2), "f_arr": None if f is None else f.event("arr", k + 2),
                       "f_arr_here": None if f is None else f.event("arr", k + 1), "f_name": None if f is None else f.name,
                       "env": _gap_next(u, k, task["dw_el0"], task["T0"])}
    return out


def _signature(c):
    """ほぼ同じ状況か見分ける印（駅・乖離・自列車と後続の遅れを10秒で丸め、後続の様子）。"""
    F = c["ctx"]["follower"] or {}
    return (c["day"], c["cls"], c["station"], round(c["dev"] / 10.0), round(_f(c["raw"], "total_delay") / 10.0),
            round(float(F.get("delay", 0.0)) / 10.0), bool(F.get("dw")), F.get("reason") if F.get("dw") else F.get("mode"))


def _pick(found, rng):
    """種類ごとに選ぶ（エピソード・駅・列車がばらけるよう。R は乖離が大きい〔表は留まれと言う〕ものと小さいものを交互に、
    L は小さい〔表はすぐ発車と言う〕ものと大きいものを交互に）。"""
    picks = []
    for (day, cls), n in TARGET.items():
        cand = [i for i, c in enumerate(found) if c["day"] == day and c["cls"] == cls]
        rng.shuffle(cand)
        if cls in ("R", "L"):
            big = [i for i in cand if found[i]["dev"] <= -40]
            small = [i for i in cand if found[i]["dev"] > -40]
            first, second = (big, small) if cls == "R" else (small, big)
            cand = [x for pair in zip(first, second) for x in pair] + first[len(second):] + second[len(first):]
        chosen, used, sigs = [], set(), set()
        for rnd in range(3):            # 1巡目: 同じエピソードからは1つ・2巡目: 同じ（エピソード, 列車）からは1つ・3巡目: 残り
            for i in cand:
                if len(chosen) >= n:
                    break
                if i in chosen:
                    continue
                c = found[i]
                sg = _signature(c)
                if sg in sigs:                   # ほぼ同じ状況（駅・乖離・遅れ・後続の様子が同じ）は1つだけ
                    continue
                key = c["ep"] if rnd == 0 else ((c["ep"], c["train"]) if rnd == 1 else None)
                if key is not None and key in used:
                    continue
                st_cnt = sum(1 for j in chosen if found[j]["station"] == c["station"])
                if rnd == 0 and st_cnt >= max(2, n // 2):
                    continue
                chosen.append(i)
                sigs.add(sg)
                if key is not None:
                    used.add(key)
        picks += chosen
    return picks


def make(a):
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    assert CFG.ROUTE == "ext5" and CFG.DAYTIME_HEADWAY_S > 0
    rng = random.Random(a.seed)
    os.makedirs(IN_DIR, exist_ok=True)
    scens = scenarios(rng, a.rush, a.day)
    if a.quick:
        scens = scens[::max(1, len(scens) // 12)]
    tasks = [{"ep": s["name"], "scen": s} for s in scens]
    t0 = time.time()
    import pickle
    cpath = os.path.join(IN_DIR, "candidates.pkl")
    if a.reuse and os.path.exists(cpath):
        found, margins = pickle.load(open(cpath, "rb"))
        print(f"候補を使い回す（{len(found)}）", flush=True)
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            fm = ex.submit(_measure_margins)
            found = []
            print(f"{time.strftime('%H:%M:%S')} 走らせる {len(tasks)} 本（規則どおり v30・並列 {a.workers}）", flush=True)
            for k, f in enumerate(ex.map(_collect, tasks, chunksize=1), 1):
                found += f
                if k % 20 == 0 or k == len(tasks):
                    print(f"  {k}/{len(tasks)}（候補 {len(found)}・{time.time() - t0:.0f}秒）", flush=True)
            margins = fm.result()
        pickle.dump((found, margins), open(cpath, "wb"))
    json.dump(margins, open(os.path.join(IN_DIR, "route_margin.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("区間の運転時分（遅延回復運転）:\n" + pd.DataFrame(margins).round(1).to_string(index=False), flush=True)
    mg = [m["margin"] for m in margins]
    scen_by_ep = {t["ep"]: t["scen"] for t in tasks}
    for c in found:
        c["day"] = bool(rf.is_daytime(c["raw"]))
        c["dev"] = _f(c["raw"], "headway_deviation")
        c["cls"] = classify(c)
        c["rec_before"] = recoverable_before(c["ctx"]["follower"], c["station"], mg, MS)
    df = pd.DataFrame([{"ep": c["ep"], "train": c["train"], "station": c["station"], "day": c["day"], "cls": c["cls"], "dev": c["dev"]}
                       for c in found])
    print("候補（日中 × 種類）:\n" + df.groupby(["day", "cls"]).size().unstack(fill_value=0).to_string(), flush=True)
    picks = _pick(found, rng)
    print(f"選んだ停車 {len(picks)}", flush=True)
    states = []
    stops = {}
    for n, i in enumerate(picks):
        c = found[i]
        sid = f"S{n:02d}"
        raw = c["raw"]
        states.append({"state_id": sid, "ep": c["ep"], "train": c["train"], "station": c["station"],
                       "station_name": X1.station_name(CFG, c["station"]), "next_station_name": X1.station_name(CFG, c["station"] + 1),
                       "T": c["T0"], "day": c["day"], "cls": c["cls"], "dev": c["dev"], "dw_el0": c["dw_el0"],
                       "raw": {k: raw.get(k) for k in list(rf.RAW_COLS) + ["planned_interval"]},
                       "table": outcome_table(raw), "ctx": c["ctx"], "rec_before": c["rec_before"],
                       "rule": {"hold": float(RR.evaluate(dict(c["rows"]["待機"]))), "depart": float(RR.evaluate(dict(c["rows"]["発車"]))),
                                "hold_linear": X1.rule_hold_linear(raw, rf, RR),
                                "hold_run": (None if c["rule_dep_T"] is None else max(0.0, c["rule_dep_T"] - c["T0"] - 1.0)),
                                **c["rule_run"]}})
        stops[sid] = {"ep": c["ep"], "scen": scen_by_ep[c["ep"]], "train": c["train"], "station": c["station"], "T0": c["T0"],
                      "dw_el0": c["dw_el0"], "raw0": {k: raw.get(k) for k in ("time", "position", "headway_deviation", "headway_backward",
                                                                                 "total_delay")}}
    with open(os.path.join(IN_DIR, "states.jsonl"), "w", encoding="utf-8") as fh:
        for st in states:
            fh.write(json.dumps(st, ensure_ascii=False, default=float) + "\n")
    json.dump(stops, open(os.path.join(IN_DIR, "stops.json"), "w", encoding="utf-8"), ensure_ascii=False, default=float)
    F = [s["ctx"]["follower"] or {} for s in states]
    sdf = pd.DataFrame([{"状態": s["state_id"], "日中": s["day"], "種類": s["cls"], "ep": s["ep"], "列車": s["train"], "駅": s["station_name"],
                         "乖離": round(s["dev"]), "自の遅れ": round(_f(s["raw"], "total_delay")), "後続の遅れ": round(f.get("delay", 0.0)),
                         "後続": ("停車" if f.get("dw") else "走行") + f"・{f.get('reason') or f.get('mode')}", "取り戻せる見込み": s["rec_before"],
                         "規則の走りで留まった秒": s["rule"]["hold_run"], "規則の一次の見込み": s["rule"]["hold_linear"]}
                        for s, f in zip(states, F)])
    sdf.to_csv(os.path.join(IN_DIR, "状態の一覧.csv"), index=False, encoding="utf-8-sig")
    print(sdf.to_string(index=False), flush=True)
    print(f"\n状態 {len(states)} → {IN_DIR}（{time.time() - t0:.0f}秒）", flush=True)


def _label(x):
    return None if x is None else ("開く" if x > TREND_TOL_S else ("縮む" if x < -TREND_TOL_S else "ほぼ同じ"))


def truth(a):
    """正解を作る: 選んだ停車の列車だけを t0 から h 秒（HGRID）留めて走らせ直す（h=0 では t0 の状態がもとの走りと同じかと、
    次の駅の間隔も取る）。truth.jsonl に1本ずつ書く（止めても続きから）。"""
    from concurrent.futures import ProcessPoolExecutor
    stops = json.load(open(os.path.join(IN_DIR, "stops.json"), encoding="utf-8"))
    path = os.path.join(IN_DIR, "truth.jsonl")
    have = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            have.add((d["sid"], int(d["h"])))
    tasks = []
    for sid, s in list(stops.items())[:a.limit or None]:
        for h in HGRID:
            if (sid, h) not in have:
                tasks.append({"sid": sid, "h": h, "scen": s["scen"], "train": s["train"], "station": s["station"], "T0": s["T0"],
                              "capture": h == 0, "raw0": s["raw0"], "dw_el0": s["dw_el0"]})
    print(f"{time.strftime('%H:%M:%S')} 正解を作る: {len(tasks)} 本（並列 {a.workers}）", flush=True)
    t1 = time.time()
    with ProcessPoolExecutor(a.workers) as ex, open(path, "a", encoding="utf-8") as fh:
        for k, r in enumerate(ex.map(_force, tasks, chunksize=1), 1):
            fh.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
            fh.flush()
            if k % 40 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}（{time.time() - t1:.0f}秒）", flush=True)
    print(f"{time.strftime('%H:%M:%S')} 終わり", flush=True)


def load_truth(states):
    """truth.jsonl を状態ごとにまとめる（最良の秒・次の駅の間隔の変化）。"""
    grid = defaultdict(dict)
    for line in open(os.path.join(IN_DIR, "truth.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        grid[d["sid"]][str(int(d["h"]))] = d
    out = {}
    for st in states:
        tr = grid.get(st["state_id"], {})
        if "0" not in tr:
            continue
        nxt = tr["0"].get("next") or {}
        Js = {int(h): v["J"] for h, v in tr.items() if int(h) in HGRID}
        Ws = {int(h): v["W"] for h, v in tr.items() if int(h) in HGRID}
        # 後続がこの駅に着くのが、表の前提（後続はこれから標準運転曲線どおりに走り、駅では標準の停車か指令の目安だけ止まる）より
        # 何秒遅いか（正＝間隔は表より開く・負＝縮む）。今すぐ発車して走らせ直したときの実際の着から
        db = None
        sr = std_reach(st["ctx"]["follower"], st["station"])
        if nxt.get("f_arr_here") is not None and sr is not None:
            db = float(nxt["f_arr_here"]) - float(st["T"]) - sr
        out[st["state_id"]] = {"grid": tr, "same": bool(tr["0"].get("same")),
                               "h_best_J": min(Js, key=lambda h: (Js[h], h)), "h_best_W": min(Ws, key=lambda h: (Ws[h], h)),
                               "d_back": db, "back_trend": _label(db)}
    return out


def outcome_table(raw):
    """「あと h 秒留まる」ごとの見込み（1回目の A と同じ式。前後の列車はダイヤどおりに走ると仮定した一次の見込み）。"""
    hf, hb, dev = _f(raw, "headway_forward"), _f(raw, "headway_backward"), _f(raw, "headway_deviation")
    delay, b2e = _f(raw, "total_delay"), _f(raw, "backward_time_to_ego", 1e9)
    rows = []
    for h in TABLE_H:
        a, b = hf + h, max(0.0, hb - h)
        w = (a * a + b * b) / (2.0 * (a + b)) if (a + b) > 0 else 0.0
        rows.append({"h": h, "front": a, "back": b, "dev": dev + 2.0 * h, "delay": delay + h, "bwait": max(0.0, h - b2e), "w": w})
    return rows


# =============================================================================
# 2. LLM に聞く（run）
# =============================================================================
HEAD0 = ("あなたは鉄道の運転士・運転整理の専門家です。山形鉄道（羽前成田→白兎→蚕桑→鮎貝→四季の郷の5駅）を、複数の列車が続いて走っています。"
         "ある列車が駅に停車していて、今すぐ発車できる状態です。この列車が「あと何秒この駅に留まるのがよいか」を判断してください。"
         "数値の基準は与えないので、運用の方針と見込みの表から判断してください。")
HEAD1 = ("あなたは鉄道の運転士・運転整理の専門家です。山形鉄道（羽前成田→白兎→蚕桑→鮎貝→四季の郷の5駅）を、複数の列車が続いて走っています。"
         "ある列車が駅に停車していて、今すぐ発車できる状態です。この列車が「あと何秒この駅に留まるのがよいか」を判断してください。"
         "数値の基準は与えないので、運用の方針・見込みの表・前後の列車の走行状況から、前後の列車がこれからどう動くかも考えて総合的に判断してください。")


def _table(st):
    lines = ["# あと何秒留まるかごとの見込み（算出済み）",
             "前提: 先行・後続はこれからダイヤどおりの速さで走り、駅では標準の停車（30秒）か、指令が出ていればその目安の時間だけ止まると仮定した"
             "一次の見込み（停車が延びている列車は今すぐ発車すると仮定）。前後の列車の実際の動きがこの前提と違えば、実際の間隔は表と違ってくる。",
             "| あと留まる秒 | 発車時の先行との間隔 | 発車時の後続との間隔 | 前後の間隔の偏り | 発車時の自列車の遅れ | 後続が駅の手前で止まって待つ秒 | この駅の乗客の平均待ち時間 |",
             "|---|---|---|---|---|---|---|"]
    for r in st["table"]:
        lines.append(f"| {r['h']} | {r['front']:.0f} 秒 | {r['back']:.0f} 秒 | {r['dev']:+.0f} 秒 | {r['delay']:.0f} 秒 | {r['bwait']:.0f} 秒 | {r['w']:.0f} 秒 |")
    lines.append("（留まる1秒ごとに、先行との間隔は1秒広がり、後続との間隔は1秒縮むので、偏りは約2秒ずつ正の側へ動く。乗客の平均待ち時間は、"
                 "この駅で先行の発車から自列車の発車までに来た乗客と、自列車の発車から後続の発車までに来た乗客の平均で、前後2つの間隔 a・b から "
                 "(a²＋b²)÷(2(a＋b)) で求めた。表に無い秒数を選んでもよい）")
    return "\n".join(lines)


def _where(CFG, MS, d):
    if d["phase"] == "approach":
        return f"羽前成田の手前（入ってくる途中）を {d['v']:.0f} km/h で走行中" if not d["dw"] else "羽前成田の手前の駅に停車中"
    if d["dw"]:
        k = d.get("station")
        if k is None and d.get("ridx") is not None:
            k = int(d["ridx"]) - 1
        return f"{X1.station_name(CFG, k)}に停車中（停車してから {d['dw_el']:.0f} 秒）" if k is not None and k >= 0 else "停車中"
    if d.get("next_station") is not None:
        a, b = X1.station_name(CFG, d["next_station"] - 1), X1.station_name(CFG, d["next_station"])
        return f"{a}→{b}の間を {d['v']:.0f} km/h で走行中（{b}まで約 {d['dist_next_m']:.0f} m）"
    for k in range(len(CFG.STATION_INDICES) - 1):
        if station_km(MS, k) <= d["x"] < station_km(MS, k + 1):
            return (f"{X1.station_name(CFG, k)}→{X1.station_name(CFG, k + 1)}の間を {d['v']:.0f} km/h で走行中"
                    f"（{X1.station_name(CFG, k + 1)}まで約 {(station_km(MS, k + 1) - d['x']) * 1000.0:.0f} m）")
    return f"{d['v']:.0f} km/h で走行中"


def _reason_text(d):
    r = d.get("reason")
    if r == "dispatch":
        return f"指令（{d['dispatch_here']}）の対応で停車している。対応が終わるまで発車しない"
    if r == "dispatch_wait":
        return "指令を受けて、先の駅で止まっている列車の運転再開を待っている"
    if r == "extended":
        return "停車が延びている（理由は分からない。指令は出ていない）"
    if r == "timetable":
        return "ダイヤの発車時刻を待っている"
    if r == "standard":
        return "標準の停車中"
    if r == "blocked":
        return "前の列車が近く、今発車すると駅間で止まるので待っている"
    if r == "holding":
        return "標準の停車とダイヤの発車時刻を過ぎて留まっている（前後の間隔を調整していると思われる）"
    return ""


def _train_line(CFG, MS, role, d, st, margins):
    if d is None:
        return f"- {role}: いない"
    s = f"- {role}（列車{d['name']}）: " if d["kind"] == "life" else f"- {role}（ダイヤどおりに走る列車）: "
    s += _where(CFG, MS, d) + f"。遅れ {d['delay']:+.0f} 秒。"
    if d.get("agent"):
        if d["dw"]:
            k = int(d["station"])
            s += f"標準の停車は {CFG.std_dwell(k):.0f} 秒"
            if d.get("sched_dep_rem", 0.0) > 0.5:
                s += f"・ダイヤの発車時刻まであと {d['sched_dep_rem']:.0f} 秒"
            elif d.get("sched_dep_rem") is not None:
                s += f"・ダイヤの発車時刻を {max(0.0, -d['sched_dep_rem']):.0f} 秒過ぎている"
            s += "。" + _reason_text(d) + "。"
            if d.get("last_run_mode") and role.startswith("後続") and d.get("last_run_mode") == "delay_recovery":
                s += "この駅に着くまでは遅延回復運転（遅れを取り戻すため制限速度の近くまで出す運転）をしていた。"
        else:
            s += MODE_JA.get(d.get("mode"), str(d.get("mode"))) + "。"
    return s


def _trains_block(st, CFG, MS, margins):
    c = st["ctx"]
    lines = ["# 前後の列車の走行状況（今。CBTC と運行の記録から分かること）",
             _train_line(CFG, MS, "先行列車", c["leader"], st, margins),
             _train_line(CFG, MS, "後続列車", c["follower"], st, margins)]
    F = c["follower"]
    f_rec = F is not None and F.get("agent") and (F.get("mode") if not F["dw"] else F.get("last_run_mode")) == "delay_recovery"
    if f_rec and F["delay"] >= 5.0 and st.get("rec_before") is not None:
        lines.append(f"  後続がこの駅（{st['station_name']}）に着くまでに取り戻せる遅れは、区間の運転時分の余裕から最大で約 {st['rec_before']:.0f} 秒"
                     "（遅延回復運転を続けた場合。この駅より先の区間でも、下の表の余裕の分だけ取り戻せる）。")
    lines.append(_train_line(CFG, MS, "2本後ろの列車", c["follower2"], st, margins))
    ds = c.get("dispatches") or []
    if ds:
        for x in ds:
            lines.append(f"- 指令: 列車{x['train']}について「{x['text']}」")
    else:
        lines.append("- 指令: 出ていない")
    return "\n".join(lines)


def _route_block(margins):
    lines = ["# 区間の運転時分（参考）", "| 区間 | 標準の運転時分 | 遅延回復運転で走ったときの運転時分 | 1区間で取り戻せる秒 |", "|---|---|---|---|"]
    for m in margins:
        lines.append(f"| {m['from']}→{m['to']} | {m['std']:.0f} 秒 | 約 {m['rec_time']:.0f} 秒 | 約 {m['margin']:.0f} 秒 |")
    lines.append("（駅の停車は標準30秒で、停車では遅れを取り戻せない）")
    return "\n".join(lines)


KNOWLEDGE = """# 判断の観点（一般的な考え方）
- 前後の間隔は、今の値だけでなく、これからどう変わるかを見込んで判断する。見込みの表は、前後の列車がダイヤどおりの速さで走ると仮定している。
- 後続が遅延回復運転をしているときは、後続との間隔は走りながら縮んでいく（取り戻せる秒の分だけ）。表の「後続との間隔」は実際より大きめになる。
- 後続が駅で停車を延ばしているとき（理由が分からないもの・指令によるもの）は、後続との間隔はこれから開いていく。表の「後続との間隔」は実際より小さめになる。
- 先行が遅延回復運転をしているときは先行との間隔が開いていき、先行が停車を延ばしているときは縮んでいく。
- 留まる秒数は、これからの変化を見込んだうえで、前後の間隔がそろうくらいにする。留まるほど自列車と乗っている乗客が遅れるので、
  間隔が自然にそろうなら留まらない。"""


def _answer(st):
    raw = st["raw"]
    nx = st["next_station_name"]
    return f"""# 答え方
次の JSON だけを出力すること。
{{"back_gap_trend": "<後続がこの駅（{st['station_name']}）に着くのは、見込みの表の前提（後続はこれからダイヤどおりの速さで走り、駅では標準の停車か指令の目安の時間だけ止まる）と比べてどうなりそうか。実際の後続との間隔は表より「縮む」（後続が10秒以上早く着く）・「開く」（10秒以上遅く着く）・「ほぼ同じ」のどれか>",
 "hold_more_s": <あと何秒この駅に留まるのがよいか。0以上の整数。今すぐ発車するのがよければ 0>,
 "reward_hold": <今の1秒「待機」の評価 0.0〜1.0>,
 "reward_depart": <今の1秒「発車」の評価 0.0〜1.0>,
 "reason": "<判断の理由。日本語で2〜4文。何を重んじたか>"}}
評価の付け方: 今の1秒で正しい方の操作を 0.85〜0.9、誤った方を 0.0〜0.4 にする。どちらでもよい（差が小さい）なら両方 0.5 前後でよい。
hold_more_s が 0 より大きいなら待機を発車より高く、0 なら発車を待機より高くすること。"""


def build_prompt(st, cond, margins):
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    parts = [HEAD0 if cond == "P0" else HEAD1, X1.POLICY, X1._situation(st, CFG), _table(st)]
    if cond in ("P1", "P2"):
        parts += [_trains_block(st, CFG, MS, margins), _route_block(margins)]
    if cond == "P2":
        parts.append(KNOWLEDGE)
    parts.append(_answer(st))
    return "\n\n".join(parts)


TRENDS = ("開く", "縮む", "ほぼ同じ")


def _parse(text):
    t = text.strip().replace("```json", "").replace("```", "")
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        t = m.group(0)
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        d = json.loads(re.sub(r",(\s*[}\]])", r"\1", t))
    out = {}
    for k in ("back_gap_trend",):
        v = str(d.get(k, "")).strip().strip("「」")
        if v not in TRENDS:
            raise ValueError(f"{k} が {TRENDS} でない: {v}")
        out[k] = v
    h = int(round(float(d["hold_more_s"])))
    if h < 0:
        raise ValueError("hold_more_s が負")
    out["hold_more_s"] = h
    for k in ("reward_hold", "reward_depart"):
        v = float(d[k])
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"{k} が範囲外: {v}")
        out[k] = v
    out["reason"] = str(d.get("reason", ""))
    return out


def _status():
    try:
        return json.load(open(os.path.join(QUEUE_DIR, "status.json"), encoding="utf-8"))
    except Exception:
        return {}


def _daemon_pids():
    r = subprocess.run(["pgrep", "-f", "[l]lm_eval_queue.py"], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()]


def pause_queue():
    """LLM の順番待ちが評価中なら止める（llm_queue/stop・ジョブは順番待ちに残る）。止めたら True。"""
    pids = _daemon_pids()
    if not pids:
        print(f"{time.strftime('%H:%M:%S')} 順番待ちは動いていない", flush=True)
        return False
    st = _status()
    if st.get("線") == "yamagata":
        raise SystemExit("順番待ちが山形の評価中なので止めない（終わってからやり直す）")
    print(f"{time.strftime('%H:%M:%S')} 順番待ちを止める（{st.get('ジョブ', '')}）", flush=True)
    open(os.path.join(QUEUE_DIR, "stop"), "w").close()
    for _ in range(80):
        time.sleep(5)
        if not _daemon_pids():
            print(f"{time.strftime('%H:%M:%S')} 止まった（{_status().get('状態')}）", flush=True)
            return True
    raise SystemExit("順番待ちが7分たっても止まらない")


def resume_queue():
    if _daemon_pids():
        return
    py = os.path.join(ROOT, ".venv", "bin", "python")
    subprocess.Popen([py, "llm_eval_queue.py"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     stdin=subprocess.DEVNULL, start_new_session=True)
    time.sleep(10)
    print(f"{time.strftime('%H:%M:%S')} 順番待ちを動かし直した（pid {_daemon_pids()}）", flush=True)


def _load_done(path):
    done = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                d = json.loads(line)
                if not d.get("error"):
                    done[d["key"]] = d
            except Exception:
                pass
    return done


def run(a):
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import evaluate_csv_with_llm_ymulti as R
    os.makedirs(OUT_DIR, exist_ok=True)
    states = [json.loads(l) for l in open(os.path.join(IN_DIR, "states.jsonl"), encoding="utf-8")]
    margins = json.load(open(os.path.join(IN_DIR, "route_margin.json"), encoding="utf-8"))
    res_path = os.path.join(OUT_DIR, "results.jsonl")
    done = _load_done(res_path)
    jobs = [(cond, st["state_id"]) for st in states for cond in CONDS]
    jobs = [j for j in jobs if f"{j[0]}|{j[1]}" not in done]
    by_id = {st["state_id"]: st for st in states}
    if a.show:
        print(build_prompt(by_id[a.show.split("|")[1]], a.show.split("|")[0], margins))
        return 0
    if not jobs:
        print("残りなし", flush=True)
        if not a.no_analyze:
            analyze(argparse.Namespace(workers=a.analyze_workers))
        return 0
    paused = pause_queue() if not a.no_pause else False
    stop_file = os.path.join(OUT_DIR, "stop")
    try:
        print(f"{time.strftime('%H:%M:%S')} 始める: 残り {len(jobs)} 問（{'・'.join(CONDS)}。並列 {a.workers}・モデル {R.MODEL}）", flush=True)
        lock = threading.Lock()
        n_ok = [0]

        def one(job):
            cond, sid = job
            if os.path.exists(stop_file):
                return
            key = f"{cond}|{sid}"
            t0 = time.time()
            out = {"key": key, "cond": cond, "state_id": sid}
            last = ""
            for att in range(3):
                try:
                    out.update(_parse(R._call_once(build_prompt(by_id[sid], cond, margins))))
                    last = ""
                    break
                except Exception as e:
                    last = str(e)[:300]
                    time.sleep(3 * (att + 1))
            out["error"] = last
            out["sec"] = round(time.time() - t0, 1)
            with lock:
                with open(res_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
                n_ok[0] += 1
                print(f"  [{n_ok[0]:3d}/{len(jobs)}] {key} " + (f"誤り {last}" if last else
                      f"後ろ{out['back_gap_trend']}・あと{out['hold_more_s']}秒・待機{out['reward_hold']}・発車{out['reward_depart']}")
                      + f"（{out['sec']}秒）", flush=True)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, jobs))
    finally:
        if paused:
            resume_queue()
    left = [j for j in jobs if f"{j[0]}|{j[1]}" not in _load_done(res_path)]
    print(f"{time.strftime('%H:%M:%S')} 終わり（残り {len(left)} 問）", flush=True)
    if not left and not a.no_analyze:
        analyze(argparse.Namespace(workers=a.analyze_workers))
    return 0


# =============================================================================
# 3. まとめる（analyze）
# =============================================================================
KW = {"recovery": ("取り戻", "遅延回復", "回復運転"), "extend": ("延び", "延長", "長く停車", "停車が長", "指令"),
      "open_future": ("開いていく", "開く見込み", "広がる", "広がって", "開いてい", "開く"), "close_future": ("縮む", "縮ま", "縮んで", "近づ"),
      "passenger": ("乗客", "お客"), "delay": ("遅れ", "遅延")}
ORDER = ["ラッシュ・R", "ラッシュ・L", "ラッシュ・O", "ラッシュ・N", "日中・R", "日中・L", "日中・O", "日中・N"]


def _font():
    import matplotlib
    from matplotlib import font_manager
    p = os.path.join(matplotlib.get_cachedir(), "fonts_local", "meiryo.ttc")
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
        matplotlib.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
    matplotlib.rcParams["axes.unicode_minus"] = False


def _md(df, index=False):
    """pandas の表を Markdown の表に（tabulate が無いので自前）。"""
    import pandas as pd
    d = df.reset_index() if index else df
    cols = [str(c) if not isinstance(c, tuple) else "・".join(str(x) for x in c if str(x)) for c in d.columns]

    def fmt(v):
        if v is None or (isinstance(v, float) and v != v):
            return ""
        if isinstance(v, float):
            return f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else f"{v:.0f}"
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    return "\n".join(lines)


def analyze(a):
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    import numpy as np
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    states = [json.loads(l) for l in open(os.path.join(IN_DIR, "states.jsonl"), encoding="utf-8")]
    stops = json.load(open(os.path.join(IN_DIR, "stops.json"), encoding="utf-8"))
    TR = load_truth(states)
    states = [st for st in states if st["state_id"] in TR]
    res = _load_done(os.path.join(OUT_DIR, "results.jsonl"))
    os.makedirs(OUT_DIR, exist_ok=True)
    resim_path = os.path.join(OUT_DIR, "resim.jsonl")
    have = {}
    if os.path.exists(resim_path):
        for line in open(resim_path, encoding="utf-8"):
            d = json.loads(line)
            have[(d["sid"], int(d["h"]))] = d

    def table_best(st):
        return min(st["table"], key=lambda r: (r["w"], r["h"]))["h"]

    def hcap(h):
        return int(min(max(int(h), 0), HOLD_CAP_S))
    need = set()
    for st in states:
        sid = st["state_id"]
        hs = [st["rule"]["hold_run"], st["rule"]["hold_linear"], table_best(st)] + [res[f"{c}|{sid}"]["hold_more_s"] for c in CONDS if f"{c}|{sid}" in res]
        for h in hs:
            h = hcap(h)
            if str(h) not in TR[sid]["grid"] and (sid, h) not in have:
                need.add((sid, h))
    if need:
        print(f"{time.strftime('%H:%M:%S')} 走らせ直す {len(need)} 本", flush=True)
        tasks = [{"sid": sid, "h": h, "scen": stops[sid]["scen"], "train": stops[sid]["train"], "station": stops[sid]["station"],
                  "T0": stops[sid]["T0"]} for sid, h in sorted(need)]
        with ProcessPoolExecutor(a.workers) as ex, open(resim_path, "a", encoding="utf-8") as fh:
            for r in ex.map(_force, tasks, chunksize=1):
                have[(r["sid"], int(r["h"]))] = r
                fh.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")

    def outcome(st, h):
        h = hcap(h)
        g = TR[st["state_id"]]["grid"].get(str(h))
        return g if g is not None else have.get((st["state_id"], h))

    rows = []
    for st in states:
        sid = st["state_id"]
        tr = TR[sid]
        g = tr["grid"]
        gb = g[str(tr["h_best_J"])]
        rr = st["rule"]
        F = st["ctx"]["follower"] or {}
        row = {"状態": sid, "日中": st["day"], "種類": st["cls"], "駅": st["station_name"], "列車": st["train"], "ep": st["ep"],
               "乖離": st["dev"], "自の遅れ": _f(st["raw"], "total_delay"), "後続の遅れ": F.get("delay"),
               "後続": ("停車" if F.get("dw") else "走行") + f"・{F.get('reason') or F.get('mode')}",
               "取り戻せる見込み": st.get("rec_before"), "同じ": tr["same"],
               "最良の秒": tr["h_best_J"], "最良の秒_W": tr["h_best_W"], "規則の秒": rr["hold_run"], "規則の一次": rr["hold_linear"],
               "表の最良": table_best(st), "後ろの変化_正解": tr["back_trend"], "後ろの変化_秒": tr["d_back"],
               "J_最良": gb["J"], "W_最良": gb["W"], "遅れ_最良": gb["delay_sum"],
               "J_規則_元の走り": rr["J"], "W_規則_元の走り": rr["W"], "遅れ_規則_元の走り": rr["delay_sum"],
               "J_すぐ発車": g["0"]["J"], "W_すぐ発車": g["0"]["W"], "遅れ_すぐ発車": g["0"]["delay_sum"]}
        for h in HGRID:
            row[f"J_h{h}"] = g[str(h)]["J"] if str(h) in g else np.nan
            row[f"W_h{h}"] = g[str(h)]["W"] if str(h) in g else np.nan
            row[f"遅れ_h{h}"] = g[str(h)]["delay_sum"] if str(h) in g else np.nan
        for nm, h in (("規則", rr["hold_run"]), ("規則の一次", rr["hold_linear"]), ("表の最良", table_best(st))):
            o = outcome(st, h)
            row[f"J_{nm}"] = o["J"] if o else np.nan
            row[f"W_{nm}"] = o["W"] if o else np.nan
            row[f"遅れ_{nm}"] = o["delay_sum"] if o else np.nan
        for c in CONDS:
            r = res.get(f"{c}|{sid}")
            if not r:
                continue
            o = outcome(st, r["hold_more_s"])
            row.update({f"{c}_秒": r["hold_more_s"], f"{c}_待機": r["reward_hold"], f"{c}_発車": r["reward_depart"],
                        f"{c}_後ろ": r["back_gap_trend"], f"{c}_理由": r["reason"],
                        f"J_{c}": o["J"] if o else np.nan, f"W_{c}": o["W"] if o else np.nan, f"遅れ_{c}": o["delay_sum"] if o else np.nan})
            for kw, words in KW.items():
                row[f"{c}_kw_{kw}"] = any(w in r["reason"] for w in words)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["区分"] = df.apply(lambda r: ("日中" if r["日中"] else "ラッシュ") + "・" + r["種類"], axis=1)
    disp_here = {st["state_id"]: bool((st["ctx"]["follower"] or {}).get("dw") and (st["ctx"]["follower"] or {}).get("reason") == "dispatch")
                 for st in states}
    df["後続の様子"] = df.apply(lambda r: {"R": "遅延回復で走行中", "O": "ふつう", "N": "ふつう"}.get(r["種類"])
                            or ("指令で停車中" if disp_here[r["状態"]] else "停車を延ばしている（指令なし）"), axis=1)
    df.to_csv(os.path.join(OUT_DIR, "まとめ_状態ごと.csv"), index=False, encoding="utf-8-sig")
    rep = report(df)
    open(os.path.join(OUT_DIR, "まとめ.md"), "w", encoding="utf-8").write(rep)
    print(rep, flush=True)
    figures(df)
    return 0


def report(df):
    import numpy as np
    import pandas as pd
    L = [f"# 停車時間の判断を LLM に任せる試し その2（{time.strftime('%Y-%m-%d %H:%M')}）\n"]
    L.append(f"状態 {len(df)}（t0 の状態が走らせ直しでも同じ: {int(df['同じ'].sum())}）。答えがそろった状態: " +
             "・".join(f"{c} {int(df[f'{c}_秒'].notna().sum()) if f'{c}_秒' in df else 0}" for c in CONDS) + "\n")
    order = [k for k in ORDER if k in set(df["区分"])]
    grp = df.groupby("区分")
    cs = [c for c in CONDS if f"{c}_秒" in df]
    # 1. 状況を読めたか
    L.append("## 1. 後続との間隔が、見込みの表の前提（後続はダイヤどおりに走る）より 縮む・開く・ほぼ同じ のどれになるかを当てられたか"
             "（正解との一致の割合。正解は今すぐ発車して走らせ直したときの後続の実際の着から。「ほぼ同じ」は差10秒以内）\n")
    tab = []
    for k in order + ["全体"]:
        d = df if k == "全体" else grp.get_group(k)
        m = d["後ろの変化_正解"].notna()
        row = {"区分": k, "数": int(m.sum()), "正解の内訳": " ".join(f"{t}{int((d.loc[m, '後ろの変化_正解'] == t).sum())}" for t in TRENDS),
               "変化の平均（秒）": round(float(d.loc[m, "後ろの変化_秒"].mean()), 1) if m.any() else np.nan}
        for c in cs:
            mm = m & d[f"{c}_後ろ"].notna()
            row[c] = f"{(d.loc[mm, f'{c}_後ろ'] == d.loc[mm, '後ろの変化_正解']).mean():.0%}" if mm.any() else ""
        row["いつも「ほぼ同じ」"] = f"{(d.loc[m, '後ろの変化_正解'] == 'ほぼ同じ').mean():.0%}" if m.any() else ""
        tab.append(row)
    L.append(_md(pd.DataFrame(tab)) + "\n")
    L.append("後続の様子ごと（ラッシュ・日中をまとめた）。「指令で停車中」は、表の前提に後続が公開している指令の停車の見積もりが入っており、"
             "LLM にはその秒数も実際の長さも示していない（指令の時間は伏せてある）ので、当てられなくて当然の問い。\n")
    tab = []
    for k in ("遅延回復で走行中", "停車を延ばしている（指令なし）", "指令で停車中", "ふつう"):
        d = df[df["後続の様子"] == k]
        m = d["後ろの変化_正解"].notna()
        row = {"後続の様子": k, "数": int(m.sum()), "正解の内訳": " ".join(f"{t}{int((d.loc[m, '後ろの変化_正解'] == t).sum())}" for t in TRENDS)}
        for c in cs:
            mm = m & d[f"{c}_後ろ"].notna()
            row[c] = f"{int((d.loc[mm, f'{c}_後ろ'] == d.loc[mm, '後ろの変化_正解']).sum())}/{int(mm.sum())}"
        row["いつも「ほぼ同じ」"] = f"{int((d.loc[m, '後ろの変化_正解'] == 'ほぼ同じ').sum())}/{int(m.sum())}"
        tab.append(row)
    L.append(_md(pd.DataFrame(tab)) + "\n")
    L.append("正解と答えの組（指令で停車中を除く。行＝正解・列＝答え）:\n")
    dd = df[(df["後続の様子"] != "指令で停車中") & df["後ろの変化_正解"].notna()]
    for c in cs:
        ct = pd.crosstab(dd["後ろの変化_正解"], dd[f"{c}_後ろ"]).reindex(index=list(TRENDS), columns=list(TRENDS), fill_value=0)
        ct.index.name = f"{c}：正解＼答え"
        L.append(_md(ct, index=True) + "\n")
    # 2. 留まる秒
    L.append("## 2. 留まる秒（平均。かっこは中央値）\n")
    cols = ["最良の秒", "規則の秒", "規則の一次", "表の最良"] + [f"{c}_秒" for c in cs]
    tab = []
    for k in order + ["全体"]:
        d = df if k == "全体" else grp.get_group(k)
        row = {"区分": k, "数": len(d)}
        for col in cols:
            row[col.replace("_秒", "")] = f"{d[col].mean():.0f}（{d[col].median():.0f}）"
        tab.append(row)
    L.append(_md(pd.DataFrame(tab)) + "\n")
    # 3. 結果
    L.append("## 3. その秒数で留めて走らせ直した結果（最良との差の平均。小さいほど良い）\n")
    L.append("J＝乗客1人あたりの所要時間（駅での待ち＋乗車時間）［秒］・W＝乗客の平均待ち時間（駅での待ちだけ）［秒］・遅れ＝5本の終着の遅れの合計［秒］。"
             "最良は J が最も小さい留める秒（0〜180秒の7通り）。\n")
    m0 = df["規則の秒"] == 0
    if m0.any():
        x = (df.loc[m0, "J_規則_元の走り"] - df.loc[m0, "J_h0"]).abs()
        y = (df.loc[m0, "W_規則_元の走り"] - df.loc[m0, "W_h0"]).abs()
        L.append(f"揺れの大きさ: 規則が留まらなかった {int(m0.sum())} 状態で、元の走りと「すぐ発車」の走らせ直し（同じ発車の時刻）の差は "
                 f"J で中央値 {x.median():.2f}秒・最大 {x.max():.2f}秒、W で中央値 {y.median():.2f}秒・最大 {y.max():.2f}秒"
                 "（近い状態の見積もりの使い回しの違いで、ほかの列車の規則の判断が少し変わるため）。1秒前後の J の差は揺れの範囲。"
                 "「規則」も規則が留まった秒で走らせ直した値で比べる。\n")
    names = ["規則", "すぐ発車", "規則の一次", "表の最良"] + cs
    for met in ("J", "W", "遅れ"):
        tab = []
        for k in order + ["全体"]:
            d = df if k == "全体" else grp.get_group(k)
            row = {"区分": k, "数": len(d)}
            for nm in names:
                row[nm] = round(float((d[f"{met}_{nm}"] - d[f"{met}_最良"]).mean()), 2 if met != "遅れ" else 1)
            tab.append(row)
        L.append(f"{met}（最良との差）:\n\n" + _md(pd.DataFrame(tab)) + "\n")
    # 規則・表の最良より良かった／悪かった状態の数
    tab = []
    for k in order + ["全体"]:
        d = df if k == "全体" else grp.get_group(k)
        row = {"区分": k, "数": len(d)}
        for c in cs:
            x = d[f"J_{c}"] - d["J_規則"]
            row[f"{c} と規則"] = f"良{int((x < -0.05).sum())}・同{int((x.abs() <= 0.05).sum())}・悪{int((x > 0.05).sum())}"
        for c in cs:
            x = d[f"J_{c}"] - d["J_表の最良"]
            row[f"{c} と表の最良"] = f"良{int((x < -0.05).sum())}・同{int((x.abs() <= 0.05).sum())}・悪{int((x > 0.05).sum())}"
        tab.append(row)
    L.append("J で比べた良し悪しの数（差0.05秒以内は同じ）:\n\n" + _md(pd.DataFrame(tab)) + "\n")
    # 4. 向き
    L.append("## 4. 表どおり（表の最良）から、最良の向きへ動かしたか\n")
    L.append("最良の秒が表の最良より15秒以上短い（表より留まらない方が良い）・長い（表より長く留まる方が良い）・同じくらいの状態で、"
             "LLM の秒が表の最良からどちらへ動いたか（短く・同じ〔±15秒未満〕・長く）。\n")
    tab = []
    for k in order + ["全体"]:
        d = df if k == "全体" else grp.get_group(k)
        for lab, m in (("最良が表より短い", d["最良の秒"] <= d["表の最良"] - 15), ("最良が表より長い", d["最良の秒"] >= d["表の最良"] + 15),
                       ("同じくらい", (d["最良の秒"] - d["表の最良"]).abs() < 15)):
            if not m.any():
                continue
            row = {"区分": k, "最良と表": lab, "数": int(m.sum())}
            for c in cs:
                x = d.loc[m, f"{c}_秒"] - d.loc[m, "表の最良"]
                row[c] = f"短く{int((x <= -15).sum())}・同じ{int((x.abs() < 15).sum())}・長く{int((x >= 15).sum())}"
            tab.append(row)
    L.append(_md(pd.DataFrame(tab)) + "\n")
    # 5. 理由
    L.append("## 5. 理由で触れたこと（その言葉を含む答えの割合）\n")
    L.append("回復＝取り戻・遅延回復　延び＝延び・長く停車・指令　開く＝開く・広がる　縮む＝縮む・近づく　乗客＝乗客・お客\n")
    tab = []
    for k in order + ["全体"]:
        d = df if k == "全体" else grp.get_group(k)
        row = {"区分": k}
        for c in cs:
            row[c] = (f"回復{d[f'{c}_kw_recovery'].mean():.0%}・延び{d[f'{c}_kw_extend'].mean():.0%}・"
                      f"開く{d[f'{c}_kw_open_future'].mean():.0%}・縮む{d[f'{c}_kw_close_future'].mean():.0%}・乗客{d[f'{c}_kw_passenger'].mean():.0%}")
        tab.append(row)
    L.append(_md(pd.DataFrame(tab)) + "\n")
    return "\n".join(L)


def _style(ax):
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def figures(df):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _font()
    order = [k for k in ORDER if k in set(df["区分"])]
    lab = {k: k.replace("・R", "\n後続が遅延回復中").replace("・L", "\n後続が停車を延ばす").replace("・O", "\n後ろが開いている").replace("・N", "\nそのほか")
           for k in order}
    colors = {"最良": "#2a2a2a", "規則": "#8c8c8c", "すぐ発車": "#cfcfcf", "P0": "#4e79a7", "P1": "#f28e2b", "P2": "#59a14f"}
    cs = [c for c in CONDS if f"{c}_秒" in df]
    g = df.groupby("区分")
    x = np.arange(len(order))
    xt = [lab[k] + f"\n（{len(g.get_group(k))}状態）" for k in order]
    # 図1: 留まる秒
    series = [("最良の秒", "最良", "最良（走らせ直し）"), ("規則の秒", "規則", "規則どおり（v30）")] + [(f"{c}_秒", c, f"LLM {c}") for c in cs]
    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=150)
    w = 0.8 / len(series)
    for j, (col, key, nm) in enumerate(series):
        v = [g.get_group(k)[col].mean() for k in order]
        ax.bar(x + (j - (len(series) - 1) / 2) * w, v, w * 0.9, label=nm, color=colors[key])
    ax.set_xticks(x)
    ax.set_xticklabels(xt, fontsize=9)
    ax.set_ylabel("あと留まる秒（平均）")
    ax.set_title("留まる秒: 最良（その列車だけ留めて走らせ直し、乗客1人あたりの所要時間が最小の秒）と、規則どおり・LLM（P0〜P2）")
    ax.legend(frameon=False, ncol=len(series), loc="upper left", fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "図1_留まる秒.png"))
    plt.close(fig)
    # 図2: J の最良との差
    names = [("規則", "規則どおり（v30）"), ("すぐ発車", "すぐ発車")] + [(c, f"LLM {c}") for c in cs]
    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=150)
    w = 0.8 / len(names)
    for j, (nm, lb) in enumerate(names):
        v = [(g.get_group(k)[f"J_{nm}"] - g.get_group(k)["J_最良"]).mean() for k in order]
        ax.bar(x + (j - (len(names) - 1) / 2) * w, v, w * 0.9, label=lb, color=colors[nm])
    ax.set_xticks(x)
    ax.set_xticklabels(xt, fontsize=9)
    ax.set_ylabel("乗客1人あたりの所要時間の、最良との差［秒］")
    ax.set_title("その秒数で留めて走らせ直した結果（0 が最良。小さいほど良い）")
    ax.legend(frameon=False, ncol=len(names), loc="upper left", fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "図2_所要時間の最良との差.png"))
    plt.close(fig)
    # 図3: 後続との間隔の変化を読めたか
    fig, ax = plt.subplots(figsize=(12.5, 4.8), dpi=150)
    w = 0.8 / (len(cs) + 1)
    base = []
    for k in order:
        d = g.get_group(k)
        m = d["後ろの変化_正解"].notna()
        base.append(100.0 * (d.loc[m, "後ろの変化_正解"] == "ほぼ同じ").mean() if m.any() else np.nan)
    ax.bar(x + (0 - len(cs) / 2) * w, base, w * 0.9, label="いつも「ほぼ同じ」と答えた場合", color="#cfcfcf")
    for j, c in enumerate(cs, 1):
        v = []
        for k in order:
            d = g.get_group(k)
            m = d["後ろの変化_正解"].notna() & d[f"{c}_後ろ"].notna()
            v.append(100.0 * (d.loc[m, f"{c}_後ろ"] == d.loc[m, "後ろの変化_正解"]).mean() if m.any() else np.nan)
        ax.bar(x + (j - len(cs) / 2) * w, v, w * 0.9, label=f"LLM {c}", color=colors[c])
    ax.set_xticks(x)
    ax.set_xticklabels(xt, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("正解と一致した割合［%］")
    ax.set_title("後続との間隔が見込みの表の前提（後続はダイヤどおりに走る）より 縮む・開く・ほぼ同じ のどれになるかを当てた割合")
    ax.legend(frameon=False, fontsize=8, ncol=len(cs) + 1, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "図3_後続との間隔の変化を読めたか.png"))
    plt.close(fig)
    # 図4: 最良の秒と選んだ秒（状態ごと）
    panels = [("規則の秒", "規則どおり（v30）"), ("表の最良", "表どおり（この駅の待ち時間が最小）")] + [(f"{c}_秒", f"LLM {c}") for c in cs]
    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.0), dpi=150, sharex=True, sharey=True)
    mk = {"R": ("o", "#e15759"), "L": ("s", "#4e79a7"), "O": ("^", "#59a14f"), "N": ("D", "#9c9c9c")}
    for ax, (col, ttl) in zip(axs, panels):
        for cls in CLASSES:
            d = df[df["種類"] == cls]
            m, colr = mk[cls]
            ax.scatter(d["最良の秒"], d[col].clip(upper=200), marker=m, s=24, facecolors="none", edgecolors=colr, linewidths=1.0,
                       label=CLASS_JA[cls])
        ax.plot([0, 200], [0, 200], color="#bbb", lw=1, zorder=0)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("最良の秒（走らせ直し）", fontsize=8)
        ax.grid(color="#eee")
    axs[0].set_ylabel("選んだ秒（200秒で頭打ち）")
    axs[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "図4_最良の秒と選んだ秒.png"))
    plt.close(fig)
    # 図5: 留める秒ごとの J・W（すぐ発車との差の平均。正解の曲線）
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 7.2), dpi=150, sharex=True)
    for j, day in enumerate((False, True)):
        for i, (met, ylab) in enumerate((("J", "乗客1人あたりの所要時間"), ("W", "乗客の平均待ち時間"))):
            ax = axs[i][j]
            for cls in CLASSES:
                d = df[(df["日中"] == day) & (df["種類"] == cls)]
                if d.empty:
                    continue
                ys = []
                for h in HGRID:
                    col = f"{met}_h{h}"
                    ys.append(float((d[col] - d[f"{met}_h0"]).mean()) if col in d else np.nan)
                m, colr = mk[cls]
                ax.plot(HGRID, ys, marker=m, ms=5, lw=2, color=colr, label=f"{CLASS_JA[cls]}（{len(d)}）")
            ax.axhline(0, color="#999", lw=1, zorder=0)
            ax.set_title(("日中" if day else "ラッシュ") + f"・{ylab}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"すぐ発車との差［秒］（平均）", fontsize=9)
            if i == 1:
                ax.set_xlabel("その列車をあと留める秒", fontsize=9)
            ax.set_xticks(HGRID)
            ax.legend(frameon=False, fontsize=8, loc="best")
            _style(ax)
    fig.suptitle("留める秒ごとの結果（その列車だけ留めて走らせ直し・ほかは規則どおり。負＝すぐ発車より良い）", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "図5_留める秒ごとの所要時間と待ち時間.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--workers", type=int, default=16)
    m.add_argument("--rush", type=int, default=12, help="ランダムのラッシュのエピソードの数")
    m.add_argument("--day", type=int, default=8, help="ランダムの日中のエピソードの数")
    m.add_argument("--seed", type=int, default=20261205)
    m.add_argument("--quick", action="store_true", help="試し（シナリオを間引く）")
    m.add_argument("--reuse", action="store_true", help="集めた候補（candidates.pkl）を使い回して選び直すだけ")
    t = sub.add_parser("truth")
    t.add_argument("--workers", type=int, default=16)
    t.add_argument("--limit", type=int, default=0, help="試し（先頭の状態だけ）")
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--no-pause", action="store_true", help="LLM の順番待ちを止めない")
    r.add_argument("--no-analyze", action="store_true")
    r.add_argument("--analyze-workers", type=int, default=16)
    r.add_argument("--show", default="", help="プロンプトを表示するだけ（例 P1|S03）")
    z = sub.add_parser("analyze")
    z.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if a.cmd == "make":
        return make(a)
    if a.cmd == "truth":
        return truth(a)
    if a.cmd == "run":
        return run(a)
    return analyze(a)


if __name__ == "__main__":
    sys.exit(main())
