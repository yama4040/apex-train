"""v20 の規則の下書き（利用者の5点への案）を試算用に差し替え、規則どおりの走り（ルール貪欲）で比べる（2026-11-05・試算・本体は変えない）。

変種
  v19   今の規則
  A     駅間停車の見込みを「所定（30秒・遅れていれば45秒）＋観測した延び」で見る（最大60秒の備えをやめる）。
        延びを観測すると見込みが「抑えられる」に変わり、帯に入って今の観測の規則（惰行）が当たる
  B     信号（CBTC）が先行で下がっているとき: 信号の速度−1km/h 超（制動中は−3km/h 超）は制動0.9・惰行0.3・力行0.0、
        −3〜−1km/h は惰行0.9・制動0.6・力行0.05、信号が今の速度＋10km/h 未満は力行0.2・惰行0.9・制動0.3（力行し直さない）
  AB    A と B

使い方（作業フォルダで）:
  CUDA_VISIBLE_DEVICES="" uv run python <このファイル> --variants v19 A B AB --out <csv>
"""
import os
import sys
import io
import time
import argparse
import contextlib
from multiprocessing import Pool

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = "/home/haru1/apex-train"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import pandas as pd

import config_ymulti as CFG
import rule_reward_ymulti as RR
import stop_forecast_ymulti as SF
import check_reward_sanity_ymulti as CS
import headway_measure_ymulti as HM
from environment_ymulti import EnvironmentYMulti

C, P, B = CS.C, CS.P, CS.B
NAME = {C: "惰行", P: "力行", B: "制動"}

_ORIG_FIELDS = SF.fields_from_raw
_ORIG_EVAL = RR.evaluate


# ------------------------------------------------------------------ 案A: 所定＋観測した延びの見込み
def fields_nominal(raw):
    out = {k: None for k in SF.FC_KEYS}
    view = SF.raw_view(raw)
    if view is None:
        return out
    nom = SF.forecast(view, "所定")
    out.update({"fc_dep_nom": nom["発車まで"], "fc_dep_max": nom["発車まで"], "fc_stop_nom": nom["停車秒"],
                "fc_stop_max": nom["停車秒"], "fc_held_nom": nom["抑え秒"], "fc_held_max": nom["抑え秒"], "fc_arr_std": nom["着"]})
    cap = SF.stop_free_cap(view, "所定") if SF.risk(nom) else None
    out["fc_cap_max"] = cap
    if cap is not None:
        out["fc_arr_cap_max"] = SF.forecast(view, "所定", cap=cap)["着"]
    out["fc_coast_ok_max"] = 1.0 if SF.coast_enough(view, "所定", cap) else 0.0
    out["fc_coast_reach_limit"] = 1.0 if SF.coast_reaches_limit(view) else 0.0
    return out


# ------------------------------------------------------------------ 案A′: 備えが安いとき（上限で走っても着が INS_COST_S 秒以内の遅れ）だけ最大60秒で備える
INS_COST_S = 5.0


def fields_hybrid(raw):
    view = SF.raw_view(raw)
    if view is None:
        return {k: None for k in SF.FC_KEYS}
    mx = SF.forecast(view, "最大")
    if SF.risk(mx):
        cap = SF.stop_free_cap(view, "最大")
        if cap is not None and cap > CFG.FC_UNAVOIDABLE_CAP_KMH:
            nom = SF.forecast(view, "所定")
            if SF.forecast(view, "最大", cap=cap)["着"] - nom["着"] <= INS_COST_S:
                return _ORIG_FIELDS(raw)          # 備えが安い → 今までどおり最大60秒で備える
    return fields_nominal(raw)


# ------------------------------------------------------------------ 案B: 信号に従う・力行し直さない
SIG_FOLLOW_KMH = 1.0       # 信号の速度−これより速ければ信号に従って制動
SIG_NEAR_KMH = 3.0         # 信号の速度−これより速ければ惰行で離れる（制動中ならこの幅まで制動を続ける）
SIG_REPOWER_KMH = 10.0     # 信号が今の速度＋これ未満のあいだは力行し直さない
SIG_MIN_SPEED = 10.0       # これより遅いときは這う・再加速の規則に任せる


def signal_case(raw):
    f = RR._f
    if f(raw, "is_dwelling") >= 0.5:
        return None
    speed, signal, limit = f(raw, "current_speed"), f(raw, "signal_speed"), f(raw, "speed_limit")
    if signal <= 0.0 or limit <= 0.0 or signal >= limit - 1.0:
        return None                                   # 先行による信号の低下が無い
    if RR._s(raw, "phase").startswith("駅停車完了"):
        return None
    if RR.waiting_at_limit(raw) or RR.restart_after_clear(raw):
        return None
    if f(raw, "delta_stop_eff", 1e9) <= 15.0:
        return None                                   # 止まるための制動は今の規則
    if speed > signal + 2.0 or speed < SIG_MIN_SPEED:
        return None
    gap = signal - speed
    braking = RR._s(raw, "current_notch").startswith("ブレ")
    if gap < SIG_FOLLOW_KMH or (braking and gap < SIG_NEAR_KMH):
        return "信号に従って減速", {"力行": 0.0, "惰行": 0.3, "制動": 0.9}
    if gap < SIG_NEAR_KMH:
        return "信号の手前（惰行で離れる）", {"力行": 0.05, "惰行": 0.9, "制動": 0.6}
    if gap < SIG_REPOWER_KMH:
        return "信号がまだ近い（力行し直さない）", {"力行": 0.2, "惰行": 0.9, "制動": 0.3}
    return None


def eval_b(raw, mode=None):
    s = signal_case(raw)
    if s is not None:
        n = RR._s(raw, "current_notch")[:2]
        return s[1].get({"力行": "力行", "惰行": "惰行", "ブレ": "制動"}.get(n, "制動"), s[1]["制動"])
    return _ORIG_EVAL(raw, mode)


# ------------------------------------------------------------------ 案C: 後続がいるときは到着間隔がそろう着時刻より早く着かない
BAL_MIN_TARGET_S = 5.0      # 目標の遅れがこれ以上のときだけ（v19 の NORMAL_LATE_TARGET_MIN_S と同じ）
BAL_SLACK_S = 3.0           # 今惰行しても目標の着時刻から この秒数以上は遅れない → 惰行で目標に近づける
HYST = [0.0]                # 惰行を続けているあいだに広げる秒（変種 "h" で3秒）


def balance_case(raw):
    import reward_features_ymulti as rf
    f = RR._f
    if f(raw, "is_dwelling") >= 0.5:
        return None
    if rf.extract_backward_info(RR._s(raw, "backward_info"))[0] < 0.5:
        return None
    if RR._s(raw, "phase").startswith("駅停車完了") or f(raw, "delta_stop_eff", 1e9) <= 15.0:
        return None
    if RR.waiting_at_limit(raw) or RR.restart_after_clear(raw):
        return None
    mode = raw.get("mode") or rf.decide_mode(raw)
    if mode not in ("normal", "spacing"):
        return None
    tgt = rf.recovery_target_delay(raw)
    if tgt < BAL_MIN_TARGET_S:
        return None
    pcd = RR.projected_coast_delay(raw)
    slack = BAL_SLACK_S
    if HYST[0] and RR._s(raw, "current_notch").startswith("惰行") and f(raw, "holding_time") > 1.0 + 1e-6:
        slack = BAL_SLACK_S + HYST[0]               # 惰行を続けているあいだは境目を広げる（行ったり来たりしない）
    if not (pcd < 1e8) or pcd > tgt + slack:
        return None
    return (f"後続がいて、今惰行しても到着間隔がそろう着時刻（定刻＋{tgt:.0f}秒）に着ける（それより早く着かない）",
            {"力行": 0.3, "惰行": 0.9, "制動": 0.2})


def eval_c(raw, mode=None, base=None):
    s = balance_case(raw)
    if s is not None:
        n = RR._s(raw, "current_notch")[:2]
        return s[1].get({"力行": "力行", "惰行": "惰行", "ブレ": "制動"}.get(n, "制動"), s[1]["制動"])
    return (base or _ORIG_EVAL)(raw, mode)


def apply_variant(v):
    HYST[0] = 3.0 if "h" in v else 0.0
    SF.fields_from_raw = fields_hybrid if "H" in v else (fields_nominal if "A" in v else _ORIG_FIELDS)
    if "B" in v and "C" in v:
        RR.evaluate = lambda raw, mode=None: eval_c(raw, mode, base=eval_b)
    elif "C" in v:
        RR.evaluate = eval_c
    elif "B" in v:
        RR.evaluate = eval_b
    else:
        RR.evaluate = _ORIG_EVAL


# ------------------------------------------------------------------ シナリオ
def scenario_list():
    with contextlib.redirect_stdout(io.StringIO()):
        import slowfwd_experiment_ymulti as SX
        import apex_ymulti as AX
    out = [(n, kind, kw) for n, kind, kw in SX.scenarios()]
    for ci in (32, 34, 36):
        tc = AX.TEST_CASES[ci]
        out.append((tc["desc"], "先行65＋後続（テスト）", dict(tc["kw"])))
    return out


def run_one(args):
    name, kind, kw, variant = args
    apply_variant(variant)
    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)
    env.reset(**kw)
    tr = HM.Tracker(env, kw)
    st = {"braking": False}
    steps, mid_stop, held, forced, power_s, sw, short = 0, 0.0, 0.0, 0, 0.0, 0, 0
    prev, run_len = None, 0
    seq = []                      # 走行中のノッチの並び（相の列）
    t0 = time.time()
    while steps < 20000:
        dw = env.is_dwelling
        if not dw:
            cb = env._cbtc_forbid()
            if cb[0] and cb[1]:
                forced += 1
        a = CS.rule_greedy(env, st)
        if dw:
            st["braking"] = False
        else:
            a = CS.apply_forbid(env, st, a)
        dt = CFG.DWELL_TIME_STEP if dw else env.time_step
        _, _, done = env.step(a)
        tr.record(env)
        steps += 1
        raw = env.last_raw_state or {}
        if not dw:
            if a == P:
                power_s += dt
            if prev is not None and a != prev:
                sw += 1
                if run_len < 5:
                    short += 1
                seq.append((prev, run_len))
                run_len = 0
            run_len += 1
            prev = a
            if not env.is_dwelling and not done and env.speed < 0.5:
                mid_stop += dt
            sig, lim, v = float(raw.get("signal_speed") or 0), float(raw.get("speed_limit") or 0), env.speed
            if 0 < sig < lim - 1.0 and v > sig - 2.0 and v > 0.5:
                held += dt
        else:
            if prev is not None:
                seq.append((prev, run_len))
            prev, run_len = None, 0
        if done:
            break
    if prev is not None:
        seq.append((prev, run_len))
    # 制動のあと10秒以内に力行し直した回数（駅の停止は除く: 制動のあとに走行が続いたものだけ）
    reaccel = sum(1 for i in range(len(seq) - 1) if seq[i][0] == B and seq[i + 1][0] == P)
    reaccel += sum(1 for i in range(len(seq) - 2) if seq[i][0] == B and seq[i + 1][0] == C and seq[i + 1][1] <= 10 and seq[i + 2][0] == P)
    tr.continue_after_arrival(env)
    ev = tr.ev["ego"]
    a1, a2 = ev.get(1, {}).get("arr"), ev.get(2, {}).get("arr")
    iv = {(r["駅"], r["種別"]): r for r in tr.intervals()}
    out = {"name": name, "kind": kind, "variant": variant, "goal": bool(env.goal_reached),
           "白兎着遅れ": (a1 - 180.0) if a1 is not None else np.nan, "蚕桑着遅れ": (a2 - 340.0) if a2 is not None else np.nan,
           "駅間停車s": mid_stop, "信号に抑えられたs": held, "CBTC強制制動": forced, "制動後の再力行": reaccel,
           "力行s": power_s, "切替": sw, "5秒未満の相": short, "sec": time.time() - t0}
    r = iv.get(("蚕桑", "到着"), {})
    out["蚕桑_先行→自"], out["蚕桑_自→後続"] = r.get("先行→自列車[s]"), r.get("自列車→後続[s]")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["v19", "A", "B", "AB"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scs = scenario_list()
    if a.limit:
        scs = scs[:a.limit]
    jobs = [(n, k, kw, v) for v in a.variants for (n, k, kw) in scs]
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(run_one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, encoding="utf-8-sig")
    g = df.groupby("variant").agg(到達=("goal", "mean"), 蚕桑遅れ=("蚕桑着遅れ", "mean"), 駅間停車s=("駅間停車s", "sum"),
                                  抑えs=("信号に抑えられたs", "sum"), 強制制動=("CBTC強制制動", "sum"), 再力行=("制動後の再力行", "mean"),
                                  力行s=("力行s", "mean"), 切替=("切替", "mean"), 短い相=("5秒未満の相", "mean"))
    print(g.round(2).to_string())
    print(f"所要 {time.time() - t0:.0f}秒")


if __name__ == "__main__":
    main()
