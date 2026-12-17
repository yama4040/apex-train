"""v22 の案（2026-11-13 利用者の提案）を試算用に差し替え、規則どおりの走り（ルール貪欲）で今の規則（v20）と比べる（試算・本体は変えない）。

利用者の提案（2026-11-13）
  区間0（ルールは全体共通）: 先行に追いつきそうなら 40〜30km/h で惰行（今どおり）。30km/h 程度まで落ちたら、
    先行が未出発 → 上限 40km/h 程度まで再力行。今の速度でも駅間で止まる見込み（クリア時間・観測した遅延）なら再力行せず惰行のまま。
                   先行が出発した時点で、駅までの残り距離で再力行か惰行で駅に入るかを決める。
    先行が出発済み → その時点で加速して駅に入る（残り距離によっては惰行のまま）。
  区間1: 駅を出る時点で遅延回復モードなのが問題。先行が次駅に着いていないなら駅間停車防止モードが適切。重複するモードは LLM が判断。

変種（組み合わせは文字を並べる）
  v20  今の規則（帯 50〜30km/h・見込みは自列車が v_std で走るとして計算）
  R    帯の上端 50 → 40km/h。見込みで「信号に抑えられない速度の上限」が帯の下端（30km/h）より低い＝今の速度でも抑えられるなら、
       再力行せず惰行で停止限界へ近づく（今の「どの速度でも抑えられる」の規則〔惰行0.9・止まってしまうなら20km/h 程度まで力行〕を、
       上限 5.5km/h 以下から 30km/h 未満に広げる）。先行の発車後は今の v13 の規則（先行が次駅から500m 以内で自列車が遅ければ、
       力行してから5秒惰行しても駅の制動パターンに当たらない速度〔40〜50km/h まで〕に加速・それより速ければ惰行で駅へ）のまま
  M    自列車が遅れていて遅延回復が要るとき、見込みを「遅延回復の速度（天井−4km/h）で走る」として計算する
       （駅を出る時点で、取り戻そうとすると先行に追いつく見込みなら駅間停車防止モード・帯になる）
  N    M と同じだが、遅延回復の速度を「目標の着時刻に着くのに必要な速度」（遅延回復の規則が目指す速度。天井−1.5km/h まで）にする
  K    N と同じだが、見込みの中の自列車の走り方を遅延回復の規則と同じにする（目標の着時刻に間に合わない間は天井−1.5km/h まで力行し、
       今惰行しても間に合う〔3秒以内〕ようになったら惰行。惰行で着く時刻は位置×速度の表〔coast_table_<区間>.npz〕で引く）
  T    R のうち帯の上端 50 → 40km/h だけ
  U    帯の最初の加速は今どおり 50km/h まで、帯の下端（30km/h）まで惰行で落ちたあとの再力行だけ 40km/h まで（T の中間）
  V    U と同じだが、再力行の上限を 45km/h にする
  Q    R のうち「今の速度（帯の下端）でも抑えられるなら再力行せず惰行で停止限界へ」だけ（帯の上端は50のまま）
  A    先行が次駅を発車した直後の再加速（v13）で、駅まで APPROACH_COAST_M 以内・30km/h 以上出ていて惰行で駅に届くなら、
       加速せず惰行で駅に入る（力行0.4・惰行0.9。利用者の「駅までの残り距離によっては惰行のまま侵入」）
  L    文字どおりの案: 先行が自列車の次駅をまだ発車していなければ、見込みによらず駅間停車防止モード・帯（上端は R と同じ 40km/h）

使い方（作業フォルダで）:
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python slowfwd_experiment_ymulti/v22案_20261113/v22_sim.py --variants v20 R M RM RL --out <csv>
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
import reward_features_ymulti as RF
import stop_forecast_ymulti as SF
import required_speed_ymulti as rsm
import check_reward_sanity_ymulti as CS
import headway_measure_ymulti as HM
from environment_ymulti import EnvironmentYMulti

C, P, B = CS.C, CS.P, CS.B
_ORIG_FIELDS = SF.fields_from_raw
_ORIG_TOP, _ORIG_UNAV = CFG.FC_BAND_TOP_KMH, CFG.FC_UNAVOIDABLE_CAP_KMH
_BOOST = [None]
_RECOV = [None]          # K: {"T": 目標の着時刻までの秒, "ceil": 天井, "sec": 区間}
_FLAGS = {"M": False, "L": False, "N": False, "K": False}
HERE = os.path.dirname(os.path.abspath(__file__))
_CT = {}


def coast_table(sec):
    """区間 sec で (位置, 速度) から惰行し、制動曲線に乗ったら制動して次駅に止まるまでの秒の表（届かなければ 1e6）。"""
    if sec in _CT:
        return _CT[sec]
    path = os.path.join(HERE, f"coast_table_{sec}.npz")
    if os.path.exists(path):
        z = np.load(path)
        _CT[sec] = (z["xs"], z["vs"], z["T"])
        return _CT[sec]
    st = SF._stations()
    x0, stop = st[sec], st[sec + 1]
    xs = np.arange(x0, stop + 1e-9, 0.010)
    vs = np.arange(0.0, 71.0, 1.0)
    T = np.full((len(xs), len(vs)), 1e6)
    for i, x in enumerate(xs):
        for j, v in enumerate(vs):
            if v <= 0.0:
                continue
            t, _d, ok = rsm.simulate_trip(v, v, x, stop)
            if ok:
                T[i, j] = t
    np.savez(path, xs=xs, vs=vs, T=T)
    _CT[sec] = (xs, vs, T)
    return _CT[sec]


def coast_time(sec, x, v):
    xs, vs, T = coast_table(sec)
    i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
    j = int(np.clip(np.floor(v), 0, len(vs) - 2))
    fx = float(np.clip((x - xs[i]) / (xs[i + 1] - xs[i]), 0.0, 1.0))
    fv = float(np.clip(v - vs[j], 0.0, 1.0))
    q = [T[i, j], T[i + 1, j], T[i, j + 1], T[i + 1, j + 1]]
    if max(q) >= 1e6:
        return min(q) if fv > 0.5 and T[i, j + 1] < 1e6 else max(q)
    return (q[0] * (1 - fx) * (1 - fv) + q[1] * fx * (1 - fv) + q[2] * (1 - fx) * fv + q[3] * fx * fv)


# ------------------------------------------------------------------ 見込みの写し（M: 遅延回復の速度で走るとして計算する）
def forecast_boost(env, how="所定", cap=None, horizon=480.0, brake_above_cap=True):
    """stop_forecast_ymulti.forecast と同じ。_BOOST[0] があれば、自列車の目標の速度を max(v_std, _BOOST) にする（遅延回復の天井で走る）。"""
    fpos, t_dep = SF.forward_plan(env, how)
    Pst = env.arrival_station["position"]
    bc = rsm.get_brake_curve(Pst)
    x, v, t = env.position, env.speed, 0.0
    held = stopped = 0.0
    sec = env.section
    braking = False
    boost = _BOOST[0]
    rec = _RECOV[0]
    while t < horizon:
        if x >= Pst - 0.0005 and v <= 0.5:
            break
        tgt = max(env.v_std_table.v_std(sec, x), 8.0)
        if boost is not None:
            tgt = max(tgt, boost)
        if cap is not None:
            tgt = min(tgt, cap)
        cb = False
        if fpos is not None:
            lim = fpos(t) - CFG.CBTC_HEAD_MARGIN_KM
            if lim < Pst + 0.001:
                need = rsm.moving_stop_distance_m(v, x)
                cb = (lim - x) * 1000.0 - need <= SF.GUARD_M + v / 3.6 * SF.DT
        if braking or v >= bc.speed_at(x) - 0.2:
            braking = True
            a = rsm.brake_accel(x, v)
        elif cb:
            a = rsm.brake_accel(x, v)
            held += SF.DT
        elif rec is not None:
            vmax = rec["ceil"] - 1.5 if cap is None else min(rec["ceil"] - 1.5, cap)
            late = t + coast_time(rec["sec"], x, v) > rec["T"] + 3.0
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
        if v <= 0.5 and x < Pst - 0.02:
            stopped += SF.DT
            if not cb:
                v = max(v, 1.0)
    return {"停車秒": stopped, "抑え秒": held, "着": t, "発車まで": t_dep}


SF.forecast = forecast_boost          # _BOOST が None なら元の forecast と同じ


def _needs_recovery(raw):
    f = RR._f
    if f(raw, "is_dwelling") >= 0.5 or RR._s(raw, "phase").startswith(("次駅への減速", "駅停車完了")):
        return False
    return f(raw, "total_delay") >= RF.DELAY_RECOVERY_MIN_DELAY and RF.recovery_needed(raw)


def fields_variant(raw):
    boost = None
    if (_FLAGS["M"] or _FLAGS["N"]) and _needs_recovery(raw):
        vals = [v for v in (RR._f(raw, "speed_limit"), RR._f(raw, "signal_speed")) if v > 0.0]
        if vals:
            ceil = min(vals)
            if _FLAGS["N"]:
                req = RR.recovery_required_speed(raw)
                boost = min(req, ceil - 1.5) if req == req else None
            else:
                boost = ceil - 4.0           # 遅延回復の維持帯（天井−6.5〜−1.5km/h）のまんなか
    _BOOST[0] = boost
    _RECOV[0] = None
    if _FLAGS["K"] and _needs_recovery(raw):
        vals = [v for v in (RR._f(raw, "speed_limit"), RR._f(raw, "signal_speed")) if v > 0.0]
        if vals:
            _RECOV[0] = {"T": RR.time_to_next_station_signed(raw) + RF.recovery_target_delay(raw), "ceil": min(vals),
                         "sec": int(RR._f(raw, "section", 0.0))}
    try:
        out = _ORIG_FIELDS(raw)
    finally:
        _BOOST[0] = None
        _RECOV[0] = None
    if _FLAGS["L"] and out.get("fc_dep_nom") is not None and float(out["fc_dep_nom"]) > 0.0:
        risky = (float(out.get("fc_stop_max") or 0.0) > 0.0 or float(out.get("fc_held_max") or 0.0) > SF.HOLD_TOL_S + 1e-9)
        if not risky:                         # 見込みでは抑えられないが、先行が次駅を出ていないので帯にする
            out["fc_held_max"] = SF.HOLD_TOL_S + 1.0
            out["fc_cap_max"] = CFG.FC_BAND_TOP_KMH
            out["fc_coast_ok_max"] = 1.0
    return out


_ORIG_BAND_NEXT = SF.band_next
REPOWER_TOP_KMH = [40.0]


def band_next_U(raw, prev, t, section):
    """帯の下端まで一度落ちたら（dipped）、上端を REPOWER_TOP_KMH で抑える。"""
    b = _ORIG_BAND_NEXT(raw, prev, t, section)
    if b.get("on"):
        try:
            v = float(raw.get("current_speed"))
        except (TypeError, ValueError):
            v = 99.0
        dipped = bool(prev is not None and prev.get("on") and prev.get("section") == section
                      and (prev.get("dipped") or v <= float(prev.get("low") or 30.0) + 0.5))
        if dipped:
            b["dipped"] = True
            top = min(float(b["top"]), REPOWER_TOP_KMH[0])
            b["top"], b["low"] = top, SF._band_low(top)
    return b


_ORIG_REACC = RR.after_overstay_reaccel_case
APPROACH_COAST_M = 600.0


def reaccel_A(raw):
    c = _ORIG_REACC(raw)
    if c is None:
        return None
    dist, speed = RR._f(raw, "dist_to_next_station"), RR._f(raw, "current_speed")
    if dist <= APPROACH_COAST_M and speed >= CFG.APPROACH_LOW_KMH and RR._f(raw, "coast_reachable") >= 0.5:
        return (f"先行は次駅を発車済み・駅まで {dist:.0f}m で {speed:.0f}km/h 出ていて惰行で届く（加速せず惰行で駅に入る）",
                {"力行": 0.4, "惰行": 0.9, "制動": 0.1})
    return c


def apply_variant(v):
    v = v.replace("R", "TQ")
    CFG.FC_BAND_TOP_KMH = 40.0 if ("T" in v or "L" in v) else _ORIG_TOP
    CFG.FC_UNAVOIDABLE_CAP_KMH = (CFG.FC_BAND_LOW_KMH - 0.01) if "Q" in v else _ORIG_UNAV
    _FLAGS["M"] = "M" in v
    _FLAGS["N"] = "N" in v
    _FLAGS["L"] = "L" in v
    _FLAGS["K"] = "K" in v
    RR.after_overstay_reaccel_case = reaccel_A if "A" in v else _ORIG_REACC
    REPOWER_TOP_KMH[0] = 45.0 if "V" in v else 40.0
    SF.band_next = band_next_U if ("U" in v or "V" in v) else _ORIG_BAND_NEXT
    SF.fields_from_raw = fields_variant if (_FLAGS["M"] or _FLAGS["L"] or _FLAGS["N"] or _FLAGS["K"]) else _ORIG_FIELDS


# ------------------------------------------------------------------ シナリオ
def scenario_list(which):
    with contextlib.redirect_stdout(io.StringIO()):
        import slowfwd_experiment_ymulti as SX
        import apex_ymulti as AX
    out = []
    if "test" in which:
        for ci, tc in enumerate(AX.TEST_CASES):
            out.append((f"test{ci}", tc["desc"], dict(tc["kw"])))
    if "sx" in which:
        for n, kind, kw in SX.scenarios():
            if kind in ("団子（学習）", "団子＋後続遅れ", "先行65＋後続遅れ"):
                out.append((n, kind, kw))
    return out


def power_w(v):
    import generate_standard_curve as GSC
    return GSC.tractive_force(v) * GSC.TRAIN_WEIGHT * GSC.GRAVITY * (v / 3.6)


def run_one(args):
    name, kind, kw, variant = args
    apply_variant(variant)
    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)
        env.reset(**kw)
    tr = HM.Tracker(env, kw)
    st = {"braking": False}
    steps, mid_stop, held, forced, sw, short = 0, 0.0, 0.0, 0, 0, 0
    prev, run_len = None, 0
    e_kwh = {0: 0.0, 1: 0.0}
    vmax = {0: 0.0, 1: 0.0}
    over = 0
    min_lim = {0: np.inf, 1: np.inf}
    dep_mode = {}
    seq = []
    st_pos = [float(s["position"]) for s in env.stations]
    arr_eff = {}
    t0 = time.time()
    while steps < 20000:
        dw = env.is_dwelling
        sec = int(env.section)
        v0 = float(env.speed)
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
        if not dw and sec + 1 < len(st_pos) and (sec + 1) not in arr_eff:
            if st_pos[sec + 1] - float(env.position) <= 0.015 and float(env.speed) < 5.0:
                arr_eff[sec + 1] = float(env.t)
        if not dw:
            if sec not in dep_mode and v0 < 0.5:
                dep_mode[sec] = str(raw.get("mode", "") or RF.decide_mode(dict(raw)))
            if a == P:
                e_kwh[sec] = e_kwh.get(sec, 0.0) + 0.5 * (power_w(v0) + power_w(env.speed)) * dt / 3.6e6
                bon = raw.get("fc_band_on")
                if bon is not None and bon == bon and float(bon) >= 0.5:
                    top = float(raw.get("fc_band_top") or 0.0)
                    if env.speed > top + 1.0:
                        over += 1
            vmax[sec] = max(vmax.get(sec, 0.0), float(env.speed))
            if str(raw.get("forward_departed_next", "")) != "発車済み":
                dl = raw.get("dist_to_stop_limit")
                if dl is not None and dl == dl and float(env.speed) > 0.5:
                    min_lim[sec] = min(min_lim[sec], float(dl))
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
    tr.continue_after_arrival(env)
    ev = tr.ev["ego"]
    a1, a2 = ev.get(1, {}).get("arr"), ev.get(2, {}).get("arr")
    d1 = ev.get(1, {}).get("dep")
    iv = {(r["駅"], r["種別"]): r for r in tr.intervals()}
    out = {"name": name, "kind": kind, "variant": variant, "goal": bool(env.goal_reached), "failed": bool(env.failed),
           "白兎着遅れ": (a1 - 180.0) if a1 is not None else np.nan, "白兎発遅れ": (d1 - 210.0) if d1 is not None else np.nan,
           "蚕桑着遅れ": (a2 - 340.0) if a2 is not None else np.nan,
           "白兎着遅れ_実質": (arr_eff[1] - 180.0) if 1 in arr_eff else np.nan, "蚕桑着遅れ_実質": (arr_eff[2] - 340.0) if 2 in arr_eff else np.nan,
           "駅間停車s": mid_stop, "信号に抑えられたs": held, "CBTC強制制動": forced,
           "力行kWh_区間1": e_kwh.get(0, 0.0), "力行kWh_区間2": e_kwh.get(1, 0.0), "力行kWh": sum(e_kwh.values()),
           "最高_区間1": vmax.get(0, 0.0), "最高_区間2": vmax.get(1, 0.0), "帯の上端超えの力行": over,
           "停止限界まで最小_区間1": min_lim[0], "停止限界まで最小_区間2": min_lim[1],
           "発車時のモード_区間1": dep_mode.get(0, ""), "発車時のモード_区間2": dep_mode.get(1, ""),
           "切替": sw, "5秒未満の相": short, "sec": time.time() - t0}
    r = iv.get(("蚕桑", "到着"), {})
    out["蚕桑_先行→自"], out["蚕桑_自→後続"] = r.get("先行→自列車[s]"), r.get("自列車→後続[s]")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["v20", "T", "Q", "R", "N", "RN", "TN", "QN"])
    ap.add_argument("--which", default="test,sx")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for sec in (0, 1):
        coast_table(sec)                  # 惰行の表は先に作っておく（並列の各プロセスは読むだけ）
    scs = scenario_list(a.which)
    if a.limit:
        scs = scs[:a.limit]
    jobs = [(n, k, kw, v) for v in a.variants for (n, k, kw) in scs]
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(run_one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, encoding="utf-8-sig")
    g = df.groupby("variant").agg(到達=("goal", "mean"), 蚕桑遅れ=("蚕桑着遅れ", "mean"), 蚕桑遅れ実質=("蚕桑着遅れ_実質", "mean"),
                                  駅間停車s=("駅間停車s", "sum"),
                                  抑えs=("信号に抑えられたs", "sum"), 強制制動=("CBTC強制制動", "sum"), 力行kWh=("力行kWh", "mean"),
                                  上端超え=("帯の上端超えの力行", "sum"), 切替=("切替", "mean"), 短い相=("5秒未満の相", "mean"))
    print(g.round(3).to_string())
    print(f"所要 {time.time() - t0:.0f}秒")


if __name__ == "__main__":
    main()
