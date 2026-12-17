"""先行が突発的に遅延しないケースで、自列車の遅れと列車間隔を走り方ごとに比べる（2026-11-05・試算・本体のファイルは読むだけ）。

走り方
  std    標準運転（v_std に沿う。禁止されたら制動）。停車はルール貪欲（規則どおりの発車判断）
  rule   v19 のルール貪欲（1歩ごとにルール報酬が最も高いノッチ）
  変種は --variant で CFG の値を差し替えて同じルール貪欲を走らせる（試算だけ。本体は変えない）

使い方（作業フォルダで）:
  CUDA_VISIBLE_DEVICES="" uv run python <このファイル> --cases 0 4 7 10 13 16 19 --policies std rule --out <csv>
"""
import os
import sys
import io
import json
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
import check_reward_sanity_ymulti as CS
import standard_policy_ymulti as SP
import headway_measure_ymulti as HM
from environment_ymulti import EnvironmentYMulti

C, P, B = CS.C, CS.P, CS.B
SCHED = {1: (180.0, 210.0), 2: (340.0, None)}

# 変種（CFG の値や帯の決め方の差し替え）。試算だけ
import stop_forecast_ymulti as SF
_ORIG_BAND_NEXT = SF.band_next


def _band_next_release(release_s):
    """見込みが release_s 秒続けて「止められない・抑えられない」（fc_stop_max=0・fc_held_max=0）なら帯を外す。"""
    def f(raw, prev, t, section):
        b = _ORIG_BAND_NEXT(raw, prev, t, section)
        if not b["on"]:
            b["free_since"] = None
            return b
        held = SF._num(raw, "fc_held_max", 0.0)
        stop = SF._num(raw, "fc_stop_max", 0.0)
        free_now = (not b["risk"]) and held <= 0.0 and stop <= 0.0
        same = prev is not None and prev.get("on") and prev.get("section") == section
        fs = prev.get("free_since") if same else None
        if free_now:
            fs = fs if fs is not None else float(t)
            if float(t) - fs >= release_s - 1e-9:
                return {"t": float(t), "section": section, "on": False, "top": None, "low": None, "risk": False,
                        "free_since": None}
        else:
            fs = None
        b["free_since"] = fs
        return b
    return f


VARIANTS = {
    "v19": {},
    "rel10": {"band_next": _band_next_release(10.0)},
    "rel0": {"band_next": _band_next_release(0.0)},
    "low40": {"FC_BAND_LOW_KMH": 40.0},
    "low40rel10": {"FC_BAND_LOW_KMH": 40.0, "band_next": _band_next_release(10.0)},
}


def apply_variant(name):
    for k, v in VARIANTS.get(name, {}).items():
        if k == "band_next":
            SF.band_next = v
        else:
            setattr(CFG, k, v)


def build_cases():
    with contextlib.redirect_stdout(io.StringIO()):
        import apex_ymulti as AX
    return AX.TEST_CASES


def run_episode(args):
    ci, tc, pol, variant = args
    apply_variant(variant)
    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)
    kw = dict(tc["kw"])
    env.reset(**kw)
    tr = HM.Tracker(env, kw)
    st = {"braking": False}
    steps, mid_stop_s, band_s, power_s, sw, prev = 0, 0.0, 0.0, 0.0, 0, None
    band_s_sec = {0: 0.0, 1: 0.0}
    band_toggles, prev_band = 0, None
    modes = {}
    t0 = time.time()
    while steps < 20000:
        if env.is_dwelling:
            a = CS.rule_greedy(env, st)
            st["braking"] = False
        elif pol == "std":
            a = SP.follow_action(env, st)
            a = CS.apply_forbid(env, st, a)
        else:
            a = CS.rule_greedy(env, st)
            a = CS.apply_forbid(env, st, a)
        dt = CFG.DWELL_TIME_STEP if env.is_dwelling else env.time_step
        was_dw = env.is_dwelling
        sec = env.section
        _, _, done = env.step(a)
        tr.record(env)
        steps += 1
        raw = env.last_raw_state or {}
        if not was_dw:
            if a == P:
                power_s += dt
            if prev is not None and a != prev:
                sw += 1
            prev = a
            if not env.is_dwelling and not done and env.speed < 0.5:
                mid_stop_s += dt
            try:
                bon = float(raw.get("fc_band_on") or 0.0) > 0.5
                if prev_band is not None and bon != prev_band:
                    band_toggles += 1
                prev_band = bon
                if bon:
                    band_s += dt
                    band_s_sec[sec] = band_s_sec.get(sec, 0.0) + dt
            except (TypeError, ValueError):
                pass
            m = str(raw.get("mode") or "")
            modes[m] = modes.get(m, 0.0) + dt
        else:
            prev = None
            prev_band = None
        if done:
            break
    tr.continue_after_arrival(env)
    ev = tr.ev["ego"]
    a1 = ev.get(1, {}).get("arr")
    d1 = ev.get(1, {}).get("dep")
    a2 = ev.get(2, {}).get("arr")
    iv = {(r["駅"], r["種別"]): r for r in tr.intervals()}
    out = {"case": ci, "desc": tc["desc"], "policy": pol, "variant": variant,
           "goal": bool(env.goal_reached), "end_t": env.t,
           "白兎着遅れ": (a1 - 180.0) if a1 is not None else np.nan,
           "白兎発遅れ": (d1 - 210.0) if d1 is not None else np.nan,
           "蚕桑着遅れ": (a2 - 340.0) if a2 is not None else np.nan,
           "駅間停車s": mid_stop_s, "帯s": band_s, "帯s_区間0": band_s_sec.get(0, 0.0), "帯s_区間1": band_s_sec.get(1, 0.0),
           "力行s": power_s, "切替": sw, "帯の出入り": band_toggles, "steps": steps, "sec": time.time() - t0}
    for (stn, kind), r in iv.items():
        if kind != "到着":
            continue
        out[f"{stn}_先行→自"] = r["先行→自列車[s]"]
        out[f"{stn}_自→後続"] = r["自列車→後続[s]"]
    for m, v in modes.items():
        out[f"mode_{m}"] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, nargs="+", default=[0, 4, 7, 10, 13, 16, 19])
    ap.add_argument("--policies", nargs="+", default=["std", "rule"])
    ap.add_argument("--variants", nargs="+", default=["v19"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cases = build_cases()
    jobs = []
    for v in a.variants:
        for pol in a.policies:
            if pol == "std" and v != a.variants[0]:
                continue
            for ci in a.cases:
                jobs.append((ci, cases[ci], pol, v))
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(run_episode, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, encoding="utf-8-sig")
    cols = ["case", "desc", "policy", "variant", "goal", "白兎着遅れ", "白兎発遅れ", "蚕桑着遅れ", "駅間停車s", "帯s_区間0", "帯s_区間1",
            "力行s", "切替", "帯の出入り", "白兎_先行→自", "白兎_自→後続", "蚕桑_先行→自", "蚕桑_自→後続"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(df[[c for c in cols if c in df.columns]].round(1).to_string(index=False))
    print(f"所要 {time.time() - t0:.0f}秒")


if __name__ == "__main__":
    main()
