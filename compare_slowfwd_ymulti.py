# -*- coding: utf-8 -*-
"""
先行の団子のテストケース（16〜18: Sim3_slow50to40_hw90_d{30,45,60}_bwd0）で、DQN の運転曲線を標準運転曲線・今の ATO（標準運転）・
規則どおりの走り方（ルール貪欲）と比べる（2026-10-23・利用者の判断・設計メモ §10.57）。

検証したいこと: 先行が団子になったとき（先行は50km/hで惰行して40km/h前後で走り続け、各駅に30〜60秒止まる。後続は定時）、
LLM による報酬で、標準運転曲線より低い速度で早めに惰行する運転曲線を DQN が引けるか（最悪、駅間に止まってもよい）。

  DQN       : 学習のテストの記録（<run>/<cycle>_<ci>.csv）の操作を環境で再生する。--dqn-live なら重みを読んでその場で走らせる
              （先行の団子のテストケースが無い前の run でも比べられる）
  標準運転  : v_std に沿う・制動曲線に乗ったら止まるまで制動・停車は30秒かダイヤの発車時刻（今の ATO に当たる。信号に止められたら止まる）
  ルール貪欲: 1歩ごとにルール報酬（プロンプトの下書き）が最も高いノッチ（LLM の規則どおりの走り方の目安）

出力: <run>/先行の団子/（--dqn-live なら data_ymulti/slowfwd_compare/<run名>_<cycle>/）
  <ケース>_運転曲線.png   速度と位置（標準運転曲線 v_std と先行列車の速度も重ねる）と、v_std との差
  <ケース>_ダイヤ.png     時刻と位置（自列車の3つの走り方・先行・後続）
  まとめ.csv              駅間で止まった秒・v_std を3／5km/h 以上下回って走った割合・惰行の割合・駅手前400mより前の制動の秒・
                          白兎と蚕桑の着の遅れ・力行エネルギー・先行の停止限界までの最小距離・ルール報酬の割引収益

使い方:
  uv run python compare_slowfwd_ymulti.py data_ymulti/<run> [cycle]              # 学習のテストの記録（ケース16〜18）
  uv run python compare_slowfwd_ymulti.py data_ymulti/<run> [cycle] --dqn-live   # 重みを読んでその場で走らせる（前の run でも）
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import io
import re
import sys
import json
import glob
import argparse
import contextlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config_ymulti as CFG
import standard_policy_ymulti as SP
import runcurve_plot_ymulti as rcp
import generate_eval_csv_coverage_ymulti as COV
import line_cascade_ymulti as LC

GAMMA = 0.9975
C_, P_, B_ = LC.C_, LC.P_, LC.B_
POLICY_COLOR = {"標準運転": "#7f7f7f", "ルール貪欲": "#2ca02c", "DQN": "#2a6fdb"}


def slow_cases():
    sys_argv, sys.argv = sys.argv, ["x"]
    try:
        import apex_ymulti as A
    finally:
        sys.argv = sys_argv
    return [(i, t) for i, t in enumerate(A.TEST_CASES) if t["desc"].startswith("Sim3_slow")]


def run_config(run):
    p = os.path.join(run, "run_config.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def make_env(stop_mode, long_obs):
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=stop_mode, long_dwell_obs=long_obs)


def record(env, a, r, dw):
    raw = env.last_raw_state or {}
    b = env.backward_train
    return {"t": env.t, "x": env.position, "v": env.speed, "a": a, "dwelling": dw, "reward": r,
            "mode": env.current_mode, "v_std": float(raw.get("v_std") or 0.0), "section": env.section,
            "dist": float(raw.get("dist_to_next_station") or 0.0),
            "stop_limit": float(raw.get("dist_to_stop_limit") or 1e9),
            "fx": env.fowerd_train_position, "fv": (env.fowerd_train.speed if env.fowerd_train is not None else None),
            "bx": (b.position if b is not None else None)}


def run_policy(env, kw, name, dqn=None, log=None, max_steps=4000):
    """1ケースを走らせて1歩ごとの記録を返す。log（テストの記録）があれば、その操作を再生する。"""
    state = env.reset(**kw)
    st, last = {}, None
    rows = [{"t": env.t, "x": env.position, "v": env.speed, "a": None, "dwelling": False, "reward": 0.0, "mode": "",
             "v_std": 0.0, "section": env.section, "dist": 0.0, "stop_limit": 1e9, "fx": env.fowerd_train_position,
             "fv": None, "bx": (env.backward_train.position if env.backward_train is not None else None)}]
    notches = list(log["current_notch"]) if log is not None else None
    for k in range(max_steps):
        dw = env.is_dwelling
        if notches is not None:
            if k >= len(notches):
                break
            a = COV.NOTCH[notches[k]]
        elif name == "標準運転":
            if dw:
                st = {}
                a = LC.timetable_dwell(env)
            else:
                a = SP.follow_action(env, st)
        elif name == "ルール貪欲":
            a = LC.rule_greedy(env, B_ if dw else last)
            if not dw:
                last = a
        else:
            a = dqn.act(env, state)
        a = LC.safe(env, a)
        v0 = env.speed
        state, r, done = env.step(a)
        rec = record(env, a, r, dw)
        rec["v0"] = v0
        rows.append(rec)
        if notches is not None and abs(env.last_raw_state["position"] - float(log["position"].iloc[k])) > 1e-6:
            print(f"  [注意] {name}: {k} 歩目で記録と位置が合わなくなったので打ち切りました")
            break
        if done:
            break
    res = {"goal": bool(env.goal_reached), "reason": env.fail_reason, "dwell_log": [dict(d) for d in env.dwell_log], "t_end": env.t}
    return pd.DataFrame(rows), res


def metrics(df, res, stations_x):
    sa, sd = CFG.scheduled_arrival_times(), CFG.scheduled_departure_times()
    run = df[(~df["dwelling"]) & df["a"].notna()]
    stop_s = int(((run["v"] <= 0.5) & (run["dist"] > 30.0)
                  & ((run["x"] - run["section"].map(lambda s: stations_x[int(s)])) * 1000.0 > 5.0)).sum())
    cruise = run[run["v_std"] >= 20.0]
    dv = cruise["v"] - cruise["v_std"]
    e = sum(0.5 * (LC.power_w(r.v0) + LC.power_w(r.v)) for r in run.itertuples() if r.a == P_) / 3.6e6
    disc, G = 1.0, 0.0
    for r in df[df["a"].notna()].itertuples():
        G += disc * r.reward
        disc *= GAMMA
    mid = next((d for d in res["dwell_log"] if d.get("station") is not None), None)
    out = {"到着": "到着" if res["goal"] else f"失敗（{res['reason']}）",
           "白兎着の遅れ[秒]": round(mid["arrive_t"] - sa[1], 1) if mid else None,
           "白兎発の遅れ[秒]": round(mid["arrive_t"] + mid["dwell"] - sd[1], 1) if (mid and mid.get("dwell") is not None) else None,
           "蚕桑着の遅れ[秒]": round(res["t_end"] - sa[-1], 1) if res["goal"] else None,
           "駅間で止まった秒": stop_s,
           "v_stdを3km/h以上下回った割合": round(float((dv <= -3.0).mean()), 3) if len(dv) else None,
           "v_stdを5km/h以上下回った割合": round(float((dv <= -5.0).mean()), 3) if len(dv) else None,
           "v_stdとの差の平均[km/h]": round(float(dv.mean()), 2) if len(dv) else None,
           "惰行の割合": round(float((run["a"] == C_).mean()), 3),
           "駅手前400mより前の制動[秒]": int(((run["a"] == B_) & (run["dist"] > 400.0)).sum()),
           "力行エネルギー[kWh]": round(e, 3),
           "先行の停止限界までの最小距離[m]": round(float(run["stop_limit"][run["fx"].notna()].min()), 1) if run["fx"].notna().any() else None,
           "ルール報酬の割引収益": round(G, 2)}
    return out


def plot_curve(case, runs, path, stations_x, caption=None):
    """caption に文字列を渡すと、図の一番下にテストケースの説明を書く（rcp.case_caption。2026-10-29）"""
    rcp.setup_japanese_font()
    cap_h = rcp.CAPTION_H_IN if caption else 0.0
    fig_h = 9.0 + cap_h
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, fig_h), dpi=130, sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    std = None
    for name, (df, _res) in runs.items():
        run = df[(~df["dwelling"]) & df["a"].notna()]
        ax.plot(run["x"], run["v"], color=POLICY_COLOR[name], lw=1.6, label=name)
        cruise = run[run["v_std"] > 0]
        ax2.plot(cruise["x"], cruise["v"] - cruise["v_std"], color=POLICY_COLOR[name], lw=1.2, label=name)
        if std is None and len(cruise):
            std = cruise
    vs = runs["標準運転"][0]
    vs = vs[(~vs["dwelling"]) & (vs["v_std"] > 0)].sort_values("x")
    ax.plot(vs["x"], vs["v_std"], color="black", lw=1.0, ls="--", label="標準運転曲線（v_std）")
    f = runs["標準運転"][0].dropna(subset=["fx", "fv"]).sort_values("t")
    f = f[(f["fx"] >= stations_x[0]) & (f["fx"] <= stations_x[-1] + 0.05)]
    ax.plot(f["fx"], f["fv"], color="#ff7f0e", lw=1.0, ls=":", label="先行列車（同じ位置での速度）")
    for x in stations_x:
        ax.axvline(x, color="0.4", lw=0.8)
        ax2.axvline(x, color="0.4", lw=0.8)
    ax2.axhline(0, color="black", lw=0.8, ls="--")
    for y in (-3, -5):
        ax2.axhline(y, color="0.6", lw=0.6, ls=":")
    ax.set_ylabel("速度 [km/h]")
    ax2.set_ylabel("v_std との差 [km/h]")
    ax2.set_xlabel("位置 [km]")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"{case}: 運転曲線（DQN・今の ATO〔標準運転〕・規則どおり〔ルール貪欲〕と標準運転曲線）", fontsize=11)
    ax.grid(alpha=0.3)
    ax2.grid(alpha=0.3)
    fig.tight_layout(rect=(0, cap_h / fig_h, 1, 1))
    rcp.draw_caption(fig, caption, fig_h)
    fig.savefig(path)
    plt.close(fig)


def plot_diagram(case, runs, path, stations_x, caption=None):
    """caption に文字列を渡すと、図の一番下にテストケースの説明を書く（rcp.case_caption。2026-10-29）"""
    rcp.setup_japanese_font()
    cap_h = rcp.CAPTION_H_IN if caption else 0.0
    fig_h = 6.5 + cap_h
    fig, ax = plt.subplots(figsize=(13, fig_h), dpi=130)
    for name, (df, _res) in runs.items():
        ax.plot(df["t"], df["x"], color=POLICY_COLOR[name], lw=1.6, label=f"自列車（{name}）")
    d0 = runs["標準運転"][0]
    f = d0.dropna(subset=["fx"])
    ax.plot(f["t"], f["fx"], color="#ff7f0e", lw=1.4, label="先行列車")
    b = d0.dropna(subset=["bx"])
    if len(b):
        ax.plot(b["t"], b["bx"], color="#9467bd", lw=1.2, ls="--", label="後続列車")
    for x in stations_x:
        ax.axhline(x, color="0.5", lw=0.8, ls="--")
    lo, hi = stations_x[0] - 0.3, stations_x[-1] + 0.3
    ax.set_ylim(lo, hi)
    ax.set_xlabel("時刻 [秒]（自列車の標準発車を0）")
    ax.set_ylabel("位置 [km]")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"{case}: ダイヤ", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout(rect=(0, cap_h / fig_h, 1, 1))
    rcp.draw_caption(fig, caption, fig_h)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="先行の団子のテストケースで DQN の運転曲線を標準運転曲線・今の ATO・規則どおりの走り方と比べる")
    ap.add_argument("run", help="DQN の run（data_ymulti/<日時>_split）")
    ap.add_argument("cycle", nargs="?", type=int, default=None, help="サイクル（既定はテストの記録がある最新）")
    ap.add_argument("--dqn-live", action="store_true", help="テストの記録ではなく、重みを読んでその場で走らせる（先行の団子のケースが無い前の run でも比べられる）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = run_config(a.run)
    stop_mode = cfg.get("stop_mode", "rough")
    num_states = int(cfg.get("num_states", 59))
    env = make_env(stop_mode, num_states > 59)
    stations_x = [s["position"] for s in env.stations]
    cases = slow_cases()
    if a.dqn_live:
        cyc = a.cycle or LC.latest_dqn(a.run)[1]
        dqn = LC.DQNPolicy(a.run, cyc)
        out = a.out or os.path.join(CFG.DATA_DIR, "slowfwd_compare", f"{os.path.basename(os.path.normpath(a.run))}_{cyc}")
    else:
        cs = sorted(int(m.group(1)) for p in glob.glob(os.path.join(a.run, f"*_{cases[0][0]}_meta.json"))
                    if (m := re.match(r"(\d+)_\d+_meta\.json$", os.path.basename(p))))
        cyc = a.cycle or (cs[-1] if cs else None)
        if cyc is None:
            raise SystemExit("先行の団子のテストの記録がありません（前の run なら --dqn-live を付けてください）")
        dqn = None
        out = a.out or os.path.join(a.run, "先行の団子")
    os.makedirs(out, exist_ok=True)
    print(f"run: {os.path.basename(os.path.normpath(a.run))}・サイクル {cyc}・停止 {stop_mode}・観測 {num_states} 次元・"
          f"DQN は{'重みを読んでその場で走らせる' if a.dqn_live else 'テストの記録を再生'}")
    rows = []
    for ci, tc in cases:
        kw = tc["kw"]
        log = None
        if not a.dqn_live:
            p = os.path.join(a.run, f"{cyc}_{ci}.csv")
            meta = json.load(open(p[:-4] + "_meta.json", encoding="utf-8"))
            if meta.get("desc") != tc["desc"]:
                print(f"  [注意] ケース{ci}の記録は {meta.get('desc')}（今のテストケースは {tc['desc']}）。記録の条件で再生します")
            kw = meta.get("kw", kw)
            log = pd.read_csv(p, low_memory=False, usecols=["current_notch", "position"])
        runs = {"標準運転": run_policy(env, kw, "標準運転"), "ルール貪欲": run_policy(env, kw, "ルール貪欲"),
                "DQN": run_policy(env, kw, "DQN", dqn=dqn, log=log)}
        for name, (df, res) in runs.items():
            rows.append({"ケース": tc["desc"], "走り方": name, **metrics(df, res, stations_x)})
        caption = rcp.case_caption(ci, tc["desc"], kw)       # グラフ下部のテストケースの説明（2026-10-29）
        plot_curve(tc["desc"], runs, os.path.join(out, f"{tc['desc']}_運転曲線.png"), stations_x, caption=caption)
        plot_diagram(tc["desc"], runs, os.path.join(out, f"{tc['desc']}_ダイヤ.png"), stations_x, caption=caption)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "まとめ.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    cols = ["ケース", "走り方", "到着", "蚕桑着の遅れ[秒]", "駅間で止まった秒", "v_stdを3km/h以上下回った割合", "v_stdを5km/h以上下回った割合",
            "惰行の割合", "駅手前400mより前の制動[秒]", "力行エネルギー[kWh]", "ルール報酬の割引収益"]
    print(df[cols].to_string(index=False))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
