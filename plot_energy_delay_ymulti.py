# -*- coding: utf-8 -*-
"""
複数駅間・山形版（羽前成田→白兎→蚕桑）の DQN のテスト走行について、**力行エネルギー（消費エネルギー）と遅延**を、
TASC 適用後の走行・標準運転曲線と並べて可視化する（2026-10-22・利用者の依頼）。

【数え方】
  力行エネルギー[kWh]: 力行している歩の「引張力[kgf/t] × 車両重量[t] × g × 速度[m/s] × 時間[s]」の和。回生ブレーキは
    模型に無いので、消費エネルギー＝力行エネルギーとみなす。引張力・重量は generate_standard_curve と同じ（train.py と一致）。
    走行ログの刻み（1.0秒。精密停止の駅手前・TASC の区間は0.1秒）で、**1歩の前と後の速度の台形**で積算する。
    標準運転曲線の走行ログに当てると、0.01秒刻みで積分した厳密値との差は0.05%以内（apply_tasc_to_runcurve_ymulti の
    図の下の値は1歩あとの速度だけで数えるので、約+1%大きく出る）。
  標準運転曲線との比較は**走り切った区間だけ**で取る（途中で終わった走行を通算の標準値と比べると不当に低く見えるため）。
  遅延[秒]: 標準ダイヤ（白兎 着180秒・発210秒、蚕桑 着340秒）からの差。到着＝停車に入る直前の行の時刻、発車＝停車の最後の行
    （発車の行。環境はこの歩では列車を動かさない）の時刻で、環境の dwell_log の arrive_t・arrive_t＋dwell と同じ。

【出力】 <run>/エネルギーと遅延/
  <cycle>_エネルギーと遅延.png      テストケースごとの力行エネルギー（DQN・TASC 適用後・標準運転曲線）・標準比・遅延
  <cycle>_エネルギーと遅延.csv      同じ値の表（区間ごとのエネルギー、走り切っていない区間を含む合計も）
  <cycle>_<ci>_エネルギーの推移.png  位置ごとの速度と累積の力行エネルギー（標準運転曲線・DQN・TASC 適用後）。--profile のケース
  学習の推移_エネルギーと遅延.png    サイクルを複数選んだとき（--every・--cycles）、テストの種類ごとの到着数・標準比・遅延の推移
  学習の推移_エネルギーと遅延.csv    その表（サイクル×ケース）
  標準運転曲線のエネルギー.png       標準運転曲線の速度と累積の力行エネルギー（区間ごとの合計）

使い方:
  uv run python plot_energy_delay_ymulti.py data_ymulti/<run>                       # 最新のサイクル
  uv run python plot_energy_delay_ymulti.py data_ymulti/<run> <cycle>
  uv run python plot_energy_delay_ymulti.py data_ymulti/<run> <cycle> --apply-tasc   # TASC の後処理が無ければ先に回す
  uv run python plot_energy_delay_ymulti.py data_ymulti/<run> --every 1000          # 学習の推移（1000サイクルおき＋最新）
  uv run python plot_energy_delay_ymulti.py data_ymulti/<run> <cycle> --profile 0 12 30
  uv run python plot_energy_delay_ymulti.py --standard-only                         # 標準運転曲線のエネルギーだけ
"""
import os
import re
import glob
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")      # PNG 保存のみ（既定のバックエンドだと Qt の初期化で落ちる環境がある）
import matplotlib.pyplot as plt

import config_ymulti as CFG
import generate_standard_curve as GSC     # 引張力・車両重量（読み取り専用。train.py と一致）
import runcurve_plot_ymulti as rcp
from actions import Actions

OUT_NAME = "エネルギーと遅延"
TASC_DIR = "TASC制御"
USECOLS = ("time", "section", "position", "current_speed", "current_notch", "is_dwelling")
ACC = int(Actions.acceleration)
COL_DQN, COL_TASC, COL_STD = "#2a6fdb", "#e8890c", "#222222"
DELAY_KEYS = [("白兎着", "#9ecae1"), ("白兎発", "#4292c6"), ("蚕桑着", "#08519c")]   # 時刻の順（着→発→着）なので濃さの順
GROUP_NAMES = {"Sim1": "通常", "Sim2": "自列車の遅れ", "Sim3": "先行あり", "Sim4": "指令",
               "Sim5": "後続あり", "Sim6": "指令の時間のずれ"}
GROUP_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
NOTCH_COLOR = {"力行": "#d62728", "惰行": "#2ca02c", "制動": "#1f77b4"}   # standard_curve_ymulti の図と同じ


def station_name(k):
    return CFG.STATION_NAMES_JA[CFG.STATION_INDICES[k]]


def power_w(v_kmh):
    """その速度で力行しているときの仕事率[W]。"""
    return GSC.tractive_force(v_kmh) * GSC.TRAIN_WEIGHT * GSC.GRAVITY * (v_kmh / 3.6)


# =============================================================================
# 標準運転曲線
# =============================================================================
def load_standard():
    """(区間ごとの力行エネルギー[kWh]（厳密値）, 位置ごとの速度・累積エネルギー・ノッチ)。"""
    meta = json.load(open(os.path.join(CFG.STANDARD_CURVE_DIR, "meta.json"), encoding="utf-8"))
    std_e = {int(s["section"]): float(s["energy_kwh"]) for s in meta["sections"]}
    prof = {"x": [], "v": [], "e": [], "notch": [], "sec": []}
    e = 0.0
    for k, idx in enumerate(CFG.STATION_INDICES[:-1]):
        d = pd.read_csv(os.path.join(CFG.STANDARD_CURVE_DIR, f"standard_curve_{idx}.csv"))
        t, x, v, a = (d[c].to_numpy(float) for c in ("time", "position", "speed", "action"))
        for i in range(len(d)):
            # この CSV の action は「この行から次の行まで」のノッチ
            if i > 0 and int(a[i - 1]) == ACC:
                e += 0.5 * (power_w(v[i - 1]) + power_w(v[i])) * (t[i] - t[i - 1]) / 3.6e6
            prof["x"].append(x[i]); prof["v"].append(v[i]); prof["e"].append(e)
            prof["notch"].append({0: "惰行", 1: "力行", 2: "制動"}[int(a[i])]); prof["sec"].append(k)
    return std_e, {k: np.asarray(v) for k, v in prof.items()}


def plot_standard(std_e, prof, path):
    """標準運転曲線の速度（ノッチで色分け）と累積の力行エネルギー。"""
    rcp.setup_japanese_font()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8.5), dpi=140, sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})
    x, v, e, nt = prof["x"], prof["v"], prof["e"], prof["notch"]
    seen = set()
    i = 0
    while i < len(x) - 1:
        j = i
        while j < len(x) - 1 and nt[j] == nt[i] and prof["sec"][j] == prof["sec"][i]:
            j += 1
        a1.plot(x[i:j + 1], v[i:j + 1], color=NOTCH_COLOR[nt[i]], lw=1.8,
                label=None if nt[i] in seen else nt[i])
        seen.add(nt[i])
        i = j
    a2.plot(x, e, color=COL_STD, lw=1.8, label="標準運転曲線（累積）")
    _station_lines((a1, a2))
    total = 0.0
    for k in sorted(std_e):
        total += std_e[k]
        xe = CFG_station_position(k + 1)
        a2.annotate(f"区間{k} {std_e[k]:.3f} kWh\n（累積 {total:.3f}）", (xe, total), textcoords="offset points",
                    xytext=(-8, 6), ha="right", va="bottom", fontsize=9)
    a1.set_ylabel("速度 [km/h]"); a1.set_ylim(0, 80); a1.grid(alpha=0.3); a1.legend(loc="lower right", ncol=3)
    a2.set_ylabel("累積の力行エネルギー [kWh]"); a2.set_xlabel("位置 [km]"); a2.grid(alpha=0.3)
    a2.set_ylim(0, max(prof["e"]) * 1.15)
    fig.suptitle(f"標準運転曲線の力行エネルギー（定時・省エネ。区間0 {std_e[0]:.3f} kWh・区間1 {std_e[1]:.3f} kWh・"
                 f"合計 {sum(std_e.values()):.3f} kWh）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(path); plt.close(fig)
    print(f"[保存] {path}")


_STATION_POS = None


def CFG_station_position(k):
    """駅 k（0=羽前成田・1=白兎・2=蚕桑）の位置[km]（標準運転曲線の meta から）。"""
    global _STATION_POS
    if _STATION_POS is None:
        meta = json.load(open(os.path.join(CFG.STANDARD_CURVE_DIR, "meta.json"), encoding="utf-8"))
        secs = sorted(meta["sections"], key=lambda s: s["section"])
        _STATION_POS = [float(secs[0]["start_position"])] + [float(s["end_position"]) for s in secs]
    return _STATION_POS[k]


def _station_lines(axes):
    for ax in axes:
        for k in range(len(CFG.STATION_INDICES)):
            ax.axvline(CFG_station_position(k), color="0.25", lw=1.2, alpha=0.7)
    top = axes[0]
    for k in range(len(CFG.STATION_INDICES)):
        top.text(CFG_station_position(k), 1.01, station_name(k), transform=top.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=10)


# =============================================================================
# 走行ログの読み込みと指標
# =============================================================================
def read_log(path):
    d = pd.read_csv(path, usecols=lambda c: c in USECOLS, low_memory=False, encoding="utf-8-sig")
    notch = d["current_notch"].astype(str).str[:2].replace({"ブレ": "制動"})
    return {"t": d["time"].to_numpy(float), "sec": d["section"].to_numpy(float).astype(int),
            "x": d["position"].to_numpy(float), "v": d["current_speed"].to_numpy(float),
            "notch": notch.to_numpy(), "dw": d["is_dwelling"].to_numpy(float) >= 0.5}


def log_metrics(L, goal):
    """(区間ごとの力行エネルギー, 行ごとの累積エネルギー, 到着時刻{駅}, 発車時刻{駅})。"""
    t, sec, v, notch, dw = L["t"], L["sec"], L["v"], L["notch"], L["dw"]
    n = len(t)
    e, cum, acc = {}, np.zeros(n), 0.0
    if n == 0:
        return e, cum, {}, {}
    # 時計は「発車予定＋出発遅延」から始まり、最初の行は1歩（1秒）進めたあと。最初の歩は止まった状態から
    prev_t, prev_v = t[0] - 1.0, 0.0
    for i in range(n):
        dt = max(0.0, t[i] - prev_t)
        if notch[i] == "力行" and not dw[i] and dt > 0.0:
            de = 0.5 * (power_w(prev_v) + power_w(v[i])) * dt / 3.6e6
            e[int(sec[i])] = e.get(int(sec[i]), 0.0) + de
            acc += de
        cum[i] = acc
        prev_t, prev_v = t[i], v[i]
    arr, dep = {}, {}
    if not dw[0]:
        dep[0] = t[0] - 1.0
    for i in range(n - 1):
        if dw[i] and not dw[i + 1]:
            dep[int(sec[i])] = float(t[i])            # 停車中の section は停車している駅の番号
        if not dw[i] and dw[i + 1]:
            arr[int(sec[i]) + 1] = float(t[i])
    if goal and not dw[-1]:
        arr[len(CFG.STATION_INDICES) - 1] = float(t[-1])
    return e, cum, arr, dep


def case_meta(run_dir, cycle, ci, summary):
    p = os.path.join(run_dir, f"{cycle}_{ci}_meta.json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    return next((s for s in summary if int(s.get("case", -1)) == ci), {})


def result_text(m):
    if m.get("goal"):
        return "到着"
    if m.get("suspended"):
        return "運転見合わせ"
    return "失敗: " + str(m.get("reason") or "不明")


def group_of(desc):
    g = str(desc).split("_")[0]
    return g if g in GROUP_NAMES else "その他"


def case_record(run_dir, cycle, ci, m, std_e, tasc_dir):
    """1ケースの指標（DQN と、あれば TASC 適用後）。"""
    sa, sd = CFG.scheduled_arrival_times(), CFG.scheduled_departure_times()
    goal = bool(m.get("goal"))
    rec = {"cycle": cycle, "case": ci, "desc": m.get("desc", ""), "group": group_of(m.get("desc", "")),
           "説明": rcp.case_caption(ci, m.get("desc", ""), m.get("kw")),     # テストケースの説明（2026-10-29）
           "result": result_text(m), "goal": goal, "suspended": bool(m.get("suspended"))}
    logs = {"DQN": os.path.join(run_dir, f"{cycle}_{ci}.csv")}
    if tasc_dir:
        logs["TASC"] = os.path.join(tasc_dir, f"{cycle}_{ci}_tasc.csv")
    for tag, p in logs.items():
        if not os.path.exists(p):
            continue
        L = read_log(p)
        e, _cum, arr, dep = log_metrics(L, goal)
        done = [k for k in sorted(std_e) if (k + 1) in arr]
        rec[f"完走区間_{tag}"] = "・".join(str(k) for k in done)
        for k in sorted(std_e):
            rec[f"E区間{k}_{tag}"] = round(e.get(k, 0.0), 4)
        rec[f"E合計_{tag}"] = round(sum(e.values()), 4)
        rec[f"E走り切った区間_{tag}"] = round(sum(e.get(k, 0.0) for k in done), 4) if done else np.nan
        rec[f"E標準_{tag}"] = round(sum(std_e[k] for k in done), 4) if done else np.nan
        rec[f"標準比%_{tag}"] = (round((rec[f"E走り切った区間_{tag}"] / rec[f"E標準_{tag}"] - 1.0) * 100.0, 1)
                               if done else np.nan)
        rec[f"白兎着_{tag}"] = round(arr[1] - sa[1], 1) if 1 in arr else np.nan
        rec[f"白兎発_{tag}"] = round(dep[1] - sd[1], 1) if 1 in dep else np.nan
        rec[f"蚕桑着_{tag}"] = round(arr[2] - sa[2], 1) if 2 in arr else np.nan
    return rec


def list_cycles(run_dir):
    """テストが最後まで終わった（まとめの json がある）サイクル。"""
    cs = sorted({int(m.group(1)) for p in glob.glob(os.path.join(run_dir, "*_summary.json"))
                 if (m := re.match(r"(\d+)_summary\.json$", os.path.basename(p)))})
    return cs


def cycle_records(run_dir, cycle, std_e, cases=None, tasc_dir=None):
    sp = os.path.join(run_dir, f"{cycle}_summary.json")
    summary = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else []
    cis = sorted(int(m.group(1)) for p in glob.glob(os.path.join(run_dir, f"{cycle}_*.csv"))
                 if (m := re.match(rf"{cycle}_(\d+)\.csv$", os.path.basename(p))))
    if cases is not None:
        cis = [c for c in cis if c in cases]
    return [case_record(run_dir, cycle, ci, case_meta(run_dir, cycle, ci, summary), std_e, tasc_dir) for ci in cis]


# =============================================================================
# 図
# =============================================================================
def _barh_valid(ax, y, vals, **kw):
    vals = np.asarray(vals, dtype=float)
    ok = ~np.isnan(vals)
    if ok.any():
        ax.barh(np.asarray(y)[ok], vals[ok], **kw)
    elif "label" in kw:
        ax.barh([], [], **kw)


def plot_overview(recs, path, title):
    """テストケースごとの力行エネルギー・標準比・遅延（横棒。上からケースの順）。"""
    rcp.setup_japanese_font()
    n = len(recs)
    has_tasc = any(f"E合計_TASC" in r for r in recs)
    fig, axes = plt.subplots(1, 3, figsize=(21, max(6.5, 0.34 * n + 2.6)), dpi=130, sharey=True,
                             gridspec_kw={"width_ratios": [1.2, 0.9, 1.4]})
    y = np.arange(n)[::-1].astype(float)
    labels = [f"{r['case']:>2d}  {r['desc']}" for r in recs]
    g = lambda key: [r.get(key, np.nan) for r in recs]

    # ① 力行エネルギー（走り切った区間の合計）と標準運転曲線
    ax = axes[0]
    h = 0.36 if has_tasc else 0.6
    _barh_valid(ax, y + (h / 2 if has_tasc else 0.0), g("E走り切った区間_DQN"), height=h, color=COL_DQN, label="DQN")
    if has_tasc:
        _barh_valid(ax, y - h / 2, g("E走り切った区間_TASC"), height=h, color=COL_TASC, label="TASC 適用後")
    es = np.asarray(g("E標準_DQN"), dtype=float)
    ok = ~np.isnan(es)
    ax.scatter(es[ok], y[ok], marker="|", s=320, color=COL_STD, linewidths=2.4, zorder=5,
               label="標準運転曲線（同じ区間）")
    for yi, r in zip(y, recs):
        if not r.get("完走区間_DQN"):
            ax.text(0.01, yi, "区間を走り切っていない", transform=ax.get_yaxis_transform(), va="center",
                    fontsize=7.5, color="0.45")
    ax.set_xlabel("力行エネルギー [kWh]（走り切った区間の合計）")
    ax.set_title("① 力行エネルギー", fontsize=11, loc="left")

    # ② 標準運転曲線との比
    ax = axes[1]
    rD = np.asarray(g("標準比%_DQN"), dtype=float)
    _barh_valid(ax, y + (h / 2 if has_tasc else 0.0), rD, height=h, color=COL_DQN, label="DQN")
    if has_tasc:
        rT = np.asarray(g("標準比%_TASC"), dtype=float)
        _barh_valid(ax, y - h / 2, rT, height=h, color=COL_TASC, label="TASC 適用後")
    for yi, val in zip(y + (h / 2 if has_tasc else 0.0), rD):
        if not np.isnan(val):
            ax.text(val, yi, f" {val:+.0f}%", va="center", ha="left" if val >= 0 else "right", fontsize=6.8, color="0.2")
    ax.axvline(0, color="0.3", lw=1)
    ax.set_xlabel("標準運転曲線との比 [%]（走り切った区間）")
    ax.set_title("② エネルギーの標準比", fontsize=11, loc="left")

    # ③ 遅延（白兎の到着・発車、蚕桑の到着）
    ax = axes[2]
    hh = 0.26
    for j, (key, col) in enumerate(DELAY_KEYS):
        _barh_valid(ax, y + (1 - j) * hh, g(f"{key}_DQN"), height=hh, color=col, label=f"{key}（DQN）")
    if has_tasc:
        tv = np.asarray(g("蚕桑着_TASC"), dtype=float)
        ok = ~np.isnan(tv)
        ax.scatter(tv[ok], (y - hh)[ok], marker="D", s=16, color=COL_TASC, zorder=5, label="蚕桑着（TASC 適用後）")
    for yi, r in zip(y, recs):
        if not r["goal"]:
            ax.text(0.99, yi, r["result"][:28], transform=ax.get_yaxis_transform(), va="center", ha="right",
                    fontsize=7.5, color="#b2182b" if r["result"].startswith("失敗") else "0.35")
    ax.axvline(0, color="0.3", lw=1)
    ax.set_xlabel("標準ダイヤからの遅延 [秒]（白兎 着180・発210、蚕桑 着340）")
    ax.set_title("③ 遅延", fontsize=11, loc="left")

    # テストの種類の境目
    for i in range(1, n):
        if recs[i]["group"] != recs[i - 1]["group"]:
            for a in axes:
                a.axhline(y[i] + 0.5, color="0.75", lw=0.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_ylim(-0.7, n - 0.3)
    for a in axes:
        a.grid(axis="x", ls="--", alpha=0.45)
        a.set_axisbelow(True)
        a.margins(x=0.08)
        # 凡例は段の上（題の右）に出す（段の中だと最後のケースの棒に重なる）
        a.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4, fontsize=7.5, frameon=False,
                 handlelength=1.4, columnspacing=1.0)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path); plt.close(fig)
    print(f"[保存] {path}")


def plot_profile(path, title, std_prof, std_e, logs, caption=None):
    """位置ごとの速度と累積の力行エネルギー（標準運転曲線・DQN・TASC 適用後）。logs = [(名前, 色, L, 累積)]。
    caption に文字列を渡すと、図の一番下にテストケースの説明を書く（rcp.case_caption。2026-10-29）"""
    rcp.setup_japanese_font()
    cap_h = rcp.CAPTION_H_IN if caption else 0.0
    fig_h = 8.5 + cap_h
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, fig_h), dpi=140, sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})
    a1.plot(std_prof["x"], std_prof["v"], color=COL_STD, ls="--", lw=1.3, label="標準運転曲線")
    a2.plot(std_prof["x"], std_prof["e"], color=COL_STD, ls="--", lw=1.3,
            label=f"標準運転曲線（合計 {sum(std_e.values()):.3f} kWh）")
    for name, col, L, cum in logs:
        run = ~L["dw"]
        a1.plot(L["x"][run], L["v"][run], color=col, lw=1.3, label=name)
        a2.plot(L["x"], cum, color=col, lw=1.5, label=f"{name}（合計 {cum[-1]:.3f} kWh）")
    _station_lines((a1, a2))
    a1.set_ylabel("速度 [km/h]"); a1.set_ylim(0, 80); a1.grid(alpha=0.3); a1.legend(loc="lower right")
    a2.set_ylabel("累積の力行エネルギー [kWh]"); a2.set_xlabel("位置 [km]"); a2.grid(alpha=0.3); a2.legend(loc="upper left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, cap_h / fig_h, 1, 1.0 - 0.045 * 8.5 / fig_h))
    rcp.draw_caption(fig, caption, fig_h)
    fig.savefig(path); plt.close(fig)
    print(f"[保存] {path}")


def plot_progress(df, path, has_tasc):
    """サイクルごとの到着数・エネルギーの標準比・蚕桑の遅延（テストの種類ごと＋全体）。"""
    rcp.setup_japanese_font()
    cycles = sorted(df["cycle"].unique())
    groups = [g for g in GROUP_NAMES if g in set(df["group"])] + (["その他"] if (df["group"] == "その他").any() else [])
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), dpi=130, sharex=True)

    def series(sub, kind):
        out = []
        for c in cycles:
            s = sub[sub["cycle"] == c]
            if kind == "arrive":
                out.append((s["goal"] | s["suspended"]).mean() * 100.0 if len(s) else np.nan)
            elif kind == "ratio":
                v = s.loc[s["goal"], "標準比%_DQN"].dropna()
                out.append(v.mean() if len(v) else np.nan)
            elif kind == "ratio_tasc":
                v = s.loc[s["goal"], "標準比%_TASC"].dropna() if "標準比%_TASC" in s else pd.Series(dtype=float)
                out.append(v.mean() if len(v) else np.nan)
            else:
                v = s.loc[s["goal"], "蚕桑着_DQN"].dropna()
                out.append(v.mean() if len(v) else np.nan)
        return out

    for gi, gname in enumerate(groups):
        sub = df[df["group"] == gname]
        lab = f"{gname} {GROUP_NAMES.get(gname, '')}（{sub['case'].nunique()}ケース）"
        col = GROUP_COLORS[gi % len(GROUP_COLORS)]
        for ax, kind in zip(axes, ("arrive", "ratio", "delay")):
            ax.plot(cycles, series(sub, kind), color=col, lw=1.2, marker="o", ms=2.5, label=lab)
    for ax, kind in zip(axes, ("arrive", "ratio", "delay")):
        ax.plot(cycles, series(df, kind), color="#111111", lw=2.6, label="全体")
    if has_tasc and "標準比%_TASC" in df:
        axes[1].plot(cycles, series(df, "ratio_tasc"), color=COL_TASC, lw=2.0, ls="--", marker="D", ms=5,
                     label="全体（TASC 適用後。後処理したサイクルだけ）")
    axes[0].set_ylabel("到着した割合 [%]\n（運転見合わせを含む）"); axes[0].set_ylim(-3, 103)
    axes[1].set_ylabel("力行エネルギーの標準比 [%]\n（蚕桑に着いたケースの平均）"); axes[1].axhline(0, color="0.4", lw=1)
    axes[2].set_ylabel("蚕桑の到着の遅延 [秒]\n（着いたケースの平均）"); axes[2].axhline(0, color="0.4", lw=1)
    axes[2].set_xlabel("サイクル")
    for ax in axes:
        ax.grid(alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=8, ncol=2)
    axes[0].set_title("学習の推移: 到着・力行エネルギー・遅延（テストの種類ごと）", fontsize=12)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    print(f"[保存] {path}")


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="DQN のテスト走行の力行エネルギーと遅延を、TASC 適用後・標準運転曲線と並べて可視化する")
    ap.add_argument("run", nargs="?", help="学習フォルダ（例: data_ymulti/20261022153520_split）")
    ap.add_argument("cycle", nargs="?", type=int, help="サイクル（省略時は最新）")
    ap.add_argument("--cycles", nargs="*", type=int, default=None, help="学習の推移に使うサイクル（最後のものを一覧の図にする）")
    ap.add_argument("--every", type=int, default=None, help="この間隔のサイクルと最新で学習の推移を描く")
    ap.add_argument("--cases", nargs="*", type=int, default=None, help="使うテストケース（既定は全部）")
    ap.add_argument("--profile", nargs="*", type=int, default=None,
                    help="位置ごとの累積エネルギーを描くケース（既定 0＝Sim1_Normal。空で描かない）")
    ap.add_argument("--apply-tasc", action="store_true",
                    help="一覧の図のサイクルで TASC の後処理（apply_tasc_to_runcurve_ymulti）が無ければ先に回す")
    ap.add_argument("--no-tasc", action="store_true", help="TASC 適用後の走行を読まない")
    ap.add_argument("--out", default=None, help="出力先（既定: <run>/エネルギーと遅延）")
    ap.add_argument("--standard-only", action="store_true", help="標準運転曲線のエネルギーの図だけを standard_curve_ymulti/ に出す")
    a = ap.parse_args()

    std_e, std_prof = load_standard()
    print("標準運転曲線の力行エネルギー: " + " / ".join(
        f"区間{k}（{station_name(k)}→{station_name(k + 1)}）{v:.3f} kWh" for k, v in sorted(std_e.items()))
          + f" / 合計 {sum(std_e.values()):.3f} kWh")
    if a.standard_only:
        plot_standard(std_e, std_prof, os.path.join(CFG.STANDARD_CURVE_DIR, "標準運転曲線のエネルギー.png"))
        return
    if not a.run:
        ap.error("学習フォルダを指定してください（標準運転曲線だけなら --standard-only）")
    run_dir = a.run.rstrip("/\\")
    avail = list_cycles(run_dir)
    if not avail:
        raise SystemExit(f"テストのまとめ（<cycle>_summary.json）が見つかりません: {run_dir}")
    if a.cycles:
        cycles = sorted(c for c in a.cycles if c in avail)
    elif a.every:
        cycles = sorted({c for c in avail if c % a.every == 0} | {avail[-1]})
    else:
        cycles = [a.cycle if a.cycle is not None else avail[-1]]
    if not cycles:
        raise SystemExit(f"選んだサイクルのテストがありません（ある: {avail[:5]}…{avail[-3:]}）")
    main_cycle = a.cycle if (a.cycle is not None and a.cycle in avail) else cycles[-1]
    out_dir = a.out or os.path.join(run_dir, OUT_NAME)
    os.makedirs(out_dir, exist_ok=True)
    cases = set(a.cases) if a.cases is not None else None

    # --- TASC 適用後の走行 ---
    tasc_dir = None if a.no_tasc else os.path.join(run_dir, TASC_DIR)
    if tasc_dir and a.apply_tasc and not os.path.exists(os.path.join(tasc_dir, f"{main_cycle}_summary_tasc.json")):
        import apply_tasc_to_runcurve_ymulti as TASC
        print(f"[TASC] cycle {main_cycle} の後処理を回します（→ {tasc_dir}）")
        os.makedirs(tasc_dir, exist_ok=True)
        TASC.process_cycle(run_dir, main_cycle, cases, tasc_dir, quiet=True)
    if tasc_dir and not glob.glob(os.path.join(tasc_dir, f"{main_cycle}_*_tasc.csv")):
        print(f"[注意] cycle {main_cycle} の TASC 適用後の走行がありません。並べるには先に"
              f" uv run python apply_tasc_to_runcurve_ymulti.py {run_dir} {main_cycle}（または --apply-tasc）")

    # --- 一覧の図（1サイクル） ---
    recs = cycle_records(run_dir, main_cycle, std_e, cases, tasc_dir)
    df = pd.DataFrame(recs)
    csv_path = os.path.join(out_dir, f"{main_cycle}_エネルギーと遅延.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[保存] {csv_path}")
    n_goal = int(df["goal"].sum())
    ok = df[df["goal"]]
    head = (f"{os.path.basename(run_dir)} cycle {main_cycle} / {len(df)}ケース中 蚕桑に到着 {n_goal}・運転見合わせ "
            f"{int(df['suspended'].sum())}・失敗 {int((~df['goal'] & ~df['suspended']).sum())}")
    if len(ok):
        head += (f" / 着いたケースの力行エネルギーの標準比 平均 {ok['標準比%_DQN'].mean():+.1f}%"
                 + (f"（TASC 適用後 {ok['標準比%_TASC'].mean():+.1f}%）" if "標準比%_TASC" in ok and ok["標準比%_TASC"].notna().any() else "")
                 + f"・蚕桑の遅延 平均 {ok['蚕桑着_DQN'].mean():+.1f}秒")
    plot_overview(recs, os.path.join(out_dir, f"{main_cycle}_エネルギーと遅延.png"), head)
    print("\n" + head)
    cols = ["case", "desc", "result", "E走り切った区間_DQN", "E標準_DQN", "標準比%_DQN", "白兎着_DQN", "白兎発_DQN", "蚕桑着_DQN"]
    if "標準比%_TASC" in df:
        cols += ["標準比%_TASC", "蚕桑着_TASC"]
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(df[[c for c in cols if c in df]].to_string(index=False))

    # --- 位置ごとの累積エネルギー ---
    prof_cases = [0] if a.profile is None else a.profile
    for ci in prof_cases:
        r = next((x for x in recs if x["case"] == ci), None)
        p = os.path.join(run_dir, f"{main_cycle}_{ci}.csv")
        if r is None or not os.path.exists(p):
            print(f"[注意] ケース {ci} の走行ログがありません")
            continue
        logs = []
        L = read_log(p)
        _e, cum, _a, _d = log_metrics(L, r["goal"])
        logs.append(("DQN", COL_DQN, L, cum))
        pt = os.path.join(tasc_dir, f"{main_cycle}_{ci}_tasc.csv") if tasc_dir else None
        if pt and os.path.exists(pt):
            LT = read_log(pt)
            _e, cumT, _a, _d = log_metrics(LT, r["goal"])
            logs.append(("TASC 適用後", COL_TASC, LT, cumT))
        ttl = (f"{r['desc']}（cycle {main_cycle}・ケース{ci}）/ {r['result']} / 標準比 "
               + ("—" if np.isnan(r.get("標準比%_DQN", np.nan)) else f"{r['標準比%_DQN']:+.1f}%")
               + " / 蚕桑の遅延 " + ("—" if np.isnan(r.get("蚕桑着_DQN", np.nan)) else f"{r['蚕桑着_DQN']:+.0f}秒"))
        plot_profile(os.path.join(out_dir, f"{main_cycle}_{ci}_エネルギーの推移.png"), ttl, std_prof, std_e, logs,
                     caption=r.get("説明"))

    # --- 標準運転曲線のエネルギー ---
    plot_standard(std_e, std_prof, os.path.join(out_dir, "標準運転曲線のエネルギー.png"))

    # --- 学習の推移（サイクルが2つ以上） ---
    if len(cycles) >= 2:
        print(f"\n学習の推移: {len(cycles)} サイクル（{cycles[0]}〜{cycles[-1]}）を読みます")
        allr = []
        for c in cycles:
            td = tasc_dir if (tasc_dir and os.path.exists(os.path.join(tasc_dir, f"{c}_summary_tasc.json"))) else None
            allr += cycle_records(run_dir, c, std_e, cases, td)
        dfa = pd.DataFrame(allr)
        p = os.path.join(out_dir, "学習の推移_エネルギーと遅延.csv")
        dfa.to_csv(p, index=False, encoding="utf-8-sig")
        print(f"[保存] {p}")
        plot_progress(dfa, os.path.join(out_dir, "学習の推移_エネルギーと遅延.png"),
                      has_tasc=bool("標準比%_TASC" in dfa and dfa["標準比%_TASC"].notna().any()))


if __name__ == "__main__":
    main()
