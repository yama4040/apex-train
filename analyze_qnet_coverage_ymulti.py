# -*- coding: utf-8 -*-
"""
複数駅間版（`apex_ymulti_split.py`）の Q網の「埋まり具合」と学習状況を調べる（2026-10-15）。

単一区間版 `analyze_qnet_coverage.py` は入力25次元・出力3の `model.QNetwork` 専用で、この系統
（走行用 58次元→3行動・停車用 58次元→2行動）には使えないので別に作った。表形式のQ学習ではないので
文字どおりのテーブルは無い。代わりに次の4つを見る。

    ① 位置×速度の格子（区間ごと）
       標準運転曲線どおりに走ったときの各位置の状態を保存し、**速度だけを置き換えて** Q網に入れる。
       速度以外（時刻・遅延・直前のノッチ・先行や後続の有無など）は、指定したシナリオ（既定は先行・後続・遅延なし）を
       標準運転で走ったときの値になる。
         貪欲な行動 … 禁止された行動を除いた argmax（テストと同じ選び方）
         行動間の差 … 1番目と2番目の Q の差。0に近い所は行動を見分けられていない（＝埋まっていない）
         最大Q      … 発散・過大評価がないか
       テスト走行（その回の全ケース）で通った点と、v_std・制限速度・制動曲線・加速区間の終わりを重ねる。
    ② テスト走行の各歩の行動間の差（走行フェーズ・モードごと。テストのCSVに記録された Q 値から）
    ③ 駅停車中の Q(発車) − Q(待機) の推移（停車したケースごと）
    ④ 学習の推移（history.csv：テストの到達数・合計報酬・通常運転の報酬）

使い方:
    uv run python analyze_qnet_coverage_ymulti.py data_ymulti/<run>            # 重みのある最新のサイクル
    uv run python analyze_qnet_coverage_ymulti.py data_ymulti/<run> 18500
    uv run python analyze_qnet_coverage_ymulti.py data_ymulti/<run> 18500 --scenario Sim2_EgoDelay30s
出力は data_ymulti/<run>/Q網の分析/ 。
"""
import argparse
import contextlib
import glob
import io
import json
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, LogNorm

import config_ymulti as CFG
import reward_features_ymulti as rf
import runcurve_plot_ymulti as rcp
import check_reward_sanity_ymulti as CK
from brake_curve_ymulti import get_brake_curve
from environment_ymulti import EnvironmentYMulti

# --- 色（dataviz の既定パレット。先頭3色は全組み合わせで色覚の差の検証済み）---
SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
NOTCH_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]          # 惰行・力行・制動（固定の順）
NOTCH_NAMES = ["惰行", "力行", "制動"]
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
ORANGE_RAMP = ["#fde3d6", "#f7b99d", "#f08e64", "#eb6834", "#c4501f", "#943c16", "#682a10"]
SCENARIOS = {"Sim1_Normal": {}, "Sim2_EgoDelay30s": {"delay": 30.0}, "Sim2_EgoDelay15s": {"delay": 15.0}}
OWN_CASE = {"Sim1_Normal": 0, "Sim2_EgoDelay15s": 1, "Sim2_EgoDelay30s": 2}    # テストケースの番号（apex_ymulti.build_test_cases の順）
GAP_SMALL = 0.1          # 行動間の差がこれ未満なら「見分けられていない」とみなす


def run_num_states(run_dir):
    """学習した観測の次元数（run_config.json の num_states。無ければ58）。

    【2026-10-20】観測は v8 で58→59次元（ダイヤの発車時刻までの残りを末尾に足した）。末尾に足したので、
    58次元の旧い学習結果は観測の先頭58次元を渡せば今までどおり読める。
    """
    p = os.path.join(run_dir, "run_config.json")
    if os.path.exists(p):
        return int(json.load(open(p, encoding="utf-8")).get("num_states", 58))
    return 58


def load_nets(run_dir, cycle):
    import tensorflow as tf
    from model_ymulti import QNetworkN
    n = run_num_states(run_dir)
    qrun, qdw = QNetworkN(n, 3), QNetworkN(n, 2)
    for net in (qrun, qdw):
        net(tf.zeros((1, n)))
    qrun.load_weights(os.path.join(run_dir, f"{cycle}.weights.h5"))
    qdw.load_weights(os.path.join(run_dir, f"{cycle}_dwell.weights.h5"))
    return qrun, qdw


def standard_snapshots(env, kw):
    """標準運転曲線どおりに走り、走行中の各歩の (区間, 位置, 保存) を集める。"""
    env.reset(**kw)
    st, out = {}, []
    pol = CK.exact_standard()
    for _ in range(5000):
        if not env.is_dwelling:
            out.append((env.section, env.position, env.snapshot()))
        a = pol(env, st) if not env.is_dwelling else CK.follow()(env, st)
        if env.is_dwelling:
            st = {}
        if env.forbidden_action[a]:
            a = CK.B if not env.forbidden_action[CK.B] else [i for i in range(3) if not env.forbidden_action[i]][0]
        _, _r, done = env.step(a)
        if done:
            break
    return out


def grid_states(env, snaps, section, n_pos=110, speeds=np.arange(0, 77, 1.0)):
    """区間の位置×速度の格子の観測と禁止行動。"""
    xs = [(p, s) for sec, p, s in snaps if sec == section]
    pos_all = np.array([p for p, _ in xs])
    start, end = pos_all.min(), env.stations[section + 1]["position"]
    grid_x = np.linspace(start + 0.002, end - 0.003, n_pos)
    obs, forb, gx, gv = [], [], [], []
    for x in grid_x:
        i = int(np.searchsorted(pos_all, x, side="right")) - 1
        p, snap = xs[max(i, 0)]
        for v in speeds:
            env.restore(snap)
            env.train.set_states(float(v), env.train.position)
            raw = env._build_raw_state(env.pre_action)
            env.last_raw_state = raw
            obs.append(np.asarray(env.normalized_state, dtype=np.float32))
            forb.append(np.asarray(env.forbidden_action, dtype=bool))
            gx.append(env.train.position)
            gv.append(v)
    return grid_x, speeds, np.stack(obs), np.stack(forb), np.array(gx), np.array(gv)


def q_summary(q, forb):
    """禁止を除いた argmax・1番目と2番目の差・最大値。"""
    m = np.where(forb, -np.inf, q)
    best = np.argmax(m, axis=1)
    s = np.sort(m, axis=1)
    top1, top2 = s[:, -1], s[:, -2]
    gap = np.where(np.isfinite(top2), top1 - top2, np.nan)
    return best, gap, np.where(np.isfinite(top1), top1, np.nan)


def visited(run_dir, cycle):
    """その回のテスト走行（全ケース）で通った走行中の状態。"""
    rows = []
    for p in glob.glob(os.path.join(run_dir, f"{cycle}_*.csv")):
        if not re.match(rf".*/{cycle}_\d+\.csv$", p):
            continue
        d = pd.read_csv(p, low_memory=False)
        d = d[pd.to_numeric(d["is_dwelling"], errors="coerce").fillna(0) < 0.5]
        d["case"] = int(re.match(rf".*/{cycle}_(\d+)\.csv$", p).group(1))
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def plot_section(path, section, env, grid_x, speeds, best, gap, maxq, forb_all, vis, title, own_case):
    nx, nv = len(grid_x), len(speeds)
    B = best.reshape(nx, nv).T.astype(float)
    B[forb_all.reshape(nx, nv, 3).all(axis=2).T] = np.nan
    G = gap.reshape(nx, nv).T
    M = maxq.reshape(nx, nv).T
    xs = grid_x
    st0 = env.stations[section]["position"]
    arr = env.stations[section + 1]["position"]
    xr = np.linspace(xs[0], xs[-1], 300)
    vstd = [env.v_std_table.v_std(section, x) for x in xr]
    bc = get_brake_curve(arr)
    brake = [min(bc.speed_at(x), 80.0) for x in xr]
    acc_end = rf.std_accel_end(section)
    fig, axes = plt.subplots(3, 1, figsize=(11, 12.5), sharex=True, facecolor=SURFACE)
    ext = [xs[0], xs[-1], speeds[0] - 0.5, speeds[-1] + 0.5]
    panels = [("Q網が選ぶノッチ（禁止された行動を除いた最大）", B, ListedColormap(NOTCH_COLORS), dict(vmin=-0.5, vmax=2.5)),
              ("行動間の差（1番目と2番目の Q の差・対数目盛。薄いほど行動を見分けられていない）", G,
               LinearSegmentedColormap.from_list("blue", BLUE_RAMP), dict(norm=LogNorm(vmin=0.01, vmax=max(np.nanmax(G), 0.02)))),
              ("最大Q（その状態からの割引収益の見積もり）", M, LinearSegmentedColormap.from_list("orange", ORANGE_RAMP),
               dict(vmin=np.nanpercentile(M, 1), vmax=np.nanpercentile(M, 99)))]
    for ax, (ttl, Z, cmap, kw) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        im = ax.imshow(Z, origin="lower", aspect="auto", extent=ext, cmap=cmap, interpolation="nearest", **kw)
        if ttl.startswith("Q網が選ぶ"):
            cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[0, 1, 2])
            cb.ax.set_yticklabels(NOTCH_NAMES)
            ax.legend(handles=[plt.Line2D([], [], color=INK, lw=2, label="v_std（標準運転曲線）"),
                               plt.Line2D([], [], color=INK2, lw=1.5, ls="--", label="制動曲線"),
                               plt.Line2D([], [], color=INK, lw=2.2, ls=":", label=f"このシナリオのテスト走行（ケース{own_case}）"),
                               plt.Line2D([], [], color="white", marker="o", ls="", markeredgecolor=INK, ms=4,
                                          label="ほかのケースのテスト走行")],
                      loc="lower left", fontsize=8, framealpha=0.9)
        else:
            cb = fig.colorbar(im, ax=ax, pad=0.01)
        cb.ax.tick_params(labelsize=8, colors=INK2)
        ax.plot(xr, vstd, color=INK, lw=2)
        ax.plot(xr, brake, color=INK2, lw=1.5, ls="--")
        ax.axhline(70.0, color=INK2, lw=1, ls=":")
        if acc_end > 0:
            ax.axvline(acc_end, color=INK2, lw=1, ls="-.")
            ax.text(acc_end, speeds[-1] - 2, " 加速区間の終わり", fontsize=8, color=INK2, va="top")
        if len(vis):
            s = vis[(vis["section"] == section) & (vis["case"] != own_case)]
            ax.scatter(s["position"], s["current_speed"], s=3, c="white", edgecolors=INK, linewidths=0.3, alpha=0.5)
            o = vis[(vis["section"] == section) & (vis["case"] == own_case)]
            ax.plot(o["position"], o["current_speed"], color=INK, lw=2.2, ls=":")
        ax.set_ylim(speeds[0] - 0.5, speeds[-1] + 0.5)
        ax.set_ylabel("速度 [km/h]", color=INK2)
        ax.set_title(ttl, fontsize=10, color=INK, loc="left")
        ax.tick_params(colors=INK2, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(MUTED)
    axes[-1].set_xlabel("位置 [km]", color=INK2)
    fig.suptitle(title, fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_learning(path, hist):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, facecolor=SURFACE)
    items = [("テストで到着したケース数（38ケース中）", "n_goal"), ("テストの合計報酬（38ケース）", "score"),
             ("通常運転ケース（Sim1）の報酬", "tc0")]
    for ax, (ttl, c) in zip(axes, items):
        ax.set_facecolor(SURFACE)
        ax.plot(hist["cycle"], hist[c], color="#9ec5f4", lw=1)
        ax.plot(hist["cycle"], hist[c].rolling(10, min_periods=1).mean(), color="#2a78d6", lw=2)
        ax.set_title(ttl + "（細線: 各回・太線: 10回の移動平均）", fontsize=10, color=INK, loc="left")
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(color="#e8e7e3", lw=0.6)
        for sp in ax.spines.values():
            sp.set_color(MUTED)
    axes[-1].set_xlabel("サイクル", color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_dwell(path, run_dir, cycle):
    """白兎・起点駅での停車中の Q(発車) − Q(待機)（テストのCSVの q_acceleration・q_deceleration）。"""
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    n = 0
    metas = {int(re.match(rf".*/{cycle}_(\d+)_meta\.json$", p).group(1)): json.load(open(p, encoding="utf-8"))
             for p in glob.glob(os.path.join(run_dir, f"{cycle}_*_meta.json"))}
    for ci in sorted(metas):
        p = os.path.join(run_dir, f"{cycle}_{ci}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, low_memory=False)
        isd = pd.to_numeric(d["is_dwelling"], errors="coerce").fillna(0).values >= 0.5
        blk = np.cumsum(np.r_[True, isd[1:] != isd[:-1]])
        for b in np.unique(blk[isd]):
            dw = d[(blk == b) & isd]
            if len(dw) < 2:
                continue
            diff = pd.to_numeric(dw["q_acceleration"], errors="coerce") - pd.to_numeric(dw["q_deceleration"], errors="coerce")
            ax.plot(pd.to_numeric(dw["dwell_elapsed"], errors="coerce"), diff, lw=1.2, alpha=0.75, color="#6da7ec")
            n += 1
    ax.axhline(0, color=INK, lw=1)
    ax.axvline(CFG.STD_DWELL, color=INK2, lw=1, ls="--")
    ax.text(CFG.STD_DWELL, ax.get_ylim()[1], " 標準停車30秒", fontsize=8, color=INK2, va="top")
    ax.set_xlabel("停車してからの経過 [秒]", color=INK2)
    ax.set_ylabel("Q(発車) − Q(待機)", color=INK2)
    ax.set_title(f"駅停車中の発車と待機の差（{n} 回の停車。正なら発車を選ぶ）", fontsize=10, color=INK, loc="left")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color="#e8e7e3", lw=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def trajectory_gaps(vis):
    """テスト走行の各歩の行動間の差（記録された Q 値から。禁止の情報は無いので3つの Q をそのまま比べる）。"""
    q = vis[["q_coasting", "q_acceleration", "q_deceleration"]].apply(pd.to_numeric, errors="coerce").values
    s = np.sort(q, axis=1)
    vis = vis.assign(gap=s[:, -1] - s[:, -2], phase_s=vis["phase"].astype(str).str[:6])
    t = vis.groupby(["section", "phase_s"]).agg(歩=("gap", "size"), 差の中央=("gap", "median"),
                                               差が小さい割合=("gap", lambda x: (x < GAP_SMALL).mean())).round(3)
    return t


def main():
    ap = argparse.ArgumentParser(description="複数駅間版の Q網の埋まり具合と学習状況を調べる")
    ap.add_argument("run")
    ap.add_argument("cycle", nargs="?", type=int, default=None)
    ap.add_argument("--scenario", default="Sim1_Normal", choices=list(SCENARIOS))
    a = ap.parse_args()
    run = a.run.rstrip("/")
    cycles = sorted(int(re.match(r".*/(\d+)\.weights\.h5$", p).group(1)) for p in glob.glob(os.path.join(run, "*.weights.h5"))
                    if re.match(r".*/\d+\.weights\.h5$", p))
    tests = {int(re.match(r".*/(\d+)_summary\.json$", p).group(1)) for p in glob.glob(os.path.join(run, "*_summary.json"))}
    cycle = a.cycle if a.cycle is not None else max(c for c in cycles if c in tests)
    out = os.path.join(run, "Q網の分析")
    os.makedirs(out, exist_ok=True)
    rcp.setup_japanese_font()

    stop_mode = "precise"            # 2026-10-16〜の run_config.json には停止のモードがある（無ければ従来の precise）
    cfg_path = os.path.join(run, "run_config.json")
    if os.path.exists(cfg_path):
        stop_mode = json.load(open(cfg_path, encoding="utf-8")).get("stop_mode", "precise")
    with contextlib.redirect_stdout(io.StringIO()):
        # 【2026-10-23】長い停車の観測（63次元）で学習した run は、環境も同じ観測で作る
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=stop_mode,
                                long_dwell_obs=run_num_states(run) > EnvironmentYMulti.NUM_STATES)
    qrun, _qdw = load_nets(run, cycle)
    vis = visited(run, cycle)
    snaps = standard_snapshots(env, SCENARIOS[a.scenario])
    print(f"{run} の {cycle} 回目の重み・シナリオ {a.scenario}")
    for sec in (0, 1):
        gx_, sp, obs, forb, px, pv = grid_states(env, snaps, sec)
        q = qrun(obs[:, :run_num_states(run)]).numpy()      # 旧い学習結果（58次元）は先頭だけ渡す
        best, gap, maxq = q_summary(q, forb)
        name = f"{CFG.STATION_NAMES_JA.get(CFG.STATION_INDICES[sec], sec)}→{CFG.STATION_NAMES_JA.get(CFG.STATION_INDICES[sec + 1], sec + 1)}"
        path = os.path.join(out, f"q_section{sec}_{cycle}_{a.scenario}.png")
        plot_section(path, sec, env, gx_, sp, best, gap, maxq, forb, vis,
                     f"区間{sec}（{name}）・{cycle} 回目の走行用Q網・{a.scenario} を標準運転で走った状態で速度だけを変えた格子",
                     OWN_CASE[a.scenario])
        # 数値のまとめ: テストで通った点の近く（同じ格子の点）とそれ以外
        near = np.zeros(len(px), dtype=bool)
        if len(vis):
            s = vis[vis["section"] == sec]
            for x, v in zip(s["position"].values, s["current_speed"].values):
                near |= (np.abs(px - x) < (gx_[1] - gx_[0]) * 0.6) & (np.abs(pv - v) < 1.0)
        ok = ~np.isnan(gap)
        print(f"  区間{sec}: 格子 {len(px)} 点・行動間の差が {GAP_SMALL} 未満の割合 全体 {np.mean(gap[ok] < GAP_SMALL)*100:.0f}%"
              f"（テストで通った点の近く {np.mean(gap[ok & near] < GAP_SMALL)*100 if (ok & near).any() else float('nan'):.0f}%・"
              f"それ以外 {np.mean(gap[ok & ~near] < GAP_SMALL)*100:.0f}%）・差の中央 通った点の近く {np.nanmedian(gap[near]) if near.any() else float('nan'):.2f}"
              f"・それ以外 {np.nanmedian(gap[~near]):.2f}・最大Q {np.nanmin(maxq):.1f}〜{np.nanmax(maxq):.1f}")
        print(f"     → {path}")
    if len(vis):
        print("\n■ テスト走行の各歩の行動間の差（記録された Q 値から）")
        print(trajectory_gaps(vis).to_string())
    pd_path = os.path.join(out, f"q_dwell_{cycle}.png")
    plot_dwell(pd_path, run, cycle)
    print(f"\n→ {pd_path}")
    hp = os.path.join(run, "history.csv")
    if os.path.exists(hp):
        hist = pd.read_csv(hp, header=None, names=["cycle", "score", "n_goal", "tc0", "train_goal", "train_rew", "full", "arrive", "depart"])
        lp = os.path.join(out, "learning_curve.png")
        plot_learning(lp, hist)
        print(f"→ {lp}")


if __name__ == "__main__":
    main()
