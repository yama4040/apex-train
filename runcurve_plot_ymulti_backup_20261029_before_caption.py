# -*- coding: utf-8 -*-
"""
複数駅間版（羽前成田→白兎→蚕桑）の運転曲線・ダイアグラム描画。

既存 `runcurve_plot.py`（apex2.py と apply_tasc_to_runcurve.py が共有）は**一切変更しない**。
複数駅間版は「2区間を通しで描く」「駅停車の区間をダイアグラム上に示す」「標準運転曲線を重ねる」
という要件が増えるため別モジュールにする。

`apex_ymulti.py` の Tester と、学習後の後処理スクリプトが共有して同一書式を保つ。
"""
import os
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import config_ymulti as CFG

# 運転モード → 運転曲線の色
MODE_COLORS = {"normal": "red", "delay_recovery": "green", "anti_mid_stop": "orange",
               "spacing": "purple", "hold_at_station": "black"}
MODE_LABELS = {"normal": "Normal", "delay_recovery": "DelayRecovery",
               "anti_mid_stop": "AntiMidStop", "spacing": "Spacing",
               "hold_at_station": "HoldAtStation"}

# 描画用のモード判定に使う遅延の閾値[秒]
DISPLAY_DELAY_TOL = 10.0


def display_modes(modes, total_delays, tol=DISPLAY_DELAY_TOL):
    """**描画専用**のモード列を作る。

    【2026-10-13】テストとTASCの後処理の図は、実際に適用されたモードで塗るようにしたので、この関数は使っていない
    （利用者の判断。遅延10秒以上を緑に塗り替えると、間隔調整〔紫〕など実際のモードが図から見えなくなっていた）。

    `decide_mode()` は「どの基準で評価するか」を決める制御用の値で、
    2026-09-12 の対策Aから**次駅への減速フェーズでは遅延していても normal を返す**
    （減速局面で力行を高評価にすると駅を通過するため）。
    そのため運転曲線の色も赤になり、「44秒遅れているのに赤」という見た目になっていた。

    色は「いま遅延しているか」という**状態**を表すべきなので、ここでは
    `total_delay` が `tol` 秒以上なら delay_recovery（緑）として塗る。
    **報酬・観測・プロンプトには一切影響しない**（描画だけの読み替え）。

    停車中（hold_at_station）と駅間停車防止（anti_mid_stop）はそのまま残す。
    """
    out = []
    for m, d in zip(modes, total_delays):
        if m in ("hold_at_station", "anti_mid_stop"):
            out.append(m)
        elif d is not None and float(d) >= tol:
            out.append("delay_recovery")
        else:
            out.append(m)
    return out

_JP_FONTS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/mnt/c/Windows/Fonts/meiryo.ttc",
    "/mnt/c/Windows/Fonts/YuGothR.ttc",
    "/mnt/c/Windows/Fonts/msgothic.ttc",
]
_JP_READY = None


def setup_japanese_font():
    """日本語フォントを設定する。見つからなければ False（英語表記へフォールバック）。"""
    global _JP_READY
    if _JP_READY is not None:
        return _JP_READY
    for p in _JP_FONTS:
        if not os.path.exists(p):
            continue
        try:
            font_manager.fontManager.addfont(p)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
            plt.rcParams["axes.unicode_minus"] = False
            _JP_READY = True
            return True
        except Exception:
            continue
    _JP_READY = False
    return False


def _v_std_curves():
    """標準運転曲線（位置→速度）を区間ごとに読む。無ければ None。"""
    import csv
    out = []
    for k in range(len(CFG.RUNNING_TIMES)):
        path = os.path.join(CFG.STANDARD_CURVE_DIR, f"v_std_{CFG.STATION_INDICES[k]}.csv")
        if not os.path.exists(path):
            return None
        xs, vs = [], []
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                xs.append(float(r["position"]))
                vs.append(float(r["v_std"]))
        out.append((xs, vs))
    return out


def plot_run_curve(path, positions, speeds, modes, station_positions, limit_sections,
                   title="", forward_positions=None, show_std=True,
                   compare=None, compare_label=None, footer=None):
    """運転曲線（位置-速度）を描く。連続する同一モードをまとめて色分けする。

    compare に (positions, speeds) を渡すと灰色の破線で重ね描きする
    （TASC上書き前の元曲線を比較表示するため）。
    footer に文字列のリストを渡すと、グラフの下に等幅で1行ずつ並べる（走行指標の併記用）。
    """
    jp = setup_japanese_font()
    n_foot = len(footer) if footer else 0
    # 下部に指標を並べるぶんだけ図を縦に伸ばす（1行あたり約0.26インチ）
    fig_h = 7.0 + (0.34 + 0.26 * n_foot if n_foot else 0.0)
    fig, ax = plt.subplots(figsize=(12, fig_h), dpi=160)

    # 背景: 駅の黒線・制限速度の階段線
    for k, p in enumerate(station_positions):
        ax.axvline(p, color="k", lw=2.5)
        name = CFG.STATION_NAMES_JA[CFG.STATION_INDICES[k]] if jp else str(CFG.STATION_INDICES[k])
        ax.text(p, 76, name, ha="center", va="bottom", fontsize=11)
    for sec in limit_sections:
        ax.plot([sec["start"], sec["start"] + sec["distance"]],
                [sec["speed_limit"], sec["speed_limit"]], "k-", lw=1)

    # 標準運転曲線（比較基準）
    if show_std:
        std = _v_std_curves()
        if std:
            for i, (xs, vs) in enumerate(std):
                ax.plot(xs, vs, color="gray", lw=1.2, ls="--",
                        label=("標準運転曲線" if jp else "Standard") if i == 0 else None)

    # 本線: モード別に色分け
    n = min(len(positions), len(speeds), len(modes))
    seen = set()
    i = 0
    while i < n - 1:
        m = modes[i] if modes[i] in MODE_COLORS else "normal"
        j = i
        while j < n - 1 and (modes[j] if modes[j] in MODE_COLORS else "normal") == m:
            j += 1
        lbl = None
        if m not in seen:
            seen.add(m)
            lbl = f"Own Train ({MODE_LABELS.get(m, m)})"
        ax.plot(positions[i:j + 1], speeds[i:j + 1], color=MODE_COLORS[m], lw=1.4, label=lbl)
        i = j

    # 比較曲線（TASC上書き前）
    if compare is not None and len(compare[0]) > 1:
        ax.plot(compare[0], compare[1], color="#6a4c93", lw=1.3, ls=(0, (6, 2, 1, 2)),
                alpha=0.9, label=compare_label or ("上書き前(DQN)" if jp else "before"))

    if forward_positions:
        for p in forward_positions:
            ax.axvline(p, color="dimgray", lw=1.0, ls=":")

    ax.set_xlabel("位置 [km]" if jp else "Position [km]")
    ax.set_ylabel("速度 [km/h]" if jp else "Speed [km/h]")
    ax.set_ylim(0, 82)
    ax.grid(alpha=0.3)
    # 凡例は右上（2026-10-28 利用者の依頼。右下は駅に止まる制動の曲線と重なっていた）。
    # 上端には駅名（y=76 から上）があるので、凡例の上端をその下（軸の高さの 0.92＝約75km/h）にそろえ、蚕桑の駅名を隠さない
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92), fontsize=9)
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    if n_foot:
        # 軸の下に余白を作り、そこへ等幅フォントで指標を並べる
        bottom = (0.34 + 0.26 * n_foot) / fig_h
        fig.subplots_adjust(bottom=bottom + 0.055)
        # 日本語を含むので family は指定しない（setup_japanese_font が設定した
        # 既定フォントを使う。monospace 指定だと日本語が豆腐になる）
        fig.add_artist(plt.Line2D([0.045, 0.955], [bottom, bottom],
                                  transform=fig.transFigure, color="0.7", lw=0.8))
        for i, line in enumerate(footer):
            fig.text(0.045, bottom - 0.012 - (0.26 / fig_h) * (i + 0.42), line,
                     fontsize=9.5, va="top", color="0.15")
    fig.savefig(path)
    plt.close(fig)


def plot_diagram(path, times, positions, station_positions, title="",
                 f_times=None, f_positions=None, b_times=None, b_positions=None):
    """ダイアグラム（時刻-位置）を描く。駅停車中は水平線になるので停車が一目で分かる。"""
    jp = setup_japanese_font()
    fig, ax = plt.subplots(figsize=(11, 7), dpi=160)
    for k, p in enumerate(station_positions):
        ax.axhline(p, color="k", lw=1.0, ls="--", alpha=0.6)
        name = CFG.STATION_NAMES_JA[CFG.STATION_INDICES[k]] if jp else str(CFG.STATION_INDICES[k])
        ax.text(0, p, name, ha="left", va="bottom", fontsize=10)
    if f_times and f_positions:
        ax.plot(f_times, f_positions, color="dimgray", lw=1.4, ls="--",
                label="先行列車" if jp else "Forward")
    if b_times and b_positions:
        # 後続列車（2026-10-05追加）。起点はあやめ公園なので羽前成田より下から始まる
        ax.plot(b_times, b_positions, color="darkorange", lw=1.4, ls="-.",
                label="後続列車" if jp else "Backward")
    ax.plot(times, positions, color="red", lw=1.8, label="自列車" if jp else "Own")
    # 標準ダイヤ
    arr = CFG.scheduled_arrival_times()
    ax.plot(arr, station_positions, color="steelblue", lw=1.0, ls=":", marker="o", ms=3,
            label="標準ダイヤ" if jp else "Schedule")
    ax.set_xlabel("時刻 [s]" if jp else "Time [s]")
    ax.set_ylabel("位置 [km]" if jp else "Position [km]")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =============================================================================
# すでに出力したテストの運転曲線を、実際に適用されたモードで描き直す（2026-10-13）
# =============================================================================
def replot_actual_modes(run_dir, cycle=None, out_name="実際のモード"):
    """`<run>/<cycle>_<ケース>.csv` の mode 列（実際に適用されたモード）で運転曲線を描き直し、
    `<run>/実際のモード/` に同じファイル名で書く（元の図は残す）。"""
    import contextlib
    import glob
    import io
    import pandas as pd
    from environment_ymulti import EnvironmentYMulti
    if cycle is None:
        cycle = max(int(os.path.basename(p).split("_")[0]) for p in glob.glob(os.path.join(run_dir, "*_summary.json")))
    out_dir = os.path.join(run_dir, out_name)
    os.makedirs(out_dir, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule")
        env.reset()                         # 路線データ（制限速度の区間）は reset() で作られる列車が持つ
    station_positions = [s["position"] for s in env.stations]
    secs, pos = [], station_positions[0]
    for s in env.train.track.get_front_sections(station_positions[0], station_positions[-1]):
        secs.append({"start": pos, "distance": s["distance"], "speed_limit": s["speed_limit"]})
        pos += s["distance"]
    n = 0
    for mp in sorted(glob.glob(os.path.join(run_dir, f"{cycle}_*_meta.json")),
                     key=lambda p: int(os.path.basename(p).split("_")[1])):
        m = json.load(open(mp, encoding="utf-8"))
        ci = int(m["case"])
        d = pd.read_csv(os.path.join(run_dir, f"{cycle}_{ci}.csv"), low_memory=False, encoding="utf-8-sig",
                        usecols=["position", "current_speed", "mode", "is_dwelling", "section"])
        # 白兎の停車時間はログから数える（記録の1件目を読む旧テストは、羽前成田の停車から始めるケースで羽前成田の値だった）
        dw = int(((pd.to_numeric(d["is_dwelling"], errors="coerce") >= 0.5) & (d["section"] == 1)).sum() * CFG.DWELL_TIME_STEP)
        title = (f"{m['desc']} / 報酬 {m['reward']:+.1f} / 到着 {m['arrival_t']:.0f}s（標準 {CFG.total_scheduled_time():.0f}s）"
                 f" / 白兎の停車 {dw}s / 停止誤差 {m['stop_error_m']:+.2f}m（実際のモードで描画）")
        plot_run_curve(os.path.join(out_dir, f"{cycle}_{ci}.png"),
                       d["position"].astype(float).tolist(), d["current_speed"].astype(float).tolist(),
                       d["mode"].astype(str).tolist(), station_positions, secs, title)
        n += 1
    return out_dir, n


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="テストの運転曲線を、実際に適用されたモードで描き直す（→ <run>/実際のモード/）")
    ap.add_argument("run")
    ap.add_argument("cycle", nargs="?", type=int, default=None)
    a = ap.parse_args()
    out, n = replot_actual_modes(a.run, a.cycle)
    print(f"{n} 件を描き直しました: {out}")
