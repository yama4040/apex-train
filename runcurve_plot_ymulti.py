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


# =============================================================================
# テストケースの説明（グラフ下部の凡例。2026-10-29 利用者の依頼）
# =============================================================================
CAPTION_H_IN = 0.45        # 図の下端に空ける、テストケースの説明の帯の高さ[インチ]
CAPTION_FONTSIZE = 11


def _st_ja(k):
    """駅の位置（0=羽前成田・1=白兎・2=蚕桑）→ 駅名"""
    return CFG.STATION_NAMES_JA[CFG.STATION_INDICES[int(k)]]


def _sudden_text(delays, stations):
    """突発的な遅延（駅で標準停車30秒に足される停車の延び）の説明。delays は {駅の位置: 遅延[秒]}、stations は遅延がどこも0秒のときに
    名前を出す駅（テストの組で遅延を変える駅。空なら「突発的遅延なし」）。
    例: 「蚕桑駅突発的遅延15秒」「白兎駅・蚕桑駅突発的遅延0秒」「白兎駅突発的遅延10秒・蚕桑駅突発的遅延30秒」"""
    d = {int(k): int(round(float(v))) for k, v in delays.items()}
    ks = [k for k in sorted(d) if d[k] != 0] or list(stations)
    if not ks:
        return "突発的遅延なし"
    vals = sorted({d.get(k, 0) for k in ks})
    if len(vals) == 1:
        return "・".join(f"{_st_ja(k)}駅" for k in ks) + f"突発的遅延{vals[0]}秒"
    return "・".join(f"{_st_ja(k)}駅突発的遅延{d.get(k, 0)}秒" for k in ks)


def _dispatch_text(dtype, st, actual=None):
    """指令交信の説明。actual は先行の当該駅での実際の停車[秒]（指令の目安からずらしたケースだけ）。
    例: 「指令交信「蚕桑で車内急病人発生」（先行が蚕桑駅に約5分停車）」"""
    d = CFG.DISPATCH_TYPES.get(dtype)
    if d is None:
        return f"指令交信 {dtype}（駅{st}）"
    head = f"指令交信「{CFG.dispatch_text(dtype, int(st))}」"
    name = _st_ja(st) + "駅"
    if dtype == "adjust":
        # 【2026-11-20】実際の停車（forward_dwell）があればそれを書く（v23 からテストの運転調整は90・150秒〔ext5 は120秒も〕。以前は45秒と決め打ちで食い違っていた）
        return head + f"（先行が{name}に{int(round(actual)) if actual is not None else 45}秒停車）"
    if d.get("terminate_after_dwell"):
        return head + "（運転見合わせ）"
    exp = d.get("forward_dwell")
    if exp is None:
        return head
    if actual is None or abs(float(actual) - exp) < 0.5:
        return head + f"（先行が{name}に約{exp / 60:.0f}分停車）"
    diff = float(actual) - exp
    return head + (f"（先行の{name}の停車は 目安{exp / 60:.0f}分・実際{float(actual):.0f}秒"
                   f"＝目安より{abs(diff):.0f}秒{'長い' if diff > 0 else '短い'}）")


def _fwd_from_csv(path):
    """先行の走行表の名前 → (惰行の速度, 白兎の停車, 蚕桑の停車)。読めなければ None"""
    import re
    m = re.search(r"coast(\d+)_b(\d+)_c(\d+)\.csv$", str(path or ""))
    return tuple(int(x) for x in m.groups()) if m else None


def _bwd_text(bd):
    bd = int(round(float(bd)))
    return "後続定時" if bd == 0 else f"後続の遅延{bd}秒"


def case_description(desc, kw=None):
    """テストケースの名前（apex_ymulti.build_test_cases の desc）と条件（kw。meta.json の kw でもよい）から日本語の説明を作る。
    読めない名前はそのまま返す。古い run のケース（蚕桑120・180秒、Sim5_Bwd*s_Blocked など）も読める。"""
    import re
    kw = dict(kw or {})
    fd = {int(k): float(v) for k, v in (kw.get("forward_dwell") or {}).items()}
    std = int(CFG.STD_DWELL)
    s = str(desc)
    if s == "Sim1_Normal":
        return "通常運転（先行・後続なし・定時）"
    m = re.fullmatch(r"Sim2_EgoDelay(\d+)s", s)
    if m:
        return f"自列車の出発遅延{m[1]}秒（先行・後続なし）"
    m = re.fullmatch(r"Sim3_v(\d+)_hw(\d+)_b(\d+)_c(\d+)", s)
    if m:
        v, hw, b, c = map(int, m.groups())
        b, c = fd.get(1, b), fd.get(2, c)
        return f"{_sudden_text({1: b - std, 2: c - std}, [2])}（先行・惰行{v}km/h・出発間隔{hw}秒）"
    m = re.fullmatch(r"Sim3_v(\d+)_hw(\d+)_st(\d)_d(\d+)", s)
    if m:
        # 【2026-11-20】ext5 の新しい駅（鮎貝・四季の郷）の突発的な遅延
        v, hw, st, d = map(int, m.groups())
        return f"{_sudden_text({st: fd.get(st, d) - std}, [st])}（先行・惰行{v}km/h・出発間隔{hw}秒）"
    m = re.fullmatch(r"Sim3_slow(\d+)to(\d+)_hw(\d+)_d(\d+)_bwd(\d+)", s)
    if m:
        v1, v2, hw, d, bd = map(int, m.groups())
        sts = sorted(fd) if len(fd) > 2 else [1, 2]          # 【2026-11-20】ext5 は全駅（今の2区間は白兎・蚕桑のまま）
        dl = {k: fd.get(k, d) - std for k in sts}
        return (f"{_sudden_text(dl, sts)}（先行団子・先行は{v1}km/hで惰行し{v2}km/h前後で走行・"
                f"出発間隔{hw}秒・{_bwd_text(bd)}）")
    m = re.fullmatch(r"Sim4_([a-z]+)_st(\d)", s)
    if m:
        st = int(m[2])
        return _dispatch_text(m[1], st, fd.get(st))
    m = re.fullmatch(r"Sim5_Bwd(\d+)s", s)
    if m:
        f = _fwd_from_csv(kw.get("f_train_csv")) or (65, std, std)
        hw = int(round(float(kw.get("headway", 120.0))))
        sudden = _sudden_text({1: fd.get(1, f[1]) - std, 2: fd.get(2, f[2]) - std}, [])
        return f"後続の出発遅延{m[1]}秒（先行・惰行{f[0]}km/h・出発間隔{hw}秒・{sudden}）"
    m = re.fullmatch(r"Sim5_Bwd(\d+)s_([a-z]+)_st(\d)", s)
    if m:
        st = int(m[3])
        return f"後続の出発遅延{m[1]}秒＋{_dispatch_text(m[2], st, fd.get(st))}"
    m = re.fullmatch(r"Sim5_Bwd(\d+)s_Blocked", s)
    if m:
        return f"後続の出発遅延{m[1]}秒＋先行が白兎駅に予告なく300秒停車（2026-10-13 より前のケース）"
    m = re.fullmatch(r"Sim6_([a-z]+)_st(\d)_(long|short)", s)
    if m:
        st = int(m[2])
        exp = (CFG.DISPATCH_TYPES.get(m[1]) or {}).get("forward_dwell") or 0.0
        return _dispatch_text(m[1], st, fd.get(st, exp + (120.0 if m[3] == "long" else -120.0)))
    return s


def case_caption(ci, desc, kw=None):
    """グラフ下部に書くテストケースの説明（凡例）。番号はファイル名 `<cycle>_<番号>.png` と同じ0始まり。
    例: 「test17：白兎駅・蚕桑駅突発的遅延15秒（先行団子・先行は50km/hで惰行し40km/h前後で走行・出発間隔90秒・後続定時）」"""
    body = case_description(desc, kw)
    return body if ci is None else f"test{int(ci)}：{body}"


def draw_caption(fig, caption, fig_h, x=0.045):
    """図の下端の帯（高さ CAPTION_H_IN インチ）にテストケースの説明を書く。呼ぶ側で、軸と他の文字をこの帯より上に置いておくこと"""
    if caption:
        fig.text(x, (CAPTION_H_IN * 0.5) / fig_h, caption, ha="left", va="center", fontsize=CAPTION_FONTSIZE,
                 color="0.1", bbox=dict(boxstyle="round,pad=0.35", fc="0.965", ec="0.6", lw=0.8))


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


# =============================================================================
# 先行列車の発着と停車延長の観測（2026-11-11 利用者の依頼）
# =============================================================================
# 運転曲線に「先行列車が駅に着いた」「先行列車が駅を発車した」「先行列車が標準停車時間（30秒）を超えて止まっているのを観測した」
# 時刻を、その時刻の自列車の位置・速度の点として描く。時刻は環境の時計（自列車の標準発車＝0秒）
FWD_EVENT_STYLE = {   # 種類 → (印, 色, 凡例)
    "arr": ("v", "#1f5fbf", "先行列車の到着"),
    "dep": ("^", "#00897b", "先行列車の発車"),
    "over": ("D", "#c2185b", "先行列車の停車延長を観測（標準停車30秒を超過）"),
}


def forward_events(env):
    """先行列車の各駅の到着・発車と、標準停車時間を超えて止まっているのを観測した時刻のリスト（env.reset() の直後に呼ぶ）。

    到着・発車の判定は環境（environment_ymulti._refresh_forward_times）と同じ（駅から50m 以内で 0.5km/h 未満＝到着、
    そのあと 0.5km/h を超えたら発車）。停車延長の観測は 到着＋標準停車時間（環境の forward_observed_delay が正になる時刻）。
    先行がいなければ空のリスト。各要素は {"kind": "arr"|"dep"|"over", "station": 駅名, "k": 駅の番号, "t": 時刻[秒]}"""
    ctr = getattr(env, "fowerd_train_controls", None)
    if getattr(env, "fowerd_train", None) is None or not ctr:
        return []
    hw = float(env.headway if getattr(env, "headway", None) is not None else 0.0)
    out = []
    for k, st in enumerate(env.stations):
        P = st["position"]
        arr = dep = None
        stopped = False
        for c in ctr:
            if abs(c["position"] - P) < 0.05 and c["speed"] < 0.5:
                if arr is None:
                    arr = float(c["time"])
                stopped = True
            elif stopped and c["speed"] > 0.5 and c["position"] >= P - 0.05:
                dep = float(c["time"])
                break
        name = CFG.STATION_NAMES_JA.get(CFG.STATION_INDICES[k], st.get("name", str(k)))
        if k > 0 and arr is not None:          # 起点駅（羽前成田）は走行表の始まりなので到着・停車延長は無い
            out.append({"kind": "arr", "station": name, "k": k, "t": arr - hw})
            if dep is None or dep - arr > CFG.STD_DWELL + 1e-6:
                out.append({"kind": "over", "station": name, "k": k, "t": arr + CFG.STD_DWELL - hw})
        if dep is not None:
            out.append({"kind": "dep", "station": name, "k": k, "t": dep - hw})
    return sorted(out, key=lambda e: e["t"])


def place_events(events, times, positions, speeds):
    """事象の時刻での自列車の位置・速度を、走行の記録（時刻の昇順）から線形補間して足す。
    記録の始まりより前・終わりより後の事象（自列車が走り出す前・蚕桑に着いたあと）は外す"""
    import numpy as np
    if not events or len(times) < 2:
        return []
    t = np.asarray(times, dtype=float)
    out = []
    for e in events:
        if e["t"] < t[0] - 1e-6 or e["t"] > t[-1] + 1e-6:
            continue
        out.append({**e, "x": float(np.interp(e["t"], t, positions)), "v": float(np.interp(e["t"], t, speeds))})
    return out


def draw_forward_events(ax, events, jp=True, fontsize=7.5):
    """place_events の結果を運転曲線の軸に描く（印・駅名と時刻の札）。凡例用の印のリストを返す。
    札が重なるとき（自列車が駅に止まっている間の事象など）は上へずらし、印と線で結ぶ"""
    from matplotlib.lines import Line2D
    handles = []
    if not events:
        return handles
    x0, x1 = ax.get_xlim()
    dx = 0.075 * (x1 - x0)                  # 札の幅の目安（横に並ぶ札が重ならないように）
    placed = []
    for e in sorted(events, key=lambda e: e["t"]):
        mk, col, _ = FWD_EVENT_STYLE[e["kind"]]
        ax.scatter([e["x"]], [e["v"]], marker=mk, s=70, color=col, edgecolor="k", linewidths=0.7, zorder=6)
        word = {"arr": "着", "dep": "発", "over": "停車延長"}[e["kind"]]
        txt = (f"先行 {e['station']}{word}\n{e['t']:.0f}s" if jp else f"F {e['k']}{e['kind']}\n{e['t']:.0f}s")
        y = e["v"] + 7.0
        while any(abs(e["x"] - px) < dx and abs(y - py) < 5.5 for px, py in placed):
            y += 5.6
        if y > 72.0:                        # 上に置けないときは下へ
            y = max(3.0, e["v"] - 9.0)
            while any(abs(e["x"] - px) < dx and abs(y - py) < 5.5 for px, py in placed) and y > 3.0:
                y -= 5.6
        placed.append((e["x"], y))
        ax.annotate(txt, xy=(e["x"], e["v"]), xytext=(e["x"], y), ha="center", va="center", fontsize=fontsize, color=col,
                    zorder=7, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, lw=0.6, alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.8))
    for kind in ("arr", "dep", "over"):
        if any(e["kind"] == kind for e in events):
            mk, col, lab = FWD_EVENT_STYLE[kind]
            handles.append(Line2D([], [], marker=mk, color=col, markeredgecolor="k", ls="none", ms=7, label=lab))
    return handles


def plot_run_curve(path, positions, speeds, modes, station_positions, limit_sections,
                   title="", forward_positions=None, show_std=True,
                   compare=None, compare_label=None, footer=None, caption=None, fwd_events=None):
    """運転曲線（位置-速度）を描く。連続する同一モードをまとめて色分けする。

    compare に (positions, speeds) を渡すと灰色の破線で重ね描きする
    （TASC上書き前の元曲線を比較表示するため）。
    footer に文字列のリストを渡すと、グラフの下に等幅で1行ずつ並べる（走行指標の併記用）。
    caption に文字列を渡すと、図の一番下にテストケースの説明を書く（case_caption。2026-10-29）。
    fwd_events に place_events の結果を渡すと、先行列車の到着・発車・停車延長の観測を自列車の曲線の上に印で描く（2026-11-11）。
    """
    jp = setup_japanese_font()
    n_foot = len(footer) if footer else 0
    # 下部に指標を並べるぶんだけ図を縦に伸ばす（1行あたり約0.26インチ）。テストケースの説明はその下の帯
    foot_h = (0.34 + 0.26 * n_foot) if n_foot else 0.0
    cap_h = CAPTION_H_IN if caption else 0.0
    fig_h = 7.0 + foot_h + cap_h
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
    # 先行列車の到着・発車・停車延長の観測（2026-11-11）。描けなくても図は出す（学習中のテストを止めない）
    ev_handles = []
    if fwd_events:
        try:
            ax.set_xlim(*ax.get_xlim())
            ev_handles = draw_forward_events(ax, fwd_events, jp)
        except Exception as ex:          # noqa: BLE001
            print(f"[runcurve_plot_ymulti] 先行列車の事象を描けませんでした: {ex}")
            ev_handles = []
    # 凡例は右上（2026-10-28 利用者の依頼。右下は駅に止まる制動の曲線と重なっていた）。
    # 上端には駅名（y=76 から上）があるので、凡例の上端をその下（軸の高さの 0.92＝約75km/h）にそろえ、蚕桑の駅名を隠さない
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92), fontsize=9)
    if ev_handles:
        # 先行列車の印の凡例は軸の上に1行で置く（右上の凡例に足すと縦に伸びて区間1の曲線に重なった）
        ax.add_artist(ax.get_legend())
        ax.legend(handles=ev_handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(ev_handles),
                  fontsize=8.5, frameon=False, handletextpad=0.3, columnspacing=1.4, borderaxespad=0.2)
    if title:
        ax.set_title(title, fontsize=11, pad=(20 if ev_handles else 6))
    fig.tight_layout()
    if n_foot or cap_h:
        # 軸の下に余白を作る（指標の行 → その下にテストケースの説明の帯）
        bottom = (foot_h + cap_h) / fig_h
        fig.subplots_adjust(bottom=bottom + 0.055)
    if n_foot:
        # 日本語を含むので family は指定しない（setup_japanese_font が設定した
        # 既定フォントを使う。monospace 指定だと日本語が豆腐になる）
        fig.add_artist(plt.Line2D([0.045, 0.955], [bottom, bottom],
                                  transform=fig.transFigure, color="0.7", lw=0.8))
        for i, line in enumerate(footer):
            fig.text(0.045, bottom - 0.012 - (0.26 / fig_h) * (i + 0.42), line,
                     fontsize=9.5, va="top", color="0.15")
    draw_caption(fig, caption, fig_h)
    fig.savefig(path)
    plt.close(fig)


def plot_diagram(path, times, positions, station_positions, title="",
                 f_times=None, f_positions=None, b_times=None, b_positions=None, caption=None):
    """ダイアグラム（時刻-位置）を描く。駅停車中は水平線になるので停車が一目で分かる。
    caption に文字列を渡すと、図の一番下にテストケースの説明を書く（2026-10-29）。"""
    jp = setup_japanese_font()
    cap_h = CAPTION_H_IN if caption else 0.0
    fig_h = 7.0 + cap_h
    fig, ax = plt.subplots(figsize=(11, fig_h), dpi=160)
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
    if cap_h:
        fig.subplots_adjust(bottom=cap_h / fig_h + 0.065)
    draw_caption(fig, caption, fig_h)
    fig.savefig(path)
    plt.close(fig)


# =============================================================================
# すでに出力したテストの運転曲線を、実際に適用されたモードで描き直す（2026-10-13）
# =============================================================================
def replot_actual_modes(run_dir, cycle=None, out_name="実際のモード", cases=None):
    """`<run>/<cycle>_<ケース>.csv` の mode 列（実際に適用されたモード）で運転曲線を描き直し、
    `<run>/<out_name>/` に同じファイル名で書く（元の図は残す）。
    【2026-11-11】先行列車の到着・発車・停車延長の観測も描く（meta の kw で環境を作り直して先行の走行表を得る）。"""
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
        if cases is not None and ci not in cases:
            continue
        d = pd.read_csv(os.path.join(run_dir, f"{cycle}_{ci}.csv"), low_memory=False, encoding="utf-8-sig",
                        usecols=["time", "position", "current_speed", "mode", "is_dwelling", "section"])
        ev = None
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                env.reset(**(m.get("kw") or {}))
            t0, x0, v0 = env.t, env.position, env.speed
            ev = place_events(forward_events(env), [t0] + d["time"].astype(float).tolist(),
                              [x0] + d["position"].astype(float).tolist(), [v0] + d["current_speed"].astype(float).tolist())
        except Exception as ex:          # noqa: BLE001
            print(f"  [{cycle}_{ci}] 先行列車の事象を求められませんでした: {ex}")
        # 白兎の停車時間はログから数える（記録の1件目を読む旧テストは、羽前成田の停車から始めるケースで羽前成田の値だった）
        dw = int(((pd.to_numeric(d["is_dwelling"], errors="coerce") >= 0.5) & (d["section"] == 1)).sum() * CFG.DWELL_TIME_STEP)
        title = (f"{m['desc']} / 報酬 {m['reward']:+.1f} / 到着 {m['arrival_t']:.0f}s（標準 {CFG.total_scheduled_time():.0f}s）"
                 f" / 白兎の停車 {dw}s / 停止誤差 {m['stop_error_m']:+.2f}m（実際のモードで描画）")
        plot_run_curve(os.path.join(out_dir, f"{cycle}_{ci}.png"),
                       d["position"].astype(float).tolist(), d["current_speed"].astype(float).tolist(),
                       d["mode"].astype(str).tolist(), station_positions, secs, title,
                       caption=case_caption(ci, m["desc"], m.get("kw")), fwd_events=ev)
        n += 1
    return out_dir, n


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="テストの運転曲線を、実際に適用されたモードと先行列車の発着・停車延長の観測つきで描き直す"
                                             "（→ <run>/<--out-name>/）")
    ap.add_argument("run")
    ap.add_argument("cycle", nargs="?", type=int, default=None)
    ap.add_argument("--out-name", default="実際のモード", help="出力先のフォルダ名（<run> の下・既定 実際のモード）")
    ap.add_argument("--cases", type=int, nargs="*", default=None, help="描くケースの番号（既定は全部）")
    a = ap.parse_args()
    out, n = replot_actual_modes(a.run, a.cycle, a.out_name, a.cases)
    print(f"{n} 件を描き直しました: {out}")
