# -*- coding: utf-8 -*-
"""
列車間隔の計測（白兎・蚕桑での到着間隔と出発間隔）と、自列車が蚕桑に着いたあとの続き（2026-10-13）。

自列車のエピソードは蚕桑に着いたところで終わるが、後続列車の到着・出発と列車間隔を測るため、
着いたあとも先行列車と後続列車を動かし続ける。自列車は蚕桑で標準停車（30秒）してから、
先行列車が蚕桑を出たときと同じ走り方（先行の走行表を時刻をずらして使う）で発車したと仮定する。
後続列車は自列車を先行として見るCBTCで追従し、発車判断も自列車と同じ論理で行う（backward_train_ymulti）。

    到着間隔  先行→自列車 = 自列車の到着時刻 − 先行の到着時刻
              自列車→後続 = 後続の到着時刻   − 自列車の到着時刻
    出発間隔  同じく発車時刻どうしの差
    間隔の差  （自列車→後続）−（先行→自列車）。0 なら3列車が等間隔。標準はどちらも120秒

テスト（apex_ymulti.run_test_cases）で使うほか、すでに終わった学習の結果を、記録されたノッチで
走行を再生して後から計測できる。

使い方:
    uv run python headway_measure_ymulti.py data_ymulti/<run>              # 最新のサイクル・後続ありのケース
    uv run python headway_measure_ymulti.py data_ymulti/<run> 20400        # サイクルを指定
    uv run python headway_measure_ymulti.py data_ymulti/<run> 20400 --all  # 先行だけのケースも
    uv run python headway_measure_ymulti.py data_ymulti/<run> 20400 --cases 32 34
出力は data_ymulti/<run>/列車間隔/ に <cycle>_intervals.csv と <cycle>_<ケース>_diagram.png
"""
import argparse
import contextlib
import csv
import glob
import io
import json
import os

import numpy as np
import pandas as pd

import config_ymulti as CFG

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POST_CAP_S = 900.0      # 自列車が着いたあと、後続を見続ける上限[秒]
POST_DT = 0.5           # 着いたあとの続きの刻み[秒]
STD_INTERVAL_S = float(CFG.STD_DEPARTURE_INTERVAL)
# 自列車の路線（羽前成田=0・白兎=1・蚕桑=2・ext5 は 鮎貝=3・四季の郷=4）上の位置。【2026-11-20】路線の駅から作る（今の2区間は [(1, 白兎), (2, 蚕桑)] のまま）
MEASURE_STATIONS = [(k, CFG.STATION_NAMES_JA[CFG.STATION_INDICES[k]]) for k in range(1, len(CFG.STATION_INDICES))]


def _near(x, s, tol_km=0.002):
    return abs(x - s) <= tol_km


class Tracker:
    """1ケースの間、3列車の位置と、駅の到着・発車の時刻を記録する。

    `record(env)` を `env.step()` のたびに呼ぶ。時刻は環境の時計（自列車の標準発車＝0秒）。
    """

    def __init__(self, env, kw):
        self.st_pos = [s["position"] for s in env.stations]
        self.kw = dict(kw or {})
        self.ego = {"t": [env.t], "x": [env.position]}
        self.fwd = {"t": [], "x": []}
        self.bwd = {"t": [], "x": []}
        self.post = {"t": [], "x": []}          # 自列車の着いたあと（仮定した停車と発車）
        self.ev = {"fwd": {}, "ego": {}, "bwd": {}}
        self._ego_dw = bool(env.is_dwelling)
        b = env.backward_train
        self._b_dw = None if b is None else bool(b.dwelling)
        self._b_next = None if b is None else int(b.next_idx)
        self.t_arrival = None
        self.fwd_rows = None
        # 【2026-10-26】先行の走行表は環境が reset で作ったもの（forward_dwell で駅の停車を延ばした・縮めたあと）を使う。
        # 以前は CSV を読み直しており、先行の停車時間を変えたケース（先行の団子の d45・d60、指令の時間を±120秒ずらすケース）で
        # 先行の到着・発車の時刻と列車間隔、着いたあとの先行の位置が、停車を変える前の走行表のものになっていた。
        # Tracker は env.reset() の直後に作る（apex_ymulti.run_test_cases・replay_case）
        ctr = getattr(env, "fowerd_train_controls", None)
        if ctr:
            self.fwd_rows = (np.array([c["position"] for c in ctr], dtype=float),
                             np.array([c["speed"] for c in ctr], dtype=float))
        elif self.kw.get("f_train_csv"):
            d = pd.read_csv(os.path.join(BASE_DIR, self.kw["f_train_csv"]))
            self.fwd_rows = (d["position"].to_numpy(float), d["speed"].to_numpy(float))
        if self.fwd_rows is not None:
            self.ev["fwd"] = self._forward_events()

    # ------------------------------------------------------------------ 先行
    def _forward_events(self):
        """先行の到着・発車の時刻を走行表から求める（環境の時刻 t ＝ 走行表の時刻 − 出発間隔）。"""
        x, v = self.fwd_rows
        hw = float(self.kw.get("headway") or 0.0)
        out = {}
        for k, _name in MEASURE_STATIONS:
            s = self.st_pos[k]
            at = np.where((np.abs(x - s) <= 0.001) & (v <= 0.1))[0]
            if len(at) == 0:
                continue
            arr = int(at[0])
            run = np.where(np.arange(len(x)) > arr)[0]
            moved = run[np.abs(x[run] - s) > 0.0005]
            dep = int(moved[0]) - 1 if len(moved) else None
            out[k] = {"arr": float(arr - hw), "dep": float(dep - hw) if dep is not None else None}
        return out

    def _fwd_x(self, t):
        x, _v = self.fwd_rows
        i = int(min(max(float(self.kw.get("headway") or 0.0) + t, 0), len(x) - 1))
        return float(x[i])

    # ------------------------------------------------------------------ 記録
    def _station_index(self, pos):
        for k, s in enumerate(self.st_pos):
            if _near(pos, s):
                return k
        return None

    def _poll_backward(self, b, t):
        if bool(b.dwelling) and not self._b_dw:                 # 駅に着いた
            k = self._station_index(b.stations[b.next_idx - 1])
            if k is not None:
                self.ev["bwd"].setdefault(k, {})["arr"] = t
        if (not bool(b.dwelling)) and self._b_dw:               # 駅を発車した
            k = self._station_index(b.stations[b.next_idx - 1])
            if k is not None:
                self.ev["bwd"].setdefault(k, {})["dep"] = t
        self._b_dw, self._b_next = bool(b.dwelling), int(b.next_idx)

    def record(self, env):
        t = env.t
        self.ego["t"].append(t)
        self.ego["x"].append(env.position)
        dw = bool(env.is_dwelling)
        if dw and not self._ego_dw:
            k = self._station_index(env.departure_station["position"])
            if k is not None:
                self.ev["ego"].setdefault(k, {})["arr"] = t
        if (not dw) and self._ego_dw:
            k = self._station_index(env.departure_station["position"])
            if k is not None:
                self.ev["ego"].setdefault(k, {})["dep"] = t
        self._ego_dw = dw
        if env.fowerd_train is not None:
            self.fwd["t"].append(t)
            self.fwd["x"].append(env.fowerd_train.position)
        b = env.backward_train
        if b is not None:
            self.bwd["t"].append(t)
            self.bwd["x"].append(b.position)
            self._poll_backward(b, t)

    # ------------------------------------------------------------------ 着いたあと
    def continue_after_arrival(self, env):
        """自列車が蚕桑に着いたあとも先行と後続を動かし、後続の到着・発車を記録する。"""
        if not env.goal_reached:
            return
        t0 = env.t
        s_end = self.st_pos[-1]
        self.t_arrival = t0
        t_dep = t0 + CFG.STD_DWELL
        self.ev["ego"].setdefault(len(self.st_pos) - 1, {}).update({"arr": t0, "dep": t_dep, "dep_assumed": True})
        # 自列車の発車後の走り方: 先行が蚕桑を発車してからの位置の推移（1秒ごと）を時刻をずらして使う
        prof = None
        if self.fwd_rows is not None and len(self.st_pos) - 1 in self.ev["fwd"]:
            x, _v = self.fwd_rows
            hw = float(self.kw.get("headway") or 0.0)
            d = self.ev["fwd"][len(self.st_pos) - 1].get("dep")
            if d is not None:
                prof = x[int(d + hw):]
        b = env.backward_train
        b_done_t = None
        t = t0
        self.post["t"].append(t0)
        self.post["x"].append(s_end)
        while t < t0 + POST_CAP_S:
            t += POST_DT
            if t < t_dep or prof is None:
                ego_x, dw_st, dw_el = s_end, s_end, t - t0
            else:
                k = (t - t_dep)
                i = int(min(k, len(prof) - 2))
                ego_x = float(prof[i] + (prof[i + 1] - prof[i]) * min(k - i, 1.0))
                dw_st, dw_el = None, 0.0
            self.post["t"].append(t)
            self.post["x"].append(ego_x)
            if self.fwd_rows is not None:
                self.fwd["t"].append(t)
                self.fwd["x"].append(self._fwd_x(t))
            if b is not None:
                b.track_gap = False                   # 着いたあとの続きは最小車間・駅間停車の計測に含めない
                b.step(POST_DT, ego_x, dw_st, dw_el)
                self.bwd["t"].append(t)
                self.bwd["x"].append(b.position)
                self._poll_backward(b, t)
                if b_done_t is None and self.ev["bwd"].get(len(self.st_pos) - 1, {}).get("dep") is not None:
                    b_done_t = t
                if b_done_t is not None and t >= b_done_t + 20.0:
                    break
            elif t >= t_dep + 60.0:
                break

    # ------------------------------------------------------------------ 間隔
    def intervals(self):
        """白兎・蚕桑の到着間隔と出発間隔（行のリスト）。"""
        rows = []
        for k, name in MEASURE_STATIONS:
            F, E, B = self.ev["fwd"].get(k, {}), self.ev["ego"].get(k, {}), self.ev["bwd"].get(k, {})
            for kind, label in (("arr", "到着"), ("dep", "出発")):
                f, e, b = (None if v is None else float(v) for v in (F.get(kind), E.get(kind), B.get(kind)))
                fe = (e - f) if (e is not None and f is not None) else None
                eb = (b - e) if (b is not None and e is not None) else None
                rows.append({"駅": name, "種別": label, "先行[s]": f, "自列車[s]": e, "後続[s]": b,
                             "先行→自列車[s]": fe, "自列車→後続[s]": eb,
                             "間隔の差[s]": (eb - fe) if (fe is not None and eb is not None) else None,
                             "自列車の時刻は仮定": bool(kind == "dep" and E.get("dep_assumed"))})
        return rows


def interval_text(rows):
    """図の下に並べる文字列（1駅1行）。"""
    out = []
    for name in [n for _, n in MEASURE_STATIONS]:
        parts = []
        for r in rows:
            if r["駅"] != name:
                continue
            fe, eb = r["先行→自列車[s]"], r["自列車→後続[s]"]
            s = f"{r['種別']}間隔 先行→自列車 {fe:.0f}s" if fe is not None else f"{r['種別']}間隔 先行→自列車 —"
            s += f"・自列車→後続 {eb:.0f}s" if eb is not None else "・自列車→後続 —"
            if fe is not None and eb is not None:
                s += f"（差 {eb - fe:+.0f}s）"
            if r["自列車の時刻は仮定"]:
                s += "※自列車は標準停車30秒で発車と仮定"
            parts.append(s)
        out.append(f"{name}: " + "　".join(parts))
    return out


def plot_diagram_ext(path, tr, title="", caption=None):
    """ダイアグラム（時刻−位置）。自列車の到着後の続きと、駅の到着・発車の印、間隔の一覧を加える。
    caption に文字列を渡すと、間隔の一覧の下（図の一番下）にテストケースの説明を書く（runcurve_plot_ymulti.case_caption。2026-10-29）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import runcurve_plot_ymulti as rcp
    jp = rcp.setup_japanese_font()
    lines = interval_text(tr.intervals())
    cap_h = rcp.CAPTION_H_IN if caption else 0.0
    fig_h = 7.0 + 0.30 * len(lines) + 0.3 + cap_h
    fig, ax = plt.subplots(figsize=(11, fig_h), dpi=160)
    for k, p in enumerate(tr.st_pos):
        ax.axhline(p, color="k", lw=1.0, ls="--", alpha=0.6)
        ax.text(0, p, CFG.STATION_NAMES_JA[CFG.STATION_INDICES[k]] if jp else str(k), ha="left", va="bottom", fontsize=10)
    if tr.fwd["t"]:
        ax.plot(tr.fwd["t"], tr.fwd["x"], color="dimgray", lw=1.4, ls="--", label="先行列車")
    if tr.bwd["t"]:
        ax.plot(tr.bwd["t"], tr.bwd["x"], color="darkorange", lw=1.4, ls="-.", label="後続列車")
    ax.plot(tr.ego["t"], tr.ego["x"], color="red", lw=1.8, label="自列車")
    if tr.post["t"]:
        ax.plot(tr.post["t"], tr.post["x"], color="red", lw=1.4, ls=":",
                label="自列車（蚕桑に着いたあと・標準停車30秒で発車と仮定）")
        ax.axvline(tr.t_arrival, color="red", lw=0.8, ls=":", alpha=0.6)
    # 白兎・蚕桑の到着（●）と発車（○）
    colors = {"fwd": "dimgray", "ego": "red", "bwd": "darkorange"}
    for who, evs in tr.ev.items():
        for k, e in evs.items():
            if k == 0:
                continue
            if e.get("arr") is not None:
                ax.plot(e["arr"], tr.st_pos[k], "o", color=colors[who], ms=5)
            if e.get("dep") is not None:
                ax.plot(e["dep"], tr.st_pos[k], "o", mfc="white", color=colors[who], ms=5)
    arr = CFG.scheduled_arrival_times()
    ax.plot(arr, tr.st_pos, color="steelblue", lw=1.0, ls=":", marker="o", ms=3, label="標準ダイヤ")
    ax.plot([], [], "o", color="black", ms=5, label="駅に到着（●）")
    ax.plot([], [], "o", mfc="white", color="black", ms=5, label="駅を発車（○）")
    # 縦軸は蚕桑の少し先まで（先行は蚕桑の先まで走るので、そのままだと駅のあたりが詰まって見える）
    lo = min([min(v["x"]) for v in (tr.ego, tr.fwd, tr.bwd) if v["x"]] + [tr.st_pos[0]])
    ax.set_ylim(lo - 0.1, tr.st_pos[-1] + 0.8)
    ax.set_xlabel("時刻 [s]" if jp else "Time [s]")
    ax.set_ylabel("位置 [km]" if jp else "Position [km]")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    bottom = (0.3 + 0.30 * len(lines) + cap_h) / fig_h
    fig.subplots_adjust(bottom=bottom + 0.06)
    for i, ln in enumerate(lines):
        fig.text(0.045, bottom - 0.01 - (0.30 / fig_h) * (i + 0.4), ln, fontsize=9, va="top", color="0.15")
    rcp.draw_caption(fig, caption, fig_h)
    fig.savefig(path)
    plt.close(fig)


# =============================================================================
# すでに終わった学習の結果を、記録されたノッチで再生して計測する
# =============================================================================
NOTCH = {"惰行中": 0, "力行（加速）中": 1, "ブレーキ（減速）中": 2}


def replay_case(env, log, kw):
    """走行ログのノッチを同じ順に入れて再生し、Tracker を返す（位置が食い違えば None）。"""
    env.reset(**kw)
    tr = Tracker(env, kw)
    for row in log.itertuples(index=False):
        env.step(NOTCH[row.current_notch])
        tr.record(env)
        if abs(env.last_raw_state["position"] - row.position) > 1e-6:
            return None
    tr.continue_after_arrival(env)
    return tr


def main():
    from environment_ymulti import EnvironmentYMulti
    from runcurve_plot_ymulti import case_caption as rcp_case_caption
    ap = argparse.ArgumentParser(description="白兎・蚕桑での列車の到着間隔と出発間隔を計測し、着いたあとも描いたダイヤグラムを出す")
    ap.add_argument("run")
    ap.add_argument("cycle", nargs="?", type=int, default=None)
    ap.add_argument("--cases", nargs="+", type=int, default=None)
    ap.add_argument("--all", action="store_true", help="先行だけのケースも計測する（既定は後続ありのケースだけ）")
    a = ap.parse_args()
    if a.cycle is None:
        a.cycle = max(int(os.path.basename(p).split("_")[0]) for p in glob.glob(os.path.join(a.run, "*_summary.json")))
    out_dir = os.path.join(a.run, "列車間隔")
    os.makedirs(out_dir, exist_ok=True)
    # 記録したノッチで再生するので、走ったときと同じ停止のモード（＝同じ時間刻み）で環境を作る（2026-10-16）
    envs = {}

    def env_for(meta):
        mode = meta.get("stop_mode", "precise")
        if mode not in envs:
            with contextlib.redirect_stdout(io.StringIO()):
                envs[mode] = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=mode)
        return envs[mode]
    rows, ng = [], []
    metas = sorted(glob.glob(os.path.join(a.run, f"{a.cycle}_*_meta.json")),
                   key=lambda p: int(os.path.basename(p).split("_")[1]))
    for mp in metas:
        m = json.load(open(mp, encoding="utf-8"))
        ci, kw = int(m["case"]), m.get("kw", {})
        if a.cases is not None and ci not in a.cases:
            continue
        if a.cases is None and not (a.all or kw.get("backward_delay") is not None):
            continue
        log = pd.read_csv(os.path.join(a.run, f"{a.cycle}_{ci}.csv"), low_memory=False,
                          usecols=["current_notch", "position"])
        tr = replay_case(env_for(m), log, kw)
        if tr is None:
            ng.append(m["desc"])
            continue
        for r in tr.intervals():
            rows.append({"case": ci, "desc": m["desc"], **r})
        title = f"{m['desc']} / サイクル {a.cycle} / 到着 {m['arrival_t']:.0f}s（標準 {CFG.total_scheduled_time():.0f}s）"
        plot_diagram_ext(os.path.join(out_dir, f"{a.cycle}_{ci}_diagram.png"), tr, title,
                         caption=rcp_case_caption(ci, m["desc"], kw))
    if ng:
        print(f"[注意] 走行ログと再生が一致しなかったケース: {ng}")
    df = pd.DataFrame(rows)
    path = os.path.join(out_dir, f"{a.cycle}_intervals.csv")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    show = df[["case", "desc", "駅", "種別", "先行→自列車[s]", "自列車→後続[s]", "間隔の差[s]", "自列車の時刻は仮定"]].copy()
    for c in ("先行→自列車[s]", "自列車→後続[s]", "間隔の差[s]"):
        show[c] = pd.to_numeric(show[c]).round(0)
    print(show.to_string(index=False))
    print(f"\n書き出し: {path}（標準の間隔はどちらも{STD_INTERVAL_S:.0f}秒）\n図: {out_dir}/{a.cycle}_<ケース>_diagram.png")


if __name__ == "__main__":
    main()
