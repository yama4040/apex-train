# -*- coding: utf-8 -*-
"""後続列車（`backward_train_ymulti.BackwardTrain`）の挙動をシナリオ別に検証し、
運転曲線・ダイアグラム・車間距離のPNGを出力する。

自列車は検証用の簡易ルール（惰行ポイント方式）で走らせる。DQNは使わない。
出力先: `backward_train_check/`
"""
import os
import codecs
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config_ymulti as CFG
import required_speed_ymulti as rsm
import backward_train_ymulti as BW
from actions import Actions
from brake_curve_ymulti import get_brake_curve
from train import Train

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "backward_train_check")
DT = 0.25                      # 検証用の刻み[s]
MAX_TIME = 1400.0

# 日本語フォントは既存 runcurve_plot_ymulti の設定を再利用する
# （WSL では /mnt/c/Windows/Fonts/meiryo.ttc が見つかる）
from runcurve_plot_ymulti import setup_japanese_font
setup_japanese_font()


def _ego_stations():
    with codecs.open(os.path.join(BASE_DIR, "input/Station.csv"), "r", "utf-8", "ignore") as f:
        st = pd.read_csv(f)
    return [float(st["position"][i]) for i in CFG.STATION_INDICES]


class EgoDriver:
    """検証用の自列車。惰行ポイント方式で走り、駅ごとに指定の時間だけ停車する。"""

    def __init__(self, coast_speed=65.0, dwells=(30.0, 30.0)):
        self.stations = _ego_stations()
        self.coast_speed = coast_speed
        self.dwells = list(dwells)
        self.next_idx = 1
        self.train = Train(self.stations[1], position=self.stations[0], speed=0.0)
        self.dwelling = True
        self.dwell_elapsed = 0.0
        self.dwell_station = self.stations[0]
        self.done = False

    @property
    def position(self):
        return self.train.position

    @property
    def speed(self):
        return self.train.speed

    def step(self, dt):
        if self.done:
            return
        if self.dwelling:
            self.dwell_elapsed += dt
            want = self.dwells[self.next_idx - 1] if self.next_idx - 1 < len(self.dwells) else 30.0
            if self.dwell_elapsed >= want:
                self.dwelling = False
                self.dwell_station = None
                self.dwell_elapsed = 0.0
            return
        nxt = self.stations[self.next_idx]
        bc = get_brake_curve(nxt)
        if self.train.speed >= bc.speed_at(self.train.position):
            a = Actions.deceleration
        elif self.train.speed < self.coast_speed - 3.0:
            a = Actions.acceleration
        else:
            a = Actions.coasting
        self.train.step(int(a), dt)
        if self.train.position >= nxt - 1e-5 or \
                (self.train.speed <= 0.05 and nxt - self.train.position < 0.005):
            self.train.set_states(0.0, nxt)
            self.dwelling = True
            self.dwell_station = nxt
            self.dwell_elapsed = 0.0
            self.next_idx += 1
            if self.next_idx >= len(self.stations):
                self.done = True
            else:
                self.train.TARGET_STATION = self.stations[self.next_idx]


def run(name, ego_kw, bw_kw, warmup=0.0, note=""):
    ego = EgoDriver(**ego_kw)
    bw = BW.BackwardTrain(**bw_kw)
    if warmup > 0.0:
        bw.prewarm(warmup, ego.position)      # 開始時点で既に走行中の配置にする
    log = {k: [] for k in ("t", "ex", "ev", "bx", "bv", "gap", "bnotch", "bdwell")}
    t = 0.0
    while t < MAX_TIME and not (ego.done and bw.next_idx >= len(bw.stations)):
        if ego.done:
            bw.track_gap = False              # 終端で後続が追いつく分は評価に含めない
        ego.step(DT)
        bw.step(DT, ego.position, ego.dwell_station if ego.dwelling else None,
                ego.dwell_elapsed if ego.dwelling else 0.0)
        t += DT
        log["t"].append(t); log["ex"].append(ego.position); log["ev"].append(ego.speed)
        log["bx"].append(bw.position); log["bv"].append(bw.speed)
        log["gap"].append(bw.gap_m(ego.position))
        log["bnotch"].append(bw.notch); log["bdwell"].append(1.0 if bw.dwelling else 0.0)
    return ego, bw, {k: np.array(v) for k, v in log.items()}, note


def plot(name, ego, bw, lg, note):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, ax = plt.subplots(3, 1, figsize=(11, 12))
    st_ego, st_bw = ego.stations, bw.stations

    # --- 運転曲線 ---
    xs = np.linspace(19.1, 24.75, 900)
    ax[0].step(xs, [rsm.speed_limit_at(x) for x in xs], where="post",
               color="#999", lw=1.0, label="制限速度")
    ax[0].plot(lg["ex"], lg["ev"], color="#0B6E5B", lw=1.6, label="自列車")
    ax[0].plot(lg["bx"], lg["bv"], color="#A8332A", lw=1.6, ls="--", label="後続列車")
    ax[0].axvspan(19.502, 19.661, color="#C99B4D", alpha=0.25, label="15km/h 制限区間")
    for p in st_bw:
        ax[0].axvline(p, color="k", lw=0.8, alpha=0.6)
    ax[0].set_xlim(19.1, 24.75); ax[0].set_ylim(0, 78)
    ax[0].set_xlabel("位置 [km]"); ax[0].set_ylabel("速度 [km/h]")
    ax[0].set_title(f"運転曲線 — {name}\n{note}", fontsize=11)
    ax[0].legend(loc="lower right", fontsize=9); ax[0].grid(alpha=0.25)

    # --- ダイアグラム ---
    ax[1].plot(lg["t"], lg["ex"], color="#0B6E5B", lw=1.6, label="自列車")
    ax[1].plot(lg["t"], lg["bx"], color="#A8332A", lw=1.6, ls="--", label="後続列車")
    ax[1].plot(lg["t"], lg["ex"] - CFG.CBTC_HEAD_MARGIN_KM, color="#A8332A",
               lw=0.9, ls=":", alpha=0.8, label="CBTC停止限界")
    for p in st_bw:
        ax[1].axhline(p, color="k", lw=0.8, alpha=0.5)
    ax[1].set_xlabel("時刻 [s]"); ax[1].set_ylabel("位置 [km]")
    ax[1].set_title("時刻-位置ダイアグラム", fontsize=11)
    ax[1].legend(loc="upper left", fontsize=9); ax[1].grid(alpha=0.25)

    # --- 車間距離 ---
    ax[2].plot(lg["t"], lg["gap"], color="#8E6110", lw=1.5)
    ax[2].axhline(CFG.CBTC_STOP_LIMIT_KM * 1000, color="#A8332A", lw=1.2, ls="--",
                  label=f"CBTC停止限界 {CFG.CBTC_STOP_LIMIT_KM*1000:.0f} m")
    ax[2].set_xlabel("時刻 [s]"); ax[2].set_ylabel("車間距離 [m]\n(自列車の最後尾 − 後続の先頭)")
    ax[2].set_title(f"車間距離の推移 — 最小 {lg['gap'].min():.1f} m", fontsize=11)
    ax[2].set_yscale("symlog", linthresh=100)
    ax[2].legend(loc="upper right", fontsize=9); ax[2].grid(alpha=0.25)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"{name}.png")
    fig.savefig(path, dpi=140); plt.close(fig)
    return path


SCENARIOS = [
    # (名前, 自列車, 後続, 助走[s], 指令, 説明)
    ("01_normal", dict(coast_speed=65.0, dwells=(30.0, 30.0)), dict(dwell=30.0), 150.0, None,
     "通常（自列車 惰行65km/h・停車30秒／後続 停車30秒・助走150秒＝標準運転間隔）"),
    ("02_bdwell45", dict(coast_speed=65.0, dwells=(30.0, 30.0)), dict(dwell=45.0), 150.0, None,
     "後続の停車時間 45 秒"),
    ("03_bdwell60", dict(coast_speed=65.0, dwells=(30.0, 30.0)), dict(dwell=60.0), 150.0, None,
     "後続の停車時間 60 秒"),
    ("04_hold_narita_at_station",
     dict(coast_speed=65.0, dwells=(420.0, 30.0)), dict(dwell=30.0), 0.0,
     {"type": "door", "station": 1},
     "指令「白兎でドア点検」→ 自列車が羽前成田に420秒留まる。\n"
     "後続はまだあやめ公園にいる → 駅で待つ（仕様①）"),
    ("05_hold_narita_no_dispatch",
     dict(coast_speed=65.0, dwells=(420.0, 30.0)), dict(dwell=30.0), 0.0, None,
     "04と同じ状況だが**指令なし**（対照）。後続は標準30秒で発車すると仮定して走り出し、\n"
     "自列車の延着を観測した時点では手遅れ → 駅間で停止する"),
    ("06_hold_shirousagi",
     dict(coast_speed=65.0, dwells=(30.0, 300.0)), dict(dwell=30.0), 150.0,
     {"type": "sick", "station": 2},
     "指令「蚕桑で急病人」→ 自列車が白兎に300秒留まる\n"
     "後続は羽前成田で待つ（仕様①）"),
    ("07_ego_slow", dict(coast_speed=40.0, dwells=(30.0, 30.0)), dict(dwell=30.0), 120.0, None,
     "自列車が低速（惰行40km/h）で走る → 車間が 1,407 m から縮み、CBTC が後続を抑える"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    print(f"{'シナリオ':<26}{'最小車間':>10}{'駅間停止':>9}{'後続 発着':>34}")
    print("-" * 82)
    for name, ego_kw, bw_kw, warmup, dispatch, note in SCENARIOS:
        if a.only and name not in a.only:
            continue
        kw = dict(bw_kw)
        if dispatch:
            kw["dispatch"] = dispatch
        ego, bw, lg, note = run(name, ego_kw, kw, warmup, note)
        path = plot(name, ego, bw, lg, note)
        # 後続が各駅を発車した時刻
        dep = []
        d = lg["bdwell"]
        for i in range(1, len(d)):
            if d[i - 1] > 0.5 >= d[i]:
                dep.append(f"{lg['t'][i]:.0f}s@{lg['bx'][i]:.2f}km")
        ok = "OK" if lg["gap"].min() >= CFG.CBTC_STOP_LIMIT_KM * 1000 - 1.0 else "接触!"
        print(f"{name:<26}{lg['gap'].min():>9.1f}m{bw.mid_section_stops:>9}"
              f"   {' / '.join(dep):<34} {ok}")
    print(f"\nPNG → {OUT_DIR}/")


if __name__ == "__main__":
    main()
