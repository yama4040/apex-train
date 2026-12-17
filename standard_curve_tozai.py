# -*- coding: utf-8 -*-
"""
東京メトロ東西線（B線・中野方面）東陽町→九段下の**標準運転曲線**（3ノッチ・ATC 現示に触れない運転）
（2026-10-24・利用者の依頼・設計メモ §10.58・§10.59）。

  路線データ: input/Tozai_line/（駅・勾配・ATC 現示。読み込みは track_multi.TrackMulti("tozai")。九段下のキロ程は利用者が CSV を 8.9146 に直した）
  車両      : 東京メトロ15000系（10両・200m。train_multi.Vehicle）
  ノッチ    : 力行（P1）・惰行（C）・制動（B1 2.5km/h/s）の3つ（山形と同じ。勾配力行・勾配ブレーキは使わない）
  制限速度  : 実際の制限区間のデータが無いので、**ATC 現示を制限速度とみなし、現示から --atc-margin（既定1km/h）下げた速度を超えない**
              （実際の運転曲線は ATC 現示に触れないように引かれている。現示が下がる地点の手前からは、新しい現示から余裕を引いた速度に
              常用制動で落とせる速さを上限にする＝予見型の天井）
  判断      : 1秒ごと（DQN・山形の標準運転曲線と同じ）。駅にちょうど止まる制動曲線・現示が下がる手前の先読みの線に当たったときだけ周期の途中で制動
  解き方（--method。既定 best）:
    pattern : パターン探索（StandardCurve3）。「力行 → 定速保持 → 惰行 → 制動」の形を仮定し、定速保持の速度と惰行開始点を、到着＝標準運転時分
              （駅の rt）で力行仕事が最小（ほぼ同じならノッチの切り替えが少ない方）になるよう探す。定速保持は保持の速度に達したら惰行し
              --hold-band（既定2km/h）下がったら力行、惰行でも加速する下り勾配では惰行⇔制動
    dp      : 動的計画法（standard_curve_dp_tozai.TimeDP）。形を仮定せず、1秒ごとのノッチを、標準運転時分までに着く中で
              力行仕事 + μ×切り替え回数（--mu・既定 2 kJ/t）が最小になるよう決める。自分から切り替えたノッチは5秒以上続ける
    best    : 両方で解き、区間ごとに、5秒未満の相（自分から切り替えたもの）の無い方を優先して 力行仕事 + μ×切り替え の小さい方を採用
              【2026-10-24】門前仲町→茅場町はパターン探索だと「上り勾配で保持の速度まで力行 → 下り勾配で上限に当たって制動」を繰り返した
              （利用者の指摘）。DP は下り勾配で戻る分を見込んで上り勾配を惰行で越え、力行仕事が約14%・切り替えが半分になる（設計メモ §10.59）

出力: standard_curve_tozai/
  <区間>_<発駅>_<着駅>.png / .csv / _meta.json   区間ごとの標準運転曲線（ノッチ別の色・ATC 現示・天井・制動曲線・勾配。採用しなかった方の曲線を
                                                  破線で重ねる）と走行記録（0.1秒おき）。meta には両方の結果を書く
  v_std_<区間>.csv                                位置（内部座標＝東陽町からの距離 km）ごとの標準運転曲線の速度と通過時刻（1m おき。山形の v_std 表と同じ列）
  standard_curve_all.png                          7区間を通した標準運転曲線
  standard_diagram.png                            標準運転時分と標準停車時間（stay_a_time）で引いたダイヤ
  meta.json                                       区間ごとの結果のまとめ

使い方:
  uv run python standard_curve_tozai.py                    # 全7区間（両方で解いて良い方。DP の分で10分ほどかかる）
  uv run python standard_curve_tozai.py --section 2        # 門前仲町→茅場町だけ
  uv run python standard_curve_tozai.py --method pattern   # パターン探索だけ（速い。2026-10-24 の DP を入れる前の曲線）
  uv run python standard_curve_tozai.py --atc-margin 5     # 現示から5km/h 下げる
"""
import os
import sys
import csv
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import line_config as LC
import generate_standard_curve_multi as GSM
import standard_curve_dp_tozai as DPM
from train_multi import get_track

LINE = "tozai"
OUT_DIR = "standard_curve_tozai"
NOTCHES = ("P1", "C", "B1")
ATC_MARGIN = 1.0        # 【2026-10-24 利用者の判断】現示から1km/h 下まで使う（ぎりぎりを責める。以前は3km/h）
T_SLOW = 5.0            # 定速保持で遅い方の相が続く最短の秒（プロンプトのノコギリ運転＝直前と今のノッチがどちらも5秒未満、にしない）
NAME_JA = {"toyocho": "東陽町", "kiba": "木場", "monzennakacho": "門前仲町", "kayabacho": "茅場町",
           "nihonbashi": "日本橋", "ootemachi": "大手町", "takebashi": "竹橋", "kudanshita": "九段下"}


HOLD_BAND = 2.0          # 定速保持の幅[km/h]（山形の標準運転曲線と同じ。保持速度に達したら惰行し、この幅だけ下がったら力行）
DECISION_DT = 1.0        # ノッチの判断の周期[秒]（DQN と同じ。惰行開始点・制動開始点・現示に触れそうなときだけ周期の途中でも切り替える）
METHOD_JA = {"pattern": "パターン探索", "dp": "動的計画法"}
ALT_COLOR = "#9467bd"    # 採用しなかった方の曲線（比較）の色。ATC 現示の黒い破線と見分けるため紫


def ja(name):
    return NAME_JA.get(name, name)


class StandardCurve3(GSM.StandardCurveMulti):
    """3ノッチ（力行・惰行・制動）の標準運転曲線。判断は DECISION_DT 秒ごと（山形の標準運転曲線と同じ作り）。

    5ノッチ版（generate_standard_curve_multi）は0.01秒ごとに判断し、定速保持を勾配力行・勾配ブレーキで行う。3ノッチでそのまま使うと、
    上限（現示−余裕）の0.3km/h 下で力行と制動（2.5km/h/s）が0.01秒ごとに入れ替わった（門前仲町→茅場町で切り替え2,721回）。

      加速・定速保持: 保持の速度＝min(V_hold, 上限)。上限は現示から余裕を引いた速度を、現示が下がる地点の手前から常用制動で先読みした線。
                      保持の速度に達したら惰行（惰行でも加速する下り勾配なら制動）、hold_band 下がったら力行（惰行で十分加速する下りなら惰行のまま）。
                      上限が下がっていく区間（現示が下がる手前）では、上限に張り付いたら制動を続ける（1秒ごとの制動⇔惰行にしない）
      最後の惰行    : 惰行開始点からは惰行。下り勾配で上限を超えたら制動
      制動          : 駅にちょうど止まる制動曲線に当たったら止まるまで制動（周期の途中でも切り替える）
      現示に触れそう: 速度が ATC 現示−0.5km/h 以上になったら周期の途中でも制動（安全のため。余裕を取っていれば当たらない）
    """

    def __init__(self, line, section, atc_margin, hold_band=HOLD_BAND, decision_dt=DECISION_DT, t_slow=T_SLOW):
        super().__init__(line, section, notches=NOTCHES, atc_margin=atc_margin)
        self.band = float(hold_band)
        self.decision_dt = float(decision_dt)
        self.t_slow = float(t_slow)

    def _hold_band(self, v, g, cur, a_c):
        """定速保持の幅[km/h]。**遅い方の相が t_slow 秒以上続く幅**（2km/h より狭くはしない。2026-10-24）。

        上り・平坦は力行⇔惰行、惰行でも加速する下りは惰行⇔制動で保つ。2km/h 幅のままだと、+35‰ の上り（大手町→竹橋）では力行・惰行が
        1.4秒ずつ、−35‰ の下り（門前仲町→茅場町）では1秒の制動を2〜3秒おきに入れ、切り替えが多かった。プロンプトのノコギリ運転
        （直前と今のノッチがどちらも5秒未満）にしないよう、遅い方の相が5秒続くまで幅を広げる（平坦では力行が短く惰行が長いので2km/h のまま）。
        """
        if a_c < -0.05:
            a_up, a_dn = self.vehicle.accel(GSM.FROM_CODE["P1"], v, g, cur), -a_c
        elif a_c > 0.05:
            a_up, a_dn = a_c, -self.vehicle.accel(GSM.FROM_CODE["B1"], v, g, cur)
        else:
            return self.band
        return max(self.band, self.t_slow * min(abs(a_up), abs(a_dn)))

    def optimize(self, coarse=2.0, fine=0.25, verbose=True):
        """定速保持の速度を探す（粗い刻み → 最良の近くを細かく）。最後の刻み（0.01秒）で解き直して間に合う候補から選ぶ。

        5ノッチ版の optimize は、力行仕事が最小の2%以内の候補が最後の刻みで全部間に合わないと解なしになる。
        門前仲町→茅場町（最短136.8秒・標準140秒）では、最小の候補が「惰行をほとんど入れずにちょうど140秒」の境目にあり、
        0.05秒刻みでは間に合っても0.01秒刻みでは140秒をわずかに超えた。力行仕事の小さい順に最後の刻みで解き直し、間に合うものから選ぶ。
        """
        grid, v = [], 10.0
        while v <= self.speed_cap + 1e-9:
            grid.append(round(v, 3))
            v += coarse
        if abs(grid[-1] - self.speed_cap) > 1e-9:
            grid.append(round(self.speed_cap, 3))
        pool = {}
        for vh in grid:
            r = self.solve_coast(vh, 0.05)
            if r is not None:
                pool[vh] = r
        if not pool:
            raise RuntimeError(f"標準運転時間 {self.target_time:.0f} 秒で到達できる運転曲線が見つかりません（上限 {self.speed_cap:.0f} km/h）")
        best_vh = min(pool, key=lambda k: pool[k]["energy"])
        vv = max(10.0, best_vh - coarse)
        while vv <= min(self.speed_cap, best_vh + coarse) + 1e-9:
            k = round(vv, 3)
            if k not in pool:
                r = self.solve_coast(k, 0.05)
                if r is not None:
                    pool[k] = r
            vv += fine
        finals = []
        for vh in sorted(pool, key=lambda k: pool[k]["energy"]):
            r = self.solve_coast(vh, GSM.SUB_DT, record=True)
            if r is not None and r["ok"]:
                finals.append((vh, r))
            if len(finals) >= 8:
                break
        if not finals:
            raise RuntimeError(f"0.01秒刻みで標準運転時間 {self.target_time:.0f} 秒に間に合う運転曲線が見つかりません")
        emin = min(r["energy"] for _, r in finals)
        near = [(vh, r) for vh, r in finals if r["energy"] <= emin * 1.02]
        if verbose:
            print("  [最終刻みでの再評価] 間に合う候補（力行仕事の小さい順）")
            for vh, r in finals:
                print(f"    V_hold={vh:6.2f} km/h  到着={r['time']:6.2f}s  力行={r['energy'] / 1000:7.1f} kJ/t  "
                      f"制動={r['e_brake'] / 1000:7.1f} kJ/t  切替={r['changes']:3d}回")
        vh, r = min(near, key=lambda kv: (kv[1]["changes"], kv[1]["energy"]))
        return r, vh

    def _ceiling_falling(self, x, v):
        """この先1秒で上限が下がるか（現示が下がる地点の手前の先読みの線の上にいるか）。"""
        ahead = x + max(v, 10.0) / 3600.0 * self.decision_dt
        return self.ceiling(ahead) < self.ceiling(x) - 0.3

    def simulate(self, v_hold, x_coast, sub_dt=GSM.SUB_DT, record=False):
        x, v, t = self.x0, 0.0, 0.0
        notch = "P1"
        rows = [] if record else None
        energy = e_brake = 0.0
        changes = 0
        next_decision = 0.0
        braking = final_coast = pattern = hold_brake = False
        coast_since = 0.0          # 今の惰行を始めた時刻（定速保持で遅い方の惰行を t_slow 秒続けるため）
        while t < 600.0:
            g = self.track.grade(x)
            cur = self.track.curve(x)
            ceil_v = self.ceiling(x)
            atc = self.track.atc_limit(x)
            if not braking and v >= self.brake_speed(x) - 1e-9:
                braking = True
            if braking:
                nn = "B1"
            elif v >= atc - 0.5:
                nn = "B1"
            elif v >= ceil_v and self._ceiling_falling(x, v):
                # 現示が下がる手前の先読みの線に当たった: 周期の途中でも制動を始めて線に沿う（1秒待つと線に追いつけず、
                # 門前仲町→茅場町の 70→55km/h の地点で上限を1.2km/h 超えていた）
                pattern, nn = True, "B1"
            elif x >= x_coast and not final_coast:
                final_coast, nn, next_decision = True, "C", t + self.decision_dt
            elif t + 1e-9 >= next_decision:
                next_decision = t + self.decision_dt
                a_c = self.vehicle.accel(GSM.FROM_CODE["C"], v, g, cur)
                band = self._hold_band(v, g, cur, a_c)
                # 1秒惰行すると上限に届く（下り勾配）。1秒ごとの判断で上限を超えすぎないよう、届く前に制動する
                reach_ceiling = v + max(a_c, 0.0) * self.decision_dt >= ceil_v - 0.2
                # 下り勾配で上限に届いて制動したら、幅だけ下がるまで制動を続ける（1秒ずつの制動を2〜3秒おきに入れない）
                if hold_brake and (v <= ceil_v - band or a_c <= 0.05):
                    hold_brake = False
                if final_coast:
                    if reach_ceiling and a_c > 0.05:
                        hold_brake = True
                    nn = "B1" if (reach_ceiling or hold_brake) else "C"
                else:
                    target = min(v_hold, ceil_v)
                    if pattern and (v <= target - self.band or not self._ceiling_falling(x, v)):
                        pattern = False
                    if self._ceiling_falling(x, v) and v >= ceil_v - 0.3:
                        pattern, nn = True, "B1"                  # 現示が下がる手前: 先読みの線に沿って制動を続ける
                    elif pattern:
                        nn = "B1"
                    elif hold_brake:
                        nn = "B1"
                    elif reach_ceiling and a_c > -0.05:
                        hold_brake, nn = a_c > 0.05, "B1"         # 下り勾配で惰行でも上限に届く: 上限で制動（幅だけ下がるまで続ける）
                    elif v >= target:
                        nn = "C"                                  # 保持の速度に達した: 惰行（下り勾配なら上限までは惰行で上がってよい）
                    else:
                        # 1秒力行すると上限を超えるなら力行しない（上限の少し下で1秒力行すると2km/h 前後上がり、上限を超えていた）
                        a_p = self.vehicle.accel(GSM.FROM_CODE["P1"], v, g, cur)
                        power_ok = v + a_p * self.decision_dt <= ceil_v - 0.2
                        # 惰行で十分加速する急な下り（+0.5km/h/s 以上）では力行しない（制動で幅の下端を少し割ると、−35‰ で1秒力行していた）。
                        # 上り・平坦の定速保持では、遅い方の惰行を t_slow 秒続けてから力行し直す（1秒力行・4秒惰行の繰り返しにしない）。
                        # ただし幅の2倍より遅くなったら待たない
                        steep_down = a_c > 0.5
                        coast_short = notch == "C" and t - coast_since < self.t_slow - 1e-9 and v > target - 2.0 * band
                        if v <= target - band:
                            nn = "P1" if (power_ok and not steep_down and not coast_short) else "C"
                        elif notch == "P1" and power_ok:
                            nn = "P1"                             # 帯の中は今のノッチを続ける（制動はやめる）
                        else:
                            nn = "C"
            else:
                nn = notch
            if nn != notch:
                changes += 1
                notch = nn
                if nn == "C":
                    coast_since = t
            act = GSM.FROM_CODE[notch]
            a = self.vehicle.accel(act, v, g, cur)
            f = self.vehicle.tractive_force(v) if notch == "P1" else 0.0
            if record:
                rows.append((t, x, v, notch, g, ceil_v, atc))
            dx_m = (v / 3.6) * sub_dt
            energy += f * LC.GRAVITY * dx_m
            if notch == "B1":
                e_brake += -self.vehicle.DECELERATE * LC.FACTOR_OF_INERTIA * LC.GRAVITY * dx_m
            nv = max(0.0, v + a * sub_dt)
            x += (v / 3600.0) * sub_dt + (a / 3600.0) * (sub_dt ** 2)
            v = nv
            t += sub_dt
            if x >= self.x1:
                break
            if v <= 1e-6 and t > 1.0 and not braking:
                return dict(ok=False, time=t, stop_err=(self.x1 - x) * 1000.0, energy=energy, e_brake=e_brake,
                            changes=changes, rows=rows, coast=x_coast, v_hold=v_hold)
            if v <= 1e-6 and braking:
                break
        ok = abs(x - self.x1) * 1000.0 < 30.0
        return dict(ok=ok, time=t, x_end=x, v_end=v, stop_err=(x - self.x1) * 1000.0, energy=energy,
                    e_brake=e_brake, changes=changes, rows=rows, coast=x_coast, v_hold=v_hold)


def min_running_time(sol):
    """最短の運転時分（天井まで力行して、駅に止まる制動曲線に乗るまで惰行しない）[秒]。"""
    r = sol.simulate(sol.speed_cap, sol.x1, 0.05)
    return r["time"] if r["ok"] else None


def v_std_rows(sol, res, step_m=1.0):
    """1m おきの (位置[内部 km], キロ程, v_std, t_std)。駅の発車（速度0）から到着（速度0）まで。"""
    rows = res["rows"]
    xs = np.array([r[1] for r in rows])
    vs = np.array([r[2] for r in rows])
    ts = np.array([r[0] for r in rows])
    grid = np.arange(sol.x0, sol.x1 + 1e-9, step_m / 1000.0)
    idx = np.searchsorted(xs, grid, side="left")
    idx = np.clip(idx, 0, len(xs) - 1)
    out = []
    for g, i in zip(grid, idx):
        out.append((g, sol.track.to_kilometrage(g), float(vs[i]), float(ts[i])))
    out[-1] = (sol.x1, sol.track.to_kilometrage(sol.x1), 0.0, float(res["time"]))
    out[0] = (sol.x0, sol.track.to_kilometrage(sol.x0), 0.0, 0.0)
    return out


def summarize(sol, res):
    """meta・まとめの表に書く値（パターン探索・DP で共通）。"""
    rows = res["rows"]
    used = {}
    for r in rows:
        used[r[3]] = used.get(r[3], 0.0) + LC.SUB_DT
    n_short, saw = DPM.short_phases(rows, sol.x0)
    return {"arrival_time": round(res["time"], 2), "stop_error_m": round(-res["stop_err"], 3),
            "v_max": round(max(r[2] for r in rows), 2), "max_over_atc_kmh": round(max(r[2] - r[6] for r in rows), 2),
            "energy_kJ_per_t": round(res["energy"] / 1000, 2), "brake_kJ_per_t": round(res["e_brake"] / 1000, 2),
            "notch_changes": res["changes"], "short_phases": n_short, "sawtooth": saw,
            "notch_seconds": {LC.NOTCH_LABEL_JA[c]: round(used.get(c, 0.0), 1) for c in NOTCHES},
            "phases": [{"notch": LC.NOTCH_LABEL_JA[p[0]], "seconds": round(p[1], 1), "from_m": round(p[2], 1),
                        "to_m": round(p[3], 1), "v_from": round(p[4], 1), "v_to": round(p[5], 1)}
                       for p in DPM.phases(rows, sol.x0)]}


def choose(sol, cands, mu):
    """標準運転時分に間に合う候補のうち、5秒未満の相（自分から切り替えたもの）の無い方を優先して、力行仕事 + μ×切り替え の
    小さい方の名前（DP の目的と同じ物差し）。

    5秒未満の相を避けるのは、プロンプトのノコギリ運転の上限が「直前の相が5秒未満なら、今の相の最初の5秒」に当たるため
    （パターン探索は定速保持の1秒の力行・惰行開始点の手前の0.3秒の力行などを含み、標準運転曲線どおりに走ると次の惰行が減点される）。
    """
    ok = {k: r for k, r in cands.items() if r is not None and r["ok"] and r["time"] <= sol.target_time + 1e-9}
    if not ok:
        return None
    return min(ok, key=lambda k: (DPM.short_phases(ok[k]["rows"], sol.x0)[0] > 0, ok[k]["energy"] + mu * ok[k]["changes"]))


def plot_section(sol, res, method, alts, path, v_hold=None):
    """区間の標準運転曲線（generate_standard_curve_multi.plot_curve と同じ書式）。採用しなかった方の曲線を破線で重ね、両方の値を書く。"""
    L = LC.NOTCH_LABEL_JA
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, 9), height_ratios=[3, 1], sharex=True)
    xs = np.array([r[1] for r in res["rows"]]) - sol.x0
    vs = np.array([r[2] for r in res["rows"]])
    ns = [r[3] for r in res["rows"]]
    for s in sol.track.grade_sections(sol.x0, sol.x1):
        g = s["grade"]
        col = "#ffdddd" if g > 0 else ("#ddddff" if g < 0 else "#f2f2f2")
        ax.axvspan((s["start"] - sol.x0) * 1000, (s["end"] - sol.x0) * 1000, color=col, zorder=0)
        if abs(g) >= 3.0 and (s["end"] - s["start"]) * 1000 > 60:
            ax.text(((s["start"] + s["end"]) / 2 - sol.x0) * 1000, 4.5, f"{g:+.0f}‰", ha="center", fontsize=8, color="#666", zorder=1)
        ax2.axvspan((s["start"] - sol.x0) * 1000, (s["end"] - sol.x0) * 1000, color=col, zorder=0)
    step_x, step_y = [], []
    for s in sol.track.limit_sections(sol.x0, sol.x1):
        step_x += [(s["start"] - sol.x0) * 1000, (s["start"] + s["distance"] - sol.x0) * 1000]
        step_y += [s["speed_limit"], s["speed_limit"]]
    ax.plot(step_x, step_y, "k--", lw=1.2, alpha=0.7, label="ATC現示", zorder=3)
    cx = np.arange(sol.x0, sol.x1, 0.001)
    ax.plot((cx - sol.x0) * 1000, [sol.ceiling(x) for x in cx], color="#888", lw=1.0, ls=":",
            label=f"上限（現示−{sol.atc_margin:g}km/h を先読み）", zorder=3)
    bx = np.arange(max(sol.x0, sol._bx0), sol.x1, 0.001)
    ax.plot((bx - sol.x0) * 1000, [sol.brake_speed(x) for x in bx], color="#bbb", lw=1.0, ls="-.", label="制動曲線", zorder=2)
    for name, r in alts.items():
        ax.plot((np.array([q[1] for q in r["rows"]]) - sol.x0) * 1000, [q[2] for q in r["rows"]], color=ALT_COLOR, lw=1.4, ls="--",
                alpha=0.9, label=f"{METHOD_JA[name]}（比較・採用せず）", zorder=6)
    seen = set()
    i = 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[i]:
            j += 1
        lbl = None
        if ns[i] not in seen:
            seen.add(ns[i])
            lbl = L[ns[i]]
        ax.plot(xs[i:j + 2] * 1000, vs[i:j + 2], color=LC.NOTCH_COLOR[ns[i]], lw=2.4, label=lbl, zorder=5)
        i = j + 1
    ax.axvline((res["coast"] - sol.x0) * 1000, color="#999", lw=1.0, ls="--", zorder=4)
    ax.text((res["coast"] - sol.x0) * 1000, 0.6, " 惰行開始", fontsize=9, color="#444", bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
    ax.set_ylabel("速度 [km/h]")
    ax.set_ylim(0, max(80, vs.max() * 1.15))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.set_title(f"{sol.dep['name']} → {sol.arr['name']}  {sol.distance_km * 1000:.1f} m / 標準 {sol.target_time:.0f} s   [{sol.vehicle.name}]"
                 f"   採用: {METHOD_JA[method]}")
    gx = np.arange(sol.x0, sol.x1, 0.001)
    ax2.plot((gx - sol.x0) * 1000, [sol.track.grade(x) for x in gx], color="#333", lw=1.4)
    ax2.axhline(0, color="#999", lw=0.8)
    ax2.set_ylabel("勾配 [‰]")
    ax2.set_xlabel("出発駅からの距離 [m]")
    ax2.grid(alpha=0.3)
    sm = summarize(sol, res)
    lines = [f"採用: {METHOD_JA[method]}　到着 {res['time']:.2f} s（標準 {sol.target_time:.0f} s）／停止位置誤差 {-res['stop_err']:+.3f} m"
             f"／最高速度 {vs.max():.1f} km/h" + (f"／定速保持 {v_hold:.2f} km/h" if method == "pattern" and v_hold else ""),
             f"　力行仕事 {res['energy'] / 1000:.1f} kJ/t ／制動仕事 {res['e_brake'] / 1000:.1f} kJ/t ／ノッチ切替 {res['changes']} 回"
             f" ／5秒未満の相 {sm['short_phases']}（ノコギリ運転 {sm['sawtooth']}）"]
    for name, r in alts.items():
        sa = summarize(sol, r)
        lines.append(f"比較: {METHOD_JA[name]}　力行仕事 {r['energy'] / 1000:.1f} kJ/t（採用より {(r['energy'] / res['energy'] - 1) * 100:+.0f}%）"
                     f" ／制動仕事 {r['e_brake'] / 1000:.1f} kJ/t ／ノッチ切替 {r['changes']} 回 ／5秒未満の相 {sa['short_phases']}"
                     f"（ノコギリ運転 {sa['sawtooth']}）／到着 {r['time']:.2f} s")
    fig.text(0.012, 0.012, "\n".join(lines), fontsize=9, va="bottom", bbox=dict(fc="white", ec="#ccc", alpha=0.9))
    fig.tight_layout(rect=[0, 0.075, 1, 1])
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_all(results, track, margin, path):
    GSM.setup_japanese_font()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(16, 9), height_ratios=[3, 1], sharex=True)
    x_end = track.stations[-1]["position"]
    # 勾配の帯
    for s in track.grade_sections(0.0, x_end):
        g = s["grade"]
        col = "#ffdddd" if g > 0 else ("#ddddff" if g < 0 else "#f2f2f2")
        for a in (ax, ax2):
            a.axvspan(s["start"], s["end"], color=col, zorder=0)
    # ATC 現示（生の階段）と余裕を引いた天井
    sx, sy = [], []
    for s in track.limit_sections(0.0, x_end):
        sx += [s["start"], s["start"] + s["distance"]]
        sy += [s["speed_limit"], s["speed_limit"]]
    ax.plot(sx, sy, "k--", lw=1.2, alpha=0.8, label="ATC 現示", zorder=3)
    first = True
    for it in results:
        sol = it["sol"]
        cx = np.arange(sol.x0, sol.x1, 0.001)
        ax.plot(cx, [sol.ceiling(x) for x in cx], color="#888", lw=1.0, ls=":", zorder=3,
                label=f"上限（現示−{margin:g}km/h を先読み）" if first else None)
        first = False
    # 採用しなかった方（比較）
    first = True
    for it in results:
        for name, r in it["alts"].items():
            ax.plot([q[1] for q in r["rows"]], [q[2] for q in r["rows"]], color=ALT_COLOR, lw=1.1, ls="--", alpha=0.9, zorder=6,
                    label="採用しなかった方（比較）" if first else None)
            first = False
    # 標準運転曲線（ノッチ別）
    seen = set()
    for it in results:
        rows = it["res"]["rows"]
        xs = np.array([r[1] for r in rows])
        vs = np.array([r[2] for r in rows])
        ns = [r[3] for r in rows]
        i = 0
        while i < len(ns):
            j = i
            while j + 1 < len(ns) and ns[j + 1] == ns[i]:
                j += 1
            lbl = None if ns[i] in seen else LC.NOTCH_LABEL_JA[ns[i]]
            seen.add(ns[i])
            ax.plot(xs[i:j + 2], vs[i:j + 2], color=LC.NOTCH_COLOR[ns[i]], lw=2.0, label=lbl, zorder=5)
            i = j + 1
    for s in track.stations:
        for a in (ax, ax2):
            a.axvline(s["position"], color="0.35", lw=0.9)
        ax.text(s["position"], 84, f"{ja(s['name'])}\n{s['km']:.3f}", ha="center", va="top", fontsize=9)
    for it in results:
        sol = it["sol"]
        ax.text((sol.x0 + sol.x1) / 2, 2.0, METHOD_JA[it["method"]], ha="center", fontsize=8, color="#555")
    ax.set_ylim(0, 90)
    ax.set_ylabel("速度 [km/h]")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=10, frameon=False)
    ax.set_title(f"東西線 B線（中野方面）東陽町→九段下の標準運転曲線（15000系・3ノッチ・ATC 現示−{margin:g}km/h を超えない）", fontsize=12)
    ax.grid(alpha=0.3)
    gx = np.arange(0.0, x_end, 0.001)
    ax2.plot(gx, [track.grade(x) for x in gx], color="#333", lw=1.3)
    ax2.axhline(0, color="#999", lw=0.8)
    ax2.set_ylabel("勾配 [‰]")
    ax2.set_xlabel("東陽町からの距離 [km]（キロ程は中野起点で、進行方向に減る）")
    ax2.grid(alpha=0.3)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_diagram(results, track, path):
    GSM.setup_japanese_font()
    fig, ax = plt.subplots(figsize=(13, 7))
    t0 = 0.0
    ticks = []
    for k, it in enumerate(results):
        sol, res = it["sol"], it["res"]
        rows = res["rows"][::20]
        ax.plot([t0 + r[0] for r in rows], [track.to_kilometrage(r[1]) for r in rows], color="#2a6fdb", lw=1.8)
        t_arr = t0 + res["time"]
        ticks.append((t0, sol.dep["name"], "発"))
        ticks.append((t_arr, sol.arr["name"], "着"))
        if k + 1 < len(results):
            dwell = float(sol.arr.get("stay_time") or 0.0)
            ax.plot([t_arr, t_arr + dwell], [sol.arr["km"]] * 2, color="#2a6fdb", lw=3.0, solid_capstyle="butt")
            t0 = t_arr + dwell
    for s in track.stations:
        ax.axhline(s["km"], color="0.6", lw=0.8, ls="--")
        ax.text(-5, s["km"], ja(s["name"]), ha="right", va="center", fontsize=9)
    ax.set_xlabel("東陽町を発車してからの時刻 [秒]（停車は各駅の標準停車時間 stay_a_time）")
    ax.set_ylabel("キロ程 [km]（中野起点）")
    ax.set_title(f"標準運転時分と標準停車時間で引いたダイヤ（東陽町→九段下 {ticks[-1][0]:.0f} 秒）", fontsize=12)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return ticks


def main(argv=None):
    ap = argparse.ArgumentParser(description="東西線 B線 東陽町→九段下の標準運転曲線（3ノッチ・ATC 現示に触れない運転）")
    ap.add_argument("--section", type=int, default=None, help="区間（0=東陽町→木場 … 6=竹橋→九段下。省略で全区間）")
    ap.add_argument("--method", choices=("best", "dp", "pattern"), default="best",
                    help="解き方（best=両方で解いて区間ごとに良い方〔既定〕・dp=動的計画法・pattern=パターン探索）")
    ap.add_argument("--mu", type=float, default=DPM.MU, help="切り替え1回の重み[J/t]（既定2000。DP の目的と best の比べ方に使う）")
    ap.add_argument("--atc-margin", type=float, default=ATC_MARGIN, help="ATC 現示から下げる余裕[km/h]（既定1）")
    ap.add_argument("--hold-band", type=float, default=HOLD_BAND, help="定速保持の幅の最小[km/h]（パターン探索。既定2。保持の速度に達したら惰行し、この幅だけ下がったら力行）")
    ap.add_argument("--t-slow", type=float, default=T_SLOW, help="定速保持で遅い方の相が続く最短の秒（パターン探索。既定5。幅をこれに合わせて広げる）")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    jp = GSM.setup_japanese_font()
    os.makedirs(OUT_DIR, exist_ok=True)
    track = get_track(LINE)
    sections = [a.section] if a.section is not None else list(range(len(track.stations) - 1))
    results, metas = [], []
    for sec in sections:
        sol = StandardCurve3(LINE, sec, atc_margin=a.atc_margin, hold_band=a.hold_band, t_slow=a.t_slow)
        tmin = min_running_time(sol)
        print(f"\n=== [{sec}] {ja(sol.dep['name'])} → {ja(sol.arr['name'])}  {sol.distance_km * 1000:.1f} m / 標準 {sol.target_time:.0f} 秒"
              f" / 最短 {tmin:.1f} 秒 / 上限 {sol.speed_cap:.1f} km/h（現示−{a.atc_margin:g}）===" if tmin else
              f"\n=== [{sec}] {ja(sol.dep['name'])} → {ja(sol.arr['name'])}  最短の走りでも駅に着けません ===")
        cands, vh, dp_info = {}, None, {}
        if a.method in ("best", "pattern"):
            try:
                cands["pattern"], vh = sol.optimize(verbose=not a.quiet)
            except RuntimeError as e:
                print(f"  ✗ パターン探索: {e}")
                cands["pattern"] = None
        if a.method in ("best", "dp"):
            dp = DPM.TimeDP(sol)
            dp.check_physics()
            r = dp.optimize(mu=a.mu, verbose=not a.quiet)
            if r is None:
                print("  ✗ 動的計画法: 標準運転時分に間に合う運転曲線が見つかりません")
            else:
                dp_info = {"phi_s": r["phi"], "deadline_s": round(r["deadline"], 3), "policy_overrides": r["guards"]}
            cands["dp"] = r
        method = choose(sol, cands, a.mu)
        if method is None:
            metas.append({"section": sec, "departure": ja(sol.dep["name"]), "arrival": ja(sol.arr["name"]),
                          "target_time": sol.target_time, "min_time": tmin, "error": "標準運転時分に間に合う運転曲線が見つかりません"})
            continue
        res = cands[method]
        alts = {k: r for k, r in cands.items() if k != method and r is not None}
        for k, r in cands.items():
            if r is None:
                continue
            sm = summarize(sol, r)
            print(f"  {'→ 採用 ' if k == method else '   比較 '}{METHOD_JA[k]:<6}: 到着 {r['time']:6.2f} 秒 / 停止位置誤差 {sm['stop_error_m']:+.3f} m"
                  f" / 力行仕事 {sm['energy_kJ_per_t']:6.1f} kJ/t / 制動仕事 {sm['brake_kJ_per_t']:6.1f} kJ/t / ノッチ切替 {r['changes']:2d} 回"
                  f" / 5秒未満の相 {sm['short_phases']}（ノコギリ {sm['sawtooth']}）/ 最高 {sm['v_max']:.1f} km/h / 現示との差の最大 {sm['max_over_atc_kmh']:+.1f}")
        base = f"{sec}_{ja(sol.dep['name'])}_{ja(sol.arr['name'])}"
        dep0, arr0 = sol.dep, sol.arr
        sol.dep, sol.arr = {**dep0, "name": ja(dep0["name"])}, {**arr0, "name": ja(arr0["name"])}   # 図の題は日本語の駅名
        plot_section(sol, res, method, alts, os.path.join(OUT_DIR, base + ".png"), v_hold=vh)
        sol.dep, sol.arr = dep0, arr0
        GSM.write_csv(sol, res, os.path.join(OUT_DIR, base + ".csv"))
        with open(os.path.join(OUT_DIR, f"v_std_{sec}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["position", "kilometrage", "v_std", "t_std"])
            for x, km, v, t in v_std_rows(sol, res):
                w.writerow([f"{x:.6f}", f"{km:.6f}", f"{v:.4f}", f"{t:.3f}"])
        m = {"section": sec, "departure": ja(sol.dep["name"]), "arrival": ja(sol.arr["name"]),
             "departure_km": sol.dep["km"], "arrival_km": sol.arr["km"], "distance_m": round(sol.distance_km * 1000, 1),
             "target_time": sol.target_time, "min_time": round(tmin, 2) if tmin else None,
             "method": method, "v_hold": vh if method == "pattern" else None,
             "coast_start_m": round((res["coast"] - sol.x0) * 1000, 1), **summarize(sol, res),
             "dwell_at_arrival_s": sol.arr.get("stay_time"),
             "candidates": {k: {**summarize(sol, r), **({"v_hold": vh} if k == "pattern" else dp_info)}
                            for k, r in cands.items() if r is not None}}
        with open(os.path.join(OUT_DIR, base + "_meta.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        metas.append(m)
        results.append({"sec": sec, "sol": sol, "res": res, "vh": vh, "method": method, "alts": alts})

    if a.section is None and results:
        plot_all(results, track, a.atc_margin, os.path.join(OUT_DIR, "standard_curve_all.png"))
        ticks = plot_diagram(results, track, os.path.join(OUT_DIR, "standard_diagram.png"))
        print(f"\n東陽町→九段下: 走行 {sum(it['res']['time'] for it in results):.0f} 秒＋停車 "
              f"{sum(float(it['sol'].arr.get('stay_time') or 0) for it in results[:-1]):.0f} 秒＝{ticks[-1][0]:.0f} 秒")
        with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"line": LC.get_line(LINE)["name"], "vehicle": LC.get_vehicle(LC.get_line(LINE)["vehicle"])["name"],
                       "notches": list(NOTCHES), "atc_margin_kmh": a.atc_margin, "method": a.method, "mu_J_per_t": a.mu,
                       "dp_t_min_s": DPM.T_MIN, "hold_band_kmh": a.hold_band, "t_slow_s": a.t_slow, "decision_dt_s": DECISION_DT,
                       "atc_mode": "anticipatory", "sections": metas}, f, ensure_ascii=False, indent=2)

    print("\n================ まとめ ================")
    print(f"{'区間':<16}{'距離':>8}{'標準':>6}{'最短':>7}{'到着':>8}{'誤差':>9}{'最高':>7}{'現示差':>7}{'力行仕事':>10}{'切替':>5}  採用（比較: 力行仕事・切替）")
    for m in metas:
        nm = f"[{m['section']}] {m['departure']}→{m['arrival']}"
        if "error" in m:
            print(f"{nm:<16}  ✗ {m['error']}")
            continue
        other = "・".join(f"{METHOD_JA[k]} {c['energy_kJ_per_t']:.1f}・{c['notch_changes']}" for k, c in m["candidates"].items() if k != m["method"])
        print(f"{nm:<16}{m['distance_m']:7.0f}m{m['target_time']:5.0f}s{m['min_time']:6.1f}s{m['arrival_time']:7.1f}s"
              f"{m['stop_error_m']:+8.3f}m{m['v_max']:7.1f}{m['max_over_atc_kmh']:+7.1f}"
              f"{m['energy_kJ_per_t']:8.1f}kJ/t{m['notch_changes']:4d}  {METHOD_JA[m['method']]}" + (f"（{other}）" if other else ""))
    print(f"→ {OUT_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
