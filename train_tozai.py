# -*- coding: utf-8 -*-
"""
東西線（`*_tozai` 系）の列車と標準運転曲線の表（2026-10-24・設計メモ §10.60）。

  TrainTozai … 15000系の列車（train_multi.TrainMulti の物理そのまま）を、山形の環境が使う `train.Train` と同じ形で使えるようにしたもの。
               ノッチは 3つの Actions（惰行・力行・制動）を P1・C・B1 に読み替える。制限速度は ATC 現示（先頭位置で判定）。
  VStdTable  … 標準運転曲線（standard_curve_tozai.py の出力）を位置から引く: v_std・通過時刻・その地点の標準運転曲線のノッチ・
               最初の力行（加速区間）の終わり。表が無ければ standard_curve_tozai.py を実行するよう例外を出す
               （黙って0を返すと「標準からのずれ」が今の速度そのものになり、静かに壊れるため）。
"""
import os
import csv
from bisect import bisect_right

from actions import Actions
from actions_multi import FROM_CODE
import config_tozai as CFG
from train_multi import TrainMulti

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_TO_CODE = {Actions.acceleration: "P1", Actions.coasting: "C", Actions.deceleration: "B1"}
NOTCH_JA = {"P1": "力行", "C": "惰行", "B1": "制動"}


class TrainTozai(TrainMulti):
    """15000系（10両）の列車。`train.Train` と同じ使い方（step・set_states・front_sections など）ができる。"""

    def __init__(self, target_station, position=0.0, speed=0.0, weight_correction=1.0):
        super().__init__(target_station, position, speed, line_name=CFG.LINE, weight_correction=weight_correction)

    def step(self, action, time_step):
        """TrainMulti.step と同じ積分（0.01秒刻み）。TrainMulti は位置が負だと進まないので、後続列車が東陽町の手前の
        仮想の駅（負の位置）から走れるよう、その判定だけ外して同じ式で進める。"""
        code = FROM_CODE[_TO_CODE[Actions(int(action))]]
        h = self.time_step_base
        x, v = self.position, self.speed
        for _ in range(int(round(time_step / h))):
            acc = self.vehicle.accel(code, v, self.track.grade(x), self.track.curve(x), self.WEIGTH_CORRECTION)
            if v + acc * h >= 0:
                x += (v / 3600.0) * h + (acc / 3600.0) * (h ** 2)
                v += acc * h
            else:
                x += (v ** 2) / (2.0 * abs(acc) * 3600.0) if acc < 0 else 0.0
                v = 0.0
        self.set_states(v, x)

    @property
    def front_sections(self):
        """今の位置から目標の駅までを ATC 現示ごとに区切った [{"distance": km, "speed_limit": km/h}]（track.get_front_sections と同じ形）。"""
        start, end = self.position, self.TARGET_STATION
        if end <= start:
            return []
        tr = self.track
        out = []
        cur = tr.atc_limit(start)
        for s, v in zip(tr.limit_starts, tr.limit_vals):
            if s <= start:
                continue
            if s >= end:
                break
            out.append({"distance": s - start, "speed_limit": cur})
            start, cur = s, v
        out.append({"distance": end - start, "speed_limit": cur})
        return out

    @property
    def front_grades(self):
        """今の位置から目標の駅までを勾配ごとに区切った [{"distance": km, "grade": ‰}]（track.get_front_grades と同じ形）。"""
        start, end = self.position, self.TARGET_STATION
        if end <= start:
            return []
        tr = self.track
        bounds = sorted({b for b in tr.grade_starts + tr.grade_ends if start < b < end})
        out = []
        for b in bounds:
            out.append({"distance": b - start, "grade": tr.grade(start + 1e-9)})
            start = b
        out.append({"distance": end - start, "grade": tr.grade(start + 1e-9)})
        # 同じ勾配が続く切れ目はまとめる（山形の表は区間ごとに1行）
        merged = []
        for g in out:
            if merged and merged[-1]["grade"] == g["grade"]:
                merged[-1]["distance"] += g["distance"]
            else:
                merged.append(dict(g))
        return merged

    @property
    def current_speed_limit(self):
        return self.track.atc_limit(self.position)


class VStdTable:
    """標準運転曲線の速度・通過時刻・ノッチを位置から引く（環境・特徴量・プロンプトから使う）。"""

    def __init__(self, curve_dir=None):
        d = os.path.join(BASE_DIR, curve_dir or CFG.STANDARD_CURVE_DIR)
        self.sections = []
        for sec in range(CFG.N_SECTIONS):
            path = os.path.join(d, f"v_std_{sec}.csv")
            if not os.path.exists(path):
                raise FileNotFoundError(f"標準運転曲線の表が見つかりません: {path}\n"
                                        f"  先に `uv run python standard_curve_tozai.py` を実行してください。")
            xs, vs, ts = [], [], []
            with open(path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    xs.append(float(row["position"]))
                    vs.append(float(row["v_std"]))
                    ts.append(float(row["t_std"]))
            a, b = CFG.STATIONS[sec], CFG.STATIONS[sec + 1]
            base = f"{sec}_{a['name_ja']}_{b['name_ja']}.csv"
            nx, nn = [], []
            with open(os.path.join(d, base), "r", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    nx.append(float(row["position_km"]))
                    nn.append(row["notch"])
            # 最初の力行（発車からの加速）が終わる位置
            k = next((i for i in range(1, len(nn)) if nn[i] != nn[0]), len(nn) - 1)
            self.sections.append({"x": xs, "v": vs, "t": ts, "nx": nx, "nn": nn, "accel_end": nx[k]})

    def _lookup(self, section, position, key):
        s = self.sections[min(max(int(section), 0), len(self.sections) - 1)]
        xs, arr = s["x"], s[key]
        if position <= xs[0]:
            return arr[0]
        if position >= xs[-1]:
            return arr[-1]
        i = bisect_right(xs, position) - 1
        span = xs[i + 1] - xs[i]
        r = 0.0 if span <= 0 else (position - xs[i]) / span
        return arr[i] + r * (arr[i + 1] - arr[i])

    def v_std(self, section, position):
        return self._lookup(section, position, "v")

    def t_std(self, section, position):
        """区間の発車からの標準運転曲線の通過時刻[秒]"""
        return self._lookup(section, position, "t")

    def notch(self, section, position):
        """その地点で標準運転曲線が使っているノッチ（"P1"・"C"・"B1"）。"""
        s = self.sections[min(max(int(section), 0), len(self.sections) - 1)]
        i = bisect_right(s["nx"], position) - 1
        return s["nn"][min(max(i, 0), len(s["nn"]) - 1)]

    def accel_end(self, section):
        """標準運転曲線が区間の発車から最初に力行をやめる位置[km]"""
        return self.sections[min(max(int(section), 0), len(self.sections) - 1)]["accel_end"]


_VSTD = None


def get_vstd():
    global _VSTD
    if _VSTD is None:
        _VSTD = VStdTable()
    return _VSTD


if __name__ == "__main__":
    t = get_vstd()
    for sec in range(CFG.N_SECTIONS):
        a, b = CFG.STATIONS[sec], CFG.STATIONS[sec + 1]
        mid = (a["position"] + b["position"]) / 2
        print(f"区間{sec} {a['name_ja']}→{b['name_ja']}: 加速区間の終わり {(t.accel_end(sec) - a['position']) * 1000:6.1f} m"
              f" / 中間点 v_std {t.v_std(sec, mid):5.1f} km/h・ノッチ {NOTCH_JA[t.notch(sec, mid)]}・通過 {t.t_std(sec, mid):5.1f}s")
    tr = TrainTozai(CFG.STATIONS[3]["position"], CFG.STATIONS[2]["position"] + 0.1, 40.0)
    print("門前仲町+100m の front_sections:", [(round(s['distance'] * 1000), s['speed_limit']) for s in tr.front_sections])
    print("門前仲町+100m の front_grades  :", [(round(g['distance'] * 1000), g['grade']) for g in tr.front_grades])
