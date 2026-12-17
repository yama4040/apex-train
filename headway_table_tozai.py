# -*- coding: utf-8 -*-
"""
東西線（`*_tozai` 系）の**列車間隔の標準表**（間隔調整モードの基準。2026-10-24・設計メモ §10.60）。山形の headway_table_ymulti と同じ作り。

間隔の偏り（先行までの時間 − 後続が自列車に達する時間）は全列車が定時でも0にならないので、標準状態（先行・後続とも定時・
自列車は標準運転）の偏りを位置ごとに表にし、そこからの乖離で間隔調整を判断する。距離は区間の平均速度（距離÷標準運転時分）で時間に直す。

表を作る: uv run python headway_table_tozai.py   （先行列車の標準の走行表 input/f_train_tozai/std_std.csv が要る）
表が無いうちは標準の偏りを0として動く（表を作るとき・先行列車の走行表を作るとき）。

【2026-10-26（山形 v13・利用者の判断）】後続が自列車の位置に着くまでの時間に、後続が途中の駅で止まる標準停車（その駅の stay_a_time）を足す
（山形の headway_table_ymulti と同じ。後続が駅に着いた瞬間に乖離が跳ねないように）。標準表は v12 までの定義の偏りと標準状態の後続の位置を持ち、
引くときに「標準状態で後続が途中で止まる駅の標準停車の合計」を正確な位置で数えて差し引く。変更前の表は headway_table_tozai/backup_20261026_before_v13/
"""
import os
import csv
import bisect

import config_tozai as CFG

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "headway_table_tozai")
REF_FORWARD_CSV = CFG.f_train_csv("std")
REF_HEADWAY = CFG.STD_DEPARTURE_INTERVAL
REF_BACKWARD_DELAY = 0.0
V_REF_KMH = [(b["position"] - a["position"]) * 1000.0 / rt * 3.6
             for a, b, rt in zip(CFG.STATIONS, CFG.STATIONS[1:], CFG.RUNNING_TIMES)]
CAP_S = 600.0


STATION_EPS_KM = 0.002


def upcoming_dwell_s(follower_pos, stations, x_ego, dwell_extra=0.0):
    """後続が自列車の位置 x_ego に着くまでに止まる駅（後続の前方で x_ego より手前。今止まっている駅と仮想の起点は含めない）の標準停車の合計[秒]。
    stations は後続の駅の並び（先頭が仮想の起点、2番目以降が CFG.STATIONS の順）。"""
    return sum(CFG.std_dwell(i - 1) + dwell_extra for i, s in enumerate(stations)
               if i >= 1 and follower_pos + STATION_EPS_KM < s < x_ego - 1e-6)


def headways_v12(env):
    """山形 v12 までと同じ定義の (H_f, H_b)。標準表の偏り（imbalance_std）はこの定義で記録する。"""
    v = V_REF_KMH[min(env.section, len(V_REF_KMH) - 1)] / 3.6
    fp = env.fowerd_train_position
    hf = CAP_S if fp is None else min(CAP_S, max(0.0, fp - env.position) * 1000.0 / v)
    b = getattr(env, "backward_train", None)
    hb = CAP_S if b is None else min(CAP_S, max(0.0, env.position - b.position) * 1000.0 / v + b.remaining_hold_s())
    return hf, hb


def headways(env):
    """(先行までの時間, 後続が自列車に達する時間)[秒]。距離を区間の平均速度で割り、後続の発車待ちと、後続が途中の駅で止まる
    標準停車を足す（2026-10-26。山形 v13 と同じ）。"""
    hf, hb = headways_v12(env)
    b = getattr(env, "backward_train", None)
    if b is not None:
        hb = min(CAP_S, hb + upcoming_dwell_s(b.position, b.stations, env.position, getattr(b, "dwell_extra", 0.0)))
    return hf, hb


class HeadwayTable:
    def __init__(self):
        self.sections = []
        self.missing = False
        for sec in range(CFG.N_SECTIONS):
            path = os.path.join(OUT_DIR, f"headway_{sec}.csv")
            if not os.path.exists(path):
                self.missing = True
                self.sections.append({"x": [0.0], "i": [0.0]})
                continue
            xs, ims, fps = [], [], []
            with open(path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    xs.append(float(row["position"]))
                    ims.append(float(row["imbalance_std"]))
                    fps.append(float(row["follower_pos"]) if row.get("follower_pos") not in (None, "") else float("nan"))
            self.sections.append({"x": xs, "i": ims, "f": fps})

    def standard_v12(self, section, position):
        s = self.sections[min(max(int(section), 0), len(self.sections) - 1)]
        xs, ys = s["x"], s["i"]
        if position <= xs[0]:
            return ys[0]
        if position >= xs[-1]:
            return ys[-1]
        k = bisect.bisect_left(xs, position)
        x0, x1, y0, y1 = xs[k - 1], xs[k], ys[k - 1], ys[k]
        return y0 if x1 == x0 else y0 + (y1 - y0) * (position - x0) / (x1 - x0)

    def standard_dwell(self, section, position):
        """標準状態で、後続が自列車の位置に着くまでに途中の駅で止まる標準停車の合計[秒]（駅は正確な位置で数える）。"""
        s = self.sections[min(max(int(section), 0), len(self.sections) - 1)]
        fs = s.get("f") or []
        if not fs or any(f != f for f in fs):
            return 0.0
        k = min(max(bisect.bisect_left(s["x"], position), 0), len(s["x"]) - 1)
        if k > 0 and abs(s["x"][k - 1] - position) < abs(s["x"][k] - position):
            k -= 1
        from backward_train_tozai import VIRTUAL_BACK_KM
        stations = [-VIRTUAL_BACK_KM] + [st["position"] for st in CFG.STATIONS]
        return upcoming_dwell_s(fs[k], stations, position)

    def standard(self, section, position):
        return self.standard_v12(section, position) - self.standard_dwell(section, position)

    def deviation(self, section, position, hf, hb):
        return (hf - hb) - self.standard(section, position)


def build(grid_km=0.01):
    from environment_tozai import EnvironmentTozai
    import standard_policy_tozai as SP
    env = EnvironmentTozai()
    env.reset(f_train_csv=REF_FORWARD_CSV, headway=REF_HEADWAY, backward_delay=REF_BACKWARD_DELAY)
    rec = {s: {} for s in range(CFG.N_SECTIONS)}
    st = {}
    for _ in range(40000):
        a = SP.safe(env, SP.follow_action(env, st))
        _, _, done = env.step(int(a))
        if not env.is_dwelling and env.section < CFG.N_SECTIONS:
            hf, hb = headways_v12(env)
            key = round(round(env.position / grid_km) * grid_km, 6)
            rec[env.section].setdefault(key, (hf - hb, env.backward_train.position))
        if done:
            break
    print(f"  基準の走行: {'到着' if env.goal_reached else '失敗 ' + env.fail_reason}（時刻 {env.t:.0f} 秒）")
    os.makedirs(OUT_DIR, exist_ok=True)
    for sec, table in rec.items():
        path = os.path.join(OUT_DIR, f"headway_{sec}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["position", "imbalance_std", "follower_pos"])
            for x in sorted(table):
                w.writerow([f"{x:.6f}", f"{table[x][0]:.3f}", f"{table[x][1]:.6f}"])
        vals = sorted(v[0] for v in table.values()) or [0.0]
        print(f"  区間{sec}: {len(table):4d} 点 → {os.path.basename(path)}  標準の偏り {vals[0]:+.0f} 〜 {vals[-1]:+.0f} 秒（中央 {vals[len(vals) // 2]:+.0f}）")
    return rec


if __name__ == "__main__":
    print("列車間隔の標準表を作ります（先行・後続とも定時、自列車は標準運転）")
    print(f"  先行: {REF_FORWARD_CSV} / 運転間隔 {REF_HEADWAY:.0f}秒 / 換算速度 {[round(v, 1) for v in V_REF_KMH]} km/h")
    build()
