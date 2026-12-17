# -*- coding: utf-8 -*-
"""
**列車間隔の標準表**（間隔調整モードの基準）。

【なぜ必要か】
間隔の偏り `H_f − H_b`（先行までの到達時間 − 後続が自列車に達する時間）は、
**全列車が定時でも 0 にならない**。実測では巡航フェーズの中央値が **−50 秒**だった。
後続の起点（あやめ公園）が羽前成田の 1.927 km 手前にあり、その区間が 15km/h 制限を含んで
180 秒かかるためで、先行が 120 秒ぶん前方なのに後続は実質 180 秒ぶん後方から始まる。

偏りの生値をそのまま基準にすると、**しきい値30秒で走行時間の87.7%**で
「速度を落とせ」が成立してしまい、ちんたら運転を誘発する。

そこで**標準状態（全列車が定時）の偏りを位置の関数として表にし、そこからの乖離**を
調整対象にする。標準配置では乖離0になるので、符号と大きさが意味を持つ。

    乖離 deviation = (H_f − H_b) − 標準表(section, position)

【表の作り方】
先行を定時（headway=120・惰行65・各駅30秒停車）、後続の遅延0として、
**自列車が標準運転曲線 v_std に追従**するシナリオを1本走らせ、位置ごとの偏りを記録する。

単体実行で表を生成・保存する:  uv run python headway_table_ymulti.py
"""
import os
import csv
import bisect

import config_ymulti as CFG

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "headway_table_ymulti")
# 標準表を作るときの基準シナリオ
REF_FORWARD_CSV = "input/f_train_ymulti/coast65_b30_c30.csv"
REF_HEADWAY = CFG.STD_DEPARTURE_INTERVAL      # 120秒
REF_BACKWARD_DELAY = 0.0
# 標準運転曲線の定速保持速度[km/h]（standard_curve_ymulti の実測値）。
# `VStdTable.v_std()` は**発車駅で 0** を返すため、そのまま追従ルールに使うと発進できない。
CRUISE_KMH = [65.25, 54.50]
# 区間の平均速度[km/h]（距離 ÷ 標準運転時間）。距離をダイヤ時間に直す換算に使う
SECTION_DISTANCE_KM = [2.178, 1.377]
V_REF_KMH = [d * 1000.0 / t * 3.6 for d, t in zip(SECTION_DISTANCE_KM, CFG.RUNNING_TIMES)]
# 相手の列車がいない場合に使う上限[秒]
CAP_S = 600.0


def headways(env):
    """(先行までの到達時間, 後続が自列車に達する時間) [秒]。

    距離を**区間の平均速度**で割ってダイヤ時間に直す。瞬時の v_std を使うと
    駅手前で 0 に近づき発散するため、区間一定の換算速度を用いる。
    """
    v = V_REF_KMH[min(env.section, len(V_REF_KMH) - 1)] / 3.6
    fp = env.fowerd_train_position
    hf = CAP_S if fp is None else min(CAP_S, max(0.0, fp - env.position) * 1000.0 / v)
    b = getattr(env, "backward_train", None)
    if b is None:
        hb = CAP_S
    else:
        # **駅で発車を待っている時間を足す**。距離だけで割ると、起点駅に留まっている
        # 後続列車が「すぐ後ろにいる」ように見え、出発遅延が車間に出ない。
        hb = min(CAP_S, max(0.0, env.position - b.position) * 1000.0 / v
                 + b.remaining_hold_s())
    return hf, hb


class HeadwayTable:
    """標準状態の偏りを位置から引く。無ければ生成を促す例外を出す。"""

    def __init__(self):
        self.sections = []
        for section in range(len(CFG.RUNNING_TIMES)):
            path = os.path.join(OUT_DIR, f"headway_{CFG.STATION_INDICES[section]}.csv")
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"間隔の標準表が見つかりません: {path}\n"
                    f"  先に `python headway_table_ymulti.py` を実行してください。")
            xs, ims = [], []
            with open(path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    xs.append(float(row["position"]))
                    ims.append(float(row["imbalance_std"]))
            self.sections.append({"x": xs, "i": ims})

    def standard(self, section, position):
        """標準状態での偏り[秒]（線形補間）"""
        s = self.sections[min(section, len(self.sections) - 1)]
        xs, ys = s["x"], s["i"]
        if position <= xs[0]:
            return ys[0]
        if position >= xs[-1]:
            return ys[-1]
        k = bisect.bisect_left(xs, position)
        x0, x1, y0, y1 = xs[k - 1], xs[k], ys[k - 1], ys[k]
        if x1 == x0:
            return y0
        return y0 + (y1 - y0) * (position - x0) / (x1 - x0)

    def deviation(self, section, position, hf, hb):
        """**標準状態からの乖離**[秒]。正＝前が開き後ろが詰まっている／負＝その逆。"""
        return (hf - hb) - self.standard(section, position)


# =============================================================================
# 表の生成
# =============================================================================
def build(grid_km=0.01):
    """基準シナリオを1本走らせ、位置ごとの標準の偏りを記録する。"""
    from environment_ymulti import EnvironmentYMulti
    from actions import Actions

    import standard_policy_ymulti as SP

    env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule")
    env.reset(f_train_csv=REF_FORWARD_CSV, headway=REF_HEADWAY,
              backward_delay=REF_BACKWARD_DELAY)
    rec = {s: {} for s in range(len(CFG.RUNNING_TIMES))}
    st = {}
    for _ in range(20000):
        # 【2026-10-07 修正】基準の自列車を**標準運転（v_std に沿った運転）**にする（standard_policy_ymulti）。
        # 以前は「定速保持速度まで力行 → あとは惰行」で v_std より遅く、後続列車（自列車に合わせて走る）が
        # より後ろに離れていた。そのため v_std に沿って走ると「後ろが詰まっている」と誤判定された
        # （後続が定時でも区間1で乖離 ＋55〜＋94秒・設計メモ §10.29）。
        a = SP.safe(env, SP.follow_action(env, st))
        _, _, done = env.step(int(a))
        if not env.is_dwelling and env.section < len(CFG.RUNNING_TIMES):
            hf, hb = headways(env)
            key = round(env.position / grid_km) * grid_km
            rec[env.section].setdefault(round(key, 6), hf - hb)
        if done:
            break

    os.makedirs(OUT_DIR, exist_ok=True)
    for section, table in rec.items():
        path = os.path.join(OUT_DIR, f"headway_{CFG.STATION_INDICES[section]}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["position", "imbalance_std"])
            for x in sorted(table):
                w.writerow([f"{x:.6f}", f"{table[x]:.3f}"])
        vals = list(table.values())
        print(f"  区間{section}: {len(table):4d} 点 → {os.path.basename(path)}  "
              f"標準の偏り {min(vals):+.0f} 〜 {max(vals):+.0f} 秒 "
              f"（中央 {sorted(vals)[len(vals)//2]:+.0f}）")
    return rec


if __name__ == "__main__":
    print("間隔の標準表を生成します（先行・後続とも定時、自列車は v_std 追従）")
    print(f"  先行CSV: {REF_FORWARD_CSV} / 出発間隔 {REF_HEADWAY:.0f}秒 / 後続の遅延 {REF_BACKWARD_DELAY:.0f}秒")
    print(f"  換算速度（区間の平均）: {[round(v,1) for v in V_REF_KMH]} km/h")
    build()
    print(f"\n表を読み込んで動作確認:")
    t = HeadwayTable()
    for sec in range(len(CFG.RUNNING_TIMES)):
        xs = t.sections[sec]["x"]
        for x in [xs[0], xs[len(xs)//2], xs[-1]]:
            print(f"  区間{sec} 位置{x:.3f}km → 標準の偏り {t.standard(sec, x):+7.1f} 秒")
