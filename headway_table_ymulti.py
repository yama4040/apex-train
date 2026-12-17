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

【2026-10-26（v13・利用者の判断）】後続が自列車の位置に着くまでの時間 H_b に、**後続が途中の駅で止まる標準停車**を足す。
以前は「距離 ÷ 換算速度 ＋ 後続が今いる駅での発車までの残り時間」で、後続が駅に着いた瞬間に残り時間（約30秒）が急に足され、
乖離が −17 → −56 秒のように跳ねていた（自列車が這っている間ずっと「前が詰まっている」に見えた。設計メモ §10.61）。
今いる駅の残り時間に加えて、後続の前方で自列車より手前にある駅の数 × 後続の基本停車時間を足すので、駅に着く前後で H_b が続く。
標準表は今までどおりの偏り（停車を足さない H_b での値）と、標準状態の後続の位置を持ち、引くときに「標準状態で後続が途中で止まる駅の数 ×
標準停車」を**正確な位置で数えて**差し引く（表を10m刻みに丸めると、自列車が駅を出た直後の数mだけ標準の側に停車が入らず、乖離が30秒ずれた）。
自列車が駅に止まっている行（その駅は数えない）は v12 までと同じ値になる。保存済みの行は patch_row() で直せる。
変更前の表は headway_table_ymulti/backup_20261026_before_v13/。

単体実行で表を生成・保存する:  uv run python headway_table_ymulti.py
"""
import os
import csv
import bisect

import config_ymulti as CFG

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, CFG.HEADWAY_TABLE_DIR)     # 【2026-11-20】ext5 は headway_table_ymulti_ext5
# 標準表を作るときの基準シナリオ
REF_FORWARD_CSV = CFG.f_train_csv(65, 30, 30)               # base は input/f_train_ymulti/coast65_b30_c30.csv（今までと同じ）
REF_HEADWAY = CFG.STD_DEPARTURE_INTERVAL      # 120秒
REF_BACKWARD_DELAY = 0.0
# 標準運転曲線の定速保持速度[km/h]（standard_curve_ymulti の実測値）。
# `VStdTable.v_std()` は**発車駅で 0** を返すため、そのまま追従ルールに使うと発進できない。
CRUISE_KMH = [65.25, 54.50]
# 区間の平均速度[km/h]（距離 ÷ 標準運転時間）。距離をダイヤ時間に直す換算に使う
def _route_positions():
    if CFG.LINE == "tozai":
        return CFG.station_positions()       # 【2026-11-20 東西線】内部の座標（東陽町＝0km）
    import codecs
    import pandas as pd
    with codecs.open(os.path.join(BASE_DIR, "input/Station.csv"), "r", "utf-8", "ignore") as fh:
        st = pd.read_csv(fh)
    return [float(st["position"][i]) for i in CFG.STATION_INDICES]


# 【2026-11-20】今の2区間は今までの値のまま、ext5 の区間2・3（蚕桑→鮎貝 3.283km・鮎貝→四季の郷 0.704km）は駅の位置から足す
_ROUTE_POS = _route_positions()
if CFG.LINE == "tozai":
    SECTION_DISTANCE_KM = [round(_ROUTE_POS[k + 1] - _ROUTE_POS[k], 4) for k in range(len(_ROUTE_POS) - 1)]
else:
    SECTION_DISTANCE_KM = [2.178, 1.377] + [round(_ROUTE_POS[k + 1] - _ROUTE_POS[k], 3) for k in range(2, len(_ROUTE_POS) - 1)]
V_REF_KMH = [d * 1000.0 / t * 3.6 for d, t in zip(SECTION_DISTANCE_KM, CFG.RUNNING_TIMES)]
# 相手の列車がいない場合に使う上限[秒]
CAP_S = 600.0
STATION_EPS_KM = 0.002          # 駅に止まっている（駅の位置にいる）とみなす幅[km]


def upcoming_stops(follower_pos, stations, x_ego):
    """後続が自列車の位置 x_ego に着くまでに止まる駅の数（後続の前方で x_ego より手前の駅。後続が今止まっている駅は含めない）。"""
    return sum(1 for s in stations if follower_pos + STATION_EPS_KM < s < x_ego - 1e-6)


def headways_v12(env):
    """v12 までの (H_f, H_b)。標準表の偏り（imbalance_std）はこの定義で記録する。"""
    v = V_REF_KMH[min(env.section, len(V_REF_KMH) - 1)] / 3.6
    fp = env.fowerd_train_position
    hf = CAP_S if fp is None else min(CAP_S, max(0.0, fp - env.position) * 1000.0 / v)
    b = getattr(env, "backward_train", None)
    hb = CAP_S if b is None else min(CAP_S, max(0.0, env.position - b.position) * 1000.0 / v + b.remaining_hold_s())
    return hf, hb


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
        # 【2026-10-26 v13】後続が途中の駅で止まる標準停車も足す（後続が駅に着いた瞬間に乖離が跳ねないように）
        if hasattr(b, "upcoming_dwell_s"):
            stop_s = b.upcoming_dwell_s(env.position)       # 【2026-11-20 東西線】駅ごとの標準停車（＋延び）の和
        else:
            stop_s = b.base_dwell * upcoming_stops(b.position, b.stations, env.position)
        hb = min(CAP_S, max(0.0, env.position - b.position) * 1000.0 / v + b.remaining_hold_s() + stop_s)
    return hf, hb


_FOLLOWER_STATIONS = None


def _follower_stations():
    global _FOLLOWER_STATIONS
    if _FOLLOWER_STATIONS is None:
        if CFG.LINE == "tozai":
            _FOLLOWER_STATIONS = CFG.station_positions()      # 【2026-11-21】東西線の後続は東陽町が始発（仮想の駅は無い）
        else:
            from backward_train_ymulti import _station_positions
            _FOLLOWER_STATIONS = _station_positions()
    return _FOLLOWER_STATIONS


def _std_stop_seconds(follower_pos, x_ego):
    """標準状態で後続が x_ego に着くまでに止まる駅の標準停車の和[秒]（東西線は駅ごとの標準停車。駅の並びは後続の経路〔東陽町から〕）"""
    st = _follower_stations()
    return sum(CFG.std_dwell(j) for j, s in enumerate(st) if j >= 1 and follower_pos + STATION_EPS_KM < s < x_ego - 1e-6)


def patch_row(r, table):
    """v12 までの定義で記録した行の H_b・標準の偏り・乖離を、v13 の定義に直した値の辞書（後続がいなければ None）。

    後続の位置は backward_info の車間（自列車の最後尾から後続の先頭まで）から求める。車間が5km を超えて「後続列車なし」と
    書かれた行は、起点（あやめ公園）を発車していなければ起点にいる、発車していれば起点を出た直後とみなす。
    後続の基本停車時間は標準停車（CFG.STD_DWELL）とみなす。H_b が上限（600秒）の行は変えない。
    """
    import reward_features_ymulti as rf
    hb_old = rf._f(r, "headway_backward", CAP_S)
    hf = rf._f(r, "headway_forward", CAP_S)
    info = str(r.get("backward_info", ""))
    departed = rf._f(r, "backward_departed", -1.0)
    if hb_old >= CAP_S - 1e-6 or departed < 0.0:
        return None
    x = rf._f(r, "position")
    st = _follower_stations()
    if "後続列車なし" in info:
        fpos = st[0] if departed < 0.5 else st[0] + 0.01
    else:
        _e, gap_m, _v = rf.extract_backward_info(info)
        fpos = x - CFG.TRAIN_LENGTH_KM - gap_m / 1000.0
    hb = min(CAP_S, hb_old + CFG.STD_DWELL * upcoming_stops(fpos, st, x))
    std = table.standard(int(rf._f(r, "section")), x)
    return {"headway_backward": hb, "headway_std_imbalance": std, "headway_deviation": (hf - hb) - std}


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
            xs, ims, fps = [], [], []
            with open(path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    xs.append(float(row["position"]))
                    ims.append(float(row["imbalance_std"]))
                    fps.append(float(row["follower_pos"]) if row.get("follower_pos") not in (None, "") else float("nan"))
            self.sections.append({"x": xs, "i": ims, "f": fps})

    @staticmethod
    def _interp(xs, ys, position):
        if position <= xs[0]:
            return ys[0]
        if position >= xs[-1]:
            return ys[-1]
        k = bisect.bisect_left(xs, position)
        x0, x1, y0, y1 = xs[k - 1], xs[k], ys[k - 1], ys[k]
        if x1 == x0:
            return y0
        return y0 + (y1 - y0) * (position - x0) / (x1 - x0)

    def standard_v12(self, section, position):
        """v12 までの定義（後続の途中の停車を足さない H_b）での標準状態の偏り[秒]（線形補間）"""
        s = self.sections[min(section, len(self.sections) - 1)]
        return self._interp(s["x"], s["i"], position)

    def standard_stops(self, section, position):
        """標準状態で、後続が自列車の位置 position に着くまでに止まる駅の数（標準状態の後続の位置を補間し、駅は正確な位置で数える）。"""
        s = self.sections[min(section, len(self.sections) - 1)]
        if not s["f"] or any(f != f for f in s["f"]):
            return 0                    # 後続の位置を持たない旧い表（v12 まで）
        k = bisect.bisect_left(s["x"], position)
        k = min(max(k, 0), len(s["x"]) - 1)
        # 後続が駅に止まっている点を補間で駅から外さないよう、近い方の点の位置を使う（駅の間では隣どうしの差は数m）
        if k > 0 and abs(s["x"][k - 1] - position) < abs(s["x"][k] - position):
            k -= 1
        fp = s["f"][k]
        return upcoming_stops(fp, _follower_stations(), position)

    def standard(self, section, position):
        """標準状態での偏り[秒]。v13: v12 の偏りから、標準状態で後続が途中で止まる駅の停車（駅の数 × 標準停車）を引く。
        【2026-11-20 東西線】駅ごとの標準停車の和を引く"""
        if CFG.LINE == "tozai":
            return self.standard_v12(section, position) - self.standard_stop_seconds(section, position)
        return self.standard_v12(section, position) - CFG.STD_DWELL * self.standard_stops(section, position)

    def standard_stop_seconds(self, section, position):
        """東西線: 標準状態で後続が position に着くまでに止まる駅の標準停車の和[秒]（standard_stops と同じ後続の位置で数える）"""
        s = self.sections[min(section, len(self.sections) - 1)]
        if not s["f"] or any(f != f for f in s["f"]):
            return 0.0
        k = bisect.bisect_left(s["x"], position)
        k = min(max(k, 0), len(s["x"]) - 1)
        if k > 0 and abs(s["x"][k - 1] - position) < abs(s["x"][k] - position):
            k -= 1
        return _std_stop_seconds(s["f"][k], position)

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

    # 【2026-11-20】環境は作るときに表を読むので、まだ無い区間（ext5 を初めて作るとき）には偏り0の仮の表を置く
    # （基準の自列車は標準運転で、記録する H_f − H_b は表に依らない。下で本物に書き換える）
    os.makedirs(OUT_DIR, exist_ok=True)
    for section in range(len(CFG.RUNNING_TIMES)):
        path = os.path.join(OUT_DIR, f"headway_{CFG.STATION_INDICES[section]}.csv")
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["position", "imbalance_std", "follower_pos"])
                w.writerow(["0.000000", "0.000", ""])
                w.writerow(["99.000000", "0.000", ""])
            print(f"  仮の表を置いた: {os.path.basename(path)}")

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
            hf, hb = headways_v12(env)
            key = round(env.position / grid_km) * grid_km
            rec[env.section].setdefault(round(key, 6), (hf - hb, env.backward_train.position))
        if done:
            break

    os.makedirs(OUT_DIR, exist_ok=True)
    for section, table in rec.items():
        path = os.path.join(OUT_DIR, f"headway_{CFG.STATION_INDICES[section]}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["position", "imbalance_std", "follower_pos"])
            for x in sorted(table):
                w.writerow([f"{x:.6f}", f"{table[x][0]:.3f}", f"{table[x][1]:.6f}"])
        vals = [v[0] for v in table.values()]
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
