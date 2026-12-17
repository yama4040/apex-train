# -*- coding: utf-8 -*-
"""
複数駅間版（山形）の**後続列車**モデル。

先行列車（`generate_forward_train_ymulti.py`）は自列車の影響を受けないので
オフラインでCSVに焼けたが、**後続列車は自列車に追突してはならない**ため、
固定パターンでは成立しない（自列車が早めに惰行する方策を学習するほど破綻する）。
そこで後続は「自列車を先行として見るCBTC制御列車」として**毎ステップ動かす**。

【仕様】
  1. 自列車が駅に長く留まるなら、後続も駅を出発しない（機外停車ではなく駅で待つ）
  2. 惰行開始速度は `required_speed_ymulti.calculate_no_stop_target_speed()`
     （＝LLM評価で機外停車防止に使っている値）を、先行＝自列車として求める
  3. 自列車に接近したらCBTC現示に従って減速する
  4. 駅停車時間は [30, 45, 60] 秒から選ぶ

【自列車への影響】
  **無い。** CBTCで拘束されるのは「自列車→先行」の向きだけで、後ろから押されることはない。
  `environment_ymulti` の `forbidden_action` も運動方程式も変更しない。
  後続は観測・報酬（列車間隔）にのみ現れる。

【起点】
  あやめ公園（Station.csv index 10・19.185 km）。自列車が羽前成田に留まるとき
  **後続が駅で待てる**ようにするために必要（駅が無いと駅間で止まってしまう）。

【制限速度15km/hゾーンの扱い】
  あやめ公園の317m先に 19.502〜19.661 km の15km/h制限がある。
  `required_speed_ymulti.simulate_trip()` は**途中の制限速度を見ない**ため、
  この区間に目標速度の計算をそのまま当てると過大評価になる。
  対策として **前方の制限低下点を先読みする速度キャップ** を持つ（`limit_cap()`）。
  なお 19.661 km 以降は 30.130 km まで **70km/h 一定**なので、
  ゾーンを抜けたあとはスカラー制限速度の仮定が厳密に成り立つ。
"""
import os
import codecs

import pandas as pd

import config_ymulti as CFG
import required_speed_ymulti as rsm
from actions import Actions
from brake_curve_ymulti import get_brake_curve
from train import Train

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 後続の経路（Station.csv の行index）。10=あやめ公園 を起点に足す。
BACKWARD_START_INDEX = 10
ROUTE_INDICES = [BACKWARD_START_INDEX] + list(CFG.STATION_INDICES)

# 選べる駅停車時間[秒]
DWELL_CHOICES = (30.0, 45.0, 60.0)

# 後続の区間ごとの標準運転時間[秒]。あやめ公園→羽前成田は Station.csv の rt（index 10）、
# それ以降は自列車と同じ CFG.RUNNING_TIMES を使う。
# **後続自身のダイヤ**が無いと目標速度の「残り時間」が求まらない（固定値で代用すると
# 距離に対して時間が余り、機外停車防止の上限が下がって不自然に低速で走る）。
ROUTE_RUNNING_TIMES = None

# 惰行→再力行のヒステリシス幅[km/h]（先行列車generatorと同値）
REACCEL_BAND = 3.0
# 制限低下点を先読みする距離[km]
LIMIT_LOOKAHEAD_KM = 1.0
# 発車判断の余裕[秒]（プロンプトの【状況①】と同一の定義）
DEPART_MARGIN_S = 30.0

# 自列車の停車時間の想定（`environment_ymulti` の forward_clear_remaining_time と同じ推定）
ASSUMED_DELAYED_DWELL_S = 45.0
OBSERVED_DWELL_LOOKAHEAD_S = CFG.OBSERVED_DWELL_LOOKAHEAD_S
# 自列車が指令で駅に留まっている間の「自列車が発車するまでの残り」[秒]（いつ発車するか分からない＝発車するまで待つ。2026-10-22 v11）
EGO_HOLD_UNKNOWN_S = 999.0  # 2026-10-22〜 停車の延長の見込みは CFG.expected_remaining_overstay


def _route_running_times():
    """後続の各区間の標準運転時間[秒]（Station.csv の rt と CFG.RUNNING_TIMES から組み立てる）"""
    with codecs.open(os.path.join(BASE_DIR, "input/Station.csv"), "r", "utf-8", "ignore") as f:
        st = pd.read_csv(f)
    return [float(st["rt"][BACKWARD_START_INDEX])] + list(CFG.RUNNING_TIMES)


def _station_positions():
    """Station.csv から後続の経路上の駅位置[km]を読む（Station.csv は変更しない）"""
    with codecs.open(os.path.join(BASE_DIR, "input/Station.csv"), "r", "utf-8", "ignore") as f:
        st = pd.read_csv(f)
    return [float(st["position"][i]) for i in ROUTE_INDICES]


def _limit_points():
    """制限速度の切替点 [(位置[km], その先の制限[km/h]), ...] を昇順で返す"""
    d = pd.read_csv(os.path.join(BASE_DIR, "input/speed_limit.csv"))
    return [(float(r["start"]), float(r["speed_limit"])) for _, r in d.iterrows()]


_LIMIT_POINTS = None


def _max_entry_speed(position, v_end, dist_m):
    """`dist_m` 先で `v_end` まで落とすために許される最大進入速度[km/h]。

    制動距離は「v から停止するまで」−「v_end から停止するまで」で近似する
    （`moving_stop_distance_m` をそのまま使えるため。停止点が動く対象と同じ扱い）。
    """
    if dist_m <= 0.0:
        return v_end
    base = rsm.moving_stop_distance_m(v_end, position)
    lo, hi, best = v_end, 90.0, v_end
    for _ in range(15):
        mid = (lo + hi) / 2.0
        if rsm.moving_stop_distance_m(mid, position) - base <= dist_m:
            best, lo = mid, mid
        else:
            hi = mid
    return best


def limit_cap(position):
    """現在地の制限速度と、前方の制限低下点を先読みした上限[km/h]の小さいほう。

    `simulate_trip()` は途中の制限速度を見ないため、15km/hゾーンはここで守る。
    19.661 km 以降は 70km/h 一定なので、この関数は実質ゾーン手前でしか効かない。
    """
    global _LIMIT_POINTS
    if _LIMIT_POINTS is None:
        _LIMIT_POINTS = _limit_points()
    cap = rsm.speed_limit_at(position)
    for x, lim in _LIMIT_POINTS:
        if x <= position:
            continue
        if x - position > LIMIT_LOOKAHEAD_KM:
            break
        if lim < cap:
            cap = min(cap, _max_entry_speed(position, lim, (x - position) * 1000.0))
    return cap


class BackwardTrain:
    """自列車の後ろを走る列車。毎ステップ `step()` を呼んで進める。

    自列車の状態は**観測できる量だけ**を渡す（位置・停車中の駅・停車経過）。
    自列車がいつ発車するかは、自列車が先行に対して行うのと同じ推定で見積もる。
    """

    def __init__(self, dwell=30.0, dispatch=None, start_offset_s=0.0):
        """
        Args:
            dwell: 各駅の基本停車時間[秒]（DWELL_CHOICES から選ぶ）
            dispatch: {"type": ..., "station": CFG.STATION_INDICES上のindex} または None
            start_offset_s: あやめ公園を発車するまでの待ち時間[秒]
        """
        self.stations = _station_positions()
        self.base_dwell = float(dwell)
        if dispatch:
            dt_ = dispatch.get("type", "none")
            if dt_ not in CFG.DISPATCH_TYPES:
                raise ValueError(f"未知の指令種別: {dt_!r}（有効: {list(CFG.DISPATCH_TYPES)}）")
            si_ = dispatch.get("station")
            if si_ is None or not (0 <= si_ < len(CFG.STATION_INDICES)):
                raise ValueError(f"指令の station が範囲外: {si_!r}")
        self.dispatch = dispatch
        self.start_offset_s = float(start_offset_s)
        self.reset()

    # ------------------------------------------------------------------ 初期化
    def reset(self):
        self.next_idx = 1                       # 次に停まる駅（stations上のindex）
        self.train = Train(self.stations[self.next_idx],
                           position=self.stations[0], speed=0.0)
        self.dwelling = True                    # あやめ公園に停車中から始める
        self.dwell_elapsed = 0.0
        self.time = 0.0
        self.section_elapsed = 0.0              # 現在の区間を発車してからの経過[秒]
        self.notch = int(Actions.deceleration)
        self.departed = False                   # あやめ公園を発車したか
        self.delay = 0.0
        self.mid_section_stops = 0              # 駅間で停止した回数（検証用）
        self._mid_stopped = False
        self.min_gap_m = float("inf")           # 自列車との最小車間[m]（検証用）
        self.track_gap = True                   # 最小車間の計測を行うか

    # -------------------------------------------------------------- 参照用の値
    @property
    def position(self):
        return self.train.position

    @property
    def speed(self):
        return self.train.speed

    @property
    def next_station(self):
        return self.stations[self.next_idx] if self.next_idx < len(self.stations) else None

    def gap_m(self, ego_position):
        """自列車の最後尾と後続の先頭の距離[m]"""
        return (ego_position - CFG.TRAIN_LENGTH_KM - self.train.position) * 1000.0

    # ------------------------------------------------- 自列車の発車見込みの推定
    def _dispatch_hold_dwell(self):
        """指令交信が示す「自列車が**後続の次駅**に留まる想定停車時間」[秒]。

        当該駅が後続の次駅より先にあるとき、自列車はその手前（＝後続の次駅）に留まる。
        指令が無い／当該駅が後続の次駅以前なら 0。
        """
        if not self.dispatch or self.next_idx >= len(ROUTE_INDICES):
            return 0.0
        d = CFG.DISPATCH_TYPES.get(self.dispatch.get("type", "none"))
        si = self.dispatch.get("station")
        if not d or not d.get("hold_recommended") or si is None:
            return 0.0
        if CFG.STATION_INDICES[si] <= ROUTE_INDICES[self.next_idx]:
            return 0.0
        return float(d.get("forward_dwell") or 0.0)

    def _ego_clear_remaining(self, ego_position, ego_dwell_station, ego_dwell_elapsed):
        """自列車が**後続の次駅**を発車するまでの残り秒数[s]の推定値。

        3つの局面を分ける。**到着前を扱うのが指令交信の価値**であり、
        「自列車が停車し始めてから」しか見ないと、後続は既に発車していて
        駅ではなく駅間で止まることになる（設計メモの発車判断と同じ理屈）。

          (a) 自列車が後続の次駅に停車中     … 想定停車 − 経過
          (b) 自列車がまだ次駅に達していない … 指令が留まると示すなら、その想定停車時間
          (c) 自列車が次駅を通過済み         … 0（塞いでいない）
        """
        nxt = self.next_station
        if nxt is None:
            return 0.0
        dispatch_dwell = self._dispatch_hold_dwell()

        # (a) 停車中
        if ego_dwell_station is not None and abs(ego_dwell_station - nxt) <= 1e-6:
            if dispatch_dwell > 0.0:
                # 【2026-10-22（v11）利用者の判断】自列車は指令の先行が運転を再開するまで駅で待つ（指令の時間は目安で、実際はずれる）。
                # 後続も、自列車がこの駅を発車するまで待つ（以前は指令の時間の見込みで発車し、自列車の後ろで機外停車しえた）
                return EGO_HOLD_UNKNOWN_S
            assumed = max(CFG.STD_DWELL, dispatch_dwell)
            over = ego_dwell_elapsed - CFG.STD_DWELL
            if over >= 0.0:
                # 【2026-10-22 A案】環境の forward_clear_remaining_time と同じ見込み（見込みを超えて止まっている分は、
                # 超えた時間と同じくらいはまだ止まる・最低15秒）
                beyond = ego_dwell_elapsed - assumed
                assumed = max(assumed, ego_dwell_elapsed + CFG.expected_remaining_overstay(max(beyond, 0.0)))
            return max(0.0, assumed - ego_dwell_elapsed)

        # (b) まだ到着していない（指令で長時間停車が予告されている場合のみ塞がると見る）
        if ego_position <= nxt + 1e-6:
            return dispatch_dwell

        # (c) 通過済み
        return 0.0

    # ---------------------------------------------------------------- 目標速度
    def _target_speed(self, clear_remaining, ego_position):
        """この位置で出してよい速度[km/h]。3つの上限の最小値。"""
        x, v = self.train.position, self.train.speed
        nxt = self.next_station
        cap_line = limit_cap(x)                       # 路線制限（15km/hゾーンの先読み込み）
        if nxt is None:
            return cap_line
        # 機外停車防止の加速上限（先行＝自列車）。19.661km以降は制限70一定で厳密に成立する。
        global ROUTE_RUNNING_TIMES
        if ROUTE_RUNNING_TIMES is None:
            ROUTE_RUNNING_TIMES = _route_running_times()
        rt = ROUTE_RUNNING_TIMES[min(self.next_idx - 1, len(ROUTE_RUNNING_TIMES) - 1)]
        remain_t = max(rt - self.section_elapsed, 10.0)
        cap_ns = rsm.calculate_no_stop_target_speed(v, x, nxt, remain_t,
                                                    clear_remaining, cap_line)
        # 停止限界に対して CBTC_GUARD_KM の余裕を取る。制動距離の近似誤差（最大6m）と
        # 制御周期の離散化で限界を数m超えることがあるため（ego の forbidden_action と同じ余裕）。
        cap_cbtc = rsm.cbtc_signal_speed(x, ego_position - CFG.CBTC_GUARD_KM, cap_line)
        return max(0.0, min(cap_line, cap_ns, cap_cbtc))

    # -------------------------------------------------------------------- 本体
    def step(self, dt, ego_position, ego_dwell_station=None, ego_dwell_elapsed=0.0):
        """1ステップ進める。

        Args:
            ego_position: 自列車の先頭位置[km]
            ego_dwell_station: 自列車が停車中の駅位置[km]（走行中なら None）
            ego_dwell_elapsed: その駅での停車経過[秒]
        """
        self.time += dt
        if self.track_gap:
            self.min_gap_m = min(self.min_gap_m, self.gap_m(ego_position))
        clear = self._ego_clear_remaining(ego_position, ego_dwell_station, ego_dwell_elapsed)

        # ---- 駅停車中: 発車するか待つか -------------------------------------
        if self.dwelling:
            self.dwell_elapsed += dt
            self.notch = int(Actions.deceleration)
            if not self.departed and self.time < self.start_offset_s:
                return
            if self.dwell_elapsed < self.base_dwell:
                return
            nxt = self.next_station
            if nxt is not None and clear > 0.0:
                # 【状況①】先行クリア残時間 ≦ 停止限界到達時間 − 30秒 なら発車してよい
                reach = rsm.time_to_stop_limit(self.train.position, nxt,
                                               speed_limit=limit_cap(self.train.position))
                if clear > reach - DEPART_MARGIN_S:
                    return                      # 【状況②③】待機（仕様①）
            self.dwelling = False
            self.departed = True
            self.dwell_elapsed = 0.0
            self.section_elapsed = 0.0
            return

        # ---- 走行中 ---------------------------------------------------------
        self.section_elapsed += dt
        nxt = self.next_station
        if nxt is None:
            return
        bc = get_brake_curve(nxt)
        v_target = self._target_speed(clear, ego_position)

        if self.train.speed >= bc.speed_at(self.train.position):
            self.notch = int(Actions.deceleration)          # 駅に向けた制動
        elif self.train.speed > v_target + 0.5:
            self.notch = int(Actions.deceleration)
        elif self.train.speed < v_target - REACCEL_BAND:
            self.notch = int(Actions.acceleration)
        else:
            self.notch = int(Actions.coasting)

        self.train.step(self.notch, dt)

        # 駅到着の判定
        if self.train.position >= nxt - 1e-5 or \
                (self.train.speed <= 0.05 and nxt - self.train.position < 0.005):
            self.train.set_states(0.0, nxt)
            self.dwelling = True
            self.dwell_elapsed = 0.0
            self.next_idx += 1
            if self.next_idx < len(self.stations):
                self.train.TARGET_STATION = self.stations[self.next_idx]
        else:
            stopped = self.train.speed <= 0.05 and v_target <= 0.5
            if stopped and not self._mid_stopped and self.track_gap:
                self.mid_section_stops += 1      # 停止に入った瞬間だけ数える
            self._mid_stopped = stopped

    def prewarm(self, seconds, ego_position, dt=0.25):
        """エピソード開始前に単独で走らせ、開始時点で走行中の状態にする。

        標準運転間隔（120秒）で自列車を追う配置にするために使う。あやめ公園→羽前成田は
        15km/h制限を含むため所要が約196秒あり、`seconds=0` だと後続は
        「あやめ公園にいる」状態から始まる（＝実質1駅ぶん後ろ）。
        """
        self.track_gap = False                  # 助走中の車間は評価に含めない
        n = int(max(0.0, seconds) / dt)
        for _ in range(n):
            self.step(dt, ego_position, None, 0.0)
        self.time = 0.0        # 区間経過（section_elapsed）は助走から継続させる
        self.track_gap = True
        return self

    # ------------------------------------------------------- 観測用のテキスト
    def remaining_hold_s(self):
        """駅を発車できるようになるまでの残り時間[秒]（走行中は 0）。

        車間を**時間**で測るときに必須。距離だけで測ると、起点駅で発車を待っている
        後続列車が「すぐ後ろにいる」ように見えてしまい、出発遅延が車間に反映されない
        （実測: 360秒遅れの後続でも乖離が −11 秒にしかならなかった）。
        """
        if not self.dwelling:
            return 0.0
        need = self.base_dwell + self._dispatch_hold_dwell()
        rem = max(0.0, need - self.dwell_elapsed)
        if not self.departed:
            rem = max(rem, self.start_offset_s - self.time)
        return max(0.0, rem)

    def info_text(self, ego_position):
        """`reward_features_ymulti.extract_backward_info()` が解釈できる書式で返す"""
        gap = self.gap_m(ego_position)
        if gap <= 0.0 or gap > 5000.0:
            return "後続列車なし"
        return f"後方 {gap:.1f} m 後ろを {self.train.speed:.1f} km/h で走行中"



# =============================================================================
# 東西線（YMULTI_ROUTE=tozai・CFG.LINE == "tozai"。2026-11-20〜21・docs_東西線_設計.md §8）
# =============================================================================
# 【2026-11-21 利用者の判断】東陽町を始発駅にする（それより手前には列車を走らせない。南砂町までの線形は足さない）。
#   始発     : 後続は東陽町から出る。東陽町の発車は「時刻表の発車時刻（運転間隔＋出発遅延）」と「自列車が東陽町を出てから
#              ORIGIN_MIN_INTERVAL_S（90秒）」の遅い方（先行〔＝自列車〕が遅れたときの最小の出発間隔）。出るまでは東陽町のホームで待つ扱いで、
#              自列車との車間・後続の情報には現れない（info_text は「後続列車なし」）
#   遅延回復 : 走行中の目標の着時刻は**後続自身の時刻表**の着時刻（遅れていれば残り時間が短くなり、ATC の線 −1km/h まで使って取り戻す）。
#              利用者の判断「後続列車が遅延回復をすることで間隔を合わせながら徐々に遅延回復することを目指す」（自列車は駅で待って間隔をそろえる）
#   停車     : 駅ごとの標準停車（CFG.std_dwell）＋ dwell_extra。時刻表より早く発車しない（遅れていれば待たない）
#   目標速度 : ATC の先読みの線 −1km/h・機外停車防止の加速上限（先行＝自列車。制限は残りの区間の最高の現示）・CBTC の小さい方
#   物理     : train_tozai.TrainTozai（15000系10両）
# 11/20 の版（東陽町の手前1.2km の仮想の駅から走らせた）は backward_train_ymulti_backup_20261121_before_origin.py
ORIGIN_MIN_INTERVAL_S = 90.0


class BackwardTrainTozai(BackwardTrain):
    """東西線の後続列車（使い方は BackwardTrain と同じ: 毎歩 step()・position・speed・dwelling・remaining_hold_s()・info_text()）。"""

    def __init__(self, delay=0.0, dwell_extra=0.0, dispatch=None, ego_start_t=0.0, ego_position=None, ego_dep_origin=None):
        """
        Args:
            delay: 後続の出発遅延[秒]（東陽町の発車予定＝自列車の発車予定＋運転間隔、からの遅れ）
            dwell_extra: 各駅の標準停車に足す秒
            dispatch: {"type": ..., "station": STATION_INDICES 上の位置} または None
            ego_start_t: 自列車の開始時刻（通算時刻）。後続の時計をこの時刻に合わせる
            ego_position: 自列車の開始位置[km]（自列車の開始より前に後続が東陽町を出ている場面で、そこまで走らせるのに使う）
            ego_dep_origin: 自列車が東陽町を出た時刻（通算時刻）。自列車がまだ東陽町に停車しているなら None（出たら ego_departed_origin で知らせる）
        """
        if CFG.LINE != "tozai":
            raise RuntimeError("BackwardTrainTozai は東西線（YMULTI_ROUTE=tozai）だけで使う")
        self.stations = CFG.station_positions()
        self.rt = list(CFG.RUNNING_TIMES)
        arr = CFG.scheduled_arrival_times()
        dep = CFG.scheduled_departure_times()
        H = float(CFG.STD_DEPARTURE_INTERVAL)
        # 後続の時刻表（自列車の1本後）。終着の発は着＋標準停車
        self.sched_arr = [H + float(a) for a in arr]
        self.sched_dep = [H + float(d if d is not None else arr[k] + CFG.std_dwell(k)) for k, d in enumerate(dep)]
        self.delay = float(delay)
        self.dwell_extra = float(dwell_extra)
        if dispatch:
            dt_ = dispatch.get("type", "none")
            if dt_ not in CFG.DISPATCH_TYPES:
                raise ValueError(f"未知の指令種別: {dt_!r}（有効: {list(CFG.DISPATCH_TYPES)}）")
            si_ = dispatch.get("station")
            if si_ is None or not (0 <= int(si_) < len(CFG.STATION_INDICES)):
                raise ValueError(f"指令の station が範囲外: {si_!r}")
        self.dispatch = dispatch
        self.sched_dep_origin = self.sched_dep[0] + self.delay          # 出発遅延を含む東陽町の発車予定
        self.ego_dep_origin = None if ego_dep_origin is None else float(ego_dep_origin)
        self.start_offset_s = 0.0
        self.reset_tozai(float(ego_start_t), self.stations[0] if ego_position is None else float(ego_position))

    def reset_tozai(self, ego_start_t, ego_position):
        from train_tozai import TrainTozai
        self.next_idx = 1
        self.train = TrainTozai(self.stations[1], self.stations[0], 0.0)
        self.dwelling = True
        self.dwell_elapsed = 0.0
        self.section_elapsed = 0.0
        self.notch = int(Actions.deceleration)
        self.departed = False             # 東陽町を発車したか（それまではホームで待つ扱い。車間の記録・後続の情報に出さない）
        self.mid_section_stops = 0
        self._mid_stopped = False
        self.min_gap_m = float("inf")
        self.track_gap = False
        dep0 = self.origin_dep_time()
        if dep0 is not None and ego_start_t > dep0:
            # 自列車の開始より前に東陽町を出ている（自列車が区間の途中から始める場面）。発車予定から開始時刻まで走らせておく
            self.time = dep0
            while self.time < ego_start_t - 1e-9:
                self.step(min(0.25, ego_start_t - self.time), ego_position, None, 0.0)
        self.time = float(ego_start_t)

    def ego_departed_origin(self, t):
        """自列車が東陽町を発車した（環境が知らせる）。後続はその ORIGIN_MIN_INTERVAL_S 秒後より前には東陽町を出ない"""
        if self.ego_dep_origin is None:
            self.ego_dep_origin = float(t)

    def origin_dep_time(self):
        """後続が東陽町を出てよい時刻（時刻表の発車予定と、自列車の出発＋最小の出発間隔の遅い方）。自列車がまだ東陽町にいれば None"""
        if self.ego_dep_origin is None:
            return None
        return max(self.sched_dep_origin, self.ego_dep_origin + ORIGIN_MIN_INTERVAL_S)

    @property
    def base_dwell(self):
        """今停車している駅の停車時間[秒]（停車中は next_idx がその駅の次を指す）"""
        return CFG.std_dwell(self.next_idx - 1) + self.dwell_extra

    def _dispatch_hold_dwell(self):
        if not self.dispatch or self.next_idx >= len(self.stations):
            return 0.0
        d = CFG.DISPATCH_TYPES.get(self.dispatch.get("type", "none"))
        si = self.dispatch.get("station")
        if not d or not d.get("hold_recommended") or si is None:
            return 0.0
        if int(si) <= self.next_idx:              # 当該駅が後続の次駅以前なら、自列車はそこまで進む
            return 0.0
        return float(d.get("forward_dwell") or 0.0)

    def _ego_clear_remaining(self, ego_position, ego_dwell_station, ego_dwell_elapsed):
        """山形と同じ3つの局面（標準停車は後続の次駅の標準停車）。"""
        nxt = self.next_station
        if nxt is None:
            return 0.0
        dispatch_dwell = self._dispatch_hold_dwell()
        if ego_dwell_station is not None and abs(ego_dwell_station - nxt) <= 1e-6:
            if dispatch_dwell > 0.0:
                return EGO_HOLD_UNKNOWN_S
            base = CFG.std_dwell(self.next_idx)
            assumed = max(base, dispatch_dwell)
            if ego_dwell_elapsed - base >= 0.0:
                beyond = ego_dwell_elapsed - assumed
                assumed = max(assumed, ego_dwell_elapsed + CFG.expected_remaining_overstay(max(beyond, 0.0)))
            return max(0.0, assumed - ego_dwell_elapsed)
        if ego_position <= nxt + 1e-6:
            return dispatch_dwell
        return 0.0

    def _target_speed(self, clear_remaining, ego_position):
        x, v = self.train.position, self.train.speed
        nxt = self.next_station
        cap_line = rsm.atc_pattern_speed(x) - 1.0
        if nxt is None:
            return cap_line
        # 【遅延回復】目標の着時刻は後続自身の時刻表（遅れていれば残り時間が短く、速く走って取り戻す。最短10秒で頭打ち）
        remain_t = max(self.sched_arr[min(self.next_idx, len(self.sched_arr) - 1)] - self.time, 10.0)
        cap_ns = rsm.calculate_no_stop_target_speed(v, x, nxt, remain_t, clear_remaining, rsm.max_limit_between(x, nxt))
        cap_cbtc = rsm.cbtc_signal_speed(x, ego_position - CFG.CBTC_GUARD_KM, cap_line)
        return max(0.0, min(cap_line, cap_ns, cap_cbtc))

    def step(self, dt, ego_position, ego_dwell_station=None, ego_dwell_elapsed=0.0):
        self.time += dt
        if self.track_gap:
            self.min_gap_m = min(self.min_gap_m, self.gap_m(ego_position))
        if not self.departed and self.ego_dep_origin is None and ego_dwell_station is None \
                and ego_position > self.stations[0] + 0.002:
            self.ego_departed_origin(self.time - dt)          # 知らせが無くても、自列車が東陽町を離れたら出たとみなす
        clear = self._ego_clear_remaining(ego_position, ego_dwell_station, ego_dwell_elapsed)
        if self.dwelling:
            self.dwell_elapsed += dt
            self.notch = int(Actions.deceleration)
            if not self.departed:
                dep0 = self.origin_dep_time()
                if dep0 is None or self.time < dep0:
                    return                         # 自列車がまだ東陽町にいる・最小の出発間隔・時刻表の発車予定前
            else:
                if self.dwell_elapsed < self.base_dwell:
                    return
                sd = self._sched_dep_t()
                if sd is not None and self.time < sd:
                    return                         # 時刻表より早く出ない
            nxt = self.next_station
            if nxt is not None and clear > 0.0:
                reach = rsm.time_to_stop_limit(self.train.position, nxt,
                                               speed_limit=rsm.max_limit_between(self.train.position, nxt))
                if clear > reach - DEPART_MARGIN_S:
                    return
            if not self.departed:
                self.departed = True
                self.track_gap = True
            self.dwelling = False
            self.dwell_elapsed = 0.0
            self.section_elapsed = 0.0
            return
        self.section_elapsed += dt
        nxt = self.next_station
        if nxt is None:
            return
        bc = get_brake_curve(nxt)
        v_target = self._target_speed(clear, ego_position)
        if self.train.speed >= bc.speed_at(self.train.position):
            self.notch = int(Actions.deceleration)
        elif self.train.speed > v_target + 0.5:
            self.notch = int(Actions.deceleration)
        elif self.train.speed < v_target - REACCEL_BAND:
            self.notch = int(Actions.acceleration)
        else:
            self.notch = int(Actions.coasting)
        self.train.step(self.notch, dt)
        if self.train.position >= nxt - 1e-5 or (self.train.speed <= 0.05 and nxt - self.train.position < 0.005):
            self.train.set_states(0.0, nxt)
            self.dwelling = True
            self.dwell_elapsed = 0.0
            self.next_idx += 1
            if self.next_idx < len(self.stations):
                self.train.TARGET_STATION = self.stations[self.next_idx]
        else:
            stopped = self.train.speed <= 0.05 and v_target <= 0.5
            if stopped and not self._mid_stopped and self.track_gap:
                self.mid_section_stops += 1
            self._mid_stopped = stopped

    def prewarm(self, seconds, ego_position, dt=0.25):
        raise RuntimeError("東西線の後続は時刻表で置く（BackwardTrainTozai の ego_start_t）。prewarm は使わない")

    def gap_m(self, ego_position):
        """自列車の最後尾と後続の先頭の距離[m]。自列車がまだ東陽町にいる間（両方が東陽町にいる）は車間に数えない（大きな値）。
        自列車が東陽町を出たあとは、東陽町で発車を待っている後続も「東陽町にいる後続」として見える（山形のあやめ公園で待つ後続と同じ。
        後続が遅れて東陽町で待っていると、自列車は木場・門前仲町で待って間隔をそろえる）"""
        if not self.departed and self.ego_dep_origin is None:
            return 1e9
        return (ego_position - CFG.TRAIN_LENGTH_KM - self.train.position) * 1000.0

    def remaining_hold_s(self):
        """駅を発車できるようになるまでの残り時間[秒]（走行中は0）。東陽町では、自列車がまだいれば少なくとも最小の出発間隔"""
        if not self.dwelling:
            return 0.0
        if not self.departed:
            dep0 = self.origin_dep_time()
            if dep0 is None:
                return max(self.sched_dep_origin - self.time, ORIGIN_MIN_INTERVAL_S)
            return max(0.0, dep0 - self.time)
        rem = max(0.0, self.base_dwell + self._dispatch_hold_dwell() - self.dwell_elapsed)
        sd = self._sched_dep_t()
        if sd is not None:
            rem = max(rem, sd - self.time)
        return rem

    def upcoming_dwell_s(self, x_ego):
        """後続が自列車の位置 x_ego に着くまでに止まる駅（後続の前方で x_ego より手前。今止まっている駅は含めない）の停車の和[秒]
        （headway_table_ymulti.headways の H_b に足す。山形の「駅の数 × 基本停車」と同じ考えで、駅ごとの標準停車＋延び）"""
        eps = 0.002
        return sum(CFG.std_dwell(j) + self.dwell_extra for j, s in enumerate(self.stations)
                   if j >= 1 and self.train.position + eps < s < x_ego - 1e-6)

    def _sched_dep_t(self):
        """今停車している駅のダイヤの発車時刻（通算時刻）。東陽町は東陽町を出てよい時刻（origin_dep_time）、ほかの駅は後続の時刻表"""
        k = self.next_idx - 1
        if k <= 0:
            return self.origin_dep_time()
        return self.sched_dep[k]

if __name__ == "__main__":
    bt = BackwardTrain()
    print("後続列車の経路（Station.csv index → 位置[km]）:")
    for i, (idx, p) in enumerate(zip(ROUTE_INDICES, bt.stations)):
        print(f"  [{i}] index={idx:2d}  {p:.3f} km")
    print(f"\n選べる停車時間: {DWELL_CHOICES}")
    print(f"CBTC停止限界: 先行の先頭から {CFG.CBTC_HEAD_MARGIN_KM*1000:.0f} m 手前")
    print("\n制限速度の先読みキャップ（あやめ公園発車後）:")
    for x in [19.20, 19.30, 19.40, 19.45, 19.50, 19.55, 19.65, 19.70, 20.00]:
        print(f"  {x:.2f} km  路線制限 {rsm.speed_limit_at(x):5.1f}  "
              f"先読みキャップ {limit_cap(x):5.1f} km/h")
