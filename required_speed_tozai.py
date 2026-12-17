# -*- coding: utf-8 -*-
"""
東西線（`*_tozai` 系）の車両の加速度・制動曲線・ATC の先読みの線・CBTC・目標速度の算出（2026-10-24・設計メモ §10.60）。

山形の `required_speed_ymulti`（と `brake_curve_ymulti`）と**同じ関数名・同じ意味**で、車両（15000系）・路線（東西線）を入れ替え、
**ATC 現示**を織り込んだもの。山形の各モジュールは変更しない。

山形との違い:
  1. 制限速度は ATC 現示（track_multi.atc_limit。先頭位置で判定）。現示が区間の中で 70→55→70→55km/h のように変わる。
  2. **ATC の先読みの線**（atc_pattern_speed）: 現示が下がる地点の手前は、新しい現示まで常用制動（2.5km/h/s・勾配込み）で
     落とせる速さを上限にする（standard_curve_tozai の上限と同じ作り。余裕は0＝現示そのもの）。信号の速さは
     この線と CBTC（先行列車）の低い方。環境はこれを超える力行・惰行を禁止する（ATC のブレーキに当たる前に落とす）。
  3. 走行の見積もり（simulate_trip・coast_probe など）は、先読みの線を超えそうなら制動して線の下を保つ（急な下り勾配では
     惰行でも加速する。山形には無かった）。
  4. CBTC の停止限界は先行の先頭から250m手前（列車長200m＋50m）。
"""
import math
from bisect import bisect_left

import numpy as np

import line_config as LC
import config_tozai as CFG
from actions_multi import ActionsMulti
from train_multi import Vehicle, get_track

TRACK = get_track(CFG.LINE)
VEH = Vehicle(TRACK.cfg["vehicle"])
FACTOR_OF_INERTIA = LC.FACTOR_OF_INERTIA
SUB_DT = LC.SUB_DT
BRAKE_NOTCH_DECEL_KMHS = -VEH.DECELERATE          # 2.5（正の値）

# 走行の見積もりの刻みなど（山形と同じ値）
SIM_DT = 0.5
BISECT_ITERS = 14
SIM_MAX_TIME = 600.0
NO_STOP_SAFETY_MARGIN_S = 15.0
ATC_HOLD_MARGIN_KMH = 1.0         # 見積もりで先読みの線から下げる余裕（標準運転曲線の余裕1km/h と同じ）

# 路線の範囲（九段下の先は先行列車が走り去るための仮想の線路。東陽町の手前は後続列車の仮想の駅）
X_LO = -1.6
X_HI = CFG.STATIONS[-1]["position"] + CFG.F_RUNOFF_KM + 0.1


# =============================================================================
# 路線プロファイルと加速度
# =============================================================================
def resistance_at(position):
    return TRACK.grade(position) + TRACK.curve(position)


def grade_at(position):
    return TRACK.grade(position)


def speed_limit_at(position):
    """位置 position[km] の ATC 現示[km/h]（先頭位置で判定）"""
    return TRACK.atc_limit(position)


def travel_resistance(v):
    return VEH.travel_resistance(v)


def tractive_force(v):
    return VEH.tractive_force(v)


def coast_accel(position, speed):
    """惰行時の加速度[km/h/s]（負なら減速・正なら下り勾配で加速）"""
    return VEH.accel(ActionsMulti.coasting, speed, TRACK.grade(position), TRACK.curve(position))


def power_accel(position, speed):
    return VEH.accel(ActionsMulti.power, speed, TRACK.grade(position), TRACK.curve(position))


def brake_accel(position, speed):
    return VEH.accel(ActionsMulti.braking, speed, TRACK.grade(position), TRACK.curve(position))


# =============================================================================
# ATC の先読みの線（余裕0。現示そのものを、現示が下がる地点の手前から常用制動で先読みした線）
# =============================================================================
_PATTERN = None


def _build_pattern(margin=0.0, dx=0.0005):
    n = int((X_HI - X_LO) / dx) + 2
    xs = X_LO + dx * np.arange(n)
    c = np.array([TRACK.atc_limit(x) - margin for x in xs], dtype=float)
    for i in range(n - 2, -1, -1):
        v = c[i + 1]
        dec = -VEH.DECELERATE + (VEH.travel_resistance(v) + TRACK.grade(xs[i]) + TRACK.curve(xs[i])) / FACTOR_OF_INERTIA
        dec = max(dec, 0.05)
        v = v + dec * ((dx * 1000.0) / max(v / 3.6, 0.1))
        if v < c[i]:
            c[i] = v
    return float(xs[0]), dx, c


def atc_pattern_speed(position):
    """ATC の先読みの線[km/h]（この位置で出してよい最高の速さ。現示が下がる手前は新しい現示まで常用制動で落とせる速さ）。"""
    global _PATTERN
    if _PATTERN is None:
        _PATTERN = _build_pattern()
    x0, dx, c = _PATTERN
    i = int((position - x0) / dx)
    return float(c[min(max(i, 0), len(c) - 1)])


def atc_pattern_falling(position, speed, horizon_s=1.0):
    """この先 horizon_s 秒で先読みの線が下がるか（現示が下がる地点の手前の線の上にいるか）。"""
    ahead = position + max(speed, 10.0) / 3600.0 * horizon_s
    return atc_pattern_speed(ahead) < atc_pattern_speed(position) - 0.3


def next_limit_drop(position, ahead_km=1.0):
    """前方 ahead_km 以内で ATC 現示が下がる最初の地点 (距離[km], 下がった後の現示)。無ければ (None, None)。"""
    return TRACK.next_limit_drop(position, ahead_km)


def max_limit_between(a, b):
    """[a, b] の ATC 現示の最大[km/h]（目標速度の二分探索の上端に使う）。"""
    vals = [TRACK.atc_limit(a)] + [v for s, v in zip(TRACK.limit_starts, TRACK.limit_vals) if a < s <= b]
    return max(vals)


# =============================================================================
# 駅にちょうど止まる制動曲線（駅から逆積分。brake_curve_ymulti.BrakeCurve と同じ作り）
# =============================================================================
class BrakeCurve:
    def __init__(self, stop_position, v_max=95.0, grid_km=1e-5, back_km=2.0):
        self.stop_position = float(stop_position)
        xs, vs = [self.stop_position], [0.0]
        x, v = self.stop_position, 0.0
        while v < v_max and x > self.stop_position - back_km:
            a = brake_accel(x, v)
            if a >= 0.0:
                a = -0.0001
            v_prev = v - a * SUB_DT
            x_prev = x - (v_prev / 3600.0) * SUB_DT - (a / 3600.0) * (SUB_DT ** 2)
            x, v = x_prev, v_prev
            xs.append(x)
            vs.append(v)
        self._xs_by_v = list(xs)
        self._vs_by_v = list(vs)
        xs.reverse()
        vs.reverse()
        self._x0 = xs[0]
        self._dx = grid_km
        n = int((self.stop_position - self._x0) / grid_km) + 2
        grid = self._x0 + grid_km * np.arange(n)
        self._table = np.interp(grid, np.asarray(xs), np.asarray(vs))

    def speed_at(self, position):
        i = int((position - self._x0) / self._dx)
        if i < 0:
            return math.inf
        if i >= len(self._table):
            return 0.0
        return float(self._table[i])

    def stop_distance(self, speed):
        """速度 speed[km/h] で制動を始めたときに止まるまでの距離[km]（勾配を織り込む）。"""
        if speed <= 0.0:
            return 0.0
        vs, xs = self._vs_by_v, self._xs_by_v
        if speed >= vs[-1]:
            return max(0.0, self.stop_position - xs[-1])
        i = bisect_left(vs, speed)
        if i <= 0:
            return 0.0
        span = vs[i] - vs[i - 1]
        r = 0.0 if span <= 0 else (speed - vs[i - 1]) / span
        x = xs[i - 1] + r * (xs[i] - xs[i - 1])
        return max(0.0, self.stop_position - x)

    def brake_start_position(self, speed):
        return self.stop_position - self.stop_distance(speed)


_BRAKE_CACHE = {}


def get_brake_curve(stop_position):
    key = round(float(stop_position), 6)
    if key not in _BRAKE_CACHE:
        _BRAKE_CACHE[key] = BrakeCurve(stop_position)
    return _BRAKE_CACHE[key]


def station_stop_distance_m(speed, stop_position):
    """駅（固定位置）にちょうど止まるための制動距離[m]"""
    return get_brake_curve(stop_position).stop_distance(speed) * 1000.0


# =============================================================================
# 停止点が動く対象（先行列車）の制動距離: 今いる地点の勾配が一定とみなす（山形と同じ扱い）
# =============================================================================
_MOVING_CACHE = {}
_V_GRID = np.arange(0.0, 120.0001, 0.05)


def _moving_table(res):
    """勾配抵抗 res[kg/t] 一定で、速度 v から止まるまでの距離[m]の表（v は _V_GRID）。"""
    key = round(res, 2)
    t = _MOVING_CACHE.get(key)
    if t is None:
        u = _V_GRID
        dec = BRAKE_NOTCH_DECEL_KMHS + (VEH.travel_resistance(u) + key) / FACTOR_OF_INERTIA   # 減速度[km/h/s]（正）
        dec = np.maximum(dec, 0.05)
        f = (u / 3.6) / dec                                  # dx/dv [m / (km/h)]
        dist = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2.0 * np.diff(u))])
        t = dist
        if len(_MOVING_CACHE) > 4000:
            _MOVING_CACHE.clear()
        _MOVING_CACHE[key] = t
    return t


def moving_stop_distance_m(speed, position):
    """位置 position から速度 speed で制動を始めたときの停止距離[m]（その地点の勾配が一定とみなす）。"""
    if speed <= 0.0:
        return 0.0
    return float(np.interp(speed, _V_GRID, _moving_table(resistance_at(position))))


def cbtc_signal_speed(position, forward_position, base_limit):
    """CBTC の指示速度[km/h]。停止限界＝先行の先頭から CFG.CBTC_HEAD_MARGIN_KM（250m）手前に止まれる速さ。
    先行がいなければ base_limit をそのまま返す。"""
    if forward_position is None:
        return base_limit
    target_m = (forward_position - position - CFG.CBTC_HEAD_MARGIN_KM) * 1000.0
    if target_m <= 0.0:
        return 0.0
    tab = _moving_table(resistance_at(position))
    v = float(np.interp(target_m, tab, _V_GRID))
    return min(v, base_limit)


# =============================================================================
# 走行の見積もり（勾配・ATC の先読みの線を位置ごとに参照する）
# =============================================================================
def _atc_hold(x, v, a):
    """ATC の先読みの線を超えないようにした加速度。線の上（線−0.2km/h 超）なら制動で線に沿い、線の近く（線−余裕 以上）では
    それ以上加速しない（下り勾配で惰行しても加速するときは、制動と惰行を挟んで線の下を保つとみなす）。"""
    ceil = atc_pattern_speed(x)
    if v > ceil - 0.2:
        return min(a, brake_accel(x, v))
    if v >= ceil - ATC_HOLD_MARGIN_KMH and a > 0.0:
        return 0.0
    return a


REPOWER_DROP_KMH = 20.0       # 見積もりの惰行で巡航速度からこれだけ落ちたら（上り勾配）巡航速度まで力行し直す


def simulate_trip(v0, v_cruise, start_position, stop_position, dt=SIM_DT, max_time=SIM_MAX_TIME):
    """「v_cruise まで力行（ATC の先読みの線に抑えられていれば、線の下を保ちながら）→ 惰行 → 駅の制動曲線に当たったら制動」で
    駅まで走る所要時間。戻り値: (所要時間[s], 到達距離[m], 駅に届いたか)

    東西線では、惰行の途中で急な上り勾配（+35‰ など）に入ると失速するので、巡航速度から REPOWER_DROP_KMH（20km/h）落ちたら
    巡航速度まで力行し直す（山形には無い。入れないと「早く巡航速度に達して惰行に移る」低い巡航速度がすべて駅に届かず、
    二分探索が高い巡航速度に跳んでいた〔門前仲町→茅場町で67km/h・129秒〕）。"""
    bc = get_brake_curve(stop_position)
    v = max(0.0, v0)
    x = start_position
    t = 0.0
    phase = "accel" if v < v_cruise - 0.01 else "coast"
    repower = max(v_cruise - REPOWER_DROP_KMH, 10.0)
    for _ in range(int(max_time / dt)):
        if x >= stop_position:
            return t, (x - start_position) * 1000.0, True
        if phase == "brake" and v <= 0.0:
            return t, (x - start_position) * 1000.0, True
        if phase != "brake" and v >= bc.speed_at(x):
            phase = "brake"
        ceil = atc_pattern_speed(x) - ATC_HOLD_MARGIN_KMH
        if phase == "accel" and v >= v_cruise - 0.01:
            phase = "coast"
        elif phase == "coast" and v < repower:
            phase = "accel"
        if phase == "accel":
            a = _atc_hold(x, v, power_accel(x, v) if v < min(v_cruise, ceil) else coast_accel(x, v))
        elif phase == "coast":
            a = _atc_hold(x, v, coast_accel(x, v))
        else:
            a = brake_accel(x, v)
            if a >= 0.0:
                a = -0.05
        v_new = max(0.0, v + a * dt)
        x += ((v + v_new) / 2.0 / 3600.0) * dt
        v = v_new
        t += dt
        if phase != "brake" and v <= 0.0:
            return t, (x - start_position) * 1000.0, False
    return t, (x - start_position) * 1000.0, False


def coast_probe(position, speed, stop_position):
    """今の速度から惰行だけで駅の制動開始点に届くか (届くか, 制動開始点に達する速度)。
    下り勾配で先読みの線を超えそうなら制動して線の下を保つ（速度が下がる側にだけ働くので、届くかの判定は控えめになる）。"""
    bc = get_brake_curve(stop_position)
    v, x = max(0.0, speed), position
    for _ in range(int(SIM_MAX_TIME / SIM_DT)):
        if x >= stop_position or v >= bc.speed_at(x):
            return True, v
        a = _atc_hold(x, v, coast_accel(x, v))
        v_new = max(0.0, v + a * SIM_DT)
        x += ((v + v_new) / 2.0 / 3600.0) * SIM_DT
        v = v_new
        if v <= 0.5:
            return False, 0.0
    return False, v


def coast_reachable(position, speed, stop_position):
    return coast_probe(position, speed, stop_position)[0]


def coast_arrival_speed(position, speed, stop_position):
    return coast_probe(position, speed, stop_position)[1]


def calculate_required_speed(current_speed, position, stop_position, time_to_station, speed_limit):
    """定時運行に必要な巡航速度[km/h]（この速度まで力行し、その後は惰行に切り替えれば定刻に着く速度）。
    speed_limit は二分探索の上端（区間の残りの ATC 現示の最大を渡す。見積もりの中では先読みの線で抑える）。"""
    dist_m = (stop_position - position) * 1000.0
    if dist_m <= 0.0 or speed_limit <= 0.0:
        return 0.0
    if time_to_station <= 0.0:
        return speed_limit
    t_now, _d, ok_now = simulate_trip(current_speed, current_speed, position, stop_position)
    if ok_now and t_now <= time_to_station:
        return current_speed
    lo, hi = current_speed, speed_limit
    for _ in range(BISECT_ITERS):
        mid = (lo + hi) / 2.0
        t_sim, _d, ok = simulate_trip(current_speed, mid, position, stop_position)
        if not ok:
            t_sim = SIM_MAX_TIME
        if t_sim > time_to_station:
            lo = mid
        else:
            hi = mid
    return min(hi, speed_limit)


def calculate_no_stop_target_speed(current_speed, position, stop_position, time_to_station,
                                   forward_clear_remaining_time, speed_limit, safety_margin=NO_STOP_SAFETY_MARGIN_S):
    """機外停車（駅間停車）を避けつつ進める加速上限[km/h]（山形と同じ定義）。"""
    if forward_clear_remaining_time <= 0.0:
        return calculate_required_speed(current_speed, position, stop_position, time_to_station, speed_limit)
    effective_time = max(time_to_station, forward_clear_remaining_time + safety_margin)
    if effective_time <= time_to_station + 1e-6:
        return calculate_required_speed(current_speed, position, stop_position, time_to_station, speed_limit)
    dist_m = (stop_position - position) * 1000.0
    if dist_m <= 0.0 or speed_limit <= 0.0:
        return 0.0
    lo, hi = 1.0, speed_limit
    for _ in range(BISECT_ITERS):
        mid = (lo + hi) / 2.0
        t_sim, _d, ok = simulate_trip(mid, mid, position, stop_position)
        if not ok:
            t_sim = SIM_MAX_TIME
        if t_sim > effective_time:
            lo = mid
        else:
            hi = mid
    return min(hi, speed_limit)


# =============================================================================
# 現示回避速度（先行が発車することを前提に、信号に一度も当たらない最速の巡航速度）
# =============================================================================
FWD_DEPART_ACCEL = 2.0        # 先行が発車したあとの加速の近似[km/h/s]（15000系は起動 3.3km/h/s）
FWD_DEPART_VMAX = 55.0
SIGNAL_SIM_DT = 3.0
SIGNAL_BISECT_ITERS = 10
SIGNAL_HORIZON_MARGIN_S = 90.0


def _forward_position_at(t, stop_position, clear_remaining):
    if t <= clear_remaining:
        return stop_position
    d = t - clear_remaining
    t_full = FWD_DEPART_VMAX / FWD_DEPART_ACCEL
    if d <= t_full:
        km = (FWD_DEPART_ACCEL * d * d / 2.0) / 3600.0
    else:
        km = (FWD_DEPART_VMAX * t_full / 2.0 + FWD_DEPART_VMAX * (d - t_full)) / 3600.0
    return stop_position + km


def _runs_clear_of_signal(v_cruise, position, speed, stop_position, clear_remaining, speed_limit, dt=SIGNAL_SIM_DT):
    bc = get_brake_curve(stop_position)
    v, x, t = max(0.0, speed), position, 0.0
    horizon = clear_remaining + SIGNAL_HORIZON_MARGIN_S
    while t < horizon:
        if x >= stop_position:
            return True
        fp = _forward_position_at(t, stop_position, clear_remaining)
        ceil = atc_pattern_speed(x)
        sig = min(ceil, cbtc_signal_speed(x, fp, ceil))
        if v > sig + 0.5:
            return False
        if v >= bc.speed_at(x):
            a = brake_accel(x, v)
        elif v < min(v_cruise, ceil - ATC_HOLD_MARGIN_KMH) - 1.0:
            a = power_accel(x, v)
        else:
            a = _atc_hold(x, v, coast_accel(x, v))
        v_new = max(0.0, v + a * dt)
        x += ((v + v_new) / 2.0 / 3600.0) * dt
        v = v_new
        t += dt
        if v <= 0.05 and x < stop_position - 0.001:
            return False
    return True


_SFS_CACHE = {}
_SFS_CACHE_MAX = 20000


def signal_free_speed(position, speed, stop_position, clear_remaining, speed_limit, iters=SIGNAL_BISECT_ITERS):
    """先行が発車することを前提に、信号に一度も当たらない最速の巡航速度[km/h]。当たらない速度が無ければ None。"""
    if clear_remaining <= 0.0:
        return speed_limit
    if stop_position - position <= 0.0:
        return speed_limit
    key = (round(position / 0.02), round(speed / 2.0), round(clear_remaining / 5.0),
           round(stop_position, 4), round(speed_limit, 1))
    hit = _SFS_CACHE.get(key)
    if hit is not None:
        return hit[0]
    if _runs_clear_of_signal(speed_limit, position, speed, stop_position, clear_remaining, speed_limit):
        best = speed_limit
    else:
        lo, hi, best = 0.0, speed_limit, None
        for _ in range(iters):
            mid = (lo + hi) / 2.0
            if _runs_clear_of_signal(mid, position, speed, stop_position, clear_remaining, speed_limit):
                best, lo = mid, mid
            else:
                hi = mid
    if len(_SFS_CACHE) > _SFS_CACHE_MAX:
        _SFS_CACHE.clear()
    _SFS_CACHE[key] = (best,)
    return best


# =============================================================================
# 駅停車中の発車判断に使う指標
# =============================================================================
def time_to_stop_limit(position, stop_position, forward_position_at_stop=None, speed_limit=70.0, v_cruise=None):
    """今この位置から発車したとき、先行が次駅に停車している場合の停止限界（次駅の CBTC_HEAD_MARGIN_KM 手前）に
    着くまでの秒数[s]（ATC の先読みの線の下を保つ）。"""
    limit_pos = stop_position - CFG.CBTC_HEAD_MARGIN_KM
    if limit_pos <= position:
        return 0.0
    v_cruise = v_cruise if v_cruise is not None else speed_limit
    v, x, t = 0.0, position, 0.0
    for _ in range(int(SIM_MAX_TIME / SIM_DT)):
        if x >= limit_pos:
            return t
        ceil = atc_pattern_speed(x) - ATC_HOLD_MARGIN_KMH
        a = power_accel(x, v) if v < min(v_cruise, ceil) else _atc_hold(x, v, coast_accel(x, v))
        v_new = max(0.0, v + a * SIM_DT)
        x += ((v + v_new) / 2.0 / 3600.0) * SIM_DT
        v = v_new
        t += SIM_DT
        if v <= 0.0 and t > 5.0:
            return SIM_MAX_TIME
    return t


if __name__ == "__main__":
    import time as _time
    st = CFG.STATIONS
    print("=== ATC の先読みの線（余裕0）と駅の制動距離 ===")
    for k in range(CFG.N_SECTIONS):
        a, b = st[k]["position"], st[k + 1]["position"]
        print(f"\n--- 区間{k} {st[k]['name_ja']}→{st[k + 1]['name_ja']} {(b - a) * 1000:.0f} m / 標準 {CFG.RUNNING_TIMES[k]:.0f}s ---")
        for f in (0.1, 0.3, 0.5, 0.7, 0.9):
            x = a + (b - a) * f
            print(f"  {(x - a) * 1000:6.0f}m 勾配{grade_at(x):+6.1f}‰ 現示{speed_limit_at(x):3.0f} 先読み{atc_pattern_speed(x):5.1f}"
                  f" 惰行a{coast_accel(x, 50):+6.2f} 力行a{power_accel(x, 50):+6.2f} 50km/hの制動距離 {station_stop_distance_m(50, b):6.1f}m")
        rq = calculate_required_speed(0.0, a, b, CFG.RUNNING_TIMES[k], max_limit_between(a, b))
        t, _d, ok = simulate_trip(0.0, rq, a, b)
        print(f"  定時に必要な巡航速度（発車時）: {rq:.1f} km/h → 見積もりの所要 {t:.1f}s（{'届く' if ok else '届かない'}）")
    print("\n=== CBTC（先行の先頭から250m手前が停止限界）===")
    for d in (0.26, 0.3, 0.4, 0.6, 1.0):
        print(f"  先行まで {d * 1000:.0f} m → {cbtc_signal_speed(1.0, 1.0 + d, 70.0):5.1f} km/h")
    t0 = _time.perf_counter()
    for _ in range(50):
        calculate_required_speed(40.0, st[2]["position"] + 0.3, st[3]["position"], 100.0, 70.0)
    print(f"\ncalculate_required_speed: {(_time.perf_counter() - t0) / 50 * 1000:.2f} ms/回")
