# -*- coding: utf-8 -*-
"""
東西線（`*_tozai` 系）の**後続列車**モデル（2026-10-24・設計メモ §10.60）。山形の `backward_train_ymulti.BackwardTrain` と同じ考え方で、
自列車を先行として見る CBTC 制御の列車を毎歩動かす（固定の走行表だと、自列車が早めに惰行したとき追突するため）。

  起点   : 東陽町の手前 VIRTUAL_BACK_KM（1.2km。南砂町のあたり）の仮想の駅（勾配・ATC 現示は路線データのまま。データの無い所は平坦）。
           山形のあやめ公園と同じ役目で、自列車が東陽町に留まるときに後続が駅で待てるようにする
  時刻表 : 後続は仮の時刻表の1本後（運転間隔140秒＋出発遅延）。東陽町を発車予定より早く出ない。各駅の停車は標準停車（stay_a_time）＋ dwell_extra
  発車判断: 自列車と同じ状況①の論理（先行クリア残時間 ≦ 停止限界到達時間 − 30秒なら発車）
  目標速度: ATC の先読みの線−1km/h・機外停車防止の加速上限（先行＝自列車）・CBTC の小さい方
自列車の運動・行動の禁止には影響しない（観測・報酬〔列車間隔〕にだけ現れる）。
"""
import config_tozai as CFG
import required_speed_tozai as rsm
from actions import Actions
from train_tozai import TrainTozai

VIRTUAL_BACK_KM = 1.2
REACCEL_BAND = 3.0
DEPART_MARGIN_S = 30.0
DELAYED_DWELL_EXTRA_S = 15.0
EGO_HOLD_UNKNOWN_S = 999.0
_RT_VIRTUAL = None


def _virtual_running_time():
    """仮想の駅 → 東陽町の所要[秒]（ATC の先読みの線−1km/h まで力行・惰行・駅の制動曲線で制動）。"""
    global _RT_VIRTUAL
    if _RT_VIRTUAL is None:
        x0, x1 = -VIRTUAL_BACK_KM, CFG.STATIONS[0]["position"]
        tr = TrainTozai(x1, x0, 0.0)
        bc = rsm.get_brake_curve(x1)
        t, braking = 0.0, False
        while t < 600.0:
            x, v = tr.position, tr.speed
            if x >= x1 - 1e-5 or (braking and v <= 0.05):
                break
            if not braking and v >= bc.speed_at(x):
                braking = True
            if braking or v > rsm.atc_pattern_speed(x) - 0.5:
                a = Actions.deceleration
            elif v < rsm.atc_pattern_speed(x) - 3.0:
                a = Actions.acceleration
            else:
                a = Actions.coasting
            tr.step(a, 0.25)
            t += 0.25
        _RT_VIRTUAL = t
    return _RT_VIRTUAL


class BackwardTrainTozai:
    """自列車の後ろを走る列車。毎歩 `step()` を呼んで進める（時刻は環境の通算時刻）。"""

    def __init__(self, delay=0.0, dwell_extra=0.0, dispatch=None, ego_start_t=0.0):
        self.stations = [-VIRTUAL_BACK_KM] + [s["position"] for s in CFG.STATIONS]
        self.rt = [_virtual_running_time()] + list(CFG.RUNNING_TIMES)
        self.delay = float(delay)
        self.dwell_extra = float(dwell_extra)
        if dispatch:
            if dispatch.get("type", "none") not in CFG.DISPATCH_TYPES:
                raise ValueError(f"未知の指令種別: {dispatch.get('type')!r}")
            si = dispatch.get("station")
            if si is None or not (0 <= int(si) < len(CFG.STATIONS)):
                raise ValueError(f"指令の station が範囲外: {si!r}")
        self.dispatch = dispatch
        # 後続は東陽町を「自列車の発車予定＋運転間隔＋遅延」に発車する予定。仮想の駅はそれに間に合うよう発車する
        self.sched_dep_origin = CFG.STD_DEPARTURE_INTERVAL + self.delay
        self.depart_virtual_t = self.sched_dep_origin - CFG.std_dwell(0) - self.rt[0]
        self.reset(ego_start_t)

    def reset(self, ego_start_t):
        self.next_idx = 1
        self.train = TrainTozai(self.stations[1], position=self.stations[0], speed=0.0)
        self.dwelling = True
        self.dwell_elapsed = 0.0
        self.time = float(ego_start_t)
        self.section_elapsed = 0.0
        self.notch = int(Actions.deceleration)
        self.departed = False             # 仮想の駅を発車したか
        self.mid_section_stops = 0
        self._mid_stopped = False
        self.min_gap_m = float("inf")
        self.track_gap = True

    def rebase(self, t):
        """自列車が起点駅の停車から始めるとき、時刻を合わせ直す（まだ仮想の駅にいる間だけ）。"""
        if not self.departed:
            self.time = float(t)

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
        return (ego_position - CFG.TRAIN_LENGTH_KM - self.train.position) * 1000.0

    def _base_dwell(self):
        """今停車している駅の停車時間[秒]（仮想の駅は0）。"""
        k = self.next_idx - 2                  # 停車中は next_idx がその駅の次を指す（stations は仮想の駅が先頭）
        return 0.0 if k < 0 else CFG.std_dwell(k) + self.dwell_extra

    def _dispatch_hold_dwell(self):
        if not self.dispatch or self.next_idx >= len(self.stations):
            return 0.0
        d = CFG.DISPATCH_TYPES.get(self.dispatch.get("type", "none"))
        si = self.dispatch.get("station")
        if not d or not d.get("hold_recommended") or si is None:
            return 0.0
        if int(si) <= self.next_idx - 1:          # 当該駅が後続の次駅以前なら、自列車はそこまで進む
            return 0.0
        return float(d.get("forward_dwell") or 0.0)

    def _ego_clear_remaining(self, ego_position, ego_dwell_station, ego_dwell_elapsed):
        nxt = self.next_station
        if nxt is None:
            return 0.0
        dispatch_dwell = self._dispatch_hold_dwell()
        if ego_dwell_station is not None and abs(ego_dwell_station - nxt) <= 1e-6:
            if dispatch_dwell > 0.0:
                return EGO_HOLD_UNKNOWN_S
            base = CFG.std_dwell(self.next_idx - 1)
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
        rt = self.rt[min(self.next_idx - 1, len(self.rt) - 1)]
        remain_t = max(rt - self.section_elapsed, 10.0)
        cap_ns = rsm.calculate_no_stop_target_speed(v, x, nxt, remain_t, clear_remaining, rsm.max_limit_between(x, nxt))
        cap_cbtc = rsm.cbtc_signal_speed(x, ego_position - CFG.CBTC_GUARD_KM, cap_line)
        return max(0.0, min(cap_line, cap_ns, cap_cbtc))

    def step(self, dt, ego_position, ego_dwell_station=None, ego_dwell_elapsed=0.0):
        self.time += dt
        if self.track_gap:
            self.min_gap_m = min(self.min_gap_m, self.gap_m(ego_position))
        clear = self._ego_clear_remaining(ego_position, ego_dwell_station, ego_dwell_elapsed)
        if self.dwelling:
            self.dwell_elapsed += dt
            self.notch = int(Actions.deceleration)
            if not self.departed:
                if self.time < self.depart_virtual_t:
                    return
            else:
                if self.dwell_elapsed < self._base_dwell():
                    return
                if self.next_idx == 2 and self.time < self.sched_dep_origin:
                    return                         # 東陽町は発車予定より早く出ない
            nxt = self.next_station
            if nxt is not None and clear > 0.0:
                reach = rsm.time_to_stop_limit(self.train.position, nxt, speed_limit=rsm.max_limit_between(self.train.position, nxt))
                if clear > reach - DEPART_MARGIN_S:
                    return
            self.dwelling = False
            self.departed = True
            self.dwell_elapsed = 0.0
            self.section_elapsed = 0.0
            return
        self.section_elapsed += dt
        nxt = self.next_station
        if nxt is None:
            return
        bc = rsm.get_brake_curve(nxt)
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

    def remaining_hold_s(self):
        """駅を発車できるようになるまでの残り時間[秒]（走行中は0）。車間を時間で測るのに使う。"""
        if not self.dwelling:
            return 0.0
        if not self.departed:
            return max(0.0, self.depart_virtual_t - self.time)
        rem = max(0.0, self._base_dwell() + self._dispatch_hold_dwell() - self.dwell_elapsed)
        if self.next_idx == 2:
            rem = max(rem, self.sched_dep_origin - self.time)
        return rem

    def info_text(self, ego_position):
        gap = self.gap_m(ego_position)
        if gap <= 0.0 or gap > 5000.0:
            return "後続列車なし"
        return f"後方 {gap:.1f} m 後ろを {self.train.speed:.1f} km/h で走行中"


if __name__ == "__main__":
    bt = BackwardTrainTozai()
    print(f"仮想の駅（東陽町の {VIRTUAL_BACK_KM} km 手前）→ 東陽町: {bt.rt[0]:.1f} 秒")
    print(f"後続は 時刻 {bt.depart_virtual_t:.0f} 秒に仮想の駅を発車し、東陽町を {bt.sched_dep_origin:.0f} 秒に発車する予定")
    ego = CFG.STATIONS[1]["position"]          # 自列車が木場にいるとして走らせる
    for t in range(0, 400, 20):
        for _ in range(20):
            bt.step(1.0, ego, CFG.STATIONS[1]["position"] if t < 1000 else None, 10.0)
        print(f"  t={t + 20:3d}s 位置 {bt.position * 1000:8.1f} m 速度 {bt.speed:5.1f} 停車中 {bt.dwelling} {bt.info_text(ego)}")
