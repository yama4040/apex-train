# -*- coding: utf-8 -*-
"""
東西線（B線・中野方面）東陽町→九段下の強化学習環境（`*_tozai` 系。2026-10-24・利用者の判断・設計メモ §10.60）。

山形の `environment_ymulti.EnvironmentYMulti` と同じ作り・同じ使い方（reset・step・forbidden_action・snapshot/restore・
生の状態辞書・観測）で、路線・車両・時刻表を東西線に入れ替えたもの。山形の環境は変更しない。

山形との違い:
  1. 8駅・7駅間（中間駅は6つ）。どの中間駅でも done にせず停車フェーズへ移り、3ノッチを「発車（力行）／待機（制動）」に読み替える。
  2. 車両は15000系（10両・200m。train_tozai.TrainTozai）。CBTC の停止限界は先行の先頭から250m手前、異常接近は220m。
  3. **ATC 現示**を制限速度とする。現示が下がる地点の手前は先読みの線（required_speed_tozai.atc_pattern_speed）を上限にし、
     1歩先でこの線を超える力行・惰行を禁止する（`_atc_forbid`。CBTC・駅の先読みと同じ「禁止」で、ATC のブレーキに当たる前に落とす）。
     信号の速さ（signal_speed）＝ ATC の先読みの線と CBTC の低い方。どちらが効いているかは atc_signal_speed・cbtc_signal_speed に分けて持つ。
  4. **駅ごとの標準停車時間**（stay_a_time。25秒か30秒）。最低停車時間も同じ値。生の状態に dwell_std を足した。
  5. 仮の時刻表（config_tozai。標準運転時分＋標準停車時間・運転間隔140秒）。
  6. 生の状態に、その地点で標準運転曲線が使っているノッチ（std_notch。標準運転曲線は動的計画法で引いたもの）を足した。
"""
import os
import copy
import codecs

import numpy as np
import pandas as pd

import config_tozai as CFG
import reward_features_tozai as rf
import required_speed_tozai as rsm
import headway_table_tozai as hwt
from train_tozai import TrainTozai, get_vstd, NOTCH_JA
from actions import Actions

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEPART_GRACE_S = 3.0
SIGNAL_CLEAR_GRACE_S = 15.0
STOP_SHORT_GRACE_S = 5.0
HELD_RESET_SPEED_KMH = 10.0
DEPART_PLATFORM_M = 5.0
MIN_HEADWAY_WITH_START_DWELL = 70.0
DELAY_DWELL_THRESHOLD_S = 30.0    # 先行の前駅出発遅延[秒]の閾値
DELAYED_DWELL_EXTRA_S = 15.0      # そのときの想定次駅停車時間＝標準停車＋15秒（山形の45秒＝30＋15と同じ）
OBSERVED_DWELL_LOOKAHEAD_S = CFG.OBSERVED_DWELL_LOOKAHEAD_S


class EnvironmentTozai:
    """東陽町→九段下を1エピソードで走る環境。"""

    NUM_STATES = 59
    NUM_STATES_LONG = 63
    NUM_ACTIONS = len(Actions)

    def __init__(self, time_step=1.0, load_reward_predictor=False, reward_mode="rule", stop_mode="precise",
                 long_dwell_obs=False):
        self.__time_step = time_step
        self.base_time_step = time_step
        self.long_dwell_obs = bool(long_dwell_obs)
        self.num_states = self.NUM_STATES_LONG if self.long_dwell_obs else self.NUM_STATES
        if stop_mode not in CFG.STOP_MODES:
            raise ValueError(f"stop_mode は {CFG.STOP_MODES} のどれか: {stop_mode!r}")
        self.stop_mode = stop_mode
        self.exact_brake = CFG.ROUGH_EXACT_BRAKE
        self.stations = [{"index": s["index"], "name": s["name_ja"], "position": s["position"]} for s in CFG.STATIONS]
        self.n_sections = CFG.N_SECTIONS
        self.sched_arrival = CFG.scheduled_arrival_times()
        self.sched_departure = CFG.scheduled_departure_times()
        self.v_std_table = get_vstd()
        self.headway_table = hwt.HeadwayTable()
        self._csv_cache = {}
        # 報酬: 東西線の報酬NNはまだ無いので、今はルール報酬（rule_reward_tozai。下書き）だけ
        self.reward_mode = "rule"
        self.reward_predictor = None
        self.last_llm_reward = 0.0
        self.current_mode = "normal"
        self.executed_action = None

    # ------------------------------------------------------------------ reset
    def reset(self, delay=0.0, weight_correction=1.0, f_train_csv=None, headway=None,
              forward_train_delay=None, start_section=0, start_position_offset=0.0,
              dispatch=None, start_dwell=False, backward_delay=None, backward_dwell_extra=0.0, forward_dwell=None):
        """エピソードを初期化する（引数は山形の環境と同じ。backward_dwell は駅ごとの標準停車に足す秒 backward_dwell_extra）。

        dispatch の station は STATIONS 上の位置（0=東陽町 … 7=九段下）。forward_dwell は {駅の位置: 秒}。
        """
        self.section = int(start_section)
        self.departure_station = self.stations[self.section]
        self.arrival_station = self.stations[self.section + 1]
        start_position = self.departure_station["position"] + start_position_offset
        self.train = TrainTozai(self.arrival_station["position"], start_position, 0.0, weight_correction)
        self.wc = weight_correction

        self.t = self.sched_departure[self.section] + delay
        if start_position_offset != 0.0:
            self.t += self.v_std_table.t_std(self.section, start_position)
        self.ego_delay = float(delay)
        self.section_start_t = self.t
        self.episode_start_t = self.t

        self.is_dwelling = False
        self.dwell_elapsed = 0.0
        self.dwell_station_index = None
        self.dwell_sched_arrive = 0.0
        self.departed_by_agent = False
        self.suspended = False
        self._suspend_since = None
        self._dwell_unblocked_s = 0.0

        self._last_speed_limit = max(self.train.current_speed_limit, 1.0)
        self._stall_check_t = self.t
        self._stall_check_pos = self.train.position
        self._stopped_free_since = None
        self._held_in_stop = False

        self.pre_action = Actions.deceleration
        self.holding_time = 30.0
        self.prev_notch = None
        self.prev_notch_duration = 0.0
        self.last_llm_reward = 0.0
        self.current_mode = "normal"
        self.executed_action = None
        self.goal_reached = False
        self.failed = False
        self.fail_reason = ""

        self.dispatch = dict(dispatch) if dispatch else None
        if self.dispatch and self.dispatch.get("type", "none") == "none":
            self.dispatch = None
        self.dispatch_time = None
        self.dwell_log = []

        # --- 先行列車（1秒ごとの走行表を再生する） ---
        self.forward_csv_path = f_train_csv
        self.fowerd_train = None
        self.fowerd_train_controls = None
        self.headway = headway
        if forward_train_delay is not None:
            self.forward_train_delay = float(forward_train_delay)
        elif headway is not None:
            self.forward_train_delay = max(0.0, CFG.STD_DEPARTURE_INTERVAL - float(headway))
        else:
            self.forward_train_delay = 0.0
        if f_train_csv:
            ctr = self.read_csv(f_train_csv)
            self.fowerd_train_controls = [{"time": i, "position": float(ctr["position"][i]), "speed": float(ctr["speed"][i])}
                                          for i in range(len(ctr))]
            if headway is None:
                raise ValueError("先行列車CSVを指定する場合は headway（出発間隔[秒]）が必要です")
            for si, sec in dict(forward_dwell or {}).items():
                self._apply_forward_dwell(int(si), float(sec))
            idx = min(max(int(float(headway) + self.t), 0), len(self.fowerd_train_controls) - 1)
            c = self.fowerd_train_controls[idx]
            self.fowerd_train = TrainTozai(self.stations[-1]["position"] + CFG.F_RUNOFF_KM, c["position"], c["speed"])
        # --- 後続列車 ---
        self.backward_delay = None if backward_delay is None else float(backward_delay)
        self.backward_train = None
        if self.backward_delay is not None:
            from backward_train_tozai import BackwardTrainTozai
            self.backward_train = BackwardTrainTozai(delay=self.backward_delay, dwell_extra=backward_dwell_extra,
                                                     dispatch=self.dispatch, ego_start_t=self.t)
        self._refresh_forward_times()
        self._resolve_dispatch_time()
        if start_dwell:
            self._begin_start_dwell(delay)
        self._validate_initial_gap()
        return self.normalized_state

    def _apply_forward_dwell(self, station_index, seconds):
        ctr = self.fowerd_train_controls
        P = self.stations[station_index]["position"]
        stop = [i for i, c in enumerate(ctr) if abs(c["position"] - P) < 0.05 and c["speed"] < 0.5]
        if not stop:
            return
        i0 = i1 = stop[0]
        while i1 + 1 < len(ctr) and abs(ctr[i1 + 1]["position"] - P) < 0.05 and ctr[i1 + 1]["speed"] < 0.5:
            i1 += 1
        cur, new = i1 - i0 + 1, max(int(round(seconds)), 1)
        if new > cur:
            ctr[i1 + 1:i1 + 1] = [dict(ctr[i1]) for _ in range(new - cur)]
        elif new < cur:
            del ctr[i0 + new:i1 + 1]
        for i, c in enumerate(ctr):
            c["time"] = i

    def _validate_initial_gap(self):
        if self.fowerd_train is None:
            return
        gap = self.fowerd_train_remaining_distance
        if gap < CFG.CBTC_HEAD_MARGIN_KM:
            raise ValueError(f"開始時点の車間 {gap * 1000:.1f} m がCBTC停止限界 {CFG.CBTC_HEAD_MARGIN_KM * 1000:.0f} m を下回っています"
                             f"（出発間隔 {self.headway} 秒 / 開始時刻 {self.t:.1f} 秒）。出発間隔を大きくしてください。")

    # ------------------------------------------------------------ 指令交信
    def _resolve_dispatch_time(self):
        if not self.dispatch:
            self.dispatch_time = None
            return
        t = self.dispatch.get("time")
        if t is not None:
            self.dispatch_time = float(t)
            return
        k = int(self.dispatch.get("station", 0))
        offset = self.headway if self.headway is not None else 0.0
        prev_pos = self.stations[k - 1]["position"] if 1 <= k < len(self.stations) else None
        dep = self._forward_depart_time_at(prev_pos) if prev_pos is not None else None
        if dep is not None:
            self.dispatch_time = dep - offset
            return
        self.dispatch_time = -offset if prev_pos is not None else 0.0

    def _forward_depart_time_at(self, position):
        ctr = self.fowerd_train_controls
        if not ctr or position is None:
            return None
        stopped = False
        for c in ctr:
            if abs(c["position"] - position) < 0.05 and c["speed"] < 0.5:
                stopped = True
            elif stopped and c["speed"] > 0.5 and c["position"] >= position - 0.05:
                return float(c["time"])
        return None

    @property
    def dispatch_active(self):
        return self.dispatch is not None and self.dispatch_time is not None and self.t >= self.dispatch_time

    @property
    def dispatch_type(self):
        return self.dispatch["type"] if self.dispatch_active else "none"

    @property
    def dispatch_station_index(self):
        return int(self.dispatch["station"]) if self.dispatch_active else None

    @property
    def dispatch_info(self):
        if not self.dispatch_active:
            return CFG.DISPATCH_TYPES["none"]["template"]
        return CFG.dispatch_text(self.dispatch["type"], int(self.dispatch["station"]))

    @property
    def dispatch_elapsed(self):
        return max(0.0, self.t - self.dispatch_time) if self.dispatch_active else 0.0

    @property
    def dispatch_station_ahead(self):
        k = self.dispatch_station_index
        return -1.0 if k is None else float(k - self.section)

    @property
    def dispatch_expected_dwell(self):
        if not self.dispatch_active:
            return 0.0
        d = CFG.DISPATCH_TYPES[self.dispatch["type"]]
        base = d["forward_dwell"] or CFG.std_dwell(self.dispatch["station"])
        return base + d["clear_bonus"]

    # -------------------------------------------------- 起点駅での停車フェーズ
    def _begin_start_dwell(self, delay):
        self.dwell_sched_arrive = self.sched_departure[self.section] - CFG.std_dwell(self.section)
        self.t = self.dwell_sched_arrive + delay
        self.section_start_t = self.t
        self.episode_start_t = self.t
        self.is_dwelling = True
        self.dwell_elapsed = 0.0
        self.dwell_station_index = self.section
        self._dwell_unblocked_s = 0.0
        self.dwell_log.append({"station": self.departure_station["name"], "arrive_t": self.t, "dwell": None,
                               "forced": False, "stop_error_m": 0.0})
        self._sync_forward(0.0)
        self._resolve_dispatch_time()
        if self.backward_train is not None:
            self.backward_train.rebase(self.t)

    # -------------------------------------------------------- 先行列車の時刻
    def _refresh_forward_times(self):
        self.forward_arrive_time = None
        self.forward_depart_time = None
        ctr = self.fowerd_train_controls
        if not ctr:
            return
        P = self.arrival_station["position"]
        stopped = False
        for c in ctr:
            if abs(c["position"] - P) < 0.05 and c["speed"] < 0.5:
                if self.forward_arrive_time is None:
                    self.forward_arrive_time = float(c["time"])
                stopped = True
            elif stopped and c["speed"] > 0.5 and c["position"] >= P - 0.05:
                self.forward_depart_time = float(c["time"])
                break

    @property
    def _forward_csv_time(self):
        return self.t + (self.headway if self.headway is not None else 0.0)

    def _sync_forward(self, dt):
        if self.fowerd_train is None:
            return
        ctr = self.fowerd_train_controls
        tau = self.t + dt + (self.headway if self.headway is not None else 0.0)
        i = int(tau)
        if i >= len(ctr) - 1:
            self.fowerd_train.set_states(ctr[-1]["speed"], ctr[-1]["position"])
        elif i < 0:
            self.fowerd_train.set_states(ctr[0]["speed"], ctr[0]["position"])
        else:
            f = tau - i
            p = ctr[i]["position"] + (ctr[i + 1]["position"] - ctr[i]["position"]) * f
            v = ctr[i]["speed"] + (ctr[i + 1]["speed"] - ctr[i]["speed"]) * f
            self.fowerd_train.set_states(v, p)

    # ------------------------------------------------------------------- step
    def step(self, action):
        if self.is_dwelling:
            return self._step_dwell(action)
        return self._step_running(action)

    def _step_running(self, action):
        dt = self.time_step
        action_enum = Actions(action)
        exact = (self.stop_mode == "rough" and self.exact_brake and action_enum == Actions.deceleration
                 and self.speed > 0.0 and self._station_forbid()[1] and not self._cbtc_forbid()[1])
        self._sync_forward(dt)
        self._sync_backward(dt)
        if exact:
            self._exact_station_brake(dt)
        else:
            self.train.step(action_enum, dt)
        self.executed_action = action_enum
        self.t += dt
        self._update_notch_history(action_enum, dt)
        raw = self._build_raw_state(action_enum)
        llm_reward = self._evaluate(raw)
        reward = (llm_reward - 0.5) * (dt / self.base_time_step)
        done = self._check_failures()
        if done and self.failed:
            llm_reward = self._mark_failure(raw)
            reward = (llm_reward - 0.5) * (dt / self.base_time_step)
        if not done and self._in_stop_window():
            reward = (llm_reward - 0.5)
            if self.section >= self.n_sections - 1:
                done = True
                self.goal_reached = True
            else:
                self._enter_dwell()
        return self.normalized_state, reward, done

    def _exact_station_brake(self, dt):
        base = self.train.time_step_base
        n = int(round(dt / base))
        p = self.arrival_station["position"]
        braking = False
        for _ in range(n):
            if not braking and rsm.station_stop_distance_m(self.speed, p) >= (p - self.position) * 1000.0:
                braking = True
            self.train.step(Actions.deceleration if braking else Actions.coasting, base)

    def _step_dwell(self, action):
        dt = CFG.DWELL_TIME_STEP
        departable = (self.dwell_elapsed + dt) >= CFG.dwell_min(self.dwell_station_index)
        action_enum = Actions(action)
        if action_enum == Actions.coasting:
            action_enum = Actions.deceleration
        self.executed_action = action_enum
        self._sync_forward(dt)
        self._sync_backward(dt)
        self.t += dt
        self.dwell_elapsed += dt
        self._update_notch_history(action_enum, dt)
        raw = self._build_raw_state(action_enum)
        llm_reward = self._evaluate(raw)
        reward = (llm_reward - 0.5) * (dt / self.base_time_step)
        if departable and action_enum == Actions.acceleration:
            self.departed_by_agent = True
            self.dwell_log[-1]["dwell"] = self.dwell_elapsed
            self._leave_dwell()
        done = False
        if self.is_dwelling and self.dispatch_active:
            term = CFG.DISPATCH_TYPES[self.dispatch["type"]]["terminate_after_dwell"]
            if term is not None:
                if self._suspend_since is None:
                    self._suspend_since = max(self.t - self.dwell_elapsed, self.dispatch_time)
                if self.t - self._suspend_since >= term:
                    done = True
                    self.suspended = True
                    self.dwell_log[-1]["dwell"] = self.dwell_elapsed
        if not done and self.is_dwelling:
            done = self._check_long_dwell()
        if not done and self.t >= CFG.total_scheduled_time() + CFG.TIME_OVER_MARGIN_S:
            done = True
            self.failed = True
            self.fail_reason = "タイムオーバー（停車中）"
        if done and self.failed:
            llm_reward = self._mark_failure(raw)
            reward = (llm_reward - 0.5) * (dt / self.base_time_step)
        return self.normalized_state, reward, done

    def _check_long_dwell(self):
        blocked = self.fowerd_train is not None and self.forward_clear_remaining_time > 0.0
        if not blocked:
            self._dwell_unblocked_s += CFG.DWELL_TIME_STEP
        hold = (self.dispatch_active and self.dispatch_station_index == self.section + 1
                and CFG.DISPATCH_TYPES[self.dispatch["type"]]["hold_recommended"])
        expected = CFG.DISPATCH_TYPES[self.dispatch["type"]]["forward_dwell"] if hold else None
        suspend = (blocked and hold and expected is not None and self.forward_dwell_elapsed >=
                   expected + CFG.DISPATCH_DWELL_JITTER_S + CFG.DWELL_SUSPEND_SLACK_S)
        fail = (not blocked) and self._dwell_unblocked_s >= CFG.DWELL_MAX
        if self.dwell_elapsed >= CFG.DWELL_SUSPEND_S:
            suspend, fail = blocked, not blocked
        if suspend:
            self.suspended = True
        elif fail:
            self.failed = True
            self.fail_reason = "停滞（駅から発車しない）"
        else:
            return False
        self.dwell_log[-1]["dwell"] = self.dwell_elapsed
        return True

    def _enter_dwell(self):
        self.dwell_log.append({"station": self.arrival_station["name"], "arrive_t": self.t, "dwell": None, "forced": False,
                               "stop_error_m": (self.position - self.arrival_station["position"]) * 1000.0})
        self.is_dwelling = True
        self.dwell_elapsed = 0.0
        self.dwell_station_index = self.section + 1
        self._dwell_unblocked_s = 0.0
        self.dwell_sched_arrive = self.sched_arrival[self.section + 1]
        self.train.set_states(0.0, self.arrival_station["position"])
        self.section += 1
        self.departure_station = self.stations[self.section]
        self.arrival_station = self.stations[self.section + 1]
        self.train.TARGET_STATION = self.arrival_station["position"]
        self._refresh_forward_times()
        self._last_speed_limit = max(self.train.current_speed_limit, 1.0)

    def _leave_dwell(self):
        self.is_dwelling = False
        self.dwell_elapsed = 0.0
        self.section_start_t = self.t
        self.episode_start_t = self.t
        self._stall_check_t = self.t
        self._stall_check_pos = self.train.position
        self._stopped_free_since = None
        self._held_in_stop = False
        self._suspend_since = None
        self.pre_action = Actions.deceleration
        self.holding_time = 30.0
        self.prev_notch = None
        self.prev_notch_duration = 0.0

    def _update_notch_history(self, action_enum, dt):
        if self.pre_action == action_enum:
            self.holding_time += dt
        else:
            self.prev_notch = self.pre_action
            self.prev_notch_duration = self.holding_time
            self.holding_time = dt
        self.pre_action = action_enum

    # ------------------------------------------------------------ 終了条件
    @property
    def stop_window_before_km(self):
        return CFG.ROUGH_STOP_WINDOW_BEFORE_KM if self.stop_mode == "rough" else CFG.STOP_WINDOW_BEFORE_KM

    def _in_stop_window(self):
        p = self.arrival_station["position"]
        return (p - self.stop_window_before_km <= self.position <= p + CFG.STOP_WINDOW_AFTER_KM
                and self.speed <= CFG.STOP_SPEED_KMH)

    def _departure_blocked(self):
        if self.fowerd_train is None:
            return False
        clear = self.forward_clear_remaining_time
        if clear <= 0.0:
            return False
        pos, arr = self.position, self.arrival_station["position"]
        lim = rsm.max_limit_between(pos, arr)
        req = rsm.calculate_required_speed(0.0, pos, arr, max(self.remaining_time, 0.0), lim)
        reach = rsm.time_to_stop_limit(pos, arr, speed_limit=lim, v_cruise=req)
        return clear > reach

    def _check_failures(self):
        if self.t >= CFG.total_scheduled_time() + CFG.TIME_OVER_MARGIN_S:
            self.failed, self.fail_reason = True, "タイムオーバー"
            return True
        fp = self.fowerd_train_position
        if fp is not None and self.position >= fp - CFG.COLLISION_MARGIN_KM:
            self.failed, self.fail_reason = True, "先行列車への異常接近"
            return True
        if self.speed > 0.0 and self.position > self.arrival_station["position"] + CFG.STOP_WINDOW_AFTER_KM:
            self.failed, self.fail_reason = True, "オーバーラン"
            return True
        stopped_short = (self.speed <= CFG.STOP_SPEED_KMH and self.t - self.section_start_t > DEPART_GRACE_S
                         and self.position < self.arrival_station["position"] - self.stop_window_before_km)
        if self.held_by_signal and self.speed <= HELD_RESET_SPEED_KMH:
            self._held_in_stop = True
        elif self.speed > HELD_RESET_SPEED_KMH:
            self._held_in_stop = False
        at_departure = (self.position - self.departure_station["position"]) * 1000.0 <= DEPART_PLATFORM_M
        if stopped_short and at_departure and not self.held_by_signal:
            if self._departure_blocked():
                self._stopped_free_since = None
                self._stall_check_t = self.t
                self._stall_check_pos = self.position
                return False
            if self._stopped_free_since is None:
                self._stopped_free_since = self.t
            if self.t - self._stopped_free_since > STOP_SHORT_GRACE_S:
                self.failed, self.fail_reason = True, "停滞（発車した駅から走り出さない）"
                return True
            return False
        if stopped_short and not self.held_by_signal:
            if self._stopped_free_since is None:
                self._stopped_free_since = self.t
            grace = SIGNAL_CLEAR_GRACE_S if self._held_in_stop else STOP_SHORT_GRACE_S
            if self.t - self._stopped_free_since > grace:
                self.failed, self.fail_reason = True, "駅間停車（駅の手前で停止）"
                return True
        else:
            self._stopped_free_since = None
        if self.held_by_signal:
            self._stall_check_t = self.t
            self._stall_check_pos = self.position
            return False
        near = self.station_remaining_distance <= 0.4
        window = 10.0 if near else 30.0
        in_final = self.station_remaining_distance <= 0.02
        if self.t - self._stall_check_t >= window:
            progress = self.position - self._stall_check_pos
            hit = (progress < (0.005 if near else 0.025)) if not in_final else False
            self._stall_check_t = self.t
            self._stall_check_pos = self.position
            if hit:
                self.failed, self.fail_reason = True, "停滞（ちんたら運転）"
                return True
        return False

    # ------------------------------------------------------------ 報酬の評価
    def _evaluate(self, raw):
        self.current_mode = rf.decide_mode(raw)
        raw["mode"] = self.current_mode
        import rule_reward_tozai as rr
        value = max(0.0, min(1.0, float(rr.evaluate(raw))))
        self.last_llm_reward = value
        return value

    def _sync_backward(self, dt):
        if self.backward_train is None:
            return
        self.backward_train.step(dt, self.train.position,
                                 self.departure_station["position"] if self.is_dwelling else None,
                                 self.dwell_elapsed if self.is_dwelling else 0.0)

    # ------------------------------------------------------- 保存・復元（途中開始・3ノッチの組を作るとき）
    @staticmethod
    def _shared_objects(d):
        objs = [d.get("reward_predictor"), d.get("v_std_table"), d.get("headway_table"), d.get("_csv_cache"),
                d.get("stations"), d.get("sched_arrival"), d.get("sched_departure"), d.get("fowerd_train_controls")]
        for k in ("train", "fowerd_train"):
            t = d.get(k)
            if t is not None:
                objs += [t.track, t.vehicle]
        b = d.get("backward_train")
        if b is not None:
            objs += [b.train.track, b.train.vehicle]
        return [o for o in objs if o is not None]

    def snapshot(self):
        memo = {id(o): o for o in self._shared_objects(self.__dict__)}
        return copy.deepcopy(self.__dict__, memo)

    def restore(self, snap):
        memo = {id(o): o for o in self._shared_objects(snap)}
        state = copy.deepcopy(snap, memo)
        state["reward_predictor"] = self.reward_predictor
        state["long_dwell_obs"] = getattr(self, "long_dwell_obs", False)
        state["num_states"] = getattr(self, "num_states", self.NUM_STATES)
        self.__dict__.update(state)
        return self.normalized_state

    def _backward_time_to_ego(self):
        b = self.backward_train
        if b is None:
            return 600.0
        gap_km = (self.train.position - CFG.CBTC_HEAD_MARGIN_KM) - b.position
        if gap_km <= 0.0:
            return 0.0
        v = max(b.speed, 1.0) / 3.6
        return min(600.0, gap_km * 1000.0 / v + b.remaining_hold_s())

    def _backward_info(self):
        if self.backward_train is None:
            return "後続列車なし"
        return self.backward_train.info_text(self.train.position)

    # ------------------------------------------------- 生の状態辞書（正準）
    def _build_raw_state(self, action_enum):
        """`reward_features_tozai.RAW_COLS` と同じキーを持つ生の状態辞書を作る（山形と同じ列＋東西線の列）。"""
        pos = self.position
        v = self.speed
        arr = self.arrival_station["position"]
        dist_km = arr - pos
        limit = self.current_speed_limit
        atc_sig = self.atc_signal_speed
        cbtc_sig = self.cbtc_signal_speed
        signal = min(atc_sig, cbtc_sig)
        grade = rsm.grade_at(pos)
        lim_max = rsm.max_limit_between(pos, arr)

        rem_time = self.remaining_time
        clear_remaining = self.forward_clear_remaining_time
        if self.is_dwelling:
            req = rsm.calculate_required_speed(0.0, pos, arr, max(rem_time, 0.0), lim_max)
            target_ns = rsm.calculate_no_stop_target_speed(0.0, pos, arr, max(rem_time, 0.0), clear_remaining, lim_max)
            req_stop = 0.0
            coast_ok, coast_v = 1.0, 0.0
            reach = rsm.time_to_stop_limit(pos, arr, speed_limit=lim_max, v_cruise=req)
            sfs = rsm.signal_free_speed(pos, 0.0, arr, clear_remaining, lim_max)
            st_k = self.dwell_station_index
        else:
            req = rsm.calculate_required_speed(v, pos, arr, rem_time, lim_max)
            target_ns = rsm.calculate_no_stop_target_speed(v, pos, arr, rem_time, clear_remaining, lim_max)
            req_stop = rsm.station_stop_distance_m(v, arr)
            ok, coast_v = rsm.coast_probe(pos, v, arr)
            coast_ok = 1.0 if ok else 0.0
            reach = 0.0
            sfs = rsm.signal_free_speed(pos, v, arr, clear_remaining, lim_max)
            st_k = self.section + 1
        v_std = self.v_std_table.v_std(self.section, pos)
        std_notch = "" if self.is_dwelling else NOTCH_JA[self.v_std_table.notch(self.section, pos)]

        fp = self.fowerd_train_position
        dist_stop_limit = dist_km * 1000.0 if fp is None else (fp - CFG.CBTC_HEAD_MARGIN_KM - pos) * 1000.0

        b = self.backward_train
        if b is None:
            b_delay = b_dwell = b_departed = 0.0
            b_reach = 600.0
        else:
            b_delay = self.backward_delay or 0.0
            b_dwell = b.dwell_elapsed if b.dwelling else 0.0
            b_departed = 1.0 if b.departed else 0.0
            b_reach = self._backward_time_to_ego()
        hf, hb = hwt.headways(self)
        h_std = self.headway_table.standard(self.section, pos)
        h_dev = (hf - hb) - h_std if b is not None else 0.0
        dwell_std = CFG.std_dwell(st_k)

        raw = {
            "run_id": "", "time": self.t, "section": self.section, "position": pos,
            "phase": self._phase_str(), "current_notch": self._notch_str(action_enum), "holding_time": self.holding_time,
            "prev_notch": self._prev_notch_str(), "prev_notch_duration": self.prev_notch_duration,
            "current_speed": v, "speed_limit": limit, "signal_speed": signal,
            "required_speed": req, "target_speed_no_stop": target_ns, "signal_free_speed": sfs,
            "v_std": v_std, "v_std_deviation": v - v_std,
            "dist_to_next_station": dist_km * 1000.0, "time_to_next_station": max(0.0, rem_time),
            "req_stop_dist": req_stop, "delta_stop": dist_km * 1000.0 - req_stop,
            "dist_to_stop_limit": dist_stop_limit, "delta_stop_eff": min(dist_km * 1000.0, dist_stop_limit) - req_stop,
            "current_gradient": grade, "coast_accel": rsm.coast_accel(pos, v), "power_accel": rsm.power_accel(pos, v),
            "next_limit_info": self._next_limit_info(), "next_gradient_info": self._next_gradient_info(),
            "coast_reachable": coast_ok, "coast_arrival_speed": coast_v,
            "delay": max(0.0, -rem_time), "total_delay": self.total_delay,
            "stations_remaining": self.n_sections - self.section,
            "total_remaining_distance": (self.stations[-1]["position"] - pos) * 1000.0,
            "total_remaining_time": CFG.total_scheduled_time() - self.t,
            "is_dwelling": 1.0 if self.is_dwelling else 0.0,
            "dwell_elapsed": self.dwell_elapsed if self.is_dwelling else 0.0,
            "dwell_min": CFG.dwell_min(st_k), "dwell_max": CFG.DWELL_MAX,
            "dwell_over_std": max(0.0, self.dwell_elapsed - dwell_std) if self.is_dwelling else 0.0,
            "time_to_stop_limit": reach,
            "sched_dep_remaining": ((self.sched_departure[self.dwell_station_index] - self.t)
                                    if (self.is_dwelling and self.dwell_station_index is not None
                                        and self.sched_departure[self.dwell_station_index] is not None) else 0.0),
            "forward_info": self._forward_info(), "forward_train_delay": self.forward_train_delay,
            "standard_headway": self.headway if self.headway is not None else 0.0,
            "forward_clear_remaining_time": clear_remaining, "forward_observed_delay": self.forward_observed_delay,
            "forward_dwell_elapsed": self.forward_dwell_elapsed, "forward_departed_next": self.forward_departed_next,
            "backward_info": self._backward_info(), "backward_train_delay": b_delay, "backward_dwell_elapsed": b_dwell,
            "backward_departed": b_departed, "backward_time_to_ego": b_reach,
            "headway_forward": hf, "headway_backward": hb, "headway_std_imbalance": h_std, "headway_deviation": h_dev,
            "dispatch_info": self.dispatch_info, "dispatch_type": self.dispatch_type,
            "dispatch_station_ahead": self.dispatch_station_ahead, "dispatch_elapsed": self.dispatch_elapsed,
            "dispatch_expected_dwell": self.dispatch_expected_dwell,
            "episode_result": "", "fail_avoidable": "",
            # --- 東西線で足した列 ---
            "atc_signal_speed": atc_sig, "cbtc_signal_speed": cbtc_sig, "dwell_std": dwell_std, "std_notch": std_notch,
            "mode": "", "reward": "", "reason": "",
        }
        self.last_raw_state = raw
        return raw

    def _mark_failure(self, raw):
        raw["episode_result"] = CFG.FAIL_PREFIX + str(self.fail_reason)
        return self._evaluate(raw)

    # ------------------------------------------------------- 文字列ヘルパー（山形と同じ文言。特徴量の解析がこの書式に依存する）
    def _phase_str(self):
        if self.is_dwelling:
            return "駅停車中（発車判断）"
        if self.station_remaining_distance * 1000.0 <= 10.0 and self.speed <= 0.5:
            return "駅停車完了（速度0km/h）"
        if self.t - self.section_start_t <= 20.0:
            return "駅出発直後の加速フェーズ（20秒以内）"
        if self.station_remaining_distance <= 0.4:
            return "次駅への減速フェーズ（駅手前400m以内）"
        secs = self.train.front_sections
        if len(secs) > 1 and secs[1]["speed_limit"] < secs[0]["speed_limit"] and secs[0]["distance"] <= 0.5:
            return "制限速度区間に接近中（500m以内に制限区間在り）"
        return "巡航フェーズ（駅間走行中）"

    def _notch_str(self, action_enum):
        if action_enum == Actions.acceleration:
            return "力行（加速）中"
        if action_enum == Actions.deceleration:
            return "ブレーキ（減速）中"
        return "惰行中"

    def _prev_notch_str(self):
        a = self.prev_notch
        if a is None:
            return "なし（または停止）"
        if a == Actions.acceleration:
            return "力行（加速）"
        if a == Actions.deceleration:
            return "ブレーキ（減速）"
        return "惰行"

    def _next_limit_info(self):
        secs = self.train.front_sections
        if len(secs) > 1 and secs[0]["distance"] <= 0.5:
            return f"{int(secs[0]['distance'] * 1000)}m先に制限速度{int(secs[1]['speed_limit'])}km/h"
        return "この先制限速度なし"

    def _next_gradient_info(self):
        grades = self.train.front_grades
        if len(grades) > 1 and grades[0]["distance"] <= 0.5:
            cur, nxt = grades[0]["grade"], grades[1]["grade"]
            d = int(grades[0]["distance"] * 1000)
            if nxt != 0:
                return f"{d}m先に{'上り' if nxt > 0 else '下り'}勾配{abs(nxt):g}‰あり"
            if cur != 0:
                return f"{d}m先で{'上り' if cur > 0 else '下り'}勾配{abs(cur):g}‰が終わり平坦になる"
        return "この先目立った勾配なし"

    def _forward_info(self):
        if self.fowerd_train is None:
            return "先行列車なし"
        d = self.fowerd_train_remaining_distance * 1000.0
        v = self.fowerd_train.speed
        if v < 0.5:
            return f"前方 {d:.1f}m 先に停車中"
        return f"前方 {d:.1f}m 先を {v:.1f}km/h で走行中"

    # ------------------------------------------------------------ プロパティ
    @property
    def speed(self):
        return self.train.speed

    @property
    def position(self):
        return self.train.position

    @property
    def time_step(self):
        if self.is_dwelling:
            return CFG.DWELL_TIME_STEP
        if self.speed < CFG.SIGNAL_HOLD_SPEED and self.held_by_signal:
            return CFG.DWELL_TIME_STEP
        if self.stop_mode == "rough":
            return self.__time_step
        remain = self.arrival_station["position"] - self.position
        if remain > CFG.STATION_APPROACH_KM:
            return self.__time_step
        if remain > CFG.FINAL_APPROACH_KM:
            return self.__time_step * CFG.APPROACH_STEP_RATIO
        return self.__time_step * CFG.FINAL_STEP_RATIO

    @property
    def station_remaining_distance(self):
        return self.arrival_station["position"] - self.position

    @property
    def remaining_time(self):
        return self.sched_arrival[self.section + 1] - self.t

    @property
    def total_delay(self):
        if self.is_dwelling:
            std = self.dwell_sched_arrive + min(self.dwell_elapsed, CFG.std_dwell(self.dwell_station_index))
        else:
            std = self.sched_departure[self.section] + self.v_std_table.t_std(self.section, self.position)
        return max(0.0, self.t - std)

    @property
    def current_speed_limit(self):
        lim = self.train.current_speed_limit
        if lim <= 0.0:
            return self._last_speed_limit
        self._last_speed_limit = lim
        return lim

    @property
    def atc_signal_speed(self):
        """ATC の先読みの線[km/h]（現示が下がる手前は新しい現示まで常用制動で落とせる速さ）"""
        return rsm.atc_pattern_speed(self.position)

    @property
    def cbtc_signal_speed(self):
        """CBTC の指示速度[km/h]（停止限界＝先行の先頭から250m手前。先行がいなければ ATC 現示）"""
        return rsm.cbtc_signal_speed(self.position, self.fowerd_train_position, self.current_speed_limit)

    @property
    def fowerd_train_position(self):
        return None if self.fowerd_train is None else self.fowerd_train.position

    @property
    def fowerd_train_remaining_distance(self):
        if self.fowerd_train_position is None:
            return self.station_remaining_distance
        return self.fowerd_train_position - self.position

    @property
    def held_by_signal(self):
        """CBTC（先行列車）に抑えられて止まっている（＝正しい信号待ち）か。ATC の現示では止まらないので CBTC だけを見る。"""
        if self.fowerd_train_position is None:
            return False
        if self.fowerd_train_remaining_distance <= CFG.CBTC_HEAD_MARGIN_KM + 0.05:
            return True
        return self.cbtc_signal_speed <= 1.0

    def _assumed_forward_dwell(self):
        k = self.section + 1
        base = CFG.std_dwell(k)
        assumed = base + DELAYED_DWELL_EXTRA_S if self.forward_train_delay >= DELAY_DWELL_THRESHOLD_S else base
        if self.dispatch_active and self.dispatch_station_index == k:
            assumed = max(assumed, self.dispatch_expected_dwell)
        return base, assumed

    @property
    def forward_clear_remaining_time(self):
        """先行が自列車の次駅を発車するまでの残り秒数の見込み（山形の A案と同じ。標準停車は次駅の stay_a_time）。"""
        if self.fowerd_train is None or self.forward_arrive_time is None:
            return 0.0
        tau = self._forward_csv_time
        if self.forward_depart_time is not None and tau >= self.forward_depart_time:
            return 0.0
        base, assumed = self._assumed_forward_dwell()
        elapsed = tau - self.forward_arrive_time
        if elapsed >= base:
            over = elapsed - assumed
            assumed = max(assumed, elapsed + CFG.expected_remaining_overstay(max(over, 0.0)))
        return max(0.0, self.forward_arrive_time + assumed - tau)

    @property
    def forward_observed_delay(self):
        if self.fowerd_train is None or self.forward_arrive_time is None:
            return 0.0
        tau = self._forward_csv_time
        if (self.forward_depart_time is not None and tau >= self.forward_depart_time) or tau < self.forward_arrive_time:
            return 0.0
        return max(0.0, tau - (self.forward_arrive_time + CFG.std_dwell(self.section + 1)))

    @property
    def forward_dwell_elapsed(self):
        if self.fowerd_train is None or self.forward_arrive_time is None:
            return 0.0
        tau = self._forward_csv_time
        if self.forward_depart_time is not None and tau >= self.forward_depart_time:
            return 0.0
        return max(0.0, tau - self.forward_arrive_time)

    @property
    def forward_departed_next(self):
        if self.fowerd_train is None or self.forward_depart_time is None:
            return ""
        return "発車済み" if self._forward_csv_time >= self.forward_depart_time else "未発車"

    @property
    def forward_since_departed_next(self):
        if self.fowerd_train is None or self.forward_depart_time is None:
            return 0.0
        return max(0.0, self._forward_csv_time - self.forward_depart_time)

    # ------------------------------------------------------------ 行動の制約
    @property
    def forbidden_action(self):
        """[惰行, 力行, 制動] の禁止フラグ（制動は常に許す。3つ同時には禁止しない）。"""
        coasting = acceleration = deceleration = False
        if self.is_dwelling:
            coasting = True
            if self.dwell_elapsed + CFG.DWELL_TIME_STEP < CFG.dwell_min(self.dwell_station_index):
                acceleration = True
            return np.array([coasting, acceleration, deceleration])
        if self.speed > self.current_speed_limit:
            acceleration = True
        fp = self.fowerd_train_position
        if fp is not None and self.position > fp:
            acceleration = coasting = True
        for no_power, no_coast in (self._cbtc_forbid(), self._station_forbid(), self._atc_forbid()):
            acceleration = acceleration or no_power
            coasting = coasting or no_coast
        return np.array([coasting, acceleration, deceleration])

    def _one_step(self, acc, dt):
        v, x = self.speed, self.position
        v2 = max(0.0, v + acc * dt)
        return v2, x + ((v + v2) / 2.0 / 3600.0) * dt

    def _station_forbid(self):
        p = self.arrival_station["position"]
        limit = p + CFG.STOP_WINDOW_AFTER_KM
        if self.position >= limit:
            return True, True
        dt = self.time_step
        out = []
        for acc in (rsm.power_accel(self.position, self.speed), rsm.coast_accel(self.position, self.speed)):
            v2, x2 = self._one_step(acc, dt)
            out.append((limit - x2) - rsm.station_stop_distance_m(v2, p) / 1000.0 <= CFG.STATION_GUARD_KM)
        return out[0], out[1]

    def _cbtc_forbid(self):
        fp = self.fowerd_train_position
        if fp is None:
            return False, False
        limit = fp - CFG.CBTC_HEAD_MARGIN_KM
        dt = self.time_step
        out = []
        for acc in (rsm.power_accel(self.position, self.speed), rsm.coast_accel(self.position, self.speed)):
            v2, x2 = self._one_step(acc, dt)
            out.append((limit - x2) - rsm.moving_stop_distance_m(v2, x2) / 1000.0 <= CFG.CBTC_GUARD_KM)
        return out[0], out[1]

    def _atc_forbid(self):
        """ATC 現示を超えないための行動制限（1歩先読み）。1歩進めた先で ATC の先読みの線を超える力行・惰行を禁止する
        （先読みの線は、現示が下がる地点の手前では新しい現示まで常用制動で落とせる速さなので、線の下にいれば制動で必ず間に合う）。"""
        dt = self.time_step
        out = []
        for acc in (rsm.power_accel(self.position, self.speed), rsm.coast_accel(self.position, self.speed)):
            v2, x2 = self._one_step(acc, dt)
            out.append(v2 > rsm.atc_pattern_speed(x2) + CFG.ATC_GUARD_KMH)
        return out[0], out[1]

    # ------------------------------------------------------------ 観測ベクトル（山形と同じ59次元＋長い停車の4次元）
    @property
    def normalized_state(self):
        raw = getattr(self, "last_raw_state", None)
        if raw is None or abs(raw["time"] - self.t) > 1e-9:
            raw = self._build_raw_state(self.pre_action)
        v = self.speed
        dist = self.station_remaining_distance
        pre_c = 1.0 if self.pre_action == Actions.coasting else 0.0
        pre_a = 1.0 if self.pre_action == Actions.acceleration else 0.0
        pre_d = 1.0 if self.pre_action == Actions.deceleration else 0.0
        req_stop_km = raw["req_stop_dist"] / 1000.0
        margin_stop = dist - req_stop_km
        f_speed = self.fowerd_train.speed if self.fowerd_train is not None else 80.0
        phase = raw["phase"]
        grade = raw["current_gradient"]
        ng = self.train.front_grades
        next_grade_dist = ng[0]["distance"] if len(ng) > 1 and ng[0]["distance"] <= 0.5 else None
        next_grade_val = ng[1]["grade"] if len(ng) > 1 and ng[0]["distance"] <= 0.5 else None
        nl = self.train.front_sections
        next_limit_dist = nl[0]["distance"] if len(nl) > 1 and nl[0]["distance"] <= 0.5 else None
        next_limit_val = nl[1]["speed_limit"] if len(nl) > 1 and nl[0]["distance"] <= 0.5 else None
        mode_oh = [0.0] * CFG.MODE_DIM
        mode_oh[CFG.MODE_INDEX.get(self.current_mode, 0)] = 1.0
        dispatch_oh = [0.0] * CFG.DISPATCH_DIM
        dispatch_oh[CFG.DISPATCH_INDEX.get(raw["dispatch_type"], 0)] = 1.0
        obs = np.array([
            v / 80.0, (max(dist, -0.5) + 0.5) / 3.0, (max(min(dist, 0.2), -0.05) + 0.05) * 4.0,
            np.clip(self.remaining_time / 200.0, -1.0, 1.5), min(self.holding_time, 30.0) / 30.0, pre_c, pre_a, pre_d,
            self.current_speed_limit / 80.0, raw["signal_speed"] / 80.0, raw["required_speed"] / 80.0,
            raw["target_speed_no_stop"] / 80.0, raw["v_std"] / 80.0, np.clip(raw["v_std_deviation"] / 20.0, -1.0, 1.0),
            min(req_stop_km, 1.0), np.clip(margin_stop, -0.5, 1.5) / 1.5,
            1.0 if phase == "駅停車中（発車判断）" else 0.0, 1.0 if phase == "駅出発直後の加速フェーズ（20秒以内）" else 0.0,
            1.0 if phase == "巡航フェーズ（駅間走行中）" else 0.0, 1.0 if phase == "制限速度区間に接近中（500m以内に制限区間在り）" else 0.0,
            1.0 if phase == "次駅への減速フェーズ（駅手前400m以内）" else 0.0, 1.0 if phase == "駅停車完了（速度0km/h）" else 0.0,
            np.clip(grade / 20.0, -1.0, 1.0), (next_grade_dist / 0.5) if next_grade_dist is not None else 1.0,
            np.clip((next_grade_val if next_grade_val is not None else grade) / 20.0, -1.0, 1.0),
            (next_limit_dist / 0.5) if next_limit_dist is not None else 1.0,
            (next_limit_val if next_limit_val is not None else self.current_speed_limit) / 80.0, raw["coast_reachable"],
            (max(self.fowerd_train_remaining_distance, -0.5) + 0.5) / 3.0, f_speed / 80.0,
            min(raw["forward_clear_remaining_time"], 300.0) / 300.0, min(raw["forward_dwell_elapsed"], 300.0) / 300.0,
            1.0 if raw["forward_departed_next"] == "発車済み" else 0.0,
            1.0 if self.is_dwelling else 0.0, min(self.dwell_elapsed, CFG.DWELL_MAX) / CFG.DWELL_MAX,
            min(max(raw["dwell_over_std"], 0.0), 120.0) / 120.0,
            1.0 if (self.is_dwelling and self.dwell_elapsed >= CFG.dwell_min(self.dwell_station_index)) else 0.0,
            np.clip(raw["forward_clear_remaining_time"] - raw["time_to_stop_limit"], -200.0, 200.0) / 200.0,
            min(self.n_sections - self.section, 2) / 2.0, np.clip(raw["total_remaining_time"] / 400.0, -1.0, 1.5),
            min(self.prev_notch_duration, 30.0) / 30.0, mode_oh[CFG.MODE_INDEX["hold_at_station"]],
            *dispatch_oh, 1.0 if raw["dispatch_station_ahead"] == 1.0 else 0.0, 1.0 if raw["dispatch_station_ahead"] >= 2.0 else 0.0,
            (raw["signal_free_speed"] / 80.0) if raw["signal_free_speed"] is not None else 0.0,
            1.0 if raw["signal_free_speed"] is not None else 0.0, np.clip(raw["delta_stop_eff"] / 1000.0, -0.5, 1.5) / 1.5,
            1.0 if "後続列車なし" not in str(raw["backward_info"]) else 0.0, np.clip(raw["headway_deviation"] / 300.0, -1.0, 1.0),
            min(raw["headway_backward"], 600.0) / 600.0, min(raw["backward_time_to_ego"], 600.0) / 600.0,
            min(raw["backward_train_delay"], 360.0) / 360.0, np.clip(raw["sched_dep_remaining"] / 60.0, -1.0, 1.0),
        ], dtype=np.float32)
        if not getattr(self, "long_dwell_obs", False):
            return obs
        return np.concatenate([obs, np.array([
            min(self.dwell_elapsed, CFG.DWELL_SUSPEND_S) / CFG.DWELL_SUSPEND_S,
            min(raw["forward_dwell_elapsed"], 600.0) / 600.0,
            min(max(raw["forward_clear_remaining_time"], 0.0), 600.0) / 600.0,
            min(self.forward_since_departed_next, 120.0) / 120.0], dtype=np.float32)]).astype(np.float32)

    def read_csv(self, path):
        if path in self._csv_cache:
            return self._csv_cache[path]
        with codecs.open(path, "r", "utf-8", "ignore") as f:
            csv = pd.read_csv(f)
        self._csv_cache[path] = csv
        return csv

    @property
    def latest_rewards_info(self):
        return [self.last_llm_reward]
