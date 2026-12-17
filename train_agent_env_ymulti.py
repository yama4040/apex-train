# -*- coding: utf-8 -*-
"""
複数列車の協調運転（マルチエージェント化）の、**1列車ぶんの環境**（2026-11-16・利用者の依頼・`docs_マルチエージェント_設計.md` §4）。

本体の環境 `environment_ymulti.EnvironmentYMulti` のサブクラス。本体のファイルは変えず、読むだけで使う。
変えるのは次の4つだけで、運動・観測（63次元）・報酬（報酬NN）・失敗の判定・モードの判定は本体のまま。

  1. **1歩を3つに分ける**（`begin_step` → `advance` → `finish_step`）。シミュレータ（`multi_train_sim_ymulti`）が
     全列車の「時刻 T の観測で決める → 自分だけ1秒動かす → 時刻 T+1 の前後の列車で状態・報酬を作る」を同時に回すため
     （ヤコビ型の同時更新。設計図 §4.2）。中身は本体の `_step_running`・`_step_dwell` と同じ順番の写し。
  2. **前後の列車をシミュレータが動かす**（`sim_driven=True` で `_sync_forward`・`_sync_backward` は何もしない）。
  3. **前後の列車の見え方を「生きた列車」に差し替える**（`live=True`）。先行は `fwd_link`、後続は `bwd_link`
     （シミュレータの列車を読む窓口）から、その時刻に見える量だけを読む（設計図 §4.3）:
       - 先行が次駅に着く前の到着時刻 → 推定（`est_method`: "tstd"＝標準運転曲線の残り時分／"speed"＝今の速度を保つ／
         "plan"＝今の速度で走って駅に止まる積分〔stop_forecast_ymulti.forward_plan と同じ考え方〕）。着いてからは実際の時刻
       - 先行の遅れ → 先行が、自列車の今の駅間の出発駅を発車したときの遅れ（本体の「前駅出発遅延」）／
         出発間隔（standard_headway）→ 自列車のダイヤの発車 − 先行が羽前成田を出た時刻
       - 後続の発車までの残り → max(標準停車30秒＋指令で待つ分−経過, ダイヤの発車時刻−今)（停車予定の秒は使わない）
       - 後続の遅れ → 後続が最後に発車した駅での遅れ
     `live=False`（特権あり）なら本体と同じ（走行表の先行・後続モデルの値）。一致テスト（設計図 §4.7）に使う。
  4. **駅ごとの最低停車時間**（`dwell_min_by_station`。外乱の「発車できない時間」。設計図 §4.4）。発車の禁止・生の状態の
     dwell_min・観測の「最低停車を満たしたか」（36番目）をこの値にする。報酬は「最低停車時間の前は待機・発車とも0.5」の規則が当たる。

失敗のあとは ATO に運転を任せて走らせ続ける（`takeover=True`。失敗の判定と長い停車の打ち切りをしない。設計図 §4.5）。

実行: このファイルは部品なので単体では動かさない（一致テストは `uv run python eval_ma_ymulti.py --check-consistency`）。
"""
import numpy as np

import config_ymulti as CFG
import required_speed_ymulti as rsm
from environment_ymulti import EnvironmentYMulti
from actions import Actions

DWELL_FLAG_INDEX = 36          # 観測の「最低停車を満たしたか」の位置（0始まり）
EST_METHODS = ("tstd", "speed", "plan")
EST_CRAWL_KMH = 15.0           # "speed"・"plan" で、これより遅い先行もこの速度で駅へ向かうとみる（stop_forecast_ymulti.FWD_CRAWL_KMH と同じ）
_C, _P, _B = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)


class TrainAgentEnv(EnvironmentYMulti):
    """複数列車のシミュレータの中の1列車の環境（本体の環境のサブクラス）。"""

    def __init__(self, time_step=1.0, reward_predictor=None, stop_mode="rough", long_dwell_obs=True,
                 est_method="tstd"):
        # 報酬NN は外から渡す（全列車で1つを共有する。TensorFlow のモデルを列車ごとに読まない）
        super().__init__(time_step, load_reward_predictor=False, reward_mode="rule", stop_mode=stop_mode,
                         long_dwell_obs=long_dwell_obs)
        if reward_predictor is not None:
            self.reward_predictor = reward_predictor
            self.reward_mode = "nn"
        if est_method not in EST_METHODS:
            raise ValueError(f"est_method は {EST_METHODS} のどれか: {est_method!r}")
        self.est_method = est_method
        self.sim_driven = False
        self.live = False
        self.fwd_link = None
        self.bwd_link = None
        self.clock_offset = 0.0          # 通算時刻（シミュレータの時計）＝ この環境の時刻 t ＋ clock_offset
        self.dwell_min_by_station = {}   # {STATION_INDICES 上の位置: 最低停車時間[秒]}
        self.takeover = False
        self._pend = None
        self._fwd_cache = None
        self.hw_std = None               # 【2026-11-26】(マルチの間隔の標準表, 予定の間隔[秒]) か None（本体の表のまま）

    # ------------------------------------------------------------ 設定
    def configure(self, sim_driven=True, live=False, fwd_link=None, bwd_link=None, clock_offset=0.0,
                  dwell_min_by_station=None, hw_std=None):
        self.sim_driven = bool(sim_driven)
        self.live = bool(live)
        self.fwd_link, self.bwd_link = fwd_link, bwd_link
        self.clock_offset = float(clock_offset)
        self.dwell_min_by_station = dict(dwell_min_by_station or {})
        self.takeover = False
        self._pend = None
        self._fwd_cache = None
        self.hw_std = hw_std

    def reset_live(self, arrive_T, D, fwd_link, bwd_link, dwell_min_by_station=None, dispatch=None,
                   dispatch_T=None, hw_std=None):
        """生きた列車として、羽前成田に着いた瞬間（通算時刻 arrive_T）から始める。D は自分のダイヤの羽前成田の発車時刻（通算）。

        今の単独版の start_dwell と同じ形（走り出しの判断はいつも停車用の網）。遅れは「着いた時刻 − ダイヤの到着」。
        hw_std は (ma_headway_table_ymulti.MAHeadwayTable, 予定の間隔[秒]) か None（2026-11-26。最初の生の状態から補正するので reset の前に置く）。
        """
        self.configure(True, True, fwd_link, bwd_link, D, dwell_min_by_station, hw_std=hw_std)
        super().reset(delay=float(arrive_T) - float(D) + CFG.std_dwell(0), start_dwell=True, dispatch=dispatch)
        self.t = float(arrive_T) - float(D)     # 丸めの差をなくす（通算時刻 − D）
        self.section_start_t = self.episode_start_t = self.t
        self.dwell_log[-1]["arrive_t"] = self.t
        self.dwell_sched_arrive = self.sched_departure[0] - CFG.std_dwell(0)
        if dispatch is not None and dispatch_T is not None:
            self.dispatch_time = float(dispatch_T) - self.clock_offset
        self.fowerd_train = None if fwd_link is None else fwd_link.proxy
        self.backward_train = None if bwd_link is None else bwd_link.proxy
        self.last_raw_state = None
        self._fwd_cache = None
        return self.normalized_state

    def deliver_dispatch(self, dispatch, T):
        """指令を受け取る（通算時刻 T に配られた）。"""
        self.dispatch = dict(dispatch)
        self.dispatch_time = float(T) - self.clock_offset

    @property
    def view_time(self):
        """前後の列車を見る通算時刻（＝今のこの列車の時刻）。"""
        return self.t + self.clock_offset

    @property
    def dwell_min_now(self):
        if self.is_dwelling and self.dwell_station_index is not None:
            # 【2026-12-04】既定は駅ごとの最低停車（山形はどの駅も DWELL_MIN・東西線は時刻表の停車）
            return float(self.dwell_min_by_station.get(self.dwell_station_index, CFG.dwell_min(self.dwell_station_index)))
        return CFG.DWELL_MIN

    # ------------------------------------------------------------ 前後の列車を動かすのはシミュレータ
    def _sync_forward(self, dt):
        if self.sim_driven:
            return
        super()._sync_forward(dt)

    def _sync_backward(self, dt):
        if self.sim_driven:
            return
        super()._sync_backward(dt)

    def _resolve_dispatch_time(self):
        if self.live:
            return          # 指令はシミュレータが、当該の列車が1つ手前の駅を発車したときに配る
        super()._resolve_dispatch_time()

    def _validate_initial_gap(self):
        if self.live:
            return
        super()._validate_initial_gap()

    def _refresh_forward_times(self):
        if self.live:
            self._fwd_cache = None
            return
        super()._refresh_forward_times()

    @staticmethod
    def _shared_objects(d):
        objs = EnvironmentYMulti._shared_objects(d)
        for k in ("fwd_link", "bwd_link"):
            if d.get(k) is not None:
                objs.append(d[k])
        if d.get("live"):
            for k in ("fowerd_train", "backward_train"):
                if d.get(k) is not None:
                    objs.append(d[k])
        return objs

    # ------------------------------------------------------------ 先行の時刻（生きた列車）
    @property
    def forward_arrive_time(self):
        if not self.live:
            return self.__dict__.get("_fat")
        return self._live_fwd()[0]

    @forward_arrive_time.setter
    def forward_arrive_time(self, v):
        self.__dict__["_fat"] = v

    @property
    def forward_depart_time(self):
        if not self.live:
            return self.__dict__.get("_fdt")
        return self._live_fwd()[1]

    @forward_depart_time.setter
    def forward_depart_time(self, v):
        self.__dict__["_fdt"] = v

    def _live_fwd(self):
        """(先行が次駅に着く時刻, 発車した時刻, 着いたか)。時刻はこの環境の時計。着く前は推定（今より前にはしない）。"""
        if self.fowerd_train is None or self.fwd_link is None:
            return None, None, False
        Tq = self.view_time
        P = self.arrival_station["position"]
        key = (round(Tq, 6), round(P, 6))
        c = self._fwd_cache
        if c is not None and c[0] == key:
            return c[1]
        arr, dep = self.fwd_link.arr_dep(P, Tq)
        if arr is None:
            est = self.estimate_forward_arrival(Tq, P)
            out = (None if est is None else max(est, Tq) - self.clock_offset, None, False)
        else:
            out = (arr - self.clock_offset, None if dep is None else dep - self.clock_offset, True)
        self._fwd_cache = (key, out)
        return out

    def estimate_forward_arrival(self, Tq, P, method=None):
        """先行が次駅 P に着く通算時刻の推定（まだ着いていないとき）。method は EST_METHODS。"""
        st = self.fwd_link.state(Tq)
        if st is None:
            return None
        xf, vf = st["x"], st["v"]
        if xf >= P - 1e-6:
            return Tq
        method = method or self.est_method
        if method == "tstd":
            ts = self.v_std_table
            rem = ts.t_std(self.section, P) - ts.t_std(self.section, xf)
            return Tq + max(0.0, rem)
        if method == "speed":
            return Tq + (P - xf) * 3600.0 / max(vf, EST_CRAWL_KMH)
        # "plan": 今の速度（遅すぎれば15km/h）を保って走り、駅の制動曲線に乗ったら制動して止まる（1秒刻みの積分）
        bc = rsm.get_brake_curve(P)
        vc = max(vf, EST_CRAWL_KMH)
        x, v, t = xf, vf, 0.0
        while x < P - 0.0005 and t < 900.0:
            if v >= bc.speed_at(x) - 0.3:
                a = rsm.brake_accel(x, v)
            elif v < vc - 1.0:
                a = rsm.power_accel(x, v)
            else:
                a = rsm.coast_accel(x, v)
            v2 = max(0.0, v + a)
            x = min(P, x + (v + v2) / 2.0 / 3600.0)
            v = v2 if (v2 > 0.05 or x >= P - 0.0005) else 3.0
            t += 1.0
        return Tq + t

    @property
    def _forward_csv_time(self):
        if self.live:
            return self.t
        return self.t + (self.headway if self.headway is not None else 0.0)

    def _forward_sched_dep_csv(self, k):
        """【2026-12-04 東西線】生きた先行の駅 k（STATION_INDICES 上の位置）のダイヤの発車時刻（この環境の時計）。本体は走行表と出発間隔から
        「自列車の1本前のダイヤ」として求めるが、マルチでは先行の列車のダイヤ（sched_dep）をそのまま使う。先行の停車の基準
        （標準停車とダイヤ待ちの長い方・_forward_base_dwell）と、先行がダイヤどおりに発車するまでの残りに使う。山形は使わない（None）"""
        if not self.live:
            return super()._forward_sched_dep_csv(k)
        if CFG.LINE != "tozai" or self.fwd_link is None or k is None or not (0 < int(k) < len(self.stations)):
            return None
        u = self.fwd_link.unit
        try:
            return float(u.sched_dep(int(k) + 1)) - self.clock_offset
        except (KeyError, TypeError):
            return None

    @property
    def forward_clear_remaining_time(self):
        if not self.live:
            return super().forward_clear_remaining_time
        arr, dep, _arrived = self._live_fwd()
        if self.fowerd_train is None or arr is None:
            return 0.0
        tau = self.t
        if dep is not None and tau >= dep:
            return 0.0
        if CFG.LINE == "tozai":
            # 【2026-12-04 東西線】本体と同じく、次駅の停車の基準は標準停車とダイヤ待ちの長い方（遅れていれば＋15秒）
            base = self._forward_base_dwell(self.section + 1)
            assumed = base + _EY.DELAYED_DWELL_EXTRA_S if self.forward_train_delay >= EY_DELAY_THRESHOLD else base
        else:
            base = CFG.STD_DWELL
            assumed = (EY_ASSUMED_DELAYED if self.forward_train_delay >= EY_DELAY_THRESHOLD else CFG.STD_DWELL)
        if self.dispatch_active and self.dispatch_station_index == self.section + 1:
            assumed = max(assumed, self.dispatch_expected_dwell)
        elapsed = tau - arr
        if elapsed >= base:
            over = elapsed - assumed
            assumed = max(assumed, elapsed + CFG.expected_remaining_overstay(max(over, 0.0)))
        return max(0.0, arr + assumed - tau)

    @property
    def forward_observed_delay(self):
        if not self.live:
            return super().forward_observed_delay
        arr, dep, arrived = self._live_fwd()
        if self.fowerd_train is None or not arrived:
            return 0.0
        tau = self.t
        if dep is not None and tau >= dep:
            return 0.0
        if tau < arr:
            return 0.0
        base = self._forward_base_dwell(self.section + 1) if CFG.LINE == "tozai" else CFG.STD_DWELL
        return max(0.0, tau - (arr + base))

    @property
    def forward_dwell_elapsed(self):
        if not self.live:
            return super().forward_dwell_elapsed
        arr, dep, arrived = self._live_fwd()
        if self.fowerd_train is None or not arrived:
            return 0.0
        tau = self.t
        if dep is not None and tau >= dep:
            return 0.0
        return max(0.0, tau - arr)

    @property
    def forward_departed_next(self):
        if not self.live:
            return super().forward_departed_next
        if self.fowerd_train is None:
            return ""
        _arr, dep, _a = self._live_fwd()
        return "発車済み" if (dep is not None and self.t >= dep) else "未発車"

    @property
    def forward_since_departed_next(self):
        if not self.live:
            return super().forward_since_departed_next
        if self.fowerd_train is None:
            return 0.0
        _arr, dep, _a = self._live_fwd()
        return 0.0 if dep is None else max(0.0, self.t - dep)

    # ------------------------------------------------------------ 先行・後続の遅れと出発間隔（生きた列車）
    @property
    def forward_train_delay(self):
        if not self.live:
            return self.__dict__.get("_ftd", 0.0)
        if self.fowerd_train is None or self.fwd_link is None:
            return 0.0
        # 本体の意味は「前駅出発遅延」: 先行が、自列車の今の駅間の出発駅（停車中は今いる駅）を発車したときの遅れ
        d = self.fwd_link.departure_delay(self.section + 1, self.view_time)
        if d is None:
            d = self.fwd_link.delay_last(self.view_time)
        return max(0.0, d)

    @forward_train_delay.setter
    def forward_train_delay(self, v):
        self.__dict__["_ftd"] = v

    @property
    def headway(self):
        if not self.live:
            return self.__dict__.get("_hw")
        if self.fowerd_train is None or self.fwd_link is None:
            return None
        dep0 = self.fwd_link.origin_departure(self.view_time)
        return self.clock_offset - (dep0 if dep0 is not None else self.fwd_link.unit.D)

    @headway.setter
    def headway(self, v):
        self.__dict__["_hw"] = v

    @property
    def backward_delay(self):
        if not self.live:
            return self.__dict__.get("_bwd")
        if self.backward_train is None or self.bwd_link is None:
            return None
        return max(0.0, self.bwd_link.delay_last(self.view_time))

    @backward_delay.setter
    def backward_delay(self, v):
        self.__dict__["_bwd"] = v

    # ------------------------------------------------------------ 最低停車時間（外乱）
    @property
    def forbidden_action(self):
        f = super().forbidden_action
        if self.is_dwelling and self.dwell_elapsed + CFG.DWELL_TIME_STEP < self.dwell_min_now:
            f[_P] = True
        return f

    def _build_raw_state(self, action_enum):
        raw = super()._build_raw_state(action_enum)
        if self.is_dwelling:
            raw["dwell_min"] = self.dwell_min_now
        # 【2026-11-26 利用者の判断（案A）】列車間隔の乖離の「標準」を、マルチのシミュレータで全列車が標準運転・定時のときの
        # H_f − H_b（運転間隔ごと・停車中は停車してからの秒ごと。ma_headway_table_ymulti）に置き換える。本体の表は単独版の場面
        # （早着する走行表の先行・間隔120秒）で作ってあり、5駅では定時でも区間3 の乖離が −76秒になっていた（設計図 §18.5c・§18.7）。
        # 本体と同じく後続がいない歩は 0 のまま。乖離を使う列（モード・観測・報酬NN の特徴量・規則）はみなこの値を読む
        # （本体の _build_raw_state の中で乖離から計算する列は無い）
        hw = getattr(self, "hw_std", None)       # 本体の __init__ の中から呼ばれてもよいように
        if hw is not None:
            # 【2026-12-04】予定の運転間隔（ダイヤの前後の列車との間隔の平均・multi_train_sim_ymulti.planned_spacing）。日中の判定
            # （reward_features_ymulti.is_daytime）に使う。standard_headway は「自列車のダイヤの発車 − 先行が実際に羽前成田を出た時刻」で、
            # 先行が遅れて出ると小さくなる（M5_33 の D は 300→211秒）ため、ダイヤの性質である日中の判定には使えない
            raw["planned_interval"] = float(hw[1])
        if hw is not None and self.backward_train is not None:
            table, H = hw
            std = table.standard(H, int(raw["section"]), float(raw["position"]), float(raw["is_dwelling"]) >= 0.5,
                                 float(raw["dwell_elapsed"]))
            raw["headway_std_imbalance"] = std
            raw["headway_deviation"] = (float(raw["headway_forward"]) - float(raw["headway_backward"])) - std
        return raw

    @property
    def normalized_state(self):
        obs = super().normalized_state
        if self.is_dwelling and abs(self.dwell_min_now - CFG.dwell_min(self.dwell_station_index)) > 1e-9:
            obs[DWELL_FLAG_INDEX] = 1.0 if self.dwell_elapsed >= self.dwell_min_now else 0.0
        return obs

    # ------------------------------------------------------------ 失敗のあと（ATO に任せる）
    def _check_failures(self):
        if self.takeover:
            return False
        return super()._check_failures()

    def _check_long_dwell(self):
        if self.takeover:
            return False
        return super()._check_long_dwell()

    # ------------------------------------------------------------ 1歩を3つに分ける
    def begin_step(self, action):
        """時刻 T の状態で、この歩の中身を決める（列車はまだ動かさない）。本体の step の前半と同じ判定。"""
        a = Actions(int(action))
        if self.is_dwelling:
            dt = CFG.DWELL_TIME_STEP
            departable = (self.dwell_elapsed + dt) >= self.dwell_min_now
            if a == Actions.coasting:
                a = Actions.deceleration
            self._pend = {"dwell": True, "dt": dt, "a": a, "departable": departable}
        else:
            dt = self.time_step
            exact = (self.stop_mode == "rough" and self.exact_brake and a == Actions.deceleration
                     and self.speed > 0.0 and self._station_forbid()[1] and not self._cbtc_forbid()[1])
            self._pend = {"dwell": False, "dt": dt, "a": a, "exact": exact}
        return self._pend

    def advance(self):
        """自分だけ1歩動かす（時刻も進める）。"""
        p = self._pend
        if p["dwell"]:
            self.executed_action = p["a"]
            self.t += p["dt"]
            self.dwell_elapsed += p["dt"]
        else:
            if p["exact"]:
                self._exact_station_brake(p["dt"])
            else:
                self.train.step(p["a"], p["dt"])
            self.executed_action = p["a"]
            self.t += p["dt"]
        self._fwd_cache = None

    @property
    def will_depart(self):
        p = self._pend
        return bool(p and p["dwell"] and p["departable"] and p["a"] == Actions.acceleration)

    @property
    def will_arrive(self):
        """advance のあとに呼ぶ: この歩で駅に着いたか（到着の範囲に止まった）。"""
        p = self._pend
        return bool(p and (not p["dwell"]) and self._in_stop_window())

    def finish_step(self):
        """時刻 T+1 の前後の列車で、生の状態・報酬・失敗・到着を作る（本体の step の後半と同じ順番）。
        戻り値 (観測, 報酬, 終わったか)。"""
        p = self._pend
        self._pend = None
        dt, action_enum = p["dt"], p["a"]
        if p["dwell"]:
            return self._finish_dwell(dt, action_enum, p["departable"])
        return self._finish_running(dt, action_enum)

    def _finish_running(self, dt, action_enum):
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

    def _finish_dwell(self, dt, action_enum, departable):
        self._update_notch_history(action_enum, dt)
        raw = self._build_raw_state(action_enum)
        llm_reward = self._evaluate(raw)
        reward = (llm_reward - 0.5) * (dt / self.base_time_step)
        if departable and action_enum == Actions.acceleration:
            self.departed_by_agent = True
            self.dwell_log[-1]["dwell"] = self.dwell_elapsed
            self.dwell_log[-1]["forced"] = False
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
        if (not done and not self.takeover
                and self.t >= CFG.total_scheduled_time() + CFG.TIME_OVER_MARGIN_S):
            done = True
            self.failed = True
            self.fail_reason = "タイムオーバー（停車中）"
        if done and self.failed:
            llm_reward = self._mark_failure(raw)
            reward = (llm_reward - 0.5) * (dt / self.base_time_step)
        return self.normalized_state, reward, done

    # ------------------------------------------------------------ 公開する状態
    def public_state(self, T):
        """シミュレータに公開する、通算時刻 T のこの列車の状態（前後の列車・進入・退出の列車が読む）。"""
        if self.is_dwelling:
            k = self.dwell_station_index
            return {"T": T, "x": self.departure_station["position"], "v": 0.0, "dw": True,
                    "dw_km": self.departure_station["position"], "dw_el": self.dwell_elapsed, "ridx": k + 1}
        return {"T": T, "x": self.train.position, "v": self.train.speed, "dw": False,
                "dw_km": None, "dw_el": 0.0, "ridx": None}

    def hold_for_dispatch(self):
        """指令で次駅の手前に留まっているときの見込みの停車[秒]（後ろの列車が「発車までの残り」に足す）。"""
        if not (self.is_dwelling and self.dispatch_active):
            return 0.0
        d = CFG.DISPATCH_TYPES[self.dispatch["type"]]
        if d.get("hold_recommended") and self.dispatch_station_index == self.section + 1:
            return float(d.get("forward_dwell") or 0.0)
        return 0.0


# 本体の環境の定数（先行の遅れが30秒以上なら次駅の停車を45秒とみる）
import environment_ymulti as _EY  # noqa: E402
EY_ASSUMED_DELAYED = _EY.ASSUMED_DELAYED_DWELL_S
EY_DELAY_THRESHOLD = _EY.DELAY_DWELL_THRESHOLD_S


class ForwardProxy:
    """`fowerd_train`（先行列車の Train）の代わり。位置・速度をシミュレータの列車から、その環境の時刻で読む。"""

    def __init__(self, link):
        self.link = link

    @property
    def position(self):
        return self.link.state(self.link.owner.view_time)["x"]

    @property
    def speed(self):
        return self.link.state(self.link.owner.view_time)["v"]

    def set_states(self, speed, position):
        pass

    @property
    def track(self):
        return self.link.owner.train.track


class FollowerProxy:
    """`backward_train`（後続モデル `BackwardTrain`）の代わり。本体が読む属性と同じ名前で、後ろの列車の今の状態を返す。
    【2026-12-04】東西線は FollowerProxyTozai（駅ごとの標準停車の和 upcoming_dwell_s を持つ。本体の後続モデル BackwardTrainTozai と同じ）。"""

    def __init__(self, link):
        self.link = link
        self.base_dwell = CFG.STD_DWELL      # 後ろの列車の停車予定は分からないので標準停車
        self.train = self

    def _st(self):
        return self.link.state(self.link.owner.view_time)

    @property
    def stations(self):
        return self.link.route

    @property
    def position(self):
        return self._st()["x"]

    @property
    def speed(self):
        return self._st()["v"]

    @property
    def dwelling(self):
        return bool(self._st()["dw"])

    @property
    def dwell_elapsed(self):
        return float(self._st()["dw_el"]) if self._st()["dw"] else 0.0

    @property
    def departed(self):
        return bool(self._st().get("dep0", True))

    def remaining_hold_s(self):
        return self.link.remaining_hold(self.link.owner.view_time)

    def gap_m(self, ego_position):
        return (ego_position - CFG.TRAIN_LENGTH_KM - self.position) * 1000.0

    def info_text(self, ego_position):
        gap = self.gap_m(ego_position)
        if gap <= 0.0 or gap > 5000.0:
            return "後続列車なし"
        return f"後方 {gap:.1f} m 後ろを {self.speed:.1f} km/h で走行中"

    @property
    def track(self):
        return self.link.owner.train.track


class FollowerProxyTozai(FollowerProxy):
    """【2026-12-04 東西線】後ろの列車が自列車の位置に着くまでに止まる駅の標準停車の和（headway_table_ymulti.headways の H_b に足す。
    本体の BackwardTrainTozai.upcoming_dwell_s と同じ。経路の番号 r の駅の標準停車は CFG.std_dwell(r − 1)。今止まっている駅は含めない）。"""

    def upcoming_dwell_s(self, x_ego):
        eps = 0.002
        pos = self.position
        return sum(CFG.std_dwell(r - 1) for r, p in enumerate(self.link.route)
                   if r >= 1 and pos + eps < p < x_ego - 1e-6)
