# -*- coding: utf-8 -*-
"""
複数駅間版（羽前成田 → 白兎 → 蚕桑）の強化学習環境。

既存 `environment2.py`（単一駅間・apex2.py が使用）は**一切変更しない**。
本環境が新たに担うのは以下。

  1. **1エピソード＝2駅間**（羽前成田→白兎→蚕桑）。中間駅の白兎では `done` にせず停車フェーズへ遷移する。
  2. **駅停車フェーズ**。3ノッチを「発車（力行）／待機（制動）」の2択に読み替える
     （惰行は禁止。待機と同一結果になり Q学習の max 演算子が過大評価を累積するため）。
  3. **通算ダイヤ**（標準停車30秒を挟む）に基づく残り時間・遅延。
  4. **標準運転曲線 v_std との速度差**を観測に持つ。
  5. **列車長20mを織り込んだCBTC現示**（停止限界＝先行の先頭から70m手前）。

物理は `train.Train`（3ノッチ・山形28t）、路線は `track.Track` をそのまま使う（読み取り専用）。

報酬:
  既定は LLM を蒸留した報酬NN（`direct_reward_predictor_ymulti`）の出力のみ。
  NNがまだ無い段階では `reward_mode="rule"` の**暫定ルール報酬**で動かせる
  （`rule_reward_ymulti.py`。フェーズ3でNNに必ず置き換える一時的な例外）。
"""
import os
import re
import copy
import codecs
import random
import bisect

import numpy as np
import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf
import required_speed_ymulti as rsm
from brake_curve_ymulti import get_brake_curve, get_lookup
from standard_curve_ymulti import VStdTable
import headway_table_ymulti as hwt
import stop_forecast_ymulti as SF       # 【2026-10-30 v16】駅間停車の見込み（生の状態に fc_* の列を書き、現示回避速度を見込みの上限に置き換える）
from train import Train
from actions import Actions

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 先行列車の次駅停車の「先読み」想定（既存 environment2 と同じ思想。設計メモ §15）。
# 発車直後の猶予[秒]。駅を発車した瞬間は定義上 0km/h であり、駅の停止窓の外にいるため、
# 「駅の手前で停止した＝駅間停車」の判定にそのまま掛かってしまう。
# 既存 environment2 はこの猶予が無く、発車1歩目に惰行・制動を選ぶと即座に失敗終了していた。
# 複数駅間では中間駅の発車判断の直後にも同じ崖が現れるため、短い猶予を設ける。
DEPART_GRACE_S = 3.0

# 信号開通後の再起動猶予[秒]。CBTC現示に従って停止限界に止まったあと先行が進み、
# 現示が開いた**その瞬間**に「駅の手前で停止している＝駅間停車」と判定してしまうと、
# 正しい信号待ちが必ず失敗に終わる（実測: 先行が100mを越えて進んだ1ステップで失敗）。
# 現示が開いてからこの秒数の間は再起動の猶予とし、それを過ぎても動かなければ失敗とする。
# 【2026-10-20 利用者の判断】5秒 → 15秒。先行が発車した直後は停止限界がまだ近く、数秒は力行が禁止される
# （CBTCの先読み）。5秒では動き出す前に打ち切られ、止まったまま失敗する方が得になっていた（設計メモ §10.43）
SIGNAL_CLEAR_GRACE_S = 15.0
# 【2026-10-21】信号に抑えられていない停止（駅に向けて制動して手前で止まった など）の猶予[秒]。v8 より前と同じ5秒。
# 15秒は「開通後」（信号に抑えられて止まっていた列車が、先行の発車で動き出すまで）だけに当てる（利用者の判断の範囲）。
# v8 で全部の停止に15秒を当てたところ、駅の10〜27m手前（精密停止の到着の範囲10mの外）で止まって制動を続け、
# 15秒のあいだ高い報酬（報酬NN 0.86〜0.89）を受け取ってから打ち切られる走り方を DQN が覚えた
# （20261020235321_split の14,000サイクル以降、失敗354件中313件。設計メモ §10.43）
STOP_SHORT_GRACE_S = 5.0
HELD_RESET_SPEED_KMH = 10.0   # これを超えて動いたら「信号に抑えられていた」の覚えを消す[km/h]
# 【2026-10-22 利用者の判断】発車した駅からこの距離[m]までは「まだホームにいる」。ホームで止まっている列車は駅間停車にしない
# （B の DQN〔20261021185307_split〕で、起点で制動を続けて約10秒で「駅間停車」として打ち切られる失敗がテスト1回あたり2.3〜4.8件あった）。
# 先行が次駅を出ていない（今発車すると停止限界で止まる＝停車中の状況③と同じ判定）なら留まってよく、理由なく留まるのは停滞として打ち切る
DEPART_PLATFORM_M = 5.0

# 起点駅の停車フェーズから始める場合に必要な最小の出発間隔[秒]。
# 開始時刻が標準停車ぶん（30秒）前倒しになるため、これを下回ると
# 先行がまだ起点駅の構内にいる状態から始まってしまう。
MIN_HEADWAY_WITH_START_DWELL = 70.0
if CFG.LINE == "tozai":
    # 【2026-11-21 東西線】東陽町は始発駅で、先行がまだホームを出ていなければ出てからホームに入る（_start_dwell_time）ので下限は要らない
    MIN_HEADWAY_WITH_START_DWELL = 0.0

DELAY_DWELL_THRESHOLD_S = 30.0    # 先行の前駅出発遅延[秒]の閾値
ASSUMED_DELAYED_DWELL_S = 45.0    # そのときの想定次駅停車時間[秒]
# 【2026-11-20 東西線】駅ごとに標準停車が違うので、遅れているときの想定は「その駅の標準停車＋15秒」（山形の45秒＝30＋15と同じ考え）
DELAYED_DWELL_EXTRA_S = 15.0
# 見込みのモジュールは環境を読まない（循環するため）ので同じ値を手元に持つ。食い違えば見込みと先行クリア残時間がずれる
assert SF.DELAY_DWELL_THRESHOLD_S == DELAY_DWELL_THRESHOLD_S and SF.ASSUMED_DELAYED_DWELL_S == ASSUMED_DELAYED_DWELL_S, \
    "stop_forecast_ymulti の定数が environment_ymulti と食い違っています"
# 後続列車の助走[秒]。**標準運転間隔（120秒）で自列車を追う配置**を作るための値。
# あやめ公園→羽前成田は 15km/h 制限を含み所要が約196秒あるため、助走なしだと
# 後続は「あやめ公園にいる」状態から始まり、実質1駅ぶん後ろになってしまう。
# 実測で校正: 助走105秒 → 後続は羽前成田を約119秒に発車（標準運転間隔120秒にほぼ一致）
BACKWARD_PREWARM_S = 105.0
OBSERVED_DWELL_LOOKAHEAD_S = CFG.OBSERVED_DWELL_LOOKAHEAD_S  # 停車の延長の見込みの最低値[秒]（2026-10-22〜 CFG.expected_remaining_overstay）


def _read_stations():
    """駅の並び [{"index", "name", "position"}]。【2026-11-20】config_ymulti.station_list() から（山形は今までと同じ Station.csv の行、
    東西線は config_tozai の内部の座標〔東陽町＝0km・進行方向に増える〕）。"""
    return CFG.station_list()


def _new_train(target, position, speed, weight_correction=1.0):
    """列車の物理。山形は train.Train（3ノッチ・28t）、東西線（CFG.LINE == "tozai"）は train_tozai.TrainTozai
    （15000系10両・ノッチ P1・C・B1・制限速度は ATC 現示）。使い方（step・set_states・front_sections など）は同じ。"""
    if CFG.LINE == "tozai":
        from train_tozai import TrainTozai
        return TrainTozai(target, position, speed, weight_correction)
    return Train(target, position, speed, weight_correction)


class EnvironmentYMulti:
    """羽前成田→白兎→蚕桑を1エピソードで走る環境。"""

    # 観測ベクトルの次元（apex_ymulti.py がネットワーク定義に使う）
    NUM_STATES = 59          # 2026-10-20 v8 でダイヤの発車時刻までの残りを末尾に足した（以前は58）
    # 【2026-10-23 利用者の判断】長い停車の観測を末尾に4次元足した観測（long_dwell_obs=True のときだけ。新しい run 用）
    NUM_STATES_LONG = 63
    # 【2026-11-26 利用者の依頼】制限速度の余裕を末尾に2次元足した観測（長い停車の観測に足す。CFG.LIMIT_OBS か limit_obs=True のときだけ）
    NUM_STATES_LIMIT = 65
    # 【2026-12-04 利用者の判断】規則の状況を末尾に10次元足した観測（制限速度の余裕の観測に足す。CFG.RULE_OBS か rule_obs=True のときだけ）
    NUM_STATES_RULE = 75
    # 【2026-12-10 利用者の依頼】時刻表の観測を末尾に10次元足した観測（東西線だけ。規則の状況の観測に足す。CFG.TT_OBS か tt_obs=True のときだけ）
    NUM_STATES_TT = 85
    NUM_ACTIONS = len(Actions)

    @classmethod
    def obs_size(cls, long_dwell_obs):
        """観測の次元（学習器・入口がネットワークの定義に使う）。CFG.LIMIT_OBS は長い停車の観測のときだけ、CFG.RULE_OBS はさらに
        CFG.LIMIT_OBS のときだけ効く。CFG.TT_OBS（時刻表の観測）は東西線で CFG.RULE_OBS のときだけ効く（山形は効かない）。"""
        if long_dwell_obs and CFG.LIMIT_OBS:
            if CFG.RULE_OBS:
                return cls.NUM_STATES_TT if (CFG.TT_OBS and CFG.LINE == "tozai") else cls.NUM_STATES_RULE
            return cls.NUM_STATES_LIMIT
        return cls.NUM_STATES_LONG if long_dwell_obs else cls.NUM_STATES

    def __init__(self, time_step=1.0, load_reward_predictor=True, reward_mode="auto", stop_mode="precise",
                 long_dwell_obs=False, limit_obs=None, rule_obs=None, tt_obs=None):
        self.__time_step = time_step
        self.base_time_step = time_step
        # 【2026-10-23】長い停車の観測（末尾に4次元）。既定は今までの59次元（学習中の run・59次元の重みをそのまま使えるように）。
        # 停車経過（÷420）・先行の停車経過（÷300）・先行クリア残（÷300）が頭打ちになり、強制発車をやめた v11 では420秒を超えた停車どうしを
        # 見分けられなかった。末尾に足すので、59次元の旧い重みは観測の先頭59次元を渡せば今までどおり読める
        self.long_dwell_obs = bool(long_dwell_obs)
        # 【2026-11-26】制限速度の余裕の観測（末尾に2次元・65次元）。limit_obs=None なら CFG.LIMIT_OBS（環境変数 YMULTI_LIMIT_OBS）に従う
        self.limit_obs = bool(CFG.LIMIT_OBS if limit_obs is None else limit_obs) and self.long_dwell_obs
        # 【2026-12-04】規則の状況の観測（末尾に10次元・75次元）。rule_obs=None なら CFG.RULE_OBS（環境変数 YMULTI_RULE_OBS）に従う
        self.rule_obs = bool(CFG.RULE_OBS if rule_obs is None else rule_obs) and self.limit_obs
        # 【2026-12-10】時刻表の観測（末尾に10次元・85次元・東西線だけ）。tt_obs=None なら CFG.TT_OBS（環境変数 YMULTI_TT_OBS）に従う。山形はいつも False
        self.tt_obs = bool(CFG.TT_OBS if tt_obs is None else tt_obs) and self.rule_obs and CFG.LINE == "tozai"
        self.num_states = (self.NUM_STATES_TT if self.tt_obs else
                           (self.NUM_STATES_RULE if self.rule_obs else
                            (self.NUM_STATES_LIMIT if self.limit_obs else
                             (self.NUM_STATES_LONG if self.long_dwell_obs else self.NUM_STATES))))
        # 【2026-10-16】"precise"＝今までどおり（駅手前で0.5秒・0.1秒に細かくし、駅の−10m〜+5mで到着）。
        # "rough"＝ざっくり停止（駅手前でも1.0秒のまま・駅の−30m〜+5mで到着。停止位置は学習のあとに TASC で補正する）
        if stop_mode not in CFG.STOP_MODES:
            raise ValueError(f"stop_mode は {CFG.STOP_MODES} のどれか: {stop_mode!r}")
        self.stop_mode = stop_mode
        self.exact_brake = CFG.ROUGH_EXACT_BRAKE      # ざっくり停止の、制動しかない歩の制動の開始点を正確にするか
        self.stations = _read_stations()
        self.n_sections = len(CFG.RUNNING_TIMES)
        self.sched_arrival = CFG.scheduled_arrival_times()
        self.sched_departure = CFG.scheduled_departure_times()
        self.lookup = get_lookup()
        self.v_std_table = VStdTable()
        self.headway_table = hwt.HeadwayTable()   # 車間の偏りの標準表（後続列車の間隔調整に使う）
        self._csv_cache = {}

        # --- 報酬源 ---
        self.reward_mode = reward_mode
        self.reward_predictor = None
        if load_reward_predictor and reward_mode in ("auto", "nn"):
            try:
                from direct_reward_predictor_ymulti import DirectRewardPredictorYMulti
                p = DirectRewardPredictorYMulti()
                if p.is_loaded:
                    self.reward_predictor = p
                    self.reward_mode = "nn"
            except Exception as e:
                print(f"[環境] 報酬NNを読み込めませんでした: {e}")
        if self.reward_predictor is None and reward_mode in ("auto", "rule"):
            self.reward_mode = "rule"
            if reward_mode == "auto":
                print("[環境] 報酬NNが無いため暫定ルール報酬で動作します"
                      "（rule_reward_ymulti.py。フェーズ3でNNに置き換えること）")
        self.last_llm_reward = 0.0
        self.current_mode = "normal"
        self.executed_action = None

    # ------------------------------------------------------------------ reset
    def reset(self, delay=0.0, weight_correction=1.0, f_train_csv=None, headway=None,
              forward_train_delay=None, start_section=0, start_position_offset=0.0,
              dispatch=None, start_dwell=False, backward_delay=None,
              backward_dwell=CFG.STD_DWELL, forward_dwell=None):
        """エピソードを初期化する。

        Args:
            delay: 自列車の出発遅延[秒]
            f_train_csv: 先行列車CSVのパス（None で先行なし）
            headway: 出発間隔[秒]（先行が自列車より何秒先に起点駅を出たか）
            forward_train_delay: 先行の出発遅延[秒]（既定は 標準出発間隔 − headway）
            start_section: 開始する区間index（0=羽前成田発）
            start_position_offset: 駅間途中から開始する場合のオフセット[km]
            dispatch: 指令交信。`{"type": "sick", "station": 2, "time": None}`。
                `station` は STATION_INDICES 上の位置（0=羽前成田/1=白兎/2=蚕桑）。
                `time` を省略すると**先行が当該駅に到着した時刻**（＝事象の発生時刻）になる。
            backward_delay: 後続列車の出発遅延[秒]。**None なら後続なし**（従来どおり）。
                0 なら標準運転間隔（120秒）で自列車を追う。値が大きいほど後続は遠ざかる。
                後続は `backward_train_ymulti.BackwardTrain` が毎ステップ動く
                （固定CSVだと自列車が遅れたとき追突するため）。自列車の運動・
                `forbidden_action` には影響しない（CBTCで縛られるのは自列車→先行の向きだけ）。
            backward_dwell: 後続の各駅の基本停車時間[秒]（30/45/60 から選ぶ）。
            forward_dwell: 先行の駅での停車時間を変える `{駅の位置(1=白兎/2=蚕桑): 秒}`（2026-10-22 v11）。走行表の止まっている行を
                足し引きし、以降の時刻をずらす。指令の時間（目安）と実際の停車をずらして学習させるのに使う（None ならCSVのまま）。
            start_dwell: 起点駅に停車した状態から始めるか。
                当該駅が白兎の指令（例: 白兎で急病人）では、自列車は**羽前成田に留まる**のが
                正解になるため、起点駅にも発車判断のフェーズが必要になる。
        """
        self.section = int(start_section)
        if CFG.LINE == "tozai" and self.section == 0 and start_position_offset == 0.0:
            # 【2026-11-21 利用者の判断】東陽町は始発駅。時刻表どおりに出発し、先行が遅れていれば先行の出発から最低90秒あけて出る
            # （先行の状況によっては出発しない。これは発車判断で LLM が判断する）。区間0からの開始は、いつも東陽町に停車した状態から
            start_dwell = True
        self.departure_station = self.stations[self.section]
        self.arrival_station = self.stations[self.section + 1]
        start_position = self.departure_station["position"] + start_position_offset
        self.train = _new_train(self.arrival_station["position"], start_position, 0.0, weight_correction)
        self.wc = weight_correction

        # 時刻は「起点駅の標準発車を0とする通算時刻」
        self.t = self.sched_departure[self.section] + delay
        if start_position_offset != 0.0:
            self.t += self.v_std_table.t_std(self.section, start_position)
        self.ego_delay = float(delay)
        self.section_start_t = self.t
        self.episode_start_t = self.t

        self.is_dwelling = False
        self.dwell_elapsed = 0.0
        self.dwell_station_index = None
        self.dwell_sched_arrive = 0.0    # 停車中の駅の標準到着時刻[秒]（通算遅延の基準）
        self.departed_by_agent = False   # 直近の発車がエージェントの判断だったか（強制発車と区別）
        self.suspended = False           # 運転見合わせ（人身事故）で終了したか
        self._suspend_since = None
        self._dwell_unblocked_s = 0.0    # 停車中、塞ぐもののない間に待った秒（2026-10-22 v11。長すぎる停車の打ち切りに使う）

        self._last_speed_limit = max(self.train.current_speed_limit, 1.0)
        self._stall_check_t = self.t
        self._stall_check_pos = self.train.position
        self._stopped_free_since = None   # 信号に抑えられずに停止し始めた時刻[s]
        self._held_in_stop = False        # 止まっている・ゆっくり動いている間に信号に抑えられていたか（開通後の猶予に使う）
        # 【2026-11-02 v17・利用者の判断（案1）】団子運転の帯（先行が次駅を発車するまで続ける。_apply_band）。1歩前の帯と、その前の帯
        self._band = None
        self._band_prev = None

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

        # --- 指令交信 ---
        self.dispatch = dict(dispatch) if dispatch else None
        if self.dispatch and self.dispatch.get("type", "none") == "none":
            self.dispatch = None
        self.dispatch_time = None
        # 分析用の記録
        self.dwell_log = []       # [{"station", "arrive_t", "dwell", "forced"}]

        # --- 先行列車 ---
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
            self.fowerd_train_controls = [
                {"time": i, "position": float(ctr["position"][i]), "speed": float(ctr["speed"][i])}
                for i in range(len(ctr))]
            if headway is None:
                raise ValueError("先行列車CSVを指定する場合は headway（出発間隔[秒]）が必要です")
            for si, sec in dict(forward_dwell or {}).items():
                self._apply_forward_dwell(int(si), float(sec))
            if CFG.LINE == "tozai":
                self._apply_forward_timetable_holds()
            idx = min(int(float(headway) + self.t), len(self.fowerd_train_controls) - 1)
            c = self.fowerd_train_controls[idx]
            # 東西線の先行は終着（日本橋）の先へ走り抜ける（走行表は九段下の先まで）。位置は毎歩 走行表から据えるので目標は物理の形だけ
            f_target = CFG.F_TARGET_POSITION if CFG.LINE == "tozai" else self.stations[-1]["position"]
            self.fowerd_train = _new_train(f_target, c["position"], c["speed"], 1.0)
        # --- 後続列車 ---
        self.backward_delay = None if backward_delay is None else float(backward_delay)
        self.backward_train = None
        if self.backward_delay is not None and CFG.LINE == "tozai":
            # 【2026-11-20 東西線】後続は時刻表の1本後（運転間隔＋出発遅延）を東陽町の手前の仮想の駅から走る（backward_train_ymulti.BackwardTrainTozai）。
            # 各駅の停車は駅ごとの標準停車＋（backward_dwell − STD_DWELL）。起点駅の停車から始めるときは、その開始時刻に合わせて置く
            from backward_train_ymulti import BackwardTrainTozai
            # 【2026-11-21】東陽町が始発（それより手前は走らない）。後続は時刻表の発車予定と「自列車が東陽町を出てから90秒」の遅い方に出る。
            # 自列車が東陽町に停車して始めるなら、自列車が出たときに知らせる（_leave_dwell）。途中の区間から始めるなら、自列車は出発遅延どおりに出たとみなす
            t0 = self._start_dwell_time(float(delay)) if start_dwell else self.t
            ego_dep0 = None if (start_dwell and self.section == 0) else self.sched_departure[0] + float(delay)
            self.backward_train = BackwardTrainTozai(delay=self.backward_delay,
                                                     dwell_extra=float(backward_dwell) - CFG.STD_DWELL,
                                                     dispatch=self.dispatch, ego_start_t=t0,
                                                     ego_position=self.train.position, ego_dep_origin=ego_dep0)
        elif self.backward_delay is not None:
            from backward_train_ymulti import BackwardTrain
            # 遅延は「助走を削る」ことで表す。助走を使い切ったら起点駅での待機に回す。
            pre = max(0.0, BACKWARD_PREWARM_S - self.backward_delay)
            off = max(0.0, self.backward_delay - BACKWARD_PREWARM_S)
            self.backward_train = BackwardTrain(dwell=backward_dwell,
                                                dispatch=self.dispatch,
                                                start_offset_s=off)
            if pre > 0.0:
                self.backward_train.prewarm(pre, self.train.position)
        self._refresh_forward_times()
        self._resolve_dispatch_time()

        if start_dwell:
            self._begin_start_dwell(delay)

        self._validate_initial_gap()
        return self.normalized_state

    def _apply_forward_dwell(self, station_index, seconds):
        """先行の走行表で、駅 station_index（STATION_INDICES 上の位置）の停車を seconds 秒にする（2026-10-22 v11）。

        走行表は1秒ごとの行で、時刻は行番号。止まっている行を足し引きして、以降の時刻をずらす。
        指令の受信時刻は1つ手前の駅の発車で決まるので影響しない。
        """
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

    def _forward_sched_dep_csv(self, k):
        """【2026-11-20 東西線】先行の駅 k（STATION_INDICES 上の位置）のダイヤの発車時刻を、走行表の時刻（先行が起点を出た時刻＝0）で表したもの。
        先行の時刻表は自列車の1本前（運転間隔 STD_DEPARTURE_INTERVAL 前）。走行表の時刻 τ＝自列車の通算時刻＋出発間隔 headway なので、
        先行の発車予定は sched_departure[k] − STD_DEPARTURE_INTERVAL + headway（終着〔日本橋〕は着＋標準停車。先行はその先へ走る）。山形は使わない"""
        if CFG.LINE != "tozai" or self.headway is None or k is None or not (0 < int(k) < len(self.stations)):
            return None
        k = int(k)
        dep = self.sched_departure[k]
        if dep is None:
            dep = self.sched_arrival[k] + CFG.std_dwell(k)
        return float(dep) - CFG.STD_DEPARTURE_INTERVAL + float(self.headway)

    def _apply_forward_timetable_holds(self):
        """【2026-11-20 東西線】先行も時刻表より早く発車しない（駅の発車は時刻表どおり。利用者の判断「駅の発車は時刻表に従えるように」）。

        走行表（generate_forward_train_ymulti）はダイヤ待ちなしで作り、ここで、その回の先行の遅れ（出発間隔）に合わせて各駅の停車を
        「ダイヤの発車時刻まで」延ばす。遅れている先行は待たない（遅れを取り戻せる）。停車の延び（forward_dwell）を当てたあとに、駅の順に当てる。
        走行表にダイヤ待ちを焼き込むと、遅れた先行も（自分の発車から数えた）ダイヤで待って遅れを取り戻せなくなるため、表には入れない
        """
        for k in range(1, len(self.stations)):
            sd = self._forward_sched_dep_csv(k)
            if sd is None:
                continue
            P = self.stations[k]["position"]
            a = self._forward_arrive_time_at(P)
            d = self._forward_depart_time_at(P)
            if a is None or d is None:
                continue
            if d < sd - 0.5:
                self._apply_forward_dwell(k, sd - a)

    def _forward_base_dwell(self, k):
        """先行の駅 k の停車の見込みの基準[秒]: 標準停車（山形は30秒）。東西線は、ダイヤの発車時刻まで待つ分も含める
        （ダイヤ待ちの停車を「停車の延び＝遅延」とみなさない。5駅〔ext5〕で、ダイヤ待ちの先行が遅延に見えて停車延長の規則が当たったのと同じ問題を避ける）"""
        base = CFG.std_dwell(k)
        if CFG.LINE == "tozai" and self.forward_arrive_time is not None:
            sd = self._forward_sched_dep_csv(k)
            if sd is not None:
                base = max(base, sd - self.forward_arrive_time)
        return base

    def _validate_initial_gap(self):
        """開始時点で先行列車がCBTC停止限界より近くにいないことを確かめる。

        起点駅の停車フェーズから始める場合、開始時刻が標準停車ぶん巻き戻るため、
        出発間隔が小さいと**先行がまだ起点駅の構内にいる**状態から始まってしまう
        （実測: 出発間隔40秒 + start_dwell で車間38m）。
        物理的にありえない初期条件なので、静かに学習させずここで弾く。
        """
        if self.fowerd_train is None:
            return
        gap = self.fowerd_train_remaining_distance
        if gap < CFG.CBTC_HEAD_MARGIN_KM:
            raise ValueError(
                f"開始時点の車間 {gap*1000:.1f} m がCBTC停止限界 "
                f"{CFG.CBTC_HEAD_MARGIN_KM*1000:.0f} m を下回っています"
                f"（出発間隔 {self.headway} 秒 / 開始時刻 {self.t:.1f} 秒）。"
                f"出発間隔を大きくしてください。"
                f"起点駅の停車フェーズから始める場合は開始時刻が標準停車ぶん前倒しになるため、"
                f"出発間隔は {MIN_HEADWAY_WITH_START_DWELL:.0f} 秒以上が必要です。")

    # ------------------------------------------------------------ 指令交信
    def _resolve_dispatch_time(self):
        """指令を受信する時刻[秒]を決める。

        既定は「**先行列車が当該駅の1つ手前の駅を発車した時刻**」とする。
        先行が当該駅へ向かって走り出した時点で事象が把握され、指令が流れるという想定である。

        【なぜ「当該駅への到着時刻」ではないのか】
        出発間隔120秒に対し白兎→蚕桑の標準運転時間は130秒なので、
        先行が蚕桑に着く時刻は自列車が白兎を発車する標準時刻とほぼ同時になる。
        到着時刻を受信時刻にすると、指令が発車判断の**1ステップ後**に届いてしまい、
        「事前に知って駅に留まる」という指令交信の目的が成立しない（実測で確認）。
        手前の駅の発車時刻なら、蚕桑の指令は自列車が白兎に着く前に届く。

        `dispatch["time"]` を明示すればその時刻を使う。
        """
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
        # 手前の駅が起点（先行の記録開始点）なら発車は t=0 とみなす
        self.dispatch_time = -offset if prev_pos is not None else 0.0

    def _forward_arrive_time_at(self, position):
        """先行が位置 position の駅に到着するCSV時刻[秒]（停車しないならNone）"""
        ctr = self.fowerd_train_controls
        if not ctr or position is None:
            return None
        for c in ctr:
            if abs(c["position"] - position) < 0.05 and c["speed"] < 0.5:
                return float(c["time"])
        return None

    def _forward_depart_time_at(self, position):
        """先行が位置 position の駅を発車するCSV時刻[秒]（該当なしはNone）"""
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
        """指令を受信済みか（受信前は「指令なし」として扱う）"""
        return (self.dispatch is not None and self.dispatch_time is not None
                and self.t >= self.dispatch_time)

    @property
    def dispatch_type(self):
        return self.dispatch["type"] if self.dispatch_active else "none"

    @property
    def dispatch_station_index(self):
        """指令の当該駅（STATION_INDICES 上の位置）。指令なしは None。"""
        return int(self.dispatch["station"]) if self.dispatch_active else None

    @property
    def dispatch_info(self):
        """プロンプト・CSVに載せる指令交信の本文"""
        if not self.dispatch_active:
            return CFG.DISPATCH_TYPES["none"]["template"]
        return CFG.dispatch_text(self.dispatch["type"], int(self.dispatch["station"]), self.dispatch.get("text"))

    @property
    def dispatch_elapsed(self):
        """指令を受信してからの経過時間[秒]（未受信は0）"""
        if not self.dispatch_active:
            return 0.0
        return max(0.0, self.t - self.dispatch_time)

    @property
    def dispatch_station_ahead(self):
        """指令の当該駅が自列車の何駅先か。
        1＝次駅／2＝その先／0以下＝通過済み。指令なしは -1。"""
        k = self.dispatch_station_index
        if k is None:
            return -1.0
        return float(k - self.section)

    @property
    def dispatch_expected_dwell(self):
        """指令が示す「先行の当該駅での停車時間」[秒]（該当なしは0）"""
        if not self.dispatch_active:
            return 0.0
        if getattr(CFG, "DISPATCH_HIDE_DURATION", False):
            # 【2026-11-15 v23】指令は内容だけで、停車時間（目安）は分からない。先行クリア残時間・駅間停車の見込みに指令の時間を使わない
            return 0.0
        d = CFG.DISPATCH_TYPES[self.dispatch["type"]]
        base = d["forward_dwell"] or CFG.std_dwell(self.dispatch_station_index)   # 山形はどの駅も STD_DWELL
        return base + d["clear_bonus"]

    # -------------------------------------------------- 起点駅での停車フェーズ
    def _begin_start_dwell(self, delay):
        """起点駅に停車した状態から始める（当該駅が次駅の指令に備える）。

        標準停車30秒で発車すればちょうど標準発車時刻になるよう、
        到着時刻を「標準発車時刻 − 標準停車時間」に置く。
        """
        self.dwell_sched_arrive = self.sched_departure[self.section] - CFG.std_dwell(self.section)
        self.t = self._start_dwell_time(delay)
        self.section_start_t = self.t
        self.episode_start_t = self.t
        self.is_dwelling = True
        self.dwell_elapsed = 0.0
        self.dwell_station_index = self.section
        self._dwell_unblocked_s = 0.0
        self.dwell_log.append({"station": self.departure_station["name"],
                               "arrive_t": self.t, "dwell": None, "forced": False,
                               "stop_error_m": 0.0})
        # 先行列車を新しい開始時刻へ同期し直す。
        # reset() は t=標準発車時刻 で先行の初期位置を決めるが、起点駅の停車から始めると
        # t が標準停車ぶん（30秒）巻き戻るため、同期し直さないと最初のステップで
        # 先行が**後方へワープ**して車間が一気に詰まる（実測で車間45mまで接近した）。
        self._sync_forward(0.0)
        self._resolve_dispatch_time()

    def _start_dwell_time(self, delay):
        """起点駅の停車を始める時刻: 標準発車時刻 − 標準停車時間 ＋ 遅れ。【2026-11-21 東西線】東陽町（始発駅）では、先行がまだホームを出て
        停止限界（先頭から250m）より先に進んでいなければ、進んでからホームに入る（先行が大きく遅れているとき。同じ線路にいられないため）"""
        t0 = self.sched_departure[self.section] - CFG.std_dwell(self.section) + float(delay)
        if CFG.LINE == "tozai" and self.section == 0 and self.fowerd_train_controls and self.headway is not None:
            need = self.stations[0]["position"] + CFG.CBTC_HEAD_MARGIN_KM + 0.010
            for c in self.fowerd_train_controls:
                if c["position"] >= need:
                    t0 = max(t0, float(c["time"]) - float(self.headway))
                    break
        return t0

    def origin_interval_remaining(self):
        """【2026-11-21 東西線】東陽町（始発駅）に停車中、先行の東陽町の出発から最小の出発間隔（CFG.ORIGIN_MIN_INTERVAL_S＝90秒）たつまでの残り[秒]
        （負なら過ぎている）。先行がいない・始発駅に停車していない・山形は None。先行は走行表の時刻0に東陽町を出る（自列車の時刻では −出発間隔）"""
        if (CFG.LINE != "tozai" or not self.is_dwelling or self.dwell_station_index != 0
                or self.fowerd_train is None or self.headway is None):
            return None
        return (-float(self.headway) + CFG.ORIGIN_MIN_INTERVAL_S) - self.t

    # -------------------------------------------------------- 先行列車の時刻
    def _refresh_forward_times(self):
        """先行が**現在の次駅**に到着/発車するCSV時刻を求め直す（区間が進むたびに呼ぶ）。"""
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
        """先行列車をこのステップ完了後の時刻に同期する（CSVの記録軌道を線形補間で再生）。"""
        if self.fowerd_train is None:
            return
        ctr = self.fowerd_train_controls
        tau = self.t + dt + (self.headway if self.headway is not None else 0.0)
        i = int(tau)
        if i >= len(ctr) - 1:
            self.fowerd_train.set_states(ctr[-1]["speed"], ctr[-1]["position"])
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

    # ---- 走行中 ----
    def _step_running(self, action):
        dt = self.time_step
        action_enum = Actions(action)
        # ざっくり停止で、駅に止まるためにもう制動しかない歩（駅の先読みで惰行まで禁止）に制動を選んだか（列車を動かす前に判定する）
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

        # 【2026-10-09】ノッチの履歴は**状態を記録する前に**更新する（以前は記録の後だった）。
        # 記録の後に更新すると、切り替えた瞬間の行が1つずれ、「力行25秒→惰行に切替」の歩が
        # 「惰行中・継続25秒・直前ブレーキ」と記録されて、切り替える前のノッチがどこにも載らなかった
        # （LLMも報酬NNも切替か継続かを見分けられない）。DQNの観測は従来から更新後の値なので変わらない。
        self._update_notch_history(action_enum, dt)
        raw = self._build_raw_state(action_enum)
        llm_reward = self._evaluate(raw)
        reward = (llm_reward - 0.5) * (dt / self.base_time_step)

        # 【重要】失敗判定を到着判定より**先**に行う。
        # 先行列車が次駅に停車したままそこへ突っ込むと、位置は停止窓に入るため
        # 到着を先に判定すると「追突したのに到着成功」になってしまう（実測で発生）。
        done = self._check_failures()
        if done and self.failed:
            llm_reward = self._mark_failure(raw)
            reward = (llm_reward - 0.5) * (dt / self.base_time_step)
        if not done and self._in_stop_window():
            # 到着イベント: 停止精度は「時間あたりのレート」ではなく1回のイベントの評価なので、
            # 終端ステップだけは time_step スケール（駅前0.1秒＝×0.1）を外して満額で与える。
            reward = (llm_reward - 0.5)
            if self.section >= self.n_sections - 1:
                done = True
                self.goal_reached = True
            else:
                self._enter_dwell()

        return self.normalized_state, reward, done

    def _exact_station_brake(self, dt):
        """1歩（dt秒）の中で、駅にちょうど止まる制動パターンに当たるまで惰行し、そこから制動する（ざっくり停止・2026-10-16）。

        制動パターンは brake_curve_ymulti の逆積分（数cm精度）。列車モデルと同じ0.01秒刻みで進めるので、
        開始点の誤差はその速度で0.01秒に進む距離（40km/hで約11cm）になる。歩の始めに既にパターンを越えていれば、すぐ制動する。
        """
        base = self.train.time_step_base
        n = int(dt / base)
        p = self.arrival_station["position"]
        braking = False
        for _ in range(n):
            if not braking and rsm.station_stop_distance_m(self.speed, p) >= (p - self.position) * 1000.0:
                braking = True
            self.train.step(Actions.deceleration if braking else Actions.coasting, base)

    # ---- 駅停車中 ----
    def _step_dwell(self, action):
        dt = CFG.DWELL_TIME_STEP
        # 発車可否は「このステップを終えた時点の停車経過」で判定する（forbidden_action と一致させる）。
        # ステップ後で見ないと、最短でも DWELL_MIN + 1 秒の停車になり標準停車30秒ちょうどが作れない。
        departable = (self.dwell_elapsed + dt) >= CFG.dwell_min(self.dwell_station_index)   # 山形はどの駅も DWELL_MIN
        # 【2026-10-22（v11）利用者の判断】強制発車はしない（以前は DWELL_MAX で強制発車）。想定を超えた停車は下で打ち切る
        forced = False
        action_enum = Actions(action)
        # 惰行は停車中禁止だが、万一渡された場合は待機として扱う（安全側）
        if action_enum == Actions.coasting:
            action_enum = Actions.deceleration
        self.executed_action = action_enum

        self._sync_forward(dt)
        self._sync_backward(dt)
        self.t += dt
        self.dwell_elapsed += dt

        self._update_notch_history(action_enum, dt)     # 【2026-10-09】記録の前に更新する（走行中と同じ）
        raw = self._build_raw_state(action_enum)
        llm_reward = self._evaluate(raw)
        reward = (llm_reward - 0.5) * (dt / self.base_time_step)

        depart = forced or (departable and action_enum == Actions.acceleration)
        if depart:
            self.departed_by_agent = not forced
            self.dwell_log[-1]["dwell"] = self.dwell_elapsed
            self.dwell_log[-1]["forced"] = forced
            self._leave_dwell()

        done = False
        # 人身事故＝運転見合わせ。駅に停車してから所定時間でテストケースを終了する。
        # 失敗ではない（指令に従って駅に留まったのが正しい結果）ため failed にはしない。
        if self.is_dwelling and self.dispatch_active:
            term = CFG.DISPATCH_TYPES[self.dispatch["type"]]["terminate_after_dwell"]
            if term is not None:
                if self._suspend_since is None:
                    # 停車開始と指令受信の遅いほうを起点にする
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
        """想定を超えて駅に止まり続けたらエピソードを打ち切る（2026-10-22 v11・利用者の判断。強制発車の代わり）。

        - 指令で長く止まる先行が、指令の時間＋DISPATCH_DWELL_JITTER_S＋DWELL_SUSPEND_SLACK_S を超えても当該駅にいる
          → 運転見合わせ（suspended。失敗ではない。学習の先行の停車はこの範囲の中なので、運転再開まで待つ列車は当たらない）
        - 塞ぐもののない間（先行がいない・次駅を発車済み）に待った時間が DWELL_MAX を超えた → 停滞（失敗）。
          指令で先行の運転再開を待った列車は、再開してから数える（再開の直後に打ち切らない）
        - どんな理由でも停車が DWELL_SUSPEND_S を超えた → 塞いでいれば運転見合わせ、塞いでいなければ停滞
        """
        blocked = self.fowerd_train is not None and self.forward_clear_remaining_time > 0.0
        if not blocked:
            self._dwell_unblocked_s += CFG.DWELL_TIME_STEP
        hold = (self.dispatch_active and self.dispatch_station_index == self.section + 1
                and CFG.DISPATCH_TYPES[self.dispatch["type"]]["hold_recommended"])
        expected = CFG.DISPATCH_TYPES[self.dispatch["type"]]["forward_dwell"] if hold else None
        if getattr(CFG, "DISPATCH_HIDE_DURATION", False):
            # 【2026-11-15 v23】指令の時間は使わない。先行が当該駅に DISPATCH_SUSPEND_FWD_S 止まっていたら運転見合わせ
            suspend = blocked and hold and self.forward_dwell_elapsed >= CFG.DISPATCH_SUSPEND_FWD_S
        else:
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

    # ------------------------------------------------------- 停車の出入り
    def _enter_dwell(self):
        """中間駅に到着した。停車フェーズへ遷移し、**次の区間を見る状態**に切り替える。

        停車中の判断対象は「次の駅間で機外停車するか」なので、到着した時点で
        arrival_station を次の駅へ進める（dist_to_next_station 等が次区間を指す）。
        """
        self.dwell_log.append({"station": self.arrival_station["name"],
                               "arrive_t": self.t, "dwell": None, "forced": False,
                               "stop_error_m": (self.position - self.arrival_station["position"]) * 1000.0})
        self.is_dwelling = True
        self.dwell_elapsed = 0.0
        self.dwell_station_index = self.section + 1
        self._dwell_unblocked_s = 0.0
        self.dwell_sched_arrive = self.sched_arrival[self.section + 1]
        # 位置を駅にぴったり据えて次区間の基準にする（数cmの残差が距離計算に混ざるのを防ぐ）
        self.train.set_states(0.0, self.arrival_station["position"])
        self.section += 1
        self.departure_station = self.stations[self.section]
        self.arrival_station = self.stations[self.section + 1]
        self.train.TARGET_STATION = self.arrival_station["position"]
        self._refresh_forward_times()
        self._last_speed_limit = max(self.train.current_speed_limit, self._last_speed_limit)

    def _leave_dwell(self):
        """発車する。加速フェーズ判定・停滞検出の基準を打ち直す。"""
        if (CFG.LINE == "tozai" and self.dwell_station_index == 0 and self.backward_train is not None
                and hasattr(self.backward_train, "ego_departed_origin")):
            self.backward_train.ego_departed_origin(self.t)      # 【2026-11-21】後続は自列車の出発から90秒より前に東陽町を出ない
        self.is_dwelling = False
        self.dwell_elapsed = 0.0
        self.section_start_t = self.t
        self.episode_start_t = self.t
        self._stall_check_t = self.t
        self._stall_check_pos = self.train.position
        self._stopped_free_since = None
        self._held_in_stop = False
        self._suspend_since = None    # 発車したら運転見合わせの計時はやり直す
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
        """到着とみなす駅の手前側[km]（ざっくり停止では広げる）。"""
        return CFG.ROUGH_STOP_WINDOW_BEFORE_KM if self.stop_mode == "rough" else CFG.STOP_WINDOW_BEFORE_KM

    def _in_stop_window(self):
        p = self.arrival_station["position"]
        return (self.position >= p - self.stop_window_before_km
                and self.position <= p + CFG.STOP_WINDOW_AFTER_KM
                and self.speed <= CFG.STOP_SPEED_KMH)

    def _departure_blocked(self):
        """発車した駅のホームで止まっているとき、今発車すると先行の停止限界で止まる（停車中の状況③と同じ: 先行クリア残時間 ＞
        停止限界到達時間）か。速度0から発車した場合の到達時間で見る（_build_raw_state の停車中の計算と同じ式）。"""
        if self.fowerd_train is None:
            return False
        clear = self.forward_clear_remaining_time
        if clear <= 0.0:
            return False
        pos, arr = self.position, self.arrival_station["position"]
        limit = self.current_speed_limit
        req = rsm.calculate_required_speed(0.0, pos, arr, max(self.remaining_time, 0.0), limit)
        reach = rsm.time_to_stop_limit(pos, arr, speed_limit=limit, v_cruise=req)
        return clear > reach

    def _check_failures(self):
        """走行中の失敗判定。`True` を返したらエピソード終了。"""
        # ① タイムオーバー（累積標準ダイヤ基準）
        if self.t >= CFG.total_scheduled_time() + CFG.TIME_OVER_MARGIN_S:
            self.failed = True
            self.fail_reason = "タイムオーバー"
            return True
        # ② 先行列車への異常接近（速度によらず距離で判定する）
        #    CBTC停止限界は先行の先頭から70m手前なので、そこに正しく停止するのは設計上の正解。
        #    40m まで詰めた時点で異常接近とする（30m の余裕を残す）。
        #    ※既存 environment2 は「停止したときだけ」判定していたため、
        #      駅に停車中の先行へ走行したまま突っ込むケースを検出できなかった。
        fp = self.fowerd_train_position
        if fp is not None and self.position >= fp - CFG.COLLISION_MARGIN_KM:
            self.failed = True
            self.fail_reason = "先行列車への異常接近"
            return True
        # ②' 【2026-11-26 利用者の依頼】制限速度超過（CFG.OVERSPEED_FAIL＝環境変数 YMULTI_OVERSPEED_FAIL=1 のときだけ）。
        #     走行中に制限速度を OVERSPEED_FAIL_TOL_KMH（+0.5km/h。v27 の「超えている」と同じ）より超えたら打ち切る。東西線は ATC が受け持つので見ない
        if CFG.OVERSPEED_FAIL and not self.is_dwelling and CFG.LINE != "tozai":
            lim = float(self.current_speed_limit)
            if lim > 0.0 and self.speed > lim + CFG.OVERSPEED_FAIL_TOL_KMH:
                self.failed = True
                self.fail_reason = CFG.OVERSPEED_FAIL_REASON
                return True
        # ③ オーバーラン
        if self.speed > 0.0 and self.position > self.arrival_station["position"] + CFG.STOP_WINDOW_AFTER_KM:
            self.failed = True
            self.fail_reason = "オーバーラン"
            return True
        # ④ 手前での停止（駅間停車）。ただし**CBTC現示に従って止まったのは正しい信号待ち**。
        #    発車直後の DEPART_GRACE_S 秒は 0km/h が正常なので判定しない。
        stopped_short = (self.speed <= CFG.STOP_SPEED_KMH
                         and self.t - self.section_start_t > DEPART_GRACE_S
                         and self.position < self.arrival_station["position"] - self.stop_window_before_km)
        # 【2026-10-21】信号に抑えられていたかを覚える（止まっている・ゆっくり動いている間に一度でも信号待ちになった）。
        # 開通後の猶予（15秒）はこの場合だけ。速く動いたら消す（駅に向けて制動して手前で止まった列車は5秒）
        if self.held_by_signal and self.speed <= HELD_RESET_SPEED_KMH:
            self._held_in_stop = True
        elif self.speed > HELD_RESET_SPEED_KMH:
            self._held_in_stop = False
        at_departure = (self.position - self.departure_station["position"]) * 1000.0 <= DEPART_PLATFORM_M
        if stopped_short and at_departure and not self.held_by_signal:
            if self._departure_blocked():
                # 先行が次駅を出ていない。ホームに留まるのが正しいので打ち切らない（停滞の計時もしない）
                self._stopped_free_since = None
                self._stall_check_t = self.t
                self._stall_check_pos = self.position
                return False
            if self._stopped_free_since is None:
                self._stopped_free_since = self.t
            if self.t - self._stopped_free_since > STOP_SHORT_GRACE_S:
                self.failed = True
                self.fail_reason = "停滞（発車した駅から走り出さない）"
                return True
            return False
        if stopped_short and not self.held_by_signal:
            if self._stopped_free_since is None:
                self._stopped_free_since = self.t          # 現示が開いた／元から信号待ちではない
            grace = SIGNAL_CLEAR_GRACE_S if getattr(self, "_held_in_stop", False) else STOP_SHORT_GRACE_S
            if self.t - self._stopped_free_since > grace:
                self.failed = True
                self.fail_reason = "駅間停車（駅の手前で停止）"
                return True
        else:
            self._stopped_free_since = None
        # ⑤ 停滞（ちんたら運転）検出
        # CBTC現示に抑えられている間は前進できないのが正しいので、判定窓を伸ばさず
        # チェックポイントを打ち直し続ける。こうしないと信号待ちの時間が「前進していない時間」
        # として蓄積し、現示が開いた直後に停滞と誤判定される。
        if self.held_by_signal:
            self._stall_check_t = self.t
            self._stall_check_pos = self.position
            return False
        near = self.station_remaining_distance <= 0.4
        window = 10.0 if near else 30.0
        in_final = self.station_remaining_distance <= 0.02
        if self.t - self._stall_check_t >= window:
            progress = self.position - self._stall_check_pos
            min_progress = 0.005 if near else 0.025
            hit = (progress < min_progress) if not in_final else False
            self._stall_check_t = self.t
            self._stall_check_pos = self.position
            if hit:
                self.failed = True
                self.fail_reason = "停滞（ちんたら運転）"
                return True
        return False

    # ------------------------------------------------------------ 報酬の評価
    def _evaluate(self, raw):
        """生の状態辞書 → 0.0〜1.0 の評価値。モードもここで確定する。"""
        self.current_mode = rf.decide_mode(raw)
        raw["mode"] = self.current_mode
        value = 0.5
        if self.reward_mode == "nn" and self.reward_predictor is not None:
            try:
                value = self.reward_predictor.predict_reward(raw)
            except Exception as e:
                print(f"[推論エラー] {e}")
                value = 0.5
        else:
            import rule_reward_ymulti as rr
            value = rr.evaluate(raw)
        value = max(0.0, min(1.0, float(value)))
        self.last_llm_reward = value
        return value

    # ------------------------------------------------- 生の状態辞書（正準）
    def _sync_backward(self, dt):
        """後続列車を1ステップ進める。自列車を先行として見るCBTC制御で追従する。"""
        if self.backward_train is None:
            return
        # 停車中の駅は `departure_station`。`_enter_dwell()` が arrival_station を
        # **次の駅へ進める**ので、arrival_station を渡すと後続が1駅先を見てしまう。
        self.backward_train.step(
            dt, self.train.position,
            self.departure_station["position"] if self.is_dwelling else None,
            self.dwell_elapsed if self.is_dwelling else 0.0)

    # ------------------------------------------------------- 途中開始（apex_ymulti_split の B案）
    @staticmethod
    def _shared_objects(d):
        """保存・復元で**複製しない**オブジェクト（読み取り専用なので共有してよい）。

        報酬NN（TensorFlowのモデルを含み複製できない）、路線データ、先行列車の走行表など。
        `d` は環境の `__dict__` か、それを保存したもの。
        """
        objs = [d.get("reward_predictor"), d.get("lookup"), d.get("v_std_table"),
                d.get("headway_table"), d.get("_csv_cache"), d.get("stations"),
                d.get("sched_arrival"), d.get("sched_departure"), d.get("fowerd_train_controls")]
        for k in ("train", "fowerd_train"):
            t = d.get(k)
            if t is not None:
                objs.append(t.track)
        b = d.get("backward_train")
        if b is not None:
            objs.append(b.train.track)
        return [o for o in objs if o is not None]

    def snapshot(self):
        """この瞬間の環境（自列車・先行列車・後続列車・時刻・遅延・停車状態・指令）を丸ごと保存する。

        区間の途中や駅停車から学習を始めるときに使う。**先行・後続は前の区間や停車で
        実際に進んだ位置・速度のまま**残るので、作り物の初期条件にならない。
        """
        memo = {id(o): o for o in self._shared_objects(self.__dict__)}
        return copy.deepcopy(self.__dict__, memo)

    def restore(self, snap):
        """`snapshot()` で保存した状態に戻す。同じ保存から何度でも再開できる（毎回複製する）。"""
        memo = {id(o): o for o in self._shared_objects(snap)}
        state = copy.deepcopy(snap, memo)
        # 報酬NNは保存時と同じものを使う（復元先の環境が持っているものを優先）
        state["reward_predictor"] = self.reward_predictor
        # 観測の形も復元先の環境のまま（2026-10-23）
        state["long_dwell_obs"] = getattr(self, "long_dwell_obs", False)
        state["num_states"] = getattr(self, "num_states", self.NUM_STATES)
        state["tt_obs"] = getattr(self, "tt_obs", False)          # 【2026-12-10】時刻表の観測（東西線だけ。山形はいつも False）
        self.__dict__.update(state)
        return self.normalized_state

    def _backward_time_to_ego(self):
        """後続列車の先頭が自列車のCBTC停止限界に達するまでの時間[秒]。

        「後続が接近している」＝駅に留まると後続を駅の手前で止めることになる、を表す量。
        後続が止まっている場合は残りの停車時間を足す（発車してから走り出すため）。
        """
        b = self.backward_train
        if b is None:
            return 600.0
        # 自列車の最後尾から50m手前（＝先頭から70m手前）が後続の停止限界
        gap_km = (self.train.position - CFG.CBTC_HEAD_MARGIN_KM) - b.position
        if CFG.LINE == "tozai" and not b.departed:
            # 【2026-11-21】東陽町（始発駅）を出る前の後続は、ホームで発車を待っている（自列車のすぐ後ろにはいない）
            v = 25.0 / 3.6
            return min(600.0, max(gap_km, 0.0) * 1000.0 / v + b.remaining_hold_s())
        if gap_km <= 0.0:
            return 0.0
        v = max(b.speed, 1.0) / 3.6                      # 停止中は徐行相当で見積もる
        t = gap_km * 1000.0 / v + b.remaining_hold_s()
        return min(600.0, t)

    def _backward_info(self):
        if self.backward_train is None:
            return "後続列車なし"
        return self.backward_train.info_text(self.train.position)

    def _build_raw_state(self, action_enum):
        """`reward_features_ymulti.RAW_COLS` と同じキーを持つ生の状態辞書を作る。

        1ステップにつき1度だけ作り、報酬推論・観測ベクトル・CSV出力で使い回す
        （既存 environment2 は required_speed 系を報酬側と観測側で二重に計算していた）。
        """
        pos = self.position
        v = self.speed
        arr = self.arrival_station["position"]
        dist_km = arr - pos
        limit = self.current_speed_limit
        signal = self.cbtc_signal_speed
        grade = self.lookup.grade(pos)
        tozai = CFG.LINE == "tozai"
        if tozai:
            # 【2026-11-20 東西線】信号の速さは ATC の先読みの線と CBTC の低い方（どちらが効いているかは atc_signal_speed・cbtc_signal_speed に分けて持つ）。
            # ATC 現示は駅間で変わるので、必要速度などの「出してよい速さ」には残りの区間の最高の現示を使う（10/24 の environment_tozai と同じ）
            atc_sig, cbtc_sig = self.atc_signal_speed, signal
            signal = min(atc_sig, cbtc_sig)
            limit_calc = rsm.max_limit_between(pos, arr)
        else:
            limit_calc = limit

        rem_time = self.remaining_time
        clear_remaining = self.forward_clear_remaining_time

        if self.is_dwelling:
            # 停車中は自列車が止まっているので、走行系の指標は「発車直後の状況」を表す値にする
            req = rsm.calculate_required_speed(0.0, pos, arr, max(rem_time, 0.0), limit_calc)
            target_ns = rsm.calculate_no_stop_target_speed(0.0, pos, arr, max(rem_time, 0.0),
                                                          clear_remaining, limit_calc)
            req_stop = 0.0
            coast_ok, coast_v = 1.0, 0.0
            reach = rsm.time_to_stop_limit(pos, arr, speed_limit=limit_calc, v_cruise=req)
            sfs = rsm.signal_free_speed(pos, 0.0, arr, clear_remaining, limit_calc)
        else:
            req = rsm.calculate_required_speed(v, pos, arr, rem_time, limit_calc)
            target_ns = rsm.calculate_no_stop_target_speed(v, pos, arr, rem_time,
                                                          clear_remaining, limit_calc)
            req_stop = rsm.station_stop_distance_m(v, arr)
            ok, coast_v = rsm.coast_probe(pos, v, arr)   # 到達可否と到達速度を1回の積分で得る
            coast_ok = 1.0 if ok else 0.0
            reach = 0.0
            sfs = rsm.signal_free_speed(pos, v, arr, clear_remaining, limit_calc)

        v_std = self.v_std_table.v_std(self.section, pos)

        # --- 実効停止点までの距離[m]（先行がいなければ駅まで） ---
        fp = self.fowerd_train_position
        if fp is None:
            dist_stop_limit = dist_km * 1000.0
        else:
            dist_stop_limit = (fp - CFG.CBTC_HEAD_MARGIN_KM - pos) * 1000.0

        # --- 後続列車と列車間隔 ---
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
        # 駅ごとの停車の駅（停車中はその駅、走行中は次駅）
        st_k = self.dwell_station_index if (self.is_dwelling and self.dwell_station_index is not None) else self.section + 1

        raw = {
            "run_id": "",
            "time": self.t,
            "section": self.section,
            "position": pos,
            "phase": self._phase_str(),
            "current_notch": self._notch_str(action_enum),
            "holding_time": self.holding_time,
            "prev_notch": self._prev_notch_str(),
            "prev_notch_duration": self.prev_notch_duration,
            "current_speed": v,
            "speed_limit": limit,
            "signal_speed": signal,
            "required_speed": req,
            "target_speed_no_stop": target_ns,
            # 現示回避速度。**どんな速度でも現示に当たる場合は None**（＝「なし」）。
            "signal_free_speed": sfs,
            "v_std": v_std,
            "v_std_deviation": v - v_std,
            "dist_to_next_station": dist_km * 1000.0,
            "time_to_next_station": max(0.0, rem_time),
            "req_stop_dist": req_stop,
            "delta_stop": dist_km * 1000.0 - req_stop,
            # 実効停止点＝駅とCBTC停止限界の手前側。先行が次駅に在線している間は
            # 駅より手前に止まらなければならないので、制動開始の判定はこちらを見る。
            "dist_to_stop_limit": dist_stop_limit,
            "delta_stop_eff": min(dist_km * 1000.0, dist_stop_limit) - req_stop,
            "current_gradient": grade,
            "coast_accel": rsm.coast_accel(pos, v),
            "power_accel": rsm.power_accel(pos, v),
            "next_limit_info": self._next_limit_info(),
            "next_gradient_info": self._next_gradient_info(),
            "coast_reachable": coast_ok,
            "coast_arrival_speed": coast_v,
            "delay": max(0.0, -rem_time),
            "total_delay": self.total_delay,
            "stations_remaining": self.n_sections - self.section,
            "total_remaining_distance": (self.stations[-1]["position"] - pos) * 1000.0,
            "total_remaining_time": CFG.total_scheduled_time() - self.t,
            # 【2026-11-20】「2駅先まで（終着が近ければ終着まで）」の残り。報酬NN の特徴量と DQN の観測39・40 はこちらを使う
            # （駅を増やしても学習した範囲の値になる。今の2区間では2駅先＝終着なので上の3つと同じ値）
            "horizon_stations": min(self.n_sections - self.section, CFG.HORIZON_STATIONS),
            "horizon_remaining_distance": (self.stations[CFG.horizon_station(self.section)]["position"] - pos) * 1000.0,
            "horizon_remaining_time": self.sched_arrival[CFG.horizon_station(self.section)] - self.t,
            # 次駅の定刻（到着）までの残り（0で切らない。負なら定刻を過ぎている）。規則の time_to_next_station_signed が使う。
            # 古い行で終着までの残りから戻していた計算と同じ順で計算する（今の2区間で値が1つも変わらないように）
            "next_arrival_remaining": ((CFG.total_scheduled_time() - self.t)
                                       - (CFG.total_scheduled_time() - self.sched_arrival[min(self.section + 1, self.n_sections)])),
            "is_dwelling": 1.0 if self.is_dwelling else 0.0,
            "dwell_elapsed": self.dwell_elapsed if self.is_dwelling else 0.0,
            "dwell_min": CFG.dwell_min(st_k),          # 山形はどの駅も DWELL_MIN・STD_DWELL
            "dwell_max": CFG.DWELL_MAX,
            "dwell_over_std": max(0.0, self.dwell_elapsed - CFG.std_dwell(st_k)) if self.is_dwelling else 0.0,
            "time_to_stop_limit": reach,
            # 【2026-10-20 v8】ダイヤの発車時刻（標準運転時分＋標準停車時間の通算時刻）までの残り。正なら今発車すると早発
            "sched_dep_remaining": ((self.sched_departure[self.dwell_station_index] - self.t)
                                    if (self.is_dwelling and self.dwell_station_index is not None
                                        and self.sched_departure[self.dwell_station_index] is not None) else 0.0),
            "forward_info": self._forward_info(),
            "forward_train_delay": self.forward_train_delay,
            "standard_headway": self.headway if self.headway is not None else 0.0,
            "forward_clear_remaining_time": clear_remaining,
            "forward_observed_delay": self.forward_observed_delay,
            "forward_dwell_elapsed": self.forward_dwell_elapsed,
            "forward_departed_next": self.forward_departed_next,
            "backward_info": self._backward_info(),
            "backward_train_delay": b_delay,   # 後続の出発遅延[秒]（先行の forward_train_delay と対称）
            "backward_dwell_elapsed": b_dwell,
            "backward_departed": b_departed,
            "backward_time_to_ego": b_reach,
            "headway_forward": hf,
            "headway_backward": hb,
            "headway_std_imbalance": h_std,
            "headway_deviation": h_dev,
            "dispatch_info": self.dispatch_info,
            "dispatch_type": self.dispatch_type,
            "dispatch_station_ahead": self.dispatch_station_ahead,
            "dispatch_elapsed": self.dispatch_elapsed,
            "dispatch_expected_dwell": self.dispatch_expected_dwell,
            # 【2026-10-23 v12】エピソードの終わり。失敗した歩だけ "失敗: <理由>"（_mark_failure が書く）。
            # fail_avoidable は評価用CSVを作るときだけ埋める（ほかのノッチなら失敗を避けられたか）
            "episode_result": "",
            "fail_avoidable": "",
            "mode": "",
            "reward": "",
            "reason": "",
        }
        # 【2026-10-30 v16・利用者の判断】駅間停車の見込み（fc_* の列）を生の状態の値から計算して書き、現示回避速度（signal_free_speed）を
        # 見込みの「止められない速度の上限」に置き換える（v15 までの値は signal_free_speed_v15）。学習データの行と同じ関数で計算する
        if tozai:
            # 【2026-11-20 東西線の列】ATC の先読みの線・CBTC の指示速度・この駅の標準停車・標準運転曲線のノッチ（駅停車中は空）
            raw["atc_signal_speed"] = atc_sig
            raw["cbtc_signal_speed"] = cbtc_sig
            raw["dwell_std"] = CFG.std_dwell(st_k)
            raw["std_notch"] = "" if self.is_dwelling else self.v_std_table.notch_ja(self.section, pos)
            # 先行が自列車の次駅をダイヤどおりに発車する時刻までの残り[秒]（先行がいない・次駅を発車済みなら0）。駅間停車の見込みが使う
            raw["forward_sched_dep_remaining"] = self.forward_sched_dep_remaining
            # 先行の自列車の次駅での停車の見込みの基準（その駅の標準停車とダイヤの発車時刻まで待つ分の長い方）。停車の延び（遅延）はこれを過ぎた分
            raw["forward_base_dwell"] = self._forward_base_dwell(self.section + 1)
            # 【2026-11-21 利用者の判断】東陽町（始発駅）の最小の出発間隔（先行の出発から90秒）までの残り（始発駅に停車中で先行がいるときだけ。ほかは空）・
            # この時間帯の標準の到着間隔（前後の列車間隔をそろえる基準。LLM に渡す）
            oi = self.origin_interval_remaining()
            raw["origin_interval_remaining"] = "" if oi is None else oi
            raw["standard_arrival_interval"] = float(CFG.STD_DEPARTURE_INTERVAL)
        SF.upgrade_row_v16(raw)
        # 【2026-11-02 v17・利用者の判断（案1）】団子運転の帯を先行の状態で続ける（fc_band_* の列）
        self._apply_band(raw)
        self.last_raw_state = raw
        return raw

    def _apply_band(self, raw):
        """団子運転の帯を求めて生の状態の fc_band_* の列に書く（2026-11-02 v17・利用者の判断・設計メモ §10.75）。

        いったん帯に入ったら、先行が自列車の次駅を発車するまで（同じ駅間のあいだ）は、見込みが「抑えられない」に戻っても帯を続ける
        （上端は1秒に CFG.FC_BAND_RELAX_KMH ずつ緩める。stop_forecast_ymulti.band_next）。帯は1歩前の帯で決まるので環境が持つ。
        同じ時刻に作り直すとき（観測ベクトルの作り直しなど）は、1歩前の帯から求め直す（何度呼んでも同じ値になる）。駅停車中は帯なし。
        保存・復元（snapshot/restore）では _band・_band_prev も保存される。
        """
        cur = getattr(self, "_band", None)
        if cur is not None and abs(cur["t"] - self.t) < 1e-9:
            prev = getattr(self, "_band_prev", None)
        else:
            prev = cur
            self._band_prev = cur
        if self.is_dwelling:
            band = {"t": float(self.t), "section": self.section, "on": False, "top": None, "low": None, "risk": False}
        else:
            band = SF.band_next(raw, prev, self.t, self.section)
        self._band = band
        SF.write_band(raw, band)
        return band

    def _mark_failure(self, raw):
        """失敗した歩の状態に失敗の理由を書き、その状態で評価し直した値を返す（2026-10-23 v12・利用者の判断）。

        失敗は LLM が評価する（報酬NNは episode_result から作る特徴量で失敗を知る）。この列を知らない旧い報酬NNでは値は変わらない。
        """
        raw["episode_result"] = CFG.FAIL_PREFIX + str(self.fail_reason)
        return self._evaluate(raw)

    # ------------------------------------------------------- 文字列ヘルパー
    def _phase_str(self):
        if self.is_dwelling:
            return "駅停車中（発車判断）"
        if self.station_remaining_distance * 1000.0 <= 10.0 and self.speed <= 0.5:
            return "駅停車完了（速度0km/h）"
        if self.t - self.section_start_t <= 20.0:
            return "駅出発直後の加速フェーズ（20秒以内）"
        if self.station_remaining_distance <= 0.4:
            return "次駅への減速フェーズ（駅手前400m以内）"
        if CFG.LINE == "tozai":
            # 【2026-11-20 東西線】ATC 現示が下がる手前も巡航として評価する（山形の規則の多くは巡航だけを見る。10/24 の下書きでも
            # 「制限速度区間に接近中」は巡航と同じ規則）。現示の線の近くの制動は規則 T1、次の現示は next_limit_info に出る
            return "巡航フェーズ（駅間走行中）"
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
            return f"{int(secs[0]['distance']*1000)}m先に制限速度{int(secs[1]['speed_limit'])}km/h"
        return "この先制限速度なし"

    def _next_gradient_info(self):
        grades = self.train.front_grades
        if len(grades) > 1 and grades[0]["distance"] <= 0.5:
            cur = grades[0]["grade"]
            nxt = grades[1]["grade"]
            d = int(grades[0]["distance"] * 1000)
            if nxt != 0:
                return f"{d}m先に{'上り' if nxt > 0 else '下り'}勾配{abs(nxt)}‰あり"
            if cur != 0:
                return f"{d}m先で{'上り' if cur > 0 else '下り'}勾配{abs(cur)}‰が終わり平坦になる"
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
        """制御周期[秒]。駅に近づくほど細かくする（**3段階**・設計メモ §10.15）。

        従来は「駅手前100m以内は一律0.1秒」だったが、複数駅間では駅接近が2回になり
        **全訪問の6割が0.1秒刻み**になっていた。0.1秒刻みでは
        ①1決定あたりの報酬が ×0.1 に縮む ②ノッチを5秒保持するのに50回連続で
        同じ行動を選ぶ必要がある、ため、ノコギリ運転から抜け出せない
        （実測: 駅手前100mでノッチ保持が5秒以上の割合は0%・平均1.1秒。
         単一区間の apex2 は駅接近が1回かつ終端で、巡航を32本のノッチ・保持5秒以上91%で走れていた）。

        0.1秒の分解能が要るのは停止直前だけなので、中間に0.5秒の段を入れて
        意思決定回数を半減させる。制動開始の分解能は0.5秒（50km/hで約7m）になるが、
        最終20m以内は0.1秒のままなので停止精度は保てる。

        【2026-09-13】当初は0.5秒の段に「25km/h超」の条件を付けていたが、
        DQNは100m地点を中央値23.6km/hで通過しており条件を満たす行が0.9%しか無く、
        実際に0.5秒になったのは走行行の1.2%だった。距離だけの条件に改めた。
        併せて、信号抑止で停止している間は停車中と同じ1.0秒にする（案E）。

        **報酬と割引はこの dt に自動で追随する**（`reward *= dt/base_time_step`、
        Actor の `gamma ** (env.time_step / time_step)`）ので、実時間あたりの整合は保たれる。
        """
        if self.is_dwelling:
            return CFG.DWELL_TIME_STEP
        # 【案E】信号に抑えられて停止している間は「待っているだけ」で、
        # 0.1秒刻みで刻む意味が無い。停車中と同じ粗さにする。
        if self.speed < CFG.SIGNAL_HOLD_SPEED and self.held_by_signal:
            return CFG.DWELL_TIME_STEP
        # 【2026-10-16】ざっくり停止では駅手前でも細かくしない（停止位置の精度は学習のあとに TASC で補正する）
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
        """次駅の標準到着時刻までの残り時間[秒]（通算ダイヤ基準）。負なら遅延。"""
        return self.sched_arrival[self.section + 1] - self.t

    @property
    def total_delay(self):
        """現在位置・停車経過に対する標準ダイヤからの遅延[秒]（0以上）。"""
        if self.is_dwelling:
            std = self.dwell_sched_arrive + min(self.dwell_elapsed, CFG.std_dwell(self.dwell_station_index))
        else:
            std = self.sched_departure[self.section] + \
                self.v_std_table.t_std(self.section, self.position)
        return max(0.0, self.t - std)

    @property
    def current_speed_limit(self):
        lim = self.train.current_speed_limit
        if lim <= 0.0:
            # 駅を数cm過走すると front_sections が空になり0を返すためフォールバックする
            return self._last_speed_limit
        self._last_speed_limit = lim
        return lim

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
        """CBTC現示に抑えられて停止している（＝正しい信号待ち）状態か。

        停止限界は先行の先頭から `CBTC_HEAD_MARGIN_KM`（70m）手前なので、
        そこに停止した列車は先行の先頭から70m後方にいる。判定には少し余裕を見て120mとする。
        現示そのものが0付近の場合も信号待ちとみなす。

        ※既存 environment2 は「先行の100m手前」を境にしていたが、列車長20mを織り込むと
          停止限界が70mになり、正しく停止した列車が先行の前進とともに100mの外へ出て
          「駅間停車」と誤判定されていた（実測: 先行が30m進んだ瞬間に失敗扱い）。
        """
        fp = self.fowerd_train_position
        if fp is None:
            return False
        if self.fowerd_train_remaining_distance <= CFG.CBTC_HEAD_MARGIN_KM + 0.05:
            return True
        return self.cbtc_signal_speed <= 1.0

    @property
    def atc_signal_speed(self):
        """ATC の先読みの線[km/h]（東西線。現示が下がる地点の手前は新しい現示まで常用制動で落とせる速さ）。山形は使わない"""
        return rsm.atc_pattern_speed(self.position)

    @property
    def cbtc_signal_speed(self):
        """CBTC指示速度[km/h]（停止限界＝先行の先頭から70m手前。列車長20mを織り込む）"""
        return rsm.cbtc_signal_speed(self.position, self.fowerd_train_position,
                                     self.current_speed_limit)

    @property
    def forward_clear_remaining_time(self):
        """先行が自列車の次駅を発車するまでの残り秒数[s]（因果的・観測情報のみ・0以上）。"""
        if self.fowerd_train is None or self.forward_arrive_time is None:
            return 0.0
        tau = self._forward_csv_time
        if self.forward_depart_time is not None and tau >= self.forward_depart_time:
            return 0.0
        base = self._forward_base_dwell(self.section + 1)  # 次駅の標準停車（山形はどの駅も STD_DWELL。東西線はダイヤ待ちを含む）
        if CFG.LINE == "tozai":
            assumed = base + DELAYED_DWELL_EXTRA_S if self.forward_train_delay >= DELAY_DWELL_THRESHOLD_S else base
        else:
            assumed = (ASSUMED_DELAYED_DWELL_S
                       if self.forward_train_delay >= DELAY_DWELL_THRESHOLD_S else CFG.STD_DWELL)
        # (C) 指令交信: 当該駅が自列車の次駅なら、指令が示す停車時間を想定に反映する。
        #     観測遅延（実際に標準を超えて停まっているのを見る）より**早く**知れるのが指令の価値であり、
        #     発車判断を因果的に成立させる唯一の経路になる。
        if self.dispatch_active and self.dispatch_station_index == self.section + 1:
            assumed = max(assumed, self.dispatch_expected_dwell)
        elapsed = tau - self.forward_arrive_time
        if elapsed >= base:
            # 【2026-10-22 A案】見込み（標準停車・遅延時の想定・指令の停車時間）を超えて止まっている分は、
            # 超えた時間と同じくらいはまだ続くと見込む（最低15秒）。以前は「標準停車からの超過＋15秒」で、
            # 予告のない長い停車でもクリア残が15秒に張り付き「まもなく発車」とみなされていた（設計メモ §10.48）。
            # 見込みの内側（指令の5分の途中など）では、見込みの残りと15秒の大きい方（以前と同じ）。
            # 標準停車がちょうど終わる歩（超過0秒）も含める（以前はこの1歩だけクリア残が0＝発車済みと同じ値になった）
            over = elapsed - assumed
            assumed = max(assumed, elapsed + CFG.expected_remaining_overstay(max(over, 0.0)))
        return max(0.0, self.forward_arrive_time + assumed - tau)

    @property
    def forward_observed_delay(self):
        """先行が自列車の次駅で標準停車(30秒)を超えて停車している観測遅延[秒]（0以上）。"""
        if self.fowerd_train is None or self.forward_arrive_time is None:
            return 0.0
        tau = self._forward_csv_time
        if self.forward_depart_time is not None and tau >= self.forward_depart_time:
            return 0.0
        if tau < self.forward_arrive_time:
            return 0.0
        return max(0.0, tau - (self.forward_arrive_time + self._forward_base_dwell(self.section + 1)))

    @property
    def forward_sched_dep_remaining(self):
        """【2026-11-20 東西線】先行が自列車の次駅をダイヤどおりに発車する時刻までの残り[秒]（先行がいない・次駅を発車済み・山形は0）"""
        if self.fowerd_train is None or CFG.LINE != "tozai" or self.forward_departed_next == "発車済み":
            return 0.0
        sd = self._forward_sched_dep_csv(self.section + 1)
        return 0.0 if sd is None else max(0.0, sd - self._forward_csv_time)

    @property
    def forward_dwell_elapsed(self):
        """先行が自列車の次駅に停車してからの経過時間[秒]（0以上）。"""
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
        """先行が自列車の次駅を発車してからの秒（先行が運転を再開してからの秒。まだ発車していない・先行がいなければ0。2026-10-23）。"""
        if self.fowerd_train is None or self.forward_depart_time is None:
            return 0.0
        return max(0.0, self._forward_csv_time - self.forward_depart_time)

    # ------------------------------------------------------------ 行動の制約
    @property
    def forbidden_action(self):
        """[惰行, 力行, 制動] の禁止フラグ。**同時に3つ禁止してはならない**
        （masked_qs が全て −inf になり argmax が壊れる）。"""
        coasting = acceleration = deceleration = False
        if self.is_dwelling:
            # 停車中は「発車（力行）／待機（制動）」の2択。惰行は常に禁止する。
            coasting = True
            if self.dwell_elapsed + CFG.DWELL_TIME_STEP < CFG.dwell_min(self.dwell_station_index):
                acceleration = True        # 最低停車時間まで発車できない（待機のみ）
            # 【2026-10-22（v11）】最大停車での強制発車（待機の禁止）はやめた。想定を超えた停車は _step_dwell で打ち切る
            return np.array([coasting, acceleration, deceleration])

        # 走行中
        if self.speed > self.current_speed_limit:
            acceleration = True            # 制限超過時は力行のみ禁止（惰行は許可）
        fp = self.fowerd_train_position
        if fp is not None and self.position > fp:
            acceleration = True            # 先行を追い越した＝衝突域。安全側で惰行も禁止
            coasting = True
        # **走行中の追突を構造的に防ぐCBTC行動制限**（1ステップ先読み）。
        # 駅に到着することより信号現示の順守が優先されるため、
        # 停止限界の手前で止まれなくなるノッチは選ばせない。制動は常に許可する。
        no_power, no_coast = self._cbtc_forbid()
        acceleration = acceleration or no_power
        coasting = coasting or no_coast
        # **停止位置のオーバーランを構造的に防ぐ**（CBTCと同じ1ステップ先読み）。
        # 駅を通過してしまうと物理的に取り返せないので、追突と同じ扱いにする。
        s_power, s_coast = self._station_forbid()
        acceleration = acceleration or s_power
        coasting = coasting or s_coast
        if CFG.LINE == "tozai":
            # 【2026-11-20 東西線】ATC 現示を超えない（1歩先読み。CBTC・駅と同じ「禁止」。10/24 の environment_tozai._atc_forbid と同じ）
            a_power, a_coast = self._atc_forbid()
            acceleration = acceleration or a_power
            coasting = coasting or a_coast
        return np.array([coasting, acceleration, deceleration])

    def _atc_forbid(self):
        """ATC 現示を超えないための行動制限（東西線・1歩先読み）。1歩進めた先で ATC の先読みの線
        （required_speed_tozai.atc_pattern_speed。現示が下がる地点の手前は、新しい現示まで常用制動で落とせる速さ）を
        ATC_GUARD_KMH より超える力行・惰行を禁止する。線の下にいれば制動で必ず間に合う。戻り値: (力行禁止, 惰行禁止)"""
        dt = self.time_step
        v, x = self.speed, self.position
        out = []
        for acc in (rsm.power_accel(x, v), rsm.coast_accel(x, v)):
            v2 = max(0.0, v + acc * dt)
            x2 = x + ((v + v2) / 2.0 / 3600.0) * dt
            out.append(v2 > rsm.atc_pattern_speed(x2) + CFG.ATC_GUARD_KMH)
        return out[0], out[1]

    def _station_forbid(self):
        """停止窓を越えないための行動制限（1ステップ先読み・設計メモ §10.16）。

        「そのノッチを1ステップ選んだ後、なお駅の停止窓（+STOP_WINDOW_AFTER_KM）の
        内側に止まれるか」を判定し、止まれない力行・惰行を禁止する。制動は常に許可。
        停止距離は `brake_curve_ymulti` の逆積分（数cm精度）を使う。

        戻り値: (力行禁止, 惰行禁止)
        """
        p = self.arrival_station["position"]
        limit = p + CFG.STOP_WINDOW_AFTER_KM      # 自列車の先頭が越えてはならない点[km]
        if self.position >= limit:
            return True, True                     # 既に越えている。制動のみ
        dt = self.time_step
        v, x = self.speed, self.position
        out = []
        for acc in (rsm.power_accel(x, v), rsm.coast_accel(x, v)):
            v2 = max(0.0, v + acc * dt)
            x2 = x + ((v + v2) / 2.0 / 3600.0) * dt
            need = rsm.station_stop_distance_m(v2, p) / 1000.0
            out.append((limit - x2) - need <= CFG.STATION_GUARD_KM)
        return out[0], out[1]

    def _cbtc_forbid(self):
        """CBTC停止限界を越えないための行動制限（1ステップ先読み）。

        「そのノッチを1ステップ選んだ後、なお停止限界の手前で止まれるか」を判定し、
        止まれない力行・惰行を禁止する。先行列車は**前進しない**と仮定する（安全側）。
        停止距離の推定は現在地点の勾配・曲線を一定とみなす近似なので、
        `CFG.CBTC_GUARD_KM` の余裕を持たせる。

        戻り値: (力行禁止, 惰行禁止)
        """
        fp = self.fowerd_train_position
        if fp is None:
            return False, False
        limit = fp - CFG.CBTC_HEAD_MARGIN_KM      # 自列車の先頭が越えてはならない点[km]
        dt = self.time_step
        v, x = self.speed, self.position
        out = []
        for acc in (rsm.power_accel(x, v), rsm.coast_accel(x, v)):
            v2 = max(0.0, v + acc * dt)
            x2 = x + ((v + v2) / 2.0 / 3600.0) * dt
            need = rsm.moving_stop_distance_m(v2, x2) / 1000.0
            out.append((limit - x2) - need <= CFG.CBTC_GUARD_KM)
        return out[0], out[1]

    # ------------------------------------------------------------ 観測ベクトル
    @property
    def normalized_state(self):
        """DQN観測ベクトル（59次元。2026-10-20 v8 で58→59）。各値はおおむね 0〜1 または −1〜1 に正規化する。

        【2026-09-29 追加（51-58）】現示回避速度・実効停止余裕・後続列車・車間の偏り。
        報酬側（プロンプトと報酬NN）がこれらで評価するようになったため、
        観測に無いと方策が「なぜ減点されたか」を区別できない。
        """
        raw = getattr(self, "last_raw_state", None)
        if raw is None or abs(raw["time"] - self.t) > 1e-9:
            # reset 直後や発車直後は最新の生状態がまだ無いので作る
            raw = self._build_raw_state(self.pre_action)

        v = self.speed
        arr = self.arrival_station["position"]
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
            # --- 自列車の走行状態（1-8） ---
            v / 80.0,
            (max(dist, -0.5) + 0.5) / 3.0,
            (max(min(dist, 0.2), -0.05) + 0.05) * 4.0,
            np.clip(self.remaining_time / 200.0, -1.0, 1.5),
            min(self.holding_time, 30.0) / 30.0,
            pre_c, pre_a, pre_d,
            # --- 速度の基準（9-14） ---
            self.current_speed_limit / 80.0,
            raw["signal_speed"] / 80.0,
            raw["required_speed"] / 80.0,
            raw["target_speed_no_stop"] / 80.0,
            raw["v_std"] / 80.0,
            np.clip(raw["v_std_deviation"] / 20.0, -1.0, 1.0),
            # --- 停止余裕（15-16） ---
            min(req_stop_km, 1.0),
            np.clip(margin_stop, -0.5, 1.5) / 1.5,
            # --- フェーズone-hot（17-22） ---
            1.0 if phase == "駅停車中（発車判断）" else 0.0,
            1.0 if phase == "駅出発直後の加速フェーズ（20秒以内）" else 0.0,
            1.0 if phase == "巡航フェーズ（駅間走行中）" else 0.0,
            1.0 if phase == "制限速度区間に接近中（500m以内に制限区間在り）" else 0.0,
            1.0 if phase == "次駅への減速フェーズ（駅手前400m以内）" else 0.0,
            1.0 if phase == "駅停車完了（速度0km/h）" else 0.0,
            # --- 勾配・惰行到達可能性（23-28） ---
            np.clip(grade / 20.0, -1.0, 1.0),
            (next_grade_dist / 0.5) if next_grade_dist is not None else 1.0,
            np.clip((next_grade_val if next_grade_val is not None else grade) / 20.0, -1.0, 1.0),
            (next_limit_dist / 0.5) if next_limit_dist is not None else 1.0,
            (next_limit_val if next_limit_val is not None else self.current_speed_limit) / 80.0,
            raw["coast_reachable"],
            # --- 先行列車（29-33） ---
            (max(self.fowerd_train_remaining_distance, -0.5) + 0.5) / 3.0,
            f_speed / 80.0,
            min(raw["forward_clear_remaining_time"], 300.0) / 300.0,
            min(raw["forward_dwell_elapsed"], 300.0) / 300.0,
            1.0 if raw["forward_departed_next"] == "発車済み" else 0.0,
            # --- 駅停車・通算ダイヤ（34-40） ---
            1.0 if self.is_dwelling else 0.0,
            min(self.dwell_elapsed, CFG.DWELL_MAX) / CFG.DWELL_MAX,
            # 【2026-09-10 追加】報酬の「崖」と観測の解像度を一致させる2次元。
            # 停車中の報酬は標準停車30秒を境に 0.5 → 0.16 と段差になるのに、
            # 上の `dwell_elapsed/DWELL_MAX` では30秒付近の1秒が 0.0024 しか動かず
            # （29秒=0.0690 / 30秒=0.0714 / 31秒=0.0738）、崖の位置を表現できない。
            # 実測で先行なしでも90〜420秒の延発が残っていた一因（設計メモ §10.10）。
            min(max(raw["dwell_over_std"], 0.0), 120.0) / 120.0,   # 標準停車からの超過
            1.0 if (self.is_dwelling and self.dwell_elapsed >= CFG.dwell_min(self.dwell_station_index)) else 0.0,
            # 「先行クリア残時間 − 停止限界到達時間」。正なら今発車すると機外停車する見込み。
            np.clip(raw["forward_clear_remaining_time"] - raw["time_to_stop_limit"],
                    -200.0, 200.0) / 200.0,
            # 【2026-11-20】残りの区間数・残りの時間は「2駅先まで」（今の2区間では (n−区間)/n・終着までの時間と同じ値）
            min(self.n_sections - self.section, CFG.HORIZON_STATIONS) / float(CFG.HORIZON_STATIONS),
            np.clip(raw["horizon_remaining_time"] / 400.0, -1.0, 1.5),
            # --- 直前ノッチの継続時間（41） ---
            min(self.prev_notch_duration, 30.0) / 30.0,
            # --- 運転モード（42：hold_at_station を1次元で表す） ---
            mode_oh[CFG.MODE_INDEX["hold_at_station"]],
            # --- 指令交信（43-48：種別one-hot / 49-50：当該駅の位置関係） ---
            *dispatch_oh,
            1.0 if raw["dispatch_station_ahead"] == 1.0 else 0.0,   # 当該駅＝次駅
            1.0 if raw["dispatch_station_ahead"] >= 2.0 else 0.0,   # 当該駅＝2駅以上先
            # --- 現示回避速度（51-52） ---
            # 「なし」（どんな速度でも現示に当たる）は 0 と有無フラグ0で表す。
            (raw["signal_free_speed"] / 80.0) if raw["signal_free_speed"] is not None else 0.0,
            1.0 if raw["signal_free_speed"] is not None else 0.0,
            # --- 実効停止余裕（53）。駅とCBTC停止限界の手前側に対する余裕[km] ---
            np.clip(raw["delta_stop_eff"] / 1000.0, -0.5, 1.5) / 1.5,
            # --- 後続列車と車間の偏り（54-58） ---
            1.0 if "後続列車なし" not in str(raw["backward_info"]) else 0.0,
            np.clip(raw["headway_deviation"] / 300.0, -1.0, 1.0),
            min(raw["headway_backward"], 600.0) / 600.0,
            min(raw["backward_time_to_ego"], 600.0) / 600.0,
            min(raw["backward_train_delay"], 360.0) / 360.0,
            # --- ダイヤの発車時刻までの残り（59。2026-10-20 v8）。停車中だけ値を持つ。正なら今発車すると早発 ---
            # 末尾に足したので、58次元の旧い学習結果は先頭の58次元を使えば今までどおり読める
            np.clip((rf.sched_dep_remaining(raw) if CFG.LINE == "tozai" else raw["sched_dep_remaining"]) / 60.0, -1.0, 1.0),
        ], dtype=np.float32)
        if not getattr(self, "long_dwell_obs", False):
            return obs
        parts = [obs, self._long_dwell_obs(raw)]
        if getattr(self, "limit_obs", False):
            parts.append(self._limit_obs(raw))
            if getattr(self, "rule_obs", False):
                parts.append(self._rule_obs(raw))
                if getattr(self, "tt_obs", False):
                    parts.append(self._tt_obs(raw))
        return np.concatenate(parts).astype(np.float32)

    _TT_MIN_TIME = {}            # 【2026-12-10】区間ごとの最短の運転時分（発車から。_tt_min_time の控え）

    def _tt_min_time(self, sec):
        """区間 sec の最短の運転時分[秒]（駅を速度0で出て、ATC の先読みの線 −1km/h まで力行し続け、駅の制動曲線で止まる見積もり。
        required_speed の simulate_trip＝規則の必要な速度・天井と同じ見積もり。標準運転曲線の meta の min_time〔0.01秒刻み・1秒ごとの判断〕より数秒短い）"""
        key = (CFG.ROUTE, int(sec))
        if key not in self._TT_MIN_TIME:
            a, b = self.stations[int(sec)]["position"], self.stations[int(sec) + 1]["position"]
            t, _d, ok = rsm.simulate_trip(0.0, CFG.TT_OBS_FAST_KMH, a, b)
            self._TT_MIN_TIME[key] = float(t) if ok else float(CFG.RUNNING_TIMES[int(sec)])
        return self._TT_MIN_TIME[key]

    def _tt_obs(self, raw):
        """時刻表の観測（76〜85。東西線で tt_obs=True のときだけ。2026-12-10 利用者の依頼「時刻表に従って運行することを可能に」）。

        76 停車中: 発車してよい時刻（ダイヤの発車時刻。始発駅は先行の東陽町の出発＋90秒との遅い方＝rf.sched_dep_remaining・規則と同じ）までの残り
           ÷120（−1〜1.5。走行中0）。正なら今発車すると早発。観測59 は ±60秒で頭打ち（茅場町の停車70秒・始発駅の待ちを見分けられない）
        77 停車中: 時刻表の停車時間（最低停車＝遅れても縮めない）の残り ÷60（0〜1.5。走行中0）。マルチの乗降の延び（外乱）は入れない（前もって
           分からない。観測37 の「最低停車を満たしたか」が受け持つ）
        78 停車駅（走行中は次駅）の時刻表の停車時間 ÷60（0〜2）
        79 今の区間（停車中は次に走る区間）の時刻表の運転時分 ÷120（0〜2）
        80 その区間の余裕時分（運転時分 − 最短〔_tt_min_time〕）÷30（0〜2）。8時台は 東陽町→木場 約31秒・木場→門前仲町 約35秒・
           門前仲町→茅場町 約36秒・茅場町→日本橋 約10秒（設計図 §3.3「回復運転は回復できる区間だけ」）
        81 取り戻せる余地＝次駅の定刻までの残り −（今の位置・速度から最短で走ったときに次駅に着くまでの時間。停車中は時刻表の停車の残り＋区間の最短）
           ÷30（−2〜2）。正なら定刻に着ける余地、負ならこの区間では取り戻せない遅れ
        82 予定の列車間隔（マルチは planned_interval〔ダイヤの前後の列車との間隔〕・単独はこの時間帯の標準の到着間隔）÷300（0〜1.5）
        83 先行の遅れ（forward_train_delay。先行が自列車の今の駅間の出発駅を出たときの、先行の時刻表に対する遅れ）÷120（0〜2）
        84 先行の停車の延び（forward_observed_delay。先行が次駅で所定の停車〔ダイヤ待ちを含む〕を過ぎて止まっている秒）÷120（0〜2）
        85 先行が次駅をダイヤどおりに発車するまでの残り（forward_sched_dep_remaining。発車済みなら0）÷120（0〜2）
        先行がいなければ 83〜85 は0。83・84 と指令（43〜48）で、規則 t29 の「先行の遅れを観測しているか」（rule_reward_ymulti.leader_delay_observed）が決まる。"""
        out = np.zeros(10, dtype=np.float32)
        n = int(self.n_sections)
        sec = int(self.section)
        dwelling = bool(self.is_dwelling)
        if dwelling and float(raw.get("is_dwelling", 0.0) or 0.0) < 0.5:
            # 【2026-12-10】駅に着いた歩: 環境は停車に切り替えて（_enter_dwell）から観測を作るが、生の状態は同じ時刻の到着の瞬間
            # （前の駅間の走行の続き）を使い回す（今までの75次元・報酬はそのまま）。時刻表の観測だけは停車の状態の値で作る
            # （直す前は、着いた歩だけ 発車時刻までの残り 0・取り戻せる余地 −2・先行の値は前の駅間のものになっていた）
            raw = dict(raw)
            st0 = int(self.dwell_station_index) if self.dwell_station_index is not None else sec
            sd = self.sched_departure[st0] if 0 <= st0 < len(self.sched_departure) else None
            raw["is_dwelling"] = 1.0
            raw["sched_dep_remaining"] = (float(sd) - self.t) if sd is not None else 0.0
            raw["origin_interval_remaining"] = ""          # 着いた駅は始発駅ではない
            raw["next_arrival_remaining"] = ((CFG.total_scheduled_time() - self.t)
                                             - (CFG.total_scheduled_time() - self.sched_arrival[min(sec + 1, n)]))
            raw["forward_train_delay"] = self.forward_train_delay
            raw["forward_observed_delay"] = self.forward_observed_delay
            raw["forward_sched_dep_remaining"] = self.forward_sched_dep_remaining
        left = 0.0
        if dwelling:
            st = int(self.dwell_station_index) if self.dwell_station_index is not None else sec
            out[0] = np.clip(float(rf.sched_dep_remaining(raw)) / CFG.TT_OBS_DEP_S, -1.0, 1.5)
            left = max(0.0, float(CFG.dwell_min(st)) - float(self.dwell_elapsed))
            out[1] = np.clip(left / CFG.TT_OBS_DWELL_S, 0.0, 1.5)
            out[2] = np.clip(float(CFG.std_dwell(st)) / CFG.TT_OBS_DWELL_S, 0.0, 2.0)
            run_sec = st
        else:
            out[2] = np.clip(float(CFG.std_dwell(min(sec + 1, n))) / CFG.TT_OBS_DWELL_S, 0.0, 2.0)
            run_sec = sec
        if 0 <= run_sec < n:
            rt = float(CFG.RUNNING_TIMES[run_sec])
            tmin = self._tt_min_time(run_sec)
            out[3] = np.clip(rt / CFG.TT_OBS_RUN_S, 0.0, 2.0)
            out[4] = np.clip((rt - tmin) / CFG.TT_OBS_SLACK_S, 0.0, 2.0)
            nar = float(raw.get("next_arrival_remaining", 0.0) or 0.0)
            if dwelling:
                togo = left + tmin
            else:
                stop = float(self.stations[run_sec + 1]["position"])
                x = float(self.position)
                if x >= stop:
                    togo = 0.0
                else:
                    t, _d, ok = rsm.simulate_trip(float(self.speed), CFG.TT_OBS_FAST_KMH, x, stop)
                    togo = float(t) if ok else rt
            out[5] = np.clip((nar - togo) / CFG.TT_OBS_SLACK_S, -2.0, 2.0)
        pi = raw.get("planned_interval")
        try:
            pi = float(pi)
        except (TypeError, ValueError):
            pi = None
        if pi is None or not np.isfinite(pi) or pi <= 0.0:
            try:
                pi = float(raw.get("standard_arrival_interval") or CFG.STD_DEPARTURE_INTERVAL)
            except (TypeError, ValueError):
                pi = float(CFG.STD_DEPARTURE_INTERVAL)
        out[6] = np.clip(pi / CFG.TT_OBS_INTERVAL_S, 0.0, 1.5)
        if self.fowerd_train is not None:
            out[7] = np.clip(float(raw.get("forward_train_delay", 0.0) or 0.0) / CFG.TT_OBS_LEADER_S, 0.0, 2.0)
            out[8] = np.clip(float(raw.get("forward_observed_delay", 0.0) or 0.0) / CFG.TT_OBS_LEADER_S, 0.0, 2.0)
            out[9] = np.clip(float(raw.get("forward_sched_dep_remaining", 0.0) or 0.0) / CFG.TT_OBS_LEADER_S, 0.0, 2.0)
        return out

    _RULE_MODES = ("normal", "delay_recovery", "anti_mid_stop", "spacing")

    def _rule_obs(self, raw):
        """規則の状況の観測（66〜75。2026-12-04 利用者の判断・設計図 §18.25。rule_obs=True のときだけ）。値は報酬の規則と同じ関数で作る。

        66〜69 走行中の運転モード（通常・遅延回復・駅間停車防止・間隔調整）。環境が報酬に使うモード（生の状態の mode 列＝rf.decide_mode）。停車中は0
        70     今惰行したときの次駅の着の遅れ − 目標の遅れ（rule_reward_ymulti.projected_coast_delay。目標は、通常運転なら v19 の目標
               〔normal_late_target。日中は0＝定刻〕、ほかのモードなら到着間隔がそろう目標〔recovery_target_delay〕）÷20秒。
               ±1で頭打ち・駅に届かなければ1・停車中と停車完了は0。正＝今惰行すると目標より遅れる
        71     日中か（rf.is_daytime。予定の運転間隔が240秒以上）
        72     （今の速度 − 駅間停車防止で再力行する速度〔帯の下端〕）÷20km/h
        73     （今の速度 − 駅間停車防止で惰行に移る速度〔帯の上端〕）÷20km/h
               どちらも ±1で頭打ち。駅間停車防止のその範囲が無いときは 1・−1（どちらの速度にも当たらない）
        74     自列車の遅れ（通算遅延）÷120秒（0〜2）
        75     取り戻す目標の遅れ（前後の到着間隔がそろう目標・rf.recovery_target_delay）÷120秒（0〜2）"""
        import math
        import rule_reward_ymulti as RR          # rule_reward_ymulti がこのモジュールを読むので、使うときに読む
        import stop_forecast_ymulti as SF
        out = np.zeros(10, dtype=np.float32)
        out[6], out[7] = 1.0, -1.0
        r = dict(raw)
        mode = r.get("mode")
        if not (isinstance(mode, str) and mode and mode.lower() != "nan"):
            mode = rf.decide_mode(r)
        tgt = float(rf.recovery_target_delay(r))
        out[8] = np.clip(float(r.get("total_delay") or 0.0) / CFG.RULE_OBS_DELAY_S, 0.0, 2.0)
        out[9] = np.clip(tgt / CFG.RULE_OBS_DELAY_S, 0.0, 2.0)
        out[5] = 1.0 if rf.is_daytime(r) else 0.0
        if self.is_dwelling:
            return out
        if mode in self._RULE_MODES:
            out[self._RULE_MODES.index(mode)] = 1.0
        if str(r.get("phase", "")) != "駅停車完了（速度0km/h）":
            p = RR.projected_coast_delay(r)
            t = float(RR.normal_late_target(r)) if mode == "normal" else tgt
            out[4] = 1.0 if (p is None or not math.isfinite(p)) else np.clip((float(p) - t) / CFG.RULE_OBS_COAST_LATE_S, -1.0, 1.0)
        band = SF.band_from_raw(r)
        if band[0] and band[1] is not None and band[2] is not None:
            v = float(self.speed)
            out[6] = np.clip((v - float(band[1])) / CFG.RULE_OBS_BAND_KMH, -1.0, 1.0)
            out[7] = np.clip((v - float(band[2])) / CFG.RULE_OBS_BAND_KMH, -1.0, 1.0)
        return out

    def _limit_obs(self, raw):
        """制限速度の余裕の観測（64〜65。2026-11-26 利用者の依頼。limit_obs=True のときだけ）。

        64 （制限速度 − 今の速度）÷ LIMIT_OBS_SCALE_KMH（5km/h）… 負なら超えている
        65 （上限 − 惰行のまま LIMIT_GUARD_LOOKAHEAD_S〔1秒〕進んだときの速度）÷ LIMIT_OBS_COAST_SCALE_KMH（2km/h）… 負なら惰行しても超える
           上限は v27 の limit_guard_bound（制限速度。前方で下がるならその地点で落とせる速さ）、惰行の加速度は生の状態の coast_accel
        どちらも ±1 で頭打ち。停車中・制限速度の無い行は 1（余裕は十分）。今の速度・制限速度は観測の先頭（÷80）にもあるが、
        報酬（v27）が分ける「1秒惰行すると超えるか」の境目は2つの差なので、そのまま渡す（下りで超えて惰行し続けた・§17.11・§18.8）。"""
        lim = float(raw.get("speed_limit", 0.0))
        if self.is_dwelling or lim <= 0.0:
            return np.ones(2, dtype=np.float32)
        import rule_reward_ymulti as RR          # rule_reward_ymulti がこのモジュールを読むので、使うときに読む
        v = float(self.speed)
        bound = float(RR.limit_guard_bound(raw)[0])
        if CFG.LINE == "tozai":
            # 【2026-12-04 東西線】上限は ATC の先読みの線（現示が下がる地点の手前は新しい現示まで常用制動で落とせる速さ。環境の禁止・規則 T1 と同じ線）
            atc = float(raw.get("atc_signal_speed", 0.0) or 0.0)
            if atc > 0.0:
                bound = min(bound, atc)
        v1 = v + float(raw.get("coast_accel", 0.0)) * CFG.LIMIT_GUARD_LOOKAHEAD_S
        return np.array([np.clip((lim - v) / CFG.LIMIT_OBS_SCALE_KMH, -1.0, 1.0),
                         np.clip((bound - v1) / CFG.LIMIT_OBS_COAST_SCALE_KMH, -1.0, 1.0)], dtype=np.float32)

    def _long_dwell_obs(self, raw):
        """長い停車の観測（60〜63。2026-10-23 利用者の判断。long_dwell_obs=True のときだけ）。

        60 停車経過 ÷ DWELL_SUSPEND_S（900秒。ここで必ず打ち切る）… 上の ÷420 は420秒で頭打ちになる
        61 先行の次駅での停車経過 ÷ 600 … 上の ÷300 は300秒で頭打ち（指令の停車は最長420＋120秒）
        62 先行クリア残時間 ÷ 600       … 同上
        63 先行が自列車の次駅を発車してからの秒 ÷ 120（運転再開の瞬間がはっきり変わる。発車していなければ0）
        """
        return np.array([
            min(self.dwell_elapsed, CFG.DWELL_SUSPEND_S) / CFG.DWELL_SUSPEND_S,
            min(raw["forward_dwell_elapsed"], 600.0) / 600.0,
            min(max(raw["forward_clear_remaining_time"], 0.0), 600.0) / 600.0,
            min(self.forward_since_departed_next, 120.0) / 120.0,
        ], dtype=np.float32)

    # -------------------------------------------------------------- ユーティリティ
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
