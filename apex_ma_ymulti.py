# -*- coding: utf-8 -*-
"""
複数列車の協調運転の**学習**（マルチエージェント化 M2・2026-11-16・利用者の依頼・`docs_マルチエージェント_設計.md` §8）。

単独版の学習（`apex_ymulti_split.py`）の Learner・Tester・リプレイ・主ループをそのまま使い、**Actor だけ**を差し替える:

  - エピソードの `--ma-prob`（既定0.7）は**マルチのエピソード**（`multi_train_sim_ymulti`。2〜4本・`ma_scenarios_ymulti.sample_train_episode`）、
    残りは今までの単独のエピソード（`apex_ymulti_split.ActorSplit.rollout` そのもの）。
  - マルチのエピソードの各列車の運転者は、DQN（共有の Q網・ε探索）`1 − rule − ato`・ルール貪欲（お手本）`--ma-rule-prob`（既定0.15）・
    ATO（相手の多様化。遷移は記録しない）`--ma-ato-prob`（既定0.15）。DQN とルール貪欲の列車の遷移を、列車ごとに今の n ステップ
    （停車5・走行3）にして、同じ2つのリプレイ（走行用・停車用）に入れる。遷移の作り方（失敗の評価のまま留まったとみなす・
    運転見合わせは打ち切り・停車の優先度の補正）は単独版と同じ（`episode_end_target`・停車の判断の窓）。
  - Q網は走行用・停車用の2つを全列車で共有する（パラメータ共有）。観測は63次元のまま。
  - `--init-run <run> --init-cycle <c>` で単独の重みから続ける（追加学習）。指定しなければ最初から（進め方は M1 を見て利用者が決める）。

Tester は単独のテスト42ケースを今までどおり回し、重みを `<出力先>/<サイクル>.weights.h5`・`_dwell.weights.h5` に保存する。
協調のテストは、その重みで `eval_ma_ymulti.py --dqn-run <出力先> --dqn-cycle <サイクル>` を回す（学習中でも CPU で回せる）。

出力は `data_ma_ymulti/<日時>_split/`（`run_config.json` は単独版の設定、`ma_config.json` にマルチの設定）。

【2026-11-25 利用者「5駅バージョンが完成したら…マルチバージョンの DQN を作成し学習を開始」・設計図 §18】`--route ext5` で5駅
（羽前成田→白兎→蚕桑→鮎貝→四季の郷）。マルチのエピソードは `ma_scenarios_ymulti.sample_train_episode_ext5`（3〜5本）、単独のエピソードは
5駅の学習の場面（apex_ymulti.sample_scenario）、テストは5駅の単独の75ケース（約12分なので既定の間隔は200サイクル）、報酬NN は
reward_nn_ext5_ymulti、出力は `data_ma_ymulti_ext5/<日時>_split/`。路線は config_ymulti を読む前に決める（Ray のワーカーにも環境変数で渡る）。

注意: 学習中はワーカーが1000サイクルごとに本体のモジュールを読み直す（単独版と同じ）。学習中は本体の山形のモジュール・報酬NN を変えないこと。
GPU は単独版の学習と取り合う（同時に回すと両方遅くなる）。

実行:
  # 単独の重みから続ける（2026-11-18〜 本体 v24・報酬NN v24 種42 で学習した単独 DQN の 23,000 サイクル。学習率は1000サイクルかけて立ち上げる）
  uv run python apex_ma_ymulti.py --init-run data_ymulti/20261117105142_split --init-cycle 23000
  # 最初から
  uv run python apex_ma_ymulti.py
  # 【2026-11-25】5駅: 5駅の単独の DQN（42,800）から続ける
  uv run python apex_ma_ymulti.py --route ext5 --init-run data_ymulti_ext5/20261123001506_split --init-cycle 42800
  # 【2026-11-27】5駅・制限速度の余裕の観測（65次元）と超過の打ち切りつき。単独の検証の run（§18.8）の 2,200 から（本体 v28・報酬NN v28b 種3・§18.11）
  uv run python apex_ma_ymulti.py --route ext5 --init-run data_ymulti_ext5/20261126145652_split --init-cycle 2200 --limit-obs --overspeed-fail
  # 【2026-11-27】学び直しの試し①（Learner を作り直さない）・②（学習率を下げる）・③（お手本の割合を上げる）
  uv run python apex_ma_ymulti.py --route ext5 --init-run data_ymulti_ext5/20261126145652_split --init-cycle 2200 --limit-obs --overspeed-fail --keep-learner
  uv run python apex_ma_ymulti.py ...（①と同じ） --keep-learner --lr-base 3e-5
  uv run python apex_ma_ymulti.py ...（①と同じ） --keep-learner --ma-rule-prob 0.3
  # 【2026-11-29 写し al_staging・設計図 §18.17】アドバンテージ学習（v29 の学習と同じ設定＋α 0.9・上限10）
  cd /home/haru1/apex-train/al_staging && YMULTI_REWARD_NN_DIR=/home/haru1/apex-train/reward_nn_v29_ymulti_seed42 uv run python apex_ma_ymulti.py \
      --route ext5 --init-run data_ymulti_ext5/20261126145652_split --init-cycle 2200 --limit-obs --overspeed-fail --keep-learner \
      --ma-rule-prob 0.3 --adv-alpha 0.9 --adv-clip 10 --max-cycles 5000
  # 【2026-11-29 写し al_staging・設計図 §18.18】①（停車用の網だけ学習率 1/4・ターゲットネットを毎サイクル 1% ずつ近づける）と
  #  ③（エピソードの6割を、羽前成田の発車直後から30歩だけ走る短いエピソードに）を、アドバンテージ学習の設定に足したもの
  cd /home/haru1/apex-train/al_staging && YMULTI_REWARD_NN_DIR=/home/haru1/apex-train/reward_nn_v29_ymulti_seed42 uv run python apex_ma_ymulti.py \
      --route ext5 --init-run data_ymulti_ext5/20261126145652_split --init-cycle 2200 --limit-obs --overspeed-fail --keep-learner \
      --ma-rule-prob 0.3 --adv-alpha 0.9 --adv-clip 10 --dwell-lr-scale 0.25 --dwell-tau 0.01 --origin-prob 0.6 --origin-steps 30 \
      --max-cycles 5000
  # 【2026-11-30 利用者「①と③を実装したうえで、DQNを回します」】写しの3ファイル（このファイル・apex_ymulti_split・multi_train_sim_ymulti）を
  #  本体へ写した（控え *_backup_20261130_before_al_dwell_origin.py）。本体からは上と同じ設定をこう起動する（報酬NN は5駅の既定
  #  reward_nn_ext5_ymulti〔中身は reward_nn_v29_ymulti_seed42 と同じ〕なので YMULTI_REWARD_NN_DIR は要らない）
  cd /home/haru1/apex-train && uv run python apex_ma_ymulti.py \
      --route ext5 --init-run data_ymulti_ext5/20261126145652_split --init-cycle 2200 --limit-obs --overspeed-fail --keep-learner \
      --ma-rule-prob 0.3 --adv-alpha 0.9 --adv-clip 10 --dwell-lr-scale 0.25 --dwell-tau 0.01 --origin-prob 0.6 --origin-steps 30 \
      --max-cycles 5000
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --route ext5 --dqn-run data_ma_ymulti_ext5/<run> --every 1000 --drivers ato rule dqn --no-fig
  # 【2026-12-03 利用者「①の案を実装してください」・設計図 §18.20】停車中に始まる遷移の目標を、実際に発車するまでの報酬（＋発車のあと4歩）を
  #  足して走行用の網の価値につなぐ（上限90歩。発車がそれより先なら90歩足して停車用の網につなぐ・探索の操作の手前で止める）。12/01 の設定に足す
  cd /home/haru1/apex-train && uv run python apex_ma_ymulti.py \
      --route ext5 --init-run data_ymulti_ext5/20261126145652_split --init-cycle 2200 --limit-obs --overspeed-fail --keep-learner \
      --ma-rule-prob 0.3 --adv-alpha 0.9 --adv-clip 10 --dwell-lr-scale 0.25 --dwell-tau 0.01 --origin-prob 0.6 --origin-steps 30 \
      --dwell-to-depart 90
  # 協調のテスト（学習中に別の端末で。CPU）。--every 1000 で保存された重みを1000サイクルおきに並べた推移（推移.csv・推移.png）
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --dqn-run data_ma_ymulti/<run> --dqn-cycle <サイクル> --drivers ato rule dqn
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --dqn-run data_ma_ymulti/<run> --every 1000 --drivers ato rule dqn --no-fig
  # 【2026-12-10 東西線・時刻表の観測（85次元）】学習を始める前の確かめ（--dry-run: 始める重みの読み込み・マルチ／発車直後から／単独の
  #  エピソード2本ずつ・Learner の1回の更新・1000サイクルごとの Learner の作り直しを CPU で。出力先もファイルも作らない）。始める重みは単独の東西線の run か、
  #  山形の 2,200 を85次元に広げた data_ymulti_tozai/20261210_ttobs_init（新しい10次元の入力の重みは0）。
  #  【2026-12-11 利用者の判断】東西線は --keep-learner を付けない（1000サイクルごとに Learner も作り直す＝メモリ不足の対策。12/01 に Learner を続けて約15GB で落ちた）
  cd /home/haru1/apex-train && CUDA_VISIBLE_DEVICES="" uv run python apex_ma_ymulti.py --route tozai \
      --init-run data_ymulti_tozai/20261210_ttobs_init --init-cycle 2200 --limit-obs --rule-obs --tt-obs \
      --ma-rule-prob 0.3 --adv-alpha 0.9 --adv-clip 10 --dwell-lr-scale 0.25 --dwell-tau 0.01 --origin-prob 0.6 --origin-steps 30 \
      --dwell-to-depart 90 --max-cycles 10000 --dry-run
"""
import os
os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"

import sys


def _pre_route():
    """【2026-11-25】--route を config_ymulti を読む前に見て、環境変数 YMULTI_ROUTE にする（Ray のワーカーにも引き継がれる）。"""
    for i, a in enumerate(sys.argv):
        if a == "--route" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--route="):
            return a.split("=", 1)[1]
    return None


if _pre_route():
    os.environ["YMULTI_ROUTE"] = _pre_route()
# 【2026-11-27】制限速度の余裕の観測（65次元）・超過の打ち切り（設計図 §18.8。apex_ext5_ymulti と同じ）。config_ymulti を読む前に
# 環境変数にする（Ray のワーカーにも引き継がれる）。指定しなければ今までどおり（63次元・打ち切りなし）
os.environ["YMULTI_LIMIT_OBS"] = "1" if "--limit-obs" in sys.argv else "0"
os.environ["YMULTI_OVERSPEED_FAIL"] = "1" if "--overspeed-fail" in sys.argv else "0"
# 【2026-12-04 設計図 §18.25】規則の状況の観測（75次元）。--limit-obs と一緒に使う
os.environ["YMULTI_RULE_OBS"] = "1" if "--rule-obs" in sys.argv else "0"
# 【2026-12-10 利用者の依頼「東西線は時刻表に従って運行する」】時刻表の観測（85次元・東西線だけ）。--rule-obs と一緒に使う
os.environ["YMULTI_TT_OBS"] = "1" if "--tt-obs" in sys.argv else "0"


def _pre_arg(name, default):
    """【2026-11-29】apex_ymulti_split を読む前に引数の値を見る（Ray のワーカーにも環境変数で渡す）。"""
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


# 【2026-11-29 設計図 §18.17】アドバンテージ学習の α・上限（apex_ymulti_split が読み込み時に環境変数から読む）
os.environ["YMULTI_ADV_ALPHA"] = str(float(_pre_arg("--adv-alpha", "0")))
os.environ["YMULTI_ADV_CLIP"] = str(float(_pre_arg("--adv-clip", "10")))
# 【2026-11-29 設計図 §18.18】① 停車用の網の学習率の倍率・ターゲットネットを毎サイクル近づける割合（同じく環境変数で渡す）
os.environ["YMULTI_DWELL_LR_SCALE"] = str(float(_pre_arg("--dwell-lr-scale", "1")))
os.environ["YMULTI_DWELL_TAU"] = str(float(_pre_arg("--dwell-tau", "0")))
# 【2026-12-03 設計図 §18.20】停車中の目標を発車の先まで延ばす上限（歩＝停車中は1秒。0＝今までどおり）
os.environ["YMULTI_DWELL_TO_DEPART"] = str(int(float(_pre_arg("--dwell-to-depart", "0"))))
import json
import time
import glob
import argparse
import datetime
import threading

import numpy as np
import ray

import apex_ymulti_split as S
import config_ymulti as CFG
import multi_train_sim_ymulti as MS
import ma_scenarios_ymulti as MSC
from actions import Actions

OUT_DIR_NAME = "data_ma_ymulti" + CFG.ROUTE_SUFFIX      # 【2026-11-25】5駅は data_ma_ymulti_ext5
_ActorBase = S.ActorSplit.__ray_metadata__.modified_class.__mro__[1]      # @ray.remote の前の ActorSplit
_LearnerBase = S.LearnerSplit.__ray_metadata__.modified_class.__mro__[1]


class _ATO:
    name = "ato"
    record = False

    def __init__(self):
        import ato_curve_ymulti as ATO
        self._m = ATO
        self.pol = ATO.ATOPolicy()

    def reset(self):
        self.pol.reset()

    def act(self, env, u, sim):
        return self._m.safe_action(env, self.pol.act(env))


class _Rule:
    name = "rule"
    record = True

    def reset(self):
        pass

    def act(self, env, u, sim):
        return sim.rule_greedy(u)


class _EpsDQN:
    name = "dqn"
    record = True

    def __init__(self, actor):
        self.actor = actor

    def reset(self):
        pass

    def act(self, env, u, sim):
        _idx, a = self.actor._choose(env.normalized_state, env.is_dwelling, env.forbidden_action)
        self.last_explore = bool(self.actor._last_explore)      # 【2026-12-03 §18.20】_make_trans が遷移に書く
        return int(a)


class _Rec:
    """【2026-12-14 利用者「3は進めて」】運転者を包み、各歩の操作を記録して、開始点の候補（ActorMA._restart_watch）を探す。"""

    def __init__(self, base, actor, log):
        self.base, self.actor, self.log = base, actor, log
        self.name = base.name
        self.record = getattr(base, "record", True)

    def reset(self):
        self.base.reset()

    @property
    def last_explore(self):
        return bool(getattr(self.base, "last_explore", False))

    def act(self, env, u, sim):
        self.actor._restart_watch(env, u, sim)
        a = int(self.base.act(env, u, sim))
        T = float(sim.T)
        lg = self.log.get(u.name)
        if lg is None:
            lg = self.log[u.name] = [T, bytearray()]       # 最初の歩の時刻と、1秒ごとの操作（1バイト。255＝記録なし）
        k = int(round(T - lg[0]))
        if k >= len(lg[1]):
            lg[1].extend(b"\xff" * (k - len(lg[1])))
            lg[1].append(a)
        elif k >= 0:
            lg[1][k] = a
        return a


class _Replay:
    """【2026-12-14】記録したエピソードを T* まで同じ操作で走らせ直し（DQN の列車は記録の操作・ルール貪欲と ATO は同じ運転者）、
    T* から after（DQN〔ε探索〕など）に替える。T* より前の遷移は学習に使わない（cut から後だけ）。記録の操作が禁止なら制動（停車中は待機）。"""

    def __init__(self, after, log, t_star, prefix=None):
        self.after, self.log, self.t_star, self.prefix = after, log, float(t_star), prefix
        self.name = after.name
        self.cut = None
        self.miss = 0
        self.last_explore = False

    @property
    def record(self):
        return getattr(self.after, "record", True)

    def reset(self):
        self.after.reset()
        if self.prefix is not None and self.prefix is not self.after:
            self.prefix.reset()

    def act(self, env, u, sim):
        T = round(float(sim.T), 3)
        if T < self.t_star - 1e-6:
            self.last_explore = False
            if self.prefix is not None:
                return int(self.prefix.act(env, u, sim))
            a = None
            if self.log is not None:
                k = int(round(T - self.log[0]))
                if 0 <= k < len(self.log[1]) and self.log[1][k] != 255:
                    a = int(self.log[1][k])
            forb = env.forbidden_action
            if a is None or forb[int(a)]:
                self.miss += 1
                a = next((b for b in (int(Actions.deceleration), int(Actions.coasting), int(Actions.acceleration)) if not forb[b]),
                         int(Actions.deceleration))
            return int(a)
        if self.cut is None:
            self.cut = len(u.trans)
        a = int(self.after.act(env, u, sim))
        self.last_explore = bool(getattr(self.after, "last_explore", False))
        return a


class _HoldPrefix:
    """【2026-12-15 利用者「2で進めて」（指令の待ちが解けたあと発車しない失敗への対策）】走り直しの開始点の列車を、指令の待ちが解けた時刻 t_rel から
    T* まで、その駅（station）に留めておく（待機）。それ以外の歩は inner（ルール貪欲・ATO の列車）か、記録の操作（DQN の列車）で走る。
    T* からは DQN（ε探索）が発車するかを決める（_Replay の after）。解けてから T* まで留まった状態＝今の学習で Q(待機) が誤って高くなる状態を作るため。"""

    def __init__(self, inner, log, station, t_rel):
        self.inner, self.log, self.station, self.t_rel = inner, log, int(station), float(t_rel)
        self.name = inner.name if inner is not None else "hold"

    def reset(self):
        if self.inner is not None:
            self.inner.reset()

    def act(self, env, u, sim):
        T = round(float(sim.T), 3)
        if env.is_dwelling and int(env.dwell_station_index) == self.station and T >= self.t_rel - 1e-6:
            return int(Actions.deceleration)          # 停車中の制動＝待機
        if self.inner is not None:
            return int(self.inner.act(env, u, sim))
        a = None
        if self.log is not None:
            k = int(round(T - self.log[0]))
            if 0 <= k < len(self.log[1]) and self.log[1][k] != 255:
                a = int(self.log[1][k])
        forb = env.forbidden_action
        if a is None or forb[int(a)]:
            a = next((b for b in (int(Actions.deceleration), int(Actions.coasting), int(Actions.acceleration)) if not forb[b]),
                     int(Actions.deceleration))
        return int(a)


class ActorMA(_ActorBase):
    """単独版の Actor に、マルチのエピソードを足したもの。"""
    MA_PROB = 0.7
    RULE_PROB = 0.15
    ATO_PROB = 0.15
    EST = "tstd"
    HW_STD = None          # 【2026-11-26】列車間隔の乖離の標準（None＝路線の既定。5駅 "ma"・今の2区間 "single"）
    # 【2026-11-29 ③・設計図 §18.18】羽前成田を発車した直後から始める短いエピソードの割合と長さ（歩）。0 なら今までどおり（乱数も引かない）
    ORIGIN_PROB = 0.0
    ORIGIN_STEPS = 30
    # 【2026-12-04 v30・利用者「日中の経験を増やしたい・3割程度でやってみる」・設計図 §18.23】マルチのエピソードのうち日中（300秒間隔。
    # ma_scenarios_ymulti.sample_daytime_episode_ext5）にする割合。0 なら今までどおり（乱数も引かない）。5駅だけ
    DAYTIME_PROB = 0.0
    # 【2026-12-14 利用者「3は進めて」（Q の誤りへの対策）】マルチのエピソードの途中の開始点から、DQN（ε探索）で走り直すエピソードの割合。
    # 開始点はマルチのエピソードを走らせながら記録する（RESTART_KINDS）: 長く停車したあと規則が発車を勧めるようになった歩の 1〜10秒前（dwell_go）・
    # 停車が90/180/300秒を越えた歩（dwell_long）・団子運転の帯で下り勾配（惰行で加速する）を上端の3km/h 手前より速く走る歩の 0〜5秒前（band_top_down）・
    # 帯の中で先行の延びを観測して惰行する局面に入った歩の 0〜3秒前（observed）。走り直しは記録の操作で T* まで同じ状態に戻し（ルール貪欲・ATO の列車は
    # 同じ運転者で）、T* からは DQN の列車と開始点の列車を DQN（ε探索）で終点まで走らせる。T* より前の遷移は使わない。規則を写す操作の指定はしない
    # （選ぶ操作は報酬で決まる）。0 なら今までどおり（乱数も引かない）
    RESTART_PROB = 0.0
    RESTART_KINDS = ("dwell_go", "dwell_long", "band_top_down", "observed")
    RESTART_POOL = 40
    # 【2026-12-15 利用者「2で進めて」】指令の待ちが解けた歩（dispatch_go: 指令で止められた列車の発車できない時間が終わり、または待つと判断した指令の
    # 先行が当該駅を発車し、規則が発車を勧めるようになった最初の歩）から 0〜RESTART_DISPATCH_MAX_S 秒あと（T*）まで駅に留めた状態で、DQN が発車を決める。
    # --restart-dispatch-weight を 0 より大きくしたときだけ使う（RESTART_KINDS に足す）。種類の選び方は RESTART_WEIGHTS の重み（無ければ1）
    RESTART_WEIGHTS = {}
    RESTART_DISPATCH_MAX_S = 60.0

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.sim = MS.MultiTrainSim(self.env.reward_predictor, est_method=self.EST, stop_mode=self.env.stop_mode,
                                    record_trans=True, ato_factory=_ATO, hw_std=self.HW_STD)
        self.sim.make_trans = self._make_trans
        self.n_ma = 0
        from collections import deque
        self._rs_pool = {k: deque(maxlen=int(self.RESTART_POOL)) for k in self.RESTART_KINDS}
        self._rs_ctx = None
        self._rs_last_ctx = None
        self._rs_count = {k: 0 for k in self.RESTART_KINDS}
        self._rs_miss = 0

    def _rs_add(self, kind, ctx, name, t_star, **extra):
        self._rs_pool[kind].append({"ctx": ctx, "unit": name, "T": max(0.0, float(t_star)), **extra})

    def _restart_watch(self, env, u, sim):
        """【2026-12-14】マルチのエピソードを走らせながら、開始点の候補を記録する（RESTART_KINDS）。"""
        ctx = self._rs_ctx
        if ctx is None or getattr(u, "takeover", False):
            return
        row = getattr(env, "last_raw_state", None)
        if not row:
            return
        import rule_reward_ymulti as RR

        def f(k):
            try:
                v = float(row.get(k) or 0.0)
            except (TypeError, ValueError):
                return 0.0
            return v if v == v else 0.0
        T = float(sim.T)
        seen = ctx["seen"]
        if env.is_dwelling:
            el, st = float(env.dwell_elapsed), int(env.dwell_station_index)
            k = (u.name, "go", st)
            if (k not in seen and el >= f("dwell_std") + 15.0 and str(row.get("current_notch", ""))[:2] in ("ブレ", "制動")):
                try:
                    v = float(RR.evaluate(dict(row)))
                except Exception:
                    v = 1.0
                if v < 0.5:          # 待機の値が0.5未満＝規則は発車を勧める（標準停車より長く待ったあと）
                    seen.add(k)
                    self._rs_add("dwell_go", ctx, u.name, T - self.rng.uniform(1.0, 10.0))
            for th in (90.0, 180.0, 300.0):
                k = (u.name, "long", st, th)
                if el >= th and k not in seen:
                    seen.add(k)
                    self._rs_add("dwell_long", ctx, u.name, T)
            if "dispatch_go" in self._rs_pool:
                # 【2026-12-15】指令の待ち（指令で止められた＝最低停車が延びている・待つと判断した指令の先行がまだ当該駅にいる）があった停車で、
                # 発車できるようになり、規則が発車を勧めるようになった最初の歩を「待ちが解けた時刻」として、そこから 0〜RESTART_DISPATCH_MAX_S 秒あとを T* に
                import config_ymulti as _CFG
                dm = getattr(env, "dwell_min_now", None)
                try:
                    forced = dm is not None and float(dm) > float(_CFG.dwell_min(st)) + 1.0
                except Exception:
                    forced = False
                try:
                    hold_w = bool(RR.dispatch_hold_waiting(dict(row)))
                except Exception:
                    hold_w = False
                disp = ctx.setdefault("disp", set())
                if forced or hold_w:
                    disp.add((u.name, st))
                k = (u.name, "disp", st)
                if ((u.name, st) in disp and k not in seen and not hold_w and (dm is None or el >= float(dm) - 1e-6)
                        and str(row.get("current_notch", ""))[:2] in ("ブレ", "制動")):
                    try:
                        v = float(RR.evaluate(dict(row)))
                    except Exception:
                        v = 1.0
                    if v < 0.5:
                        seen.add(k)
                        self._rs_add("dispatch_go", ctx, u.name, T + self.rng.uniform(0.0, float(self.RESTART_DISPATCH_MAX_S)),
                                     hold_st=st, t_rel=T)
            return
        if f("fc_band_on") < 0.5:
            return
        sec = int(f("section"))
        if f("coast_accel") > 0.2 and f("current_speed") >= f("fc_band_top") - 3.0:
            k = (u.name, "top", sec, int(f("position") * 1000.0 // 200.0))
            if k not in seen:
                seen.add(k)
                self._rs_add("band_top_down", ctx, u.name, T - self.rng.uniform(0.0, 5.0))
        k = (u.name, "obs", sec)
        if k not in seen:
            try:
                ob = bool(RR.observed_coast_applies(dict(row)))
            except Exception:
                ob = False
            if ob:
                seen.add(k)
                self._rs_add("observed", ctx, u.name, T - self.rng.uniform(0.0, 3.0))

    def _rollout_restart(self, weights):
        """【2026-12-14】記録した開始点から走り直すマルチのエピソード（RESTART_PROB）。"""
        import copy
        run_w, dwell_w = weights
        for v, w in zip(self.qrun.variables, run_w):
            v.assign(w)
        for v, w in zip(self.qdwell.variables, dwell_w):
            v.assign(w)
        kinds = [k for k in self.RESTART_KINDS if self._rs_pool[k]]
        if self.RESTART_WEIGHTS:
            # 【2026-12-15】種類ごとの重み（無ければ1）で選ぶ
            ws = [float(self.RESTART_WEIGHTS.get(k, 1.0)) for k in kinds]
            r, kind = self.rng.random() * sum(ws), kinds[-1]
            for k, w in zip(kinds, ws):
                if r < w:
                    kind = k
                    break
                r -= w
        else:
            kind = kinds[int(self.rng.random() * len(kinds)) % len(kinds)]
        pool = self._rs_pool[kind]
        c = pool[int(self.rng.random() * len(pool)) % len(pool)]
        ctx = c["ctx"]
        scen = copy.deepcopy(ctx["scen"])
        drivers = []
        hold_st = c.get("hold_st") if kind == "dispatch_go" else None
        for i, tr in enumerate(scen["trains"]):
            nm = tr["name"]
            k0 = ctx["kinds"][min(i, len(ctx["kinds"]) - 1)]
            if hold_st is not None and nm == c["unit"]:
                # 【2026-12-15】指令の待ちが解けた時刻から T* まで駅に留め、T* から DQN（ε探索）が発車を決める
                inner = None if k0 == "dqn" else (_Rule() if k0 == "rule" else _ATO())
                drivers.append(_Replay(_EpsDQN(self), ctx["logs"].get(nm), c["T"],
                                       prefix=_HoldPrefix(inner, ctx["logs"].get(nm), hold_st, c["t_rel"])))
            elif k0 == "dqn":
                drivers.append(_Replay(_EpsDQN(self), ctx["logs"].get(nm), c["T"]))
            elif nm == c["unit"]:
                drivers.append(_Replay(_EpsDQN(self), ctx["logs"].get(nm), c["T"], prefix=(_Rule() if k0 == "rule" else _ATO())))
            else:
                d0 = _Rule() if k0 == "rule" else _ATO()
                drivers.append(_Replay(d0, ctx["logs"].get(nm), c["T"], prefix=d0))
        self._rs_ctx = None
        self.sim.setup(scen, drivers)
        self.sim.run()
        trans, rets, steps = [], [], 0
        lives = [u for u in self.sim.units if isinstance(u, MS.LifeUnit)]
        miss = 0
        for u in lives:
            d = u.driver
            miss += int(getattr(d, "miss", 0))
            cut = getattr(d, "cut", None)
            tr = u.trans[cut:] if cut is not None else []
            if tr:
                trans += S.to_nstep_split(tr, self.dwell_nstep, self.run_nstep)
            n_after = sum(1 for r in u.recs if float(r.get("T", 0.0)) >= c["T"]) if u.recs and "T" in u.recs[0] else len(tr)
            steps += n_after
            if tr:
                rets.append(sum(float(t[2]) for t in tr))
        self._rs_count[kind] += 1
        self._rs_miss += miss
        n_all = sum(self._rs_count.values())
        if n_all == 1 or n_all % 20 == 0:
            print(f"[ActorMA {self.pid}] 開始点からの走り直し {n_all} 本（"
                  + "・".join(f"{k} {v}" for k, v in self._rs_count.items()) + f"）・記録の操作が使えなかった歩 {self._rs_miss}", flush=True)
        info = {"pid": self.pid, "steps": steps, "reward": float(np.mean(rets)) if rets else 0.0, "start": f"restart_{kind}",
                "goal": all(u.event("arr", MS.LAST) is not None for u in lives), "failed": any(u.fail for u in lives),
                "reason": "；".join(f"{u.name}:{u.fail[1]}" for u in lives if u.fail), "snapshots": 0, "ontime": False,
                "suspended": bool(self.sim.suspended), "demo": False, "demo_steps": 0, "ontime_trains": False,
                "pre_snaps": 0, "long_snaps": 0, "ma_trains": len(lives), "ma_drivers": [d.name for d in drivers],
                "restart_kind": kind, "restart_T": c["T"], "restart_unit": c["unit"], "restart_miss": miss,
                "restart_t_rel": c.get("t_rel")}
        if not trans:
            return np.zeros(0, np.float32), [], np.zeros(0, np.float32), [], self.pid, info
        td = self._td_errors(trans)
        is_dw = np.array([t[8] for t in trans], dtype=bool)
        tr_run = [t for t, d in zip(trans, is_dw) if not d]
        tr_dw = [t for t, d in zip(trans, is_dw) if d]
        return td[~is_dw], tr_run, td[is_dw], tr_dw, self.pid, info

    def _make_trans(self, u, env, pre, r, obs, done, was_dw):
        g1 = self._ActorSplit__gamma
        gamma = g1 ** (float(pre["dt"]) / self.time_step)
        r_t, d_t = S.episode_end_target(env, r, done, gamma, g1, self.fail_absorb_s, self.fail_known)
        if was_dw:
            idx = S.to_dwell_index(env.executed_action)
            corr = self.dwell_priority if pre["dw_el"] <= S.DWELL_DECISION_WINDOW else S.DWELL_TAIL_PRIORITY
            if not env.is_dwelling:
                corr = S.DWELL_DEPART_PRIORITY
        else:
            idx = int(env.executed_action)
            corr = 0.5
        # 【2026-11-29】11要素目＝今の状態の禁止フラグ（multi_train_sim が行動の前に pre["forb"] に入れる。アドバンテージ学習の V(S)）
        forb = pre.get("forb")
        forb = np.zeros(3, dtype=bool) if forb is None else np.asarray(forb, dtype=bool)
        # 【2026-12-03 §18.20】12要素目＝DQN が探索で選んだ操作か（ルール貪欲〔お手本〕の列車は数えない）。停車中の窓を延ばすときに使う
        explore = bool(getattr(u.driver, "last_explore", False))
        return (pre["obs"], idx, r_t, obs, d_t, np.array(env.forbidden_action), gamma, corr, bool(was_dw),
                bool(env.is_dwelling), forb, explore)

    def _pick_driver(self):
        x = self.rng.random()
        if x < self.RULE_PROB:
            return _Rule()
        if x < self.RULE_PROB + self.ATO_PROB:
            return _ATO()
        return _EpsDQN(self)

    def _rollout_origin(self, weights):
        """【2026-11-29 ③ 利用者「①と③を実装して」・設計図 §18.18】羽前成田を発車した直後（速度0・停車していない。単独のテスト75ケース中
        66ケースの始まりと同じ形の状態）から、ORIGIN_STEPS 歩だけ DQN（ε探索）で走る短いエピソード。
        単独の学習では、この状態は「羽前成田から通しで走るエピソード」の最初の1歩にしか無く（1サイクルに約0.09本）、
        網が誤って制動を一番良いとしても直す経験が少なかった（§18.17。2,400〜3,400 の6個の重みで続いた）。
        - 場面は単独の学習と同じ引き方（apex_ymulti.sample_scenario・案A の定時の割合も同じ）。羽前成田に停車した状態から始める場面
          （当該駅が白兎の指令）は引き直す。
        - 操作はいつもの DQN（ε探索）だけ。規則どおりの走り・定刻の発車への切り替えはしない（選ぶ操作は報酬で決まる。§18.15）。
        - 遷移の作り方は通しのエピソードと同じ（停滞の失敗は失敗の評価のまま留まったとみなす）。ORIGIN_STEPS 歩で打ち切る
          （終わりは done にせず、n ステップの目標は最後の状態の価値を引き継ぐ）。
        - 停滞（発車してから速度0のまま約8秒）は 30 歩のうちに起きる。境目の保存（白兎着・発車・D1・D2）はしない。"""
        run_w, dwell_w = weights
        for v, w in zip(self.qrun.variables, run_w):
            v.assign(w)
        for v, w in zip(self.qdwell.variables, dwell_w):
            v.assign(w)
        kw = None
        for _ in range(100):
            kw = S.sample_scenario(self.rng, self.trains_ontime_prob)
            if not kw.get("start_dwell"):
                break
        env = self.env
        state = env.reset(**kw)
        g1 = self._ActorSplit__gamma
        raw, ep_reward, steps, done, acts = [], 0.0, 0, False, []
        # 【2026-12-04 東西線】東西線の区間0 はいつも東陽町に停車した状態から始まる（最低停車60秒）ので、走り出してから ORIGIN_STEPS 歩で打ち切る
        # （停車中の歩は数えない。停車は長くても DWELL_SUSPEND_S で打ち切られる）。山形は今までどおり全部の歩で数える
        tz = CFG.LINE == "tozai"
        while not done and (len(acts) if tz else steps) < int(self.ORIGIN_STEPS) and steps < int(self.ORIGIN_STEPS) + 900:
            dwelling = env.is_dwelling
            idx, env_action = self._choose(state, dwelling, env.forbidden_action)
            explore = bool(self._last_explore)          # 【2026-12-03 §18.20】
            if dwelling:
                corr = self.dwell_priority if env.dwell_elapsed <= S.DWELL_DECISION_WINDOW else S.DWELL_TAIL_PRIORITY
            elif self.station_ramp:
                corr = (0.1 - (min(max(env.station_remaining_distance, 0.0), 0.1) + 0.001)) * 500 + 1
            else:
                corr = 0.5
            gamma = self.gamma
            forb_now = np.array(env.forbidden_action, dtype=bool)
            next_state, reward, done = env.step(env_action)
            ep_reward += reward
            if env.executed_action is not None:
                idx = S.to_dwell_index(env.executed_action) if dwelling else int(env.executed_action)
            next_dwelling = env.is_dwelling
            if dwelling and not next_dwelling:
                corr = S.DWELL_DEPART_PRIORITY
            r_t, d_t = S.episode_end_target(env, reward, done, gamma, g1, self.fail_absorb_s, self.fail_known)
            raw.append((state, idx, r_t, next_state, d_t, env.forbidden_action, gamma, corr, dwelling, next_dwelling, forb_now,
                        explore))
            if not dwelling:
                acts.append(int(env.executed_action) if env.executed_action is not None else int(env_action))
            state = next_state
            steps += 1
        trans = S.to_nstep_split(raw, self.dwell_nstep, self.run_nstep)
        p_idx = int(Actions.acceleration)
        info = {"pid": self.pid, "steps": steps, "reward": ep_reward, "start": "origin",
                "goal": False, "failed": bool(env.failed), "reason": env.fail_reason, "snapshots": 0, "ontime": False,
                "suspended": bool(getattr(env, "suspended", False)), "demo": False, "demo_steps": 0,
                "ontime_trains": False, "pre_snaps": 0, "long_snaps": 0,
                "origin_first": acts[0] if acts else None,
                "origin_hes": next((i for i, a in enumerate(acts) if a == p_idx), len(acts))}     # 最初の力行までの歩
        if not trans:
            return np.zeros(0, np.float32), [], np.zeros(0, np.float32), [], self.pid, info
        td = self._td_errors(trans)
        is_dw = np.array([t[8] for t in trans], dtype=bool)
        tr_run = [t for t, d in zip(trans, is_dw) if not d]
        tr_dw = [t for t, d in zip(trans, is_dw) if d]
        return td[~is_dw], tr_run, td[is_dw], tr_dw, self.pid, info

    def rollout(self, weights):
        # 【2026-11-29 ③】ORIGIN_PROB の確率で、羽前成田の発車直後から始める短いエピソード（0 なら乱数を引かない＝今までどおり）
        if self.ORIGIN_PROB > 0 and self.rng.random() < self.ORIGIN_PROB:
            return self._rollout_origin(weights)
        # 【2026-12-14】RESTART_PROB の確率で、記録した開始点から走り直す（開始点がまだ無ければ今までどおり。0 なら乱数を引かない）
        if self.RESTART_PROB > 0 and any(self._rs_pool.values()) and self.rng.random() < self.RESTART_PROB:
            return self._rollout_restart(weights)
        self._rs_ctx = None
        if self.rng.random() >= self.MA_PROB:
            return super().rollout(weights)
        run_w, dwell_w = weights
        for v, w in zip(self.qrun.variables, run_w):
            v.assign(w)
        for v, w in zip(self.qdwell.variables, dwell_w):
            v.assign(w)
        if self.DAYTIME_PROB > 0 and self.rng.random() < self.DAYTIME_PROB:
            scen = MSC.sample_daytime_episode_ext5(self.rng)        # 【2026-12-04 v30】日中（300秒間隔）
        else:
            scen = MSC.sample_train_episode(self.rng)
        drivers = [self._pick_driver() for _ in scen["trains"]]
        if self.RESTART_PROB > 0:
            # 【2026-12-14】走り直しのために、シナリオ・運転者の種類・各歩の操作を記録し、開始点の候補を探す
            import copy
            self._rs_ctx = {"scen": copy.deepcopy(scen), "kinds": [d.name for d in drivers], "logs": {}, "seen": set()}
            self._rs_last_ctx = self._rs_ctx
            drivers = [_Rec(d, self, self._rs_ctx["logs"]) for d in drivers]
        self.sim.setup(scen, drivers)
        self.sim.run()
        self._rs_ctx = None
        trans, rets, steps = [], [], 0
        lives = [u for u in self.sim.units if isinstance(u, MS.LifeUnit)]
        for u in lives:
            if u.trans:
                trans += S.to_nstep_split(u.trans, self.dwell_nstep, self.run_nstep)
            steps += len(u.recs)
            if u.recs:
                rets.append(sum(r["r"] for r in u.recs))
        self.n_ma += 1
        info = {"pid": self.pid, "steps": steps, "reward": float(np.mean(rets)) if rets else 0.0, "start": "ma",
                "goal": all(u.event("arr", MS.LAST) is not None for u in lives), "failed": any(u.fail for u in lives),
                "reason": "；".join(f"{u.name}:{u.fail[1]}" for u in lives if u.fail), "snapshots": 0, "ontime": False,
                "suspended": bool(self.sim.suspended), "demo": False, "demo_steps": 0, "ontime_trains": False,
                "pre_snaps": 0, "long_snaps": 0, "ma_trains": len(lives), "ma_drivers": [d.name for d in drivers]}
        if not trans:
            return np.zeros(0, np.float32), [], np.zeros(0, np.float32), [], self.pid, info
        td = self._td_errors(trans)
        is_dw = np.array([t[8] for t in trans], dtype=bool)
        tr_run = [t for t, d in zip(trans, is_dw) if not d]
        tr_dw = [t for t, d in zip(trans, is_dw) if d]
        return td[~is_dw], tr_run, td[is_dw], tr_dw, self.pid, info


class LearnerMA(_LearnerBase):
    """単独版の Learner。INIT_RUN があれば、その重みから始める（追加学習）。
    LR_WARMUP（サイクル）が正なら、学習率を 0 から本来の値（1e-4）まで、そのサイクル数で直線に上げる。
    11/16 の8分の試し（単独の重み 17,600 から・立ち上げなし）では、リプレイが30エピソード分のうちに学習を始めて
    単独の42ケースが 失敗0・報酬7,196 → 50サイクルで失敗5・5,439 に崩れたため（単独版の再開は200エピソード集めてから始める）。"""
    INIT_RUN = None
    INIT_CYCLE = None
    LR_WARMUP = 0
    LR_BASE = 1e-4

    def __init__(self, *args, warmup_offset=0, **kw):
        # 【2026-12-17 --lr-warmup-once】作り直した Learner に、それまでの学習の回数（1000×作り直した回数）を渡す。
        # 学習率の立ち上げはこの回数を足して数える（既定0＝今までどおり、作り直すたびに0から立ち上げ直す）
        super().__init__(*args, **kw)
        self.warmup_offset = int(warmup_offset)

    def update_network(self, run_minibatchs, dwell_minibatchs):
        # 【2026-11-27】--lr-base（LR_BASE）が既定の 1e-4 と違うときは、立ち上げが無くても当てる
        if self.LR_WARMUP > 0 or abs(self.LR_BASE - 1e-4) > 1e-12:
            f = (min(1.0, (self.n_cycles + self.warmup_offset + 1) / float(self.LR_WARMUP))
                 if self.LR_WARMUP > 0 else 1.0)
            lr = self.LR_BASE * f
            # 【2026-11-29 ①】停車用の網は学習率を DWELL_LR_SCALE 倍（既定1＝今までどおり）
            for opt, x in ((self.opt_run, lr), (self.opt_dw, lr * S.DWELL_LR_SCALE)):
                try:
                    opt.learning_rate.assign(x)
                except AttributeError:
                    opt.learning_rate = x
        if self.n_cycles % 500 == 0:          # 【2026-11-27】学習率が続いているかをログで確かめる（Learner の学習の回数・今の学習率）
            def _lr(opt):
                try:
                    return float(opt.learning_rate.numpy())
                except Exception:
                    return float(getattr(opt, "learning_rate", float("nan")))
            cur, cur_dw = _lr(self.opt_run), _lr(self.opt_dw)
            print(f"[LearnerMA] 学習の回数 {self.n_cycles}"
                  + (f"（立ち上げは前の Learner の分 {self.warmup_offset} を足して数える）" if self.warmup_offset else "")
                  + f"・学習率 {cur:.2e}（停車用 {cur_dw:.2e}）・"
                  f"アドバンテージ学習 α={S.ADV_ALPHA:g}（上限 {S.ADV_CLIP:g}）"
                  + (f"・停車用のターゲットネット 毎サイクル τ={S.DWELL_TAU:g}" if S.DWELL_TAU > 0 else ""),
                  flush=True)
        return super().update_network(run_minibatchs, dwell_minibatchs)

    def define_network(self):
        w = super().define_network()
        if self.INIT_RUN:
            c = self.INIT_CYCLE
            return self.load_weight_files(os.path.join(self.INIT_RUN, f"{c}.weights.h5"),
                                          os.path.join(self.INIT_RUN, f"{c}_dwell.weights.h5"))
        return w


TT7_DIRS = ("standard_curve_ymulti_tozai7", "input/f_train_ymulti_tozai7", "headway_table_ymulti_tozai7",
            "headway_table_ma_ymulti_tozai7", "stop_forecast_cache_tozai7")


def tt7_actor_pids(num_actors, k):
    """【2026-12-17 --tt7-actors】7時台の型で走らせる Actor の番号。ε（0.001〜0.4 の等間隔）が偏らないよう等間隔に選ぶ
    （6本のうち2本 → 1・4、3本 → 1・3・5）。"""
    k = int(k)
    if k <= 0:
        return []
    return sorted({min(num_actors - 1, int((j + 0.5) * num_actors / k)) for j in range(k)})


class _ActorFactory:
    """【2026-12-17 利用者の依頼「一つの DQN で学習できるよう」】S.main の make_actors が呼ぶ ActorSplit.remote(pid=…) の代わり。
    tt7_pids の Actor だけ環境変数 YMULTI_TOZAI_TT=7 で立ち上げる（設定・表・ダイヤはワーカーが読み込むときに決まるので、
    その Actor のエピソードは7時台の運転時分・停車・運転間隔・標準運転曲線で走る）。Q網・リプレイ・Learner・報酬NN は共有。"""

    def __init__(self, cls, tt7_pids):
        self.cls, self.tt7 = cls, set(int(p) for p in tt7_pids)

    def remote(self, **kw):
        if int(kw.get("pid", -1)) in self.tt7:
            return self.cls.options(runtime_env={"env_vars": {"YMULTI_TOZAI_TT": "7"}}).remote(**kw)
        return self.cls.remote(**kw)


class _LearnerFactory:
    """【2026-12-17 --lr-warmup-once】S.main が Learner を作る（最初と1000サイクルごとの作り直し）たびに、それまでの学習の回数を渡す。"""

    def __init__(self, cls, once):
        self.cls, self.once, self.k = cls, bool(once), 0

    def remote(self, **kw):
        off = 1000 * self.k if self.once else 0
        self.k += 1
        return self.cls.remote(**kw, warmup_offset=off)


def _write_ma_config(root, t0, cfg):
    """主ループが出力先を作るのを待ち、ma_config.json を書く（主ループは単独版のまま動くため）。"""
    for _ in range(600):
        cands = [d for d in glob.glob(os.path.join(root, OUT_DIR_NAME, "*_split")) if os.path.getmtime(d) >= t0 - 1]
        if cands:
            d = max(cands, key=os.path.getmtime)
            with open(os.path.join(d, "ma_config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            print(f"[apex_ma_ymulti] マルチの設定を書いた: {d}/ma_config.json")
            return
        time.sleep(1.0)


def _dry_run_restart(actor, weights, rep_run, rep_dw, n_each):
    """【2026-12-14】途中の開始点から走り直すエピソードの確かめ（dry-run の中）。
    ① 記録したマルチのエピソードを、開始点を終わりより後ろ（＝全部を記録の操作）にして走り直し、各列車の走り（時刻・位置・速度）が元と同じか
    ② 開始点の候補（種類ごとの数）③ 走り直しを種類ごとに n_each 本: 記録の操作が使えなかった歩・遷移の数・欠損。問題の一覧を返す。"""
    problems = []
    actor.ORIGIN_PROB, actor.MA_PROB = 0.0, 1.0
    p0 = actor.RESTART_PROB
    checked = False
    for k in range(8):
        before = {kk: len(q) for kk, q in actor._rs_pool.items()}
        actor.RESTART_PROB = 1e-12          # 記録だけ（走り直しは引かれない）
        actor.rollout(weights)
        actor.RESTART_PROB = p0
        ctx = actor._rs_last_ctx
        orig = {u.name: [(round(t[0], 3), round(t[1], 4), round(t[2], 3)) for t in u.traj]
                for u in actor.sim.units if isinstance(u, MS.LifeUnit)}
        got = {kk: len(q) - before[kk] for kk, q in actor._rs_pool.items()}
        print(f"[dry-run] ② 記録のエピソード {k + 1}（運転者 {'・'.join(ctx['kinds'])}）: 開始点の候補 "
              + "・".join(f"{kk} +{v}" for kk, v in got.items()), flush=True)
        if not checked and "dqn" in ctx["kinds"]:
            # ① 全部を記録の操作で走り直して、元の走りと同じか
            saved = {kk: list(q) for kk, q in actor._rs_pool.items()}
            for q in actor._rs_pool.values():
                q.clear()
            actor._rs_pool[actor.RESTART_KINDS[0]].append({"ctx": ctx, "unit": "", "T": 1e9})
            _r = actor._rollout_restart(weights)
            rep = {u.name: [(round(t[0], 3), round(t[1], 4), round(t[2], 3)) for t in u.traj]
                   for u in actor.sim.units if isinstance(u, MS.LifeUnit)}
            for kk, q in actor._rs_pool.items():
                q.clear()
                q.extend(saved[kk])
            ndiff = sum(1 for nm in orig if orig.get(nm) != rep.get(nm))
            print(f"[dry-run] ① 全部を記録の操作で走り直し: 元の走りと{'同じ' if ndiff == 0 else f'違う（{ndiff} 本）'}"
                  f"・記録の操作が使えなかった歩 {_r[5].get('restart_miss')}・遷移 {len(_r[1]) + len(_r[3])}（0 であること）", flush=True)
            if ndiff or _r[5].get("restart_miss") or len(_r[1]) + len(_r[3]):
                problems.append(f"全部を記録の操作で走り直した走りが元と違う（{ndiff} 本・使えなかった歩 {_r[5].get('restart_miss')}）")
            checked = True
    for kind in actor.RESTART_KINDS:
        if not actor._rs_pool[kind]:
            print(f"[dry-run] ③ 走り直し {kind}: 開始点の候補が無い", flush=True)
            continue
        saved = {kk: list(q) for kk, q in actor._rs_pool.items()}
        for kk, q in actor._rs_pool.items():
            if kk != kind:
                q.clear()
        for _ in range(n_each):
            t1 = time.time()
            td_r, tr_r, td_d, tr_d, _pid, info = actor._rollout_restart(weights)
            trans = list(tr_r) + list(tr_d)
            td = np.concatenate([np.asarray(td_r, np.float64).ravel(), np.asarray(td_d, np.float64).ravel()])
            n_bad = sum(int(not np.isfinite(float(t[2]))) for t in trans) + int((~np.isfinite(td)).sum())
            if n_bad:
                problems.append(f"走り直し {kind}: 欠損・無限大 {n_bad}")
            if not trans:
                problems.append(f"走り直し {kind}: 遷移が0本")
            if len(tr_r):
                rep_run.add(td_r, tr_r)
            if len(tr_d):
                rep_dw.add(td_d, tr_d)
            print(f"[dry-run] ③ 走り直し {kind}: 開始点 {info.get('restart_unit')} T={info.get('restart_T'):.0f}・遷移 走行 {len(tr_r)}"
                  f"・停車 {len(tr_d)}・記録の操作が使えなかった歩 {info.get('restart_miss')}・失敗 {info.get('reason') or 'なし'}"
                  f"（{time.time() - t1:.0f} 秒）", flush=True)
        for kk, q in actor._rs_pool.items():
            q.clear()
            q.extend(saved[kk])
    return problems


def _dry_run(args, n_each=2):
    """【2026-12-10 東西線の準備・利用者の依頼「DQN の学習が始められる手前までセッティング」】学習を始めずに、マルチの学習の部品を
    このプロセスの中で CPU で1回ずつ動かして確かめる（Ray・GPU は使わない。出力先は作らず、ファイルも書かない）。
      ① Learner が始める重みを読み、Q網の入力の次元が今の観測と同じか（足したばかりの入力の重みが0か）
      ② Actor のエピソードを種類ごとに n_each 本ずつ走らせる（マルチ・発車直後から始める短いエピソード・単独）。
         遷移の観測の次元・欠損（NaN）・無限大、報酬と TD 誤差が有限か、エピソードの終わり方
      ③ その遷移をリプレイに入れて Learner で1回だけ更新し、TD 誤差と更新後の重みが有限か
    ④ --keep-learner が無ければ、1000サイクルごとのメモリ対策と同じ手順で Learner を作り直し、今の重みが渡るか（2026-12-11）
    問題が無ければ 0、あれば 1 を返す。"""
    S._hide_gpu()
    from environment_ymulti import EnvironmentYMulti
    ns = EnvironmentYMulti.obs_size(True)
    t0 = time.time()
    problems = []
    print(f"[dry-run] 路線 {CFG.ROUTE}・観測 {ns} 次元・報酬NN {CFG.REWARD_NN_DIR or '作業フォルダ直下'}・"
          f"始める重み {args.init_run or 'なし（乱数）'}（{args.init_cycle}）・乖離の標準 {args.hw_std}・"
          f"マルチ {args.ma_prob:g}（ルール貪欲 {args.ma_rule_prob:g}・ATO {args.ma_ato_prob:g}）・"
          f"発車直後から {args.origin_prob:g}（{args.origin_steps} 歩）・停車の目標を発車の先まで {args.dwell_to_depart} 歩・"
          f"アドバンテージ学習 α={args.adv_alpha:g}・停車用の学習率 ×{args.dwell_lr_scale:g}（τ {args.dwell_tau:g}）", flush=True)
    # Actor を先に作る（環境が報酬NN を読むときに TensorFlow が GPU を隠したまま立ち上がり、Learner も CPU で動く）
    actor = ActorMA(pid=0, epsilon=0.1, gamma=0.9975, time_step=1.0, reward_mode="auto", seed=20261210,
                    stop_mode="rough", long_dwell_obs=True, run_nstep=args.run_nstep, demo_prob=args.demo_prob)
    if actor.env.num_states != ns:
        problems.append(f"Actor の環境の観測 {actor.env.num_states} 次元 ≠ {ns}")
    learner = LearnerMA(time_step=1.0, double_dqn=True, long_dwell_obs=True, target_sync=args.target_sync)
    weights = learner.define_network()
    run_w, dw_w = weights
    in_run, in_dw = int(np.asarray(run_w[0]).shape[0]), int(np.asarray(dw_w[0]).shape[0])
    if (in_run, in_dw) != (ns, ns):
        problems.append(f"Q網の入力 走行用 {in_run}・停車用 {in_dw} 次元 ≠ 観測 {ns} 次元")
    zero_rows = [i for i in range(in_run) if not np.any(np.asarray(run_w[0])[i])]
    print(f"[dry-run] ① Q網の入力 走行用 {in_run}・停車用 {in_dw} 次元（観測 {ns}）・重みが0の入力 "
          f"{(str(zero_rows[0] + 1) + '〜' + str(zero_rows[-1] + 1) + '次元') if zero_rows else 'なし'}"
          f"（{len(zero_rows)} 個。広げたばかりの重みなら新しい入力が0）", flush=True)
    kinds = ([("マルチ", {"ORIGIN_PROB": 0.0, "MA_PROB": 1.0})] * n_each
             + [("発車直後から", {"ORIGIN_PROB": 1.0})] * n_each
             + [("単独", {"ORIGIN_PROB": 0.0, "MA_PROB": 0.0})] * n_each)
    rep_run, rep_dw = S.Replay(buffer_size=2 ** 15), S.Replay(buffer_size=2 ** 13)
    for name, attrs in kinds:
        for k, v in attrs.items():
            setattr(actor, k, v)          # インスタンスの値（クラスの値は変えない）
        t1 = time.time()
        td_r, tr_r, td_d, tr_d, _pid, info = actor.rollout(weights)
        trans = list(tr_r) + list(tr_d)
        dims = sorted({int(np.asarray(t[0]).size) for t in trans} | {int(np.asarray(t[3]).size) for t in trans})
        n_bad = 0
        if dims == [ns]:
            obs = np.array([np.asarray(t[0], np.float64).ravel() for t in trans]
                           + [np.asarray(t[3], np.float64).ravel() for t in trans])
            n_bad += int((~np.isfinite(obs)).any(axis=1).sum())
        elif trans:
            problems.append(f"{name}: 遷移の観測の次元 {dims} ≠ {ns}")
        rew = np.array([t[2] for t in trans], np.float64)
        td = np.concatenate([np.asarray(td_r, np.float64).ravel(), np.asarray(td_d, np.float64).ravel()])
        n_bad += int((~np.isfinite(rew)).sum()) + int((~np.isfinite(td)).sum())
        if n_bad:
            problems.append(f"{name}: 欠損・無限大 {n_bad} 個")
        if not trans:
            problems.append(f"{name}: 遷移が0本")
        if len(tr_r):
            rep_run.add(td_r, tr_r)
        if len(tr_d):
            rep_dw.add(td_d, tr_d)
        extra = (f"・列車 {info.get('ma_trains')} 本（運転者 {'・'.join(info.get('ma_drivers') or [])}）"
                 if info.get("start") == "ma" else "")
        print(f"[dry-run] ② {name}: 開始 {info.get('start')}・{info.get('steps')} 歩・遷移 走行 {len(tr_r)}・停車 {len(tr_d)}"
              f"・観測の次元 {dims}・欠損と無限大 {n_bad}・報酬の平均 {float(info.get('reward', 0.0)):.2f}"
              f"・終点 {'着' if info.get('goal') else 'まだ'}・失敗 {info.get('reason') or 'なし'}"
              f"{'・運転見合わせ' if info.get('suspended') else ''}{extra}（{time.time() - t1:.0f} 秒）", flush=True)
    if args.restart_prob > 0:
        problems += _dry_run_restart(actor, weights, rep_run, rep_dw, n_each)
    rc, dc = rep_run.count, rep_dw.count
    run_mb = S.sample_batches(rep_run, 2, min(64, rc), 0.4) if rc else []
    dw_mb = S.sample_batches(rep_dw, 2, min(32, dc), 0.4) if dc else []
    (w_run2, w_dw2), out_run, out_dw = learner.update_network(run_mb, dw_mb)
    td_up = np.array(list(out_run[1]) + list(out_dw[1]), np.float64)
    finite_w = all(np.isfinite(np.asarray(w)).all() for w in list(w_run2) + list(w_dw2))
    moved = max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in zip(w_run2, run_w))
    if not (np.isfinite(td_up).all() and finite_w):
        problems.append("Learner の更新で TD 誤差か重みに欠損・無限大")
    print(f"[dry-run] ③ Learner の1回の更新: リプレイ 走行 {rc}・停車 {dc} 本・ミニバッチ 走行 {len(run_mb)}・停車 {len(dw_mb)}・"
          f"TD 誤差の絶対値の平均 {float(np.mean(np.abs(td_up))) if len(td_up) else float('nan'):.3f}・重みは有限 {finite_w}・"
          f"重みの変化の最大 {moved:.2e}（学習率の立ち上げの最初なので小さい）", flush=True)
    # ④【2026-12-11 利用者の依頼「Learner を1000サイクルごとに再起動させるロジックはそのまま適用（メモリ不足解消のため）」】
    #   主ループの [Memory Reset]（--keep-learner なし）と同じ手順で Learner を作り直す: 新しい Learner → define_network（始める重みを読む）
    #   → set_weights（今の重み）。作り直した Learner の Q が元の Learner と同じか（今の重みが渡るか）と、立ち上げの学習率を確かめる
    if args.keep_learner:
        print("[dry-run] ④ --keep-learner なので Learner は作り直さない（1000サイクルごとのメモリ対策は Actor・Tester だけ）", flush=True)
    else:
        off = 1000 if args.lr_warmup_once else 0          # 【2026-12-17】立ち上げを最初の1回だけ（作り直しの1回目と同じ値を渡す）
        learner2 = LearnerMA(time_step=1.0, double_dqn=True, long_dwell_obs=True, target_sync=args.target_sync, warmup_offset=off)
        learner2.define_network()
        learner2.set_weights((w_run2, w_dw2))
        X = np.vstack([np.asarray(t[0], np.float32).reshape(1, -1) for t in (list(tr_r) + list(tr_d))[:256]])
        d_run = float(np.max(np.abs(learner2.qrun(X).numpy() - learner.qrun(X).numpy()))) if len(X) else float("nan")
        d_dw = float(np.max(np.abs(learner2.qdw(X).numpy() - learner.qdw(X).numpy()))) if len(X) else float("nan")
        lr0 = LearnerMA.LR_BASE * (min(1.0, (1.0 + off) / float(LearnerMA.LR_WARMUP)) if LearnerMA.LR_WARMUP > 0 else 1.0)
        if not (d_run == 0.0 and d_dw == 0.0):
            problems.append(f"作り直した Learner の Q が元と違う（走行用 {d_run:.2e}・停車用 {d_dw:.2e}）")
        print(f"[dry-run] ④ Learner の作り直し（1000サイクルごとのメモリ対策・--keep-learner なし）: 作り直した Learner と元の Learner の Q の差の最大 "
              f"走行用 {d_run:.2e}・停車用 {d_dw:.2e}（{len(X)} 状態。今の重みが渡る）・学習の回数 {learner2.n_cycles} から・"
              f"作り直した直後の学習率 {lr0:.2e}（立ち上げ {LearnerMA.LR_WARMUP} サイクルを"
              f"{'最初の1回だけ' if args.lr_warmup_once else '作り直すたびにやり直す'}・"
              f"Adam の記憶も初めから）", flush=True)
        del learner2
    print(f"[dry-run] 結果: {'問題なし' if not problems else '問題あり → ' + ' / '.join(problems)}"
          f"（{time.time() - t0:.0f} 秒。学習は始めていない・出力先もファイルも作っていない）", flush=True)
    return 0 if not problems else 1


def main():
    ap = argparse.ArgumentParser(description="複数列車の協調運転の学習（マルチエージェント化 M2）")
    ap.add_argument("--route", default=None, choices=["base", "ext5", "tozai"],
                    help="路線（既定は環境変数 YMULTI_ROUTE、無ければ base＝羽前成田→白兎→蚕桑。ext5＝5駅・2026-11-25。"
                         "tozai＝東西線 東陽町→日本橋・2026-12-04〔始める重みは apex_tozai_ymulti.py の run〕）")
    ap.add_argument("--actors", type=int, default=6)
    ap.add_argument("--ma-prob", type=float, default=0.7, help="マルチのエピソードの割合（残りは単独のエピソード）")
    ap.add_argument("--ma-rule-prob", type=float, default=0.15, help="マルチのエピソードで列車の運転者をルール貪欲（お手本）にする確率")
    ap.add_argument("--ma-ato-prob", type=float, default=0.15, help="同じく ATO にする確率（遷移は記録しない）")
    ap.add_argument("--est", default="tstd", choices=["tstd", "speed", "plan"], help="先行が次駅に着く時刻の推定")
    ap.add_argument("--init-run", default=None, help="単独の重みから続けるときの run（data_ymulti/<run>）")
    ap.add_argument("--init-cycle", type=int, default=None, help="その run のサイクル（既定は失敗0で報酬の合計が最も高いもの）")
    ap.add_argument("--lr-warmup-cycles", type=int, default=None,
                    help="学習率を0から本来の値まで上げるサイクル数（既定: 単独の重みから続けるなら1000・最初からなら0）")
    ap.add_argument("--keep-learner", action="store_true",
                    help="1000サイクルごとのメモリ対策で Learner を作り直さない（学習の回数・学習率の立ち上げ・Adam の記憶を続ける。2026-11-27 試し①）")
    ap.add_argument("--lr-base", type=float, default=1e-4, help="学習率（立ち上げのあとの値。既定 1e-4。2026-11-27 試し②）")
    ap.add_argument("--max-cycles", type=int, default=None,
                    help="このサイクルのテストの結果を書いたら止める（既定は止めない。テストは次のテストの時に集まるので、例えば 4000 まで見るなら 4200）")
    ap.add_argument("--test-interval", type=int, default=None, help="既定は base 100・ext5 200（5駅のテスト75ケースは約12分）")
    ap.add_argument("--target-sync", type=int, default=S.TARGET_SYNC)
    ap.add_argument("--demo-prob", type=float, default=S.DEMO_PROB, help="単独のエピソードで規則どおりの走りに切り替える確率（単独版と同じ）")
    ap.add_argument("--run-nstep", type=int, default=S.RUN_NSTEP)
    ap.add_argument("--hw-std", default=None, choices=["ma", "single"],
                    help="マルチのエピソードの列車間隔の乖離の標準（2026-11-26）: ma＝マルチの間隔の標準表（全列車が標準運転・定時なら0）・"
                         "single＝本体の表（11/26 までと同じ）。既定は 5駅 ma・今の2区間 single。単独のエピソードはいつも本体の表")
    # 【2026-11-27】制限速度の超過への対策（apex_ext5_ymulti と同じ。値はこのファイルの先頭で環境変数にしてある）
    ap.add_argument("--limit-obs", action="store_true",
                    help="観測の末尾に制限速度の余裕を2次元足す（63 → 65次元。始める重みも65次元〔apex_ext5_ymulti --limit-obs の run か "
                         "expand_dqn_obs_ymulti.py で広げたもの〕）")
    ap.add_argument("--overspeed-fail", action="store_true",
                    help="走行中に制限速度を +0.5km/h より超えたら失敗として打ち切る（マルチ・単独のエピソードとテスト）")
    # 【2026-12-04 設計図 §18.25】規則の状況の観測（値はこのファイルの先頭で環境変数にしてある）
    ap.add_argument("--rule-obs", action="store_true",
                    help="観測の末尾に規則の状況を10次元足す（65 → 75次元。--limit-obs と一緒に使う。始める重みも75次元〔expand_dqn_obs_ymulti.py --to 75 で広げたもの〕）："
                         "走行中の運転モード4・今惰行したときの次駅の着の遅れ・日中か・駅間停車防止の再力行と惰行に移る速度との差2・自列車の遅れ・取り戻す目標の遅れ")
    # 【2026-12-10】時刻表の観測（値はこのファイルの先頭で環境変数にしてある。東西線だけ）
    ap.add_argument("--tt-obs", action="store_true",
                    help="観測の末尾に時刻表の観測を10次元足す（75 → 85次元。東西線〔--route tozai〕で --limit-obs --rule-obs と一緒に使う。"
                         "始める重みも85次元〔apex_tozai_ymulti --tt-obs の run か expand_dqn_obs_ymulti.py --to 85 で広げたもの〕）："
                         "発車時刻までの残り・時刻表の停車の残り・停車駅の時刻表の停車・区間の運転時分・余裕時分・取り戻せる余地・予定の列車間隔・"
                         "先行の遅れ・先行の停車の延び・先行の発車予定までの残り")
    # 【2026-11-29 設計図 §18.17】アドバンテージ学習（値はこのファイルの先頭で環境変数にしてある）
    ap.add_argument("--adv-alpha", type=float, default=0.0,
                    help="アドバンテージ学習の α（0＝今までどおり。0.9 なら小さい Q の差を10倍に広げる）")
    ap.add_argument("--adv-clip", type=float, default=10.0, help="アドバンテージ学習の補正の上限（α×上限 を超えて下げない）")
    # 【2026-11-29 設計図 §18.18】① 停車用の網だけ学習をゆっくりにする（値はこのファイルの先頭で環境変数にしてある）
    ap.add_argument("--dwell-lr-scale", type=float, default=1.0,
                    help="停車用の網の学習率の倍率（1＝今までどおり。0.25 なら走行用の 1/4）")
    ap.add_argument("--dwell-tau", type=float, default=0.0,
                    help="停車用のターゲットネットを毎サイクル今の網へ近づける割合（0＝今までどおり --target-sync サイクルごとに写す）")
    # 【2026-11-29 設計図 §18.18】③ 羽前成田を発車した直後から始める短いエピソード
    ap.add_argument("--origin-prob", type=float, default=0.0,
                    help="エピソードのうち、羽前成田の発車直後（単独のテストの始まりと同じ形の状態）から --origin-steps 歩だけ走る"
                         "短いエピソードにする割合（0＝今までどおり）")
    ap.add_argument("--origin-steps", type=int, default=30, help="その短いエピソードの長さ（歩。停滞は約8秒で起きる）")
    # 【2026-12-03 設計図 §18.20】停車中の目標を発車の先まで延ばす（値はこのファイルの先頭で環境変数にしてある）
    ap.add_argument("--dwell-to-depart", type=int, default=0,
                    help="停車中に始まる遷移の目標を、実際に発車するまでの報酬（＋発車のあと停車の n ステップ−1 歩）を足して走行用の網の"
                         "価値につなぐ。値は延ばす上限の歩（停車中は1秒。発車がそれより先なら上限まで足して停車用の網につなぐ）。0＝今までどおり（5歩）")
    # 【2026-12-04 v30・設計図 §18.23】日中のエピソード
    ap.add_argument("--daytime-prob", type=float, default=0.0,
                    help="マルチのエピソードのうち日中（300秒間隔・ma_scenarios_ymulti.sample_daytime_episode_ext5）にする割合（0＝今までどおり。5駅だけ）")
    # 【2026-12-10】学習を始めずに部品だけ確かめる（既定は使わない＝今までどおり学習を始める）
    ap.add_argument("--restart-prob", type=float, default=0.0,
                    help="【2026-12-14】マルチのエピソードの途中の開始点（長い停車のあとの発車・下り勾配で帯の上端の近く・先行の延びの観測）から"
                         "DQN で走り直すエピソードの割合（0＝今までどおり）")
    ap.add_argument("--restart-dispatch-weight", type=float, default=0.0,
                    help="【2026-12-15】走り直しの開始点に「指令の待ちが解けたあと」（dispatch_go）を足し、ほかの種類（重み1）に対するこの重みで選ぶ"
                         "（0＝足さない＝今までどおり）")
    ap.add_argument("--restart-dispatch-max-s", type=float, default=60.0,
                    help="【2026-12-15】dispatch_go の開始点: 待ちが解けてから駅に留めておく秒の上限（0〜この値の一様乱数）")
    ap.add_argument("--tt7-actors", type=int, default=0,
                    help="【2026-12-17・東西線だけ】7時台の型（YMULTI_TOZAI_TT=7）で走らせる Actor の数（既定0＝全 Actor が8時台＝今までどおり）。"
                         "Q網・Learner・報酬NN は共有し、テスト（Tester）は8時台のまま。7時台の評価を入れた報酬NN で使う")
    ap.add_argument("--lr-warmup-once", action="store_true",
                    help="【2026-12-17】学習率の立ち上げ（--lr-warmup-cycles）を最初の1回だけにする（Learner は今までどおり1000サイクルごとに"
                         "作り直す〔メモリ対策〕。作り直した Learner に学習の回数を渡すだけで、Adam の記憶は初めから）")
    ap.add_argument("--dry-run", action="store_true",
                    help="学習を始めずに、Learner の始める重みの読み込み・Actor のエピソード（マルチ・発車直後から・単独を2本ずつ）・"
                         "Learner の1回の更新をこのプロセスの中で CPU で動かして確かめる（出力先もファイルも作らない）")
    args = ap.parse_args()
    if args.rule_obs and not args.limit_obs:
        raise SystemExit("--rule-obs は --limit-obs と一緒に使う（観測は 63 → 65〔制限速度の余裕〕→ 75〔規則の状況〕の順に末尾に足す）")
    if args.tt_obs and not (args.rule_obs and CFG.LINE == "tozai"):
        raise SystemExit("--tt-obs は東西線（--route tozai）で --limit-obs --rule-obs と一緒に使う（75 → 85〔時刻表の観測〕）")
    if not (0.0 <= args.daytime_prob <= 1.0) or (args.daytime_prob > 0 and CFG.ROUTE != "ext5"):
        # 【2026-12-04】東西線の日中（10時以降 300秒）は運転時分・停車が8時台と違うので、全時間帯へ広げる段で足す
        raise SystemExit(f"--daytime-prob は 0〜1 で、5駅（--route ext5）のときだけ使える（東西線の日中はまだ無い）: {args.daytime_prob}")
    if abs(S.ADV_ALPHA - args.adv_alpha) > 1e-12 or abs(S.ADV_CLIP - args.adv_clip) > 1e-12:
        raise SystemExit(f"アドバンテージ学習の値が読み込みと違います: {S.ADV_ALPHA}・{S.ADV_CLIP} 対 {args.adv_alpha}・{args.adv_clip}")
    if abs(S.DWELL_LR_SCALE - args.dwell_lr_scale) > 1e-12 or abs(S.DWELL_TAU - args.dwell_tau) > 1e-12:
        raise SystemExit(f"停車用の網の値が読み込みと違います: {S.DWELL_LR_SCALE}・{S.DWELL_TAU} 対 {args.dwell_lr_scale}・{args.dwell_tau}")
    if not (0.0 <= args.origin_prob < 1.0) or args.origin_steps < 1:
        raise SystemExit(f"--origin-prob は 0 以上 1 未満・--origin-steps は 1 以上: {args.origin_prob}・{args.origin_steps}")
    if S.DWELL_TO_DEPART_MAX != int(args.dwell_to_depart) or args.dwell_to_depart < 0:
        raise SystemExit(f"--dwell-to-depart は 0 以上で、読み込みと同じであること: {S.DWELL_TO_DEPART_MAX} 対 {args.dwell_to_depart}")
    if not (0.0 <= args.dwell_tau <= 1.0) or args.dwell_lr_scale <= 0.0:
        raise SystemExit(f"--dwell-tau は 0〜1・--dwell-lr-scale は正: {args.dwell_tau}・{args.dwell_lr_scale}")

    root = os.path.abspath(os.path.dirname(__file__))
    if args.route and args.route != CFG.ROUTE:
        raise SystemExit(f"--route {args.route} と読み込んだ路線 {CFG.ROUTE} が違います")
    if args.test_interval is None:
        args.test_interval = 200 if CFG.ROUTE in ("ext5", "tozai") else 100      # 5駅・東西線のテストは75ケース
    if args.init_run and args.init_cycle is None:
        import eval_ma_ymulti as E          # 既定のサイクル（分析で選んだもの）か、失敗0で報酬の合計が最も高いサイクルを選ぶだけ
        args.init_cycle = E.dqn_pick_cycle(args.init_run)
    if args.init_run:
        args.init_run = os.path.abspath(args.init_run)
        # 【2026-11-27】始める重みの観測の次元が今の観測（--limit-obs なら65）と同じかを確かめる（apex_ext5_ymulti と同じ）
        from environment_ymulti import EnvironmentYMulti
        _rc = os.path.join(args.init_run, "run_config.json")
        ns_init = int(json.load(open(_rc, encoding="utf-8")).get("num_states", 63)) if os.path.exists(_rc) else 63
        ns_now = EnvironmentYMulti.obs_size(True)
        if ns_init != ns_now:
            raise SystemExit(f"始める重みの観測 {ns_init} 次元と今の観測 {ns_now} 次元が違います"
                             f"（--limit-obs・--rule-obs・--tt-obs の有無を確かめる。75・85次元は expand_dqn_obs_ymulti.py --to 75／--to 85 で広げる）: {args.init_run}")
        for suf in ("", "_dwell"):
            p = os.path.join(args.init_run, f"{args.init_cycle}{suf}.weights.h5")
            if not os.path.exists(p):
                raise FileNotFoundError(p)
    ActorMA.MA_PROB, ActorMA.RULE_PROB, ActorMA.ATO_PROB, ActorMA.EST = (args.ma_prob, args.ma_rule_prob,
                                                                         args.ma_ato_prob, args.est)
    import ma_headway_table_ymulti as MHT
    if args.hw_std is None:
        args.hw_std = MHT.default_mode()
    if args.hw_std == "ma":
        MHT.MAHeadwayTable()            # 表が無ければここで止める（Actor が立ち上がってから止まらないように）
    ActorMA.HW_STD = args.hw_std
    ActorMA.ORIGIN_PROB, ActorMA.ORIGIN_STEPS = float(args.origin_prob), int(args.origin_steps)     # 【2026-11-29 ③】
    ActorMA.DAYTIME_PROB = float(args.daytime_prob)                                                  # 【2026-12-04 v30】
    if not (0.0 <= args.restart_prob < 1.0):
        raise SystemExit(f"--restart-prob は 0 以上 1 未満: {args.restart_prob}")
    ActorMA.RESTART_PROB = float(args.restart_prob)                                                  # 【2026-12-14】
    if args.restart_dispatch_weight > 0:
        # 【2026-12-15 利用者「2で進めて」】指令の待ちが解けたあとの開始点（dispatch_go）を足し、重みを付けて選ぶ
        ActorMA.RESTART_KINDS = tuple(ActorMA.RESTART_KINDS) + ("dispatch_go",)
        ActorMA.RESTART_WEIGHTS = {"dispatch_go": float(args.restart_dispatch_weight)}
        ActorMA.RESTART_DISPATCH_MAX_S = float(args.restart_dispatch_max_s)
    if args.lr_warmup_cycles is None:
        args.lr_warmup_cycles = 1000 if args.init_run else 0
    LearnerMA.INIT_RUN, LearnerMA.INIT_CYCLE = args.init_run, args.init_cycle
    LearnerMA.LR_WARMUP = int(args.lr_warmup_cycles)
    LearnerMA.LR_BASE = float(args.lr_base)
    S.KEEP_LEARNER = bool(args.keep_learner)
    S.MAX_CYCLES = args.max_cycles
    tt7_pids = tt7_actor_pids(args.actors, args.tt7_actors)
    if args.tt7_actors:
        if CFG.LINE != "tozai" or CFG.TOZAI_TT != "8":
            raise SystemExit(f"--tt7-actors は東西線（--route tozai）で、本体の時刻表の型が8時台のときだけ使える: {CFG.ROUTE}・{CFG.TOZAI_TT}")
        if not (0 < args.tt7_actors < args.actors):
            raise SystemExit(f"--tt7-actors は 1 以上 --actors 未満（8時台の Actor を残す）: {args.tt7_actors}・{args.actors}")
        miss = [d for d in TT7_DIRS if not os.path.isdir(os.path.join(os.path.abspath(os.path.dirname(__file__)), d))]
        if miss:
            raise SystemExit(f"7時台の表がありません（logs/tozai_20261217/tt7/build_tt7.sh で作る）: {miss}")
    if args.dry_run:                # 【2026-12-10】学習は始めない（Ray も出力先も使わない）
        raise SystemExit(_dry_run(args))
    S.ActorSplit = _ActorFactory(ray.remote(ActorMA), tt7_pids)
    S.LearnerSplit = _LearnerFactory(ray.remote(num_gpus=1)(LearnerMA), args.lr_warmup_once)
    S.CFG.DATA_DIR = OUT_DIR_NAME                 # このプロセスの中だけ（出力先を data_ma_ymulti/ にする）
    os.makedirs(os.path.join(root, OUT_DIR_NAME), exist_ok=True)
    import eval_ma_ymulti as E
    cfg = {"作成": datetime.datetime.now().isoformat(timespec="seconds"),
           "ma_prob": args.ma_prob, "ma_rule_prob": args.ma_rule_prob, "ma_ato_prob": args.ma_ato_prob,
           "est_method": args.est, "init_run": args.init_run, "init_cycle": args.init_cycle,
           "lr_warmup_cycles": args.lr_warmup_cycles, "lr_base": args.lr_base,
           # 【2026-12-17】立ち上げを最初の1回だけ・7時台の Actor（どちらも既定は書かない＝今までの ma_config と同じ）
           **({"lr_warmup_once": True} if args.lr_warmup_once else {}),
           **({"tt7_actor_pids": tt7_pids, "tt7_actors": int(args.tt7_actors)} if tt7_pids else {}), "keep_learner": bool(args.keep_learner), "max_cycles": args.max_cycles, "hw_std": args.hw_std,
           "limit_obs": bool(CFG.LIMIT_OBS), "overspeed_fail": bool(CFG.OVERSPEED_FAIL), "reward_nn_dir": CFG.REWARD_NN_DIR,
           "rule_obs": bool(CFG.RULE_OBS and CFG.LIMIT_OBS),                      # 【2026-12-04】規則の状況の観測（75次元）
           # 【2026-12-10】時刻表の観測（85次元・東西線だけ。山形の ma_config は今までどおりこの鍵を書かない）
           **({"tt_obs": bool(CFG.TT_OBS and CFG.RULE_OBS and CFG.LIMIT_OBS)} if CFG.LINE == "tozai" else {}),
           "adv_alpha": float(args.adv_alpha), "adv_clip": float(args.adv_clip),
           # 【2026-11-29 §18.18】① 停車用の網の学習率の倍率・ターゲットネットを毎サイクル近づける割合／③ 羽前成田の発車直後から始める短いエピソード
           "dwell_lr_scale": float(args.dwell_lr_scale), "dwell_tau": float(args.dwell_tau),
           "origin_prob": float(args.origin_prob), "origin_steps": int(args.origin_steps),
           # 【2026-12-03 §18.20】停車中の目標を発車の先まで延ばす上限（歩。0＝今までどおり）
           "dwell_to_depart_max": int(args.dwell_to_depart),
           # 【2026-12-04 v30】マルチのエピソードのうち日中（300秒間隔）にする割合（0＝今までどおり）
           "daytime_prob": float(args.daytime_prob),
           # 【2026-12-14】マルチのエピソードの途中の開始点から走り直す割合（0＝今までどおり。山形の ma_config は 0 なら書かない）
           **({"restart_prob": float(args.restart_prob), "restart_kinds": list(ActorMA.RESTART_KINDS)} if args.restart_prob > 0 else {}),
           **({"restart_weights": dict(ActorMA.RESTART_WEIGHTS), "restart_dispatch_max_s": float(ActorMA.RESTART_DISPATCH_MAX_S)}
              if (args.restart_prob > 0 and ActorMA.RESTART_WEIGHTS) else {}),
           "code_dir": root,
           # 【2026-11-19】説明の文字列だけ直した（11/18 から引き方は「間隔120秒か90〜119秒・羽前成田の発車で前の列車と90秒以上」。
           #  11/19 01:38 の run の ma_config.json には古い「60〜150秒」が書かれているが、実際の引き方は 11/18 14:53 の新しいもの）
           "route": CFG.ROUTE, "test_interval": args.test_interval,
           "episode_sampler": ("ma_scenarios_ymulti.sample_train_episode_ext5（3〜5本〔5本が半分〕・間隔120秒か90〜119秒・羽前成田の発車で前の列車と"
                               f"{MSC.MIN_HW:.0f}秒以上・初期の遅れ・白兎／蚕桑／鮎貝の延び・走行表の先行0.3〔無ければ標準運転の先行〕・"
                               "後続モデル0.3・指令0.15〔4駅・最短＋指数分布〕・β）" if CFG.ROUTE == "ext5" else
                               "ma_scenarios_ymulti.sample_train_episode_tozai（3〜5本〔5本が半分〕・間隔140秒か110〜139秒・東陽町の発車で前の列車と"
                               f"{MSC.MIN_HW:.0f}秒以上・初期の遅れ・木場／門前仲町／茅場町の延び・走行表の先行0.3〔無ければ標準運転の先行〕・"
                               "後続モデル0.3〔BackwardTrainTozai〕・指令0.15〔4駅・山形の停車＋駅の標準停車の差〕・β）" if CFG.ROUTE == "tozai" else
                               "ma_scenarios_ymulti.sample_train_episode（2〜4本・間隔120秒か90〜119秒・羽前成田の発車で前の列車と"
                               f"{MSC.MIN_HW:.0f}秒以上・初期の遅れ・白兎の延び・"
                               "走行表の先行0.3〔無ければダイヤどおりの先行〕・後続モデル0.3・指令0.15〔最短＋指数分布〕・β）"),
           "drivers": "DQN（共有の Q網・ε探索）・ルール貪欲（お手本・遷移を記録）・ATO（遷移を記録しない）",
           "versions": E.versions()}
    threading.Thread(target=_write_ma_config, args=(root, time.time(), cfg), daemon=True).start()
    print(f"[apex_ma_ymulti] 路線 {CFG.ROUTE}（{'→'.join(MS.ROUTE_NAMES[1:])}・テスト {args.test_interval} サイクルごと・"
          f"報酬NN {CFG.REWARD_NN_DIR or '作業フォルダ直下'}・出力 {OUT_DIR_NAME}/）/ "
          f"マルチのエピソード {args.ma_prob:.2f}（運転者: ルール貪欲 {args.ma_rule_prob:.2f}・ATO "
          f"{args.ma_ato_prob:.2f}・残りは DQN）/ 先行の到着の推定 {args.est} / "
          + (f"単独の重みから続ける: {args.init_run} サイクル {args.init_cycle}" if args.init_run else "最初から")
          + f" / 学習率 {args.lr_base:g}・立ち上げ {args.lr_warmup_cycles} サイクル"
          + f"（{'Learner を続ける＝立ち上げは最初だけ' if args.keep_learner else ('1000サイクルごとに Learner を作り直す・立ち上げは最初だけ（Adam の記憶は初めから）' if args.lr_warmup_once else '1000サイクルごとに Learner を作り直す＝立ち上げもやり直す')}）"
          + (f" / 7時台の型の Actor {len(tt7_pids)} 本（番号 {tt7_pids}・残り {args.actors - len(tt7_pids)} 本は8時台）" if tt7_pids else "")
          + f" / 乖離の標準 {args.hw_std}"
          + f" / 制限速度の余裕の観測 {'あり' if CFG.LIMIT_OBS else 'なし'}・規則の状況の観測 {'あり' if (CFG.RULE_OBS and CFG.LIMIT_OBS) else 'なし'}"
          + (f"・時刻表の観測 {'あり' if (CFG.TT_OBS and CFG.RULE_OBS and CFG.LIMIT_OBS) else 'なし'}" if CFG.LINE == "tozai" else "")
          + f"（観測 {__import__('environment_ymulti').EnvironmentYMulti.obs_size(True)} 次元）・超過の打ち切り {'あり' if CFG.OVERSPEED_FAIL else 'なし'}"
          + (f" / アドバンテージ学習 α={args.adv_alpha:g}・上限 {args.adv_clip:g}" if args.adv_alpha > 0 else "")
          + (f" / ① 停車用の網 学習率 {args.dwell_lr_scale:g} 倍・ターゲットネット "
             + (f"毎サイクル τ={args.dwell_tau:g}" if args.dwell_tau > 0 else f"{args.target_sync} サイクルごと")
             if (args.dwell_lr_scale != 1.0 or args.dwell_tau > 0) else "")
          + (f" / ③ 羽前成田の発車直後から {args.origin_steps} 歩のエピソード {args.origin_prob:.2f}" if args.origin_prob > 0 else "")
          + (f" / 停車中の目標を発車の先まで延ばす（上限 {args.dwell_to_depart} 歩）" if args.dwell_to_depart > 0 else "")
          + (f" / 途中の開始点から走り直す {args.restart_prob:.2f}（{'・'.join(ActorMA.RESTART_KINDS)}）" if args.restart_prob > 0 else "")
          + (f"・重み {ActorMA.RESTART_WEIGHTS}・待ちが解けてから留める 0〜{ActorMA.RESTART_DISPATCH_MAX_S:.0f}秒"
             if (args.restart_prob > 0 and ActorMA.RESTART_WEIGHTS) else ""),
          flush=True)
    S.main(num_actors=args.actors, stop_mode="rough", test_interval=args.test_interval, target_sync=args.target_sync,
           demo_prob=args.demo_prob, run_nstep=args.run_nstep, long_dwell_obs=True)


if __name__ == "__main__":
    main()
