# -*- coding: utf-8 -*-
"""
複数列車の協調運転（マルチエージェント化）の**評価の入口**（2026-11-16・利用者の依頼・`docs_マルチエージェント_設計.md` §4.7・§6・§7）。

できること:
  - 協調のテストケース（MA00〜MA21。`ma_scenarios_ymulti`）を、運転者を選んで回す（全列車 ATO・標準運転・ルール貪欲・単独の DQN）
  - 物差し（設計図 §6.1）: 必須＝駅間停車の秒・失敗、主＝各駅の乗客の平均待ち時間 W＝Σh²/(2Σh)、副＝遅れ・力行エネルギー、
    参考＝ノッチの切り替え・5秒未満のノッチ操作・CBTC に抑えられた秒・最小車間・報酬NN（とルール報酬）の割引収益・モードの割合
  - 図: ダイヤ（全列車・標準ダイヤ）・列車ごとの運転曲線（実際のモードで色分け）・まとめの棒グラフ
  - ランダム評価（`--random N`。同じエピソードを運転だけ変えて走らせ、ATO との差の95%信頼区間を出す）
  - 単独版との一致テスト（`--check-consistency`。設計図 §4.7 の1〜3）

運転者:
  ato  … 既存 ATO の模倣（ato_curve_ymulti.ATOPolicy。指令は見ない・遅れを取り戻さない）
  std  … 標準運転（standard_policy_ymulti。v_std に沿う・停車30秒）
  rule … ルール報酬の1歩貪欲（プロンプトの規則どおりの運転。各ノッチを1歩試す）
  dqn  … 単独で学んだ DQN（走行用・停車用の Q網）。既定は data_ymulti/20261114220352_split の、テスト42ケースで失敗0のうち報酬の合計が最も高いサイクル
失敗した列車は以後 ATO に任せて走らせ続ける（物差しの「失敗」に数える）。報酬は本体の本番の報酬NN（今は v22 種3・162列）。

実行（GPU は使わない。学習中の DQN があっても回せるよう nice をつける）:
  # 一致テスト（1: 特権ありで差0 ／ 2: CBTC で見える量だけでの差 ／ 3: 全列車標準運転で真ん中の列車の乖離）
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --check-consistency
  # 協調のテスト（全列車 ATO・標準運転・ルール貪欲・単独 DQN）
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --drivers ato std rule dqn
  # 一部のケースだけ・DQN の重みを指定
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --cases MA03 MA19 --drivers dqn --dqn-run data_ymulti/<run> --dqn-cycle <cycle>
  # ランダム評価200本（ATO との対の比べ）
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --random 200 --drivers ato std rule dqn --no-fig
  # 【2026-11-25】5駅（ext5）で学んだ DQN をこの3駅で走らせる（区間1の「2駅先までの残り」の観測を5駅の値にする）
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --drivers ato std rule dqn --dqn-run data_ymulti_ext5/20261123001506_split --dqn-cycle 42800 --dqn-horizon ext5
  # 【2026-11-25】5駅（羽前成田→白兎→蚕桑→鮎貝→四季の郷）の協調のテスト（M5_00〜M5_23・5本。11/26 から M5_31 まで）。--route ext5（または環境変数 YMULTI_ROUTE=ext5）。
  # 報酬NN は reward_nn_ext5_ymulti（YMULTI_REWARD_NN_DIR で変えられる）・DQN の既定は data_ymulti_ext5/20261123001506_split の 42,800
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --route ext5 --drivers ato std rule dqn --dump
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --route ext5 --check-consistency
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --route ext5 --random 200 --drivers ato std rule dqn --no-fig
  # 【2026-11-26】5駅のケースは M5_00〜M5_31（信号に当たる M5_24〜M5_29・5分間隔 M5_30・M5_31 を足した）。列車間隔の乖離の標準は、5駅の既定が
  # マルチの間隔の標準表（--hw-std ma。全列車が標準運転・定時なら0。ma_headway_table_ymulti・先に表を作る）。11/26 までと同じ本体の表は --hw-std single
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python ma_headway_table_ymulti.py
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --route ext5 --drivers ato std rule dqn --dump --hw-std single --name 協調のテスト_5駅_本体の表
出力は data_ma_ymulti/<日時>_<名前>/（5駅は data_ma_ymulti_ext5/。summary.csv・trains.csv・stations.csv・まとめの図・ケースごとの図・run_config.json）。
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import sys
import json
import glob
import time
import math
import random
import argparse
import datetime
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(BASE_DIR, "data_ma_ymulti")
# 【2026-11-18】本体が v24・報酬NN が v24 種42 になったので、同じ報酬NN で学習した単独 DQN（11/17 開始）の 23,000 サイクルを既定にする
# （11/18 の分析で報告用に挙げたサイクル: 42ケースで失敗0・白兎の待ちすぎと指令の早発なし。設計メモ §10.115）。
# 11/16 の結果は v22 の DQN（20261114220352_split の 17,600）。
DEFAULT_DQN_RUN = os.path.join("data_ymulti", "20261117105142_split")
# 【2026-11-25】5駅（--route ext5）の既定: 5駅の DQN で一番良い 42,800（設計メモ §17.11・§17.13）
EXT5_DQN_RUN = os.path.join("data_ymulti_ext5", "20261123001506_split")
DEFAULT_DQN_CYCLE = {os.path.join("data_ymulti", "20261117105142_split"): 23000,
                     os.path.join("data_ymulti", "20261114220352_split"): 17600,
                     EXT5_DQN_RUN: 42800}
# 駅ごとの W の列の名前（Station.csv の行 → 列の名前。今の2区間は今までと同じ W_narita・W_shirousagi・W_kogoe）
STATION_KEYS = {11: "narita", 12: "shirousagi", 13: "kogoe", 14: "ayukai", 15: "shikinosato"}
# 【2026-12-04 東西線】東陽町→日本橋（Tozai_line_Station.csv の行 0〜4）
STATION_KEYS_TOZAI = {0: "toyocho", 1: "kiba", 2: "monzennakacho", 3: "kayabacho", 4: "nihombashi"}
# 【2026-12-04 東西線】東西線の DQN はまだ無い（apex_tozai_ymulti.py・apex_ma_ymulti.py --route tozai で学ぶ）。--dqn-run で指定する
TOZAI_DQN_RUN = None


def route_name():
    """評価する路線（環境変数 YMULTI_ROUTE。--route で main が決める）。"""
    return os.environ.get("YMULTI_ROUTE", "base") or "base"


def out_root():
    """出力のフォルダ（今の2区間は data_ma_ymulti・5駅は data_ma_ymulti_ext5）。"""
    import config_ymulti as CFG
    return os.path.join(BASE_DIR, "data_ma_ymulti" + CFG.ROUTE_SUFFIX)


def w_keys():
    """[(経路の番号, W の列の名前, 駅の名前)]（羽前成田〜終着）。"""
    import config_ymulti as CFG
    import multi_train_sim_ymulti as MS
    keys = STATION_KEYS_TOZAI if CFG.LINE == "tozai" else STATION_KEYS
    return [(r, f"W_{keys[CFG.STATION_INDICES[r - 1]]}", MS.ROUTE_NAMES[r]) for r in range(1, MS.LAST + 1)]
DRIVERS = ("ato", "std", "rule", "dqn")
# 運転者の色（作図の指針の検証済みの並びを、この順で固定。運転者が増えても前の色は変えない）
DRIVER_COLORS = {"ato": "#2a78d6", "std": "#eb6834", "rule": "#1baf7a", "dqn": "#eda100", "dqn_ma": "#e87ba4"}
DRIVER_LABELS = {"ato": "全列車 ATO", "std": "全列車 標準運転", "rule": "全列車 ルール貪欲", "dqn": "全列車 単独DQN",
                 "dqn_ma": "全列車 マルチで学習したDQN"}
TRAIN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
GAMMA = 0.9975
_W = {}


# =============================================================================
# 運転者
# =============================================================================
def dqn_pick_cycle(run):
    """既定のサイクル（DEFAULT_DQN_CYCLE に載っている run）か、テスト42ケースで失敗0のサイクルのうち報酬の合計が最も高いもの。

    報酬の合計が最も高いサイクルは学習の初め（11/17 の run では 1,900）になることがあるので、分析で選んだサイクルがあればそれを使う。"""
    key = os.path.normpath(os.path.relpath(os.path.abspath(run), BASE_DIR))
    for k, c in DEFAULT_DQN_CYCLE.items():
        if os.path.normpath(k) == key and os.path.exists(os.path.join(run, f"{c}.weights.h5")):
            return c
    best = None
    for p in glob.glob(os.path.join(run, "*_summary.json")):
        c = int(os.path.basename(p).split("_")[0])
        d = json.load(open(p, encoding="utf-8"))
        if any(x.get("failed") for x in d):
            continue
        if not os.path.exists(os.path.join(run, f"{c}.weights.h5")):
            continue
        s = sum(float(x.get("reward", 0.0)) for x in d)
        if best is None or s > best[1]:
            best = (c, s)
    if best is None:
        raise FileNotFoundError(f"失敗0のサイクルが見つかりません: {run}")
    return best[0]


class StdDriver:
    name = "std"

    def reset(self):
        self.st = {}

    def act(self, env, u, sim):
        import standard_policy_ymulti as SP
        return SP.safe(env, SP.follow_action(env, self.st))


class ATODriver:
    name = "ato"

    def __init__(self):
        import ato_curve_ymulti as ATO
        self._ato = ATO
        self.pol = ATO.ATOPolicy()

    def reset(self):
        self.pol.reset()

    def act(self, env, u, sim):
        return self._ato.safe_action(env, self.pol.act(env))


class RuleDriver:
    name = "rule"

    def reset(self):
        pass

    def act(self, env, u, sim):
        return sim.rule_greedy(u)


# 【2026-11-25】5駅（ext5）で学んだ DQN を、この3駅（羽前成田→白兎→蚕桑）のシミュレータで走らせるときの観測の合わせ方。
# 観測ベクトルの38・39番（0から数える。2駅先までの残りの駅数・時間）は、区間1（白兎に止まっている間と白兎→蚕桑）で路線によって値が違う
# （今の2区間: 2駅先＝終着の蚕桑・残り1駅／5駅: 2駅先＝鮎貝・残り2駅〔3区間〕）。ほかの観測は区間0・1で同じ。
# --dqn-horizon ext5 のときだけ、この2つを5駅の値（鮎貝の定刻の着＝蚕桑の定刻の着＋標準停車30秒＋蚕桑→鮎貝240秒）にする。
# 環境と同じ順で: 38番は今の区間（白兎に着いた歩から区間1）、39番は生の状態（last_raw_state）を作ったときの区間
# （白兎に着いた歩は着く前の区間0 で作った生の状態を使う）で決める。標準運転で5駅の環境と1歩ずつ一致することを確かめた。
EXT5_HORIZON_EXTRA_S = 30.0 + 240.0
OBS_HORIZON_STATIONS, OBS_HORIZON_TIME = 38, 39


class DQNDriver:
    name = "dqn"

    def __init__(self, nets, horizon="base"):
        self.prun, self.pdw = nets
        self.horizon = horizon

    def reset(self):
        pass

    def _obs(self, env):
        obs = np.array(env.normalized_state, dtype=np.float32)[None, :]
        if self.horizon == "ext5" and env.n_sections == 2:
            if env.section == 1:
                obs[0, OBS_HORIZON_STATIONS] = 1.0             # min(4 − 1, 2) / 2
            raw = getattr(env, "last_raw_state", None)
            if raw is not None and int(raw.get("section", -1)) == 1:
                obs[0, OBS_HORIZON_TIME] = np.clip((float(raw["horizon_remaining_time"]) + EXT5_HORIZON_EXTRA_S) / 400.0,
                                                   -1.0, 1.5)
        return obs

    def act(self, env, u, sim):
        obs = self._obs(env)
        f3 = np.asarray(env.forbidden_action, dtype=bool)
        if env.is_dwelling:
            qs = self.pdw(obs).numpy()[0]
            m = qs.copy()
            m[f3[[2, 1]]] = -np.inf            # 停車用の網は [待機, 発車]
            return [2, 1][int(np.argmax(m))]
        qs = self.prun(obs).numpy()[0]
        m = qs.copy()
        m[f3] = -np.inf
        return int(np.argmax(m))


def dqn_num_states(run):
    """run の DQN の観測の次元（run_config.json の num_states）。63＝今まで・65＝制限速度の余裕つき（2026-11-26）。"""
    return int(json.load(open(os.path.join(run, "run_config.json"), encoding="utf-8")).get("num_states", 63))


def load_dqn(run, cycle):
    """【2026-11-26】65次元（制限速度の余裕つき・CFG.LIMIT_OBS）の重みも読む。観測は末尾に足していくので、網には観測の先頭 ns 次元を渡す
    （65次元の観測の環境で63次元の網も今までどおり動く。65次元の網には環境が65次元の観測を出すこと＝ワーカーの cfg の limit_obs）。"""
    import tensorflow as tf
    from model_ymulti import QNetworkN
    ns = dqn_num_states(run)
    if ns not in (63, 65, 75, 85):
        raise ValueError(f"観測 {ns} 次元の重みは使えません（63・65・75・85次元の run を指定。85次元は東西線だけ）: {run}")
    qrun, qdw = QNetworkN(ns, 3), QNetworkN(ns, 2)
    x = np.zeros((1, ns), dtype=np.float32)
    qrun(x)
    qdw(x)
    qrun.load_weights(os.path.join(run, f"{cycle}.weights.h5"))
    qdw.load_weights(os.path.join(run, f"{cycle}_dwell.weights.h5"))
    spec = [tf.TensorSpec(shape=[None, None], dtype=tf.float32)]
    prun = tf.function(lambda z: qrun(z[:, :ns], training=False), input_signature=spec)
    pdw = tf.function(lambda z: qdw(z[:, :ns], training=False), input_signature=spec)
    return prun, pdw


def make_driver(name, cycle=None):
    if name == "ato":
        return ATODriver()
    if name == "std":
        d = StdDriver()
        d.reset()
        return d
    if name == "rule":
        return RuleDriver()
    if name == "dqn":
        if "dqn" not in _W:
            raise RuntimeError("DQN の重みが読み込まれていません（--dqn-run）")
        return DQNDriver(_dqn_for(cycle), horizon=_W.get("cfg", {}).get("dqn_horizon", "base"))
    raise ValueError(name)


def _dqn_for(cycle):
    """ワーカーの中で、そのサイクルの重みを返す（学習の推移を見るとき。最近使った3サイクルぶんだけ持つ）。"""
    if cycle is None or int(cycle) == int(_W.get("dqn_cycle", -1)):
        return _W["dqn"]
    cache = _W.setdefault("dqn_cache", {})
    c = int(cycle)
    if c not in cache:
        if len(cache) >= 3:
            cache.pop(next(iter(cache)))
        cache[c] = load_dqn(_W["cfg"]["dqn_run"], c)
    return cache[c]


def _cpu_only():
    """評価は CPU だけ（学習中の DQN の GPU を取らない）。TensorFlow を読む前に呼ぶ（main とワーカーの初期化で）。
    モジュールを読んだだけでは変えない（apex_ma_ymulti が読むため。学習の Learner は GPU を使う）。"""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _init_worker(cfg):
    _cpu_only()
    # 【2026-11-26】65次元の DQN なら環境に制限速度の余裕の観測を出させる。--overspeed-fail なら制限速度超過を失敗にする（以後 ATO）
    import config_ymulti as _CFG
    _CFG.LIMIT_OBS = bool(cfg.get("limit_obs", False))
    _CFG.RULE_OBS = bool(cfg.get("rule_obs", False))           # 【2026-12-04】75次元の DQN なら規則の状況の観測も出させる
    _CFG.TT_OBS = bool(cfg.get("tt_obs", False))               # 【2026-12-10】85次元（東西線）の DQN なら時刻表の観測も出させる
    _CFG.OVERSPEED_FAIL = bool(cfg.get("overspeed_fail", False))
    import multi_train_sim_ymulti as MS
    from direct_reward_predictor_ymulti import DirectRewardPredictorYMulti
    p = DirectRewardPredictorYMulti()
    _W["cfg"] = cfg
    _W["pred"] = p if p.is_loaded else None
    if cfg.get("dqn_run"):
        _W["dqn"] = load_dqn(cfg["dqn_run"], cfg["dqn_cycle"])
        _W["dqn_cycle"] = int(cfg["dqn_cycle"])
    _W["sim"] = MS.MultiTrainSim(_W["pred"], est_method=cfg.get("est", "tstd"), stop_mode="rough",
                                 rule_score=cfg.get("rule_score", False), ato_factory=ATODriver,
                                 hw_std=cfg.get("hw_std"))


# =============================================================================
# 物差し
# =============================================================================
def _near_station(x):
    import multi_train_sim_ymulti as MS
    return any(P - 0.030 <= x <= P + 0.005 for P in MS.ROUTE)


def _short_phases(recs):
    """走行中のノッチ操作 → (切り替えの数, 5秒未満で切り替えたノッチ操作の数)。駅の停車で区切る。"""
    sw = short = 0
    seg = []

    def flush(seg):
        nonlocal sw, short
        runs = []
        for a in seg:
            if runs and runs[-1][0] == a:
                runs[-1][1] += 1
            else:
                runs.append([a, 1])
        sw += max(0, len(runs) - 1)
        short += sum(1 for a, n in runs[:-1] if n < 5)

    for r in recs:
        if r["dw"]:
            if seg:
                flush(seg)
            seg = []
        else:
            seg.append(r["a"])
    if seg:
        flush(seg)
    return sw, short


def episode_metrics(sim, scen, driver):
    import multi_train_sim_ymulti as MS
    import ato_curve_ymulti as ATO
    trains, stations = [], []
    lives = [u for u in sim.units if isinstance(u, MS.LifeUnit)]
    for u in lives:
        recs = u.recs
        agent_tr = [p for p in u.traj if p[3] in ("agent", "takeover")]
        appr_tr = [p for p in u.traj if p[3] == "approach"]
        stop_mid = sum(1 for p in agent_tr if p[2] <= 0.5 and not _near_station(p[1]))
        stop_appr = sum(1 for p in appr_tr if p[2] <= 0.5 and not _near_station(p[1]))
        e = 0.0
        for a, b in zip(agent_tr[:-1], agent_tr[1:]):
            if b[5] == MS.P_:
                e += (b[0] - a[0]) * (ATO.power_w(a[2]) + ATO.power_w(b[2])) / 2.0
        sw, short = _short_phases(recs)
        run_recs = [r for r in recs if not r["dw"]]
        modes = pd.Series([r["mode"] for r in run_recs]).value_counts(normalize=True).to_dict() if run_recs else {}
        t0 = recs[0]["T"] if recs else 0.0
        disc = sum(GAMMA ** max(0.0, r["T"] - t0) * r["r"] for r in recs)
        row = {"case": scen["name"], "driver": driver, "train": u.name, "D": u.D, "delay0": u.delay0,
               "hw_H": getattr(u, "hw_H", None),
               "goal": u.event("arr", MS.LAST) is not None, "fail": u.fail[1] if u.fail else "",
               "fail_T": u.fail[0] if u.fail else np.nan, "suspended": u.suspended,
               **_arr_dep_cols(u, MS.LAST),
               "stop_mid_s": stop_mid, "stop_mid_approach_s": stop_appr,
               "held_s": sum(r["held"] for r in run_recs), "energy_kwh": e / 3.6e6,
               "switches": sw, "short_phases": short, "steps": len(recs),
               "ret_nn": sum(r["r"] for r in recs), "disc_nn": disc, "val_mean": float(np.mean([r["val"] for r in recs])) if recs else np.nan,
               "min_gap_m": float(np.nanmin([r["fwd_gap_m"] for r in run_recs])) - 20.0 if run_recs and any(
                   np.isfinite(r["fwd_gap_m"]) for r in run_recs) else np.nan,
               "hdev_abs_mean": float(np.mean([abs(r["hdev"]) for r in run_recs])) if run_recs else np.nan,
               "mode_spacing": modes.get("spacing", 0.0), "mode_anti": modes.get("anti_mid_stop", 0.0),
               "mode_recovery": modes.get("delay_recovery", 0.0), "mode_normal": modes.get("normal", 0.0),
               "dwell_min_ext": json.dumps({str(k): v for k, v in u.dwell_min.items() if v > 30.0 + 1e-9})}
        if recs and "rule" in recs[0]:
            row["ret_rule"] = sum((r["rule"] - 0.5) for r in recs)
        trains.append(row)
    # 駅ごとの間隔と乗客の待ち時間。開いたエピソードの両端には、ダイヤどおりに走る仮想の列車を置いて数える
    # （先頭の前に走行表の先行・最後尾の後ろに後続モデルがいなければ）。置かないと、先頭が遅れたときに
    # 「前の列車との間隔が延びた分」が数えられず、W がかえって小さくなる（MA03 で 60→54秒）。走らせた列車だけの値は W_raw
    hw0 = (lives[-1].D - lives[0].D) / (len(lives) - 1) if len(lives) > 1 else CFG_STD_INTERVAL()
    has_pred = any(u.kind == "replay" for u in sim.units)
    has_succ = any(u.kind == "tail" for u in sim.units)
    Ws, Wraw = [], []
    for ridx, kind in [(r, "dep") for r in range(1, MS.LAST)] + [(MS.LAST, "arr")]:
        ts = []
        for u in sim.units:
            if u.kind in ("priv_fwd", "priv_bw"):
                continue
            t = u.event(kind, ridx, sim.T)
            if t is not None:
                ts.append(t)
        ts.sort()
        rel = (MS.SCHED_ARR_REL if kind == "arr" else MS.SCHED_DEP_REL)[ridx]
        tv = list(ts)
        if not has_pred:
            tv.append(lives[0].D - hw0 + rel)
        if not has_succ:
            tv.append(lives[-1].D + hw0 + rel)
        tv.sort()
        h = [b - a for a, b in zip(tv[:-1], tv[1:])]
        W = MS.w_wait(tv)
        Ws.append(W)
        Wraw.append(MS.w_wait(ts))
        stations.append({"case": scen["name"], "driver": driver, "station": MS.ROUTE_NAMES[ridx], "kind": kind,
                         "n": len(ts), "intervals_with_virtual": " ".join(f"{x:.0f}" for x in h), "W": W,
                         "W_raw": Wraw[-1], "h_sd": float(np.std(h)) if len(h) >= 2 else np.nan})
    tdf = pd.DataFrame(trains)
    last_arr = f"arr{MS.LAST}_delay"
    summ = {"case": scen["name"], "desc": scen.get("desc", ""), "driver": driver, "n_trains": len(lives),
            **{k: Ws[r - 1] for r, k, _nm in w_keys()},
            "W_mean": float(np.mean([w for w in Ws if w is not None])) if any(w is not None for w in Ws) else np.nan,
            "W_raw_mean": float(np.mean([w for w in Wraw if w is not None])) if any(w is not None for w in Wraw) else np.nan,
            "delay_sum": float(tdf[last_arr].clip(lower=0).sum()), "delay_max": float(tdf[last_arr].max()),
            "energy_kwh": float(tdf["energy_kwh"].sum()), "stop_mid_s": int(tdf["stop_mid_s"].sum()),
            "stop_mid_approach_s": int(tdf["stop_mid_approach_s"].sum()), "failures": int((tdf["fail"] != "").sum()),
            "suspended": bool(sim.suspended), "all_goal": bool(tdf["goal"].all()),
            "switches": int(tdf["switches"].sum()), "short_phases": int(tdf["short_phases"].sum()),
            "held_s": int(tdf["held_s"].sum()), "disc_nn": float(tdf["disc_nn"].sum()),
            "min_gap_m": float(tdf["min_gap_m"].min()) if tdf["min_gap_m"].notna().any() else np.nan}
    if "ret_rule" in tdf:
        summ["ret_rule"] = float(tdf["ret_rule"].sum())
    return summ, trains, stations


def CFG_STD_INTERVAL():
    import config_ymulti as CFG
    return CFG.STD_DEPARTURE_INTERVAL


def _dly(u, kind, ridx):
    t = u.event(kind, ridx)
    if t is None:
        return np.nan
    return t - (u.sched_arr(ridx) if kind == "arr" else u.sched_dep(ridx))


def _dwell(u, ridx):
    a, d = u.event("arr", ridx), u.event("dep", ridx)
    return np.nan if a is None or d is None else d - a


def _arr_dep_cols(u, last):
    """列車ごとの着・発の遅れと中間駅の停車の列（今の2区間は今までと同じ dep1・arr2・dep2・arr3・dwell2 の順。
    5駅は dep1・arr2・dep2・arr3・dep3・arr4・dep4・arr5・dwell2〜4）。"""
    out = {}
    for r in range(1, last + 1):
        if r >= 2:
            out[f"arr{r}_delay"] = _dly(u, "arr", r)
        if r < last:
            out[f"dep{r}_delay"] = _dly(u, "dep", r)
    for r in range(2, last):
        out[f"dwell{r}_s"] = _dwell(u, r)
    return out


def terminal_name():
    import multi_train_sim_ymulti as MS
    return MS.ROUTE_NAMES[MS.LAST]


# =============================================================================
# 図
# =============================================================================
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import runcurve_plot_ymulti as RP
    RP.setup_japanese_font()
    return plt


# 【2026-11-20 利用者の依頼】ダイヤの下に列車ごとの表（各駅の着・発の遅れと停車時間）を付け、
#  ダイヤの中の各駅に到着間隔（自列車の到着 − 前の列車の発車）を書く。
def _tbl_cols():
    """表の列: あやめ公園の発・各駅の着／発／停車（【2026-11-25】路線の駅の並びから作る。今の2区間は今までと同じ）。"""
    import multi_train_sim_ymulti as MS
    cols = [(MS.ROUTE_NAMES[0], [("発", "dep", 0)])]
    for r in range(1, MS.LAST + 1):
        cols.append((MS.ROUTE_NAMES[r], [("着", "arr", r), ("発", "dep", r), ("停車", "dwell", r)]))
    return cols


def _sched_text():
    """表の上の「ダイヤ: 羽前成田 着−30・発0 ／ 白兎 着180・発210 ／ …」。"""
    import multi_train_sim_ymulti as MS

    def num(v):
        return f"{v:.0f}".replace("-", "−")
    parts = [f"{MS.ROUTE_NAMES[r]} 着{num(MS.SCHED_ARR_REL[r])}・発{num(MS.SCHED_DEP_REL[r])}" for r in range(1, MS.LAST + 1)]
    return "ダイヤ: " + " ／ ".join(parts)


def _wide():
    """駅が多い路線（5駅）は図を横に広げる。"""
    import multi_train_sim_ymulti as MS
    return MS.LAST > 3


def _sgn(v):
    """遅れの表記（＋は遅れ・−は早い・0 はそのまま）。"""
    if v is None or not np.isfinite(v):
        return "—"
    s = f"{v:+.0f}"
    return "0" if s in ("+0", "-0") else s.replace("-", "−")


def _unit_cell(u, kind, ridx):
    """表の1マス: 着・発はダイヤとの差[秒]、停車は 発−着[秒]。"""
    if u.kind == "replay" and ridx == 1 and kind in ("arr", "dwell"):
        return "—"          # 走行表は羽前成田の発車から始まる（着・停車は記録に無い）
    if kind == "dwell":
        a, d = u.event("arr", ridx), u.event("dep", ridx)
        return "—" if a is None or d is None else f"{d - a:.0f}"
    t = u.event(kind, ridx)
    if t is None:
        return "—"
    try:
        sch = u.sched_arr(ridx) if kind == "arr" else u.sched_dep(ridx)
    except KeyError:
        return "—"
    return _sgn(t - sch)


def _draw_intervals(ax, shown, MS):
    """各駅の到着間隔（自列車の到着 − 前の列車の発車）を駅の線の下に書く。間の区間は到着した列車の色の帯で示す。"""
    for ridx in range(1, MS.LAST + 1):
        P = MS.ROUTE[ridx]
        seq = []
        for u, col in shown:
            a, d = u.event("arr", ridx), u.event("dep", ridx)
            if a is None and d is None:
                continue
            seq.append((a if a is not None else d, a, d, u, col))
        seq.sort(key=lambda z: z[0])
        for prev, cur in zip(seq[:-1], seq[1:]):
            d_prev, a_cur = prev[2], cur[1]
            if d_prev is None or a_cur is None:
                continue
            gap = a_cur - d_prev
            ax.plot([d_prev, a_cur], [P, P], color=cur[4], lw=4.0, alpha=0.35, solid_capstyle="butt", zorder=1)
            ax.annotate(f"{gap:.0f}秒", ((d_prev + a_cur) / 2.0, P), xytext=(0, -9), textcoords="offset points",
                        ha="center", va="center", fontsize=7.5, color="#0b0b0b", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))


def _draw_train_table(ax, shown, MS):
    """ダイヤの下の表: 列車ごとに各駅の着・発の遅れ[秒]と停車時間[秒]。"""
    n = len(shown)
    ax.set_xlim(0, 1)
    ax.set_ylim(n + 3.0, 0)
    ax.axis("off")
    ink, sub, rule = "#0b0b0b", "#52514e", "#e2e1da"
    ax.text(0.0, 0.5, "各列車の遅れ（ダイヤとの差 [秒]・＋は遅れ）と停車時間 [秒]　"
            + _sched_text() + "（A の羽前成田の発車＝0・各駅30秒停車・後ろの列車は運転間隔ぶん後ろ）",
            fontsize=8.0, color=sub, va="center")
    tbl = _tbl_cols()
    ncol = sum(len(c) for _g, c in tbl)
    x0, w = 0.19, min(0.063, 0.63 / ncol)
    xs, groups = [], []
    for gname, cols in tbl:
        gx = []
        for (lab, kind, ridx) in cols:
            xs.append((x0 + w * (len(xs) + 0.5), lab, kind, ridx))
            gx.append(xs[-1][0])
        groups.append((gname, gx))
    x_note = x0 + w * len(xs) + 0.012
    for gname, gx in groups:
        ax.text((gx[0] + gx[-1]) / 2.0, 1.5, gname, ha="center", va="center", fontsize=8.5, color=ink)
        ax.plot([gx[0] - w * 0.45, gx[-1] + w * 0.45], [1.95, 1.95], color="#898781", lw=0.6)
    ax.text(0.03, 2.5, "列車", ha="left", va="center", fontsize=8.5, color=ink)
    for (x, lab, _, _) in xs:
        ax.text(x, 2.5, lab, ha="center", va="center", fontsize=8.5, color=ink)
    ax.text(x_note, 2.5, "備考", ha="left", va="center", fontsize=8.5, color=ink)
    ax.plot([0.0, 1.0], [3.0, 3.0], color="#898781", lw=0.6)
    for i, (u, col) in enumerate(shown):
        y = 3.5 + i
        main = isinstance(u, MS.LifeUnit)
        ax.plot([0.003, 0.024], [y, y], color=col, lw=2.6 if main else 1.4, ls="-" if main else "--",
                solid_capstyle="butt")
        ax.text(0.03, y, u.name, ha="left", va="center", fontsize=8.5, color=ink)
        for (x, _, kind, ridx) in xs:
            ax.text(x, y, _unit_cell(u, kind, ridx), ha="center", va="center", fontsize=8.5, color=ink)
        if main:
            note = f"失敗: {u.fail[1]}（以後 ATO）" if u.fail else ""
            ext = {k + 1: v for k, v in u.dwell_min.items() if v > 30.0 + 1e-9}
            if ext:
                note += ("　" if note else "") + "発車できない " + "・".join(
                    f"{MS.ROUTE_NAMES[r]} {v:.0f}秒" for r, v in sorted(ext.items()))
        else:
            note = "走行表の再生（後ろに反応しない）" if u.kind == "replay" else "規則の運転（後続モデル）"
        ax.text(x_note, y, note, ha="left", va="center", fontsize=8.0, color=sub)
        ax.plot([0.0, 1.0], [y + 0.5, y + 0.5], color=rule, lw=0.5)


def _driver_title(driver, cyc=None):
    """図の題の運転者（DQN はどの学習のどのサイクルかを書く。2026-11-20）。"""
    if driver != "dqn":
        return DRIVER_LABELS.get(driver, driver)
    run = str(_W.get("cfg", {}).get("dqn_run") or "")
    c = cyc if cyc is not None else _W.get("dqn_cycle")
    base = os.path.basename(os.path.normpath(run)) if run else "?"
    cs = f"{int(c):,}" if c is not None else "?"
    if "data_ma_ymulti" in run:
        return f"全列車 DQN（マルチの学習 {base} の {cs} サイクル" + ("＝マルチの学習前の単独DQN" if c == 0 else "") + "）"
    if _W.get("cfg", {}).get("dqn_horizon") == "ext5":
        return f"全列車 単独DQN（5駅の学習 {base} の {cs} サイクル・区間1の2駅先の観測は5駅の値）"
    if "data_ymulti_ext5" in run:
        return f"全列車 単独DQN（5駅の学習 {base} の {cs} サイクル）"
    return f"全列車 単独DQN（{base} の {cs} サイクル）"


def plot_diagram(path, sim, scen, driver, summ, title_drv=None):
    import multi_train_sim_ymulti as MS
    plt = _plt()
    shown = []
    for u in sim.units:
        if u.kind in ("priv_fwd", "priv_bw") or not u.traj:
            continue
        shown.append((u, TRAIN_COLORS[len(shown) % len(TRAIN_COLORS)]))
    # 図の大きさ（インチ）: 下から 注記 0.55・表・余白・ダイヤ 5.4・題 0.45
    row_h = 0.25
    foot_h, tbl_h, gap_h, diag_h, top_h = 0.78, row_h * (len(shown) + 3.0), 0.62, (6.6 if _wide() else 5.4), 0.45
    fig_h = foot_h + tbl_h + gap_h + diag_h + top_h
    fig = plt.figure(figsize=(16 if _wide() else 12, fig_h))
    ax = fig.add_axes([0.07, (foot_h + tbl_h + gap_h) / fig_h, 0.86, diag_h / fig_h])
    ax_t = fig.add_axes([0.03, foot_h / fig_h, 0.94, tbl_h / fig_h])
    ymin, ymax = MS.ROUTE[0] - 0.15, MS.ROUTE[MS.LAST] + 0.6
    for P, nm in zip(MS.ROUTE, MS.ROUTE_NAMES):
        ax.axhline(P, color="#c3c2b7", lw=0.8, zorder=0)
        ax.text(1.002, P, nm, transform=ax.get_yaxis_transform(), va="center", fontsize=9, color="#52514e")
    for u, col in shown:
        if isinstance(u, MS.LifeUnit):
            sx, sy = [u.sched0, u.sched_arr(1), u.D], [MS.ROUTE[0], MS.ROUTE[1], MS.ROUTE[1]]
            for r in range(2, MS.LAST + 1):
                sx += [u.sched_arr(r)] + ([u.sched_dep(r)] if r < MS.LAST else [])
                sy += [MS.ROUTE[r]] + ([MS.ROUTE[r]] if r < MS.LAST else [])
            ax.plot(sx, sy, color=col, lw=0.9, ls=":", alpha=0.7)
        T = np.array([p[0] for p in u.traj])
        X = np.array([p[1] for p in u.traj])
        ph = [p[3] for p in u.traj]
        main = np.array([q in ("agent", "takeover") for q in ph])
        Xm = np.where((X >= ymin) & (X <= ymax), X, np.nan)
        lab = ""
        name = f"{u.name}{lab}"
        ax.plot(T, np.where(main, Xm, np.nan), color=col, lw=2.0, label=name if main.any() else None)
        ax.plot(T, np.where(~main, Xm, np.nan), color=col, lw=1.0, ls="--", alpha=0.8,
                label=None if main.any() else name)
        if isinstance(u, MS.LifeUnit):
            if u.fail:
                ax.plot([u.fail[0]], [np.interp(u.fail[0], T, X)], marker="x", ms=10, color="#0b0b0b", mew=2)
            for kk, v in u.dwell_min.items():
                if v > 30.0 + 1e-9:
                    t_arr = u.event("arr", kk + 1)
                    if t_arr is not None:
                        ax.annotate(f"{u.name} 発車できない {v:.0f}秒", (t_arr, MS.ROUTE[kk + 1]), xytext=(4, 6),
                                    textcoords="offset points", fontsize=8, color="#52514e")
    _draw_intervals(ax, shown, MS)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("時刻 [秒]（A のダイヤの羽前成田の発車＝0）")
    ax.set_ylabel("位置 [km]")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    W = summ.get("W_mean")
    ax.set_title(f"{scen['name']} {scen.get('desc', '')}  ／ {title_drv or DRIVER_LABELS.get(driver, driver)}", fontsize=11)
    _draw_train_table(ax_t, shown, MS)
    # 【2026-12-15 利用者の依頼】図と表の数字の意味を図の中に凡例として書く
    key = ("ダイヤ内の数字\n"
           "・駅の線の下の「○秒」＝到着間隔［秒］\n"
           "　（その列車の到着時刻 − 前の列車がその駅を発車した時刻。\n"
           "　　色の帯がその間で、帯の色は到着した列車）\n"
           "・「○ 発車できない ○秒」＝突発的な遅延で、その列車が\n"
           "　その駅に止まらなければならない最低の時間［秒］")
    ax.text(0.012, 0.70, key, transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color="#0b0b0b",
            linespacing=1.45, zorder=6,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#898781", lw=0.8, alpha=0.95))
    foot = (f"乗客の平均待ち時間 W（両端にダイヤどおりの仮想の列車）: " + "・".join(f"{nm} {_f(summ[k])}" for _r, k, nm in w_keys())
            + f" （平均 {_f(W)}秒）　{terminal_name()}の遅れ 合計 {summ['delay_sum']:.0f}秒・最大 {summ['delay_max']:.0f}秒　"
            f"駅間停車 {summ['stop_mid_s']}秒（進入 {summ['stop_mid_approach_s']}秒）　失敗 {summ['failures']}　"
            f"力行 {summ['energy_kwh']:.2f}kWh")
    fig.text(0.01, 0.10 / fig_h, foot, fontsize=8.5, color="#0b0b0b")
    leg = "実線＝運転者・破線＝進入／退出・点線＝標準ダイヤ・× 失敗・駅の線の下の秒＝到着間隔（自列車の到着 − 前の列車の発車。帯はその間）"
    fig.text(0.01, 0.31 / fig_h, leg, fontsize=8.5, color="#52514e")
    if scen.get("note"):
        fig.text(0.01, 0.52 / fig_h, "見たい協調: " + scen["note"], fontsize=8.5, color="#52514e")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_curves(path, sim, scen, driver, title_drv=None):
    import multi_train_sim_ymulti as MS
    import runcurve_plot_ymulti as RP
    plt = _plt()
    lives = [u for u in sim.units if isinstance(u, MS.LifeUnit)]
    fig, axes = plt.subplots(len(lives), 1, figsize=(15 if _wide() else 11, 2.6 * len(lives) + 0.8), sharex=True, squeeze=False)
    for ax, u in zip(axes[:, 0], lives):
        rr = [r for r in u.recs if not r["dw"]]
        if not rr:
            continue
        x = np.array([r["x"] for r in rr])
        v = np.array([r["v"] for r in rr])
        md = [r["mode"] for r in rr]
        ax.plot(x, [r["vstd"] for r in rr], color="#898781", lw=1.0, ls="--", label="v_std")
        ax.plot(x, [min(r["sig"], 90) for r in rr], color="#52514e", lw=0.6, alpha=0.6, label="信号現示")
        seen = set()
        i = 0
        while i < len(x) - 1:
            j = i
            while j + 1 < len(x) and md[j + 1] == md[i]:
                j += 1
            m = md[i]
            ax.plot(x[i:j + 2], v[i:j + 2], color=RP.MODE_COLORS.get(m, "gray"), lw=1.6,
                    label=RP.MODE_LABELS.get(m, m) if m not in seen else None)
            seen.add(m)
            i = j + 1
        for P, nm in zip(MS.ROUTE[1:], MS.ROUTE_NAMES[1:]):
            ax.axvline(P, color="#c3c2b7", lw=0.8)
            # 【2026-12-15 利用者の依頼】駅名を駅の線の上に書く
            ax.text(P, 1.01, nm, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5,
                    color="#52514e")
        tag = f"失敗: {u.fail[1]}（以後 ATO）" if u.fail else ""
        ax.set_title(f"{u.name}  {terminal_name()}の遅れ {_f(_dly(u, 'arr', MS.LAST))}秒  {tag}", fontsize=10, loc="left",
                     pad=14)
        ax.set_ylabel("速度 [km/h]")
        ax.set_ylim(0, 80)
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(loc="upper right", fontsize=7.5, ncol=3, frameon=False)
    axes[-1, 0].set_xlabel("位置 [km]")
    axes[-1, 0].set_xlim(MS.ROUTE[1] - 0.05, MS.ROUTE[MS.LAST] + 0.05)
    fig.suptitle(f"{scen['name']} {scen.get('desc', '')} ／ {title_drv or DRIVER_LABELS.get(driver, driver)}（運転曲線・実際のモードで色分け）",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _f(v, nd=0):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def plot_summary(path, df, drivers):
    plt = _plt()
    cases = list(dict.fromkeys(df["case"]))
    import multi_train_sim_ymulti as MS
    metrics = [("W_mean", f"乗客の平均待ち時間 W（{MS.LAST}駅の平均）[秒]"), ("delay_sum", f"{terminal_name()}の遅れの合計 [秒]"),
               ("energy_kwh", "力行エネルギーの合計 [kWh]"), ("stop_mid_s", "駅間停車（運転者の区間）[秒]")]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(10, 0.62 * len(cases) * max(1, len(drivers)) / 2 + 4), 12),
                             sharex=True)
    w = 0.8 / max(1, len(drivers))
    xs = np.arange(len(cases))
    for ax, (m, lab) in zip(axes, metrics):
        for k, d in enumerate(drivers):
            sub = df[df["driver"] == d].set_index("case")
            vals = [float(sub.loc[c, m]) if c in sub.index else np.nan for c in cases]
            ax.bar(xs + (k - (len(drivers) - 1) / 2) * w, vals, width=w * 0.92, color=DRIVER_COLORS.get(d, "gray"),
                   label=DRIVER_LABELS.get(d, d), zorder=2)
        ax.set_ylabel(lab, fontsize=9)
        ax.grid(axis="y", alpha=0.3, lw=0.5, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper left", ncol=len(drivers), fontsize=9, frameon=False, bbox_to_anchor=(0, 1.25))
    axes[-1].set_xticks(xs)
    axes[-1].set_xticklabels(cases, rotation=0, fontsize=8.5)
    fig.suptitle("協調のテストケース: 運転ごとの物差し（値は summary.csv）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# =============================================================================
# 1本走らせる
# =============================================================================
def _reset_approx_caches():
    """【2026-11-25】近い状態の答えを使い回すキャッシュ（鍵を丸めている）を空にする。本体の required_speed_ymulti.signal_free_speed
    （現示回避速度。位置20m・速度2km/h・クリア残5秒の粒度）と stop_forecast_ymulti._after_departure（先行の発車後の位置）は、
    その粒度の中で最初に聞かれた状態の答えを返すので、同じワーカーで前に走らせたケースによって生の状態（報酬NN の値・DQN の観測の
    現示回避速度）が少し変わり、同じ設定でも走らせるたびに結果が少し変わっていた（3駅の MA17 では DQN の運転まで変わった・設計メモ §18）。
    ケースの初めに空にすれば、結果は前に走らせたケースによらない（本体のファイルは変えない）。"""
    import required_speed_ymulti as rsm
    import stop_forecast_ymulti as sf
    rsm._SFS_CACHE.clear()
    sf._AFTER_CACHE.clear()


def run_task(task):
    import multi_train_sim_ymulti as MS
    if _W.get("cfg", {}).get("clear_cache", True):
        _reset_approx_caches()
    sim = _W["sim"]
    scen, driver = task["scen"], task["driver"]
    n = len(scen["trains"])
    cyc = task.get("dqn_cycle") if driver == "dqn" else None
    drivers = [make_driver(driver, cyc) for _ in range(n)]
    t0 = time.time()
    sim.setup(scen, drivers)
    sim.run(until_tail=True)     # 【2026-12-04】後続モデルが終着に着くまで走らせ、W に数える（M5_16 は鮎貝・四季の郷で後続が抜けていた）
    summ, trains, stations = episode_metrics(sim, scen, driver)
    summ["wall_s"] = time.time() - t0
    summ["cycle"] = cyc
    for r in trains:
        r["cycle"] = cyc
    for r in stations:
        r["cycle"] = cyc
    if task.get("fig_dir"):
        os.makedirs(task["fig_dir"], exist_ok=True)
        tag = f"{driver}{cyc}" if (cyc is not None and task.get("cycle_tag")) else driver
        ttl = _driver_title(driver, cyc)
        plot_diagram(os.path.join(task["fig_dir"], f"{scen['name']}_{tag}_ダイヤ.png"), sim, scen, driver, summ, ttl)
        plot_curves(os.path.join(task["fig_dir"], f"{scen['name']}_{tag}_運転曲線.png"), sim, scen, driver, ttl)
    if task.get("dump_dir"):
        os.makedirs(task["dump_dir"], exist_ok=True)
        tag = f"{driver}{cyc}" if (cyc is not None and task.get("cycle_tag")) else driver
        rows = [r for u in sim.units if isinstance(u, MS.LifeUnit) for r in u.recs]
        pd.DataFrame(rows).to_csv(os.path.join(task["dump_dir"], f"{scen['name']}_{tag}_記録.csv"),
                                  index=False, encoding="utf-8-sig")
    return summ, trains, stations


# =============================================================================
# 単独版との一致テスト（設計図 §4.7）
# =============================================================================
def _cmp_val(a, b):
    if isinstance(a, (int, float, np.floating)) and isinstance(b, (int, float, np.floating)):
        if (a is None) or (b is None):
            return 0.0 if a is b else np.inf
        if not (np.isfinite(a) and np.isfinite(b)):
            return 0.0 if (np.isnan(a) and np.isnan(b)) or a == b else np.inf
        return abs(float(a) - float(b))
    return 0.0 if a == b else np.inf


def consistency_case(task):
    """1ケース: 本体の環境（単独）と、シミュレータの中の環境を同じ操作で並べて走らせ、全歩を比べる。
    mode="priv"（一致テスト1）／ "live"（一致テスト2。先行は走行表の列車・後続は後続モデルの列車として生きた形で見る）。"""
    import multi_train_sim_ymulti as MS
    from environment_ymulti import EnvironmentYMulti
    from train_agent_env_ymulti import TrainAgentEnv
    from backward_train_ymulti import BackwardTrain
    import environment_ymulti as EY
    ci, kw, mode, policy = task["ci"], dict(task["kw"]), task["mode"], task["policy"]
    if _W.get("cfg", {}).get("clear_cache", True):
        _reset_approx_caches()
    pred = _W["pred"]
    envA = EnvironmentYMulti(1.0, load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)
    if pred is not None:
        envA.reward_predictor, envA.reward_mode = pred, "nn"
    envB = TrainAgentEnv(1.0, reward_predictor=pred, stop_mode="rough", long_dwell_obs=True, est_method=task["est"])
    obsA = envA.reset(**kw)
    # 単独版と比べるので乖離の標準は本体の表のまま（2026-11-26）
    sim = MS.MultiTrainSim(pred, est_method=task["est"], ato_factory=ATODriver, hw_std="single")
    drv = make_driver(policy)
    egoU = MS.LifeUnit("自列車", 0.0, 0.0, None, _ReplayDriver())
    units = []
    if mode == "priv":
        envB.configure(sim_driven=True, live=False)
        obsB = envB.reset(**kw)
        # 自列車を先に（本体は自列車の禁止・正確な制動を先行が動く前に判定する）。後続は自列車の時刻 T の状態で動く
        units.append(egoU)
        if envB.fowerd_train is not None:
            units.append(MS.PrivFwdUnit(envB))
        if envB.backward_train is not None:
            units.append(MS.PrivBwUnit(envB))
    else:
        kwB = {k: v for k, v in kw.items() if k not in ("f_train_csv", "headway", "forward_dwell", "backward_delay")}
        envB.configure(sim_driven=True, live=True)
        envB.reset(**kwB)
        rp = None
        if kw.get("f_train_csv"):
            ctr = MS.read_controls(envB, kw["f_train_csv"], kw.get("forward_dwell"))
            rp = MS.ReplayUnit("先行(走行表)", ctr, -float(kw["headway"]), -MS.CFG.STD_DEPARTURE_INTERVAL)
            rp.place(envB.t)
            units.append(rp)
        units.append(egoU)
        if kw.get("backward_delay") is not None:
            bd = float(kw["backward_delay"])
            pre = max(0.0, EY.BACKWARD_PREWARM_S - bd)
            off = max(0.0, bd - EY.BACKWARD_PREWARM_S)
            bt = BackwardTrain(dwell=kw.get("backward_dwell", MS.CFG.STD_DWELL), dispatch=envB.dispatch, start_offset_s=off)
            if pre > 0.0:
                bt.prewarm(pre, envB.train.position)
            # 後続モデルの「定時」は、遅れ0のときにあやめ公園を出る時刻（助走105秒のうち停車30秒のあと）
            tu = MS.TailUnit("後続(モデル)", 0.0, bd, bt, sched0=-(EY.BACKWARD_PREWARM_S - MS.CFG.STD_DWELL))
            tu.D = tu.sched0 + MS.CFG.STD_DWELL + MS.approach_run_time()
            units.append(tu)
    if mode == "priv":
        for u in units[1:]:
            u.leader = egoU
    else:
        for a, b in zip(units[:-1], units[1:]):
            a.follower, b.leader = b, a
    T0 = envB.t
    sim.setup_units(units, T0, T0 + 3000.0)
    egoU.attach_env(envB, T0, exit_after_goal=False)
    egoU.stop_on_fail = True
    for u in units:
        if isinstance(u, MS.TailUnit):
            # 助走（prewarm）のうちにあやめ公園を出ていたら、その時刻（停車30秒のあと）で記録する
            bd = float(kw.get("backward_delay") or 0.0)
            pre = max(0.0, EY.BACKWARD_PREWARM_S - bd)
            u.start(T0, dep0_T=(T0 - (pre - MS.CFG.STD_DWELL)) if pre > MS.CFG.STD_DWELL else None)
    if mode == "live":
        fl = MS.Link(units[units.index(egoU) - 1], envB, "fwd") if units.index(egoU) > 0 else None
        bl = MS.Link(units[units.index(egoU) + 1], envB, "bwd") if units.index(egoU) < len(units) - 1 else None
        envB.fwd_link, envB.bwd_link = fl, bl
        envB.fowerd_train = fl.proxy if fl else None
        envB.backward_train = bl.proxy if bl else None
        if envB.dispatch and envA.dispatch_time is not None and rp is not None:
            prev = int(envB.dispatch["station"])        # 当該駅の1つ手前の駅（経路の番号）
            t_dep = rp.event("dep", prev)
            envB.dispatch_time = (t_dep if t_dep is not None else rp.base)
        envB.last_raw_state = None
        envB._fwd_cache = None
        obsB = envB.normalized_state
    rows = []
    worst = {}
    est_err = []
    stepn = 0
    st_pol = {}
    while True:
        # 操作は本体の環境の状態で決める（両方に同じ操作を渡す）
        if policy == "dqn":
            a = DQNDriver(_W["dqn"]).act(envA, None, None)
        elif policy == "std":
            import standard_policy_ymulti as SP
            a = SP.safe(envA, SP.follow_action(envA, st_pol))
        else:
            a = drv.act(envA, None, None)
        fB = envB.forbidden_action
        fA = envA.forbidden_action
        if mode == "live" and rp is not None and envA.fowerd_train is not None:
            arr_true = envA.forward_arrive_time
            if arr_true is not None and envA._forward_csv_time < arr_true:
                P = envA.arrival_station["position"]
                Tq = envB.view_time
                truth = arr_true - envA.headway
                for m in ("tstd", "speed", "plan"):
                    est = envB.estimate_forward_arrival(Tq, P, method=m)
                    est_err.append({"ci": ci, "method": m, "err": (max(est, Tq) - truth) if est is not None else np.nan,
                                    "lead": truth - Tq})
        egoU._next_action = a
        sim.step()
        stepn += 1
        oA, rA, dA = envA.step(a)
        rawA, rawB = envA.last_raw_state, envB.last_raw_state
        recB = egoU.recs[-1] if egoU.recs else None
        rB = recB["r"] if recB else np.nan
        diffs = {}
        for k, vA in rawA.items():
            vB = rawB.get(k)
            d = _cmp_val(vA, vB)
            if d > 0:
                diffs[k] = d
        od = np.abs(np.asarray(oA) - np.asarray(envB.normalized_state))
        rows.append({"ci": ci, "step": stepn, "t": envA.t, "diff_keys": len(diffs), "obs_max": float(od.max()),
                     "r_diff": abs(rA - rB), "forb_diff": int(np.any(np.asarray(fA) != np.asarray(fB))),
                     "mode_diff": int(envA.current_mode != envB.current_mode),
                     "clear_A": rawA.get("forward_clear_remaining_time"), "clear_B": rawB.get("forward_clear_remaining_time"),
                     "hdev_A": rawA.get("headway_deviation"), "hdev_B": rawB.get("headway_deviation"),
                     "hb_A": rawA.get("headway_backward"), "hb_B": rawB.get("headway_backward"),
                     "bwd_delay_A": rawA.get("backward_train_delay"), "bwd_delay_B": rawB.get("backward_train_delay"),
                     "fwd_delay_A": rawA.get("forward_train_delay"), "fwd_delay_B": rawB.get("forward_train_delay"),
                     "hw_A": rawA.get("standard_headway"), "hw_B": rawB.get("standard_headway"),
                     "val_A": envA.last_llm_reward, "val_B": envB.last_llm_reward, "dwelling": int(envA.is_dwelling),
                     "act_A": a, "obs_argmax_diff": np.nan})
        if mode == "live" and "dqn" in _W:
            dq = DQNDriver(_W["dqn"])
            if not (dA or egoU.finished):
                rows[-1]["obs_argmax_diff"] = int(dq.act(envA, None, None) != dq.act(envB, None, None))
        for k, d in diffs.items():
            worst[k] = max(worst.get(k, 0.0), d)
        if dA or egoU.finished or stepn > 4000:
            rows[-1]["done_A"] = int(dA)
            rows[-1]["done_B"] = int(egoU.finished)
            break
    return {"ci": ci, "rows": rows, "worst": worst, "est_err": est_err,
            "result_A": "到着" if envA.goal_reached else ("見合わせ" if envA.suspended else f"失敗:{envA.fail_reason}"),
            "result_B": "到着" if envB.goal_reached else ("見合わせ" if envB.suspended else f"失敗:{envB.fail_reason}")}


class _ReplayDriver:
    """一致テスト用: 外から渡された操作をそのまま返す。"""
    name = "given"

    def reset(self):
        pass

    def act(self, env, u, sim):
        return u._next_action


def consistency_main(args, out_dir):
    import apex_ymulti as AY
    cases = [(i, tc["kw"]) for i, tc in enumerate(AY.TEST_CASES)]
    cfg = {"dqn_run": args.dqn_run, "dqn_cycle": args.dqn_cycle, "est": args.est, "dqn_horizon": args.dqn_horizon,
           "clear_cache": not args.keep_cache}
    res = {}
    for mode in ("priv", "live"):
        tasks = [{"ci": i, "kw": kw, "mode": mode, "policy": args.policy, "est": args.est} for i, kw in cases]
        out = []
        with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(cfg,)) as ex:
            futs = [ex.submit(consistency_case, t) for t in tasks]
            for f in as_completed(futs):
                out.append(f.result())
        out.sort(key=lambda r: r["ci"])
        res[mode] = out
        rows = pd.DataFrame([r for o in out for r in o["rows"]])
        rows.to_csv(os.path.join(out_dir, f"一致テスト_{mode}_全歩.csv"), index=False, encoding="utf-8-sig")
        per = []
        for o in out:
            rr = pd.DataFrame(o["rows"])
            per.append({"ci": o["ci"], "desc": AY.TEST_CASES[o["ci"]]["desc"], "steps": len(rr),
                        "result_A": o["result_A"], "result_B": o["result_B"],
                        "steps_with_diff": int((rr["diff_keys"] > 0).sum()), "obs_max": float(rr["obs_max"].max()),
                        "r_diff_max": float(rr["r_diff"].max()), "forb_diff": int(rr["forb_diff"].sum()),
                        "mode_diff": int(rr["mode_diff"].sum()),
                        "clear_absdiff_mean": float((rr["clear_A"] - rr["clear_B"]).abs().mean()),
                        "hdev_absdiff_mean": float((rr["hdev_A"] - rr["hdev_B"]).abs().mean()),
                        "val_absdiff_mean": float((rr["val_A"] - rr["val_B"]).abs().mean()),
                        "dqn_action_change": float(rr["obs_argmax_diff"].mean()) if rr["obs_argmax_diff"].notna().any() else np.nan,
                        "worst_keys": ", ".join(f"{k}:{v:.3g}" for k, v in sorted(o["worst"].items(), key=lambda x: -x[1])[:6])})
        pd.DataFrame(per).to_csv(os.path.join(out_dir, f"一致テスト_{mode}_ケース別.csv"), index=False, encoding="utf-8-sig")
        if mode == "live":
            ee = pd.DataFrame([e for o in out for e in o["est_err"]])
            if len(ee):
                ee.to_csv(os.path.join(out_dir, "先行の到着の推定の誤差_全歩.csv"), index=False, encoding="utf-8-sig")
                g = ee.groupby("method")["err"].agg(["count", "mean", lambda s: s.abs().mean(), lambda s: s.abs().quantile(0.9)])
                g.columns = ["n", "誤差の平均[秒]", "絶対誤差の平均[秒]", "絶対誤差の90%点[秒]"]
                g.to_csv(os.path.join(out_dir, "先行の到着の推定の誤差.csv"), encoding="utf-8-sig")
                print("\n=== 先行が次駅に着く時刻の推定の誤差（推定−実際。着く前の全歩）===")
                print(g.round(2).to_string())
        print(f"\n=== 一致テスト（{'1: 特権あり' if mode == 'priv' else '2: CBTC で見える量だけ'}）===")
        print(pd.DataFrame(per)[["ci", "desc", "steps", "result_A", "result_B", "steps_with_diff", "obs_max", "r_diff_max",
                                 "clear_absdiff_mean", "hdev_absdiff_mean", "val_absdiff_mean",
                                 "dqn_action_change"]].round(4).to_string(index=False))
    # 一致テスト3: 全列車標準運転・定時で、真ん中の列車の乖離
    import ma_scenarios_ymulti as MSC
    t3 = []
    with ProcessPoolExecutor(min(args.workers, 3), initializer=_init_worker, initargs=(cfg,)) as ex:
        t3_cases = (("M5_00", "M5_01", "M5_30") if route_name() == "ext5" else
                    ("MT_00", "MT_01") if route_name() == "tozai" else ("MA00", "MA01", "MA12"))
        futs = {ex.submit(run_task, {"scen": s, "driver": "std", "dump_dir": os.path.join(out_dir, "記録")}): s["name"]
                for s in MSC.ma_cases() if s["name"] in t3_cases}
        for f in as_completed(futs):
            f.result()
    for nm in t3_cases:
        d = pd.read_csv(os.path.join(out_dir, "記録", f"{nm}_std_記録.csv"))
        d = d[d["dw"] == 0]
        for tr, g in d.groupby("train"):
            t3.append({"case": nm, "train": tr, "hdev_mean": g["hdev"].mean(), "hdev_absmean": g["hdev"].abs().mean(),
                       "hdev_p95": g["hdev"].abs().quantile(0.95), "spacing_share": (g["mode"] == "spacing").mean()})
    t3 = pd.DataFrame(t3)
    t3.to_csv(os.path.join(out_dir, "一致テスト3_標準運転の乖離.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 一致テスト3（全列車 標準運転・定時。乖離 headway_deviation[秒]）===")
    print(t3.round(2).to_string(index=False))
    return res


# =============================================================================
# main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="複数列車の協調運転の評価（マルチエージェント化 M0・M1）")
    ap.add_argument("--cases", nargs="*", default=None, help="MA00 MA03 ...（既定は全部）")
    ap.add_argument("--drivers", nargs="*", default=["ato", "std", "rule", "dqn"])
    ap.add_argument("--route", default=None, choices=["base", "ext5", "tozai"],
                    help="路線（既定は環境変数 YMULTI_ROUTE、無ければ base＝羽前成田→白兎→蚕桑。ext5＝5駅・2026-11-25。tozai＝東西線 東陽町→日本橋・2026-12-04）")
    ap.add_argument("--dqn-run", default=None, help="既定は base が data_ymulti/20261117105142_split・ext5 が data_ymulti_ext5/20261123001506_split"
                                                    "（東西線は既定なし。dqn を走らせるなら指定する）")
    ap.add_argument("--dqn-cycle", type=int, default=None, help="既定は分析で選んだサイクルか、失敗0で報酬の合計が最も高いサイクル")
    ap.add_argument("--dqn-cycles", type=int, nargs="+", default=None,
                    help="学習の推移を見る: 並べるサイクル（DQN だけサイクルごとに走らせ、ほかの運転は1回。推移.csv・推移.png）")
    ap.add_argument("--every", type=int, default=0,
                    help="学習の推移を見る: --dqn-run に保存された重みのうち、この刻みのサイクルと最新を並べる（例 1000）")
    ap.add_argument("--est", default="tstd", choices=["tstd", "speed", "plan"], help="先行が次駅に着く時刻の推定の式")
    ap.add_argument("--random", type=int, default=0, help="ランダム評価のエピソード数（0 なら固定のテストケース）")
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--rule-score", action="store_true", help="各歩のルール報酬も記録する（遅くなる）")
    ap.add_argument("--dump", action="store_true", help="列車ごとの1歩ごとの記録を CSV に書く")
    ap.add_argument("--check-consistency", action="store_true")
    ap.add_argument("--policy", default="dqn", choices=["dqn", "std", "ato"], help="一致テストで操作を決める運転")
    ap.add_argument("--name", default="")
    ap.add_argument("--keep-cache", action="store_true",
                    help="ケースの初めに近い状態のキャッシュを空にしない（2026-11-25 より前と同じ。結果が前に走らせたケースで少し変わる）")
    ap.add_argument("--hw-std", default=None, choices=["ma", "single"],
                    help="列車間隔の乖離の標準（2026-11-26）: ma＝マルチの間隔の標準表（全列車が標準運転・定時なら0。ma_headway_table_ymulti）・"
                         "single＝本体の表（単独版の場面で作った表・11/26 までの結果と同じ）。既定は 5駅 ma・今の2区間 single")
    ap.add_argument("--overspeed-fail", action="store_true",
                    help="走行中に制限速度を +0.5km/h より超えたら失敗に数える（以後 ATO。2026-11-26。既定は今までどおり数えない）")
    ap.add_argument("--dqn-horizon", default="base", choices=["base", "ext5"],
                    help="ext5: 5駅で学んだ DQN の区間1の観測39・40（2駅先までの残り）を5駅の値にする（2026-11-25）")
    args = ap.parse_args()
    _cpu_only()
    # 【2026-11-25】路線は config_ymulti を読む前に決める（ワーカーにも環境変数で引き継がれる）
    if args.route:
        os.environ["YMULTI_ROUTE"] = args.route
    args.route = route_name()
    if args.dqn_run is None:
        args.dqn_run = EXT5_DQN_RUN if args.route == "ext5" else (TOZAI_DQN_RUN if args.route == "tozai" else DEFAULT_DQN_RUN)
    if args.route == "tozai" and args.dqn_run is None:
        # 【2026-12-04 東西線】DQN がまだ無いので、--dqn-run が無ければ dqn の運転は外す（一致テストは標準運転で操作を決める）
        if "dqn" in args.drivers:
            print("[注意] 東西線の DQN の run が指定されていないので、dqn の運転は外します（--dqn-run で指定）")
            args.drivers = [d for d in args.drivers if d != "dqn"]
        if args.check_consistency and args.policy == "dqn":
            args.policy = "std"
    import ma_headway_table_ymulti as MHT
    if args.hw_std is None:
        args.hw_std = MHT.default_mode()

    # 【2026-12-04】東西線は DQN がまだ無いので、一致テストでも run が無ければ読まない（山形はいつも既定の run がある＝今までどおり）
    need_dqn = ("dqn" in args.drivers) or (args.check_consistency and args.policy == "dqn") or (args.check_consistency and args.dqn_run is not None)
    cycles = None
    if need_dqn and (args.every or args.dqn_cycles):
        cycles = saved_cycles(args.dqn_run, args.every) if args.every else sorted(set(args.dqn_cycles))
        if not cycles:
            raise SystemExit(f"重みが見つかりません: {args.dqn_run}")
        args.dqn_cycle = cycles[-1]
    if need_dqn and args.dqn_cycle is None:
        args.dqn_cycle = dqn_pick_cycle(args.dqn_run)
    if not need_dqn:
        args.dqn_run = None
    if cycles is None and args.dqn_cycle is not None:
        cycles = [args.dqn_cycle]
    trend = cycles is not None and len(cycles) > 1
    stamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    tag = args.name or ("一致テスト" if args.check_consistency else
                        ("学習の推移" if trend else ("ランダム" if args.random else "協調のテスト")))
    out_dir = os.path.join(out_root(), f"{stamp}_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    meta = versions()
    meta.update({"args": vars(args), "started": stamp})
    if args.hw_std == "ma":
        _t = MHT.MAHeadwayTable()
        meta["hw_table"] = {"path": os.path.relpath(_t.path, BASE_DIR), "info": _t.info}
    json.dump(meta, open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[出力先] {out_dir}")
    print(f"[乖離の標準] {args.hw_std}（" + ("マルチの間隔の標準表: 全列車が標準運転・定時なら0" if args.hw_std == "ma"
                                          else "本体の表: 単独版の場面で作った表") + "）")
    if args.dqn_run:
        print(f"[DQN] {args.dqn_run} サイクル " + (f"{cycles[0]}〜{cycles[-1]}（{len(cycles)}個）" if trend else f"{args.dqn_cycle}"))
    if args.check_consistency:
        consistency_main(args, out_dir)
        return

    import ma_scenarios_ymulti as MSC
    if args.random:
        scens = MSC.eval_episodes(args.random, args.seed)
    else:
        scens = MSC.ma_cases()
        if args.cases:
            scens = [s for s in scens if s["name"] in set(args.cases)]
    cfg = {"dqn_run": args.dqn_run, "dqn_cycle": args.dqn_cycle, "est": args.est, "rule_score": args.rule_score,
           "dqn_horizon": args.dqn_horizon, "clear_cache": not args.keep_cache, "hw_std": args.hw_std,
           "limit_obs": bool(args.dqn_run) and dqn_num_states(args.dqn_run) >= 65, "overspeed_fail": args.overspeed_fail,
           "rule_obs": bool(args.dqn_run) and dqn_num_states(args.dqn_run) >= 75,
           "tt_obs": bool(args.dqn_run) and dqn_num_states(args.dqn_run) >= 85}
    tasks = []
    for s in scens:
        for d in args.drivers:
            for c in (cycles if (d == "dqn" and trend) else [args.dqn_cycle if d == "dqn" else None]):
                # 推移を見るときは、図と記録は最後のサイクルとほかの運転だけ（多すぎるため）
                last = (not trend) or d != "dqn" or c == cycles[-1]
                tasks.append({"scen": s, "driver": d, "dqn_cycle": c, "cycle_tag": trend,
                              "fig_dir": None if (args.no_fig or not last) else os.path.join(out_dir, "図", s["name"]),
                              "dump_dir": os.path.join(out_dir, "記録") if (args.dump and last) else None})
    t0 = time.time()
    summ, trains, stations = [], [], []
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(cfg,)) as ex:
        futs = {ex.submit(run_task, t): (t["scen"]["name"], t["driver"]) for t in tasks}
        for k, f in enumerate(as_completed(futs), 1):
            nm = futs[f]
            try:
                s, tr, st = f.result()
            except Exception as e:
                import traceback
                print(f"[エラー] {nm}: {e}\n{traceback.format_exc()}")
                continue
            summ.append(s)
            trains += tr
            stations += st
            if k % max(1, len(tasks) // 20) == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} 済み（{time.time() - t0:.0f}秒）")
    order = {s["name"]: i for i, s in enumerate(scens)}
    dorder = {d: i for i, d in enumerate(args.drivers)}
    df = pd.DataFrame(summ)
    df["cycle"] = pd.to_numeric(df["cycle"], errors="coerce")
    df = df.sort_values(by=["case", "driver", "cycle"],
                        key=lambda c: c.map(order) if c.name == "case" else (c.map(dorder) if c.name == "driver" else c))
    df.to_csv(os.path.join(out_dir, "summary.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(trains).to_csv(os.path.join(out_dir, "trains.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(stations).to_csv(os.path.join(out_dir, "stations.csv"), index=False, encoding="utf-8-sig")
    cols = ["case", "driver", "W_mean", "delay_sum", "delay_max", "energy_kwh", "stop_mid_s", "stop_mid_approach_s",
            "failures", "switches", "short_phases", "held_s", "disc_nn"]
    last_df = df[(df["driver"] != "dqn") | (df["cycle"] == args.dqn_cycle)] if trend else df
    if trend:
        trend_report(df, args.drivers, cycles, out_dir, args.dqn_run, paired=bool(args.random))
        print(f"\n（ケースごとの値は summary.csv。下はサイクル {args.dqn_cycle} のもの）")
    if not args.random or not trend:
        print("\n=== まとめ（ケース × 運転）===")
        print(last_df[cols].round(2).to_string(index=False))
    if args.random:
        paired_report(last_df, args.drivers, out_dir)
    elif not args.no_fig:
        plot_summary(os.path.join(out_dir, "まとめ.png"), last_df, args.drivers)
    print(f"\n[出力先] {out_dir}（{time.time() - t0:.0f}秒）")


def saved_cycles(run, every):
    """run に保存された重み（走行用と停車用の両方があるサイクル）のうち、every の刻みのものと最新。"""
    cs = set()
    for q in glob.glob(os.path.join(run, "*_dwell.weights.h5")):
        b = os.path.basename(q).split("_")[0]
        if b.isdigit() and os.path.exists(os.path.join(run, f"{b}.weights.h5")):
            cs.add(int(b))
    if not cs:
        return []
    out = sorted(c for c in cs if every and c % every == 0)
    if max(cs) not in out:
        out.append(max(cs))
    return out


TREND_METRICS = [("W_mean", "乗客の平均待ち時間 W [秒]", "mean"), ("delay_sum", "終着の遅れの合計 [秒]", "sum"),
                 ("stop_mid_s", "駅間停車（運転者の区間）[秒]", "sum"), ("failures", "失敗の数", "sum"),
                 ("energy_kwh", "力行エネルギー [kWh]", "sum"), ("short_phases", "5秒未満のノッチ操作 [回]", "sum"),
                 ("stop_mid_approach_s", "駅間停車（進入）[秒]", "sum"), ("switches", "ノッチの切り替え [回]", "sum")]


def trend_report(df, drivers, cycles, out_dir, run, paired=False):
    """学習の推移: DQN はサイクルごと、ほかの運転は1回の値を、ケース（エピソード）全体で集計して並べる（推移.csv・推移.png）。
    W はケースの平均、ほかは合計。paired=True（ランダム評価）なら ATO との対の差（W・遅れ・駅間停車）の平均と95%区間も。"""
    rows = []
    for d in drivers:
        sub = df[df["driver"] == d]
        groups = sub.groupby("cycle") if d == "dqn" else [(None, sub)]
        for c, g in groups:
            r = {"driver": d, "cycle": c, "n": len(g)}
            for m, _lab, how in TREND_METRICS:
                v = g[m].astype(float)
                r[m] = v.mean() if how == "mean" else v.sum()
            if paired and d != "ato" and "ato" in drivers:
                b = df[df["driver"] == "ato"].set_index("case")
                s2 = g.set_index("case")
                common = b.index.intersection(s2.index)
                for m in ("W_mean", "delay_sum", "stop_mid_s"):
                    x = (s2.loc[common, m].astype(float) - b.loc[common, m].astype(float)).dropna()
                    mu = x.mean()
                    se = x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else np.nan
                    r[f"{m}_ATOとの差"] = mu
                    r[f"{m}_ATOとの差_95%下"] = mu - 1.96 * se
                    r[f"{m}_ATOとの差_95%上"] = mu + 1.96 * se
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "推移.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 学習の推移（DQN はサイクルごと・ほかの運転は1回。W はケースの平均、ほかは合計）===")
    show = ["driver", "cycle", "n"] + [m for m, _l, _h in TREND_METRICS[:6]]
    if paired:
        show += [c for c in out.columns if c.endswith("ATOとの差")]
    print(out[show].round(2).to_string(index=False))
    try:
        plot_trend(os.path.join(out_dir, "推移.png"), out, drivers, run)
    except Exception as e:
        print(f"[推移の図は描けませんでした] {e}")
    return out


def plot_trend(path, tr, drivers, run):
    """推移の図（小さな図を並べる）。DQN の線をサイクルに沿って描き、ほかの運転は横の破線（右端に名前）。"""
    plt = _plt()
    is_ma = run is not None and os.path.exists(os.path.join(str(run), "ma_config.json"))   # マルチで学習した run か
    dq_col = DRIVER_COLORS["dqn_ma" if is_ma else "dqn"]
    dq_lab = DRIVER_LABELS["dqn_ma" if is_ma else "dqn"]
    mets = TREND_METRICS[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    dq = tr[tr["driver"] == "dqn"].sort_values("cycle")
    for ax, (m, lab, _how) in zip(axes.ravel(), mets):
        lab = lab.replace("終着", terminal_name())
        if len(dq):
            ax.plot(dq["cycle"], dq[m], color=dq_col, lw=2, marker="o", ms=4, zorder=3, label=dq_lab)
        for d in drivers:
            if d == "dqn":
                continue
            v = tr[(tr["driver"] == d)][m]
            if len(v):
                ax.axhline(float(v.iloc[0]), color=DRIVER_COLORS.get(d, "gray"), lw=1.2, ls="--", zorder=2,
                           label=DRIVER_LABELS.get(d, d))
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("サイクル", fontsize=9)
        ax.grid(alpha=0.3, lw=0.5, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        if m in ("failures", "short_phases", "stop_mid_s"):
            from matplotlib.ticker import MaxNLocator
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            top = float(np.nanmax(tr[m].astype(float))) if len(tr) else 0.0
            ax.set_ylim(-0.03 * max(top, 1.0), max(top, 1.0) * 1.08)
    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"学習の推移（{os.path.basename(str(run).rstrip('/'))}・値は 推移.csv）", fontsize=11, y=0.955)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def paired_report(df, drivers, out_dir):
    """同じエピソードを運転だけ変えた対で、ATO との差の平均と95%信頼区間を出す（合否は W の差の上端が0未満か）。"""
    base = "ato"
    if base not in drivers:
        return
    rows = []
    b = df[df["driver"] == base].set_index("case")
    for d in drivers:
        if d == base:
            continue
        s = df[df["driver"] == d].set_index("case")
        common = b.index.intersection(s.index)
        for m in ("W_mean", "delay_sum", "energy_kwh", "stop_mid_s", "failures", "switches", "short_phases"):
            x = (s.loc[common, m].astype(float) - b.loc[common, m].astype(float)).dropna()
            n = len(x)
            mu = x.mean()
            se = x.std(ddof=1) / math.sqrt(n) if n > 1 else np.nan
            rows.append({"driver": d, "metric": m, "n": n, "差の平均（運転−ATO）": mu,
                         "95%区間 下": mu - 1.96 * se, "95%区間 上": mu + 1.96 * se})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "ATOとの対の差.csv"), index=False, encoding="utf-8-sig")
    print("\n=== ATO との対の差（同じエピソード・運転だけ変える）===")
    print(out.round(3).to_string(index=False))
    req = df.groupby("driver")[["stop_mid_s", "failures"]].sum()
    print("\n必須（駅間停車の秒・失敗の数の合計）:")
    print(req.to_string())


def versions():
    """使った本体の版（プロンプト・見込み・報酬NN）を run_config に書く。"""
    out = {}
    try:
        import prompt_versions_ymulti as PV
        out["prompt_version"] = PV.CURRENT
    except Exception as e:
        out["prompt_version"] = f"不明（{e}）"
    nn_dir = ""
    try:
        import config_ymulti as CFG
        out["fc_ver"] = getattr(CFG, "FC_VER", None)
        out["route"] = CFG.ROUTE                                   # 【2026-11-25】路線と報酬NN のフォルダも書く
        nn_dir = CFG.REWARD_NN_DIR or ""
        out["reward_nn_dir"] = nn_dir or "（作業フォルダ直下＝今の2区間の本番）"
    except Exception:
        pass
    mp = os.path.join(BASE_DIR, nn_dir, "direct_reward_manifest_ymulti.json")
    if os.path.exists(mp):
        st = os.stat(mp)
        m = json.load(open(mp, encoding="utf-8"))
        out["reward_nn_manifest_mtime"] = datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")
        out["reward_nn_features"] = len(m.get("feature_names", m.get("features", [])) or [])
    return out


if __name__ == "__main__":
    main()
