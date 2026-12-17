# -*- coding: utf-8 -*-
"""
複数駅間版（羽前成田 → 白兎 → 蚕桑）の Apex DQN 学習エントリポイント。

既存 `apex2.py` / `apex.py` / `apex3.py` は**一切変更しない**。出力先も `data_ymulti/` に分離する。

既存 apex2.py との違い
  1. 環境が `environment_ymulti.EnvironmentYMulti`（**1エピソード＝2駅間＋中間駅の停車判断**）
  2. 観測が30次元 → **40次元**（停車中フラグ・停車経過・標準運転曲線との差・通算ダイヤなど）
  3. **Double DQN を既定にする。** 複数駅間ではエピソードが2倍以上長く、駅手前100mの0.1秒刻みが
     駅の数だけ増えるためブートストラップ連鎖が伸び、vanilla max の過大評価バイアスが
     蓄積しやすい（CLAUDE.md「残る副作用」・計画書 §8.3）。`--no-double` で従来動作に戻せる。
  4. 先行列車は `input/f_train_ymulti/`（白兎・蚕桑の2駅で停車するパターン）を使う。

行動空間は既存と同じ3ノッチ（`actions.Actions`）。停車中は環境側で
「力行＝発車 / 制動＝待機」に読み替え、惰行を `forbidden_action` で禁止する。

使い方:
    python apex_ymulti.py                      # 既定（Actor 6並列・Double DQN）
    python apex_ymulti.py --actors 4
    python apex_ymulti.py --reward rule        # 報酬NNが未学習のうちは暫定ルール報酬で回す
"""
import os

# メモリ対策（既存 apex2.py と同じ）
os.environ["MALLOC_ARENA_MAX"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["RAY_raylet_start_wait_time_s"] = "120"

import sys
import gc
import csv
import json
import time
import ctypes
import random
import argparse
import datetime
from collections import deque

import numpy as np
# 【2026-10-12】`uv run` で起動すると、Ray が「uv の環境をワーカーにも用意する」ためにプロジェクトのフォルダ全体を
# 固めて送ろうとし、上限 512MB を超えて ray.init() が失敗する（評価済みデータやバックアップが増えて 552MB になった）。
# 1台のマシンで同じ仮想環境を使うので送る必要はない。Ray の uv 連携を切っておく（import ray より前に設定する必要がある）
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
import ray

# psutil は「メモリ使用量の表示」だけに使う任意依存。
# 現在の .venv には入っておらず requirements.txt にも記載が無い（既存 apex2.py はここで
# ImportError になる）。学習の本体に影響しないので、無い場合は表示を省いて動かす。
try:
    import psutil
except ImportError:
    psutil = None
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")

from segment_tree import SumTree
from model import QNetwork
from actions import Actions

import config_ymulti as CFG
import reward_features_ymulti as rf
from environment_ymulti import EnvironmentYMulti, MIN_HEADWAY_WITH_START_DWELL as EnvironmentYMulti_MIN_HEADWAY
import runcurve_plot_ymulti as rcp
import headway_measure_ymulti as HM

tf.config.set_visible_devices([], "GPU")
for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass

NUM_STATES = EnvironmentYMulti.NUM_STATES
NUM_ACTIONS = len(Actions)

# --- 駅停車中の発車判断を学習させるための設定（2026-09-10 追加・設計メモ §10.10）---
# 【背景】先行列車も指令交信も無い（＝定時運行すべき）局面で、白兎の停車が90〜420秒に
# 延びるサイクルが繰り返し現れていた。報酬関数は正しく30秒発車を最適としている
# （実測の割引収益: 停車30秒 +34.05 / 90秒 −5.05 / 420秒 −103.89）ので、原因は学習側にある。
# 【2026-09-11 改訂】停車を一律20にしたところ、**長時間停車のエピソードでリプレイが
# 停車行に埋まり**、羽前成田→白兎の巡航がノコギリ運転に崩れた（設計メモ §10.11）。
# 優先度は遷移1件ごとに付くので、420秒停車すると停車だけで 420×20＝8,400 の質量になり、
# 巡航全体（約400件×0.5＝200）を42倍で圧倒していた（巡航シェア 3.0% → 1.3%）。
# そこで**発車判断の局面に質量を集め、待ち続けの尾は下げる**配分に変える。
# 尾を下げる根拠は報酬側にある: 状況①の待機は超過30秒（＝停車60秒）で0.0に飽和し、
# 状況③の待機は経過によらず0.9で平坦なので、60秒を超えた待機の行には識別情報が無い。
DWELL_PRIORITY = 3.0          # 停車中（発車判断の局面）の優先度補正
DWELL_TAIL_PRIORITY = 1.0     # 判断の窓を超えた「待ち続け」の尾
DWELL_DEPART_PRIORITY = 20.0  # 発車した遷移（＝判断の境界そのもの）
DWELL_DECISION_WINDOW = 90.0  # ここまでを発車判断の局面とみなす停車経過[秒]
DWELL_NSTEP = 5               # 停車中のみ n ステップリターンを使う


def free_ray_refs(*refs):
    flat = []
    for ref in refs:
        if ref is None:
            continue
        if isinstance(ref, (list, tuple, set)):
            flat.extend(x for x in ref if x is not None)
        else:
            flat.append(ref)
    if not flat:
        return
    try:
        ray._private.internal_api.free(flat, local_only=False)
    except Exception:
        try:
            ray.internal.free(flat)
        except Exception:
            pass


# =============================================================================
# 学習シナリオ（Actor がランダムに選ぶ）
# =============================================================================
def fwd_stations():
    """先行が止まる駅（STATION_INDICES 上の位置。羽前成田の次から終着まで）。今の2区間は [1, 2]（白兎・蚕桑）、
    ext5 は [1, 2, 3, 4]（白兎・蚕桑・鮎貝・四季の郷）。【2026-11-20】突発的な遅延・指令の当該駅・先行の団子の停車を全駅で引く（利用者の判断）"""
    return list(range(1, len(CFG.STATION_INDICES)))


def ontime_delay(rng):
    """定時の遅れ[秒]（遅れ0秒、CFG.NORMAL_ONTIME_EXACT_PROB の残りは 0〜CFG.NORMAL_ONTIME_JITTER_S 秒の一様乱数）"""
    return (0.0 if rng.random() < CFG.NORMAL_ONTIME_EXACT_PROB
            else float(rng.uniform(0.0, CFG.NORMAL_ONTIME_JITTER_S)))


def sample_scenario(rng, trains_ontime_prob=0.0):
    """学習用のシナリオを1つ引く。

    先行なし3割 / 先行あり（指令なし）4割 / 指令交信あり3割。
    自列車の出発遅延は 0〜60秒（既存 apex2 は0〜20秒だが、複数駅間では
    **自列車が遅れているほど先行の延着を観測しやすくなる**ため、発車判断の学習に効く）。

    **後続列車は上記と直交して4割のエピソードに付ける**（2026-09-29）。
    先行の塞ぎと後続の接近は同時に起こるため、別のシナリオ群にすると
    「間隔調整と駅間停車防止が重複する局面」が学習データに現れない。
    出発遅延は 0〜360秒（あやめ公園発車時点の遅延としてのみ表現できる）。

    【2026-10-29 利用者の判断】CFG.NORMAL_ONTIME_PROB の確率で、定時（遅れ0秒、一部は0〜9秒）・前後に列車なし（テストの通常運転と同じ条件）を引く。
    以前は「先行なし・後続なし・遅れ10秒未満」が2.4%しかなく、通常運転のテストで方策が安定しなかった（設計メモ §10.64）。
    残りは今までと同じ割合（先行の団子・先行なし・先行あり・指令）

    【2026-10-29 利用者の判断】先行あり（指令なし）の先行の停車は、白兎・蚕桑それぞれ 標準停車＋突発的な遅延（CFG.F_SUDDEN_DELAY_TRAIN
    ＝0〜30秒の一様乱数）。以前は CFG.F_DWELL_PAIRS の13通りから選び、半分近くが予告のない長い停車だった。長い停車は指令交信のシナリオだけ

    【2026-11-12 利用者の判断（案A）・設計メモ §10.103】先行あり（指令なし）と指令交信ありのシナリオで、trains_ontime_prob の確率で
    自列車を定時（ontime_delay: 遅れ0秒、3割は0〜9秒）にする。残りは今までどおり 0〜60秒の一様乱数。テストケース42本のうち38本は
    自列車が定時で先行・指令・後続がいるが、学習では「定時（遅れ5秒未満）で先行あり」が2.4%・「定時で指令あり」が1.8%しかなく、
    残る崩れ（羽前成田で走り出さない・白兎の早発と待ちすぎ・加速区間の終わりのあとの力行）がこの条件に集中していた（§10.96・§10.101）。
    0.5 で 13.6%・10.3%（遅れ5秒未満。20万本で数えた）。既定 0.0 は 11/12 までと同じ（乱数の引き方も同じ。apex_ymulti_split.py が --trains-ontime-prob で渡す）
    """
    if rng.random() < CFG.NORMAL_ONTIME_PROB:
        return {"delay": ontime_delay(rng)}
    ego_delay = rng.uniform(0.0, 60.0)
    # 後続列車の出発遅延。None なら後続なし。
    bwd = ({"backward_delay": rng.choice([0.0, 0.0, 120.0, 360.0, rng.uniform(0.0, 360.0)])}
           if rng.random() < 0.4 else {})
    r = rng.random()
    # 【2026-10-23 利用者の判断】先行の団子（先行がさらに前の列車に詰まって V1 で惰行し V2 前後で走り続ける）を
    # CFG.SLOW_FWD_PROB の確率で選ぶ。テストケースだけに合わせないよう、先行の速さのパターン・各駅の停車・出発間隔・後続を毎回ランダムにする
    if r < CFG.SLOW_FWD_PROB:
        return slow_forward_scenario(rng)
    r = (r - CFG.SLOW_FWD_PROB) / (1.0 - CFG.SLOW_FWD_PROB)    # 残りは今までと同じ割合（先行なし3割・先行あり4割・指令3割）
    if r < 0.3:
        return {"delay": ego_delay, **bwd}
    if trains_ontime_prob > 0.0 and rng.random() < trains_ontime_prob:
        ego_delay = ontime_delay(rng)       # 【2026-11-12 案A】先行あり・指令ありで自列車を定時にする

    coast = rng.choice(CFG.F_COAST_SPEEDS_TRAIN)
    # 出発間隔は 運転間隔 −80秒 〜 運転間隔（山形は 40〜120秒で今までと同じ。東西線8時台は 60〜140秒）
    headway = rng.uniform(CFG.STD_DEPARTURE_INTERVAL - 80.0, CFG.STD_DEPARTURE_INTERVAL)
    if r < 0.7:
        # 停車30秒の走行表を、環境の forward_dwell で駅ごとに 標準停車＋突発的な遅延 にする（2026-10-29）
        return {"delay": ego_delay,
                "f_train_csv": CFG.f_train_csv(coast, 30, 30),     # 走行表の名前の b30_c30 は「標準停車の表」（東西線も同じ名前）
                "headway": headway,
                "forward_dwell": {k: sudden_dwell(rng, k) for k in fwd_stations()}, **bwd}    # 今の2区間は {1, 2} の順に引く（今までと同じ）

    # 指令交信あり。先行列車の実軌道も指令の内容と一致させる（矛盾したデータを作らない）。
    dtype = rng.choice([k for k in CFG.DISPATCH_ORDER if k != "none"])
    station = rng.choice(fwd_stations())        # 今の2区間は [1, 2]（今までと同じ引き方）。ext5 は白兎〜四季の郷
    kw = {"delay": ego_delay,
          "f_train_csv": CFG.f_train_csv_for_dispatch(coast, dtype, station),
          "headway": headway,
          "dispatch": {"type": dtype, "station": station}, **bwd}
    d = CFG.DISPATCH_TYPES[dtype]
    if getattr(CFG, "DISPATCH_HIDE_DURATION", False):
        # 【2026-11-15 v23・利用者の判断】指令は内容だけ（停車時間は示さない）。先行の当該駅での停車は種類ごとに「最短＋指数分布」で引く
        # （CFG.DISPATCH_DWELL_SAMPLE。経過時間から運転再開を見込めないので、待つと決めたら運転再開を観測するまで待つ）。
        # 運転調整は本文を3通り（車いすのお客様のご案内・荷物捜索・運転調整）から選ぶ
        texts = CFG.DISPATCH_TEXTS.get(dtype)
        if texts:
            kw["dispatch"]["text"] = rng.choice(texts)
        x = CFG.sample_dispatch_dwell(rng, dtype)
        if x is None and CFG.ROUTE != "base" and d["forward_dwell"]:
            x = float(d["forward_dwell"])       # 【2026-11-20】ext5 の走行表は全駅30秒なので、人身事故などは指令の時間を停車にする（乱数は引かない）
        if x is not None:
            kw["forward_dwell"] = {station: x + dispatch_dwell_shift(station)}
    elif d["hold_recommended"] and d["forward_dwell"]:
        # 【2026-10-22（v11）利用者の判断】指令の停車時間は目安で、実際はずれる。先行の当該駅での停車を
        # 指令の時間 ±DISPATCH_DWELL_JITTER_S でランダムにする（自列車は先行が運転を再開するまで駅で待つのが正解）
        j = CFG.DISPATCH_DWELL_JITTER_S
        kw["forward_dwell"] = {station: max(60.0, d["forward_dwell"] + rng.uniform(-j, j))}
    if station == 1:
        # 当該駅が白兎なら「羽前成田に留まる」判断が必要なので起点駅の停車フェーズから始める。
        # このとき開始時刻が標準停車ぶん前倒しになるので、出発間隔に下限を設けないと
        # 先行がまだ起点駅の構内にいる初期条件になってしまう。
        kw["start_dwell"] = True
        kw["headway"] = max(headway, EnvironmentYMulti_MIN_HEADWAY)
    return kw


def sudden_dwell(rng, k=None):
    """突発的な遅延を足した先行の駅の停車[秒]（標準停車30秒＋CFG.F_SUDDEN_DELAY_TRAIN の一様乱数。2026-10-29 利用者の判断）。
    【2026-11-20 東西線】標準停車は駅 k の値（CFG.std_dwell。山形はどの駅も30秒で今までと同じ）"""
    lo, hi = CFG.F_SUDDEN_DELAY_TRAIN
    return CFG.std_dwell(k) + float(rng.uniform(lo, hi))


YAMAGATA_STD_DWELL = 30.0     # 指令の停車の値（DISPATCH_TYPES・DISPATCH_DWELL_SAMPLE・EXT5_ADJUST）を決めたときの標準停車（山形）


def dispatch_dwell_shift(station):
    """指令の先行の当該駅の停車に足す秒（【2026-11-20 東西線】指令の停車は山形の標準停車30秒を含んだ値なので、駅ごとの標準停車との差を足す。
    「標準停車を超えて止まる分」を山形と同じにする。山形は0）"""
    if CFG.LINE != "tozai":
        return 0.0
    return CFG.std_dwell(station) - YAMAGATA_STD_DWELL


def slow_forward_scenario(rng):
    """先行の団子の学習シナリオ（2026-10-23・利用者の判断）。

    先行は CFG.F_SLOW_PATTERNS_TRAIN のどれか（V1 で惰行して V2 前後で走り続ける）。白兎・蚕桑の停車は
    CFG.F_SLOW_DWELL_TRAIN の一様乱数を駅ごとに引く（3割は両駅を同じ値にする。2026-10-29 から 30〜60秒＝突発的な遅延0〜30秒。
    以前は30〜70秒）。出発間隔は CFG.F_SLOW_HEADWAY_TRAIN の一様乱数
    （先行が自分の前に詰まって遅れている分だけ120秒より短いこともある）。後続は7割で付け、遅れは半分が0秒・残りは0〜120秒。
    自列車の遅れは7割が0秒・残りは0〜30秒（テストは定時で、遅れの局面は他のシナリオで学ぶ）。
    """
    v1, v2 = rng.choice(CFG.F_SLOW_PATTERNS_TRAIN)
    lo, hi = CFG.F_SLOW_DWELL_TRAIN
    st = fwd_stations()
    if CFG.LINE == "tozai":
        # 【2026-11-20 東西線】駅ごとの標準停車＋突発的な遅延（3割は全駅で同じ遅延）
        dlo, dhi = CFG.F_SUDDEN_DELAY_TRAIN
        e1 = rng.uniform(dlo, dhi)
        same = rng.random() < 0.3
        fd = {k: CFG.std_dwell(k) + (e1 if (k == st[0] or same) else rng.uniform(dlo, dhi)) for k in st}
        kw = {"delay": 0.0 if rng.random() < 0.7 else rng.uniform(0.0, 30.0),
              "f_train_csv": CFG.f_train_slow_csv(v1, v2),
              "headway": rng.uniform(*CFG.F_SLOW_HEADWAY_TRAIN),
              "forward_dwell": fd}
        if rng.random() < 0.7:
            kw["backward_delay"] = 0.0 if rng.random() < 0.5 else rng.uniform(0.0, 120.0)
        return kw
    db = rng.uniform(lo, hi)
    if len(st) <= 2:
        dc = db if rng.random() < 0.3 else rng.uniform(lo, hi)        # 今の2区間（今までと同じ引き方）
        fd = {1: db, 2: dc}
    else:
        # 【2026-11-20】ext5: 3割は全駅を白兎と同じ停車、残りは駅ごとに引く
        same = rng.random() < 0.3
        fd = {1: db, **{k: (db if same else rng.uniform(lo, hi)) for k in st[1:]}}
    kw = {"delay": 0.0 if rng.random() < 0.7 else rng.uniform(0.0, 30.0),
          "f_train_csv": CFG.f_train_slow_csv(v1, v2),
          "headway": rng.uniform(*CFG.F_SLOW_HEADWAY_TRAIN),
          "forward_dwell": fd}
    if rng.random() < 0.7:
        kw["backward_delay"] = 0.0 if rng.random() < 0.5 else rng.uniform(0.0, 120.0)
    return kw


# 後続ありで先行が長く停車するケースの指令交信（後続の遅れ → (種別, 当該駅)。当該駅 1＝白兎・2＝蚕桑）。
# 3ケースとも同じ指令にすると、後続0秒と120秒で後続の遅れが指令の待ちに吸収されて同じ動きになるので、
# 種別と当該駅を変える（2026-10-13 利用者の判断「予告なしは要らない・指令交信を何かしら入れる」）
SIM5_DISPATCH = {0: ("sick", 1), 120: ("door", 2), 360: ("emergency", 1)}


def build_test_cases():
    """検証（Tester）用のテストケース。"""
    tc = [{"desc": "Sim1_Normal", "kw": {}}]
    for d in (15.0, 30.0, 60.0):
        tc.append({"desc": f"Sim2_EgoDelay{int(d)}s", "kw": {"delay": d}})
    for coast in CFG.F_COAST_SPEEDS_TEST:
        for hw in (120.0, 90.0, 60.0):
            if coast == 50 and hw == 90.0:
                # 【2026-10-23 利用者の判断】先行の団子。以前の Sim3_v50_hw90_b30_c{30,120,180}（先行が50km/hで惰行・後続なし）を置き換えた
                # （ケースの番号16〜18は同じ）。先行は50km/hで惰行して40km/h前後で走り続け（自分の前も詰まっている）、白兎・蚕桑に
                # 30／45／60秒止まる。後続は定時（0秒）。出発間隔90秒＝先行が自分のダイヤより30秒遅れている（120秒では先行に追いつかず
                # 標準運転でも駅間で止まらない）。標準運転（v_std に沿う）だと d60 で駅間に約19秒止まる。早めに惰行して v_std より低い
                # 速度で走り、駅間停車を避けられるかを見る（停車30・45・60秒＝突発的な遅延0・15・30秒〔CFG.F_SUDDEN_DELAY_TEST〕）
                for d in (int(CFG.STD_DWELL) + int(dl) for dl in CFG.F_SUDDEN_DELAY_TEST):
                    tc.append({
                        "desc": f"Sim3_slow50to40_hw90_d{d}_bwd0",
                        "kw": {"f_train_csv": CFG.f_train_slow_csv(50, 40), "headway": hw, "backward_delay": 0.0,
                               "forward_dwell": {1: float(d), 2: float(d)}},
                    })
                continue
            # 【2026-10-29 利用者の判断】蚕桑の突発的な遅延 0・15・30秒（停車30・45・60秒。白兎は30秒）。
            # 以前は蚕桑30・120・180秒（遅延0・90・150秒）。ケースの数と番号は変わらない
            for dl in CFG.F_SUDDEN_DELAY_TEST:
                b, c = int(CFG.STD_DWELL), int(CFG.STD_DWELL) + int(dl)
                tc.append({
                    "desc": f"Sim3_v{coast}_hw{int(hw)}_b{b}_c{c}",
                    "kw": {"f_train_csv": CFG.f_train_csv(coast, b, c), "headway": hw},
                })
    # 指令交信。当該駅＝蚕桑（白兎に留まるのが正解）と白兎（羽前成田に留まるのが正解）の両方。
    for dtype in ("sick", "accident", "door", "emergency", "adjust"):
        for station in (2, 1):
            kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(65, dtype, station),
                  "headway": 120.0,
                  "dispatch": {"type": dtype, "station": station}}
            if station == 1:
                kw["start_dwell"] = True
            if dtype == "adjust" and getattr(CFG, "DISPATCH_HIDE_DURATION", False):
                # 【2026-11-15 v23】運転調整（短い）: 白兎の当該駅は車いすのお客様のご案内で先行が90秒、蚕桑の当該駅は荷物捜索で150秒止まる
                kw["dispatch"] = {"type": dtype, "station": station,
                                  "text": CFG.DISPATCH_TEXTS["adjust"][0 if station == 2 else 1]}
                kw["forward_dwell"] = {station: 90.0 if station == 2 else 150.0}
            tc.append({"desc": f"Sim4_{dtype}_st{station}", "kw": kw})
    # 後続列車。出発遅延 0／120／360 秒（あやめ公園発車時点の遅延としてのみ表現できる）。
    # 0秒は間隔の標準票の基準そのものなので「後続がいても乖離が出ない」ケースの確認になる。
    for bd in (0.0, 120.0, 360.0):
        tc.append({"desc": f"Sim5_Bwd{int(bd)}s",
                   "kw": {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0,
                          "backward_delay": bd}})
        # 先行が白兎に5分停車する（指令交信「車内急病人」・当該駅は白兎）＋後続あり。指令は先行が羽前成田を
        # 発車した時刻に届くので、自列車は羽前成田に留まるのが正解。後続も同じ指令を受け、自列車が羽前成田に
        # 留まるぶんだけ手前のあやめ公園で待つ（2026-10-13 利用者の判断。以前は指令なしの「予告なしの300秒停車」
        # 〔Sim5_Bwd*s_Blocked〕で、発車を決める時点では先行がまだ白兎に着いておらず、留まる判断を試せなかった）
        dtype, st = SIM5_DISPATCH[int(bd)]
        tc.append({"desc": f"Sim5_Bwd{int(bd)}s_{dtype}_st{st}",
                   "kw": {"f_train_csv": CFG.f_train_csv_for_dispatch(65, dtype, st), "headway": 120.0,
                          "backward_delay": bd, "start_dwell": st == 1,
                          "dispatch": {"type": dtype, "station": st}}})
    # 【2026-10-22（v11）利用者の判断】指令の時間（目安）と実際の停車がずれるケース。自列車は先行が運転を再開する（当該駅を発車する）まで
    # 駅で待つのが正解。long＝指令の時間より120秒長い・short＝120秒短い（学習のばらつき ±120秒の端）。今までの38ケースの後ろに足す
    for dtype, st, shift in (("sick", 2, 120.0), ("sick", 2, -120.0), ("door", 1, 120.0), ("emergency", 1, -120.0)):
        exp = CFG.DISPATCH_TYPES[dtype]["forward_dwell"]
        dur = exp + shift
        if getattr(CFG, "DISPATCH_HIDE_DURATION", False) and shift > 0:
            # 【2026-11-15 v23】長い方は v22 までの学習の範囲（指令の時間＋120秒）を超える長さにする（運転再開を観測するまで待てるか）
            dur = {"sick": 600.0, "door": 660.0}.get(dtype, dur)
        kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(65, dtype, st), "headway": 120.0,
              "dispatch": {"type": dtype, "station": st}, "forward_dwell": {st: dur}}
        if st == 1:
            kw["start_dwell"] = True
        tc.append({"desc": f"Sim6_{dtype}_st{st}_{'long' if shift > 0 else 'short'}", "kw": kw})
    return tc


# 【2026-11-20】ext5 の指令のテストの先行の当該駅での停車と、運転調整の本文（当該駅 → (本文の番号, 停車[秒])）。
# 白兎・蚕桑は今の42ケースと同じ（蚕桑は車いすのお客様のご案内90秒・白兎は荷物捜索150秒）、鮎貝は運転調整120秒・四季の郷は車いす90秒
EXT5_ADJUST = {1: (1, 150.0), 2: (0, 90.0), 3: (2, 120.0), 4: (0, 90.0)}
# 後続ありで先行が長く停車するケースの指令（今の SIM5_DISPATCH に、新しい駅の3ケースを足す）
EXT5_SIM5_DISPATCH_NEW = {0: ("sick", 3), 120: ("door", 4), 360: ("emergency", 3)}


def _ext5_dispatch_kw(dtype, station, extra=None):
    """ext5 の指令交信のテストの reset 引数。ext5 の走行表は全駅30秒なので、先行の当該駅での停車は forward_dwell で必ず渡す
    （人身事故・急病人・ドア点検・非常停止ボタンは指令の時間〔今の42ケースの走行表と同じ値〕、運転調整は EXT5_ADJUST）。"""
    kw = {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": float(CFG.STD_DEPARTURE_INTERVAL),
          "dispatch": {"type": dtype, "station": station}}
    if dtype == "adjust":
        ti, dur = EXT5_ADJUST[station]
        kw["dispatch"]["text"] = CFG.DISPATCH_TEXTS["adjust"][ti]
        kw["forward_dwell"] = {station: dur + dispatch_dwell_shift(station)}
    else:
        kw["forward_dwell"] = {station: float(CFG.DISPATCH_TYPES[dtype]["forward_dwell"]) + dispatch_dwell_shift(station)}
    if station == 1:
        kw["start_dwell"] = True              # 当該駅が白兎なら羽前成田に留まる判断が要る（今の42ケースと同じ）
    kw.update(extra or {})
    return kw


def build_test_cases_ext5():
    """5駅（YMULTI_ROUTE=ext5・羽前成田→白兎→蚕桑→鮎貝→四季の郷）の検証用テストケース（2026-11-20・利用者の判断・設計図 §17.5）。

    今の2区間の42ケースと同じ種類を羽前成田→四季の郷で走らせ（番号0〜41は同じ種類・同じ順。走行表は全駅30秒で、停車は forward_dwell で変える）、
    突発的な遅延・指令交信・指令の時間のずれを新しい駅（鮎貝・四季の郷）でも試す（42〜74）。合わせて75ケース。
      0      Sim1_Normal
      1〜3   自列車の出発遅延 15・30・60秒
      4〜21  先行（惰行65・50km/h × 出発間隔120・90・60秒）× 蚕桑の突発的な遅延 0・15・30秒。惰行50・90秒は先行の団子（全駅に同じ停車）
      22〜31 指令交信5種類 × 当該駅 蚕桑・白兎
      32〜37 後続 0・120・360秒 ×（先行あり・指令あり）
      38〜41 指令の時間のずれ（急病人 蚕桑 長い／短い・ドア点検 白兎 長い・非常停止ボタン 白兎 短い）
      42〜57 鮎貝・四季の郷の突発的な遅延 15・30秒 × 先行（惰行65・50km/h × 出発間隔120・90秒）
      58〜67 指令交信5種類 × 当該駅 鮎貝・四季の郷
      68〜70 後続 0・120・360秒 × 指令（鮎貝の急病人・四季の郷のドア点検・鮎貝の非常停止ボタン）
      71〜74 指令の時間のずれ（急病人 鮎貝 長い／短い・ドア点検 四季の郷 長い・非常停止ボタン 四季の郷 短い）
    """
    f = CFG.f_train_csv
    st_all = fwd_stations()                                   # [1, 2, 3, 4]
    # 【2026-11-20 東西線】出発間隔は運転間隔から（5駅は 120・90・60秒で今までと同じ。東西線8時台は 140・110・80秒）、
    # 先行の停車は駅ごとの標準停車＋突発的な遅延（5駅はどの駅も30秒）。東西線も同じ75ケース（当該駅 1＝木場・2＝門前仲町・3＝茅場町・4＝日本橋）
    H0 = float(CFG.STD_DEPARTURE_INTERVAL)
    sd = CFG.std_dwell
    tc = [{"desc": "Sim1_Normal", "kw": {}}]
    for d in (15.0, 30.0, 60.0):
        tc.append({"desc": f"Sim2_EgoDelay{int(d)}s", "kw": {"delay": d}})
    for coast in CFG.F_COAST_SPEEDS_TEST:
        for hw in (H0, H0 - 30.0, H0 - 60.0):
            if coast == 50 and hw == H0 - 30.0:
                for dl in CFG.F_SUDDEN_DELAY_TEST:
                    d = int(sd(1)) + int(dl)            # 名前の停車は最初の駅の値（5駅は30＋遅延で今までと同じ）
                    tc.append({"desc": f"Sim3_slow50to40_hw{int(hw)}_d{d}_bwd0",
                               "kw": {"f_train_csv": CFG.f_train_slow_csv(50, 40), "headway": hw, "backward_delay": 0.0,
                                      "forward_dwell": {k: float(sd(k) + int(dl)) for k in st_all}}})
                continue
            for dl in CFG.F_SUDDEN_DELAY_TEST:
                b, c = int(sd(1)), int(sd(2)) + int(dl)          # 名前は実際の停車（5駅は 30・30＋遅延で今までと同じ）
                tc.append({"desc": f"Sim3_v{coast}_hw{int(hw)}_b{b}_c{c}",
                           "kw": {"f_train_csv": f(coast, 30, 30), "headway": hw, "forward_dwell": {2: float(sd(2) + int(dl))}}})
    for dtype in ("sick", "accident", "door", "emergency", "adjust"):
        for station in (2, 1):
            tc.append({"desc": f"Sim4_{dtype}_st{station}", "kw": _ext5_dispatch_kw(dtype, station)})
    for bd in (0.0, 120.0, 360.0):
        tc.append({"desc": f"Sim5_Bwd{int(bd)}s",
                   "kw": {"f_train_csv": f(65, 30, 30), "headway": H0, "backward_delay": bd}})
        dtype, st = SIM5_DISPATCH[int(bd)]
        tc.append({"desc": f"Sim5_Bwd{int(bd)}s_{dtype}_st{st}", "kw": _ext5_dispatch_kw(dtype, st, {"backward_delay": bd})})

    def _shift_cases(items):
        for dtype, st, shift in items:
            exp = CFG.DISPATCH_TYPES[dtype]["forward_dwell"]
            dur = {"sick": 600.0, "door": 660.0}.get(dtype, exp + shift) if shift > 0 else exp + shift    # 今の42ケースと同じ（v23）
            kw = _ext5_dispatch_kw(dtype, st)
            kw["forward_dwell"] = {st: dur + dispatch_dwell_shift(st)}
            tc.append({"desc": f"Sim6_{dtype}_st{st}_{'long' if shift > 0 else 'short'}", "kw": kw})
    _shift_cases((("sick", 2, 120.0), ("sick", 2, -120.0), ("door", 1, 120.0), ("emergency", 1, -120.0)))
    # ---- ここから新しい駅（鮎貝＝3・四季の郷＝4）----
    for st in (3, 4):
        for coast in CFG.F_COAST_SPEEDS_TEST:
            for hw in (H0, H0 - 30.0):
                for dl in (15, 30):
                    d = int(sd(st)) + dl                  # 名前は実際の停車（5駅は 30＋遅延で今までと同じ）
                    tc.append({"desc": f"Sim3_v{coast}_hw{int(hw)}_st{st}_d{d}",
                               "kw": {"f_train_csv": f(coast, 30, 30), "headway": hw, "forward_dwell": {st: float(sd(st) + dl)}}})
    for dtype in ("sick", "accident", "door", "emergency", "adjust"):
        for station in (3, 4):
            tc.append({"desc": f"Sim4_{dtype}_st{station}", "kw": _ext5_dispatch_kw(dtype, station)})
    for bd in (0.0, 120.0, 360.0):
        dtype, st = EXT5_SIM5_DISPATCH_NEW[int(bd)]
        tc.append({"desc": f"Sim5_Bwd{int(bd)}s_{dtype}_st{st}", "kw": _ext5_dispatch_kw(dtype, st, {"backward_delay": bd})})
    _shift_cases((("sick", 3, 120.0), ("sick", 3, -120.0), ("door", 4, 120.0), ("emergency", 4, -120.0)))
    return tc


# 【2026-11-20】今の2区間（base）は今までの42ケース、ext5 は75ケース
TEST_CASES = build_test_cases() if CFG.ROUTE == "base" else build_test_cases_ext5()


def to_nstep(raw, n_dwell):
    """停車中の遷移だけ n ステップリターンに畳んで、学習用の遷移列を返す。

    【なぜ停車中だけか】停車中は1秒刻みで最大420ステップ続くうえ、1ステップTDだと
    Q(待機) がどんな値でも TD誤差が `−0.34 + (γ−1)·Q ≈ −0.4` と小さいままになり、
    **待ち続ける連鎖が自己無撞着**になって値が下がらない
    （実測: 停車が延びるほど Q が 14.2 → 21.9 と増加。真値は −100 前後）。
    n ステップにすると「待つと −1.7」が一度に効く。

    走行中は駅手前で 0.1秒刻みになりステップ幅が一定でないため n=1 のままにする。
    割引は各ステップの gamma の**積**を使うので、窓が発車をまたいでも実時間として正しい。
    中間ステップの行動は挙動方策のものなので、補正なしの n ステップリターン
    （Ape-X と同じ割り切り）。

    入力の各要素は9要素
    `(state, action, reward, next_state, done, next_forbidden, gamma, priority, is_dwelling)`、
    戻り値は末尾の is_dwelling を落とした8要素。
    """
    n_dwell = max(1, int(n_dwell))
    if n_dwell == 1:
        return [t[:8] for t in raw]
    out = []
    L = len(raw)
    for i, tr in enumerate(raw):
        st, ac, _r, _ns, _dn, _nf, _g, corr, is_dwell = tr
        n = n_dwell if is_dwell else 1
        R, G = 0.0, 1.0
        last = tr
        for k in range(n):
            j = i + k
            if j >= L:
                break
            r2, d2, g2 = raw[j][2], raw[j][4], raw[j][6]
            R += G * r2
            G *= g2
            last = raw[j]
            if d2:
                break
        out.append((st, ac, R, last[3], last[4], last[5], G, corr))
    return out


# =============================================================================
# Actor
# =============================================================================
@ray.remote
class Actor:
    def __init__(self, pid, epsilon, gamma, time_step, reward_mode, double_dqn, seed,
                 dwell_nstep=DWELL_NSTEP, dwell_priority=DWELL_PRIORITY, stop_mode="precise"):
        tf.config.set_visible_devices([], "GPU")
        self.pid = pid
        self.time_step = time_step
        self.epsilon = epsilon
        self.__gamma = gamma
        self.double_dqn = double_dqn
        self.dwell_nstep = int(dwell_nstep)
        self.dwell_priority = float(dwell_priority)
        self.rng = random.Random(seed)
        self.env = EnvironmentYMulti(time_step, reward_mode=reward_mode, stop_mode=stop_mode)
        self.station_ramp = (stop_mode == "precise")   # ざっくり停止では駅手前の優先度を上乗せしない（2026-10-16）
        self.q_network = QNetwork(NUM_STATES)
        self.buffer = []
        state = self.env.reset()
        self.q_network(np.atleast_2d(state))

        @tf.function(input_signature=[tf.TensorSpec(shape=[None, NUM_STATES], dtype=tf.float32)])
        def predict_q_batch(x):
            return self.q_network(x, training=False)
        self.predict_q_batch = predict_q_batch
        self.episode_rewards = 0.0

    @property
    def gamma(self):
        """実時間あたりの割引を揃える（駅手前0.1秒・停車中1.0秒でステップ幅が変わるため）。"""
        return self.__gamma ** (self.env.time_step / self.time_step)

    def rollout(self, current_weights):
        for var, w in zip(self.q_network.variables, current_weights):
            var.assign(w)

        state = self.env.reset(**sample_scenario(self.rng))
        self.episode_rewards = 0.0
        done = False
        steps = 0
        while not done and steps < 12000:
            st = tf.convert_to_tensor(np.array(state)[np.newaxis, ...], dtype=tf.float32)
            qs = self.predict_q_batch(st).numpy()[0]
            del st
            forbidden = self.env.forbidden_action
            if self.rng.random() < self.epsilon:
                valid = [i for i, f in enumerate(forbidden) if not f]
                action = self.rng.choice(valid)
            else:
                masked = qs.copy()
                masked[forbidden] = -np.inf
                action = int(np.argmax(masked))

            # 駅の直前ほど優先度を上げる（既存 apex2 と同じ考え方）
            priority_correction = ((0.1 - (min(max(self.env.station_remaining_distance, 0.0), 0.1) + 0.001)) * 500 + 1
                                   if self.station_ramp else 0.5)
            was_dwelling = self.env.is_dwelling
            if was_dwelling:
                # 【対策A】停車中は「次駅まで1.4km」なので距離ベースの補正が最低値(0.5)に
                # 張り付き、駅接近(最大50.5)の遷移に埋もれていた。ただし一律に上げると
                # 長時間停車で逆に巡航を締め出すので、判断の窓（標準停車+60秒）だけを厚くする。
                priority_correction = (self.dwell_priority
                                       if self.env.dwell_elapsed <= DWELL_DECISION_WINDOW
                                       else DWELL_TAIL_PRIORITY)
            gamma = self.gamma
            next_state, reward, done = self.env.step(action)
            next_forbidden = self.env.forbidden_action
            self.episode_rewards += reward
            executed = self.env.executed_action
            if executed is not None:
                action = int(executed)
            if was_dwelling and not self.env.is_dwelling:
                priority_correction = DWELL_DEPART_PRIORITY   # 発車＝判断の境界そのもの
            self.buffer.append((state, action, reward, next_state, done,
                                next_forbidden, gamma, priority_correction, was_dwelling))
            state = next_state
            steps += 1

        # 【対策B】停車中だけ n ステップリターンに畳む（後述 _to_nstep）
        self.buffer = self._to_nstep(self.buffer)
        td_errors = self._td_errors()
        transitions = self.buffer
        self.buffer = []
        info = {"pid": self.pid, "steps": steps, "reward": self.episode_rewards,
                "goal": self.env.goal_reached, "failed": self.env.failed,
                "reason": self.env.fail_reason}
        try:
            gc.collect()
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        return td_errors, transitions, self.pid, info

    def _to_nstep(self, raw):
        """停車中の遷移だけ n ステップリターンに畳む（実体は module 直下の to_nstep）。"""
        return to_nstep(raw, self.dwell_nstep)

    def _td_errors(self):
        states = np.vstack([t[0] for t in self.buffer])
        actions = np.array([t[1] for t in self.buffer])
        rewards = np.vstack([t[2] for t in self.buffer])
        next_states = np.vstack([t[3] for t in self.buffer])
        dones = np.vstack([t[4] for t in self.buffer])
        next_forbidden = np.vstack([t[5] for t in self.buffer])
        gammas = np.vstack([t[6] for t in self.buffer])

        chunk = 512
        nq, cq = [], []
        for i in range(0, len(states), chunk):
            nq.append(self.predict_q_batch(
                tf.convert_to_tensor(next_states[i:i + chunk], dtype=tf.float32)).numpy())
            cq.append(self.predict_q_batch(
                tf.convert_to_tensor(states[i:i + chunk], dtype=tf.float32)).numpy())
        next_q = np.concatenate(nq, axis=0)
        q = np.concatenate(cq, axis=0)

        next_q_masked = next_q + (next_forbidden * -1.0 * (10 ** 12))
        next_actions = np.argmax(next_q_masked, axis=1)
        onehot = np.eye(NUM_ACTIONS)[next_actions]
        next_maxQ = np.sum(next_q_masked * onehot, axis=1, keepdims=True)
        TQ = rewards + gammas * (1 - dones) * next_maxQ
        Q = np.sum(q * np.eye(NUM_ACTIONS)[actions], axis=1, keepdims=True)
        return (TQ - Q).flatten()

    def get_memory(self):
        rss = (psutil.Process(os.getpid()).memory_info().rss / 1024 ** 3) if psutil else None
        return {"pid": self.pid, "memory_gb": rss, "buffer_len": len(self.buffer)}


# =============================================================================
# Replay（既存 apex2.py と同一の優先度付き経験再生）
# =============================================================================
class Replay:
    def __init__(self, buffer_size):
        self.buffer_size = buffer_size
        self.priorities = SumTree(capacity=buffer_size)
        self.buffer = [None] * buffer_size
        self.alpha = 0.6
        self.count = 0
        self.is_full = False

    def add(self, td_errors, transitions):
        priorities = (np.abs(td_errors) + 0.001) ** self.alpha
        for p, tr in zip(priorities, transitions):
            self.priorities[self.count] = p * tr[7]     # 8番目＝優先度補正（分割版は後ろに要素が続く）
            self.buffer[self.count] = tr
            self.count += 1
            if self.count == self.buffer_size:
                self.count = 0
                self.is_full = True

    def update_priority(self, indices, td_errors, corrections):
        for idx, td, c in zip(indices, td_errors, corrections):
            self.priorities[idx] = (abs(td) + 0.001) ** self.alpha * c

    def sample_minibatch(self, batch_size, beta):
        idxs = [self.priorities.sample() for _ in range(batch_size)]
        size = len(self.buffer) if self.is_full else self.count
        weights = []
        for i in idxs:
            prob = self.priorities[i] / self.priorities.sum()
            weights.append((prob * size) ** (-beta))
        weights = np.array(weights) / max(weights)
        return idxs, weights, [self.buffer[i] for i in idxs]


# =============================================================================
# Learner
# =============================================================================
@ray.remote(num_gpus=1)
class Learner:
    def __init__(self, time_step, double_dqn):
        devs = tf.config.list_physical_devices("GPU")
        if devs:
            tf.config.set_visible_devices(devs[0], "GPU")
        else:
            print("[Learner] GPUが見つかりません。CPUで実行します。")
        self.time_step = time_step
        self.double_dqn = double_dqn
        self.q_network = QNetwork(NUM_STATES)
        self.target_q_network = QNetwork(NUM_STATES)
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)

    def define_network(self):
        env = EnvironmentYMulti(self.time_step, load_reward_predictor=False, reward_mode="rule")
        state = env.reset()
        self.q_network(np.atleast_2d(state))
        self.target_q_network(np.atleast_2d(state))
        self.target_q_network.set_weights(self.q_network.get_weights())
        return self.q_network.get_weights()

    def set_weights(self, weights):
        self.q_network.set_weights(weights)
        self.target_q_network.set_weights(weights)
        return True

    def update_network(self, minibatchs):
        indices_all, td_all, corr_all = [], [], []
        for (indices, weights, transitions) in minibatchs:
            states, actions, rewards, next_states, dones, next_forbidden, gammas, corr = zip(*transitions)
            states = np.vstack(states)
            actions = np.array(actions)
            rewards = np.vstack(rewards)
            next_states = np.vstack(next_states)
            dones = np.vstack(dones)
            next_forbidden = np.vstack(next_forbidden)
            gammas = np.vstack(gammas)
            corr = np.vstack(corr)

            mask = next_forbidden * -1.0 * (10 ** 12)
            next_q_target = self.target_q_network(next_states) + mask
            if self.double_dqn:
                # Double DQN: 行動選択はオンラインネット、評価はターゲットネット。
                # 複数駅間はエピソードが長く、vanilla max だと過大評価が蓄積しやすい。
                next_q_online = self.q_network(next_states) + mask
                next_actions = tf.cast(tf.argmax(next_q_online, axis=1), tf.int32)
            else:
                next_actions = tf.cast(tf.argmax(next_q_target, axis=1), tf.int32)
            onehot = tf.one_hot(next_actions, NUM_ACTIONS)
            next_maxQ = tf.reduce_sum(next_q_target * onehot, axis=1, keepdims=True)
            TQ = rewards + gammas * (1 - dones) * next_maxQ

            w = tf.convert_to_tensor(np.asarray(weights, dtype=np.float32).reshape(-1, 1))
            with tf.GradientTape() as tape:
                qvalues = self.q_network(states)
                Q = tf.reduce_sum(qvalues * tf.one_hot(actions, NUM_ACTIONS), axis=1, keepdims=True)
                td_delta = TQ - Q
                loss = tf.reduce_mean(w * tf.square(td_delta))
            grads = tape.gradient(loss, self.q_network.trainable_variables)
            grads, _ = tf.clip_by_global_norm(grads, 10.0)
            self.optimizer.apply_gradients(zip(grads, self.q_network.trainable_variables))

            indices_all += list(indices)
            td_all += td_delta.numpy().flatten().tolist()
            corr_all += corr.flatten().tolist()

        weights_out = self.q_network.get_weights()
        self.target_q_network.set_weights(weights_out)
        try:
            gc.collect()
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        return weights_out, indices_all, td_all, corr_all


def run_test_cases(env, policy, dir_name, file_name):
    """全テストケースを走らせ、CSV・meta・運転曲線・ダイヤ・サマリを書き出す。

    `policy(state, env)` は `(環境に渡す行動, CSVに書くQ値3列の文字列リスト)` を返す。
    Q網が1つの `apex_ymulti.Tester` と、走行用・停車用の2つに分けた `apex_ymulti_split` の
    Tester が同じ出力書式を共有するために切り出した（2026-10-05）。
    """
    summary = []
    total_reward = 0.0

    for ci, tc in enumerate(TEST_CASES):
        state = env.reset(**tc["kw"])
        tracker = HM.Tracker(env, tc["kw"])     # 白兎・蚕桑の到着・発車の時刻（列車間隔の計測）
        # 【2026-11-11】先行列車の到着・発車・停車延長の観測の時刻（運転曲線に描く）。求められなくてもテストは続ける
        try:
            fwd_ev = rcp.forward_events(env)
        except Exception as ex:          # noqa: BLE001
            print(f"[Tester] 先行列車の事象を求められませんでした（ケース{ci}）: {ex}")
            fwd_ev = []
        t_start, x_start, v_start = env.t, env.position, env.speed
        positions, speeds, modes, times, delays = [], [], [], [], []
        f_positions, f_times = [], []
        b_positions, b_times = [], []
        hdev = []                    # 走行中の車間の乖離（後続がいる場合）
        rows = []
        ep_reward = 0.0
        done = False
        steps = 0
        while not done and steps < 12000:
            action, qcols = policy(state, env)
            state, reward, done = env.step(action)
            ep_reward += reward
            tracker.record(env)
            raw = env.last_raw_state
            positions.append(env.position)
            speeds.append(env.speed)
            modes.append(env.current_mode)
            times.append(env.t)
            delays.append(env.total_delay)   # 描画用（色は実際の遅延で塗る）
            if env.fowerd_train is not None:
                f_positions.append(env.fowerd_train.position)
                f_times.append(env.t)
            if env.backward_train is not None:
                b_positions.append(env.backward_train.position)
                b_times.append(env.t)
                if not env.is_dwelling:
                    hdev.append(float(raw.get("headway_deviation") or 0.0))
            rows.append([raw.get(c, "") for c in rf.RAW_COLS]
                        + list(qcols)
                        + [f"{reward:.5f}", f"{env.last_llm_reward:.5f}"]
                        + [f"{v:.6f}" for v in state])
            steps += 1

        total_reward += ep_reward
        # 白兎の停車（2026-10-13 修正。以前は記録の1件目を読んでおり、羽前成田の停車から始めるケースでは
        # 羽前成田の停車時間と停止位置誤差0.00を「白兎」として書いていた）
        dwell = next((d for d in env.dwell_log if d.get("station") == env.stations[1]["name"]), {})
        info = {
            "case": ci, "desc": tc["desc"], "reward": ep_reward, "steps": steps,
            "goal": bool(env.goal_reached), "failed": bool(env.failed),
            "suspended": bool(getattr(env, "suspended", False)),
            "reason": env.fail_reason, "arrival_t": env.t,
            "schedule_t": CFG.total_scheduled_time(),
            "delay_s": env.t - CFG.total_scheduled_time(),
            "stop_error_m": (env.position - env.stations[-1]["position"]) * 1000.0,
            "dwell_s": dwell.get("dwell"),
            "dwell_forced": dwell.get("forced"),
            "mid_stop_error_m": dwell.get("stop_error_m"),
            # 【2026-10-20 v8】白兎の発車とダイヤの発車時刻（標準運転時分＋標準停車時間）の差[秒]。負なら早発
            "mid_dep_vs_sched_s": (dwell["arrive_t"] + dwell["dwell"] - CFG.scheduled_departure_times()[1]
                                   if dwell.get("dwell") is not None and dwell.get("arrive_t") is not None else None),
            # 【2026-10-16】停止のモード（precise／rough）。記録したノッチで再生する道具が同じ刻みで環境を作り直すのに使う
            "stop_mode": getattr(env, "stop_mode", "precise"),
        }
        if env.n_sections > 2:
            # 【2026-11-20】ext5: 中間駅すべての停車（白兎の分は上の dwell_s・mid_dep_vs_sched_s と同じ）。dep_vs_sched_s は負なら早発
            sdep = CFG.scheduled_departure_times()
            mids = []
            for k in range(1, env.n_sections):
                dl = next((x for x in env.dwell_log if x.get("station") == env.stations[k]["name"]), {})
                dep_vs = (dl["arrive_t"] + dl["dwell"] - sdep[k]
                          if dl.get("dwell") is not None and dl.get("arrive_t") is not None else None)
                mids.append({"station": env.stations[k]["name"], "dwell_s": dl.get("dwell"), "forced": dl.get("forced"),
                             "stop_error_m": dl.get("stop_error_m"), "dep_vs_sched_s": dep_vs})
            info["mid_dwells"] = mids
        if env.backward_train is not None:
            # 間隔調整の結果を見る指標（2026-10-05追加）
            b = env.backward_train
            info.update({
                "backward_delay_in_s": env.backward_delay,
                "backward_min_gap_m": (None if b.min_gap_m == float("inf")
                                       else round(b.min_gap_m, 1)),
                # 自列車が後続を駅間で止めた回数（駅に留まりすぎると増える）
                "backward_mid_stops": int(b.mid_section_stops),
                # 走行中の車間の乖離（標準票からの秒数）。0に近いほど等間隔
                "headway_dev_mean_abs_s": (round(float(np.mean(np.abs(hdev))), 1)
                                           if hdev else None),
                "headway_dev_end_s": round(hdev[-1], 1) if hdev else None,
            })
        summary.append(info)
        # 自列車が蚕桑に着いたあとも先行・後続を動かし、白兎・蚕桑の到着間隔と出発間隔を測る（2026-10-13）
        tracker.continue_after_arrival(env)
        if env.fowerd_train is not None or env.backward_train is not None:
            info["intervals"] = tracker.intervals()

        # --- CSV ---
        header = list(rf.RAW_COLS) + [f"q_{a.name}" for a in Actions] \
            + ["step_reward", "llm_reward"] + [f"obs_{i}" for i in range(getattr(env, "num_states", NUM_STATES))]  # 2026-10-23: 観測の次元は環境から
        with open(os.path.join(dir_name, f"{file_name}_{ci}.csv"), "w", newline="",
                  encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        # グラフ下部に書くテストケースの説明（2026-10-29 利用者の依頼。例: 「test17：白兎駅・蚕桑駅突発的遅延15秒（先行団子・…）」）
        caption = rcp.case_caption(ci, tc["desc"], tc["kw"])
        try:
            ev_on_curve = rcp.place_events(fwd_ev, [t_start] + times, [x_start] + positions, [v_start] + speeds)
        except Exception as ex:          # noqa: BLE001
            print(f"[Tester] 先行列車の事象を曲線に置けませんでした（ケース{ci}）: {ex}")
            ev_on_curve = []
        with open(os.path.join(dir_name, f"{file_name}_{ci}_meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump({**info, "caption": caption, "kw": {k: v for k, v in tc["kw"].items()},
                       "forward_events": fwd_ev},   # 先行列車の到着・発車・停車延長の観測の時刻（環境の時計。2026-11-11）
                      f, ensure_ascii=False, indent=2)

        # --- PNG ---
        station_positions = [s["position"] for s in env.stations]
        limit_sections = env.train.track.get_front_sections(
            station_positions[0], station_positions[-1])
        secs = []
        pos = station_positions[0]
        for s in limit_sections:
            secs.append({"start": pos, "distance": s["distance"], "speed_limit": s["speed_limit"]})
            pos += s["distance"]
        # 白兎に着かなかった（駅間停車・追突で終わった）ときは停車時間が無い（以前は「停車 Nones」と出ていた）
        dwell_txt = "—" if info["dwell_s"] is None else f"{info['dwell_s']:.0f}s"
        title = (f"{tc['desc']} / 報酬 {ep_reward:+.1f} / 到着 {env.t:.0f}s"
                 f"（標準 {CFG.total_scheduled_time():.0f}s）/ 停車 {dwell_txt}"
                 f" / 停止誤差 {info['stop_error_m']:+.2f}m")
        rcp.plot_run_curve(os.path.join(dir_name, f"{file_name}_{ci}.png"),
                           positions, speeds,
                           modes,  # 色は実際に適用されたモード（2026-10-13 利用者の判断。以前は遅延10秒以上を緑に塗り替えていた）
                           station_positions, secs, title, caption=caption,
                           fwd_events=ev_on_curve)   # 先行列車の到着・発車・停車延長の観測（2026-11-11 利用者の依頼）
        if env.fowerd_train is not None or env.backward_train is not None:
            # 蚕桑に着いたあとの先行・後続の続きと、駅の到着・発車の印、間隔の一覧を加えたダイヤグラム
            HM.plot_diagram_ext(os.path.join(dir_name, f"{file_name}_{ci}_diagram.png"), tracker, title,
                                caption=caption)
        else:
            rcp.plot_diagram(os.path.join(dir_name, f"{file_name}_{ci}_diagram.png"),
                             times, positions, station_positions, title,
                             f_times or None, f_positions or None,
                             b_times or None, b_positions or None, caption=caption)

    with open(os.path.join(dir_name, f"{file_name}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    # 運転見合わせ（人身事故）は失敗ではないので到達扱いに含める
    n_goal = sum(1 for s in summary if s["goal"] or s["suspended"])
    return total_reward, file_name, n_goal, summary[0]["reward"]


# =============================================================================
# Tester
# =============================================================================
@ray.remote
class Tester:
    def __init__(self, time_step, reward_mode, stop_mode="precise"):
        tf.config.set_visible_devices([], "GPU")
        self.time_step = time_step
        self.env = EnvironmentYMulti(time_step, reward_mode=reward_mode, stop_mode=stop_mode)
        self.q_network = QNetwork(NUM_STATES)
        state = self.env.reset()
        self.q_network(np.atleast_2d(state))

    def test_play(self, current_weights, dir_name, file_name):
        self.q_network.set_weights(current_weights)
        self.q_network.save_weights(os.path.join(dir_name, file_name + ".weights.h5"))

        def policy(state, env):
            qs = np.array(self.q_network(np.atleast_2d(state)))[0]
            masked = qs.copy()
            masked[env.forbidden_action] = -np.inf
            return int(np.argmax(masked)), [f"{q:.5f}" for q in qs]
        return run_test_cases(self.env, policy, dir_name, file_name)


# =============================================================================
# main
# =============================================================================
def main(num_actors=6, gamma=0.9975, time_step=1.0, reward_mode="auto",
         double_dqn=True, test_interval=100,
         dwell_nstep=DWELL_NSTEP, dwell_priority=DWELL_PRIORITY, stop_mode="precise"):
    now = datetime.datetime.now()
    base = os.path.abspath(os.path.dirname(__file__))
    dir_name = os.path.join(base, CFG.DATA_DIR, now.strftime("%Y%m%d%H%M%S"))
    os.makedirs(dir_name, exist_ok=True)
    with open(os.path.join(dir_name, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({"num_actors": num_actors, "gamma": gamma, "time_step": time_step,
                   "reward_mode": reward_mode, "double_dqn": double_dqn, "stop_mode": stop_mode,
                   "num_states": NUM_STATES, "stations": CFG.STATION_INDICES,
                   "running_times": CFG.RUNNING_TIMES, "dwell_min": CFG.DWELL_MIN,
                   "dwell_max": CFG.DWELL_MAX, "dwell_nstep": dwell_nstep,
                   "dwell_priority": dwell_priority,
                   "dwell_tail_priority": DWELL_TAIL_PRIORITY,
                   "dwell_depart_priority": DWELL_DEPART_PRIORITY,
                   "dwell_decision_window": DWELL_DECISION_WINDOW,
                   # 【2026-10-29】先行の突発的な遅延（駅で標準停車30秒に足す秒）と先行の団子の停車
                   "sudden_delay_train_s": list(CFG.F_SUDDEN_DELAY_TRAIN), "sudden_delay_test_s": list(CFG.F_SUDDEN_DELAY_TEST),
                   "slow_dwell_train_s": list(CFG.F_SLOW_DWELL_TRAIN),
                   "test_cases": [t["desc"] for t in TEST_CASES]},
                  f, ensure_ascii=False, indent=2)
    print(f"[apex_ymulti] 出力先: {dir_name}")
    print(f"  停車判断: nステップ={dwell_nstep} / 優先度補正={dwell_priority:.1f}"
          f"（経過{DWELL_DECISION_WINDOW:.0f}秒超の待ち続けは{DWELL_TAIL_PRIORITY:.1f}"
          f" / 発車の遷移は{DWELL_DEPART_PRIORITY:.0f}）")
    print(f"  観測 {NUM_STATES} 次元 / 行動 {NUM_ACTIONS} / Double DQN={double_dqn} / "
          f"報酬={reward_mode} / テストケース {len(TEST_CASES)} 件")

    ray.init()
    epsilons = np.linspace(0.001, 0.4, num_actors, dtype=np.float32)
    beta = 0.4
    actors = [Actor.remote(pid=i, epsilon=float(epsilons[i]), gamma=gamma, time_step=time_step,
                           reward_mode=reward_mode, double_dqn=double_dqn, seed=1000 + i,
                           dwell_nstep=dwell_nstep, dwell_priority=dwell_priority, stop_mode=stop_mode)
              for i in range(num_actors)]
    replay = Replay(buffer_size=2 ** 19)
    learner = Learner.remote(time_step=time_step, double_dqn=double_dqn)
    ref = learner.define_network.remote()
    current_weights = ray.get(ref)
    free_ray_refs(ref)
    current_weights = ray.put(current_weights)
    old_weight_refs = deque()
    tester = Tester.remote(time_step, reward_mode, stop_mode)

    wip_actors = [a.rollout.remote(current_weights) for a in actors]
    ep_stats = deque(maxlen=200)
    for _ in range(30):
        finished, wip_actors = ray.wait(wip_actors, num_returns=1)
        td, trans, pid, info = ray.get(finished[0])
        replay.add(td, trans)
        ep_stats.append(info)
        free_ray_refs(finished[0])
        wip_actors.append(actors[pid].rollout.remote(current_weights))

    minibatchs = [replay.sample_minibatch(512, beta) for _ in range(64)]
    minibatchs_ref = ray.put(minibatchs)
    wip_learner = learner.update_network.remote(minibatchs_ref)
    wip_tester = tester.test_play.remote(current_weights, dir_name, "0")

    update_cycles = 1
    t = time.time()
    try:
        while True:
            while True:
                finished, wip_actors = ray.wait(wip_actors, num_returns=1, timeout=0)
                if not finished:
                    break
                td, trans, pid, info = ray.get(finished[0])
                replay.add(td, trans)
                ep_stats.append(info)
                free_ray_refs(finished[0])
                wip_actors.append(actors[pid].rollout.remote(current_weights))

            finished_learner, _ = ray.wait([wip_learner], timeout=0)
            if not finished_learner:
                continue

            new_weights, indices, td_errors, corr = ray.get(finished_learner[0])
            free_ray_refs(finished_learner[0], minibatchs_ref)
            old_weight_refs.append(current_weights)
            current_weights = ray.put(new_weights)
            while len(old_weight_refs) > max(100, num_actors * 4):
                free_ray_refs(old_weight_refs.popleft())
            replay.update_priority(indices, td_errors, corr)
            minibatchs = [replay.sample_minibatch(512, beta) for _ in range(64)]
            minibatchs_ref = ray.put(minibatchs)
            wip_learner = learner.update_network.remote(minibatchs_ref)
            beta = min(beta + 0.6 / 20000.0, 1.0)
            update_cycles += 1

            size = replay.buffer_size if replay.is_full else replay.count
            if ep_stats:
                steps = np.mean([e["steps"] for e in ep_stats])
                goal = np.mean([1.0 if e["goal"] else 0.0 for e in ep_stats])
                rew = np.mean([e["reward"] for e in ep_stats])
            else:
                steps = goal = rew = 0.0
            print(f"learner {time.time()-t:.2f}s cycle={update_cycles} beta={beta:.5f} "
                  f"buffer={size}/{replay.buffer_size} | 直近エピソード: "
                  f"平均{steps:.0f}歩 到達率{goal*100:.0f}% 平均報酬{rew:+.1f}")
            t = time.time()

            if update_cycles % test_interval == 0:
                gc.collect()
                if psutil is not None:
                    mem = psutil.virtual_memory()
                    print(f"==== [Memory] {mem.percent}% "
                          f"({(mem.total-mem.available)/1024**3:.2f}/{mem.total/1024**3:.2f} GB) ====")
                score, fname, n_goal, tc0 = ray.get(wip_tester)
                free_ray_refs(wip_tester)
                print(f"[Tester] cycle={fname} 合計報酬={score:+.1f} "
                      f"到達 {n_goal}/{len(TEST_CASES)} ケース / 通常運転={tc0:+.1f}")
                with open(os.path.join(dir_name, "history.csv"), "a", newline="") as f:
                    csv.writer(f).writerow((fname, score, n_goal, tc0, steps, goal, rew))
                wip_tester = tester.test_play.remote(current_weights, dir_name, str(update_cycles))
                sys.stdout.flush()

            # 1000サイクルごとに全プロセスを作り直す（メモリ肥大対策・既存 apex2 と同じ）
            if update_cycles % 1000 == 0:
                print(f"=== [Memory Reset] cycle={update_cycles} ===")
                try:
                    for w in wip_actors:
                        ray.cancel(w)
                    ray.cancel(wip_tester)
                    ray.cancel(wip_learner)
                except Exception:
                    pass
                for a in actors:
                    ray.kill(a)
                ray.kill(learner)
                ray.kill(tester)
                del actors, learner, tester, wip_actors, wip_tester, wip_learner
                free_ray_refs(minibatchs_ref)
                gc.collect()
                try:
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass
                actors = [Actor.remote(pid=i, epsilon=float(epsilons[i]), gamma=gamma,
                                       time_step=time_step, reward_mode=reward_mode,
                                       double_dqn=double_dqn, seed=1000 + i + update_cycles,
                                       dwell_nstep=dwell_nstep, dwell_priority=dwell_priority,
                                       stop_mode=stop_mode)
                          for i in range(num_actors)]
                learner = Learner.remote(time_step=time_step, double_dqn=double_dqn)
                tester = Tester.remote(time_step, reward_mode, stop_mode)
                ray.get(learner.define_network.remote())
                ray.get(learner.set_weights.remote(current_weights))
                wip_actors = [a.rollout.remote(current_weights) for a in actors]
                wip_tester = tester.test_play.remote(current_weights, dir_name, str(update_cycles))
                minibatchs = [replay.sample_minibatch(512, beta) for _ in range(64)]
                minibatchs_ref = ray.put(minibatchs)
                wip_learner = learner.update_network.remote(minibatchs_ref)
                print("=== 再生成完了 ===")
    except KeyboardInterrupt:
        print("\n中断しました。")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="複数駅間版（羽前成田→白兎→蚕桑）の Apex DQN 学習")
    ap.add_argument("--actors", type=int, default=6)
    ap.add_argument("--gamma", type=float, default=0.9975, help="1秒あたりの割引率")
    ap.add_argument("--time-step", type=float, default=1.0)
    ap.add_argument("--reward", choices=["auto", "nn", "rule"], default="auto",
                    help="auto=報酬NNがあればNN・無ければ暫定ルール / nn=NN固定 / rule=暫定ルール固定")
    ap.add_argument("--no-double", action="store_true", help="Double DQN を無効にする（従来動作）")
    ap.add_argument("--test-interval", type=int, default=100,
                    help="テストケースを保存する間隔[サイクル]（既定100）")
    ap.add_argument("--dwell-nstep", type=int, default=DWELL_NSTEP,
                    help=f"駅停車中のnステップリターン（既定{DWELL_NSTEP}・1で従来の1ステップTD）")
    ap.add_argument("--dwell-priority", type=float, default=DWELL_PRIORITY,
                    help=f"駅停車中（発車判断の局面）の優先度補正（既定{DWELL_PRIORITY:.1f}・"
                         f"経過{DWELL_DECISION_WINDOW:.0f}秒超は{DWELL_TAIL_PRIORITY:.1f}固定）")
    ap.add_argument("--stop-mode", choices=list(CFG.STOP_MODES), default="precise",
                    help="precise＝今までどおり／rough＝ざっくり停止（駅手前でも1.0秒・駅の−30m〜+5mで到着・"
                         "駅手前の優先度の上乗せなし。停止位置は学習のあとに apply_tasc_to_runcurve_ymulti.py で補正する）")
    a = ap.parse_args()
    main(num_actors=a.actors, gamma=a.gamma, time_step=a.time_step, reward_mode=a.reward,
         double_dqn=not a.no_double, test_interval=a.test_interval,
         dwell_nstep=a.dwell_nstep, dwell_priority=a.dwell_priority, stop_mode=a.stop_mode)
