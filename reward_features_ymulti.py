# -*- coding: utf-8 -*-
"""
複数駅間版（羽前成田→白兎→蚕桑）の状態スキーマと特徴量エンジニアリング。

既存 `reward_features.py` は**一切変更しない**（apex2.py 系がそのまま使い続ける）。
本モジュールは以下の4者が共有する**唯一の正準スキーマ**である。

    environment_ymulti.py      … RL実行時に生の状態辞書を作る
    generate_eval_csv_ymulti.py… LLM評価用の走行ログCSVを作る（列名＝RAW_COLS）
    prompt_ymulti.py           … 生の状態辞書からLLMプロンプト本文を組み立てる
    train_reward_network_ymulti.py / direct_reward_predictor_ymulti.py … NNの入出力

既存版との主な違い
  * **駅停車中の状態量**（is_dwelling / dwell_elapsed / dwell_over_std / 発車可否）を持つ
  * **複数駅間の通算ダイヤ**（total_remaining_time / total_delay / stations_remaining）を持つ
  * **標準運転曲線 v_std との速度差**を持つ（区間ごとの基準運転からの逸脱量）
  * **惰行到達可能性**を持つ（白兎→蚕桑の +11.4‰ が 1km 続くため、惰行の可否が本質的）
  * 運転モードに **hold_at_station**（駅停車中の発車判断）を追加
  * 後続列車の列（b_*）は**枠だけ確保**して既定値（後続なし）で埋める。
    後続列車を導入するときに列を足さずに済ませ、モデル世代の断絶を避けるため。

【重要】既存の `評価用csv/` `train_reward_csv_direct/` とは**絶対に混ぜない**。
3ノッチである点は同じだが、列構成・モード定義・プロンプト世代が異なる。
"""
import re

import numpy as np

import config_ymulti as CFG

MODE_CLASSES = CFG.MODE_CLASSES
MODE_CLASSES_ACTIVE = CFG.MODE_CLASSES_ACTIVE
MODE_DIM = CFG.MODE_DIM


def onehot_index(mode_str):
    m = (mode_str or "normal").strip()
    return MODE_CLASSES.index(m) if m in MODE_CLASSES else 0


def mode_vector(raw, encoding="onehot"):
    """報酬NNへ渡すモードのベクトル（MODE_DIM 次元）。

    onehot   … `decide_mode()` の最優先モード1つだけに1を立てる（従来）。
    multihot … `active_modes()` で**成立している全モード**に1を立てる（2026-10-05追加）。
               one-hot は重複を最優先1つに潰すため、LLMが重複を見て優先を覆した行
               （例: anti_mid_stop と spacing が重複し LLM が spacing を選んだ行）で
               NNの入力が「anti_mid_stop だけ」と誤った情報になる。
    学習側と推論側の両方がこの関数を使うので、方式が食い違うことはない。
    """
    if encoding == "multihot":
        v = np.zeros(MODE_DIM, dtype=np.float32)
        for m in active_modes(raw):
            v[onehot_index(m[0])] = 1.0
        return v
    if encoding != "onehot":
        raise ValueError(f"未知のモード符号化: {encoding!r}")
    m = raw.get("mode") if hasattr(raw, "get") else None
    if not isinstance(m, str) or m not in MODE_CLASSES:
        m = decide_mode(raw)
    return mode_to_onehot(m)


def mode_to_onehot(mode_str):
    v = np.zeros(MODE_DIM, dtype=np.float32)
    v[onehot_index(mode_str)] = 1.0
    return v


# =============================================================================
# 生の状態辞書の正準スキーマ（＝LLM評価用CSVの列）
# =============================================================================
# 【2026-10-30 v16】駅間停車の見込みの列（stop_forecast_ymulti.FC_KEYS と同じ。読み込みを軽くするためここにも持つ）
FC_COLS = ["fc_dep_nom", "fc_dep_max", "fc_stop_nom", "fc_stop_max", "fc_held_nom", "fc_cap_max",
           "fc_arr_std", "fc_arr_cap_max", "fc_coast_ok_max", "fc_coast_reach_limit",
           "fc_held_max",          # 【2026-11-01 v17】最大の見込みで CBTC に抑えられる秒
           # 【2026-11-14 v22】遅延回復の規則どおりの走りで見込んだか・その走りの着・停止限界の位置に着くまでの秒（標準運転／遅延回復の走り）
           "fc_rec_on", "fc_arr_rec", "fc_reach_std", "fc_reach_rec",
           # 【v22】先行に追いつくまでの秒と、そのとき先行が次駅に止まっているか（標準運転／遅延回復の走り）
           "fc_catch_std", "fc_catch_rec", "fc_catch_st_std", "fc_catch_st_rec"]

RAW_COLS = [
    # --- 識別・時刻 ---
    "run_id", "time", "section", "position",
    # --- フェーズ・ノッチ ---
    "phase", "current_notch", "holding_time", "prev_notch", "prev_notch_duration",
    # --- 速度 ---
    "current_speed", "speed_limit", "signal_speed",
    "required_speed", "target_speed_no_stop", "v_std", "v_std_deviation",
    # 現示回避速度（先行が発車することを前提に、信号現示に当たらない最大の巡航速度）。
    # 【2026-10-30 v16】駅間停車の見込みの「止められない速度の上限」に置き換えた（先行が塞いでいて延びたら止められる→上限・避けられない→空欄・
    # それ以外→制限速度）。v15 までの値は signal_free_speed_v15 に残す（stop_forecast_ymulti.upgrade_row_v16）
    "signal_free_speed", "signal_free_speed_v15",
    # --- 次駅まで ---
    "dist_to_next_station", "time_to_next_station", "req_stop_dist", "delta_stop",
    # 実効停止点（駅とCBTC停止限界の手前側）に対する停止余裕
    "delta_stop_eff", "dist_to_stop_limit",
    # --- 勾配 ---
    "current_gradient", "coast_accel", "power_accel",
    "next_limit_info", "next_gradient_info",
    # --- 惰行到達可能性（上り勾配での失速判定） ---
    "coast_reachable", "coast_arrival_speed",
    # --- 遅延・通算ダイヤ ---
    "delay", "total_delay", "stations_remaining",
    "total_remaining_distance", "total_remaining_time",
    # 【2026-11-20】2駅先まで（終着が近ければ終着まで）の残り・次駅の定刻までの残り（切らない値）。無い古い行は今の2区間（2駅先＝終着）
    "horizon_stations", "horizon_remaining_distance", "horizon_remaining_time", "next_arrival_remaining",
    # --- 駅停車（発車判断） ---
    "is_dwelling", "dwell_elapsed", "dwell_min", "dwell_max", "dwell_over_std",
    "time_to_stop_limit",
    # ダイヤの発車時刻までの残り[秒]（停車中だけ。正なら発車時刻より前＝今発車すると早発。2026-10-20 v8）
    "sched_dep_remaining",
    # --- 先行列車 ---
    "forward_info", "forward_train_delay", "standard_headway",
    # 【2026-12-04 v30】予定の運転間隔（ダイヤの前後の列車との間隔の平均。マルチのシミュレータの行だけ。日中の判定 is_daytime に使う）
    "planned_interval",
    "forward_clear_remaining_time", "forward_observed_delay",
    "forward_dwell_elapsed", "forward_departed_next",
    # --- 後続列車 ---
    "backward_info", "backward_train_delay", "backward_dwell_elapsed",
    "backward_departed", "backward_time_to_ego",
    # --- 列車間隔（時間で測る。距離÷区間の換算速度） ---
    "headway_forward", "headway_backward", "headway_std_imbalance", "headway_deviation",
    # --- 指令交信（運転指令からの情報。先行の長時間停車を事前に知る唯一の因果的経路） ---
    "dispatch_info", "dispatch_type", "dispatch_station_ahead",
    "dispatch_elapsed", "dispatch_expected_dwell",
    # --- 【2026-10-30 v16】駅間停車の見込み（stop_forecast_ymulti.fields_from_raw。走行中で先行がいる行だけ。fc_ver＝v16 の形に直したしるし）---
    *FC_COLS, "fc_ver",
    # --- 【2026-11-02 v17・利用者の判断〔案1〕】団子運転の帯（先行が次駅を発車するまで続ける。環境が1歩ごとに書く。stop_forecast_ymulti.band_next）---
    "fc_band_on", "fc_band_top", "fc_band_low",
    "fc_band_ver",            # 【2026-11-05 v20】どの見込みの履歴で決めた帯か（20＝所定＋観測した延び。無い行は v19 までの最大60秒の帯）
    # --- エピソードの終わり（2026-10-23 v12）。失敗した歩だけ "失敗: <理由>"。fail_avoidable は評価用CSVだけ
    #     （ほかのノッチなら失敗を避けられたか: 避けられた／避けられなかった）---
    "episode_result", "fail_avoidable",
    # --- LLMの出力 ---
    "mode", "reward", "reason",
]
# 【2026-11-20 東西線】東西線の行だけが持つ列（環境の生の状態が書く。山形の行には無く、列の並びも今までと同じ）
#   atc_signal_speed: ATC の先読みの線・cbtc_signal_speed: CBTC の指示速度・dwell_std: 駅の標準停車（停車中はその駅・走行中は次駅）・
#   std_notch: その地点の標準運転曲線のノッチ・forward_sched_dep_remaining: 先行が自列車の次駅をダイヤどおり発車する時刻までの残り・
#   forward_base_dwell: 先行の次駅での停車の見込みの基準（標準停車とダイヤ待ちの長い方）
TOZAI_RAW_COLS = ["atc_signal_speed", "cbtc_signal_speed", "dwell_std", "std_notch",
                  "forward_sched_dep_remaining", "forward_base_dwell",
                  # 【2026-11-21】東陽町（始発駅）の最小の出発間隔までの残り（始発駅に停車中で先行がいるときだけ）・この時間帯の標準の到着間隔
                  "origin_interval_remaining", "standard_arrival_interval"]
if CFG.LINE == "tozai":
    RAW_COLS = RAW_COLS[:-3] + TOZAI_RAW_COLS + RAW_COLS[-3:]

# LLMが埋める列（生成側は空にしておく）
LLM_OUTPUT_COLS = ["mode", "reward", "reason"]


# =============================================================================
# テキスト情報のパース
# =============================================================================
def extract_limit_info(text):
    text = str(text)
    if "この先制限速度なし" in text:
        return 0.0, 0.0, 0.0
    m = re.search(r"(\d+)m先に制限速度(\d+)km/h", text)
    if m:
        return 1.0, float(m.group(1)), float(m.group(2))
    return 0.0, 0.0, 0.0


def extract_gradient_info(text):
    text = str(text)
    if "この先目立った勾配なし" in text:
        return 0.0, 0.0, 0.0
    m = re.search(r"(\d+)m先に(上り|下り)勾配(\d+\.?\d*)‰あり", text)
    if m:
        val = float(m.group(3))
        if m.group(2) == "下り":
            val = -val
        return 1.0, float(m.group(1)), val
    m2 = re.search(r"(\d+)m先で(?:上り|下り)勾配\d+\.?\d*‰が終わり平坦になる", text)
    if m2:
        return 1.0, float(m2.group(1)), 0.0
    return 0.0, 0.0, 0.0


def extract_forward_info(text):
    text = str(text)
    if "先行列車なし" in text or text == "nan":
        return 0.0, 5000.0, 0.0
    m = re.search(r"前方\s*([\d\.]+)\s*m\s*先を\s*([\d\.]+)\s*km/h", text)
    if m:
        return 1.0, float(m.group(1)), float(m.group(2))
    m = re.search(r"前方\s*([\d\.]+)\s*m\s*先.*停車中", text)
    if m:
        return 1.0, float(m.group(1)), 0.0
    return 0.0, 5000.0, 0.0


def extract_backward_info(text):
    text = str(text)
    if "後続列車なし" in text or text == "nan":
        return 0.0, 5000.0, 0.0
    m = re.search(r"後方\s*([\d\.]+)\s*m\s*後ろを\s*([\d\.]+)\s*km/h", text)
    if m:
        return 1.0, float(m.group(1)), float(m.group(2))
    return 0.0, 5000.0, 0.0


def _f(raw, key, default=0.0):
    v = raw.get(key, default)
    if v is None or v == "":
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return default if (isinstance(f, float) and f != f) else f    # NaN を既定値へ


def _horizon(raw, hkey, key):
    """「2駅先まで」の値（2026-11-20）。行に hkey（環境が書いた2駅先までの値）があればそれ、無ければ key（終着までの値）。
    古い行は今の2区間（2駅先＝終着）なので key の値がそのまま2駅先までの値になる。"""
    v = raw.get(hkey, None)
    if v is not None and v != "":
        try:
            f = float(v)
            if f == f:
                return f
        except (TypeError, ValueError):
            pass
    return _f(raw, key)


def _s(raw, key):
    v = raw.get(key, "")
    return "" if v is None else str(v)


# =============================================================================
# 【2026-11-20 東西線】行の列で路線の違いを吸収する（東西線の行だけが持つ列。山形の行は今までと同じ値になる）
# =============================================================================
def own_std_dwell(raw):
    """自列車の駅の標準停車[秒]（停車中はその駅・走行中は次駅）。東西線の行は dwell_std の列、山形の行は CFG.STD_DWELL（30秒）"""
    v = _f(raw, "dwell_std", 0.0)
    return v if v > 0.0 else CFG.STD_DWELL


def fwd_base_dwell(raw):
    """先行の自列車の次駅での停車の見込みの基準[秒]: 標準停車（山形は30秒）。東西線は、その駅の標準停車とダイヤの発車時刻まで待つ分の
    長い方（環境の _forward_base_dwell。ダイヤ待ちの停車を延び＝遅延とみなさない）"""
    v = _f(raw, "forward_base_dwell", 0.0)
    return v if v > 0.0 else CFG.STD_DWELL


def cbtc_signal(raw):
    """CBTC（先行列車）の信号の速さ[km/h]。東西線の signal_speed は ATC の先読みの線との低い方なので、先行で下がったかは cbtc_signal_speed で見る"""
    v = raw.get("cbtc_signal_speed", "")
    if v is None or v == "" or (isinstance(v, float) and v != v):
        return _f(raw, "signal_speed")
    return _f(raw, "cbtc_signal_speed")


# =============================================================================
# 標準運転曲線の加速区間（2026-10-13 v7。プロンプト・ルール報酬・矛盾の判定・世代の判定で共有）
# =============================================================================
# 巡航フェーズ（発車20秒後〜）に入っても、標準運転曲線は 区間0で21.701km・区間1で23.991km まで全力で加速している。
# この区間を駅から全力で加速すると速度が v_std とぴったり一致し（差 ±0.000）、定速保持を想定した規則
# （v_std を少し上回ったときの力行・下り勾配での力行）が丸めの符号で当たっていた（設計メモ §10.32）
_STD_ACCEL_END = None


def std_accel_end(section):
    """標準運転曲線が区間の出発から最初に力行をやめる位置[km]（区間が無ければ −1）。"""
    global _STD_ACCEL_END
    if _STD_ACCEL_END is None:
        import os
        import pandas as pd
        out = {}
        for sec, st in enumerate(CFG.STATION_INDICES[:-1]):
            d = pd.read_csv(os.path.join(CFG.STANDARD_CURVE_DIR, f"standard_curve_{st}.csv"))
            a = d["action"].astype(int).tolist()
            k = next(i for i in range(1, len(a)) if a[i] != a[1])
            out[sec] = float(d["position"].iloc[k])
        _STD_ACCEL_END = out
    return _STD_ACCEL_END.get(int(section), -1.0)


def in_std_accel(raw):
    """走行中で、標準運転曲線がこの地点でまだ全力で加速しているか（区間の出発から加速が終わる位置まで）。"""
    if _f(raw, "is_dwelling") >= 0.5 or _s(raw, "section") in ("", "nan", "None"):
        return False
    return _f(raw, "position") < std_accel_end(_f(raw, "section", -1))


# =============================================================================
# フェーズ・ノッチの語彙（プロンプト・CSV・NNで共有）
# =============================================================================
PHASES = [
    "駅停車中（発車判断）",
    "駅出発直後の加速フェーズ（20秒以内）",
    "巡航フェーズ（駅間走行中）",
    "制限速度区間に接近中（500m以内に制限区間在り）",
    "次駅への減速フェーズ（駅手前400m以内）",
    "駅停車完了（速度0km/h）",
]
NOTCH_CURRENT = ["惰行中", "力行（加速）中", "ブレーキ（減速）中"]
NOTCH_PREV = ["惰行", "力行（加速）", "ブレーキ（減速）"]
# 停車中はノッチを「発車 / 待機」と読み替える（3ノッチのうち惰行は禁止）
DWELL_NOTCH = {"力行（加速）中": "発車", "ブレーキ（減速）中": "待機（停止保持）"}


# =============================================================================
# 状態特徴量の正準な並び順
# =============================================================================
# ※この順序を変えると学習済みモデルと不整合になる。追加は必ず末尾に行うこと。
STATE_FEATURE_COLS = [
    # 直前操作
    "hold_coast", "hold_accel", "hold_decel", "prev_notch_duration",
    # 速度
    "speed_limit", "signal_speed", "current_speed",
    "margin_speed", "margin_signal_speed",
    "required_speed", "speed_margin_to_required",
    "target_speed_no_stop", "speed_margin_to_target",
    "signal_free_speed", "signal_free_exists", "speed_margin_to_signal_free",
    "v_std", "v_std_deviation",
    # 次駅まで
    "dist_to_next_station", "time_to_next_station", "req_stop_dist",
    "margin_stop_dist", "margin_stop_dist_clip",
    "delta_stop_eff", "delta_stop_eff_clip", "dist_to_stop_limit",
    "dist_to_station_clip", "dist_to_station_clip3",
    # 勾配・惰行
    "current_gradient", "coast_accel", "power_accel",
    "coast_reachable", "coast_arrival_speed",
    "next_limit_flag", "next_limit_dist", "next_limit_speed",
    "next_gradient_flag", "next_gradient_dist", "next_gradient_val",
    # 遅延・通算ダイヤ
    "delay", "total_delay", "stations_remaining",
    "total_remaining_distance", "total_remaining_time",
    # 駅停車（発車判断）
    "is_dwelling", "dwell_elapsed", "dwell_over_std",
    "dwell_departable", "dwell_forced",
    "time_to_stop_limit", "clear_minus_reach",
    # 先行列車
    "f_exist", "f_distance", "f_speed", "f_relative_speed",
    "forward_clear_remaining_time", "forward_observed_delay", "forward_dwell_elapsed",
    "forward_train_delay", "forward_departed_flag", "standard_headway",
    # 後続列車（枠のみ・既定は後続なし）
    "b_exist", "b_distance", "b_speed", "b_relative_speed",
    "backward_train_delay", "backward_dwell_elapsed", "backward_departed",
    "backward_time_to_ego",
    # 列車間隔（時間）
    "headway_forward", "headway_backward", "headway_deviation",
    "headway_dev_abs", "spacing_active",
    # 指令交信
    "dispatch_active", "dispatch_station_ahead", "dispatch_is_next_station",
    "dispatch_is_beyond_next", "dispatch_elapsed", "dispatch_expected_dwell",
    "dispatch_hold_recommended", "dispatch_terminates",
    # ノコギリ検出（2026-10-15: 7秒の窓の hunting_score は外し、末尾のルールの判定に置き換えた。計算は旧モデルのため残す）
    # フェーズのone-hot
    "phase_駅停車中（発車判断）",
    "phase_駅出発直後の加速フェーズ（20秒以内）",
    "phase_巡航フェーズ（駅間走行中）",
    "phase_制限速度区間に接近中（500m以内に制限区間在り）",
    "phase_次駅への減速フェーズ（駅手前400m以内）",
    "phase_駅停車完了（速度0km/h）",
    # 指令交信の種別one-hot（config_ymulti.DISPATCH_ORDER の並び）
    "dispatch_none", "dispatch_sick", "dispatch_accident",
    "dispatch_door", "dispatch_emergency", "dispatch_adjust",
    # ノッチのone-hot
    "current_notch_惰行中",
    "current_notch_力行（加速）中",
    "current_notch_ブレーキ（減速）中",
    "prev_notch_惰行",
    "prev_notch_力行（加速）",
    "prev_notch_ブレーキ（減速）",
    # 【2026-10-15】ルールで決まる値（設計メモ §10.34・§10.35）。報酬NNが規則の境目を生の特徴量から切れず、
    # DQN に突かれていた（7秒の窓の hunting_score で駅手前の惰行が0.00・加速区間の終わりの先まで力行1.00）。
    "sawtooth_cap_rule",      # プロンプトのノコギリ運転の上限（rule_reward_ymulti.sawtooth_cap。5秒・除外つき。1.0＝当たらない）
    "in_std_accel",           # 標準運転曲線の加速区間か（1/0）
    "accel_end_dist",         # 加速区間の終わりからの距離（km・±0.6でクリップして0.6で割る。負＝まだ加速区間）
    # 【2026-10-20 v8】ダイヤの発車時刻（利用者の判断: 早着したら時刻表どおりに発車する）。停車中だけ値を持つ
    "sched_dep_remaining",    # ダイヤの発車時刻までの残り（±120秒でクリップして120で割る。正＝発車時刻より前）
    "before_sched_dep",       # ダイヤの発車時刻より前か（1/0。今発車すると早発）
    "dwell_over_plan",        # 発車予定（標準停車の終わりとダイヤの発車時刻の遅い方）からの超過（120秒でクリップして120で割る）
    # 【2026-10-23 v12】この操作のあとエピソードが失敗で終わるか（1/0）と失敗の種類（LLM が評価する。config_ymulti.FAIL_TYPES）
    "fail_end",
    *[v[0] for v in CFG.FAIL_TYPES.values()],
    # 【2026-10-26 v13】値が確定の2つの規則の判定と目安の速度との差（rule_reward_ymulti）。範囲（先行が次駅に止まっている／発車して500m以内・
    # 自列車が抑えられて遅い）と目安の速度は複数の値を組み合わせて決まり、生の特徴量から切りにくい（10/24 の報酬NNは健全性チェックの
    # 這う規則の比較で不合格・先行の発車直後の這いを惰行1.00と覚えた。設計メモ §10.61・§10.62）
    "crawl_rule",             # 先行の停車延長中に這う規則（overstay_crawl_case）が当たるか（1/0）
    "crawl_top_gap",          # 這う目安の速度との差（km/h・±20でクリップして20で割る。当たらなければ0）
    "reaccel_rule",           # 先行が停車を延ばしたあと発車した直後の再加速の規則（after_overstay_reaccel_case）が当たるか（1/0）
    "reaccel_low_gap",        # 再加速の目安の速度の下限との差（同）
    "reaccel_top_gap",        # 再加速の目安の速度の上限との差（同）
    # 【2026-10-28 v14】次駅への減速フェーズの「減速しすぎ」が当たるか（rule_reward_ymulti.overslow_case）。範囲は フェーズ・駅までの距離・
    # v_std との差・モード（駅間停車防止だけ除外）・値が確定の局面の除外を組み合わせて決まる。v13 の報酬NNは、後続がすぐ後ろにいるのに
    # 駅手前を這う惰行（学習データの範囲の外）に0.89〜0.94を付けていた（設計メモ §10.63）
    "overslow_rule",          # 減速しすぎ（力行0.40・惰行0.15・制動0.05）が当たるか（1/0）
    # 【2026-10-29 v15】間隔調整で前が詰まっているときの加速の目安（rule_reward_ymulti.spacing_front_case）。範囲は モード・乖離の向き・
    # フェーズ・先行が次駅で所定の停車時間を過ぎているか・目安の速度（駅が近ければ低い）を組み合わせて決まる。v14 までの LLM のラベルは
    # 駅を出た直後の力行も「前詰まりなのに加速」と低く付け、報酬NN もそれを覚えていた（健全性チェックの不合格⑤⑥。設計メモ §10.65）
    "spacing_front_rule",     # 前詰まりの加速の目安が当たるか（1/0。先行が所定の停車時間を過ぎて止まっている局面も含む）
    "spacing_front_overstay", # そのうち先行が次駅で所定の停車時間を過ぎても止まっている（その時点で惰行する）局面か（1/0）
    "spacing_front_low_gap",  # 前詰まりの加速の目安の速度の下限との差（km/h・±20でクリップして20で割る。当たらなければ0）
    "spacing_front_top_gap",  # 同じく上限との差
    # 【2026-10-30 v16】駅間停車の見込みの規則と先行の発車後の駅接近の目安（rule_reward_ymulti.forecast_case・approach_case）。
    # 範囲（先行が塞いでいるか・延びたら止められるか・止められない速度の上限・後続・乖離・駅までの距離）は複数の値を組み合わせて決まり、
    # 生の特徴量から切りにくい（v13・v15 と同じ考え方）
    "fc_stop_rule",           # 先行が次駅を塞いでいて、延びたら標準運転で駅間に止められる〔v17: か信号に抑えられる〕見込みか（1/0）＝駅間停車防止モード
    "fc_unavoidable",         # そのうち、どの速度でも止められる（避けられない）見込みか（1/0）
    "fc_cap_gap",             # 止められない〔v17: 信号に抑えられない〕速度の上限との差（km/h・±20でクリップして20で割る。当たらなければ0）
    "fc_coast_ok",            # 上限を超えていても惰行だけで上限まで落とせるか（1/0。当たらなければ1）
    "fc_band_rule",           # 団子運転の帯（上端は上限）の規則が当たるか（1/0）
    "fc_band_low_gap",        # 帯の下端との差（同）
    "fc_band_top_gap",        # 帯の上端との差（同）
    "approach_rule",          # 先行の発車後の駅接近の目安（30〜40km/h なら加速しなくてよい）が当たるか（1/0）
    "approach_low_gap",       # 目安の下端（30km/h）との差（同）
    "approach_top_gap",       # 目安の上端（40km/h）との差（同）
    # 【2026-11-02 v17・利用者の判断】帯を先行の状態で続けている（今の見込みでは抑えられないが、先行がまだ次駅を発車していない）か・
    # 帯の中で先行の突発的な遅延を観測した（その時点で惰行・CBTC の信号に従って停止限界で止まってよい）か。帯は1歩前の帯で決まり（履歴）、
    # 生の特徴量の見込みからは切れない
    "fc_band_hold",           # 帯を先行の状態で続けている（帯の中で、今の見込みでは抑えられない）か（1/0）
    "fc_observed_rule",       # 帯の中で先行の突発的な遅延を観測したときの規則（rule_reward_ymulti.observed_delay_case）が当たるか（1/0）
    # 【2026-11-04 v19・利用者の判断】通常運転で定刻に遅れそうなときの惰行（rule_reward_ymulti.normal_late_coast_case）。範囲は モード・フェーズ・
    # v_std との差・今惰行したときの次駅の遅れ（勾配を積分した見込み）・力行の余地を組み合わせて決まり、生の特徴量から切りにくい
    "normal_late_rule",       # 当たるか（1/0）
    "normal_late_delay",      # 通常運転の巡航・減速フェーズで、今惰行したときの次駅の遅れ（目標の着時刻から・±20秒でクリップして20で割る。駅に届かなければ1。ほかは0。v20 から1歩前の時点の見込み）
    # 【2026-11-05 v20・利用者の判断】信号（CBTC）に従って減速する（案B・rule_reward_ymulti.signal_follow_case）と、後続がいるときは到着間隔が
    # そろう着時刻より早く着かない（案C・rule_reward_ymulti.balance_case）。どちらも評価の順で先に当たり、後の規則（帯・這う・再加速・駅接近の目安・
    # 前詰まりの目安・減速しすぎ・定刻に遅れそうなときの惰行）の「当たるか」の列は、案B・案C が当たる行では0にする（どの規則の値かを分かりやすくする）
    "signal_follow_rule",     # 信号に従って減速する規則が当たるか（1/0）
    "signal_follow_gap",      # 信号（先行で下がっているとき）と1歩前の速度の差（km/h・±10でクリップして10で割る。信号が下がっていない・停車中は1）
    "balance_rule",           # 到着間隔がそろう着時刻より早く着かない規則が当たるか（1/0）
    "balance_late",           # 後続がいて目標の遅れが5秒以上の巡航・減速フェーズ（通常運転・間隔調整）で、1歩前の時点から惰行を続けたときの次駅の遅れ（目標の着時刻から・±20秒で割る。届かなければ1。ほかは0）
    "balance_target",         # 到着間隔がそろう目標の遅れ（rf.recovery_target_delay。60秒で割って0〜1。後続がいない・停車中は0）
    # 【2026-11-07・利用者の依頼（設計メモ §10.86）】遅延回復の局面（rule_reward_ymulti.delay_recovery_case）。局面は「今惰行したときの目標の着時刻からの遅れ
    # （勾配を積分した見込み）」「目標の着時刻に必要な速度と天井（制限速度・信号・現示回避速度の小さい方）」「天井から見た今の速度」「今の脚（1歩前のノッチ）」を
    # 組み合わせて決まり、生の特徴量から切れない。11/06 の報酬NN は学習データの行そのものでも覚えられていなかった（加速は不要の力行 LLM 0.26／報酬NN 0.63・
    # 維持帯で惰行の途中の惰行 0.94／0.74。帯・通常運転は |LLM − NN| 0.05〜0.10）。プロンプトが遅延回復の判定を示す行（走行中・遅延回復が成立・
    # 次駅への減速フェーズでない）だけ値を持ち、信号に従って減速する規則（案B）が当たる行では0
    "recovery_rule",          # 遅延回復の判定が示される行か（1/0）
    "recovery_no_accel",      # 今惰行しても目標の着時刻に着ける見込み（加速は不要: 力行0.3・惰行0.9）（1/0）
    "recovery_not_reached",   # 目標の着時刻に必要な速度までまだ届いていない（力行0.95）（1/0）
    "recovery_below_band",    # 必要な速度が天井に張り付き・維持帯より遅い（再力行0.95）（1/0）
    "recovery_band_down",     # 維持帯の中・下り勾配（惰行0.9・力行0.4）（1/0）
    "recovery_band_steep",    # 維持帯の中・急な上り勾配（力行0.9・惰行0.6）（1/0）
    "recovery_repower",       # 維持帯の下端まで落ちて再力行した直後（力行0.95）（1/0）
    "recovery_topcoast",      # 天井−1.5km/h まで加速しきって惰行に移った直後（惰行0.9・力行0.3）（1/0）
    "recovery_band_accel",    # 維持帯の中・加速している途中（力行0.9・惰行0.5。脚が分からない「維持帯の中」〔0.85・0.85〕もここ）（1/0）
    "recovery_band_coast",    # 維持帯の中・惰行している途中（惰行0.9・力行0.5）（1/0）
    "recovery_at_ceiling",    # 天井ぎりぎりまで出ている（惰行0.9・力行0.3）（1/0）
    "recovery_coast_late",    # 今惰行したときの目標の着時刻からの遅れ（rule_reward_ymulti.projected_coast_delay − 目標の遅れ。±20秒でクリップして20で割る。届かなければ1。ほかは0）
    "recovery_ceiling_gap",   # 今の速度と天井の差（km/h・±20でクリップして20で割る。ほかは0。維持帯は −6.5〜−1.5km/h）
    "recovery_req_gap",       # 目標の着時刻に必要な速度と天井の差（同。−1km/h 以上で「張り付き」）
    # 【2026-11-14 v22・利用者の判断（設計メモ §10.108）】団子運転の帯の上端の目標（50km/h・先行が次駅に止まっている／停止限界まで300m 以内なら45km/h）、
    # 遅れているときの駅間停車の見込み（遅延回復の規則どおりの走り）と、駅間停車防止と遅延回復が重なる局面（どちらで走るかを LLM が判断する）、
    # 先行が次駅を発車する見込みと自列車が停止限界の位置に着く見込みの差、先行の発車後に駅の近くで惰行で入る規則（A）
    "fc_rec_overlap",         # 駅間停車防止と遅延回復が重なる局面か（遅延回復の走りでは追いつくが標準運転では追いつかない見込み）（1/0）
    "fc_std_risk",            # 先行が次駅を塞いでいて、標準運転（v_std）でも追いつく（止められるか抑えられる）見込みか（1/0）
    "fc_band_near",           # 帯の上端の目標が45km/h か（先行が次駅に止まっている・停止限界まで300m 以内。先行が次駅を塞いでいるときだけ）（1/0）
    "fc_dep_catch_gap",       # 先行が次駅を発車する見込み − 自列車が先行に追いつく見込み（遅れていれば遅延回復の走り）[s]（±60秒でクリップして60で割る。正＝発車の前に追いつく。追いつかなければ −1・塞いでいなければ0）
    "coast_in_rule",          # 先行の発車後、駅まで600m 以内・30km/h 以上で惰行で駅に届くので惰行で入る規則（rule_reward_ymulti.coast_in_case）が当たるか（1/0）
    # 【2026-11-20 v25・利用者の判断】遅延回復で急な下り（−10‰ 以上）を走るときの抑速（rule_reward_ymulti.steep_down_case。遅延回復の判定が示される行だけ1）。
    # 今の2区間には急な下りが無く、ext5 の蚕桑→鮎貝で効く（今の本番の報酬NN はマニフェストの162列で読むので、この4列は使わない）
    "recovery_steep_brake",   # 制限速度の2km/h 手前で惰行の加速度が正（制限速度−5km/h まで制動: 制動0.9・惰行0.3・力行0.0）（1/0）
    "recovery_steep_slowing", # 制限速度−5km/h まで落としている途中（制動0.9・惰行0.4・力行0.0）（1/0）
    "recovery_steep_coast",   # 制限速度−5km/h 以上で惰行（惰行0.9・力行0.2・制動0.3）（1/0）
    "recovery_steep_exit",    # 急な下りを出た直後で1歩前が抑速の制動（その時点で惰行: 惰行0.9・力行0.5・制動0.2）（1/0）
    # 【2026-11-24 v27・利用者の依頼】制限速度を超えないための制動（rule_reward_ymulti.limit_guard_case・limit_over_case。山形の行・どのモード・
    # フェーズでも・値は確定）。判定は判断した時点の状態（記録の速度からこの行のノッチのぶんを戻す）で行うので、同じ状態の3ノッチの行で同じ値になる。
    # v26 までの報酬NN は超過中の惰行に0.9 を付けていた（この局面の学習データが15行ほどで、LLM も制限の手前の制動を低く付けていた）。
    # 当たる行では、評価の順で後になる規則の「当たるか」の列を0にする（v20 の案B と同じ。どの規則の値かを分かりやすくする）。
    # 今の本番の報酬NN（2区間 162列・5駅と東西線 166列）はマニフェストの並びで読むので、この3列は使わない
    "limit_guard_rule",       # 判断した時点から惰行のまま1秒進むと上限（制限速度・前方で下がるなら制動パターン）を超える（制動0.9・惰行0.3・力行0.0）（1/0）
    "limit_over_rule",        # 判断した時点で制限速度を＋0.5km/h 超えていた（制動0.5・惰行0.2・力行0.0）（1/0）
    "limit_guard_gap",        # 判断した時点から惰行のまま1秒進んだ速度 − 上限（km/h・±10でクリップして10で割る。東西線の行・停車中は −1）
    # 【2026-11-26 v28・利用者の判断】駅で間隔がそろうまで留まる（rule_reward_ymulti.hold_even_case。発車予定を過ぎて留まっていて乖離 −60〜−10秒:
    # 待機0.85・発車0.4）。今までの報酬NN はマニフェストの並びで読むので、この列は使わない
    "hold_even_rule",         # 当たるか（1/0）
    # 【2026-12-04 v30・利用者の判断】日中の運転（予定の運転間隔240秒以上。rf.is_daytime）。日中は走行中の間隔調整をせず、駅で留まり始める乖離が
    # 120秒（ラッシュは60秒）。今までの報酬NN はマニフェストの並びで読むので、この3列は使わない
    "daytime",                # 日中か（1/0）
    "hold_start_rule",        # 停車中・後続がいて、乖離が「間隔調整のために留まり始める乖離」（日中120秒・ほか60秒）以下か（1/0。待機0.85・発車0.4 の行）
    "hold_start_gap",         # 停車中の (乖離 + 留まり始める乖離) ÷ 60（±3でクリップ。負なら留まる側。走行中・後続なしは0）
    # 【2026-12-11 t30（東西線だけ）】駅で留まるかの乖離に足す「後続が取り戻せる見込みの秒」（hold_deviation）。hold_start_rule・hold_start_gap は足したあとの乖離で作る
    "hold_recovery_allow",    # 停車中・後続あり: min(後続の遅れ, 自列車の駅の手前の区間の余裕時分) ÷ 60（t30 でない・走行中は0）
    # 【2026-12-14 t31（東西線だけ）】這う規則の「目安の速度まで力行している途中」は、5km/h 以下から力行し直した（駅を発車した）力行だけ。
    # その力行かどうかは今の力行を始めたときの速度で決まり、生の特徴量（継続時間・加速度）の積からは切りにくいので列にする。今までの報酬NN は使わない
    "crawl_leg_low",          # 走行中・1歩前のノッチが力行で、その力行を始めたときの速度の見積もりが CFG.T31_CRAWL_LEG_START_KMH 以下か（1/0。t31 でなければ0）
    # 【2026-12-15 t32（東西線だけ）】急な下りの団子運転の帯（rule_reward_ymulti.t32_steep_down_case）。制動を下端まで続ける局面と、
    # 帯の中・下端より遅いときに惰行で上がる局面は、1歩前のノッチ・判断した時点の速度・勾配の組み合わせで決まるので列にする。今までの報酬NN は使わない
    "t32_brake_leg",          # 帯の規則が「上端を超えて制動している途中（急な下り。下端まで制動を続ける）」か（1/0）
    "t32_down_coast",         # 帯の規則が「急な下りなので惰行で上がる（帯の中・下端より遅い）」か（1/0）
    "t32_anti_down",          # 駅間停車防止の表（帯でないとき）で、急な下りを上限より遅く走る（力行しない）局面か（1/0。rule_reward_ymulti.t32_anti_down_case）
    # 【2026-12-17 t33（東西線だけ）・利用者の判断「案1」】走行中、後続がいて乖離が負（前が詰まり後ろが空いている）でも、遅く走って間隔を均さない局面
    # （t33_front_open）。この局面では間隔調整モードを示さず、案C（到着間隔がそろう着時刻より早く着かない）を当てず、v19 の目標の着時刻を今の遅れまでにする。
    # 山形の行は同じ乖離・同じモードでも案C・v19 の目標が違うので、生の特徴量からは切れない。今までの報酬NN は使わない
    "t33_front_open",         # 当たるか（1/0。t33 でない・停車中・後続なし・乖離が0以上は0）
]
STATE_DIM = len(STATE_FEATURE_COLS)
# 旧世代のモデルが使っていた特徴量（マニフェストの並びで取り出すので、計算は残す）
LEGACY_FEATURE_COLS = ["hunting_score"]
ACCEL_END_CLIP_KM = 0.6
RULE_GAP_KMH = 20.0           # 規則の目安の速度との差を割る値（2026-10-26 v13）
NORMAL_LATE_DELAY_CLIP_S = 20.0   # 今惰行したときの次駅の遅れを割る値（2026-11-04 v19）
BALANCE_TARGET_CLIP_S = 60.0     # 到着間隔がそろう目標の遅れを割る値（2026-11-05 v20）
LIMIT_GAP_KMH = 10.0             # 惰行で1秒進んだ速度と上限の差を割る値（2026-11-24 v27）
PRE_V27_SUFFIX = "__pre_v27"     # v27 が当たる行で0にした列の、0にする前の値（v27 の列を持たない報酬NN に渡す）
V27_MARK_COL = "limit_guard_rule"   # この列を持つ並び（マニフェスト）なら v27 の形で渡す


def engineer_features(raw):
    """生の状態辞書 raw → named特徴量辞書（STATE_FEATURE_COLS の各キーを含む）。"""
    # 【2026-10-30 v16】v15 までの行（学習データ）は先に v16 の形に直す（現示回避速度の特徴量も見込みの上限で作る）
    import stop_forecast_ymulti as SF
    SF.upgrade_row_v16(raw)
    current_notch = _s(raw, "current_notch")
    prev_notch = _s(raw, "prev_notch")
    if prev_notch in ("なし（または停止）", ""):
        prev_notch = "ブレーキ（減速）"
    phase = _s(raw, "phase")

    is_coast = 1.0 if current_notch == "惰行中" else 0.0
    is_accel = 1.0 if current_notch == "力行（加速）中" else 0.0
    is_decel = 1.0 if current_notch == "ブレーキ（減速）中" else 0.0

    speed_limit = _f(raw, "speed_limit")
    signal_speed = _f(raw, "signal_speed")
    speed = _f(raw, "current_speed")
    required_speed = _f(raw, "required_speed")
    target_ns = _f(raw, "target_speed_no_stop", required_speed)
    v_std = _f(raw, "v_std")
    dist_next = _f(raw, "dist_to_next_station")
    time_next = _f(raw, "time_to_next_station")
    req_stop = _f(raw, "req_stop_dist")
    holding_time = _f(raw, "holding_time")
    prev_dur = _f(raw, "prev_notch_duration")

    margin_stop_dist = dist_next - req_stop
    is_hunting = (holding_time < 7.0) and (prev_dur < 7.0) and (current_notch != prev_notch)
    hunting_score = max(0.0, 7.0 - holding_time) / 7.0 if is_hunting else 0.0

    nl_flag, nl_dist, nl_speed = extract_limit_info(_s(raw, "next_limit_info"))
    ng_flag, ng_dist, ng_val = extract_gradient_info(_s(raw, "next_gradient_info"))
    f_exist, f_dist, f_speed = extract_forward_info(_s(raw, "forward_info"))
    b_exist, b_dist, b_speed = extract_backward_info(_s(raw, "backward_info"))

    # 指令交信（種別は文字列。未設定・不明は "none" として扱う）
    dtype = _s(raw, "dispatch_type") or "none"
    if dtype not in CFG.DISPATCH_TYPES:
        dtype = "none"
    dinfo = CFG.DISPATCH_TYPES[dtype]
    ahead = _f(raw, "dispatch_station_ahead", -1.0)

    dwell_elapsed = _f(raw, "dwell_elapsed")
    is_dwelling = 1.0 if _f(raw, "is_dwelling") >= 0.5 else 0.0
    dwell_min = _f(raw, "dwell_min", CFG.DWELL_MIN)
    dwell_max = _f(raw, "dwell_max", CFG.DWELL_MAX)
    clear_remaining = _f(raw, "forward_clear_remaining_time")
    reach = _f(raw, "time_to_stop_limit")

    # --- 現示回避速度（None＝どんな速度でも現示に当たる場合は「なし」） ---
    sfs_raw = raw.get("signal_free_speed", None)
    if sfs_raw is None or sfs_raw == "" or _s(raw, "signal_free_speed").lower() == "nan":
        sfs_exists, sfs = 0.0, 0.0
    else:
        sfs_exists, sfs = 1.0, _f(raw, "signal_free_speed")

    # --- 実効停止点（駅とCBTC停止限界の手前側）に対する停止余裕 ---
    # 先行が次駅に在線している間は駅より手前に止まらなければならないため、
    # 制動開始の判定は delta_stop ではなくこちらを見る。
    dist_limit = _f(raw, "dist_to_stop_limit", dist_next)
    delta_eff = _f(raw, "delta_stop_eff", min(dist_next, dist_limit) - req_stop)

    # --- 列車間隔（時間）と標準からの乖離 ---
    hf = _f(raw, "headway_forward", 600.0)
    hb = _f(raw, "headway_backward", 600.0)
    hdev = _f(raw, "headway_deviation")
    # 【2026-12-04 v30】日中は走行中の間隔調整をしない（active_modes と同じ）
    spacing_on = 1.0 if (b_exist >= 0.5 and abs(hdev) >= CFG.SPACING_DEVIATION_S and not is_daytime(raw)) else 0.0

    return {
        "hold_coast": min(holding_time, 30.0) * is_coast,
        "hold_accel": min(holding_time, 30.0) * is_accel,
        "hold_decel": min(holding_time, 30.0) * is_decel,
        "prev_notch_duration": min(prev_dur, 30.0),

        "speed_limit": speed_limit,
        "signal_speed": signal_speed,
        "current_speed": speed,
        "margin_speed": speed_limit - speed,
        "margin_signal_speed": signal_speed - speed,
        "required_speed": required_speed,
        "speed_margin_to_required": speed - required_speed,
        "target_speed_no_stop": target_ns,
        "speed_margin_to_target": speed - target_ns,
        "signal_free_speed": sfs,
        "signal_free_exists": sfs_exists,
        # 「なし」の場合は 0 とする（＝どんな速度でも超過している扱い）
        "speed_margin_to_signal_free": (speed - sfs) if sfs_exists >= 0.5 else 0.0,
        "v_std": v_std,
        "v_std_deviation": _f(raw, "v_std_deviation", speed - v_std),

        "dist_to_next_station": min(dist_next, 2500.0),
        "time_to_next_station": time_next,
        "req_stop_dist": min(req_stop, 2500.0),
        "margin_stop_dist": margin_stop_dist,
        "margin_stop_dist_clip": min(max(margin_stop_dist, -30.0), 30.0),
        "delta_stop_eff": min(max(delta_eff, -200.0), 2500.0),
        "delta_stop_eff_clip": min(max(delta_eff, -30.0), 30.0),
        "dist_to_stop_limit": min(max(dist_limit, -200.0), 2500.0),
        "dist_to_station_clip": min(max(dist_next, -20.0), 20.0),
        "dist_to_station_clip3": min(max(dist_next, -3.0), 3.0),

        "current_gradient": _f(raw, "current_gradient"),
        "coast_accel": _f(raw, "coast_accel"),
        "power_accel": _f(raw, "power_accel"),
        "coast_reachable": 1.0 if _f(raw, "coast_reachable") >= 0.5 else 0.0,
        "coast_arrival_speed": _f(raw, "coast_arrival_speed"),
        "next_limit_flag": nl_flag, "next_limit_dist": nl_dist, "next_limit_speed": nl_speed,
        "next_gradient_flag": ng_flag, "next_gradient_dist": ng_dist, "next_gradient_val": ng_val,

        "delay": _f(raw, "delay"),
        "total_delay": _f(raw, "total_delay"),
        # 【2026-11-20】残りの駅数・距離・時間は「2駅先まで（終着が近ければ終着まで）」で数える（_horizon）。
        # 環境が書いた horizon_* の列があればそれを、無い古い行（今の2区間＝2駅先が終着）は終着までの値をそのまま使う（値は変わらない）
        "stations_remaining": _horizon(raw, "horizon_stations", "stations_remaining"),
        "total_remaining_distance": min(_horizon(raw, "horizon_remaining_distance", "total_remaining_distance"), 4000.0),
        "total_remaining_time": _horizon(raw, "horizon_remaining_time", "total_remaining_time"),

        "is_dwelling": is_dwelling,
        "dwell_elapsed": min(dwell_elapsed, dwell_max),
        # 標準停車を何秒超えたか（負にはしない）。ユーザー指定の減点カーブの主軸。
        "dwell_over_std": max(0.0, dwell_elapsed - own_std_dwell(raw)),   # 東西線は駅ごとの標準停車（山形は30秒）
        # 発車できる状態か（最低停車時間を満たしたか）
        "dwell_departable": 1.0 if (is_dwelling >= 0.5 and dwell_elapsed >= dwell_min) else 0.0,
        # 強制発車の域か
        "dwell_forced": 1.0 if (is_dwelling >= 0.5 and dwell_elapsed >= dwell_max) else 0.0,
        # 今発車したとき、先行が塞ぐ停止限界に到達するまでの秒数
        "time_to_stop_limit": reach,
        # 「先行クリア残時間 − 停止限界到達時間」。正なら今発車すると機外停車する見込み。
        # 発車判断の中核指標。
        "clear_minus_reach": clear_remaining - reach,

        "f_exist": f_exist,
        "f_distance": min(f_dist, 2500.0),
        "f_speed": f_speed,
        "f_relative_speed": speed - f_speed,
        "forward_clear_remaining_time": clear_remaining,
        "forward_observed_delay": _f(raw, "forward_observed_delay"),
        "forward_dwell_elapsed": _f(raw, "forward_dwell_elapsed"),
        "forward_train_delay": _f(raw, "forward_train_delay"),
        "forward_departed_flag": 1.0 if _s(raw, "forward_departed_next") == "発車済み" else 0.0,
        "standard_headway": _f(raw, "standard_headway"),

        "b_exist": b_exist,
        "b_distance": min(b_dist, 2500.0),
        "b_speed": b_speed,
        "b_relative_speed": b_speed - speed,
        "backward_train_delay": _f(raw, "backward_train_delay"),
        "backward_dwell_elapsed": min(_f(raw, "backward_dwell_elapsed"), CFG.DWELL_MAX),
        "backward_departed": 1.0 if _f(raw, "backward_departed") >= 0.5 else 0.0,
        "backward_time_to_ego": min(_f(raw, "backward_time_to_ego", 600.0), 600.0),
        "headway_forward": min(hf, 600.0),
        "headway_backward": min(hb, 600.0),
        "headway_deviation": max(-300.0, min(hdev, 300.0)),
        "headway_dev_abs": min(abs(hdev), 300.0),
        "spacing_active": spacing_on,

        "dispatch_active": 0.0 if dtype == "none" else 1.0,
        "dispatch_station_ahead": ahead,
        # 当該駅が自列車の**次駅**か。発車判断の中核（次駅でないなら進んでよい）
        "dispatch_is_next_station": 1.0 if (dtype != "none" and ahead == 1.0) else 0.0,
        # 当該駅が2駅以上先か。例: 蚕桑の指令を羽前成田で受けた場合は白兎まで進んでよい
        "dispatch_is_beyond_next": 1.0 if (dtype != "none" and ahead >= 2.0) else 0.0,
        "dispatch_elapsed": min(_f(raw, "dispatch_elapsed"), 600.0),
        "dispatch_expected_dwell": _f(raw, "dispatch_expected_dwell"),
        "dispatch_hold_recommended": 1.0 if dinfo.get("hold_recommended") else 0.0,
        "dispatch_terminates": 1.0 if dinfo.get("terminate_after_dwell") else 0.0,

        "hunting_score": hunting_score,

        "phase_駅停車中（発車判断）": 1.0 if phase == "駅停車中（発車判断）" else 0.0,
        "phase_駅出発直後の加速フェーズ（20秒以内）": 1.0 if phase == "駅出発直後の加速フェーズ（20秒以内）" else 0.0,
        "phase_巡航フェーズ（駅間走行中）": 1.0 if phase == "巡航フェーズ（駅間走行中）" else 0.0,
        "phase_制限速度区間に接近中（500m以内に制限区間在り）": 1.0 if phase == "制限速度区間に接近中（500m以内に制限区間在り）" else 0.0,
        "phase_次駅への減速フェーズ（駅手前400m以内）": 1.0 if phase == "次駅への減速フェーズ（駅手前400m以内）" else 0.0,
        "phase_駅停車完了（速度0km/h）": 1.0 if phase == "駅停車完了（速度0km/h）" else 0.0,

        "dispatch_none": 1.0 if dtype == "none" else 0.0,
        "dispatch_sick": 1.0 if dtype == "sick" else 0.0,
        "dispatch_accident": 1.0 if dtype == "accident" else 0.0,
        "dispatch_door": 1.0 if dtype == "door" else 0.0,
        "dispatch_emergency": 1.0 if dtype == "emergency" else 0.0,
        "dispatch_adjust": 1.0 if dtype == "adjust" else 0.0,

        "current_notch_惰行中": is_coast,
        "current_notch_力行（加速）中": is_accel,
        "current_notch_ブレーキ（減速）中": is_decel,
        "prev_notch_惰行": 1.0 if prev_notch == "惰行" else 0.0,
        "prev_notch_力行（加速）": 1.0 if prev_notch == "力行（加速）" else 0.0,
        "prev_notch_ブレーキ（減速）": 1.0 if prev_notch == "ブレーキ（減速）" else 0.0,

        **_rule_features(raw),
        **_timetable_features(raw),
        **_failure_features(raw),
    }


SCHED_DEP_CLIP_S = 120.0
SCHED_DEP_TOL_S = 0.5           # 残りがこれ以下なら発車時刻になったとみなす（停車中の刻みは1秒）


def sched_dep_remaining(raw):
    """駅停車中、ダイヤの発車時刻までの残り[秒]。正なら発車時刻より前（今発車すると早発）。走行中は0。

    2026-10-20 v8（利用者の判断: 早着したら時刻表どおりに発車する）。ダイヤの発車時刻は、標準運転時分と標準停車時間を
    足し合わせた通算時刻（config_ymulti.scheduled_departure_times。白兎は210秒）。環境が記録した値（sched_dep_remaining）を使い、
    記録の無い旧い行は「次駅の定時到着までの残り − その区間の標準運転時分」で求める（停車中の section は停車駅の番号）。
    time_to_next_station は遅れると0で止まるので、大きく遅れた行では値が小さめに出るが、発車時刻を過ぎていることは変わらない。
    """
    if _f(raw, "is_dwelling") < 0.5:
        return 0.0
    oi = origin_interval_remaining(raw)       # 【2026-11-21 東西線】始発駅では先行の出発＋90秒も（山形の行には無い）
    v = raw.get("sched_dep_remaining")
    if v not in (None, "") and not (isinstance(v, float) and v != v):
        try:
            v = float(v)
            return v if oi is None else max(v, oi)
        except (TypeError, ValueError):
            pass
    sec = min(max(int(_f(raw, "section", 0)), 0), len(CFG.RUNNING_TIMES) - 1)
    v = _f(raw, "time_to_next_station") - CFG.RUNNING_TIMES[sec]
    return v if oi is None else max(v, oi)


def origin_interval_remaining(raw):
    """【2026-11-21 東西線】東陽町（始発駅）に停車中、先行の東陽町の出発から最小の出発間隔（90秒）たつまでの残り[秒]（負なら過ぎている）。
    列が空（始発駅でない・先行がいない）・山形の行は None。sched_dep_remaining はこの値とダイヤの発車時刻までの残りの遅い方（発車してよい時刻）"""
    v = raw.get("origin_interval_remaining", "")
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def before_sched_dep(raw):
    """ダイヤの発車時刻より前か（停車中だけ。今発車すると早発）。"""
    return _f(raw, "is_dwelling") >= 0.5 and sched_dep_remaining(raw) > SCHED_DEP_TOL_S


def dwell_over_plan(raw):
    """発車予定（標準停車30秒の終わりとダイヤの発車時刻の遅い方）からの超過[秒]（停車中だけ）。

    早着して発車時刻まで待った列車は、発車時刻を過ぎてからを超過として数える。遅れている列車は従来の
    「標準停車からの超過」と同じ値になる。
    """
    if _f(raw, "is_dwelling") < 0.5:
        return 0.0
    return max(0.0, min(_f(raw, "dwell_elapsed") - own_std_dwell(raw), -sched_dep_remaining(raw)))


def failure_reason(raw):
    """この行（1歩進めたあと）でエピソードが失敗で終わるなら、その理由（環境の fail_reason）。そうでなければ ""（2026-10-23 v12）。"""
    v = _s(raw, "episode_result")
    return v[len(CFG.FAIL_PREFIX):] if v.startswith(CFG.FAIL_PREFIX) else ""


def failure_type(raw):
    """失敗の種類（config_ymulti.FAIL_TYPES のキー。理由の先頭で照合する。例: 「タイムオーバー（停車中）」→「タイムオーバー」）。"""
    why = failure_reason(raw)
    if not why:
        return ""
    return next((k for k in CFG.FAIL_TYPES if why.startswith(k)), "")


def _failure_features(raw):
    """失敗で終わるかと失敗の種類のone-hot（2026-10-23 v12）。失敗でない行はすべて0。"""
    kind = failure_type(raw)
    out = {"fail_end": 1.0 if failure_reason(raw) else 0.0}
    for k, (name, _desc) in CFG.FAIL_TYPES.items():
        out[name] = 1.0 if kind == k else 0.0
    return out


def _daytime_features(raw, running):
    """【2026-12-04 v30】日中の運転の特徴量（daytime・hold_start_rule・hold_start_gap）。"""
    day = 1.0 if is_daytime(raw) else 0.0
    rule, gap = 0.0, 0.0
    if not running and extract_backward_info(_s(raw, "backward_info"))[0] >= 0.5:
        th = spacing_hold_threshold(raw)
        if th is not None:
            dev = hold_deviation(raw)          # 【2026-12-11 t30】後続が取り戻せる分を足した乖離（t30 でなければ乖離そのもの）
            rule = 1.0 if dev <= -th else 0.0
            gap = max(-3.0, min(3.0, (dev + th) / 60.0))
    return {"daytime": day, "hold_start_rule": rule, "hold_start_gap": gap,
            "hold_recovery_allow": (t30_recovery_allowance(raw) / 60.0) if not running else 0.0,
            "crawl_leg_low": 1.0 if (running and t31_observed_coast() and crawl_leg_from_low(raw)) else 0.0,
            "t33_front_open": 1.0 if (running and t33_front_open(raw)) else 0.0}


def _timetable_features(raw):
    """ダイヤの発車時刻の特徴量（2026-10-20 v8）。停車中だけ値を持つ（走行中は0）。"""
    if _f(raw, "is_dwelling") < 0.5:
        return {"sched_dep_remaining": 0.0, "before_sched_dep": 0.0, "dwell_over_plan": 0.0}
    rem = sched_dep_remaining(raw)
    return {"sched_dep_remaining": float(np.clip(rem, -SCHED_DEP_CLIP_S, SCHED_DEP_CLIP_S)) / SCHED_DEP_CLIP_S,
            "before_sched_dep": 1.0 if before_sched_dep(raw) else 0.0,
            "dwell_over_plan": min(dwell_over_plan(raw), SCHED_DEP_CLIP_S) / SCHED_DEP_CLIP_S}


def _rule_features(raw):
    """ルールで決まる値（2026-10-15）。報酬NNが規則の境目を生の特徴量から切れなかったため、判定そのものを入れる。

    sawtooth_cap_rule … プロンプトのノコギリ運転の上限（rule_reward_ymulti.sawtooth_cap と同じ関数。5秒・合理的理由の除外つき）。
                        以前の hunting_score は7秒の窓で、駅手前の停止位置の調整（制動⇔惰行）まで「ノコギリらしい」としていた。
    in_std_accel / accel_end_dist … 標準運転曲線の加速区間か・加速区間の終わりからの距離。加速区間の力行0.9を
                        終わりの先まで広げて覚え、DQN が制限速度近くまで力行して早着していた。
    """
    import rule_reward_ymulti as RR          # rule_reward_ymulti がこのモジュールを読み込むので、使うときに読み込む
    running = _f(raw, "is_dwelling") < 0.5
    cap = float(RR.sawtooth_cap(raw)) if running else 1.0
    acc = 1.0 if (running and in_std_accel(raw)) else 0.0
    dist = 0.0
    if running and _s(raw, "section") not in ("", "nan", "None"):
        end = std_accel_end(_f(raw, "section", -1))
        if end > 0:
            dist = float(np.clip(_f(raw, "position") - end, -ACCEL_END_CLIP_KM, ACCEL_END_CLIP_KM)) / ACCEL_END_CLIP_KM
    out = {"sawtooth_cap_rule": cap, "in_std_accel": acc, "accel_end_dist": dist,
           "crawl_rule": 0.0, "crawl_top_gap": 0.0, "reaccel_rule": 0.0, "reaccel_low_gap": 0.0, "reaccel_top_gap": 0.0,
           "overslow_rule": 0.0, "spacing_front_rule": 0.0, "spacing_front_overstay": 0.0,
           "spacing_front_low_gap": 0.0, "spacing_front_top_gap": 0.0,
           "fc_stop_rule": 0.0, "fc_unavoidable": 0.0, "fc_cap_gap": 0.0, "fc_coast_ok": 1.0,
           "fc_band_rule": 0.0, "fc_band_low_gap": 0.0, "fc_band_top_gap": 0.0, "t32_brake_leg": 0.0, "t32_down_coast": 0.0, "t32_anti_down": 0.0,
           "approach_rule": 0.0, "approach_low_gap": 0.0, "approach_top_gap": 0.0,
           "fc_band_hold": 0.0, "fc_observed_rule": 0.0, "normal_late_rule": 0.0, "normal_late_delay": 0.0,
           "signal_follow_rule": 0.0, "signal_follow_gap": 1.0, "balance_rule": 0.0, "balance_late": 0.0, "balance_target": 0.0,
           "fc_rec_overlap": 0.0, "fc_std_risk": 0.0, "fc_band_near": 0.0, "fc_dep_catch_gap": 0.0, "coast_in_rule": 0.0,
           "limit_guard_rule": 0.0, "limit_over_rule": 0.0, "limit_guard_gap": -1.0,
           "hold_even_rule": 1.0 if (not running and RR.hold_even_case(raw)) else 0.0}
    out.update(_daytime_features(raw, running))
    out.update({k: 0.0 for k in RECOVERY_FEATURE_COLS})
    if running:
        speed = _f(raw, "current_speed")
        crawl = RR.overstay_crawl_case(raw)
        reac = RR.after_overstay_reaccel_case(raw)
        # 【2026-10-29 v15】前詰まりの加速の目安（モードは状態の mode 列か判定）
        if RR.spacing_front_case(raw) is not None:
            out["spacing_front_rule"] = 1.0
            if RR.forward_overstaying(raw):
                out["spacing_front_overstay"] = 1.0
            else:
                low, top = RR.spacing_front_band(raw)
                out["spacing_front_low_gap"] = float(np.clip((speed - low) / RULE_GAP_KMH, -1.0, 1.0))
                out["spacing_front_top_gap"] = float(np.clip((speed - top) / RULE_GAP_KMH, -1.0, 1.0))
        if crawl is not None:
            out["crawl_rule"] = 1.0
            out["crawl_top_gap"] = float(np.clip((speed - RR.crawl_top_speed(raw)) / RULE_GAP_KMH, -1.0, 1.0))
        if reac is not None:
            low, top = RR.reaccel_band(raw)
            out["reaccel_rule"] = 1.0
            out["reaccel_low_gap"] = float(np.clip((speed - low) / RULE_GAP_KMH, -1.0, 1.0))
            out["reaccel_top_gap"] = float(np.clip((speed - top) / RULE_GAP_KMH, -1.0, 1.0))
            # 【2026-11-14 v22（A）】駅の近くで惰行で駅に入る規則（再加速の規則の中で当たる）
            if "惰行で駅に入る" in reac[0]:
                out["coast_in_rule"] = 1.0
        # 【2026-10-28 v14】減速しすぎが当たるか（モードは状態の mode 列か判定。這う・再加速の判定は上の結果を使う）
        if RR.overslow_case(raw, crawl=crawl, reac=reac):
            out["overslow_rule"] = 1.0
        # 【2026-10-30 v16】駅間停車の見込みの規則・先行の発車後の駅接近の目安
        st = RR.fc_state(raw)
        if st is not None and st[0] and st[1]:
            cap = st[2]
            out["fc_stop_rule"] = 1.0
            if cap is None or cap <= CFG.FC_UNAVOIDABLE_CAP_KMH:
                out["fc_unavoidable"] = 1.0
            else:
                out["fc_cap_gap"] = float(np.clip((speed - cap) / RULE_GAP_KMH, -1.0, 1.0))
                out["fc_coast_ok"] = 1.0 if _f(raw, "fc_coast_ok_max", 1.0) >= 0.5 else 0.0
        fc = RR.forecast_case(raw)
        # 【2026-11-02 v17】帯の中で先行の突発的な遅延を観測したときは帯の規則ではない（惰行・這う規則）
        obs = RR.observed_delay_case(raw) if fc is not None else None
        if obs is not None:
            out["fc_observed_rule"] = 1.0
        elif fc is not None and out["fc_unavoidable"] < 0.5:
            low, top = RR.fc_band(raw)
            out["fc_band_rule"] = 1.0
            out["fc_band_low_gap"] = float(np.clip((speed - low) / RULE_GAP_KMH, -1.0, 1.0))
            out["fc_band_top_gap"] = float(np.clip((speed - top) / RULE_GAP_KMH, -1.0, 1.0))
            # 【2026-12-15 t32（東西線だけ）】急な下りの帯の局面（規則の局面の名前で見分ける）
            if "下端まで制動を続けてから惰行に移る" in fc[0]:
                out["t32_brake_leg"] = 1.0
            elif "急な下りなので惰行で上がる" in fc[0] or "（急な下り。惰行で上端まで上がる）" in fc[0]:
                out["t32_down_coast"] = 1.0
        on, _bl, _bt, risk = RR.band_state(raw)
        if on and not risk:
            out["fc_band_hold"] = 1.0
        # 【2026-12-15 t32（東西線だけ）】駅間停車防止の表（帯でないとき）・急な下りで上限より遅い（力行しない）
        if RR.t32_anti_down_case(raw) is not None:
            out["t32_anti_down"] = 1.0
        # 【2026-11-14 v22】遅れているときの見込み・重なる局面・帯の上端の目標・発車の見込みと停止限界に着く見込みの差
        import stop_forecast_ymulti as SF
        if st is not None and st[0]:
            out["fc_std_risk"] = 1.0 if SF.std_risk(raw) else 0.0
            out["fc_rec_overlap"] = 1.0 if SF.rec_overlap(raw) else 0.0
            out["fc_band_near"] = 1.0 if SF.band_target_top(raw) < CFG.FC_BAND_TOP_KMH - 1e-9 else 0.0
            gap = fc_dep_catch_gap(raw)
            out["fc_dep_catch_gap"] = -1.0 if gap is None else float(np.clip(gap / FC_DEP_REACH_CLIP_S, -1.0, 1.0))
        if RR.approach_case(raw) is not None:
            out["approach_rule"] = 1.0
            out["approach_low_gap"] = float(np.clip((speed - CFG.APPROACH_LOW_KMH) / RULE_GAP_KMH, -1.0, 1.0))
            out["approach_top_gap"] = float(np.clip((speed - CFG.APPROACH_TOP_KMH) / RULE_GAP_KMH, -1.0, 1.0))
        # 【2026-11-04 v19】通常運転で定刻に遅れそうなときの惰行（判定と、今惰行したときの次駅の遅れ）
        mode = raw.get("mode") or decide_mode(raw)
        if (RR._effective_mode(raw, mode) == "normal"
                and _s(raw, "phase").startswith(("巡航", "次駅への減速"))):
            # 【2026-11-05 v20】規則と同じく、判断の時点（1歩前）から惰行を続けたときの見込みで数える（v19 は記録の値〔1歩後〕）
            late = RR.projected_coast_delay_pre(raw) - RR.normal_late_target(raw)
            out["normal_late_delay"] = 1.0 if late == float("inf") else float(np.clip(late / NORMAL_LATE_DELAY_CLIP_S, -1.0, 1.0))
            if RR.normal_late_coast_case(raw, mode) is not None:
                out["normal_late_rule"] = 1.0
        # 【2026-11-05 v20】信号に従って減速する（案B）・到着間隔がそろう着時刻より早く着かない（案C）
        if RR.signal_lowered(raw):
            gap = _f(raw, "signal_speed") - RR.pre_step_speed(raw)
            out["signal_follow_gap"] = float(np.clip(gap / CFG.SIGNAL_REPOWER_KMH, -1.0, 1.0))
        tgt = recovery_target_delay(raw)
        out["balance_target"] = float(np.clip(tgt / BALANCE_TARGET_CLIP_S, 0.0, 1.0))
        # 【2026-12-17 t33】t33 の局面は案C を当てない（rule_reward_ymulti.balance_case が None）ので、案C の見込みの列も0のまま
        if (tgt >= CFG.BALANCE_MIN_TARGET_S and RR._effective_mode(raw, mode) in ("normal", "spacing")
                and _s(raw, "phase").startswith(("巡航", "次駅への減速")) and not t33_front_open(raw)):
            late = RR.projected_coast_delay_pre(raw) - tgt
            out["balance_late"] = 1.0 if late == float("inf") else float(np.clip(late / NORMAL_LATE_DELAY_CLIP_S, -1.0, 1.0))
        # 【2026-11-07】遅延回復の局面（プロンプトが遅延回復の判定を示す行と同じ条件: 走行中・遅延回復が成立・次駅への減速フェーズでない）
        if ("delay_recovery" in [m[0] for m in active_modes(raw)]
                and not _s(raw, "phase").startswith("次駅への減速")):
            out.update(_recovery_features(raw, RR))
        later = ("fc_band_rule", "fc_band_low_gap", "fc_band_top_gap", "t32_brake_leg", "t32_down_coast", "t32_anti_down", "fc_observed_rule", "crawl_rule", "crawl_top_gap",
                 "reaccel_rule", "reaccel_low_gap", "reaccel_top_gap", "approach_rule", "approach_low_gap", "approach_top_gap",
                 "spacing_front_rule", "spacing_front_overstay", "spacing_front_low_gap", "spacing_front_top_gap",
                 "overslow_rule", "normal_late_rule")
        if RR.signal_follow_case(raw) is not None:
            out["signal_follow_rule"] = 1.0
            for k in later + RECOVERY_FEATURE_COLS:
                out[k] = 0.0
        elif RR.balance_case(raw, mode) is not None:
            out["balance_rule"] = 1.0
            for k in later[9:]:          # 駅接近の目安・前詰まりの目安・減速しすぎ・定刻に遅れそうなときの惰行（案C より後の規則）
                out[k] = 0.0
        # 【2026-11-24 v27】制限速度を超えないための制動・制限速度の超過（山形の行。判断した時点の状態で判定）
        if RR.yamagata_row(raw):
            bound, _pat = RR.limit_guard_bound(raw)
            if bound > 0.0:
                out["limit_guard_gap"] = float(np.clip((RR.coast_next_speed(raw) - bound) / LIMIT_GAP_KMH, -1.0, 1.0))
            over = RR.limit_over_case(raw) is not None
            guard = (not over) and RR.limit_guard_case(raw) is not None
            if over or guard:
                out["limit_over_rule" if over else "limit_guard_rule"] = 1.0
                for k in later + RECOVERY_FEATURE_COLS + ("signal_follow_rule", "balance_rule"):
                    out[k + PRE_V27_SUFFIX] = out[k]     # v27 の列を持たない報酬NN（今の本番ほか）には0にする前の値を渡す（state_vector）
                    out[k] = 0.0
    return out


FC_DEP_REACH_CLIP_S = 60.0       # 【v22】発車の見込みと停止限界に着く見込みの差を割る値


def fc_dep_catch_gap(raw):
    """【2026-11-14 v22】先行が自列車の次駅を発車する見込み（fc_dep_nom）− 自列車が先行に追いつく（初めて CBTC に制動させられる）見込み[s]。
    遅れていて遅延回復の規則どおりの走りで見込む行（fc_rec_on）はその走り（fc_catch_rec）、それ以外は標準運転（fc_catch_std）。
    正＝先行が発車する前に追いつく（そのあと抑えられる）。追いつかない・先行が塞いでいない・見込みが無い行は None。"""
    dep = raw.get("fc_dep_nom") if hasattr(raw, "get") else None
    rec = _f(raw, "fc_rec_on") >= 0.5
    key = "fc_catch_rec" if rec else "fc_catch_std"
    catch = raw.get(key) if hasattr(raw, "get") else None
    try:
        dep, catch = float(dep), float(catch)
    except (TypeError, ValueError):
        return None
    if dep != dep or catch != catch or dep <= 0.0:
        return None
    # 抑えられる見込み（止められるか、信号に FC_HOLD_TOL_S 秒を超えて抑えられる）のときだけ「追いつく」とする（触れるだけなら追いつかない扱い）
    import config_ymulti as CFG0
    tol = CFG0.FC_HOLD_TOL_S + 1e-9
    risky = ((_f(raw, "fc_stop_max") > 0.0 or _f(raw, "fc_held_max") > tol) if rec
             else (_f(raw, "fc_stop_nom") > 0.0 or _f(raw, "fc_held_nom") > tol))
    if not risky:
        return None
    return dep - catch


def fc_dep_reach_gap(raw):
    """【2026-11-14 v22】先行が自列車の次駅を発車する見込み（fc_dep_nom）− 自列車が停止限界の位置（駅の CBTC_HEAD_MARGIN_KM 手前）に着く見込み[s]。
    遅れていて遅延回復の規則どおりの走りで見込む行（fc_rec_on）はその走りの着（fc_reach_rec）、それ以外は標準運転（fc_reach_std）。
    正＝先行が発車する前に停止限界に着く（追いついて信号に抑えられるか駅間で止まる）。先行が塞いでいない・見込みが無い行は None。"""
    dep = raw.get("fc_dep_nom") if hasattr(raw, "get") else None
    key = "fc_reach_rec" if _f(raw, "fc_rec_on") >= 0.5 else "fc_reach_std"
    reach = raw.get(key) if hasattr(raw, "get") else None
    try:
        dep, reach = float(dep), float(reach)
    except (TypeError, ValueError):
        return None
    if dep != dep or reach != reach or dep <= 0.0:
        return None
    return dep - reach


# 【2026-11-07】遅延回復の局面の特徴量（_rule_features が値を入れる）。局面の名前（rule_reward_ymulti.delay_recovery_case が返す文）→ 列
RECOVERY_FEATURE_COLS = ("recovery_rule", "recovery_no_accel", "recovery_not_reached", "recovery_below_band", "recovery_band_down",
                         "recovery_band_steep", "recovery_repower", "recovery_topcoast", "recovery_band_accel", "recovery_band_coast",
                         "recovery_at_ceiling", "recovery_coast_late", "recovery_ceiling_gap", "recovery_req_gap",
                         # 【2026-11-20 v25】急な下り（−10‰ 以上）の抑速（rule_reward_ymulti.steep_down_case）
                         "recovery_steep_brake", "recovery_steep_slowing", "recovery_steep_coast", "recovery_steep_exit")
_RECOVERY_CASE_KEYS = (("急な下りの抑速・制限速度の手前", "recovery_steep_brake"), ("まで落としている途中", "recovery_steep_slowing"),
                       ("以上で惰行（勾配", "recovery_steep_coast"), ("急な下りを出た直後", "recovery_steep_exit"),
                       ("加速は不要", "recovery_no_accel"), ("届いていない", "recovery_not_reached"), ("維持帯より遅い", "recovery_below_band"),
                       ("維持帯の中・下り勾配", "recovery_band_down"), ("急な上り勾配", "recovery_band_steep"),
                       ("再力行した直後", "recovery_repower"), ("惰行に移った直後", "recovery_topcoast"),
                       ("加速している途中", "recovery_band_accel"), ("惰行している途中", "recovery_band_coast"),
                       ("ぎりぎりまで出ている", "recovery_at_ceiling"), ("維持帯の中", "recovery_band_accel"))
RECOVERY_GAP_KMH = 20.0          # 天井との差を割る値
RECOVERY_LATE_CLIP_S = 20.0      # 今惰行したときの遅れを割る値


def recovery_case_key(case_name):
    """遅延回復の局面の名前 → 特徴量の列名（どれにも当たらなければ None）。"""
    for key, col in _RECOVERY_CASE_KEYS:
        if key in case_name:
            return col
    return None


def _recovery_features(raw, RR):
    """遅延回復の局面の特徴量（rule_reward_ymulti.delay_recovery_case と同じ判定・同じ値で作る）。"""
    out = {k: 0.0 for k in RECOVERY_FEATURE_COLS}
    case, _vals = RR.delay_recovery_case(raw)
    out["recovery_rule"] = 1.0
    col = recovery_case_key(case)
    if col is not None:
        out[col] = 1.0
    tgt = recovery_target_delay(raw)
    late = RR.projected_coast_delay(raw) - tgt
    out["recovery_coast_late"] = 1.0 if late == float("inf") else float(np.clip(late / RECOVERY_LATE_CLIP_S, -1.0, 1.0))
    ceil = RR.recovery_ceiling(raw)
    out["recovery_ceiling_gap"] = float(np.clip((_f(raw, "current_speed") - ceil) / RECOVERY_GAP_KMH, -1.0, 1.0))
    out["recovery_req_gap"] = float(np.clip((RR.recovery_required_speed(raw) - ceil) / RECOVERY_GAP_KMH, -1.0, 1.0))
    return out


def state_vector(raw, cols=None):
    """生の状態辞書 → 特徴量の1次元 np.array（float32）。推論用。

    cols を渡すとその並びで取り出す（旧世代のモデルはマニフェストの並びで使う。既定は今の STATE_FEATURE_COLS）。
    """
    feats = engineer_features(raw)
    cols = cols or STATE_FEATURE_COLS
    if V27_MARK_COL not in cols:
        # 【2026-11-24 v27】v27 の列を持たない報酬NN（今の本番・東西線ほか）には、v27 が当たる行で0にした列の元の値を渡す（予測が v27 の前と同じ）
        return np.array([feats.get(c + PRE_V27_SUFFIX, feats[c]) for c in cols], dtype=np.float32)
    return np.array([feats[c] for c in cols], dtype=np.float32)


def build_state_matrix(df, cols=None):
    """pandas DataFrame → (X[N, 列数], 列名)。学習用。cols を渡すとその並びで取り出す。"""
    import pandas as pd
    cols = list(cols or STATE_FEATURE_COLS)
    feats = df.apply(lambda row: engineer_features(row.to_dict()), axis=1)
    feat_df = pd.DataFrame(list(feats))
    if V27_MARK_COL not in cols:
        # 【2026-11-24 v27】v27 の列を持たない並びには、v27 が当たる行で0にした列の元の値を入れる（state_vector と同じ）
        for c in cols:
            pc = c + PRE_V27_SUFFIX
            if pc in feat_df.columns:
                feat_df[c] = feat_df[pc].where(feat_df[pc].notna(), feat_df[c])
    X = feat_df[cols].values.astype(np.float32)
    return X, cols


# =============================================================================
# 運転モードの判定（ルール・プロンプトと実行時で完全一致させる）
# =============================================================================
# 遅延回復の判定閾値[km/h]（既存 direct_reward_predictor2 と同じ考え方）
DELAY_RECOVERY_PIN_TOL = 0.5
CBTC_MARGIN_FOR_RECOVERY = 5.0
# 【2026-09-11 追加・設計メモ §10.14】遅延回復モードの発火条件を実遅延ベースに変える。
# 旧条件 `speed_limit − required_speed ≦ 0.5`（＝required_speedが制限速度に飽和）は、
# required_speed が「残り時間で残り距離を走り切る巡航速度」であるため
# **駅に近づくと remaining_time が小さくなって構造的に必ず飽和する**。
# 実測（run 20260911151610 cycle9900・先行も遅延も無いケース）で
#   区間0: 481行中260行が delay_recovery（駅手前296mから発火・平均残距離52m）
#   区間1: 173行中169行が delay_recovery（delay=0.0 の発車直後から発火）
# となり、「力行の継続を高く評価」が駅の直前まで効いて**蚕桑を54km/hで通過**していた。
DELAY_RECOVERY_MIN_DELAY = 10.0   # 実遅延がこれ以上のときだけ遅延回復とみなす[秒]
# 駅間停車防止の判定: 機外停車回避の加速上限が定時必要速度より明確に低い＝先行が塞いでいる
ANTI_MID_STOP_TOL = 1.0


def recovery_target_delay(raw):
    """遅延回復で取り戻す目標の遅れ[秒]（【2026-11-04 v18】利用者の判断・設計メモ §10.78）。

    利用者の判断（11/04、後ろが詰まっている場合）: 自列車に遅延が無ければ標準運転曲線に従う／数十秒の遅延があり、先行が遅延せず走っていれば
    遅延回復を行う／いずれの列車にも遅延等が生じていれば、到着間隔をなるべく一定に保つことを優先する（標準運転間隔が広がりすぎないことが望ましい）。
    遅れを d 秒取り戻すと、先行との間隔は d 秒縮み後続との間隔は d 秒開くので、乖離（headway_deviation。正＝後ろが詰まっている）は約 2d 秒負の側へ動く。
    前後の到着間隔がそろう（乖離が0になる）のは d＝乖離÷2 のときなので、取り戻す目標の遅れは max(0, 自列車の遅れ − 乖離÷2)。
    先行・後続が定時なら乖離はほぼ 2×自列車の遅れで目標は0（定刻まで取り戻す）。先行も遅れていれば、先行の遅れの半分ほど遅れて着くところで止める
    （取り戻しすぎると先行に詰まる）。後続も遅れていれば、その半分ほど遅れて着くところで止める（後ろが開きすぎる）。
    自列車の走り方ではこの値は変わらない（取り戻すと遅れと乖離÷2 が同じだけ減る）ので、取り戻している途中で目標が動かない。
    後続がいなければ0（v17 までと同じく定刻まで）。v12 の「遅れをすべて取り戻したときの乖離の見込みが −45秒より負なら取り戻さない」を置き換える。"""
    if extract_backward_info(_s(raw, "backward_info"))[0] < 0.5:
        return 0.0
    if daytime_run_target() == "0" and is_daytime(raw):
        return 0.0          # 【2026-12-04 日中の規則の下書き】日中は走行中に到着間隔をそろえない（定刻まで取り戻す。間隔の調整は駅で行う）
    return max(0.0, _f(raw, "total_delay") - _f(raw, "headway_deviation") / 2.0)


def recovery_needed(raw):
    """取り戻す遅れ（自列車の遅れ − 目標の遅れ）が遅延回復の下限（DELAY_RECOVERY_MIN_DELAY＝10秒）以上か（v18）。"""
    return _f(raw, "total_delay") - recovery_target_delay(raw) >= DELAY_RECOVERY_MIN_DELAY


def is_daytime(raw):
    """【2026-12-04 日中の規則の下書き・設計図 §18.22】予定の運転間隔（planned_interval。無ければ standard_headway）が CFG.DAYTIME_HEADWAY_S 秒以上なら日中
    （山形だけ・0 なら使わない）。"""
    hw = float(getattr(CFG, "DAYTIME_HEADWAY_S", 0.0) or 0.0)
    if hw <= 0.0 or CFG.LINE == "tozai":
        return False
    # マルチのシミュレータの行は予定の運転間隔（planned_interval）で決める（standard_headway は先行が遅れて出ると小さくなる）。無い行は standard_headway
    pi = _f(raw, "planned_interval", 0.0)
    return (pi if pi > 0.0 else _f(raw, "standard_headway")) >= hw


def daytime_run_target():
    """日中の走行中に到着間隔がそろう着時刻をどこまで使うか（CFG.DAYTIME_RUN_TARGET。"1"＝全部・"0"＝使わない・"rec"＝取り戻すかどうかにだけ）。"""
    v = str(getattr(CFG, "DAYTIME_RUN_TARGET", "1"))
    return v if v in ("1", "0", "rec") else "1"


def t30_hold_front():
    """【2026-12-11 t30（東西線だけ）・利用者の判断「P3 を採用」】駅の間隔調整を、遅れた列車の回復運転を考えて前の列車が行う版か（CFG.T30_HOLD_FRONT）。"""
    return bool(getattr(CFG, "T30_HOLD_FRONT", False)) and CFG.LINE == "tozai"


def t33_run_on_schedule():
    """【2026-12-17 t33（東西線だけ）・利用者の判断「案1」】走行中は後ろが空いていても遅く走って間隔を均さず、間隔の調整は駅で行う版か
    （CFG.T33_RUN_ON_SCHEDULE。既定は入れない＝YMULTI_T33=1 で入れる）。"""
    return bool(getattr(CFG, "T33_RUN_ON_SCHEDULE", False)) and CFG.LINE == "tozai"


def t33_front_open(raw):
    """t33 が当たる走行中の行か: 走行中・後続がいて乖離が負（前が詰まり後ろが空いている）。この局面では、先行に抑えられる見込み
    （駅間停車防止）が無ければ間隔調整モードを示さず（active_modes）、通常運転の目標の着時刻を今の遅れより遅くしない（run_target_delay）。"""
    if not t33_run_on_schedule() or _f(raw, "is_dwelling") >= 0.5:
        return False
    if extract_backward_info(_s(raw, "backward_info"))[0] < 0.5:
        return False
    return _f(raw, "headway_deviation") < 0.0


def run_target_delay(raw):
    """走行中の通常運転で比べる目標の遅れ[秒]（v19 の定刻に遅れそうなときの惰行が使う）。ふだんは v18 の取り戻す目標（recovery_target_delay）。
    【2026-12-17 t33】t33 の局面（t33_front_open）では今の遅れより遅い目標を使わない（走りながら遅れを増やして後ろとの間隔を均さない）。"""
    tgt = recovery_target_delay(raw)
    if t33_front_open(raw):
        tgt = min(tgt, max(_f(raw, "total_delay"), 0.0))
    return tgt


def t31_observed_coast():
    """【2026-12-14 t31（東西線だけ）・利用者の判断】延びを観測した時点で加速していた列車は力行をやめて惰行する版か（CFG.T31_OBSERVED_COAST）。"""
    return bool(getattr(CFG, "T31_OBSERVED_COAST", False)) and CFG.LINE == "tozai"


def power_leg_start_speed(raw):
    """【2026-12-14 t31】今の力行（1歩前のノッチが力行の脚）を始めたときの速度の見積もり[km/h]。1歩前のノッチが力行でなければ None。

    状態は1歩進めたあとに記録する。続けた行は継続時間から1歩を引いた秒、切り替えた直後の行は直前のノッチの継続時間を、1歩前の速度
    （この行のノッチの1秒ぶんの加速度を引いた速度）から力行の加速度（今の位置・速度の値）で引き戻す。勾配が途中で変わると数km/h ずれる。"""
    notch = _s(raw, "current_notch")[:2]
    ht = _f(raw, "holding_time")
    just = ht <= 1.0 + 1e-6
    leg = _s(raw, "prev_notch")[:2] if just else notch
    if leg != "力行":
        return None
    dur = _f(raw, "prev_notch_duration") if just else ht - 1.0
    p_acc = _f(raw, "power_accel")
    acc = p_acc if notch == "力行" else (_f(raw, "coast_accel") if notch == "惰行" else -2.5)
    pre = _f(raw, "current_speed") - acc * 1.0
    return pre - max(dur, 0.0) * max(p_acc, 0.3)


def crawl_leg_from_low(raw):
    """【2026-12-14 t31】今の力行が「這うための力行」（5km/h 以下から力行し直した・駅を発車した）か。"""
    v0 = power_leg_start_speed(raw)
    return v0 is not None and v0 <= float(getattr(CFG, "T31_CRAWL_LEG_START_KMH", 8.0))


_SECTION_SLACK = {}


def section_slack(k):
    """区間 k の余裕時分[秒]（標準運転時分 − 最短の運転時分。最短は環境の時刻表の観測 80 と同じ見積もり＝required_speed の simulate_trip）。"""
    k = int(k)
    if k < 0 or k >= len(CFG.RUNNING_TIMES):
        return 0.0
    key = (CFG.ROUTE, k)
    if key not in _SECTION_SLACK:
        import required_speed_ymulti as rsm
        pos = CFG.station_positions()
        rt = float(CFG.RUNNING_TIMES[k])
        try:
            t, _d, ok = rsm.simulate_trip(0.0, float(getattr(CFG, "TT_OBS_FAST_KMH", 200.0)), pos[k], pos[k + 1])
            tmin = float(t) if ok else rt
        except Exception:
            tmin = rt
        _SECTION_SLACK[key] = max(0.0, rt - tmin)
    return _SECTION_SLACK[key]


def t30_recovery_allowance(raw):
    """【2026-12-11 t30】駅に停車中の列車から見て、後続（遅れた列車）が自列車の駅に着くまでに取り戻せる見込みの秒
    ＝ min(後続の遅れ, 後続が走る区間〔自列車の駅の手前の区間〕の余裕時分)。t30 でない・走行中・後続なしは0。"""
    if not t30_hold_front() or _f(raw, "is_dwelling") < 0.5:
        return 0.0
    if "後続列車なし" in _s(raw, "backward_info"):
        return 0.0
    bd = max(0.0, _f(raw, "backward_train_delay"))
    st = int(_f(raw, "section", 0.0))
    return float(min(bd, section_slack(st - 1))) if st >= 1 else 0.0


def hold_deviation(raw):
    """駅で留まるかを決める乖離[秒]（負＝前が詰まり後ろが開いている）。t30 では後続が取り戻せる分（t30_recovery_allowance）を足す。ほかは乖離そのもの。"""
    return _f(raw, "headway_deviation") + t30_recovery_allowance(raw)


def spacing_hold_threshold(raw):
    """駅で間隔調整のために留まり始める乖離[秒]（今は CFG.SPACING_HOLD_DEVIATION_S＝60秒。日中は CFG.DAYTIME_HOLD_DEVIATION_S。
    日中に留まらない設定〔0 以下か 10000 以上〕なら None）。"""
    if not is_daytime(raw):
        if t30_hold_front():
            return float(CFG.T30_HOLD_DEVIATION_S)     # 【2026-12-11 t30・東西線】前の列車は −30秒から留まる
        return CFG.SPACING_HOLD_DEVIATION_S
    h = float(getattr(CFG, "DAYTIME_HOLD_DEVIATION_S", CFG.SPACING_HOLD_DEVIATION_S))
    return None if (h <= 0.0 or h >= 1e4) else h


def _v29_overlap_band():
    """【2026-11-27 v29】駅間停車防止と遅延回復が重なる局面で帯を優先するか（山形だけ・CFG.V29_OVERLAP_BAND）。"""
    # 【2026-12-04 t28】東西線も当てる（CFG.T28_PORT_V28_V29。t27 までは山形だけ）
    return bool(getattr(CFG, "V29_OVERLAP_BAND", False)) and (CFG.LINE != "tozai" or bool(getattr(CFG, "T28_PORT_V28_V29", False)))


def decide_mode(raw):
    """生の状態辞書 → 運転モード文字列（成立するモードのうち最優先の1つ）。

    判定の本体は `active_modes()` にある。**プロンプトは重複を明示して
    LLMに優先を判断させる**ため列挙が必要で、両者が別実装だと条件が食い違う
    （実測で、先行までの距離が負の状態で列挙側は先行ありと見なすのに
    こちらは見なさず、提示モードと mode 列が矛盾した）。
    """
    return active_modes(raw)[0][0]


def active_modes(raw):
    """成立している運転モードを**優先順に列挙する**。要素は (キー, 和文, 根拠の並び)。

    **ルールで決定的に決める**。既存版はモードNNのargmaxを併用していたが、条件が成立し続ける
    区間でも normal ↔ delay_recovery が反転する問題が実測されている
    （`direct_reward_predictor2._infer_mode` のコメント参照）。本系統ではモードNNを持たず、
    プロンプトに書くモード定義とこの関数を1対1で対応させる。

    優先順位: 駅停車中 ＞ 駅間停車防止 ＞ 間隔調整 ＞ 遅延回復 ＞ 通常運転

    【2026-10-30 v16・利用者の判断】①駅間停車防止は駅間停車の見込み（stop_forecast_ymulti）で決める（先行が次駅を塞いでいて、停車が
    突発的な遅延の上限まで延びたら標準運転では駅間で止められる見込み）。v15 までの「先行クリア残の見込みで定時どおり走ると追いつく」は使わない
    （先行の発車後の加速を遅く見積もり、走っている先行も駅に止まっているとみなすので空振りが多かった。§10.68）②先行が次駅を発車したあと、
    後続がいて乖離が −45〜0秒・駅まで600m 以内の巡航（駅接近の目安が当たる局面）は間隔調整モードにする（遅延回復・通常運転にしない。
    LLM は表示されたモードの考え方で評価し、遅延回復と示すと後続を考えなかった。§10.71）
    """
    import stop_forecast_ymulti as SF          # v15 までの行は v16 の形に直す（fc_* の列・見込みの上限）
    SF.upgrade_row_v16(raw)
    if _f(raw, "is_dwelling") >= 0.5:
        return [("hold_at_station", "駅停車中の発車判断", [])]

    # 駅に停止した瞬間（停車完了フェーズ）は停止位置精度だけを見る局面であり、
    # 先行列車や遅延の状況でモードを振り分ける意味がない。normal に固定する。
    # （放置すると停止中で signal_speed が下がっている行が anti_mid_stop になり、
    #   モードone-hotが学習を濁らせる）
    if _s(raw, "phase") == "駅停車完了（速度0km/h）":
        return [("normal", "通常運転（停止位置精度のみを見る）", [])]

    required = _f(raw, "required_speed")
    target_ns = _f(raw, "target_speed_no_stop", required)
    clear_remaining = _f(raw, "forward_clear_remaining_time")
    limit = _f(raw, "speed_limit")
    signal = _f(raw, "signal_speed")

    # 指令交信で「次駅に先行が長時間停車する」と分かっている場合も駅間停車防止。
    #
    # 【2026-09-29 修正】**先行クリア残時間が 0 の行を除外する**。
    # 旧実装はクリア残時間を見ていなかったため、先行が既に次駅を発車していても
    # 指令だけで発火していた。実測でこの経路単独の誤発火が 446 行あり、
    # **先行までの距離は中央値 1,908m・信号現示は 70km/h（開通）**という、
    # まったく塞がれていない状態だった（平均ラベルも 0.268 と不当に低い）。
    # プロンプト自身も「先行クリア残時間が 0 なら指令が出ていても先行は既に
    # 運転を再開している」と規定しており、この発火は規定に反する。
    # なお信号現示の低下による発火（後段）はクリア残 0 でも先行までが中央値 113m と
    # 物理的に近く正しいので、そちらには条件を足さない。
    out = []
    ev = []
    dtype = _s(raw, "dispatch_type") or "none"
    if (dtype in CFG.DISPATCH_TYPES and CFG.DISPATCH_TYPES[dtype]["hold_recommended"]
            and _f(raw, "dispatch_station_ahead", -1.0) == 1.0
            and clear_remaining > 0.0):
        ev.append(f"指令「{_s(raw, 'dispatch_info')}」により先行が次駅に長時間停車する")

    # 駅間停車防止: 先行が塞いでいて、停車が延びたら標準運転では駅間で止められる見込み（【2026-10-30 v16】駅間停車の見込みで決める。
    # v15 までは「先行クリア残の見込みで定時どおり走ると追いつく」〔target_speed_no_stop < required_speed − 1km/h〕だった）
    fcs = SF.fc_state(raw)
    band_on = SF.band_from_raw(raw)[0]
    overlap = SF.rec_overlap(raw)
    if fcs is not None and fcs[0] and fcs[1]:
        # 【2026-11-01 v17】止められる見込みに加え、信号（CBTC）に抑えられる見込みでも成立する
        # 【2026-11-05 v20】見込みは所定（30秒・遅れていれば45秒・指令の時間）＋観測した延び（v19 までは延びたら＝最大60秒）
        # 【2026-11-14 v22】遅れていて遅延回復が要るときは、遅延回復の規則どおりの走りで見込む（標準運転では追いつかないなら遅延回復と重なる）
        if overlap:
            ev.insert(0, "駅間停車の見込み: 先行の次駅での停車の見込み（所定。延びを観測したら観測した延びを含む）で、遅れを取り戻すために"
                         "遅延回復の規則どおりに走る（天井−1.5km/h まで加速）と先行に追いつき、停止限界で止められるか信号に抑えられる"
                         f"（止められる {_f(raw, 'fc_stop_max'):.0f}秒・抑えられる {_f(raw, 'fc_held_max'):.0f}秒）。標準運転（v_std）なら追いつかない"
                         + ("。**遅れの取り戻しより駅間停車防止（団子運転の帯）を優先する**（駅間で止まったり信号に抑えられたりするのを避ける。"
                            "後続も同じように走り、間隔がそろわなければ駅で調整する）" if _v29_overlap_band() else "（遅延回復と重なる）"))
        elif SF.std_risk(raw):
            ev.insert(0, "駅間停車の見込み: 先行の次駅での停車の見込み（所定。延びを観測したら観測した延びを含む）で、標準運転でも先行に追いつき、"
                         "停止限界で止められるか信号に抑えられる"
                         f"（止められる {_f(raw, 'fc_stop_nom'):.0f}秒・抑えられる {_f(raw, 'fc_held_nom'):.0f}秒）")
        else:
            ev.insert(0, "駅間停車の見込み: 先行の次駅での停車の見込み（所定。延びを観測したら観測した延びを含む）で、標準運転では先行に追いつき、"
                         "停止限界で止められるか信号に抑えられる"
                         f"（止められる {_f(raw, 'fc_stop_max'):.0f}秒・抑えられる {_f(raw, 'fc_held_max'):.0f}秒）")
    elif band_on and SF.dispatch_go_band(raw):
        # 【2026-11-16 v24・利用者の判断】「出発してよい」と判断した指令で出発したあと、先行がまだ当該駅を発車していなければ帯で走る
        ev.insert(0, f"指令「{_s(raw, 'dispatch_info')}」（指令の内容に対する判断は \"出発してよい\"）で出発したあと: 先行はまだ当該駅"
                     "（自列車の次駅）を発車していない。運転再開までの時間は分からないので、先行が当該駅を発車するまで団子運転の帯で走る"
                     "（今の見込みでは抑えられない）")
    elif band_on:
        # 【2026-11-02 v17・利用者の判断〔案1〕】帯は先行が次駅を発車するまで続ける（今の見込みでは抑えられなくても駅間停車防止のまま）
        ev.insert(0, "団子運転の帯を続けている: 先行はまだ自列車の次駅を発車していない（今の見込みでは抑えられないが、"
                     "先行が次駅を発車するまでは帯を続ける）")
    if band_on:
        import rule_reward_ymulti as RR0          # rule_reward_ymulti がこのモジュールを読み込むので、使うときに読み込む
        over_s = max(_f(raw, 'forward_dwell_elapsed') - fwd_base_dwell(raw), 0.0)
        if RR0.observed_coast_applies(raw):
            ev.insert(1, "先行の突発的な遅延を観測: 先行は自列車の次駅で標準停車30秒を過ぎても止まっている"
                         f"（{over_s:.0f}秒超過）。その時点で惰行し、"
                         "追いついたら CBTC の信号に従って停止限界で止まる")
        elif RR0.go_band_waiting(raw):
            # 【2026-11-16 v24】指令で出発したあとの帯: 延びを観測しても、見込みで抑えられるようになるまで帯を続ける
            ev.insert(1, f"先行は当該駅で標準停車30秒を過ぎても止まっている（{over_s:.0f}秒超過）が、今の見込みではまだ追いつかない"
                         "（抑えられない）。見込みが「抑えられる」に変わるまでは帯を続ける")
    # 先行に迫ってCBTC現示が大きく下がっている場合も駅間停車防止
    f_exist, _f_dist, _f_speed = extract_forward_info(_s(raw, "forward_info"))
    if f_exist >= 0.5 and limit > 0.0 and signal < limit - 10.0:
        ev.append(f"先行に迫って信号現示が {signal:.0f} km/h まで下がっている")
    if ev:
        out.append(("anti_mid_stop", "駅間停車防止（機外停車を避けるため速度を抑える）", ev))

    # 間隔調整: 後続列車がいて、前後の車間の偏りが標準状態から大きく外れている。
    # 乖離は `headway_table_ymulti.HeadwayTable.deviation()` が算出済みの値をそのまま使う
    # （位置によって標準の偏りが −134〜+20 秒と変わるため、生の差では判定できない）。
    b_exist, _b_dist, _b_speed = extract_backward_info(_s(raw, "backward_info"))
    dev = _f(raw, "headway_deviation")
    # 【2026-11-04 v18・利用者の判断】後ろが詰まっている（乖離が正）ときは、自列車の遅れで決める: 遅れが無ければ通常運転（標準運転曲線に従う）、
    # 遅れていて取り戻せる（先行に抑えられていない・次駅への減速フェーズでない）なら遅延回復（取り戻すのは到着間隔がそろうところまで・
    # recovery_target_delay）。どちらでも間隔調整は示さない（LLM は示されたモードの考え方で評価する。§10.71・§10.74）。
    # 遅れていても取り戻せないとき（先行の信号に抑えられている・減速フェーズ）だけ、v17 までどおり間隔調整（遅れずに走る）を示す
    late_now = _f(raw, "total_delay") >= DELAY_RECOVERY_MIN_DELAY
    cbtc_free_now = (signal >= limit - CBTC_MARGIN_FOR_RECOVERY) if limit > 0.0 else True
    can_recover = (late_now and cbtc_free_now and not _s(raw, "phase").startswith("次駅への減速")
                   and recovery_needed(raw))
    # 【2026-12-04 日中の規則の下書き】日中（is_daytime）は走行中の間隔調整モードを示さない（間隔の調整は駅で行う）
    # 【2026-12-17 t33（東西線だけ）】乖離が負でも、先行に抑えられる見込み（駅間停車防止）が無ければ間隔調整モードを示さない（通常運転で
    # 標準運転曲線に従い、間隔の調整は駅の発車判断〔t30〕で行う）
    t33_skip = dev < 0 and t33_front_open(raw) and not any(m[0] == "anti_mid_stop" for m in out)
    if (b_exist >= 0.5 and abs(dev) >= CFG.SPACING_DEVIATION_S and (dev < 0 or (late_now and not can_recover))
            and not is_daytime(raw) and not t33_skip):
        hf, hb = _f(raw, "headway_forward"), _f(raw, "headway_backward")
        if dev < 0:
            why = (f"前後の車間の偏りが標準より {-dev:.0f} 秒**前詰まり**"
                   f"（先行まで {hf:.0f} 秒／後続まで {hb:.0f} 秒）"
                   f"。速度を落として後ろへ寄せる余地がある")
        else:
            why = (f"前後の車間の偏りが標準より {dev:.0f} 秒**後詰まり**"
                   f"（先行まで {hf:.0f} 秒／後続まで {hb:.0f} 秒）"
                   f"。遅れずに走って後続を詰まらせない必要がある")
        out.append(("spacing", "間隔調整（前後の車間を均す）", [why]))

    # 【2026-10-30 v16・利用者の判断】先行の発車後の駅接近の目安が当たる局面は間隔調整モードだけにする（遅延回復・通常運転にしない）
    import rule_reward_ymulti as RR          # rule_reward_ymulti がこのモジュールを読み込むので、使うときに読み込む
    if RR.approach_case(raw) is not None:
        why = (f"先行は次駅を発車済みで、後続がいて乖離が負（{dev:+.0f}秒＝前が詰まり後ろが開いている側）。"
               f"駅まで {_f(raw, 'dist_to_next_station'):.0f}m（駅接近時）。加速して早く着くほど後続との間隔が開く")
        return [m for m in out if m[0] == "anti_mid_stop"] + [("spacing", "間隔調整（前後の車間を均す）", [why])]

    # 【2026-11-01 v17】駅間停車の見込みの規則（団子運転の帯・避けられない）が当たる局面は駅間停車防止モードだけにする
    # （値はルール報酬の forecast_case が確定値で決め、運転モードの表より優先する）。遅延回復・間隔調整も並べると、LLM はプロンプトの
    # 「先行クリア残時間が30秒以下なら遅延回復を優先してよい」に従って遅延回復の考え方で評価し、確定値（上限超えの制動0.9 など）から外れた
    # （設計メモ §10.74 の試験）。v16 の駅接近の目安を間隔調整だけにしたのと同じ考え方（§10.71）。モードの one-hot（decide_mode）は変わらない
    # 【2026-11-14 v22・利用者の判断】ただし、遅延回復の規則どおりの走りでは追いつくが標準運転では追いつかない局面（SF.rec_overlap）は、
    # 駅間停車防止と遅延回復の両方を示し、どちらで走るかを LLM が判断する（先行が次駅を発車する見込みと、自列車が停止限界の位置に着く見込みを比べる）。
    # 既定のモード（decide_mode）は駅間停車防止（帯）のまま。LLM が遅延回復を選んだ行は遅延回復の表で評価する（rule_reward_ymulti.overlap_recovery_chosen）
    # 【2026-11-27 v29・利用者の判断】山形は重なる局面も駅間停車防止だけを示す（遅れの取り戻しより帯を優先する。遅延回復は選べない）
    # （帯の規則が当たらない状態〔信号に従う減速・停止限界で待つ など〕でも、重なる局面なら遅延回復を並べない）
    if any(m[0] == "anti_mid_stop" for m in out) and (
            (RR.forecast_case(raw) is not None and not overlap) or (overlap and _v29_overlap_band())):
        return [m for m in out if m[0] == "anti_mid_stop"]

    # 遅延回復: 実際に遅れていて、先行にも抑えられていない
    #
    # ① **次駅への減速フェーズでは遅延回復にしない**。減速局面に「定時のために飛ばす」余地は
    #    無く、ここで力行を高評価にすると駅を通過する。停止位置の規則（delta_stop）だけで評価する。
    # ② 判定は required_speed の飽和ではなく **total_delay（標準ダイヤからの実遅延）** で行う。
    # ③ 【2026-10-13 v7・利用者の判断】遅延回復では標準運転曲線にこだわらず制限速度ぎりぎりまで使う。
    #    以前は「v_std を10km/h以上上回っていない」も条件にしていたが、区間1（v_std 54.5km/h・制限70km/h）で
    #    ぎりぎりまで出すと通常運転（速すぎで減点）へ切り替わってしまうので外した。回復の要否（今惰行しても
    #    定刻に着けるか）は、このモードの評価の中で required_speed で判断する（rule_reward_ymulti.delay_recovery_case）
    normal = [("normal", "通常運転（標準運転曲線 v_std への追従）", [])]
    if _s(raw, "phase").startswith("次駅への減速"):
        return out or normal
    late = _f(raw, "total_delay") >= DELAY_RECOVERY_MIN_DELAY
    below_std = True
    cbtc_free = (signal >= limit - CBTC_MARGIN_FOR_RECOVERY) if limit > 0.0 else True

    # 【2026-09-29】**乖離が負の間隔調整と遅延回復は併存させない**。
    # 前が詰まって速度を落とす → 自列車が遅れる → その遅延が遅延回復を発火させる →
    # 遅延回復が力行を要求する → 間隔調整と真逆、という**循環**になる。
    # 実測（層化21行のLLM評価）で、乖離 −128〜−164秒・通算遅延90秒の3行で
    # LLMが遅延回復を選び、**力行 0.6〜1.0 / 惰行 0.3** とノッチの順序が逆転した
    # （間隔調整を選んだ6行では 惰行 0.9 / 力行 0.1〜0.2 で正しい）。
    # この遅延は「前が詰まって進めなかった結果」であり、力行で取り戻せるものではない。
    # 乖離が正（後ろが詰まっている）なら遅延回復と方向が一致するので併存させてよい。
    if late and below_std and cbtc_free and dev < 0.0 and \
            any(m[0] == "spacing" for m in out):
        late = False

    # 【2026-11-04 v18】後続がいるときは、取り戻す遅れ（自列車の遅れ − 目標の遅れ）が10秒以上のときだけ遅延回復にする
    # （v12 の「後続のことを考えて LLM が通常運転も選べる」を、到着間隔がそろうところまで取り戻す目標で置き換えた）
    if late and below_std and cbtc_free and recovery_needed(raw):
        tgt = recovery_target_delay(raw)
        why = [f"通算 {_f(raw, 'total_delay'):.0f} 秒の遅延があり、"
               f"先行列車に速度を抑えられていない（信号現示 {signal:.0f} km/h）"]
        if b_exist >= 0.5:
            why.append(f"後続列車がいるので、取り戻すのは前後の到着間隔がそろうところまで（目標の遅れ {tgt:.0f} 秒・"
                       f"乖離 {dev:+.0f} 秒。0 なら定刻まで）")
        if overlap:
            why.append("ただし遅延回復の規則どおりに走ると、先行が次駅を発車する前に追いつく見込み（駅間停車防止と重なる）")
        out.append(("delay_recovery", "遅延回復（制限速度ぎりぎりまで使って遅れを取り戻す）", why))
    # 【2026-11-14 v22】重なる局面は駅間停車防止と遅延回復だけを示す（遅延回復が成立しなければ駅間停車防止だけ。v17 と同じ）
    if overlap and any(m[0] == "anti_mid_stop" for m in out):
        return [m for m in out if m[0] in ("anti_mid_stop", "delay_recovery")]
    return out or normal


if __name__ == "__main__":
    print(f"状態特徴量: {STATE_DIM} 次元")
    print(f"モードone-hot: {MODE_DIM} 次元（{MODE_CLASSES}）")
    print(f"NN入力次元: {STATE_DIM + MODE_DIM}")
    print(f"LLM評価用CSVの列: {len(RAW_COLS)} 列")
    for i, c in enumerate(STATE_FEATURE_COLS):
        print(f"  {i:3d} {c}")
