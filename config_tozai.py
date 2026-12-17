# -*- coding: utf-8 -*-
"""
東京メトロ東西線（B線・中野方面）東陽町→九段下・3ノッチの複数駅間版（`*_tozai` 系）の設定
（2026-10-24・利用者の判断・設計メモ §10.60）。

【方針】山形（`*_ymulti` 系）とは別系統として新しく作る。山形のファイル・DQN・報酬NN・学習用データは変更しない
（東西線で難しければ山形に戻すため。山形の DQN の学習中にワーカーが山形のモジュールを読み直すので、触ると途中から変わる）。
旧5ノッチ版の東西線（`*_multi`・`評価用csv_Tozai/`）とも混ぜない。名前・規則の値は山形の config_ymulti にそろえ、
東西線で違うもの（駅・時刻表・停車時間・列車長・車両）だけを変える。

  路線   : input/Tozai_line/（track_multi.TrackMulti("tozai")。内部座標は東陽町=0で進行方向に増加）
  車両   : 東京メトロ15000系（10両・200m。train_multi.Vehicle）。ノッチは力行・惰行・制動（2.5km/h/s）の3つ
  制限   : **ATC 現示を制限速度とみなす**（利用者の判断。実際の制限区間のデータは無い）。現示が下がる地点の手前は、
           新しい現示まで常用制動で落とせる速さ（先読みの線）を上限とし、それを超えないよう環境が力行・惰行を禁止する
  時刻表 : **仮の時刻表**（利用者の時刻表が届くまで）。駅間の標準運転時分（駅の CSV の rt）と各駅の標準停車時間
           （stay_a_time）を足し合わせ、列車は運転間隔 STD_DEPARTURE_INTERVAL（140秒）ごとに東陽町を出るとする。
           本物の時刻表が届いたら RUNNING_TIMES・STATION_DWELL・STD_DEPARTURE_INTERVAL（と scheduled_*）を差し替える。
           LLM の評価は状態の数値（遅れ・発車時刻までの残り・間隔）に対して付くので、仮の時刻表で作った評価用データのラベルは、
           時刻表を差し替えても使える
"""
from track_multi import TrackMulti

LINE = "tozai"
_TRACK = TrackMulti(LINE)

# =============================================================================
# 対象区間（東陽町→九段下の8駅・7駅間）
# =============================================================================
NAME_JA = {"toyocho": "東陽町", "kiba": "木場", "monzennakacho": "門前仲町", "kayabacho": "茅場町",
           "nihonbashi": "日本橋", "ootemachi": "大手町", "takebashi": "竹橋", "kudanshita": "九段下"}
STATIONS = [{"index": i, "name": s["name"], "name_ja": NAME_JA.get(s["name"], s["name"]),
             "position": s["position"], "km": s["km"]} for i, s in enumerate(_TRACK.stations)]
STATION_INDICES = list(range(len(STATIONS)))
STATION_NAMES_JA = {s["index"]: s["name_ja"] for s in STATIONS}
N_SECTIONS = len(STATIONS) - 1

# 区間ごとの標準運転時分[秒]（駅の CSV の rt。九段下の rt〔次の駅まで〕は使わない）
RUNNING_TIMES = [float(s["running_time"]) for s in _TRACK.stations[:-1]]

# =============================================================================
# 駅停車
# =============================================================================
# 各駅の標準停車時間[秒]（stay_a_time。時間帯によってはこれより長い）。山形は全駅30秒（config_ymulti.STD_DWELL）
STATION_DWELL = [float(s["stay_time"]) for s in _TRACK.stations]
STD_DWELL = 30.0        # 駅が分からない古い行の既定値（山形と同じ）。走行・停車の判定は駅ごとの値 std_dwell(k) を使う
DWELL_MAX = 420.0       # 観測・特徴量の正規化と「塞ぐもののない停車」の上限（山形と同じ）
DISPATCH_DWELL_JITTER_S = 120.0
DWELL_SUSPEND_SLACK_S = 60.0
DWELL_SUSPEND_S = 900.0
DWELL_PENALTY_FULL_S = 30.0
DWELL_TIME_STEP = 1.0


def std_dwell(k):
    """駅 k（0=東陽町 … 7=九段下）の標準停車時間[秒]。範囲外は STD_DWELL。"""
    try:
        return STATION_DWELL[int(k)]
    except (TypeError, ValueError, IndexError):
        return STD_DWELL


def dwell_min(k):
    """駅 k の最低停車時間[秒]（乗降のためこれ未満では発車できない）。標準停車時間と同じ（山形も最低＝標準＝30秒）。"""
    return std_dwell(k)


# =============================================================================
# ダイヤ・列車
# =============================================================================
STD_DEPARTURE_INTERVAL = 140.0   # 運転間隔[秒]（仮の時刻表。ラッシュ時2分20秒。line_config の std_departure_interval と同じ）
TRAIN_LENGTH_KM = 0.200          # 列車長[km]（15000系10両・200m）
CBTC_STOP_LIMIT_KM = 0.050       # CBTC停止限界[km]（先行の最後尾 ← 自列車の先頭）
CBTC_HEAD_MARGIN_KM = TRAIN_LENGTH_KM + CBTC_STOP_LIMIT_KM   # = 0.250 km（先行の先頭から250m手前が停止限界）
# 異常接近: 先行の最後尾から20m（山形と同じく、停止限界50mの手前30mの余裕を残す）
COLLISION_MARGIN_KM = TRAIN_LENGTH_KM + 0.020
CBTC_GUARD_KM = 0.010
STATION_GUARD_KM = 0.005
# ATC 現示を超えないための行動制限の余裕[km/h]（1歩先で先読みの線＋この値を超える力行・惰行を禁止する）
ATC_GUARD_KMH = 0.1

# =============================================================================
# 停止窓・終了条件（山形と同じ）
# =============================================================================
STOP_WINDOW_BEFORE_KM = 0.010
STOP_WINDOW_AFTER_KM = 0.005
ROUGH_STOP_WINDOW_BEFORE_KM = 0.030
STOP_MODES = ("precise", "rough")
ROUGH_EXACT_BRAKE = True
STOP_SPEED_KMH = 0.5
TIME_OVER_MARGIN_S = 720.0

# =============================================================================
# 先行列車パターン（generate_forward_train_tozai.py が生成）
# =============================================================================
F_TRAIN_DIR = "input/f_train_tozai"
# 九段下の先（データが無い）は、先行が走り去れるよう平坦・九段下の現示のまま延ばした仮想の線路を走る
F_RUNOFF_KM = 1.5
F_TOTAL_SECONDS = 1400


def f_train_csv(kind, dwell_tag="std"):
    """先行列車CSVのパス。kind は "std"（標準運転）・"coast45"（45km/h まで力行して惰行）・"slow50to40"（団子）など。"""
    return f"{F_TRAIN_DIR}/{kind}_{dwell_tag}.csv"


# =============================================================================
# 指令交信（山形と同じ種別・同じ値。当該駅は STATION_INDICES 上の位置）
# =============================================================================
DISPATCH_TYPES = {
    "none": {"label": "指令なし", "template": "指令なし", "forward_dwell": None, "clear_bonus": 0.0,
             "terminate_after_dwell": None, "hold_recommended": False, "note": "通常運転。"},
    "sick": {"label": "車内急病人", "template": "{station}で車内急病人発生", "forward_dwell": 300.0, "clear_bonus": 0.0,
             "terminate_after_dwell": None, "hold_recommended": True,
             "note": "救護のため先行は当該駅に約5分停車する。当該駅の手前の駅に留まるのが望ましい。"},
    "accident": {"label": "人身事故", "template": "{station}で人身事故発生", "forward_dwell": 420.0, "clear_bonus": 0.0,
                 "terminate_after_dwell": 120.0, "hold_recommended": True,
                 "note": "運転見合わせ。自列車は当該駅の手前の駅に留まり、停車から2分で運転打ち切りとなる。"},
    "door": {"label": "ドア点検", "template": "{station}で車両ドアが閉まらない", "forward_dwell": 420.0, "clear_bonus": 0.0,
             "terminate_after_dwell": None, "hold_recommended": True,
             "note": "点検のため先行は当該駅に約7分停車する。当該駅の手前の駅に留まるのが望ましい。"},
    "emergency": {"label": "非常停止ボタン", "template": "{station}で非常停止ボタン動作", "forward_dwell": 300.0,
                  "clear_bonus": 0.0, "terminate_after_dwell": None, "hold_recommended": True,
                  "note": "確認のため先行は当該駅に約5分停車する。当該駅の手前の駅に留まるのが望ましい。"},
    "adjust": {"label": "運転調整", "template": "{station}で運転調整", "forward_dwell": None, "clear_bonus": 15.0,
               "terminate_after_dwell": None, "hold_recommended": False,
               "note": "車いすのお客様のご案内などで乗降に時間がかかる。先行クリア残時間を15秒上乗せする。"},
}
DISPATCH_ORDER = ["none", "sick", "accident", "door", "emergency", "adjust"]
DISPATCH_DIM = len(DISPATCH_ORDER)
DISPATCH_INDEX = {k: i for i, k in enumerate(DISPATCH_ORDER)}
DISPATCH_HOLD_TYPES = [k for k, v in DISPATCH_TYPES.items() if v["hold_recommended"]]


def dispatch_text(dtype, station_index):
    d = DISPATCH_TYPES.get(dtype or "none", DISPATCH_TYPES["none"])
    if (dtype or "none") == "none":
        return d["template"]
    name = STATION_NAMES_JA.get(station_index, "次駅") if station_index is not None else "次駅"
    return d["template"].format(station=name)


# =============================================================================
# 評価の規則の値（山形の config_ymulti と同じ。規則を変えるときは利用者の判断）
# =============================================================================
V_STD_OVER_TOL = 10.0
SPACING_DEVIATION_S = 45.0
SPACING_HOLD_DEVIATION_S = 60.0
V_STD_UNDER_TOL = 15.0
V_STD_OVER_CAP = 5.0
V_STD_OVER_GRADE_START = 2.0
WAIT_AT_LIMIT_M = 30.0
ANTI_MID_STOP_OVERRIDE_CLEAR_S = 30.0
FINAL_APPROACH_M = 20.0
CRAWL_RESTART_KMH = 5.0
CRAWL_TOP_MIN_KMH = 20.0
CRAWL_TOP_MAX_KMH = 30.0
CRAWL_COAST_LEG_S = 30.0
CRAWL_SIGNAL_MARGIN_KMH = 5.0
POWER_ROOM_OK_S = 20.0
# 【2026-10-26（山形 v13・利用者の判断）】先行が停車を延ばしたあと次駅を発車したら、目安の速度（40〜50km/h 程度。駅が近ければ、
# 力行してから REACCEL_COAST_S 秒惰行しても駅の制動パターンに当たらない速度まで下げる）まで加速して駅に向かう（rule_reward_tozai.reaccel_band）
REACCEL_TOP_KMH = 50.0
REACCEL_LOW_KMH = 40.0
REACCEL_BAND_KMH = 5.0
REACCEL_COAST_S = 5.0
REACCEL_SLOW_GAP_KMH = 8.0
RECOVERY_BACKWARD_OPEN_S = 45.0
FAIL_ABSORB_S = 180.0
FAIL_RULE_VALUE = 0.0
FAIL_PREFIX = "失敗: "
FAIL_TYPES = {
    "停滞（発車した駅から走り出さない）": ("fail_stall_depart", "発車したのに、先行に塞がれていないのに、発車した駅のホームで止まったまま走り出さない"),
    "停滞（駅から発車しない）": ("fail_stall_dwell", "先行に塞がれていないのに、駅に長く留まり続けた"),
    "停滞（ちんたら運転）": ("fail_stall_crawl", "信号に抑えられていないのに、ほとんど前に進まない"),
    "駅間停車（駅の手前で停止）": ("fail_mid_stop", "信号に抑えられていないのに、駅の手前（到着の範囲の外）で止まった"),
    "タイムオーバー": ("fail_timeover", "ダイヤから大きく遅れた（通算の標準時刻＋720秒を過ぎた）"),
    "オーバーラン": ("fail_overrun", "駅の停止位置を越えて止まれなかった"),
    "先行列車への異常接近": ("fail_collision", "先行列車に近づきすぎた"),
}
ONTIME_DEPART_PROB = 0.3
OBSERVED_DWELL_LOOKAHEAD_S = 15.0


def expected_remaining_overstay(over_s):
    """見込みを over_s 秒（＞0）超えて止まっている列車が、あと何秒止まるかの見込み[秒]（山形の A案と同じ）。"""
    return max(OBSERVED_DWELL_LOOKAHEAD_S, float(over_s))


STATION_APPROACH_KM = 0.100
FINAL_APPROACH_KM = 0.040
SIGNAL_HOLD_SPEED = 1.0
APPROACH_STEP_RATIO = 0.5
FINAL_STEP_RATIO = 0.1

MODE_CLASSES = ["normal", "delay_recovery", "anti_mid_stop", "spacing", "hold_at_station"]
MODE_CLASSES_ACTIVE = ["normal", "delay_recovery", "anti_mid_stop", "spacing", "hold_at_station"]
MODE_DIM = len(MODE_CLASSES)
MODE_INDEX = {m: i for i, m in enumerate(MODE_CLASSES)}

# =============================================================================
# 出力先（山形・旧5ノッチ版の東西線と混ぜない）
# =============================================================================
STANDARD_CURVE_DIR = "standard_curve_tozai"
EVAL_CSV_DIR = "評価用csv_Tozai3"
EVALUATED_DIR = "評価済ログ_Tozai3"
TRAIN_CSV_DIR = "train_reward_csv_direct_Tozai3"
DATA_DIR = "data_tozai"
REWARD_MODEL_PATH = "direct_reward_model_tozai.h5"
REWARD_GATE_PATH = "direct_reward_gate_tozai.h5"
REWARD_SCALER_PATH = "direct_reward_scaler_tozai.pkl"
REWARD_MANIFEST_PATH = "direct_reward_manifest_tozai.json"


# =============================================================================
# 仮の時刻表（自列車の通算ダイヤ。起点駅〔東陽町〕の発車を0秒とする）
# =============================================================================
TIMETABLE_SOURCE = "仮（標準運転時分 rt ＋ 標準停車時間 stay_a_time・運転間隔140秒）"


def scheduled_arrival_times():
    """各駅の標準到着時刻[秒]（先頭は0＝東陽町の発車）。駅 k の発車は 到着＋その駅の標準停車時間。"""
    times, t = [0.0], 0.0
    for k, rt in enumerate(RUNNING_TIMES):
        t += rt
        times.append(t)
        t += std_dwell(k + 1)
    return times


def scheduled_departure_times():
    """各駅の標準発車時刻[秒]（終着駅は None）。"""
    arr = scheduled_arrival_times()
    return [0.0 if k == 0 else (None if k == len(arr) - 1 else arr[k] + std_dwell(k)) for k in range(len(arr))]


def total_scheduled_time():
    return scheduled_arrival_times()[-1]


def provisional_timetable(n_trains=10, headway=STD_DEPARTURE_INTERVAL):
    """仮の時刻表の行 [(列車番号, 駅, 着, 発)]。列車 i は自列車の通算ダイヤを i×運転間隔だけずらしたもの。"""
    arr, dep = scheduled_arrival_times(), scheduled_departure_times()
    rows = []
    for i in range(n_trains):
        off = i * headway
        for k, s in enumerate(STATIONS):
            rows.append((i, s["name_ja"], None if k == 0 else arr[k] + off, None if dep[k] is None else dep[k] + off))
    return rows


if __name__ == "__main__":
    print("=== 東西線（B線・中野方面）東陽町→九段下・3ノッチ（config_tozai） ===")
    print(f"時刻表: {TIMETABLE_SOURCE}")
    arr, dep = scheduled_arrival_times(), scheduled_departure_times()
    for k, s in enumerate(STATIONS):
        d = f"{dep[k]:6.0f}" if dep[k] is not None else "     -"
        print(f"  [{k}] {s['name_ja']:<5} キロ程 {s['km']:7.4f} / 内部 {s['position']:6.4f} km / 標準停車 {std_dwell(k):3.0f}s"
              f" / 着 {arr[k]:6.0f}s / 発 {d}s")
    for k, rt in enumerate(RUNNING_TIMES):
        a, b = STATIONS[k], STATIONS[k + 1]
        print(f"  区間{k}: {a['name_ja']}→{b['name_ja']} {(b['position'] - a['position']) * 1000:7.1f} m / 標準運転時分 {rt:.0f}s")
    print(f"  東陽町発→九段下着: {total_scheduled_time():.0f} 秒 / 運転間隔 {STD_DEPARTURE_INTERVAL:.0f} 秒")
    print(f"  列車長 {TRAIN_LENGTH_KM * 1000:.0f} m / CBTC停止限界は先行の先頭から {CBTC_HEAD_MARGIN_KM * 1000:.0f} m 手前"
          f" / 異常接近は先頭から {COLLISION_MARGIN_KM * 1000:.0f} m")
