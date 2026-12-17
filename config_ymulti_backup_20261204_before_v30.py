# -*- coding: utf-8 -*-
"""
山形鉄道フラワー長井線・複数駅間版（羽前成田 → 白兎 → 蚕桑）の設定モジュール。

【絶対条件】既存の単一区間手法（apex2.py / environment2.py / evaluate_csv_with_llm.py /
train.py / track.py / actions.py / required_speed.py / 学習済みモデル）は**一切変更しない**。
本ファイル以降の `*_ymulti.py` はすべて新規であり、既存モジュールは
**読み取り専用でimportするだけ**である（物理モデルを完全に一致させるため）。

  ・物理（運動方程式・引張力・走行抵抗・制動2.5km/h/s） … `train.Train` をそのまま使う
  ・路線データ（勾配・曲線・制限速度）              … `track.Track` をそのまま使う
  ・行動空間                                        … `actions.Actions`（3ノッチ）をそのまま使う

東西線版（`*_multi.py`）とは別系統である。あちらは5ノッチ・東京メトロ15000系・下りB線であり、
本系統は3ノッチ・山形28t・上り座標。データ置き場も別にして絶対に混ぜない。
"""

# =============================================================================
# 対象区間
# =============================================================================
# 【2026-11-20 利用者の判断】環境変数 YMULTI_ROUTE で対象の駅を切り替える（docs_マルチエージェント_設計.md §16・§17）。
#   base（既定）: 羽前成田 → 白兎 → 蚕桑（今までの2区間。指定しなければ値は1つも変わらない）
#   ext5        : 羽前成田 → 白兎 → 蚕桑 → 鮎貝 → 四季の郷（5駅・4区間。蚕桑→鮎貝は Station.csv の rt、鮎貝→四季の郷は最短＋約10%を切りよく80秒）
# 今の2区間の学習結果（DQN・報酬NN・学習用データ・表）は base のまま残し、ext5 の表・走行表・学習結果は別のフォルダ（名前の末尾 _ext5）に置く。
import os as _os_route
ROUTE = (_os_route.environ.get("YMULTI_ROUTE", "base") or "base").strip()
_ROUTES = {
    "base": {"stations": [11, 12, 13], "running_times": [180.0, 130.0], "csv_rt": [180.0, 180.0], "suffix": ""},
    "ext5": {"stations": [11, 12, 13, 14, 15], "running_times": [180.0, 130.0, 240.0, 80.0],
             "csv_rt": [180.0, 180.0, 240.0, 120.0], "suffix": "_ext5"},
    # 【2026-11-20 利用者の判断】東京メトロ東西線 B線（中野方面）東陽町→木場→門前仲町→茅場町→日本橋（5駅・4区間）・時刻表の8時台の型
    # （運転時分 100・110・165・60秒・停車 60・55・55・70・55秒・間隔140秒。docs_東西線_設計.md）。駅の番号は input/Tozai_line/Tozai_line_Station.csv の行
    "tozai": {"stations": [0, 1, 2, 3, 4], "running_times": [100.0, 110.0, 165.0, 60.0],
              "csv_rt": [80.0, 85.0, 140.0, 60.0], "suffix": "_tozai", "line": "tozai",
              "dwell": [60.0, 55.0, 55.0, 70.0, 55.0]},
}
if ROUTE not in _ROUTES:
    raise ValueError(f"YMULTI_ROUTE は {list(_ROUTES)} のどれか: {ROUTE!r}")
ROUTE_SUFFIX = _ROUTES[ROUTE]["suffix"]      # 路線ごとのフォルダ名の末尾（base は空）
LINE = _ROUTES[ROUTE].get("line", "yamagata")  # 【2026-11-20】路線（yamagata／tozai）。物理・駅・停車・列車長を切り替える

# input/Station.csv の行index。11=羽前成田 / 12=白兎 / 13=蚕桑 / 14=鮎貝 / 15=四季の郷
STATION_INDICES = list(_ROUTES[ROUTE]["stations"])
_ALL_STATION_NAMES_JA = ({11: "羽前成田", 12: "白兎", 13: "蚕桑", 14: "鮎貝", 15: "四季の郷"} if LINE == "yamagata" else
                         {0: "東陽町", 1: "木場", 2: "門前仲町", 3: "茅場町", 4: "日本橋", 5: "大手町", 6: "竹橋", 7: "九段下"})
STATION_NAMES_JA = {i: _ALL_STATION_NAMES_JA[i] for i in STATION_INDICES}


_STATION_LIST = None


def station_list():
    """【2026-11-20】路線の駅の並び [{"index", "name", "position"}]（位置は進行方向の km）。山形は input/Station.csv の
    STATION_INDICES の行（今までの環境の _read_stations と同じ）、東西線は config_tozai.STATIONS（内部の座標。東陽町＝0km）。"""
    global _STATION_LIST
    if _STATION_LIST is None:
        if LINE == "tozai":
            import config_tozai as _CT
            _STATION_LIST = [{"index": i, "name": _CT.STATIONS[i]["name_ja"], "position": float(_CT.STATIONS[i]["position"])}
                             for i in STATION_INDICES]
        else:
            import codecs as _cd
            import pandas as _pd
            _base = _os_route.path.dirname(_os_route.path.abspath(__file__))
            with _cd.open(_os_route.path.join(_base, "input/Station.csv"), "r", "utf-8", "ignore") as _f:
                _st = _pd.read_csv(_f)
            _STATION_LIST = [{"index": i, "name": str(_st["name"][i]), "position": float(_st["position"][i])} for i in STATION_INDICES]
    return [dict(x) for x in _STATION_LIST]


def station_positions():
    """路線の駅の位置[km]の並び。"""
    return [x["position"] for x in station_list()]

# 区間ごとの標準運転時間[秒]。STATION_INDICES の隣接ペアに対応する。
#   [0] 羽前成田 → 白兎 : 180秒（input/Station.csv の rt と同じ。既存の標準運転曲線 V=65 と一致）
#   [1] 白兎   → 蚕桑   : 130秒（**本スクリプト群での設定値**。Station.csv の rt=180 は
#                          距離1377mに対して緩すぎ（最短118.8秒＝余裕61秒）、駅停車の遅延が
#                          下流に効かないため。input/Station.csv は書き換えない）
#   [2] 蚕桑   → 鮎貝   : 240秒（ext5・Station.csv の rt。3,283m・最短約196秒〔余裕22%〕・−10〜−12.5‰ の下りが1.7km）
#   [3] 鮎貝   → 四季の郷 : 80秒（ext5。704m・最短70.7秒の約13%増し。白兎→蚕桑と同じ考え〔最短＋約10%〕で切りよく80秒。2026-11-20 利用者の判断。
#                          Station.csv の rt=120秒〔余裕69%〕では標準運転曲線が22km/h まで力行して24〜28km/h で惰行する形になり、
#                          発車後20秒の加速フェーズの規則〔目標速度＋5km/h まで力行〕で37km/h まで加速して約36秒早着した）
RUNNING_TIMES = list(_ROUTES[ROUTE]["running_times"])

# 参考: Station.csv 上の rt（比較・検証用。制御には使わない）
RUNNING_TIMES_CSV = list(_ROUTES[ROUTE]["csv_rt"])
# 今の2区間（base）の運転時分。古い行（base で作った評価済みの行）の量を、どちらの路線の設定からでも同じに計算するのに使う（2026-11-20）
BASE_RUNNING_TIMES = list(_ROUTES["base"]["running_times"])

# =============================================================================
# 駅停車
# =============================================================================
STD_DWELL = 30.0        # 標準停車時間[秒]。これで発車できるのが定時。
DWELL_MIN = 30.0        # 最低停車時間[秒]。乗降のためこれ未満では発車できない（行動を禁止する）
# 最大停車時間[秒]。到達したら強制発車し、エピソードの無限延長を構造的に防ぐ。
# 必要量は「先行が当該駅を発車する時刻 − 発車から停止限界までの所要」で決まる。
#   ・先行の遅延だけの最悪ケース（惰行50km/h・白兎60秒・蚕桑180秒・出発間隔60秒）… 257秒
#   ・指令交信「車両ドアが閉まらない」（先行7分停車・出発間隔90秒）………………… 362秒
# 後者を満たせないと、指令に従って駅に留まっても最後は機外停車してしまうため
# **420秒（＝ドア点検の想定停車時間7分と同じ）**とする。
# 【2026-10-22（v11）利用者の判断】強制発車はやめた。DWELL_MAX は観測・特徴量の正規化（÷420）と、
# 「塞ぐもののない停車」の上限（超えたら停滞として打ち切る）に使う。下の DISPATCH_DWELL_JITTER_S 以降を参照
DWELL_MAX = 420.0
# 【2026-10-22（v11）利用者の判断】指令で先行が長く止まるとき、事象の長さは目安で実際はずれる。学習では先行の当該駅での停車を
# 指令の時間 ±DISPATCH_DWELL_JITTER_S でランダムにし、自列車は先行が運転を再開する（当該駅を発車する）まで駅で待つ。
DISPATCH_DWELL_JITTER_S = 120.0
# 想定を超えて止まったらエピソードを打ち切る（強制発車の代わり）:
#   指令で長く止まる先行が、指令の時間＋DISPATCH_DWELL_JITTER_S＋DWELL_SUSPEND_SLACK_S を超えても当該駅にいる → 運転見合わせ（失敗ではない）
#   塞ぐもののない停車（先行がいない・次駅を発車済み）が DWELL_MAX を超えた → 停滞（失敗）
#   どんな理由でも停車が DWELL_SUSPEND_S を超えた → 塞いでいれば運転見合わせ、塞いでいなければ停滞
DWELL_SUSPEND_SLACK_S = 60.0
DWELL_SUSPEND_S = 900.0
# 「標準停車からの超過がこの秒数に達したら最低評価」（ユーザー指定の評価基準）。
# 停車時間60秒＝標準+30秒 が減点の底。ただし先行が塞いでいる場合はこの減点を適用しない。
DWELL_PENALTY_FULL_S = 30.0

# 停車中のノッチ読み替え（3ノッチ）
#   力行   = 発車
#   制動   = 待機（停止保持）
#   惰行   = 禁止（待機と同一結果になり、Q学習のmax演算子が過大評価を累積するため。設計メモ §26）
DWELL_TIME_STEP = 1.0   # 停車中の制御周期[秒]。駅手前100mの0.1秒刻みを引きずらないよう明示指定する

# =============================================================================
# ダイヤ・列車
# =============================================================================
STD_DEPARTURE_INTERVAL = 120.0   # 羽前成田の標準列車出発間隔[秒]（既存 apex2.py と同値）
TRAIN_LENGTH_KM = 0.020          # 列車長[km]（1両編成20m。CLAUDE.md「その他備考」）
CBTC_STOP_LIMIT_KM = 0.050       # CBTC停止限界[km]（先行の最後尾 ← 自列車の先頭）
# 自列車の先頭が停止すべき点は「先行の先頭 −（列車長 + 停止限界）」＝先行の70m手前。
# ※既存 environment2.py は列車長の概念が無く50mしか引いていない（20m甘い）。
#   本系統では計画書 §6.6 に従い列車長を効かせる。
CBTC_HEAD_MARGIN_KM = TRAIN_LENGTH_KM + CBTC_STOP_LIMIT_KM   # = 0.070 km

# 衝突（異常接近）判定。停止限界にちょうど止まるのは正解挙動なので、その手前で判定する。
# 先行の最後尾は「先行の先頭 − 列車長20m」なので、接触は 0.020 km。40m で異常接近とする。
COLLISION_MARGIN_KM = 0.040

# CBTC停止限界に対する行動制限の安全余裕[km]。
# 走行中の追突を**構造的に**防ぐため、環境は「そのノッチを1ステップ選んだ後に、
# なお停止限界の手前で止まれるか」を先読みして、止まれない力行・惰行を forbidden_action で禁止する。
# 停止距離の推定（moving_stop_distance_m）は現在地点の勾配・曲線を一定とみなす近似で
# 最大6m程度の誤差があるため、10m の余裕を持たせる。
CBTC_GUARD_KM = 0.010
# 【2026-09-14 追加】停止位置のオーバーランを構造的に防ぐための安全余裕[km]。
# CBTC（追突防止）と同じ1ステップ先読みで、「そのノッチを1ステップ選ぶと停止窓
# （駅の +STOP_WINDOW_AFTER_KM）の内側に止まれなくなる」力行・惰行を禁止する。
# 実測で、運転曲線が apex2 水準（0.9回/km）まで整った後も
# ci=0（先行なし・遅延なし）が **+5.2〜+6.4m のオーバーラン**で落ち続けていた。
# TASCのような「上書き」ではなく「禁止」なので、全ノッチが同一結果になってQ値が
# 壊れることはない（制動は常に許可）。
STATION_GUARD_KM = 0.005

# =============================================================================
# 停止窓・終了条件
# =============================================================================
STOP_WINDOW_BEFORE_KM = 0.010    # 駅の手前側許容[km]（−10m）
STOP_WINDOW_AFTER_KM = 0.005     # 駅の先側許容[km]（+5m）
# 【2026-10-16 利用者の判断】「ざっくり停止」（EnvironmentYMulti(stop_mode="rough")）。停止位置の精度は学習のあとに
# TASC（apply_tasc_to_runcurve_ymulti.py）で補正し、DQN にはざっくりとした停止ブレーキだけを学ばせる。
#   ・駅手前でも制御周期を細かくしない（0.5秒・0.1秒の段を使わず、走行中はずっと基準の1.0秒）
#   ・駅の手前 ROUGH_STOP_WINDOW_BEFORE_KM までに止まれば到着とみなす（先の側は STOP_WINDOW_AFTER_KM のまま）
#   ・DQN の優先度の補正は駅手前を上乗せしない（apex_ymulti_split.py --stop-mode rough）
# 直近の DQN（20261014093329_split・379ケース）の失敗の10.6%が駅の手前で止まったもので、その45%が10〜20m手前だった
# （到達したときの停止位置誤差は中央値0.07m）。駅手前100m以内の歩は走行中の歩の55.5%（時間では21.4%）を占めていた。
ROUGH_STOP_WINDOW_BEFORE_KM = 0.030  # ざっくり停止で到着とみなす駅の手前側[km]（−30m）
STOP_MODES = ("precise", "rough")
# ざっくり停止で「止まるためにもう制動しかない」歩（駅の先読みで惰行まで禁止された歩）に制動を選んだときは、その1秒の中で
# 駅にちょうど止まる制動パターンに当たる瞬間まで惰行してから制動を始める（2026-10-16）。判断は1秒刻みのまま、制動の開始点だけを
# 0.01秒の分解能にする。入れないと開始点が最大1秒（＝その速度で1秒に進む距離。40km/hで約11m）ずれ、その分だけ駅の手前に止まる
# （先読みで過走はしないので、ずれは常に手前側）。先行列車の停止限界の先読みで制動しかない歩には当てない（安全側のまま）
ROUGH_EXACT_BRAKE = True
STOP_SPEED_KMH = 0.5             # 実質停止とみなす速度[km/h]
# タイムオーバー余裕[秒]。複数駅間では「待機が正解」のシナリオがあるため大きく取る
# （計画書 §4.5。DWELL_MAX 240秒 + 走行の遅れ分を吸収できる幅）。
TIME_OVER_MARGIN_S = 900.0       # 【2026-10-22（v11）】480→720秒（指令の停車が想定より120秒長いとき駅で待ち切れるように）
#                                  【2026-11-15 v23】720→900秒（指令の先行の停車を最長720秒まで引くので、待ち切ってから蚕桑に着けるように）

# =============================================================================
# 先行列車パターン（generate_forward_train_ymulti.py が生成）
# =============================================================================
F_TRAIN_DIR = "input/f_train_ymulti" + ROUTE_SUFFIX
# 惰行ポイント[km/h]。学習は40〜65からランダム、検証は下記2点。
F_COAST_SPEEDS_TRAIN = list(range(40, 66))
F_COAST_SPEEDS_TEST = [65, 50]
# 先行の (白兎の停車時間, 蚕桑の停車時間)[秒] の組合せ。
# 交差積ではなく明示リストにする。指令交信の異常（5分・7分の長時間停車）は
# 「当該駅だけが長い」形にしたいので、全組合せを作ると無駄が大きいため。
# 【2026-10-29】学習（apex_ymulti.sample_scenario）では使わない（下の F_SUDDEN_DELAY_TRAIN に変えた）。
# 走行表の生成・評価用CSVの生成・報酬の健全性チェックが使う
F_DWELL_PAIRS = [
    (30, 30), (30, 60), (30, 120), (30, 180),   # 通常〜遅延
    (45, 30), (30, 45), (45, 45),               # 運転調整（標準停車＋15秒）
    (60, 60), (60, 30),
    (300, 30), (420, 30),                       # 白兎で異常（自列車は羽前成田に留まるべき）
    (30, 300), (30, 420),                       # 蚕桑で異常（自列車は白兎に留まるべき）
]
# 後方互換のための一覧（表示用）
F_DWELL_B = sorted({b for b, _ in F_DWELL_PAIRS})
F_DWELL_C = sorted({c for _, c in F_DWELL_PAIRS})
# 【2026-10-29 利用者の判断】**突発的な遅延**＝駅で標準停車（30秒）に足される先行の停車の延び（例: 遅延15秒＝駅に45秒停車）。
# 予告のない先行の遅延はこの範囲だけにし、長い停車は指令交信のシナリオだけで扱う。
# テストは 0・15・30秒（通常の先行は蚕桑だけ・先行の団子は白兎と蚕桑の両方）、学習は駅ごとにこの範囲の一様乱数。
# 以前は学習が F_DWELL_PAIRS の13通り（半分近くが予告のない長い停車〔蚕桑120・180秒、300・420秒〕）、
# テストが蚕桑30・120・180秒（遅延0・90・150秒）だった
F_SUDDEN_DELAY_TRAIN = (0.0, 30.0)   # 学習の突発的な遅延[秒]（白兎・蚕桑それぞれ一様乱数）
F_SUDDEN_DELAY_TEST = (0, 15, 30)    # テストの突発的な遅延[秒]
# 先行列車を走らせ切るための遠方の目標駅位置[km]（荒砥30.605）
F_TARGET_POSITION = 30.605
F_TOTAL_SECONDS = 1500 if ROUTE == "base" else 2400    # 【2026-11-20】ext5 は四季の郷まで（標準760秒）なので記録を延ばす


def f_train_csv(coast_speed, dwell_b, dwell_c):
    """先行列車CSVのパス（generate_forward_train_ymulti.py と apex_ymulti.py で共有する命名規約）"""
    return f"{F_TRAIN_DIR}/coast{int(coast_speed)}_b{int(dwell_b)}_c{int(dwell_c)}.csv"


ALL_F_TRAIN_CSVS = [f_train_csv(v, b, c)
                    for v in F_COAST_SPEEDS_TRAIN
                    for b, c in F_DWELL_PAIRS]

# 【2026-10-23 利用者の判断】**先行の団子**（先行がさらに前の列車に詰まっていて速く走れない）。先行は V1 まで力行して惰行し、
# V2 前後まで落ちたら V2 を保って走り続ける（V2−幅を下回ったら力行・V2＋幅を超えたら惰行・V2＋2×幅を超えたら制動）。
# 自列車は標準運転曲線どおりに走ると追いついて信号に止められるので、早めに惰行して標準運転曲線より低い速度で走れるかを見る。
# CSV の停車は白兎・蚕桑とも30秒で、学習・テストでは環境の forward_dwell で停車を変える（学習は F_SLOW_DWELL_TRAIN の一様乱数）
F_SLOW_PATTERNS_TRAIN = [(45, 35), (45, 40), (50, 35), (50, 40), (50, 45), (55, 35), (55, 40), (55, 45)]
F_SLOW_PATTERNS_TEST = [(50, 40)]
F_SLOW_HOLD_BAND = 2.0              # 保つ速度の上下の幅[km/h]
# 学習で先行の各駅（白兎・蚕桑）の停車をこの範囲の一様乱数にする[秒]。【2026-10-29】30〜70秒 → 標準停車＋突発的な遅延（30〜60秒）
F_SLOW_DWELL_TRAIN = (STD_DWELL + F_SUDDEN_DELAY_TRAIN[0], STD_DWELL + F_SUDDEN_DELAY_TRAIN[1])
F_SLOW_HEADWAY_TRAIN = (75.0, 125.0)  # 学習の出発間隔[秒]（先行が自分の前に詰まって遅れている分だけ120秒より短いこともある）
SLOW_FWD_PROB = 0.2                 # 学習のシナリオで先行の団子を選ぶ確率


def f_train_slow_csv(v_coast, v_hold, dwell_b=30, dwell_c=30):
    """先行の団子のCSVのパス（generate_forward_train_ymulti.py --slow と apex_ymulti.py で共有する命名規約）"""
    return f"{F_TRAIN_DIR}/slow{int(v_coast)}to{int(v_hold)}_b{int(dwell_b)}_c{int(dwell_c)}.csv"


ALL_F_TRAIN_SLOW_CSVS = [f_train_slow_csv(a, b) for a, b in F_SLOW_PATTERNS_TRAIN]

# =============================================================================
# 指令交信（LLM・NNへの追加入力）
# =============================================================================
# 運転指令から自列車へ伝えられる情報。**先行列車が次駅で長時間停車することを
# 事前に知らせる唯一の因果的な経路**であり、発車判断の主要な判断材料になる。
#
#   forward_dwell         … その指令が示す「先行の当該駅での停車時間」[秒]。
#                            forward_clear_remaining_time の想定停車時間に反映する。
#   clear_bonus           … 先行クリア残時間への上乗せ[秒]（運転調整で乗降が延びるぶん）。
#   terminate_after_dwell … 自列車が駅に停車してからこの秒数でテストケースを終了する
#                            （人身事故＝運転見合わせ）。None なら終了しない。
#   hold_recommended      … 「当該駅の手前の駅に留まるのが望ましい」指令かどうか（説明用）。
DISPATCH_TYPES = {
    "none": {
        "label": "指令なし", "template": "指令なし",
        "forward_dwell": None, "clear_bonus": 0.0,
        "terminate_after_dwell": None, "hold_recommended": False,
        "note": "通常運転。",
    },
    "sick": {
        "label": "車内急病人", "template": "{station}で車内急病人発生",
        "forward_dwell": 300.0, "clear_bonus": 0.0,
        "terminate_after_dwell": None, "hold_recommended": True,
        "note": "救護のため先行は当該駅に約5分停車する。当該駅の手前の駅に留まるのが望ましい。",
    },
    "accident": {
        "label": "人身事故", "template": "{station}で人身事故発生",
        "forward_dwell": 420.0, "clear_bonus": 0.0,
        "terminate_after_dwell": 120.0, "hold_recommended": True,
        "note": "運転見合わせ。自列車は当該駅の手前の駅に留まり、停車から2分で運転打ち切りとなる。",
    },
    "door": {
        "label": "ドア点検", "template": "{station}で車両ドアが閉まらない",
        "forward_dwell": 420.0, "clear_bonus": 0.0,
        "terminate_after_dwell": None, "hold_recommended": True,
        "note": "点検のため先行は当該駅に約7分停車する。当該駅の手前の駅に留まるのが望ましい。",
    },
    "emergency": {
        "label": "非常停止ボタン", "template": "{station}で非常停止ボタン動作",
        "forward_dwell": 300.0, "clear_bonus": 0.0,
        "terminate_after_dwell": None, "hold_recommended": True,
        "note": "確認のため先行は当該駅に約5分停車する。当該駅の手前の駅に留まるのが望ましい。",
    },
    "adjust": {
        "label": "運転調整", "template": "{station}で運転調整",
        "forward_dwell": None, "clear_bonus": 15.0,
        "terminate_after_dwell": None, "hold_recommended": False,
        "note": "車いすのお客様のご案内などで乗降に時間がかかる。先行クリア残時間を15秒上乗せする。",
    },
}
# one-hot の並び（NNの入力・マニフェストで固定する）
DISPATCH_ORDER = ["none", "sick", "accident", "door", "emergency", "adjust"]
DISPATCH_DIM = len(DISPATCH_ORDER)
DISPATCH_INDEX = {k: i for i, k in enumerate(DISPATCH_ORDER)}
# 先行が長時間停車する（＝手前の駅に留まるべき）指令
DISPATCH_HOLD_TYPES = [k for k, v in DISPATCH_TYPES.items() if v["hold_recommended"]]

# =============================================================================
# 【2026-11-15 v23・利用者の判断】指令の内容で、駅に留まるか出発するかを LLM が判断する（設計メモ §10.112）
# =============================================================================
# 利用者（11/15）: 「指令交信を受信した場合、内容に応じて駅にとどまるか出発するかを判断。急病人救護などは時間を要するため、前駅でとどまる
#   ことが望ましい。運転調整などの車いすのお客様対応や荷物捜索などは時間をあまり要さないので出発しても構わない。上記の判断をLLMに行わせたい」
#   「現状は運転再開の目安を与えているが、実際は運転再開にどれほどの時間を要するかわからない。駅にとどまったほうが良いと判断した場合は、
#    先行列車の運転再開が観測されるまで待てるように学習を行わせたい」
# - 指令の本文は内容だけで、停車時間（目安）は示さない（DISPATCH_HIDE_DURATION）。環境は指令の時間を先行クリア残時間・駅間停車の見込みに
#   使わない（dispatch_expected_dwell＝0。先行が標準停車を超えて止まっている分は A案〔超えた時間と同じくらいはまだ止まる〕で見込む）
# - 先行の当該駅での実際の停車は、学習では種類ごとに「最短＋指数分布」で引く（上限を超えたら引き直す・DISPATCH_DWELL_SAMPLE）。
#   指数分布は「ここまで止まっていたからもうすぐ出る」が成り立たない（経過時間で見込めない）ので、待つと決めたら運転再開を観測するまで待つしかない
#   （v22 までは指令の時間 ±120秒の一様乱数で、指令の時間を過ぎると「もう出るころ」と見込んで先に発車した。§10.111）
# - 留まるか出発するかは LLM が指令の内容で判断する（応答の dispatch_judgment → 評価済みの行の llm_dispatch）。規則の下書き
#   （rule_reward_ymulti.dispatch_judgment）の既定は hold_recommended（長くかかる種類は待つ・運転調整は出発してよい）
DISPATCH_HIDE_DURATION = True
DISPATCH_VER = 23
DISPATCH_JUDGMENTS = ("待つ", "出発してよい")
# 【2026-11-16 v24・利用者の判断】「出発してよい」と判断した指令（運転調整など）で出発したあと、当該駅が自列車の次駅で先行がまだ当該駅を
# 発車していないあいだは、駅間停車の見込みによらず発車した直後から団子運転の帯で走る（駅間停車防止モード。stop_forecast_ymulti.dispatch_go_band）。
# 「運転調整が仮に長引いても駅を出発させて構わない。ただし速度調整は状況に応じて駅間停車防止モードと同じような調整を、先行との距離や
# 出発有無に応じて（テストケース21などの走りのように）」。延びを観測して惰行するのは、見込みが「抑えられる」に変わってから
# （rule_reward_ymulti.observed_delay_case）。規則の1歩貪欲で、学習の分布（40＋指数分布）の重みを付けた駅間停車 8.5→0秒（白兎）・5.1→0秒（蚕桑）、
# 蚕桑の遅れ +7〜9秒（設計メモ §10.113）
DISPATCH_GO_BAND = True
# 指令の本文（{station} に当該駅の名前）。運転調整は内容を3通りにする（学習では乱数で選ぶ。DQN の観測は種類〔one-hot〕だけ）
DISPATCH_TEXTS = {
    "sick": ["{station}で車内急病人発生（救護中）"],
    "accident": ["{station}で人身事故発生（運転見合わせ）"],
    "door": ["{station}で車両ドアが閉まらない（点検中）"],
    "emergency": ["{station}で非常停止ボタン動作（確認中）"],
    "adjust": ["{station}で車いすのお客様のご案内", "{station}でお客様の荷物捜索", "{station}で運転調整（乗降に時間を要している）"],
}
# 学習の先行の当該駅での停車[秒] = 最短 + 指数分布（平均）。上限を超えたら引き直す。上限は自列車が手前の駅で待ち切れる長さ
# （自列車の停車 DWELL_SUSPEND_S・時間切れ TIME_OVER_MARGIN_S の中）。人身事故は今までどおり（自列車の停車2分で運転見合わせ）
DISPATCH_DWELL_SAMPLE = {
    "sick": (180.0, 240.0, 720.0),
    "door": (180.0, 240.0, 720.0),
    "emergency": (120.0, 180.0, 720.0),
    "adjust": (40.0, 50.0, 210.0),
}
# 先行が当該駅にこれだけ止まっていて、自列車が手前の駅で待っていれば運転見合わせ（v22 までの「指令の時間＋120＋60秒」の代わり）
DISPATCH_SUSPEND_FWD_S = 900.0


def sample_dispatch_dwell(rng, dtype):
    """学習の先行の当該駅での停車[秒]（DISPATCH_DWELL_SAMPLE。無い種類は None＝先行の走行表のまま）。"""
    p = DISPATCH_DWELL_SAMPLE.get(dtype)
    if p is None:
        return None
    lo, mean, cap = p
    for _ in range(100):
        x = lo + rng.expovariate(1.0 / mean)
        if x <= cap:
            return float(x)
    return float(cap)


def dispatch_text(dtype, station_index, text=None):
    """指令交信の本文。station_index は STATION_INDICES 上の位置（0=羽前成田/1=白兎/2=蚕桑）。
    text（{station} を含む本文の型）を渡せばそれを使う（v23 の運転調整の3通り）。"""
    d = DISPATCH_TYPES.get(dtype or "none", DISPATCH_TYPES["none"])
    if (dtype or "none") == "none":
        return d["template"]
    name = STATION_NAMES_JA.get(STATION_INDICES[station_index], "次駅") if \
        station_index is not None and 0 <= station_index < len(STATION_INDICES) else "次駅"
    tpl = text or (DISPATCH_TEXTS.get(dtype, [d["template"]])[0] if DISPATCH_HIDE_DURATION else d["template"])
    return tpl.format(station=name)


def f_train_csv_for_dispatch(coast_speed, dtype, station_index):
    """指令交信の内容と整合する先行列車CSVを返す。

    指令が示す長時間停車を**先行列車の実軌道にも反映**しないと、
    「指令では5分停車と言っているのに先行は30秒で発車する」という矛盾したデータになる。
    """
    d = DISPATCH_TYPES.get(dtype or "none", DISPATCH_TYPES["none"])
    b, c = 30, 30
    if ROUTE != "base":
        # 【2026-11-20】ext5 は白兎・蚕桑とも30秒の走行表だけ（指令の当該駅の停車は環境の forward_dwell で変える。apex_ymulti のシナリオ・テストが必ず渡す）
        return f_train_csv(coast_speed, b, c)
    if (dtype or "none") == "adjust":
        if station_index == 1:
            b = 45
        elif station_index == 2:
            c = 45
    elif d["forward_dwell"]:
        if station_index == 1:
            b = int(d["forward_dwell"])
        elif station_index == 2:
            c = int(d["forward_dwell"])
    return f_train_csv(coast_speed, b, c)

# 標準運転曲線 v_std をどれだけ上回ってよいか[km/h]。
# 遅延回復モードでも、これを超える加速は減点する。
# 【根拠】白兎→蚕桑は標準運転時間130秒に対し最短118.8秒（余裕9%）しかないため、
# 少しでも遅れると required_speed が制限70km/hに張り付き、区間の96%が delay_recovery になる。
# そこで「遅延回復＝力行が正解」を無条件にすると、標準運転曲線より15km/h以上速く走り、
# 駅手前で強い制動をかけたあと100m手前から低速で這う運転になる（DQN実測）。
# 標準運転曲線は既に定時到着に必要な速度なので、それを大きく超えても到着はほとんど早まらない。
V_STD_OVER_TOL = 10.0

# --- 列車間隔の調整（後続列車がいる場合） ---
# 標準状態からの偏りの乖離がこの秒数以上なら間隔調整モードにする。
# 朝ラッシュ時の利用者にとって一定間隔での到着は定時性と同等に重要であり、
# 指令所が運転整理で重視するのも「一定間隔」と「機外停車の防止」である。
SPACING_DEVIATION_S = 45.0
# 走行中に吸収できるのはこの程度まで。これを超える乖離は駅に留まって調整する方が良い
# （乖離60秒を走行中に吸収するには区間平均速度が33km/h程度まで落ちる）。
SPACING_HOLD_DEVIATION_S = 60.0
# 【2026-11-26 v28・利用者の判断「遅れている電車より前を走る電車についても、駅で間隔調整をして列車の間隔が一定になるように」】
# 間隔調整のために発車予定を過ぎて駅に留まったら、乖離がこの秒数より負でなくなる（前後の間隔がほぼそろう）まで留まる。
# −60秒で発車すると約60秒ぶんの偏りが残る（協調のテスト M5_32 の B は鮎貝で −176 → −57秒で発車）。山形だけ（東西線 t27 は変えない）
SPACING_HOLD_END_S = 10.0
# 試しの切り替え（写しの比べ用。既定は入れる）: YMULTI_V28_HOLD=0 で上の「そろうまで留まる」を外す・YMULTI_V28_PUBHOLD=0 で指令の当該の列車の停車の見込みを H_b に入れない
V28_HOLD_UNTIL_EVEN = _os_route.environ.get("YMULTI_V28_HOLD", "1") != "0"
V28_PUB_DISPATCH_HOLD = _os_route.environ.get("YMULTI_V28_PUBHOLD", "1") != "0"
# 【2026-11-27 v29・利用者の判断】「信号に当たる場合（先行列車がまだ先の駅についていない場合など）があれば、早めに惰行する（テストケース21と同様な目安）。
# 列車間隔は統一されることが望ましいが、信号現示に当たる可能性があるときは駅間に停車することを避けるように適用する。整わなければ駅で調整」
# 「基本は所定の30秒のままでよい。突発的遅延を観測したらその時点で惰行・先行列車が出発したら状況に応じて再加速は既存と変わらず」。
# 駅間停車の見込み（所定）で、遅れを取り戻す走り（遅延回復の規則どおり）では先行に追いついて止められるか信号に抑えられ、標準運転なら追いつかない局面
# （v22 の重なり・stop_forecast_ymulti.rec_overlap）は、遅れの取り戻しより駅間停車防止（団子運転の帯）を優先する（v22〜v28 は LLM が選んだ）。
# 山形だけ（東西線 t27 は変えない）。False で v28 と同じ
V29_OVERLAP_BAND = _os_route.environ.get("YMULTI_V29_OVERLAP_BAND", "1") != "0"
# 【2026-12-04 日中の規則の下書き（設計図 §18.22・利用者「日中時間は列車の本数も少ないため、列車間隔調整モードは不要。列車が接近しすぎた場合は
# 駅間停車防止モードが必要だが、列車間隔の調整は駅でできるので走行中は除外してよい」）。決める前の試しのため既定は使わない（0）】
# 運転間隔（standard_headway＝先行がダイヤで何秒先に出発したか）が DAYTIME_HEADWAY_S 秒以上の行を日中とし、走行中は間隔調整モードを示さない
# （駅接近の目安・前詰まりの目安も当てない）。駅で間隔調整のために留まり始める乖離は DAYTIME_HOLD_DEVIATION_S 秒（今は60秒）。
# 0 以下か 10000 以上なら、日中は間隔調整のために駅に留まらない。山形だけ（東西線は変えない）
DAYTIME_HEADWAY_S = float(_os_route.environ.get("YMULTI_DAYTIME_HW", "0") or 0)
DAYTIME_HOLD_DEVIATION_S = float(_os_route.environ.get("YMULTI_DAYTIME_HOLD", "120") or 120)
# 日中の走行中に「到着間隔がそろう着時刻」（v18 の遅延回復の目標・v19 の通常運転で遅れそうなときの惰行の目標・v20 の案C〔それより早く着かないよう惰行〕）を
# どこまで使うか。"1"＝今までどおり全部・"0"＝使わない（目標の遅れ0＝定刻まで取り戻す）・"rec"＝取り戻すかどうか（v18）にだけ使い、
# 惰行で間隔を均す案C と v19 の目標は使わない（取り戻さないときは標準運転曲線で走り、間隔は駅でそろえる）
DAYTIME_RUN_TARGET = (_os_route.environ.get("YMULTI_DAYTIME_RUN_TARGET", "1") or "1").strip()
# 標準運転曲線 v_std をどれだけ下回ったら「減速しすぎ」とみなすか[km/h]。
# 【根拠】DQN実測で、駅の47m手前を v_std 29.2 に対し 10.9 km/h で惰行する行に
# 旧プロンプトは 0.9 を付けていた（delta_stop だけで判定し、遅すぎることを見ていなかった）。
# この状態は駅手前で40秒近く這うことになり、ノコギリ運転の温床になる。
V_STD_UNDER_TOL = 15.0
# 【2026-10-06】通常運転で v_std をこの値以上上回ったら「速すぎ」として、どのノッチでも報酬を0.5以下に抑える。
# 速すぎる状態で惰行に高い点を付けると「いったん行き過ぎてから惰行して高評価を積む」走り方が
# 標準運転より得になっていた（実測: v_std+5km/h で走る方が割引収益が約7点高い・設計メモ §10.26）。
# 「減速しすぎ」（V_STD_UNDER_TOL・上限0.4）と対になる規則。**巡航フェーズのみ**に当てる
# （出発直後は駅の数m手前から発車すると v_std が0になり、正しい加速まで「速すぎ」になるため）。
V_STD_OVER_CAP = 5.0
# 【2026-10-07】v_std をこの値以上上回ったら、上回った分に応じて報酬の上限を段階的に下げる（巡航・通常運転）。
# ＋5km/h以上だけの上限では、＋5の手前で惰行を続ける走り方（LLMは0.91と採点）が標準運転より得のままだった
# （設計メモ §10.28）。段階は prompt_ymulti.py と rule_reward_ymulti.py の表（＋2・＋3・＋4・＋5km/h）で揃える。
V_STD_OVER_GRADE_START = 2.0
# 【2026-10-09 v6】駅間で止まり、CBTC停止限界の手前この距離以内にいれば「先行を待って止まっている」とみなし、
# どのノッチも中立0.5にする（止まって待つしかない局面。実測で該当236行はすべて停止限界の10m手前で、
# それ以外の停止は100m以上手前で信号も開いている失速だった）。prompt_ymulti.py と rule_reward_ymulti.py で共有
WAIT_AT_LIMIT_M = 30.0
# 【2026-10-09 v6】モードが重複したとき、先行クリア残時間がこの秒数以下なら「先行がまもなく発車する見込み」として
# 駅間停車防止を緩めて遅延回復を重んじてよい（プロンプトの文面だけで使う）。実験11で「覆すのが妥当」だった
# B群（クリア残1〜30秒）の範囲に合わせた
ANTI_MID_STOP_OVERRIDE_CLEAR_S = 30.0
# ただし停止直前（この距離以内）は低速が正常なので判定しない[m]
FINAL_APPROACH_M = 20.0
# 【2026-11-04 v19・利用者の判断】通常運転で定刻に遅れそうなときの惰行（rule_reward_ymulti.normal_late_coast_case）。
# 巡航・次駅への減速フェーズで、今惰行すると次駅に定刻から NORMAL_LATE_COAST_S 秒以上遅れる見込み（後続がいて目標の遅れがあるときは
# 目標の着時刻から）で、v_std を NORMAL_LATE_UNDER_KMH 以上下回っていれば、惰行は早すぎる惰行（0.4）、力行で v_std まで戻すのが正しい（0.9）。
# 定刻に間に合う見込みなら v_std を下回る惰行も減点しない（省エネの惰行）。DQN（20261103004057_split）は通常運転の区間1で
# 加速が終わるとすぐ v_std−3〜5km/h で惰行し、蚕桑に6〜15秒遅れていた（報酬NN も v18 までの規則も 0.82〜0.93。設計メモ §10.79・§10.80）。
# 力行してから駅の制動パターンに当たるまで NORMAL_LATE_ROOM_S 秒未満の所（駅の近く）では当てない（力行してすぐ制動になる）
# 3秒は遅延回復の「今惰行しても定刻に着ける（加速は不要）」と同じ値（rule_reward_ymulti.RECOVERY_ONTIME_SLACK_S）。5秒では、定刻に出て
# 加速区間の終わりの50m手前で惰行する走り（着は4〜6秒遅れ）で見込みが3〜4秒にとどまり、規則が一度も当たらなかった（v18 と同じく得のまま）
NORMAL_LATE_COAST_S = 3.0
NORMAL_LATE_UNDER_KMH = 2.0
NORMAL_LATE_ROOM_S = 15
# 後続がいて到着間隔をそろえる目標の遅れ（reward_features_ymulti.recovery_target_delay）が NORMAL_LATE_TARGET_MIN_S 秒未満なら、
# この規則では定刻と比べる（rule_reward_ymulti.normal_late_target）。先行・後続とも定時でも乖離（headway_deviation）は数秒ずれており
# （Sim5_Bwd0s を標準曲線どおりに走らせると乖離の中央 −3.3〜−3.7秒・目標の遅れの中央 1.6〜3.8秒）、目標の着時刻とそのまま比べると
# 後続がいるだけで4秒ほど遅れても当たらず、加速区間の終わりの50m手前で惰行する走りが標準曲線どおりより得のままだった（52.70 対 51.44）
NORMAL_LATE_TARGET_MIN_S = 5.0

# 【2026-10-22（v11）利用者の判断】先行が次駅で標準停車を過ぎても止まっているとき（突発的な停車延長。駆け込み乗車によるドアの再開閉など）は、
# 加速をやめて惰行する。ただし惰行で駅間に止まるのは好ましくない（這ってでも駅に近づく）: 速度が CRAWL_RESTART_KMH 以下に落ちたら、
# 勾配を考えた目安の速度まで力行してから惰行に戻る。目安の速度は「そこから惰行して CRAWL_RESTART_KMH に落ちるまで、およそ
# CRAWL_COAST_LEG_S 秒かかる速度」（上り勾配ほど高い）を CRAWL_TOP_MIN_KMH〜CRAWL_TOP_MAX_KMH に収め、停止限界の制動パターン
# （CBTC の信号の速度）より CRAWL_SIGNAL_MARGIN_KMH 以上低くしたもの（rule_reward_ymulti.crawl_top_speed）
CRAWL_RESTART_KMH = 5.0
CRAWL_TOP_MIN_KMH = 20.0
CRAWL_TOP_MAX_KMH = 30.0
CRAWL_COAST_LEG_S = 30.0
CRAWL_SIGNAL_MARGIN_KMH = 5.0
# 先行が停車延長のあと発車した直後の判断（加速して遅れを取り戻すか、惰行のまま駅に向かうか）は LLM が決める（確定値なし。利用者の判断）。
# プロンプトの状況欄に「今から力行したとき、駅に止まるための制動を始めるまでの秒・距離」を算出して示す。ルール報酬は健全性チェック用の
# 目安として、制動までこの秒数以上あれば加速（力行0.9・惰行0.5）、なければ惰行で駅へ（惰行0.85・力行0.4）とする
# 【2026-10-26（v13）】この判断は下の目安の速度の規則（確定値）に置き換えた。POWER_ROOM_OK_S は v12 までの規則の控えとプロンプトの参考値にだけ残す
POWER_ROOM_OK_S = 20.0
# 【2026-10-26（v13）利用者の判断】先行が停車を延ばしたあと次駅を発車したら、加速して駅に向かってよい（間隔調整の前詰まり・減速しすぎ・
# 運転モードの表より優先。値は確定）。ただし加速しすぎるとすぐ制動に移ることになるので、加速する速度は 40〜50km/h 程度にする。
# 目安の上限は REACCEL_TOP_KMH と「今から力行してその速度に達し、REACCEL_COAST_S 秒惰行しても駅の制動パターンに当たらない速度」と
# 「信号の速度−CRAWL_SIGNAL_MARGIN_KMH」の低い方、下限は REACCEL_LOW_KMH と（上限−REACCEL_BAND_KMH）の低い方
# （rule_reward_ymulti.reaccel_band）。蚕桑まで300・350・400・500m なら上限は約41・44・46・49km/h（10〜20km/h から加速するとき）
REACCEL_TOP_KMH = 50.0
REACCEL_LOW_KMH = 40.0
REACCEL_BAND_KMH = 5.0
REACCEL_COAST_S = 5.0
# 這う速度（目安の速度＋5km/h）より速くても、v_std よりこれ以上遅ければ「先行に抑えられて遅くなっている」とみなし、再加速の規則を当てる
REACCEL_SLOW_GAP_KMH = 8.0
# 【2026-10-29（v15）利用者の判断】間隔調整で前が詰まっている（乖離が負）とき、駅を出たあとの加速の目安。
# 先行が次駅で所定の停車時間を過ぎても止まっていればその時点で惰行する（5km/h 以下に落ちたら這う速度まで力行。先行の停車延長と同じ）。
# それ以外（先行がまだ次駅に着いていない・着いて所定の停車時間内・次駅を発車済み）は、駅間に停車しない程度の速度＝目安 SPACING_FRONT_TOP_KMH
# 程度まで加速してから惰行で間隔を調整し、SPACING_FRONT_LOW_KMH 程度まで落ちたら、止まる前に目安まで力行し直す（v26: 惰行で駅に届くかによらない。
# 惰行を高く付けてよいのは後続との間隔のため〔案C〕か駅の制動パターンにすぐ当たるとき〔SPACING_FRONT_ROOM_S〕だけ）。
# 目安の上限は SPACING_FRONT_TOP_KMH と「力行してその速度に達し REACCEL_COAST_S 秒惰行しても駅の制動パターンに当たらない速度」と
# 「信号の速度−CRAWL_SIGNAL_MARGIN_KMH」の低い方、下限は SPACING_FRONT_LOW_KMH と（上限−SPACING_FRONT_BAND_KMH）の低い方
# （rule_reward_ymulti.spacing_front_band）。値は目安で、先行・後続の状況に応じて LLM が調整してよい（確定値ではない）
# 【2026-10-29 利用者の判断】学習のシナリオで、定時・前後に列車なし（テストの通常運転 Sim1_Normal と同じ条件）を引く確率
# （apex_ymulti.sample_scenario）。以前は先行なしのシナリオも遅れを0〜60秒の一様乱数で与えていたので「先行なし・後続なし・遅れ10秒未満」は
# 2.4%（0秒ちょうどは0%）しかなく、10/28 の DQN は通常運転のテストで方策が安定しなかった（遅れのあるテストの方が収益が高かった。設計メモ §10.64）
NORMAL_ONTIME_PROB = 0.10
NORMAL_ONTIME_EXACT_PROB = 0.7    # そのうち遅れ0秒ちょうど（残りは0〜NORMAL_ONTIME_JITTER_S 秒の一様乱数）
NORMAL_ONTIME_JITTER_S = 9.0
SPACING_FRONT_TOP_KMH = 40.0
SPACING_FRONT_LOW_KMH = 30.0      # 下限は利用者の回答には無く、提案した値（40km/h から惰行して上り勾配で約20秒）
SPACING_FRONT_BAND_KMH = 5.0
# 【2026-11-21 v26・利用者の判断】前詰まりで目安の速度より遅いとき、惰行を高く評価してよいのは「後続との間隔のため」（後続がいるときの着時刻・案C が当たる）か
# 「駅の制動パターンにすぐ当たる」（今から力行すると、駅に止まるための制動を始めるまで SPACING_FRONT_ROOM_S 秒未満）のときだけ。
# v15〜v25 の「目安より遅いが惰行で駅まで届くなら惰行0.9」は、長い下り（ext5 の蚕桑→鮎貝）で 5〜15km/h の惰行が満点のまま区間を396秒かけて
# 走る這う走りを得にしていた（目安どおり259秒）。15秒は通常運転の「力行してすぐ制動になる所」（NORMAL_LATE_ROOM_S）と同じ値
SPACING_FRONT_ROOM_S = 15

# 【2026-10-30（v16）利用者の判断】駅間停車の見込み（stop_forecast_ymulti）と、それを使う規則（設計メモ §10.68〜§10.72）。
# 先行が次駅を塞いでいて、先行の停車が突発的な遅延の上限（30秒）まで延びたら標準運転では駅間で止められる見込みのとき（駅間停車防止モード。
# v17 から「止められるか、信号に FC_HOLD_TOL_S 秒を超えて抑えられる」見込みのとき）:
# 利用者の帯（FC_BAND_TOP_KMH 程度まで加速し FC_BAND_LOW_KMH 程度まで惰行で落ちたら力行し直す。各ノッチ5秒以上）の上端を「止められない速度の上限」で抑える。
# 上限を超えていて惰行だけでは上限まで落とせないときは制動で落とす（制動は過剰ではない）。どの速度でも止められる（上限が FC_UNAVOIDABLE_CAP_KMH 以下）なら
# 惰行で停止限界へ近づき、惰行で止まってしまうなら FC_RESCUE_KMH 程度まで力行する。
FC_BAND_TOP_KMH = 50.0
FC_BAND_LOW_KMH = 30.0
FC_BAND_WIDTH_KMH = 5.0          # 上限が低いときの帯の幅（下端＝上限−5km/h）
FC_RESCUE_KMH = 20.0
FC_UNAVOIDABLE_CAP_KMH = 5.5
# 【2026-11-01（v17）利用者の判断】見込みの判定を「駅間で止められる」から「信号（CBTC）に抑えられる」に広げた（設計メモ §10.73・§10.74）。
# 延びたら標準運転で、駅間で止められるか、CBTC の信号で FC_HOLD_TOL_S 秒を超えて制動させられる（抑えられる）なら見込みあり。上限も
# 「止められず、抑えられる秒も FC_HOLD_TOL_S 以下の最大の速度」（信号に抑えられない速度の上限）。止められないだけの上限では、先行のすぐ後ろで
# CBTC の制動と力行を繰り返していた（先行の団子 d60 で 54km/h から 11秒の制動）。許容0秒は遅れ+7秒・3秒は+5秒で、制動→再力行はほぼ0（§10.73）
FC_HOLD_TOL_S = 3.0
# 【2026-11-02（v17）利用者の判断（案1）】団子運転の帯は先行の状態で続ける: いったん帯に入ったら、先行が自列車の次駅を発車するまでは
# （同じ駅間のあいだ）、見込みが「抑えられない」に戻っても帯を続ける。見込みで抑えられないあいだは、帯の上端を1秒に FC_BAND_RELAX_KMH ずつ
# FC_BAND_TOP_KMH まで緩める。1歩ごとの見込みだけで帯を決めると、3秒の境目で見込みが入れ替わるたびに帯と遅延回復が入れ替わり、
# 力行と制動を繰り返していた（規則の値で採点すると、帯に出入りを繰り返す走りの方が得だった。設計メモ §10.74・§10.75）
FC_BAND_RELAX_KMH = 1.0
# 【2026-11-02（v17）利用者の判断】先行の突発的な遅延を観測したら（先行が自列車の次駅で標準停車 STD_DWELL 秒を過ぎても止まっている）、
# 帯の中ではその時点で力行をやめて惰行し、追いついたら CBTC の信号に従って停止限界で止まる（駅間で止まってよい）。惰行で CRAWL_RESTART_KMH 以下まで
# 落ちたら、這って近づく目安の速度（rule_reward_ymulti.crawl_top_speed）まで力行してから惰行に戻る（v11 の「先行が予告なく停車を延ばしているとき」と同じ走り方。
# 値は確定・ノコギリ運転の上限と継続の加点は当てない）。帯の規則（下端で力行し直す）より優先する
# 先行が次駅を発車したあと、後続がいて乖離が −45〜0秒（加速すると後続との間隔が開く）なら、駅接近時（駅まで APPROACH_M 以内）の巡航は
# APPROACH_LOW_KMH〜APPROACH_TOP_KMH 程度出ていれば加速しなくてよい（惰行で駅に入る）。力行の値は利用者の判断で0.4（LLM の付け方に合わせる）。
# 乖離が −45秒以下は v15 の前詰まりの目安（SPACING_FRONT_*）。どちらも v13 の「停車延長後の発車直後」（40〜50km/h まで加速）より優先する。
APPROACH_M = 600.0
APPROACH_LOW_KMH = 30.0
APPROACH_TOP_KMH = 40.0
APPROACH_POWER_MID = 0.4
APPROACH_POWER_HIGH = 0.2

# 【2026-11-14（v22）利用者の判断】（設計メモ §10.107・§10.108）
# ①団子運転の帯の上端は今までどおり FC_BAND_TOP_KMH（50km/h）。ただし先行が自列車の次駅に止まっている（まだ発車していない）とき、
#   または先行の停止限界まで FC_BAND_NEAR_M 以内に近づいているときは FC_BAND_TOP_NEAR_KMH（45km/h）にする（stop_forecast_ymulti.band_target_top）。
#   試算（slowfwd_experiment_ymulti/v22案_20261113/）で、再力行の上限 45km/h は先行の団子で CBTC の強制制動 −32%・遅れ ±0（40km/h は −42%・+2秒）
FC_BAND_TOP_NEAR_KMH = 45.0
FC_BAND_NEAR_M = 300.0
# ②遅れていて遅延回復が要るときの駅間停車の見込みは、遅延回復の規則どおりの走り（目標の着時刻に間に合わない間は天井−FC_REC_CEIL_MARGIN_KMH まで力行し、
#   今惰行しても FC_REC_SLACK_S 秒以内で間に合えば惰行）で計算する（stop_forecast_ymulti.forecast の rec）。標準運転（v_std）で計算すると、遅延回復で加速して
#   上端を超えてから帯に入っていた（§10.106 の「規則の側」23%）。標準運転なら抑えられないが、遅延回復で走ると抑えられるときは、遅延回復と駅間停車防止を
#   両方示し、先行の発車の見込みと自列車が先行に追いつく見込みを比べて LLM が選ぶ（reward_features_ymulti.active_modes・rule_reward_ymulti.rec_overlap）
FC_REC_SLACK_S = 3.0
FC_REC_CEIL_MARGIN_KMH = 1.5
# ③先行が次駅を発車した直後の再加速（v13）で、駅まで APPROACH_M 以内・APPROACH_LOW_KMH 以上出ていて惰行で駅に届くなら、加速せず惰行で駅に入る
#   （目安: 力行 REACCEL_COAST_IN_POWER・惰行0.9・制動0.1。rule_reward_ymulti.after_overstay_reaccel_case）
REACCEL_COAST_IN_POWER = 0.4

# 【2026-11-05（v20）利用者の判断】利用者の5点（突発的な遅延が無ければ自列車を遅らせない・後続がいれば到着間隔を一定・遅延を観測した時点で惰行・
# 信号に従って減速し加速と減速を繰り返さない・先行が定時に発車したら間隔が保てる範囲で標準運転曲線まで加速）への対応（設計メモ §10.82・§10.83）。
# 案A: 駅間停車の見込みは「所定（30秒・先行が30秒以上遅れていれば45秒・指令の時間）＋観測した延び（超えた時間と同じくらい・最低15秒〔A案〕）」で判断する。
#   v16〜v19 は突発的な遅延の上限（30秒）まで延びる「最大」（60秒）で判断し、延びが起きなくても帯（30〜50km/h）の分だけ遅れていた（標準運転より
#   +6〜+23秒。§10.81）。延びを観測すると見込みが「抑えられる」に変わって帯に入り、観測した遅延の規則（惰行）が当たる（追いつく見込みがあるときだけ）。
#   stop_forecast_ymulti の fc_*_max の列（判定に使う見込み）をこの見込みで計算する（列の名前はそのまま）
FC_HOW = "所定"
# 案C: 後続がいて、到着間隔がそろう着時刻（定刻＋目標の遅れ〔v18・reward_features_ymulti.recovery_target_delay〕）が定刻より BALANCE_MIN_TARGET_S 秒以上
#   遅いとき、今惰行しても目標の着時刻から BALANCE_SLACK_S 秒以上は遅れない見込みなら 惰行0.9・力行0.3・制動0.2（目標より早く着かない。v_std より遅いことを
#   理由に惰行を減点しない）。今惰行すると BALANCE_SLACK_S 秒以上遅れるなら v19 の規則（力行で v_std へ戻す）。rule_reward_ymulti.balance_case
BALANCE_MIN_TARGET_S = 5.0
BALANCE_SLACK_S = 3.0
# 案B: 信号（CBTC）が先行で下がっている（制限速度−1km/h より低い）とき、速度が信号の速度−SIGNAL_FOLLOW_KMH 超（制動中は−SIGNAL_NEAR_KMH 超）は信号に従って
#   制動（制動0.9・惰行0.3・力行0.0）、信号の速度−SIGNAL_NEAR_KMH〜−SIGNAL_FOLLOW_KMH は惰行で信号から離れる（惰行0.9・制動0.6・力行0.05）、
#   先行がまだ自列車の次駅を発車していないあいだ、信号が今の速度＋SIGNAL_REPOWER_KMH 未満なら力行し直さない（力行0.2・惰行0.9・制動0.3）。
#   SIGNAL_MIN_KMH 未満・止まるための制動（実効停止余裕15m以下）・先行待ち・信号開通後の再加速は今までの規則。rule_reward_ymulti.signal_follow_case
SIGNAL_FOLLOW_KMH = 1.0
SIGNAL_NEAR_KMH = 3.0
SIGNAL_REPOWER_KMH = 10.0
SIGNAL_MIN_KMH = 10.0

# 【2026-10-23（v12）利用者の判断】後続列車がいて遅延回復モードが成立しているとき、後続のことを考えて遅れを取り戻す必要があるかを
# LLM が判断する（必要がなければ通常運転として評価）。判断の材料として「遅れをすべて取り戻したときの乖離の見込み」
# （今の乖離 − 2×通算の遅れ。取り戻すと先行に近づき後続から離れるので、乖離は取り戻した秒のおよそ2倍だけ負の側へ動く）を示し、
# その目安が −RECOVERY_BACKWARD_OPEN_S より負（後ろが開きすぎる）なら遅延回復は不要とする（ルール報酬はこの目安で下書きする）
RECOVERY_BACKWARD_OPEN_S = 45.0

# 【2026-10-23（v12）利用者の判断】エピソードが失敗で終わる操作は LLM が評価する（状況欄に失敗の理由を示す）。
# 環境は失敗した歩の状態に `episode_result`（"失敗: <理由>"）を書き、その評価で報酬を求め直す。
# 1歩分の評価だけでは、失敗で打ち切ったあとの報酬がゼロになる分（うまく走れば正の報酬がたまる）より小さく効かないので、
# DQN は**失敗した状態に、その評価のまま FAIL_ABSORB_S 秒留まった**とみなして終わりの値を足す
# （評価0.0なら −0.5×Σγ^k ≒ −72.6。apex_ymulti_split の Actor が計算する）。ルール報酬の下書きの値は FAIL_RULE_VALUE
FAIL_ABSORB_S = 180.0
FAIL_RULE_VALUE = 0.0
FAIL_PREFIX = "失敗: "
# 失敗の種類（環境の fail_reason の先頭の文字列 → 特徴量の名前・プロンプトの説明）
FAIL_TYPES = {
    "停滞（発車した駅から走り出さない）": ("fail_stall_depart", "発車したのに、先行に塞がれていないのに、発車した駅のホームで止まったまま走り出さない"),
    "停滞（駅から発車しない）": ("fail_stall_dwell", "先行に塞がれていないのに、駅に長く留まり続けた"),
    "停滞（ちんたら運転）": ("fail_stall_crawl", "信号に抑えられていないのに、ほとんど前に進まない"),
    "駅間停車（駅の手前で停止）": ("fail_mid_stop", "信号に抑えられていないのに、駅の手前（到着の範囲の外）で止まった"),
    "タイムオーバー": ("fail_timeover", "ダイヤから大きく遅れた（通算の標準時刻＋720秒を過ぎた）"),
    "オーバーラン": ("fail_overrun", "駅の停止位置を越えて止まれなかった"),
    "先行列車への異常接近": ("fail_collision", "先行列車に近づきすぎた"),
}

# 【2026-10-23 利用者の判断】区間1（白兎→蚕桑）の通常運転の経験を増やす。Actor が通しのエピソードを始めるとき、この確率で
# 白兎の停車をルール報酬の貪欲（定刻に発車。塞がれていれば待つ）で決めて、定刻に発車した区間1を DQN に走らせる
# （DQN が白兎で発車を10秒ほど遅らせて遅延回復モードに入る局所解に落ち、定刻に発車した区間1をほとんど走っていなかった）
ONTIME_DEPART_PROB = 0.3

# 【2026-10-22 A案・利用者の判断】列車が駅で標準停車を超えて止まっているとき、あと何秒止まるかの見込み。
# 以前は「超過の観測＋15秒」で、予告のない長い停車でも先行クリア残時間が15秒に張り付いた。駅間停車防止モードは
# 信号が下がるまで成立せず、遅れていれば遅延回復の力行（0.95）が高く評価され続け、「長く力行→強く制動」の
# 大きなノコギリ運転が DQN に得と見積もられていた（設計メモ §10.48）。**見込み（標準停車・遅延時の想定・指令の停車時間）を
# 超えて止まっている分は、超えた時間と同じくらいはまだ続く**と見込む（最低 OBSERVED_DWELL_LOOKAHEAD_S）。
# 指令で5分と分かっている停車の途中は、以前と同じく指令の見込みの残り。環境（先行の見積もり）と後続列車のモデル（自列車の見積もり）が共有する
OBSERVED_DWELL_LOOKAHEAD_S = 15.0


def expected_remaining_overstay(over_s):
    """標準停車を over_s 秒（＞0）超えて止まっている列車が、あと何秒止まるかの見込み[秒]。"""
    return max(OBSERVED_DWELL_LOOKAHEAD_S, float(over_s))

# --- 制御周期（time_step）の段階化（2026-09-12 追加・設計メモ §10.15）---
# 従来は「駅手前100m以内は一律0.1秒」だったが、複数駅間では駅接近が2回になり
# **全訪問の6割が0.1秒刻み**になっていた（実測 cycle23700 で 13,109/21,996 行）。
# 0.1秒刻みでは
#   ・1決定あたりの報酬が ×(dt/base_dt)=0.1 に縮む（実測 |step_reward| 0.2477 → 0.0245）
#   ・ノッチを5秒保持するのに50回連続で同じ行動を選ぶ必要がある
#     （実測: 駅手前100mでノッチ保持が5秒以上の割合は **0%**、平均1.1秒）
# ため、ノコギリ運転から抜け出せない。単一区間の apex2 は駅接近が1回・かつ終端だったので
# 巡航を32本のノッチで走り切れていた（保持5秒以上が91%）。
# 0.1秒の分解能が本当に要るのは停止直前だけなので、中間段を入れて意思決定回数を減らす。
# 【実測でのスイープ】標準運転曲線の方策で1エピソード走らせたときの
# （総ステップ / 駅手前100m内のステップ / 停止位置誤差の平均・最大）
#   旧 100m以内すべて0.1秒 … 655 / 349 / 0.09m / 0.17m
#   20m・15km/h            … 491 / 185 / 1.72m / 2.24m   ← 回数は減るが精度が落ちる
#   **20m・25km/h（採用）**  … 536 / 230 / 0.60m / 1.20m
#   40m・30km/h            … 612 / 306 / 0.60m / 1.20m   ← 精度は同じで回数が減らない
# 停止窓は −10m/+5m なので 1.2m は十分内側。DQNの実際の停止誤差（+5〜6m）は
# 方策側の問題であって制御周期の分解能ではない。
# 【2026-09-13 改訂】速度条件（FINAL_APPROACH_SPEED）は**撤去**した。
# 「駅まで100〜20m かつ 25km/h超」で0.5秒にしていたが、DQNは100m地点を中央値23.6km/hで
# 通過しており（標準運転曲線なら45km/h前後）、条件を満たす行が**全体の0.9%**しか無く
# 実際に0.5秒刻みになったのは走行行の**1.2%**だった（実測 run 20260912225010 cycle13400）。
# 「まともに走っている列車」を前提にした条件で、ちんたら運転に陥った列車には発動しない。
# 距離だけで切れば駅手前100m以内の**91.7%**が0.5秒刻みになる。
# 低速ほど0.1秒の分解能は不要（10km/hなら0.5秒でも1.4m）なので精度面の理屈も通る。
# 【最終接近距離のスイープ実測】標準運転曲線の方策・停止位置誤差（白兎/蚕桑）
#   20m … 0.5秒42step / 0.1秒143step / +2.24m / +1.20m
#   **40m（採用）** … 0.5秒30 / 0.1秒200 / **+0.01m** / +1.20m
#   60m … 0.5秒19 / 0.1秒255 / +0.01m / +1.20m
# DQNの実訪問（run 20260912225010 cycle13400）で0.5秒刻みになる行の割合は
#   20m → 駅手前100m内の91.7%（全走行行の72.4%）
#   40m → 87.6%（69.2%）   ← 被覆はほぼ同じで停止精度は 2.24m → 0.01m
# なので 40m を採る。
STATION_APPROACH_KM = 0.100     # ここから制御周期を細かくする[km]
FINAL_APPROACH_KM = 0.040       # ここから最も細かい周期にする[km]（FINAL_APPROACH_M とは独立）

# 【2026-09-13 追加】信号に抑えられて停止している間は停車中と同じ粗い周期にする。
# 止まったままの状態が0.1秒刻みで大量に生成され、しかも駅手前なので
# priority_correction が最大50でリプレイを占めていた
# （実測 run 20260911151610 cycle10200 で**全走行行の25.7%**・5,502行）。
SIGNAL_HOLD_SPEED = 1.0         # これ未満かつ信号抑止中なら粗い周期にする[km/h]
APPROACH_STEP_RATIO = 0.5       # 駅手前100m〜20m（かつ15km/h超）の周期倍率
FINAL_STEP_RATIO = 0.1          # 最終20m以内／低速時の周期倍率（従来と同じ）

# =============================================================================
# 運転モード
# =============================================================================
# 既存 reward_features.MODE_CLASSES（normal/delay_recovery/anti_mid_stop/spacing）に
# 第5のモード hold_at_station（駅停車中の発車判断）を加えたもの。
# 後続列車は本フェーズでは扱わないため spacing は非アクティブ（one-hotの枠だけ確保）。
MODE_CLASSES = ["normal", "delay_recovery", "anti_mid_stop", "spacing", "hold_at_station"]
MODE_CLASSES_ACTIVE = ["normal", "delay_recovery", "anti_mid_stop", "hold_at_station"]
MODE_DIM = len(MODE_CLASSES)
MODE_INDEX = {m: i for i, m in enumerate(MODE_CLASSES)}

# =============================================================================
# 【2026-11-20 v25・利用者の判断】遅延回復で急な下り（勾配 −10‰ 以上の下り）を走るとき（docs_マルチエージェント_設計.md §17）
# =============================================================================
#   ・制限速度 −5km/h で惰行する（3ノッチでは定速が出せず、惰行すると重力で速度が上がる）
#   ・制限速度を超えそうになったら（制限速度の2km/h 手前で、惰行の加速度が正）、制限速度 −5km/h まで制動で落とす
#   ・平坦や上り勾配に移ったらその時点で惰行。上り勾配で速度が落ちたら、今までの遅延回復の規則（維持帯）で評価する
#   ・抑速の制動（数秒）と、そのあとの惰行はノコギリ運転にしない（合理的理由の一覧）
# 今の2区間（base）には −10‰ より急な下りが無い。ext5 の蚕桑→鮎貝（−10〜−12.5‰ が1.7km）で効く。
# 規則が無いと、遅延回復で惰行のまま70km/h を超え（最大71.7km/h）、超えても制動が惰行より低かった（rule_reward_ymulti の1歩貪欲）
STEEP_DOWN_GRADE = -10.0          # 勾配がこれ以下（下りがこれ以上急）を急な下りとする[‰]
STEEP_DOWN_MARGIN_KMH = 5.0       # 急な下りでは制限速度 −5km/h で惰行する
STEEP_DOWN_NEAR_KMH = 2.0         # 制限速度のこの手前で惰行の加速度が正なら「超えそう」として制動する[km/h]

# =============================================================================
# 【2026-11-24 v27・利用者の依頼】制限速度を超えないための制動（山形の行。どのモード・フェーズでも・値は確定。docs_マルチエージェント_設計.md §17.10）
# =============================================================================
# 「制限速度を超えそうな場合に制動をかけられるようにしたい。前方の制限速度に当たりそうな場合（制限速度の現示が低くなるような場合）、
#  または、下り勾配で次のステップで制限速度をオーバーしてしまうような状況」。
#   ・判断した時点の状態から惰行のまま1秒進むと上限（制限速度。前方で制限速度が下がるなら、その地点で新しい制限速度まで常用制動で
#     落とせる速さ＝制動パターン）を超えるとき、①惰行しても速度が上がる下り勾配 ②制動パターンが効いている ③惰行しても上限を
#     LIMIT_OVER_TOL_KMH より超えたまま、のどれかなら LIMIT_GUARD_VALUES（rule_reward_ymulti.limit_guard_case）
#   ・制限速度を LIMIT_OVER_TOL_KMH 超えたら LIMIT_OVER_VALUES（v26 までは力行0.0・惰行と制動0.3〔質問中〕。信号の超過〔v20 案B〕と同じ値にした）
#   ・この制動と、そのあとの惰行（速度が上限 −LIMIT_GUARD_SAW_KMH 以上）はノコギリ運転にしない
# 東西線の行は T1（ATC の先読みの線・rule_reward_ymulti.atc_brake_case）が受け持つので当てない（東西線の文面 t27 は変えない）。
# 5駅の DQN（11/24）は蚕桑→鮎貝の −10〜−12.5‰ で制限70km/h を最大79.5km/h まで超えて惰行した（遅延回復1,001歩・通常運転87歩）
LIMIT_GUARD_LOOKAHEAD_S = 1.0     # 「次の歩」＝判断した時点からこの秒数だけ惰行したとき
LIMIT_OVER_TOL_KMH = 0.5          # 制限速度をこの値より超えたら「超えている」（v6 からの値）
LIMIT_GUARD_SAW_KMH = 5.0         # 上限からこの値以内での 制動⇔惰行 はノコギリ運転にしない
LIMIT_GUARD_VALUES = {"力行": 0.0, "惰行": 0.3, "制動": 0.9}   # 超えそう（信号にぶつかりそう〔案B〕・ATC〔T1〕・v25 と同じ値）
LIMIT_OVER_VALUES = {"力行": 0.0, "惰行": 0.2, "制動": 0.5}    # 超えている（信号の超過〔案B〕と同じ値）

# 【2026-11-26 利用者の依頼「制限速度と現在速度のマージンを入れることと、エピソードを強制的に打ち切ることを実装し、治るか検証」】
# 5駅の DQN が蚕桑→鮎貝の下りで制限速度を超える（v27 の報酬でも続けて学んだだけでは減らない・設計図 §17.11・§18.8）への対策。
# どちらも環境変数で入れたときだけ効く（既定は今までどおり。学習の入口 apex_ext5_ymulti.py の --limit-obs・--overspeed-fail が入れる）。
#   YMULTI_LIMIT_OBS=1      … DQN の観測の末尾に2次元を足す（63 → 65次元・environment_ymulti._limit_obs）:
#                             「制限速度 − 今の速度」（÷LIMIT_OBS_SCALE_KMH）と「上限 − 惰行のまま1秒進んだときの速度」
#                             （÷LIMIT_OBS_COAST_SCALE_KMH。上限・1秒は v27 の limit_guard_bound・LIMIT_GUARD_LOOKAHEAD_S と同じ）。
#                             どちらも ±1 に頭打ち（負＝超えている／惰行しても超える）。下りの惰行の加速は約0.12km/h/秒、打ち切りの境目は
#                             +0.5km/h なので、境目の前後が見分けられる細かさにした（÷10km/h では 0.5km/h が 0.05 にしかならない）
#   YMULTI_OVERSPEED_FAIL=1 … 走行中に制限速度を OVERSPEED_FAIL_TOL_KMH より超えたら失敗として打ち切る（理由 OVERSPEED_FAIL_REASON）。
#                             許容は v27 の「超えている」と同じ +0.5km/h。打ち切った歩の失敗の値は OVERSPEED_FAIL_VALUE
#                             （ほかの失敗と同じく、その評価のまま FAIL_ABSORB_S 秒留まったとみなす。0.0 なら約 −72.6）
LIMIT_OBS = _os_route.environ.get("YMULTI_LIMIT_OBS", "0") == "1"
OVERSPEED_FAIL = _os_route.environ.get("YMULTI_OVERSPEED_FAIL", "0") == "1"
OVERSPEED_FAIL_TOL_KMH = LIMIT_OVER_TOL_KMH
OVERSPEED_FAIL_REASON = "制限速度超過"
OVERSPEED_FAIL_VALUE = 0.0
LIMIT_OBS_SCALE_KMH = 5.0         # 今の余裕（±5km/h まで見える）
LIMIT_OBS_COAST_SCALE_KMH = 2.0   # 1秒惰行したあとの余裕（境目の前後を細かく。v27 の「1秒惰行すると超える」の境目）

# =============================================================================
# 出力先（既存系統と絶対に混ぜない）
# =============================================================================
# 【2026-11-20】ext5 は名前の末尾に _ext5 を付けた別のフォルダ（base の表・データ・学習結果を上書きしない）
STANDARD_CURVE_DIR = "standard_curve_ymulti" + ROUTE_SUFFIX
HEADWAY_TABLE_DIR = "headway_table_ymulti" + ROUTE_SUFFIX          # 間隔の標準表（headway_table_ymulti）
STOP_FORECAST_CACHE_DIR = "stop_forecast_cache" + ROUTE_SUFFIX     # 区間ごとの惰行の着の表（stop_forecast_ymulti）
EVAL_CSV_DIR = "評価用csv_Yamagata" + ROUTE_SUFFIX
EVALUATED_DIR = "評価済ログ_Yamagata" + ROUTE_SUFFIX
TRAIN_CSV_DIR = "train_reward_csv_direct_Yamagata" + ROUTE_SUFFIX
DATA_DIR = "data_ymulti" + ROUTE_SUFFIX

# 報酬NNの成果物（既存の direct_reward_model2.h5 等を絶対に上書きしないよう名前を分ける）
# 【2026-11-05】報酬NN のフォルダ。空なら作業フォルダ直下（本番の名前）。環境変数 YMULTI_REWARD_NN_DIR で別のフォルダの
# 報酬NN を学習・読み込みできる（乱数の種を変えた学習の比べなど）。
# 写し v19_staging の既定は reward_nn_v19_ymulti（v18 の報酬NN で学習中の DQN 20261105014902_split が1000サイクルごとに
# 本体の direct_reward_*_ymulti.* を読み直すので、写しで学習・確認する v19 の報酬NN は別のフォルダに置く）。本体へ写すときは既定を "" にする
import os as _os
# 【2026-11-14 v22】写し v22_staging の既定は reward_nn_v22_ymulti だった。本体へ写したので既定は ""（本番の名前）
# 【2026-11-20】ext5 の既定は reward_nn_ext5_ymulti（本番の名前の報酬NN〔base〕を読み書きしない。今の報酬NN を ext5 で使うときは
# YMULTI_REWARD_NN_DIR に本番と同じ中身のフォルダ〔例: reward_nn_v24_ymulti_seed42〕を指定する）
REWARD_NN_DIR = _os.environ.get("YMULTI_REWARD_NN_DIR", "" if ROUTE == "base" else "reward_nn_ext5_ymulti")
_NN_PREFIX = (REWARD_NN_DIR.rstrip("/") + "/") if REWARD_NN_DIR else ""
REWARD_MODEL_PATH = _NN_PREFIX + "direct_reward_model_ymulti.h5"
REWARD_GATE_PATH = _NN_PREFIX + "direct_reward_gate_ymulti.h5"
REWARD_SCALER_PATH = _NN_PREFIX + "direct_reward_scaler_ymulti.pkl"
REWARD_MANIFEST_PATH = _NN_PREFIX + "direct_reward_manifest_ymulti.json"


# =============================================================================
# ダイヤの通算（複数駅間）
# =============================================================================
def scheduled_arrival_times():
    """各駅の標準到着時刻[秒]（起点駅の発車を0とする通算ダイヤ）。

    戻り値の長さは len(STATION_INDICES)。先頭は 0.0（起点駅の発車時刻）。
      羽前成田発 0 → 白兎着 180 → （標準停車30秒）→ 白兎発 210 → 蚕桑着 340
    """
    times = [0.0]
    t = 0.0
    for k, rt in enumerate(RUNNING_TIMES):
        t += rt
        times.append(t)
        t += std_dwell(k + 1)   # 次の区間の発車は標準停車のぶん後ろへ（【2026-11-20】駅ごと。山形はどの駅も STD_DWELL）
    return times


def scheduled_departure_times():
    """各駅の標準発車時刻[秒]（終着駅の要素は None）。"""
    arr = scheduled_arrival_times()
    out = []
    for k in range(len(arr)):
        if k == len(arr) - 1:
            out.append(None)
        elif k == 0:
            out.append(0.0)
        else:
            out.append(arr[k] + std_dwell(k))
    return out


def total_scheduled_time():
    """起点駅発車から終着駅到着までの累積標準ダイヤ[秒]"""
    return scheduled_arrival_times()[-1]


def scheduled_arrival_times_for(running_times):
    """運転時分の並びを指定した各駅の標準到着時刻[秒]（2026-11-20。古い行〔base〕の量を路線の設定によらず計算するため）。"""
    times = [0.0]
    t = 0.0
    for rt in running_times:
        t += rt
        times.append(t)
        t += STD_DWELL
    return times


def std_dwell(k=None):
    """【2026-11-20】駅 k（STATION_INDICES 上の位置）の標準停車時間[秒]。山形はどの駅も STD_DWELL（30秒）。
    東西線は時刻表の時間帯の型（8時台 東陽町60・木場55・門前仲町55・茅場町70・日本橋55秒）。k が分からなければ STD_DWELL。"""
    d = _ROUTES[ROUTE].get("dwell")
    if d is None or k is None:
        return STD_DWELL
    try:
        return float(d[int(k)])
    except (TypeError, ValueError, IndexError):
        return STD_DWELL


def dwell_min(k=None):
    """駅 k の最低停車時間[秒]（これ未満では発車できない。環境の禁止）。山形は DWELL_MIN（30秒）。東西線の7〜9時台は時刻表の停車時間
    （遅れていても縮めない＝駅で遅れを取り戻さない。利用者の判断）で、標準停車時間と同じ。10〜12時台は stay_a_time（全時間帯に広げるとき）。"""
    if _ROUTES[ROUTE].get("dwell") is None or k is None:
        return DWELL_MIN
    return std_dwell(k)


HORIZON_STATIONS = 2   # 【2026-11-20】残りの駅数・残りの距離・残りの時間は「2駅先まで（終着が近ければ終着まで）」で数える（今の2区間では値が変わらない）


def horizon_station(section):
    """区間 section を走っている（または section の発車駅に止まっている）ときの「2駅先」の駅（STATION_INDICES 上の位置）。"""
    return min(int(section) + HORIZON_STATIONS, len(STATION_INDICES) - 1)


# =============================================================================
# 【2026-11-20】東西線（ROUTE "tozai"）の路線・車両の値（上で山形の値を決めたあと、東西線のときだけ上書きする）
# =============================================================================
if LINE == "tozai":
    import config_tozai as _CT
    STD_DWELL = 60.0                         # 駅が分からないときの代表（8時台の東陽町）。駅ごとの値は std_dwell(k)
    DWELL_MIN = 55.0                         # 同（8時台の最短）。駅ごとの値は dwell_min(k)
    STD_DEPARTURE_INTERVAL = 140.0           # 8時台の運転間隔（2分20秒）
    TRAIN_LENGTH_KM = _CT.TRAIN_LENGTH_KM    # 15000系10両・200m
    CBTC_STOP_LIMIT_KM = _CT.CBTC_STOP_LIMIT_KM
    CBTC_HEAD_MARGIN_KM = _CT.CBTC_HEAD_MARGIN_KM      # 先行の先頭から250m 手前が停止限界
    COLLISION_MARGIN_KM = _CT.COLLISION_MARGIN_KM      # 先行の最後尾から20m で異常接近
    ATC_GUARD_KMH = _CT.ATC_GUARD_KMH
    F_TRAIN_DIR = "input/f_train_ymulti" + ROUTE_SUFFIX
    F_TARGET_POSITION = float(_CT.STATIONS[-1]["position"]) + float(_CT.F_RUNOFF_KM)   # 先行を走らせ切る遠方の目標（九段下の先）
    F_TOTAL_SECONDS = 2400
    BACKWARD_RUNOFF_KM = 1.2                 # 後続列車の出る仮想の駅（東陽町の手前。backward_train_tozai と同じ）
    REWARD_NN_DIR = _os.environ.get("YMULTI_REWARD_NN_DIR", "reward_nn_tozai_ymulti")
    _NN_PREFIX = (REWARD_NN_DIR.rstrip("/") + "/") if REWARD_NN_DIR else ""
    REWARD_MODEL_PATH = _NN_PREFIX + "direct_reward_model_ymulti.h5"
    REWARD_GATE_PATH = _NN_PREFIX + "direct_reward_gate_ymulti.h5"
    REWARD_SCALER_PATH = _NN_PREFIX + "direct_reward_scaler_ymulti.pkl"
    REWARD_MANIFEST_PATH = _NN_PREFIX + "direct_reward_manifest_ymulti.json"
    # 【2026-11-21 利用者の判断】東陽町は始発駅。時刻表どおりに出発し、先行が遅れたときは先行の東陽町の出発から最低この秒数あけて出る
    # （先行の状況によっては出発しない。これは発車判断で LLM が判断する）
    ORIGIN_MIN_INTERVAL_S = 90.0
    # 時間帯（標準の到着間隔＝運転間隔の基準として LLM に渡す。全時間帯に広げるときに時間帯ごとの値にする）
    TIME_PERIOD_JA = "8時台"
    # 先行の団子の学習の出発間隔（山形の 75〜125秒＝運転間隔 −45〜+5秒 と同じ幅）
    F_SLOW_HEADWAY_TRAIN = (STD_DEPARTURE_INTERVAL - 45.0, STD_DEPARTURE_INTERVAL + 5.0)
    # 【2026-11-21 利用者の判断（案A）】間隔調整のしきい値を東西線用にする。山形の 60秒（走行中に吸収できる乖離＝運転時分÷3。
    # 羽前成田→白兎 180秒を240秒で走ると平均33km/h）と同じ原理で、次の区間の運転時分÷3 を木場・門前仲町・茅場町で平均（36.7・55・20 → 37秒）。
    # 間隔調整モードに入るのは山形の比（45:60）で 28秒。同じ乱れでも東西線の乖離は山形の半分以下（|乖離| の95%点 走行中44秒・発車判断41秒。
    # 山形は99・77秒）で、山形の値のままでは間隔調整がほとんど入らない（docs_東西線_設計.md §3.5.1）
    SPACING_DEVIATION_S = 28.0
    SPACING_HOLD_DEVIATION_S = 37.0
    # 評価用データ・評価済み・学習データのフォルダ（10/24 の *_tozai 系の 評価用csv_Tozai などと分ける）
    EVAL_CSV_DIR = "評価用csv_Tozai_ymulti"
    EVALUATED_DIR = "評価済ログ_Tozai_ymulti"
    TRAIN_CSV_DIR = "train_reward_csv_direct_Tozai_ymulti"


if __name__ == "__main__":
    import codecs as _c
    import pandas as _pd
    with _c.open("./input/Station.csv", "r", "utf-8", "ignore") as f:
        st = _pd.read_csv(f)
    print("=== 山形鉄道フラワー長井線・複数駅間版（3ノッチ） ===")
    arr = scheduled_arrival_times()
    dep = scheduled_departure_times()
    for k, idx in enumerate(STATION_INDICES):
        pos = float(st["position"][idx])
        d = f"{dep[k]:7.1f}" if dep[k] is not None else "      -"
        print(f"  [{idx}] {STATION_NAMES_JA[idx]:<6} {st['name'][idx]:<12} "
              f"位置 {pos:8.4f} km / 標準到着 {arr[k]:7.1f}s / 標準発車 {d}s")
    for k, rt in enumerate(RUNNING_TIMES):
        a = float(st["position"][STATION_INDICES[k]])
        b = float(st["position"][STATION_INDICES[k + 1]])
        print(f"  区間{k}: {STATION_NAMES_JA[STATION_INDICES[k]]} → "
              f"{STATION_NAMES_JA[STATION_INDICES[k+1]]}  {(b-a)*1000:7.1f} m / "
              f"標準運転時間 {rt:.0f}s（Station.csv値 {RUNNING_TIMES_CSV[k]:.0f}s）")
    print(f"  累積標準ダイヤ（起点発→終着着）: {total_scheduled_time():.0f} 秒")
    print(f"  停車: 標準{STD_DWELL:.0f}s / 最低{DWELL_MIN:.0f}s / 最大{DWELL_MAX:.0f}s")
    print(f"  CBTC: 先行の先頭から {CBTC_HEAD_MARGIN_KM*1000:.0f} m 手前が停止限界"
          f"（列車長{TRAIN_LENGTH_KM*1000:.0f}m + 停止限界{CBTC_STOP_LIMIT_KM*1000:.0f}m）")
    print(f"  先行パターン数: {len(ALL_F_TRAIN_CSVS)} 種"
          f"（惰行{len(F_COAST_SPEEDS_TRAIN)}種 × 停車組合せ{len(F_DWELL_PAIRS)}種）")
    print(f"  CBTC行動制限の安全余裕: {CBTC_GUARD_KM*1000:.0f} m")
    print("\n  指令交信")
    for k in DISPATCH_ORDER:
        d = DISPATCH_TYPES[k]
        fd = f"先行{d['forward_dwell']:.0f}秒停車" if d["forward_dwell"] else "—"
        tm = f"停車{d['terminate_after_dwell']:.0f}秒で終了" if d["terminate_after_dwell"] else "—"
        cb = f"+{d['clear_bonus']:.0f}秒" if d["clear_bonus"] else "—"
        print(f"    {k:<10} {dispatch_text(k, 2):<22} {fd:<14} クリア上乗せ {cb:<6} {tm}")
