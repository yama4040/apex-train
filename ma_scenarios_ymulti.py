# -*- coding: utf-8 -*-
"""
複数列車の協調運転（マルチエージェント化）の**テストケースとエピソードの引き方**（2026-11-16・`docs_マルチエージェント_設計.md` §6.2・§8.2）。
【2026-11-25】路線が5駅（YMULTI_ROUTE=ext5）なら、協調のテストは M5_00〜M5_34（ma_cases_ext5・5本。11/26 に M5_24〜M5_32、12/04 に日中の急病人 M5_33・後続の180秒遅れ M5_34 を足した）、ランダム評価は
sample_eval_episode_ext5（4〜5本・突発的な遅延は白兎・蚕桑・鮎貝・指令は4駅）。今の2区間（base）は今までと同じ（乱数の引き方も同じ）。
学習（M2）のエピソードの引き方は ext5 なら sample_train_episode_ext5（3〜5本。11/25 利用者「マルチバージョンの DQN を作成し学習を開始」）。

シナリオは次の辞書（multi_train_sim_ymulti.MultiTrainSim.setup に渡す）:
    {"name": "MA03", "desc": "...",
     "trains": [{"name": "A", "D": 0.0, "delay": 0.0, "extra": {1: 30.0}}, ...],
         D      … ダイヤの羽前成田の発車（通算時刻・秒）
         delay  … 初期の遅れ（羽前成田の着・発が遅れる）
         extra  … 駅で発車できない時間の足し {0=羽前成田/1=白兎/2=蚕桑/3=鮎貝/4=四季の郷: 秒}（突発的な遅延。本人にも後ろにも知らせない）
     "replay": {"csv": 走行表, "headway": 先頭の列車より何秒前に羽前成田を出たか, "forward_dwell": {1: 秒, 2: 秒}}
               （指定しなければ、ダイヤどおりの先行〔lead_replay〕を先頭の前に置く。lead=False で置かない）,
     "tail":   None か {"delay": 秒, "interval": 秒}（最後尾の後ろのルールの後続）,
     "dispatch": None か {"type": 種類, "station": 1=白兎/2=蚕桑/3=鮎貝/4=四季の郷, "train": 当該の列車の番号（0始まり）か "replay",
                          "dwell": 当該の列車の当該駅での停車[秒]（省略は種類の目安）, "text": 本文の型（省略可）}
                 （2026-11-18〜 後ろの全列車が観測する。待つ指令なら k 本後ろの列車は「前の列車が止まる駅」の手前で待つ）,
     "beta": 乗降の延び（停車＝30秒＋β×（前の列車の発車から自分の到着まで − 標準））}

実行（一覧の表示）: uv run python ma_scenarios_ymulti.py　／　5駅: YMULTI_ROUTE=ext5 uv run python ma_scenarios_ymulti.py
　　　　　　　　　　　東西線（2026-12-04・MT_00〜MT_34〔日中の3ケースを除く32ケース〕）: YMULTI_ROUTE=tozai uv run python ma_scenarios_ymulti.py
"""
import random

import config_ymulti as CFG

NAMES = "ABCDEFGH"
HW = CFG.STD_DEPARTURE_INTERVAL
# 【2026-11-18 利用者の判断】「60秒間隔で列車が走ることはまずないため、標準120秒、列車が詰まり始めたら90秒間隔となることもある」。
# 予定の間隔は120秒（半分）か90〜119秒、羽前成田を発車する予定（ダイヤ＋初期の遅れ）で見た前の列車との間隔は MIN_HW 以上にする
# （前の列車が遅れていれば後ろの列車にも遅れを伝える）。駅で止まる時間の延び・団子の先行などで走っている途中に詰まるのはかまわない。
MIN_HW = 90.0
STD_HW_PROB = 0.5
# 【2026-12-04 東西線】8時台の運転間隔は140秒（CFG.STD_DEPARTURE_INTERVAL）。詰まり始めの間隔は単独のテストの出発間隔（140・110・80秒）の110秒にする
# （山形の 120秒に対する 90秒と同じく、予定の間隔の下限。始発駅の最小の出発間隔 CFG.ORIGIN_MIN_INTERVAL_S〔90秒〕より広い）
TOZAI = CFG.LINE == "tozai"
if TOZAI:
    MIN_HW = 110.0
# 【2026-12-17】東西線の協調のテストケースの組（tc＝新しいテストケース〔既定〕・mt＝12/04〜12/17 の MT_00〜MT_34）
import os as _os
TOZAI_CASESET = (_os.environ.get("YMULTI_MA_CASESET", "tc") or "tc").strip().lower()
# 【2026-12-17 利用者のテストケース案】東陽町の最小の間隔（前の列車が東陽町を発車してから次の列車が東陽町に着くまで）
TC_GAP_CBTC = 60.0
TC_GAP_ATC = 90.0
# 学習のエピソード（sample_train_episode_tozai）にも、東陽町で1本が60〜120秒遅れて後ろが最小の間隔で詰まる場面を入れる（YMULTI_TC_TRAIN=0 で 12/17 までと同じ）
TC_TRAIN = _os.environ.get("YMULTI_TC_TRAIN", "1") != "0"


def _sample_hw(rng):
    """予定の間隔[秒]: 標準120秒（STD_HW_PROB）か、詰まり始めの90〜119秒。"""
    return float(HW) if rng.random() < STD_HW_PROB else float(rng.randint(int(MIN_HW), int(HW) - 1))


def _keep_min_gap(delays, n, hw):
    """前の列車との発車の間隔が MIN_HW 未満にならないよう、後ろの列車の遅れを引き上げる（遅れの伝わり）。"""
    out = {i: float(delays.get(i, 0.0)) for i in range(n)}
    for i in range(1, n):
        out[i] = max(out[i], out[i - 1] - (hw - MIN_HW))
    return {i: v for i, v in out.items() if v > 0.0}


def _trains(n, interval=HW, D=None, delays=None, extra=None):
    D = list(D) if D is not None else [i * float(interval) for i in range(n)]
    out = []
    for i in range(len(D)):
        out.append({"name": NAMES[i], "D": float(D[i]),
                    "delay": float((delays or {}).get(i, 0.0)),
                    "extra": dict((extra or {}).get(i, {}))})
    return out


def lead_replay(trains):
    """先頭の前に置く、ダイヤどおりの走行表の先行（惰行65km/h・停車30秒＝標準運転曲線とほぼ同じ）。

    先頭の列車に先行がいないと、列車間隔の乖離が「先行までの間隔＝上限600秒」から計算されて＋500秒前後の
    「後ろが詰まっている」に張り付く（一致テスト3で＋525秒）。単独版でも後続だけ（先行なし）の場面は作り物の状態として学習に入れていない。
    出発間隔は列車のダイヤの間隔の平均（1本なら120秒）。"""
    D = [t["D"] for t in trains]
    hw = (D[-1] - D[0]) / (len(D) - 1) if len(D) > 1 else HW
    if CFG.ROUTE in ("ext5", "tozai"):
        # 【2026-12-04】東西線も標準運転の走行表（各駅のダイヤ +1〜+7秒。東西線の CSV はダイヤ待ちなしで、時刻表より早く出る）
        # 【2026-11-25】5駅は標準運転の走行表（multi_train_sim_ymulti.std_lead_controls）。5駅の CSV（惰行65km/h）は急な下りで
        # 76km/h まで出て鮎貝に49秒・四季の郷に58秒早着し、ダイヤどおりの先行にならないため
        return {"csv": "標準運転の先行（std_lead）", "std_lead": True, "headway": float(hw), "forward_dwell": {}, "lead": True}
    return {"csv": CFG.f_train_csv(65, 30, 30), "headway": float(hw), "forward_dwell": {}, "lead": True}


def _case(name, desc, trains, replay=None, tail=None, dispatch=None, beta=0.0, note="", lead=True, origin_gap=None):
    """lead=True なら、走行表の先行が無いとき先頭の前にダイヤどおりの先行を置く（lead_replay）。
    origin_gap（2026-12-17・東西線）: 東陽町の最小の間隔＝前の列車が東陽町を発車してから次の列車が東陽町に着くまでの最小[秒]（None は今までどおり）。"""
    if replay is None and lead:
        replay = lead_replay(trains)
    c = {"name": name, "desc": desc, "trains": trains, "replay": replay, "tail": tail,
         "dispatch": dispatch, "beta": float(beta), "note": note}
    if origin_gap is not None:
        c["origin_gap"] = float(origin_gap)
        # 東陽町の最小の間隔を使うケースは、東陽町のホームの判定も直したものを使う（前の列車が木場などに止まっていても、
        # 東陽町から停止限界より先に進んでいれば次の列車は東陽町に着ける。CFG.TOZAI_PLATFORM_FIX と同じ判定）
        c["platform_fix"] = True
    return c


def ma_cases():
    """協調の固定のテストケース（設計図 §6.2 の表）。路線が ext5 なら5駅のケース（ma_cases_ext5・2026-11-25）。"""
    if CFG.ROUTE == "ext5":
        return ma_cases_ext5()
    if CFG.ROUTE == "tozai":
        # 【2026-12-17 利用者の依頼「テストケースを変更します」】既定は新しいテストケース（TC7_xx・TC8_xx。時間帯は YMULTI_TOZAI_TT）。
        # 12/04〜12/17 の MT_00〜MT_34 は YMULTI_MA_CASESET=mt で使える（前の run の結果と比べるとき）
        if TOZAI_CASESET == "mt":
            return ma_cases_tozai()
        return ma_cases_tozai_tc()
    return ma_cases_base()


def _trains_min_gap(n, interval=HW, delays=None, extra=None):
    """_trains と同じだが、羽前成田を発車する予定（ダイヤ＋初期の遅れ）で見た前の列車との間隔が MIN_HW（90秒）未満に
    ならないよう、後ろの列車の遅れを引き上げる（11/18 の利用者の判断「60秒間隔はまず無い」。3駅の MA07・MA09 と同じ考え方）。"""
    return _trains(n, interval, delays=_keep_min_gap(dict(delays or {}), n, float(interval)), extra=extra)


def ma_cases_ext5():
    """5駅（羽前成田→白兎→蚕桑→鮎貝→四季の郷）の協調のテストケース（2026-11-25・利用者が24ケースの案で確定。設計図 §18）。
    【2026-11-26 利用者の依頼】先行の遅れで信号に当たるケース M5_24〜M5_29 と、日中を想定した5分間隔の通常運転 M5_30・M5_31、
    真ん中の列車の急病人の救護 M5_32（白兎・停車160秒）を足した（33ケース）。
    【2026-12-04 利用者の判断】日中（300秒）に B が白兎で急病人救護のため210秒停車する M5_33・後続モデルが180秒遅れる M5_34 を足した（35ケース）。

    どのケースも5本（A〜E）・先頭の前にダイヤどおりの先行（5駅の走行表 coast65_b30_c30）。extra の駅の番号は STATION_INDICES 上の位置
    （0=羽前成田 1=白兎 2=蚕桑 3=鮎貝 4=四季の郷）。初期の遅れで前の列車との発車の間隔が90秒未満になるときは、後ろの列車の遅れを
    引き上げる（_trains_min_gap。M5_07 の C・M5_14 の B）。"""
    slow = CFG.f_train_slow_csv(50, 40)
    tm = _trains_min_gap
    c = [
        # 基準
        _case("M5_00", "5本・120秒・乱れなし", _trains(5), note="全列車が標準運転曲線どおり（遅れ0）"),
        _case("M5_01", "5本・90秒・乱れなし", _trains(5, 90), note="詰まった定時"),
        # 駅の突発的な遅延（最低停車を延ばす。本人にも後ろにも知らせない）
        _case("M5_02", "5本・120秒・A が白兎で+30秒", _trains(5, extra={0: {1: 30}}), note="B が早めに惰行して駅間で止まらない・後ろへの伝わり"),
        _case("M5_03", "5本・120秒・A が蚕桑で+30秒", _trains(5, extra={0: {2: 30}}),
              note="後ろの列車は蚕桑→鮎貝の急な下り（−12.5‰）で制限速度を守りながら間隔をそろえる"),
        _case("M5_04", "5本・120秒・A が鮎貝で+30秒", _trains(5, extra={0: {3: 30}}), note="後ろの列車は短い区間（鮎貝→四季の郷 80秒）の手前で詰まらない"),
        _case("M5_05", "5本・90秒・A が白兎で+30秒", _trains(5, 90, extra={0: {1: 30}}), note="B〜E へ伝わる乱れの吸収"),
        _case("M5_06", "5本・90秒・C が蚕桑で+30秒", _trains(5, 90, extra={2: {2: 30}}), note="真ん中の乱れ（D・E が詰まらない・A・B は関係なし）"),
        # 初期の遅れ・不揃いの間隔
        _case("M5_07", "5本・120秒・B が+60秒で発車（C は間隔90秒を保つため+30秒）", tm(5, delays={1: 60}),
              note="B は到着間隔がそろうところまで取り戻す。C 以降は B に詰まらない"),
        _case("M5_08", "5本・120秒・A が+60秒・B が+30秒で発車", tm(5, delays={0: 60, 1: 30}), note="B〜E が A に詰まる（間隔90秒）"),
        _case("M5_09", "5本・120秒・E が+120秒で発車", tm(5, delays={4: 120}), note="D が間隔をそろえる（後ろが空く）"),
        _case("M5_10", "5本・ダイヤ 0・90・240・330・480秒", _trains(5, D=[0, 90, 240, 330, 480]), note="不揃いの間隔（90・150秒の交互）がそろうか"),
        # 団子・団子の成長
        _case("M5_11", "団子の先行（走行表）＋5本・90秒", _trains(5, 90),
              replay={"csv": slow, "headway": 90.0, "forward_dwell": {}}, note="先行は50km/hで惰行し40km/h前後"),
        _case("M5_12", "団子の先行＋5本・90秒・先行が白兎・蚕桑・鮎貝で+30秒", _trains(5, 90),
              replay={"csv": slow, "headway": 90.0, "forward_dwell": {1: 60.0, 2: 60.0, 3: 60.0}}, note="同上・駅ごとに詰まる"),
        _case("M5_13", "5本・90秒・β=0.3・A が白兎で+30秒", _trains(5, 90, extra={0: {1: 30}}), beta=0.3,
              note="団子の成長（乗降の延びで遅れが駅ごとに大きくなるか・後ろが追いつくか）"),
        _case("M5_14", "5本・120秒・β=0.3・A が+60秒で発車（B は間隔90秒を保つため+30秒）", tm(5, delays={0: 60}), beta=0.3,
              note="団子の成長（前が空いた A の乗降が延びる）"),
        # 前後の乱れ・後続
        _case("M5_15", "5本・120秒・A が蚕桑で+30秒・E が+120秒で発車", tm(5, delays={4: 120}, extra={0: {2: 30}}),
              note="前後から逆向きの乱れ"),
        _case("M5_16", "5本＋後続モデル（120秒遅れ）", _trains(5), tail={"delay": 120.0}, note="最後尾が後続モデルを見るとき"),
        # 指令（後ろの全列車が観測し、待つ指令なら前の列車の手前の駅で待つ）
        _case("M5_17", "5本・120秒・A に指令（白兎・車内急病人）", _trains(5), dispatch={"type": "sick", "station": 1, "train": 0},
              note="B は羽前成田・C 以降は進入で待つ"),
        _case("M5_18", "5本・120秒・A に指令（蚕桑・ドア点検）", _trains(5), dispatch={"type": "door", "station": 2, "train": 0},
              note="B は白兎・C は羽前成田・D 以降は進入で待つ"),
        _case("M5_19", "5本・120秒・A に指令（鮎貝・車内急病人）", _trains(5), dispatch={"type": "sick", "station": 3, "train": 0},
              note="B は蚕桑・C は白兎・D は羽前成田で待つ"),
        _case("M5_20", "5本・120秒・A に指令（四季の郷・ドア点検）", _trains(5), dispatch={"type": "door", "station": 4, "train": 0},
              note="B は鮎貝・C は蚕桑・D は白兎・E は羽前成田で待つ。運転再開後に到着間隔がそろうか"),
        _case("M5_21", "5本・120秒・A に指令（蚕桑・運転調整150秒）", _trains(5),
              dispatch={"type": "adjust", "station": 2, "train": 0, "dwell": 150.0},
              note="B は出発して団子運転の帯で蚕桑へ（v24）・後ろも詰まらない"),
        _case("M5_22", "5本・120秒・A に指令（鮎貝・運転調整120秒）", _trains(5),
              dispatch={"type": "adjust", "station": 3, "train": 0, "dwell": 120.0},
              note="B は急な下りを団子運転の帯で鮎貝へ（単独のテストの鮎貝の運転調整と同じ120秒）"),
        _case("M5_23", "5本・120秒・C に指令（鮎貝・非常停止ボタン）", _trains(5), dispatch={"type": "emergency", "station": 3, "train": 2},
              note="真ん中の列車の指令。A・B は関係なし・D は蚕桑・E は白兎で待つ"),
        # 【2026-11-26 利用者の依頼】先行の遅れで信号に当たる（先を読まない ATO は駅間で止まる）ケース。突発的な遅延の定義（駅で+0〜30秒）の
        # 範囲で、同じ列車が2〜3駅続けて遅れる（設計図 §18.5c の X_01〜X_05 と、C の120秒版）。早めの惰行で駅間停車を避け、遅れを後ろへ広げないか
        _case("M5_24", "5本・90秒・A が白兎と蚕桑で+30秒", _trains(5, 90, extra={0: {1: 30, 2: 30}}),
              note="信号に当たる（ATO は駅間で止まる）。B 以降が早めの惰行で駅間停車を避け、遅れを後ろへ広げない"),
        _case("M5_25", "5本・90秒・A が白兎・蚕桑・鮎貝で+30秒", _trains(5, 90, extra={0: {1: 30, 2: 30, 3: 30}}),
              note="同上・3駅続けて"),
        _case("M5_26", "5本・90秒・A が羽前成田と白兎で+30秒", _trains(5, 90, extra={0: {0: 30, 1: 30}}),
              note="A が30秒遅れて発車し、白兎でも遅れる（羽前成田の延びも突発的な遅延。予定の発車の間隔は90秒のまま）"),
        _case("M5_27", "5本・120秒・A が白兎・蚕桑・鮎貝で+30秒", _trains(5, extra={0: {1: 30, 2: 30, 3: 30}}),
              note="120秒間隔でも信号に当たる"),
        _case("M5_28", "5本・90秒・C が白兎と蚕桑で+30秒", _trains(5, 90, extra={2: {1: 30, 2: 30}}),
              note="真ん中の乱れ（A・B は関係なし・D・E が早めの惰行で吸収）"),
        _case("M5_29", "5本・120秒・C が白兎と蚕桑で+30秒", _trains(5, extra={2: {1: 30, 2: 30}}),
              note="同上の120秒間隔"),
        # 【2026-11-26 利用者の依頼】日中を想定した5分間隔の通常運転
        _case("M5_30", "5本・300秒（日中）・乱れなし", _trains(5, 300), note="間隔が十分あるとき、全列車が標準運転曲線どおり（遅れ0）"),
        _case("M5_31", "5本・300秒（日中）・A が白兎で+30秒", _trains(5, 300, extra={0: {1: 30}}),
              note="A は遅れを取り戻し、B 以降は定時のまま（間隔が十分あるので遅れを後ろへ広げない）"),
        # 【2026-11-26 利用者の依頼】真ん中の列車の急病人の救護（指令交信あり・停車160秒。急病人の既定の300秒より短い）。
        # 学習の場面の指令（駅・内容・停車時分）は今までどおりランダム（sample_train_episode_ext5）
        _case("M5_32", "5本・120秒・C に指令（白兎・車内急病人・停車160秒）", _trains(5),
              dispatch={"type": "sick", "station": 1, "train": 2, "dwell": 160.0},
              note="真ん中の列車の救護。D・E は指令を受けて手前で待ち、前詰めで駅間に止まらない。A・B は駅で間隔をそろえる（11/26 利用者）"),
        # 【2026-12-04 利用者の判断】日中の3分程度の遅れは「B が白兎で急病人救護のため長く停車する」形にする（停車210秒＝標準30秒＋180秒）。
        # 学習の場面に日中（300秒間隔）を足すのは日中の規則を決めてから（設計図 §18.22）
        _case("M5_33", "5本・300秒（日中）・B に指令（白兎・車内急病人・停車210秒）", _trains(5, 300),
              dispatch={"type": "sick", "station": 1, "train": 1, "dwell": 210.0},
              note="日中の3分程度の遅れ。C 以降は指令を受けて手前で待つ。遅延回復だけでは間隔が戻らないので、駅で間隔を調整するかを見る"),
        # 【2026-12-04 利用者の依頼】後続が遅れる例（M5_16 の120秒遅れ）の180秒版
        _case("M5_34", "5本＋後続モデル（180秒遅れ）", _trains(5), tail={"delay": 180.0},
              note="最後尾の後ろの後続が180秒遅れる。前の列車がどこまで駅で間隔をそろえるか（M5_16 は120秒）"),
    ]
    return c


def ma_cases_base():
    """今の2区間（羽前成田→白兎→蚕桑）の協調の固定のテストケース（MA00〜MA23）。"""
    slow = CFG.f_train_slow_csv(50, 40)
    c = [
        _case("MA00", "3本・120秒・乱れなし", _trains(3), note="全列車が標準運転曲線どおり（W=60秒・遅れ0）"),
        _case("MA01", "4本・90秒・乱れなし", _trains(4, 90), note="詰まった定時（W=45秒）"),
        _case("MA02", "3本・120秒・A が白兎で+15秒", _trains(3, extra={0: {1: 15}}), note="B が早めに惰行して駅間で止まらない"),
        _case("MA03", "3本・120秒・A が白兎で+30秒", _trains(3, extra={0: {1: 30}}), note="同上"),
        _case("MA04", "4本・90秒・A が白兎で+30秒", _trains(4, 90, extra={0: {1: 30}}), note="B・C・D へ伝わる乱れの吸収"),
        _case("MA05", "4本・90秒・A が蚕桑で+30秒", _trains(4, 90, extra={0: {2: 30}}), note="B が蚕桑の手前で止まらない"),
        _case("MA06", "3本・120秒・B が+30秒で発車", _trains(3, delays={1: 30}), note="B は到着間隔がそろうところまで取り戻す。C は B に詰まらない"),
        _case("MA07", "3本・120秒・B が+60秒・C が+30秒で発車", _trains(3, delays={1: 60, 2: 30}),
              note="同上（取り戻しきれない）。C は B との間隔90秒（11/18 に C の遅れ0から変えた。60秒の間隔はまず無い）"),
        _case("MA08", "3本・120秒・C が+120秒で発車", _trains(3, delays={2: 120}), note="B が間隔をそろえる（後続の遅れ）"),
        _case("MA09", "3本・120秒・A が+60秒・B が+30秒で発車", _trains(3, delays={0: 60, 1: 30}),
              note="B・C が A に詰まる（間隔90秒・90秒。11/18 に B の遅れ0から変えた）"),
        _case("MA10", "3本・ダイヤ 0・90・240秒", _trains(3, D=[0, 90, 240]), note="不揃いの間隔（B が前に寄っている。11/18 に 0・60・240 から）"),
        _case("MA11", "3本・ダイヤ 0・150・240秒", _trains(3, D=[0, 150, 240]), note="不揃いの間隔（B が後ろに寄っている。11/18 に 0・180・240 から）"),
        _case("MA12", "4本・120秒・乱れなし", _trains(4), note="4本の標準（MA22・MA23 の基準。11/18 に60秒間隔から変えた）"),
        _case("MA13", "団子の先行（走行表）＋3本・90秒", _trains(3, 90),
              replay={"csv": slow, "headway": 90.0, "forward_dwell": {}}, note="先行は50km/hで惰行し40km/h前後"),
        _case("MA14", "団子の先行＋3本・90秒・先行が白兎・蚕桑で+30秒", _trains(3, 90),
              replay={"csv": slow, "headway": 90.0, "forward_dwell": {1: 60.0, 2: 60.0}}, note="同上"),
        _case("MA15", "3本・120秒・A が白兎で+30秒・C が+120秒で発車", _trains(3, delays={2: 120}, extra={0: {1: 30}}),
              note="前後から逆向きの乱れ"),
        _case("MA16", "4本・90秒・B が白兎で+30秒", _trains(4, 90, extra={1: {1: 30}}), note="真ん中の乱れ"),
        _case("MA17", "4本・90秒・β=0.3・A が白兎で+30秒", _trains(4, 90, extra={0: {1: 30}}), beta=0.3,
              note="乗降の延びがあるときの伝わり方"),
        _case("MA18", "3本＋後続モデル（120秒遅れ）", _trains(3), tail={"delay": 120.0}, note="最後尾が後続モデルを見るとき"),
        _case("MA19", "3本・120秒・A に指令（白兎・車内急病人）", _trains(3), dispatch={"type": "sick", "station": 1, "train": 0},
              note="B は羽前成田で待つ・C は進入で待つ"),
        _case("MA20", "3本・120秒・A に指令（蚕桑・ドア点検）", _trains(3), dispatch={"type": "door", "station": 2, "train": 0},
              note="B は白兎で待つ"),
        _case("MA21", "3本・120秒・A に指令（白兎・運転調整150秒）", _trains(3),
              dispatch={"type": "adjust", "station": 1, "train": 0, "dwell": 150.0},
              note="B は出発して団子運転の帯で白兎へ（v24）・C も詰まらない（単独のテスト31と同じ150秒）"),
        # 【2026-11-18】指令は後ろの全列車が観測し、前の列車の手前の駅で待つ（利用者の判断）。2本以上後ろの列車も手前の駅で待てるかを見る
        _case("MA22", "4本・120秒・A に指令（蚕桑・ドア点検）", _trains(4), dispatch={"type": "door", "station": 2, "train": 0},
              note="B は白兎・C は羽前成田で待つ。D は指令の時点で進入（あやめ公園を発車済み）なので羽前成田の手前で止まる見込み"),
        _case("MA23", "4本・120秒・B に指令（白兎・車内急病人）", _trains(4), dispatch={"type": "sick", "station": 1, "train": 1},
              note="A は関係なし・C は羽前成田・D はあやめ公園で待つ。運転再開後に到着間隔がそろうか"),
    ]
    return c


def sample_eval_episode(rng):
    """ランダム評価のエピソード（設計図 §6.2）: 列車3〜4・間隔120秒か90〜119秒（11/18〜。以前は60〜150秒）・初期の遅れ（半分は定時。
    前の列車との発車の間隔は90秒以上）・白兎の停車の延び0〜30秒（確率0.5）・先頭の前の走行表の先行（確率0.3・間隔90〜120秒）・指令（確率0.15）。"""
    n = rng.choice([3, 4])
    hw = _sample_hw(rng)
    delays, extra = {}, {}
    ontime = rng.random() < 0.5
    for i in range(n):
        if not ontime:
            delays[i] = float(rng.choice([0, 0, rng.randint(1, 60)]))
        if rng.random() < 0.5:
            extra[i] = {1: float(rng.randint(0, 30))}
    delays = _keep_min_gap(delays, n, hw)
    replay = None
    if rng.random() < 0.3:
        if rng.random() < 0.5:
            v1, v2 = rng.choice(CFG.F_SLOW_PATTERNS_TRAIN)
            csv = CFG.f_train_slow_csv(v1, v2)
        else:
            csv = CFG.f_train_csv(rng.choice([50, 55, 60, 65]), 30, 30)
        fd = {}
        if rng.random() < 0.5:
            fd = {1: 30.0 + rng.randint(0, 30), 2: 30.0 + rng.randint(0, 30)}
        replay = {"csv": csv, "headway": float(rng.randint(int(MIN_HW), int(HW))), "forward_dwell": fd}
    dispatch = _sample_dispatch(rng, n) if rng.random() < 0.15 else None
    tr = _trains(n, hw, delays=delays, extra=extra)
    return _case("R", f"ランダム（{n}本・{hw:.0f}秒）", tr, replay=replay, dispatch=dispatch)


def _sample_dispatch(rng, n):
    """指令（2026-11-18）: 種類・当該駅・当該の列車（先頭の前の走行表の先行か、後ろに列車がいる列車）・停車の長さ（本体の学習と同じ
    「最短＋指数分布」CFG.sample_dispatch_dwell）・本文の型（運転調整は3通り）。"""
    dtype = rng.choice(["sick", "door", "emergency", "adjust"])
    train = rng.choice(["replay"] + list(range(max(1, n - 1))))
    dwell = CFG.sample_dispatch_dwell(rng, dtype)
    texts = getattr(CFG, "DISPATCH_TEXTS", {}).get(dtype) or [None]
    return {"type": dtype, "station": rng.choice([1, 2]), "train": train, "dwell": dwell, "text": rng.choice(texts)}


def _sample_dispatch_ext5(rng, n):
    """5駅の指令（2026-11-25）: 3駅の _sample_dispatch と同じ引き方で、当該駅を白兎・蚕桑・鮎貝・四季の郷から一様に引く。"""
    dtype = rng.choice(["sick", "door", "emergency", "adjust"])
    train = rng.choice(["replay"] + list(range(max(1, n - 1))))
    dwell = CFG.sample_dispatch_dwell(rng, dtype)
    texts = getattr(CFG, "DISPATCH_TEXTS", {}).get(dtype) or [None]
    return {"type": dtype, "station": rng.choice([1, 2, 3, 4]), "train": train, "dwell": dwell, "text": rng.choice(texts)}


EXT5_DELAY_STATIONS = (1, 2, 3)     # 5駅の突発的な遅延を引く駅（白兎・蚕桑・鮎貝。STATION_INDICES 上の位置）


def sample_eval_episode_ext5(rng):
    """5駅のランダム評価のエピソード（2026-11-25）: 3駅の sample_eval_episode と同じ割合で、列車4〜5本（利用者「5列車程度を目安」）・
    間隔120秒か90〜119秒・初期の遅れ（半分は定時。前の列車との発車の間隔は90秒以上）・突発的な遅延（列車ごとに確率0.5で、
    白兎・蚕桑・鮎貝の1駅に0〜30秒）・先頭の前の走行表の先行（確率0.3・間隔90〜120秒・確率0.5で白兎・蚕桑・鮎貝の停車を30〜60秒）・
    指令（確率0.15・当該駅は4駅から）。"""
    n = rng.choice([4, 5])
    hw = _sample_hw(rng)
    delays, extra = {}, {}
    ontime = rng.random() < 0.5
    for i in range(n):
        if not ontime:
            delays[i] = float(rng.choice([0, 0, rng.randint(1, 60)]))
        if rng.random() < 0.5:
            extra[i] = {rng.choice(EXT5_DELAY_STATIONS): float(rng.randint(0, 30))}
    delays = _keep_min_gap(delays, n, hw)
    replay = None
    if rng.random() < 0.3:
        if rng.random() < 0.5:
            v1, v2 = rng.choice(CFG.F_SLOW_PATTERNS_TRAIN)
            csv = CFG.f_train_slow_csv(v1, v2)
        else:
            csv = CFG.f_train_csv(rng.choice([50, 55, 60, 65]), 30, 30)
        fd = {}
        if rng.random() < 0.5:
            fd = {k: 30.0 + rng.randint(0, 30) for k in EXT5_DELAY_STATIONS}
        replay = {"csv": csv, "headway": float(rng.randint(int(MIN_HW), int(HW))), "forward_dwell": fd}
    dispatch = _sample_dispatch_ext5(rng, n) if rng.random() < 0.15 else None
    tr = _trains(n, hw, delays=delays, extra=extra)
    return _case("R", f"ランダム（{n}本・{hw:.0f}秒）", tr, replay=replay, dispatch=dispatch)


def eval_episodes(n=200, seed=20261116):
    """ランダム評価のエピソードの列（路線が ext5 なら5駅の引き方。2026-11-25）。"""
    rng = random.Random(seed)
    sampler = (sample_eval_episode_ext5 if CFG.ROUTE == "ext5" else
               sample_eval_episode_tozai if CFG.ROUTE == "tozai" else sample_eval_episode)
    out = []
    for i in range(n):
        s = sampler(rng)
        s["name"] = f"R{i:03d}"
        out.append(s)
    return out


def sample_train_episode_ext5(rng):
    """5駅の学習（M2）のマルチのエピソード（2026-11-25・利用者「マルチバージョンの DQN を作成し学習を開始」・設計図 §18）。
    3駅の sample_train_episode と同じ割合で、5駅に合わせたもの: 列車3〜5本（利用者「5列車程度を目安」で5本を多め）・間隔120秒か90〜119秒・
    初期の遅れ（半分は全列車定時。前の列車との発車の間隔は90秒以上）・突発的な遅延（列車ごとに確率0.5で、白兎・蚕桑・鮎貝の1駅に0〜30秒）・
    先頭の前の走行表の先行（確率0.3・確率0.5で白兎・蚕桑・鮎貝の停車を30〜60秒。無ければ標準運転の先行）・最後尾の後ろの後続モデル（確率0.3）・
    指令（確率0.15・当該駅は4駅から）・β（確率0.3で0〜0.3）。"""
    n = rng.choice([3, 4, 5, 5])
    hw = _sample_hw(rng)
    delays, extra = {}, {}
    if rng.random() >= 0.5:
        for i in range(n):
            delays[i] = float(rng.randint(0, 60))
        delays = _keep_min_gap(delays, n, hw)
    for i in range(n):
        if rng.random() < 0.5:
            extra[i] = {rng.choice(EXT5_DELAY_STATIONS): float(rng.randint(0, 30))}
    replay = None
    if rng.random() < 0.3:
        if rng.random() < 0.5:
            v1, v2 = rng.choice(CFG.F_SLOW_PATTERNS_TRAIN)
            csv = CFG.f_train_slow_csv(v1, v2)
        else:
            csv = CFG.f_train_csv(rng.choice([45, 50, 55, 60, 65]), 30, 30)
        fd = {k: 30.0 + rng.randint(0, 30) for k in EXT5_DELAY_STATIONS} if rng.random() < 0.5 else {}
        replay = {"csv": csv, "headway": float(rng.randint(int(MIN_HW), int(HW))), "forward_dwell": fd}
    tail = None
    if rng.random() < 0.3:
        last = delays.get(n - 1, 0.0)
        tail = {"delay": max(float(rng.choice([0, 0, rng.randint(0, 240)])), last - (HW - MIN_HW))}
    dispatch = _sample_dispatch_ext5(rng, n) if rng.random() < 0.15 else None
    beta = 0.0 if rng.random() < 0.7 else rng.uniform(0.0, 0.3)
    return _case("T", f"学習（{n}本・{hw:.0f}秒）", _trains(n, hw, delays=delays, extra=extra),
                 replay=replay, tail=tail, dispatch=dispatch, beta=beta)


DAYTIME_HW = 300.0        # 日中の運転間隔[秒]（2026-12-03 利用者の定義）


def sample_daytime_episode_ext5(rng):
    """5駅の日中（300秒間隔）のマルチのエピソード（2026-12-04・v30・利用者「日中の経験を増やしたい」「3割程度でやってみる」
    「3分程度の遅れは B が白兎で急病人救護のため長時間停車する形」・設計図 §18.23）。評価用データ（generate_eval_csv_v30_ymulti）と、
    のちに学習の場面（マルチの3割）に使う。
      列車3〜5本（5本を多め）・運転間隔300秒・先頭の前は標準運転の先行（300秒前）・
      数十秒の遅れ: 半分は全列車定時、残りは列車ごとに0〜60秒（羽前成田の発車）・突発的な遅延は列車ごとに確率0.5で白兎・蚕桑・鮎貝の1駅に0〜30秒・
      3分程度の遅れ: 指令（急病人・ドア点検・非常停止ボタン・運転調整。当該駅は4駅から・停車は今までの引き方〔中央値約240秒〕）を確率0.3・
      最後尾の後ろの後続モデル（300秒後ろ）を確率0.3（その半分は0〜240秒遅れ）・β は確率0.3で0〜0.3。"""
    n = rng.choice([3, 4, 5, 5])
    hw = DAYTIME_HW
    delays, extra = {}, {}
    if rng.random() >= 0.5:
        for i in range(n):
            delays[i] = float(rng.randint(0, 60))
        delays = _keep_min_gap(delays, n, hw)
    for i in range(n):
        if rng.random() < 0.5:
            extra[i] = {rng.choice(EXT5_DELAY_STATIONS): float(rng.randint(0, 30))}
    tail = None
    if rng.random() < 0.3:
        tail = {"delay": float(rng.choice([0, rng.randint(0, 240)])), "interval": hw}
    dispatch = _sample_dispatch_ext5(rng, n) if rng.random() < 0.3 else None
    beta = 0.0 if rng.random() < 0.7 else rng.uniform(0.0, 0.3)
    return _case("D", f"日中（{n}本・{hw:.0f}秒）", _trains(n, hw, delays=delays, extra=extra),
                 tail=tail, dispatch=dispatch, beta=beta)


def sample_train_episode(rng):
    """学習（M2）のマルチのエピソード（設計図 §8.2）: 列車2〜4・間隔120秒か90〜119秒（11/18〜）・初期の遅れ（半分は全列車定時。
    前の列車との発車の間隔は90秒以上）・
    白兎の停車の延び（確率0.5で0〜30秒）・先頭の前の走行表の先行（確率0.3）・最後尾の後ろの後続モデル（確率0.3）・指令（確率0.15）・β。
    【2026-11-25】路線が ext5 なら5駅の引き方（sample_train_episode_ext5）。今の2区間は乱数の引き方まで今までと同じ。"""
    if CFG.ROUTE == "ext5":
        return sample_train_episode_ext5(rng)
    if CFG.ROUTE == "tozai":
        return sample_train_episode_tozai(rng)
    n = rng.choice([2, 3, 3, 4])
    hw = _sample_hw(rng)
    delays, extra = {}, {}
    if rng.random() >= 0.5:
        for i in range(n):
            delays[i] = float(rng.randint(0, 60))
        delays = _keep_min_gap(delays, n, hw)
    for i in range(n):
        if rng.random() < 0.5:
            extra[i] = {1: float(rng.randint(0, 30))}
    replay = None
    if rng.random() < 0.3:
        if rng.random() < 0.5:
            v1, v2 = rng.choice(CFG.F_SLOW_PATTERNS_TRAIN)
            csv = CFG.f_train_slow_csv(v1, v2)
        else:
            csv = CFG.f_train_csv(rng.choice([45, 50, 55, 60, 65]), 30, 30)
        fd = {1: 30.0 + rng.randint(0, 30), 2: 30.0 + rng.randint(0, 30)} if rng.random() < 0.5 else {}
        replay = {"csv": csv, "headway": float(rng.randint(int(MIN_HW), int(HW))), "forward_dwell": fd}
    tail = None
    if rng.random() < 0.3:
        # 最後尾の後ろの後続モデル（間隔120秒）も、最後尾との発車の間隔が MIN_HW 未満にならないよう遅れを引き上げる
        last = delays.get(n - 1, 0.0)
        tail = {"delay": max(float(rng.choice([0, 0, rng.randint(0, 240)])), last - (HW - MIN_HW))}
    dispatch = _sample_dispatch(rng, n) if rng.random() < 0.15 else None
    beta = 0.0 if rng.random() < 0.7 else rng.uniform(0.0, 0.3)
    return _case("T", f"学習（{n}本・{hw:.0f}秒）", _trains(n, hw, delays=delays, extra=extra),
                 replay=replay, tail=tail, dispatch=dispatch, beta=beta)



# =============================================================================
# 【2026-12-04 東西線・利用者の依頼「山形路線のマルチエージェント化や DQN の学習において変更した部分を東西線にも適用（テストケースも同様）」】
# 東陽町→木場→門前仲町→茅場町→日本橋（8時台の型・運転間隔140秒・詰まり始め110秒・駅ごとの標準停車 60・55・55・70・55秒）。
# 5駅（ext5）の M5_xx と同じ番号・同じねらいで作る（MT_xx。駅は 白兎→木場・蚕桑→門前仲町・鮎貝→茅場町・四季の郷→日本橋、
# 間隔は 120→140秒・90→110秒）。指令の停車は「山形の値＋（駅の標準停車−30秒）」（単独の学習の場面と同じ）。
# 日中（300秒）の M5_30・M5_31・M5_33 は、東西線の日中（10時以降）の運転時分（80・85・140・60秒）・停車（25〜30秒）が8時台と違うので、
# 「全時間帯へ」の段で足す（8時台の型の運転時分のまま300秒にしても東西線の日中にならない）
# =============================================================================
TOZAI_DELAY_STATIONS = (1, 2, 3)     # 東西線の突発的な遅延を引く駅（木場・門前仲町・茅場町。STATION_INDICES 上の位置）


def _tz_dwell(yamagata_s, station):
    """東西線の指令の停車[秒]＝山形の値＋（駅の標準停車−30秒）。"""
    return float(yamagata_s) + CFG.std_dwell(int(station)) - 30.0


def ma_cases_tozai():
    """東西線の協調のテストケース（MT_00〜MT_34。日中の MT_30・MT_31・MT_33 は無い・32ケース）。どのケースも5本（A〜E）・
    先頭の前にダイヤどおりの先行（標準運転の走行表）。extra の駅の番号は STATION_INDICES 上の位置（0=東陽町 1=木場 2=門前仲町 3=茅場町 4=日本橋）。"""
    hw, mh = float(HW), float(MIN_HW)
    slow = CFG.f_train_slow_csv(50, 40)
    tm = _trains_min_gap
    c = [
        _case("MT_00", "5本・140秒・乱れなし", _trains(5), note="全列車が標準運転曲線どおり（遅れ0）"),
        _case("MT_01", "5本・110秒・乱れなし", _trains(5, mh), note="詰まった定時"),
        _case("MT_02", "5本・140秒・A が木場で+30秒", _trains(5, extra={0: {1: 30}}), note="B が早めに惰行して駅間で止まらない・後ろへの伝わり"),
        _case("MT_03", "5本・140秒・A が門前仲町で+30秒", _trains(5, extra={0: {2: 30}}),
              note="後ろの列車は門前仲町→茅場町（165秒・隅田川の下の勾配）で間隔をそろえる"),
        _case("MT_04", "5本・140秒・A が茅場町で+30秒", _trains(5, extra={0: {3: 30}}), note="後ろの列車は短い区間（茅場町→日本橋 60秒）の手前で詰まらない"),
        _case("MT_05", "5本・110秒・A が木場で+30秒", _trains(5, mh, extra={0: {1: 30}}), note="B〜E へ伝わる乱れの吸収"),
        _case("MT_06", "5本・110秒・C が門前仲町で+30秒", _trains(5, mh, extra={2: {2: 30}}), note="真ん中の乱れ（D・E が詰まらない・A・B は関係なし）"),
        _case("MT_07", "5本・140秒・B が+60秒で発車（C は間隔110秒を保つため+30秒）", tm(5, delays={1: 60}),
              note="B は到着間隔がそろうところまで取り戻す。C 以降は B に詰まらない"),
        _case("MT_08", "5本・140秒・A が+60秒・B が+30秒で発車", tm(5, delays={0: 60, 1: 30}), note="B〜E が A に詰まる（間隔110秒）"),
        _case("MT_09", "5本・140秒・E が+120秒で発車", tm(5, delays={4: 120}), note="D が間隔をそろえる（後ろが空く）"),
        _case("MT_10", "5本・ダイヤ 0・110・280・390・560秒", _trains(5, D=[0, 110, 280, 390, 560]), note="不揃いの間隔（110・170秒の交互）がそろうか"),
        _case("MT_11", "団子の先行（走行表）＋5本・110秒", _trains(5, mh),
              replay={"csv": slow, "headway": mh, "forward_dwell": {}}, note="先行は50km/hで惰行し40km/h前後"),
        _case("MT_12", "団子の先行＋5本・110秒・先行が木場・門前仲町・茅場町で+30秒", _trains(5, mh),
              replay={"csv": slow, "headway": mh, "forward_dwell": {k: CFG.std_dwell(k) + 30.0 for k in (1, 2, 3)}}, note="同上・駅ごとに詰まる"),
        _case("MT_13", "5本・110秒・β=0.3・A が木場で+30秒", _trains(5, mh, extra={0: {1: 30}}), beta=0.3,
              note="団子の成長（乗降の延びで遅れが駅ごとに大きくなるか・後ろが追いつくか）"),
        _case("MT_14", "5本・140秒・β=0.3・A が+60秒で発車（B は間隔110秒を保つため+30秒）", tm(5, delays={0: 60}), beta=0.3,
              note="団子の成長（前が空いた A の乗降が延びる）"),
        _case("MT_15", "5本・140秒・A が門前仲町で+30秒・E が+120秒で発車", tm(5, delays={4: 120}, extra={0: {2: 30}}),
              note="前後から逆向きの乱れ"),
        _case("MT_16", "5本＋後続モデル（120秒遅れ）", _trains(5), tail={"delay": 120.0}, note="最後尾が後続モデルを見るとき"),
        _case("MT_17", "5本・140秒・A に指令（木場・車内急病人）", _trains(5), dispatch={"type": "sick", "station": 1, "train": 0},
              note="B 以降は東陽町で待つ（ホームに入れない列車は現れない）"),
        _case("MT_18", "5本・140秒・A に指令（門前仲町・ドア点検）", _trains(5), dispatch={"type": "door", "station": 2, "train": 0},
              note="B は木場・C は東陽町で待つ"),
        _case("MT_19", "5本・140秒・A に指令（茅場町・車内急病人）", _trains(5), dispatch={"type": "sick", "station": 3, "train": 0},
              note="B は門前仲町・C は木場・D は東陽町で待つ"),
        _case("MT_20", "5本・140秒・A に指令（日本橋・ドア点検）", _trains(5), dispatch={"type": "door", "station": 4, "train": 0},
              note="B は茅場町・C は門前仲町・D は木場・E は東陽町で待つ。運転再開後に到着間隔がそろうか"),
        _case("MT_21", "5本・140秒・A に指令（門前仲町・運転調整）", _trains(5),
              dispatch={"type": "adjust", "station": 2, "train": 0, "dwell": _tz_dwell(150.0, 2)},
              note="B は出発して団子運転の帯で門前仲町へ（v24）・後ろも詰まらない（停車は山形の150秒＋駅の標準停車の差）"),
        _case("MT_22", "5本・140秒・A に指令（茅場町・運転調整）", _trains(5),
              dispatch={"type": "adjust", "station": 3, "train": 0, "dwell": _tz_dwell(120.0, 3)},
              note="B は団子運転の帯で茅場町へ（隅田川の下の勾配を帯で走る）"),
        _case("MT_23", "5本・140秒・C に指令（茅場町・非常停止ボタン）", _trains(5), dispatch={"type": "emergency", "station": 3, "train": 2},
              note="真ん中の列車の指令。A・B は関係なし・D は門前仲町・E は木場で待つ"),
        _case("MT_24", "5本・110秒・A が木場と門前仲町で+30秒", _trains(5, mh, extra={0: {1: 30, 2: 30}}),
              note="信号に当たる（ATO は駅間で止まる）。B 以降が早めの惰行で駅間停車を避け、遅れを後ろへ広げない"),
        _case("MT_25", "5本・110秒・A が木場・門前仲町・茅場町で+30秒", _trains(5, mh, extra={0: {1: 30, 2: 30, 3: 30}}),
              note="同上・3駅続けて"),
        _case("MT_26", "5本・110秒・A が東陽町と木場で+30秒", _trains(5, mh, extra={0: {0: 30, 1: 30}}),
              note="A が30秒遅れて発車し、木場でも遅れる（東陽町の延びも突発的な遅延。予定の発車の間隔は110秒のまま）"),
        _case("MT_27", "5本・140秒・A が木場・門前仲町・茅場町で+30秒", _trains(5, extra={0: {1: 30, 2: 30, 3: 30}}),
              note="140秒間隔でも信号に当たるか"),
        _case("MT_28", "5本・110秒・C が木場と門前仲町で+30秒", _trains(5, mh, extra={2: {1: 30, 2: 30}}),
              note="真ん中の乱れ（A・B は関係なし・D・E が早めの惰行で吸収）"),
        _case("MT_29", "5本・140秒・C が木場と門前仲町で+30秒", _trains(5, extra={2: {1: 30, 2: 30}}),
              note="同上の140秒間隔"),
        _case("MT_32", "5本・140秒・C に指令（木場・車内急病人・山形の160秒＋駅の標準停車の差）", _trains(5),
              dispatch={"type": "sick", "station": 1, "train": 2, "dwell": _tz_dwell(160.0, 1)},
              note="真ん中の列車の救護。D・E は指令を受けて手前で待ち、前詰めで駅間に止まらない。A・B は駅で間隔をそろえる（v28）"),
        _case("MT_34", "5本＋後続モデル（180秒遅れ）", _trains(5), tail={"delay": 180.0},
              note="最後尾の後ろの後続が180秒遅れる。前の列車がどこまで駅で間隔をそろえるか（MT_16 は120秒）"),
    ]
    return c


TC_STATION_JA = {1: "木場", 2: "門前仲町", 3: "茅場町", 4: "日本橋"}


def ma_cases_tozai_tc():
    """【2026-12-17 利用者の依頼「テストケースを変更します」】東西線の新しい協調のテストケース（時間帯ごと・名前 TC7_xx／TC8_xx）。
    時間帯は YMULTI_TOZAI_TT（設定はプロセスごとに決まるので、7時台と8時台は別々に走らせる）。どのケースも5本（A〜E）・先頭の前にダイヤどおりの先行。
      00      遅れなし（7時台＝7時半前後の型・運転間隔150秒／8時台＝8時前後・140秒。全列車がダイヤどおり・発車間隔がそろう）
      01〜18  A・C・E が途中駅（木場・門前仲町・茅場町）で発車を +15秒・+30秒 遅らせる（標準停車に足す）
      19〜24  C が東陽町を +60・+90・+120秒 遅れて発車。後ろの D・E は東陽町の最小の間隔（前の列車の発車 → 次の列車の着）で詰まる
              ＝CBTC 60秒・ATC 90秒（8時台は時刻表そのものが 80秒〔140秒間隔・停車60秒〕なので、ATC でも時刻表の 80秒より広くしない）
      25〜32  指令（12/04〜12/17 の MT_17〜MT_23・MT_32 と同じ指令）
    東陽町の最小の間隔は 19〜24 以外も CBTC の60秒（遅れの無い列車には効かない）。"""
    tt = str(CFG.TOZAI_TT)
    hw = float(HW)
    p = f"TC{tt}_"
    when = "7時半前後" if tt == "7" else "8時前後"
    g60 = TC_GAP_CBTC
    c = [_case(p + "00", f"5本・{hw:.0f}秒・遅れなし（{when}）", _trains(5, hw), origin_gap=g60,
               note="全列車がダイヤどおり・標準運転曲線どおり（遅れ0）。早めの惰行で遅れないか")]
    k = 1
    for ti in (0, 2, 4):
        tn = NAMES[ti]
        for st in (1, 2, 3):
            for x in (15, 30):
                c.append(_case(f"{p}{k:02d}", f"5本・{hw:.0f}秒・{tn} が{TC_STATION_JA[st]}で発車を+{x}秒",
                               _trains(5, hw, extra={ti: {st: float(x)}}), origin_gap=g60,
                               note=("後ろの列車が早めの惰行や駅の調整で駅間に止まらない" if ti == 0 else
                                     ("前の A・B は駅で間隔をそろえ、後ろの D・E は詰まらない" if ti == 2 else
                                      "前の列車が駅で間隔をそろえる（最後尾の乱れ）"))))
                k += 1
    for gap, gname in ((TC_GAP_CBTC, "CBTC 最小の間隔60秒"), (TC_GAP_ATC, "ATC 最小の間隔90秒")):
        for x in (60, 90, 120):
            c.append(_case(f"{p}{k:02d}", f"5本・{hw:.0f}秒・C が東陽町を+{x}秒で発車（{gname}）",
                           _trains(5, hw, delays={2: float(x)}), origin_gap=gap,
                           note="D・E は東陽町で最小の間隔に詰まって遅れる。A・B は駅で間隔をそろえ、D・E は詰まって駅間に止まらない"))
            k += 1
    disp = [
        ("A に指令（木場・車内急病人）", {"type": "sick", "station": 1, "train": 0}),
        ("A に指令（門前仲町・ドア点検）", {"type": "door", "station": 2, "train": 0}),
        ("A に指令（茅場町・車内急病人）", {"type": "sick", "station": 3, "train": 0}),
        ("A に指令（日本橋・ドア点検）", {"type": "door", "station": 4, "train": 0}),
        ("A に指令（門前仲町・運転調整）", {"type": "adjust", "station": 2, "train": 0, "dwell": _tz_dwell(150.0, 2)}),
        ("A に指令（茅場町・運転調整）", {"type": "adjust", "station": 3, "train": 0, "dwell": _tz_dwell(120.0, 3)}),
        ("C に指令（茅場町・非常停止ボタン）", {"type": "emergency", "station": 3, "train": 2}),
        ("C に指令（木場・車内急病人・山形の160秒＋駅の標準停車の差）",
         {"type": "sick", "station": 1, "train": 2, "dwell": _tz_dwell(160.0, 1)}),
    ]
    for desc, d in disp:
        c.append(_case(f"{p}{k:02d}", f"5本・{hw:.0f}秒・{desc}", _trains(5, hw), dispatch=dict(d), origin_gap=g60,
                       note="指令は 12/04〜12/17 のテストケース（MT_17〜MT_23・MT_32）と同じ"))
        k += 1
    return c


def tc_case_tt(name):
    """テストケースの名前 → 時間帯（"7"/"8"。TC 以外は None）。"""
    if isinstance(name, str) and name.startswith("TC") and len(name) > 3 and name[2] in "78":
        return name[2]
    return None


def _sample_dispatch_tozai(rng, n):
    """東西線の指令: 5駅の _sample_dispatch_ext5 と同じ引き方（当該駅は木場・門前仲町・茅場町・日本橋）。停車は山形の引き方＋（駅の標準停車−30秒）。"""
    dtype = rng.choice(["sick", "door", "emergency", "adjust"])
    train = rng.choice(["replay"] + list(range(max(1, n - 1))))
    st = rng.choice([1, 2, 3, 4])
    dwell = CFG.sample_dispatch_dwell(rng, dtype)
    if dwell is not None:
        dwell = _tz_dwell(dwell, st)
    texts = getattr(CFG, "DISPATCH_TEXTS", {}).get(dtype) or [None]
    return {"type": dtype, "station": st, "train": train, "dwell": dwell, "text": rng.choice(texts)}


def _tz_replay(rng, speeds=(45, 50, 55, 60, 65)):
    """東西線の先頭の前の走行表の先行（団子の走り方か惰行ポイント・確率0.5で木場・門前仲町・茅場町の停車を標準停車＋0〜30秒）。"""
    if rng.random() < 0.5:
        v1, v2 = rng.choice(CFG.F_SLOW_PATTERNS_TRAIN)
        csv = CFG.f_train_slow_csv(v1, v2)
    else:
        csv = CFG.f_train_csv(rng.choice(list(speeds)), 30, 30)
    fd = {k: CFG.std_dwell(k) + rng.randint(0, 30) for k in TOZAI_DELAY_STATIONS} if rng.random() < 0.5 else {}
    return {"csv": csv, "headway": float(rng.randint(int(MIN_HW), int(HW))), "forward_dwell": fd}


def sample_eval_episode_tozai(rng):
    """東西線のランダム評価のエピソード（5駅の sample_eval_episode_ext5 と同じ割合。間隔140秒か110〜139秒）。"""
    n = rng.choice([4, 5])
    hw = _sample_hw(rng)
    delays, extra = {}, {}
    ontime = rng.random() < 0.5
    for i in range(n):
        if not ontime:
            delays[i] = float(rng.choice([0, 0, rng.randint(1, 60)]))
        if rng.random() < 0.5:
            extra[i] = {rng.choice(TOZAI_DELAY_STATIONS): float(rng.randint(0, 30))}
    delays = _keep_min_gap(delays, n, hw)
    replay = _tz_replay(rng, (50, 55, 60, 65)) if rng.random() < 0.3 else None
    dispatch = _sample_dispatch_tozai(rng, n) if rng.random() < 0.15 else None
    tr = _trains(n, hw, delays=delays, extra=extra)
    return _case("R", f"ランダム（{n}本・{hw:.0f}秒）", tr, replay=replay, dispatch=dispatch)


def sample_train_episode_tozai(rng):
    """東西線の学習（M2）のマルチのエピソード（5駅の sample_train_episode_ext5 と同じ割合）: 列車3〜5本・間隔140秒か110〜139秒・
    初期の遅れ（半分は全列車定時。前の列車との発車の間隔は110秒以上）・突発的な遅延（列車ごとに確率0.5で木場・門前仲町・茅場町の1駅に0〜30秒）・
    先頭の前の走行表の先行（確率0.3。無ければ標準運転の先行）・最後尾の後ろの後続モデル（確率0.3）・指令（確率0.15・当該駅は4駅から）・β。"""
    n = rng.choice([3, 4, 5, 5])
    hw = _sample_hw(rng)
    delays, extra = {}, {}
    gap = None
    u = rng.random()
    if TC_TRAIN and u < 0.2:
        # 【2026-12-17 利用者のテストケース案】1本が東陽町を60〜120秒遅れて発車し、後ろの列車は東陽町の最小の間隔
        # （CBTC 60秒か ATC 90秒・時刻表の間隔より広くしない）で詰まる。間隔はダイヤどおり（詰まりは最小の間隔で起こす）
        hw = float(HW)
        delays[rng.randrange(n)] = float(rng.randint(60, 120))
        gap = rng.choice([TC_GAP_CBTC, TC_GAP_ATC])
    elif u >= 0.5:
        for i in range(n):
            delays[i] = float(rng.randint(0, 60))
        delays = _keep_min_gap(delays, n, hw)
    if TC_TRAIN and gap is None:
        gap = TC_GAP_CBTC
    for i in range(n):
        if rng.random() < 0.5:
            extra[i] = {rng.choice(TOZAI_DELAY_STATIONS): float(rng.randint(0, 30))}
    replay = _tz_replay(rng) if rng.random() < 0.3 else None
    tail = None
    if rng.random() < 0.3:
        last = delays.get(n - 1, 0.0)
        tail = {"delay": max(float(rng.choice([0, 0, rng.randint(0, 240)])), last - (HW - MIN_HW))}
    dispatch = _sample_dispatch_tozai(rng, n) if rng.random() < 0.15 else None
    beta = 0.0 if rng.random() < 0.7 else rng.uniform(0.0, 0.3)
    return _case("T", f"学習（{n}本・{hw:.0f}秒）", _trains(n, hw, delays=delays, extra=extra),
                 replay=replay, tail=tail, dispatch=dispatch, beta=beta, origin_gap=gap)


if __name__ == "__main__":
    for c in ma_cases():
        tr = " ".join(f"{t['name']}:D{t['D']:.0f}" + (f"+{t['delay']:.0f}" if t["delay"] else "")
                      + (f" 延び{t['extra']}" if t["extra"] else "") for t in c["trains"])
        extra = []
        if c["replay"]:
            extra.append(("ダイヤどおりの先行" if c["replay"].get("lead") else "先行")
                         + f" {c['replay']['csv'].split('/')[-1]} hw{c['replay']['headway']:.0f}")
        if c["tail"]:
            extra.append(f"後続モデル {c['tail']}")
        if c["dispatch"]:
            extra.append(f"指令 {c['dispatch']}")
        if c["beta"]:
            extra.append(f"β={c['beta']}")
        print(f"{c['name']}  {c['desc']}\n      {tr}  {'・'.join(extra)}\n      見たい協調: {c['note']}")
