# -*- coding: utf-8 -*-
"""
複数列車の協調運転（マルチエージェント化）の**テストケースとエピソードの引き方**（2026-11-16・`docs_マルチエージェント_設計.md` §6.2・§8.2）。

シナリオは次の辞書（multi_train_sim_ymulti.MultiTrainSim.setup に渡す）:
    {"name": "MA03", "desc": "...",
     "trains": [{"name": "A", "D": 0.0, "delay": 0.0, "extra": {1: 30.0}}, ...],
         D      … ダイヤの羽前成田の発車（通算時刻・秒）
         delay  … 初期の遅れ（羽前成田の着・発が遅れる）
         extra  … 駅で発車できない時間の足し {0=羽前成田/1=白兎/2=蚕桑: 秒}（突発的な遅延。本人にも後ろにも知らせない）
     "replay": {"csv": 走行表, "headway": 先頭の列車より何秒前に羽前成田を出たか, "forward_dwell": {1: 秒, 2: 秒}}
               （指定しなければ、ダイヤどおりの先行〔lead_replay〕を先頭の前に置く。lead=False で置かない）,
     "tail":   None か {"delay": 秒, "interval": 秒}（最後尾の後ろのルールの後続）,
     "dispatch": None か {"type": 種類, "station": 1=白兎/2=蚕桑, "train": 当該の列車の番号（0始まり）か "replay",
                          "dwell": 当該の列車の当該駅での停車[秒]（省略は種類の目安）, "text": 本文の型（省略可）}
                 （2026-11-18〜 後ろの全列車が観測する。待つ指令なら k 本後ろの列車は「前の列車が止まる駅」の手前で待つ）,
     "beta": 乗降の延び（停車＝30秒＋β×（前の列車の発車から自分の到着まで − 標準））}

実行（一覧の表示）: uv run python ma_scenarios_ymulti.py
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
    return {"csv": CFG.f_train_csv(65, 30, 30), "headway": float(hw), "forward_dwell": {}, "lead": True}


def _case(name, desc, trains, replay=None, tail=None, dispatch=None, beta=0.0, note="", lead=True):
    """lead=True なら、走行表の先行が無いとき先頭の前にダイヤどおりの先行を置く（lead_replay）。"""
    if replay is None and lead:
        replay = lead_replay(trains)
    return {"name": name, "desc": desc, "trains": trains, "replay": replay, "tail": tail,
            "dispatch": dispatch, "beta": float(beta), "note": note}


def ma_cases():
    """協調の固定のテストケース（設計図 §6.2 の表）。"""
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


def eval_episodes(n=200, seed=20261116):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        s = sample_eval_episode(rng)
        s["name"] = f"R{i:03d}"
        out.append(s)
    return out


def sample_train_episode(rng):
    """学習（M2）のマルチのエピソード（設計図 §8.2）: 列車2〜4・間隔120秒か90〜119秒（11/18〜）・初期の遅れ（半分は全列車定時。
    前の列車との発車の間隔は90秒以上）・
    白兎の停車の延び（確率0.5で0〜30秒）・先頭の前の走行表の先行（確率0.3）・最後尾の後ろの後続モデル（確率0.3）・指令（確率0.15）・β。"""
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
