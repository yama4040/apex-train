# -*- coding: utf-8 -*-
"""
暫定ルール報酬（複数駅間版・フェーズ2用）。

【位置づけ】CLAUDE.md の制約「報酬はLLMを蒸留したNNの出力のみ」に対する**一時的な例外**である。
報酬NNが用意できるまで環境・DQNの構造を検証するために使い、フェーズ3で必ず
`direct_reward_predictor_ymulti`（LLM蒸留NN）へ置き換える。

同時に、この関数は `prompt_ymulti.py` に書く評価軸の**実行可能な下書き**でもある。
両者が食い違うとルール報酬で学習した方策とLLM評価が矛盾するため、
プロンプトを直したらこちらも直すこと（逆も同じ）。

戻り値は 0.0〜1.0。0.5 が中立で、環境側でゼロ中心化される。
"""
import config_ymulti as CFG
import reward_features_ymulti as rf


def _f(raw, key, default=0.0):
    return rf._f(raw, key, default)


def _s(raw, key):
    return rf._s(raw, key)


# =============================================================================
# 駅停車中の発車判断
# =============================================================================
def evaluate_hold_at_station(raw):
    """駅停車中の「発車するか／待機を続けるか」を評価する。

    `prompt_ymulti.py` の「駅停車中の発車判断の評価基準」と**1対1で対応させてある**。
    片方を直したらもう片方も直すこと。

    判定は算出済みの2つの数値だけで行う（指令交信の内容は
    `forward_clear_remaining_time` に既に反映済みなので、ここで再解釈しない）。

        先行クリア残時間 ≦ 停止限界到達時間 − 30秒 → 状況① 発車してよい
        上記より大きく停止限界到達時間以下          → 状況② 際どい
        先行クリア残時間 > 停止限界到達時間          → 状況③ 発車してはいけない
    """
    dwell = _f(raw, "dwell_elapsed")
    dwell_min = _f(raw, "dwell_min", CFG.DWELL_MIN)
    departing = (_s(raw, "current_notch") == "力行（加速）中")

    # 最低停車時間までは発車を選ぶことが制御上できない＝行動の余地がないので中立。
    # 指令交信より優先する（プロンプトの Step C 1行目と一致）。
    if dwell < dwell_min:
        return 0.5

    clear = _f(raw, "forward_clear_remaining_time")
    reach = _f(raw, "time_to_stop_limit")
    over = max(0.0, dwell - CFG.STD_DWELL)
    # 標準停車からの超過に対する減点係数（0秒で1.0 → DWELL_PENALTY_FULL_S 秒で0.0）
    decay = max(0.0, 1.0 - over / CFG.DWELL_PENALTY_FULL_S)

    if clear > reach:
        # 状況③: 今発車すると停止限界に着く時点で先行がまだ次駅にいる＝機外停車する。
        # 駅に留まるのが唯一の正解なので、標準停車超過による減点は適用しない。
        return 0.05 if departing else 0.9
    if clear > reach - 30.0:
        # 状況②: 際どい。待てば先行の状況が分かるので短時間の待機は許容する。
        return 0.5 if departing else 0.35 + 0.25 * decay
    # 状況①: 先行は先に居なくなる。ただし前後の車間を均すために留まるのが正しい場合がある。
    #
    # 【2026-09-29 追加】プロンプトの Step B-2 と1対1で対応させてある。
    # 乖離が負（前が詰まり後ろが開いている）で60秒以上なら駅に留まって調整する方が正しい。
    # 走行中に吸収するには区間平均速度が33km/h程度まで落ちるため、駅で待つ方が
    # 遅延量は同じで乗り心地・エネルギー・乗降のいずれでも優る。
    #
    # 【2026-09-29 実測】**乖離が負のときに後続が接近することはない**（相関 −0.69。
    # 乖離 −45秒以下の行では後続到達時間が最小127秒）。乖離が負とは
    # 「後続が開いている」ことそのものだから。よって「乖離が負だが後続が接近」の
    # 分岐は置かない（プロンプトの Step B-2 からも同じ理由で削除してある）。
    dev = _f(raw, "headway_deviation")
    has_bwd = "後続列車なし" not in _s(raw, "backward_info")
    if has_bwd and dev <= -CFG.SPACING_HOLD_DEVIATION_S:
        # 前が詰まり後ろが開いている。間隔調整のための待機なので超過の減点は適用しない
        return 0.4 if departing else 0.85
    if has_bwd and dev >= CFG.SPACING_HOLD_DEVIATION_S:
        return 0.9 if departing else 0.2          # 後ろが詰まっている＝留まってはならない
    return 0.9 if departing else 0.35 * decay


# =============================================================================
# 走行中
# =============================================================================
def evaluate_running(raw, mode):
    speed = _f(raw, "current_speed")
    limit = _f(raw, "speed_limit")
    signal = _f(raw, "signal_speed")
    required = _f(raw, "required_speed")
    target_ns = _f(raw, "target_speed_no_stop", required)
    v_std = _f(raw, "v_std")
    dist = _f(raw, "dist_to_next_station")
    req_stop = _f(raw, "req_stop_dist")
    delta_stop = dist - req_stop
    # 実効停止余裕（駅とCBTC停止限界の手前側に対する余裕）。CSVに無い旧データは delta_stop で代替。
    delta_eff = _f(raw, "delta_stop_eff", delta_stop)
    phase = _s(raw, "phase")
    notch = _s(raw, "current_notch")
    prev = _s(raw, "prev_notch")
    holding = _f(raw, "holding_time")
    prev_dur = _f(raw, "prev_notch_duration")
    coast_ok = _f(raw, "coast_reachable") >= 0.5
    c_acc = _f(raw, "coast_accel")
    p_acc = _f(raw, "power_accel")

    accel = (notch == "力行（加速）中")
    brake = (notch == "ブレーキ（減速）中")
    coast = (notch == "惰行中")

    # --- 絶対ルール: 現示・制限の超過 ---
    if limit > 0.0 and speed > limit + 0.5:
        return 0.0 if accel else 0.3
    if signal > 0.0 and speed > signal + 0.5:
        return 0.0 if accel else 0.3

    # --- 駅停車完了: 停止位置誤差の段階評価 ---
    if phase == "駅停車完了（速度0km/h）":
        err = abs(dist)          # 駅までの残り[m]（負なら過走）
        if err <= 1.0:
            return 1.0
        if err <= 3.0:
            return 0.8
        if err <= 5.0:
            return 0.6
        if err <= 10.0:
            return 0.4
        return 0.1

    # --- ちんたら運転（極低速での惰性走行）は明確に減点する ---
    # 現示が開いているのに数km/hで這って進むのは、時間・エネルギーの両面で最悪であり、
    # 環境側の停滞検出でエピソードが打ち切られる領域でもある。
    # 「信号待ちから復帰したら速やかに加速する」という挙動をここで作る。
    if speed < 5.0 and dist > 30.0 and signal > 5.0:
        return 0.9 if accel else 0.05

    # --- 次駅への減速フェーズ ---
    if phase == "次駅への減速フェーズ（駅手前400m以内）":
        # 【最初に判定】標準運転曲線を大きく下回っている＝減速しすぎ。
        # delta_stop に余裕があるからと惰行を高評価にしてはならない
        # （DQN実測で駅47m手前・v_std比 −18km/h の惰行に旧基準が0.9を付けていた）。
        # 【2026-09-29】駅間停車防止・間隔調整で**意図的に**速度を落としている局面は除外する。
        # ここで力行を高評価にすると、先行が塞いでいる間ノコギリ運転になる。
        intentional = mode in ("anti_mid_stop", "spacing")
        if (not intentional and dist > CFG.FINAL_APPROACH_M
                and (v_std - speed) >= CFG.V_STD_UNDER_TOL):
            # 【2026-09-14】プロンプトの配点改訂に同期。旧 0.4/0.25/0.1 は幅が狭く、
            # 実ラベルが 力行0.345 / 惰行0.395 / 制動0.255 と順序まで逆転していた。
            if brake:
                return 0.02
            return 0.40 if accel else 0.15
        # 【2026-09-29】判定は **delta_stop_eff**（駅とCBTC停止限界の手前側に対する余裕）で行う。
        # 先行が次駅に在線している間は駅ではなく停止限界が止まるべき点になる。
        if delta_eff <= 0.0:
            # 制動しないと止まれない
            return 0.9 if brake else 0.0
        if delta_eff <= 15.0:
            return 0.9 if brake else 0.5
        if delta_eff <= 60.0:
            # 制動開始が近い。惰行で詰めるのが最良、早すぎる制動は減点
            if coast:
                return 0.9
            return 0.35 if brake else 0.3
        # まだ余裕がある。力行は無駄、制動はもっと無駄
        if coast:
            return 0.85
        if accel:
            return 0.3 if speed < required else 0.1
        return 0.15

    # --- 指令交信の当該駅が2駅以上先なら、その駅間は塞がれていない＝通常運転として評価する ---
    dtype = _s(raw, "dispatch_type") or "none"
    ahead = _f(raw, "dispatch_station_ahead", -1.0)
    if dtype != "none" and ahead >= 2.0 and mode == "anti_mid_stop":
        mode = "normal"

    # --- 駅間停車防止モード ---
    if mode == "anti_mid_stop":
        # 【2026-09-29】基準を target_speed_no_stop から **signal_free_speed（現示回避速度）** に変える。
        # tsns は「今の現示の下で機外停車しない上限」で、先行が発車して現示が上がることを
        # 織り込まないため、実測で clear=120秒のとき tsns 66.8km/h に対し
        # 現示に当たらない速度は 35.1km/h と、30km/h も甘かった。
        sfs = raw.get("signal_free_speed")
        if sfs in (None, "", "nan"):
            # どんな速度でも現示に当たる。駅に留まるべき局面なので走行中は制動寄りを是とする
            return 0.7 if (brake or coast) else 0.1
        margin = speed - float(sfs)
        if speed <= 0.5 and dist > 20.0:
            return 0.5          # 既に機外停車している。ノッチ操作を責めても仕方ないので中立
        # 【重要】速度を抑えるモードであっても、惰行を続けて駅に届かないなら駅間停車を招く。
        # 「target_speed_no_stop 付近だから惰行でよい」と評価してはならない
        # （LLMとの突き合わせで、この局面をLLMは0.2、旧ルールは0.85と正反対に評価していた）。
        if coast and not coast_ok and dist > 400.0:
            return 0.2
        if margin > 5.0:
            return 0.05 if accel else (0.75 if (coast or brake) else 0.3)
        if margin > 0.0:
            return 0.2 if accel else 0.8
        if margin > -10.0:
            return 0.85 if coast else (0.6 if accel else 0.5)
        # 下げすぎ（無駄に遅い）
        return 0.5 if accel else 0.3

    # --- 間隔調整モード ---
    # 乖離の符号でどの向きのノッチが正しいかが決まる。数値の目標速度は与えない。
    if mode == "spacing":
        dev = _f(raw, "headway_deviation")
        # 【重要】間隔を均すためであっても、惰行を続けて駅に届かないなら駅間停車を招く。
        # 駅間停車防止モードと同じ罠（「基準付近だから惰行でよい」と評価してはならない）。
        if not coast_ok and dist > 400.0:
            # 惰行では駅に届かない＝駅間停車を招く。**3ノッチすべてを明示する**
            # （惰行だけ減点すると制動が最良になってしまう）。
            return 0.85 if accel else (0.2 if coast else 0.05)
        if speed < 5.0 and dist > 30.0:
            return 0.9 if accel else 0.05     # ちんたら運転。間隔より失速回避が優先
        if dev < 0.0:
            # 前が詰まり後ろが開いている → 速度を落として後ろへ寄せる。惰行が最良。
            # 惰行で足りるなら制動は使わない（実効停止余裕が大きいうちの制動は過剰）。
            if coast:
                return 0.9
            if brake:
                return 0.5 if delta_eff <= 60.0 else 0.3
            return 0.2                      # 力行は逆向き
        # 後ろが詰まっている → 遅れずに走る。理由のない制動を減点する。
        if brake and delta_eff > 60.0:
            return 0.15
        if accel:
            return 0.85 if speed < v_std else 0.4
        return 0.7

    # --- 【2026-10-06】速すぎの上限（通常運転・プロンプトの「速すぎの上限」と1対1）---
    over_now = speed - v_std
    def _over_cap():
        """【2026-10-07】上回った分に応じた段階的な上限（プロンプトの表と1対1）。"""
        if over_now >= CFG.V_STD_OVER_CAP:
            c, p_, b_ = 0.5, 0.0, (0.5 if over_now >= CFG.V_STD_OVER_TOL else 0.3)
        elif over_now >= 4.0:
            c, p_, b_ = 0.6, 0.0, 0.3
        elif over_now >= 3.0:
            c, p_, b_ = 0.7, 0.1, 0.4
        else:
            c, p_, b_ = 0.8, 0.2, 0.5
        return p_ if accel else (c if coast else b_)

    # --- 出発直後の加速フェーズ ---
    # 出発直後には「速すぎの上限」を当てない。駅の数m手前に止まってから発車すると、駅より手前では
    # v_std が0なので、正しい加速まで「速すぎ」と判定してしまう（実測: 変換由来の行で v_std=0・速度8〜18km/h）。
    if phase == "駅出発直後の加速フェーズ（20秒以内）":
        if accel:
            return 0.95 if speed < min(required, v_std) + 5.0 else 0.4
        return 0.3

    # --- 標準運転曲線を大きく上回る加速は、遅延回復でも勾配でも減点する ---
    # （プロンプトの「遅延回復モード」の表と1対1で対応させる）
    over = speed - v_std
    if over >= CFG.V_STD_OVER_TOL:
        return 0.2 if accel else 0.85
    # --- 上り勾配で力行しても伸びない局面は、力行継続が正しい ---
    # ただし v_std を上回っていない場合に限る（上の分岐を先に通す）
    steep_up = (p_acc < 0.45)
    if steep_up and accel and speed < required - 1.0 and over < 5.0:
        return 0.9

    # --- ノコギリ運転（短時間でのノッチ往復）は減点 ---
    # 【2026-09-11】prompt_ymulti.py のノコギリ規則と1対1に揃えた（設計メモ §10.13）。
    #  ・閾値を 7.0 秒 → **5.0 秒**（プロンプトの定義に合わせる）
    #  ・除外は「急勾配で力行しても伸びない局面の 力行⇔惰行」のみ。
    #    **制動が絡む切替は勾配を理由に除外しない**（prev が制動でも除外していた誤りを修正）
    #  ・判定結果は「上限」として効かせる。以降の巡航・遅延回復の評価で
    #    これを上回る値を返さないよう、ここで確定させる
    hunting = (holding < 5.0 and prev_dur < 5.0 and notch != prev)
    if hunting and steep_up and not brake and prev != "ブレーキ（減速）":
        hunting = False          # 急勾配の 力行⇔惰行 のみ除外
    if hunting:
        if prev_dur < 1.5:
            return 0.0
        if prev_dur < 3.5:
            return 0.2
        return 0.4

    # 【2026-10-07 v5】定速保持の力行（巡航で v_std をわずかに下回るときの力行）は、惰行の継続と同じく高く評価する
    # （プロンプトの「定速保持の力行」と1対1。ノコギリの上限の方が低いので、その後に判定する）
    if (mode == "normal" and phase.startswith("巡航") and accel
            and -CFG.V_STD_OVER_GRADE_START <= over_now < 0.0):
        return 0.9

    # 速すぎの上限（巡航のみ。ノコギリの上限の方が低いので、その後に判定する）
    if mode == "normal" and over_now >= CFG.V_STD_OVER_GRADE_START and phase.startswith("巡航"):
        return _over_cap()

    # --- 惰行で駅に届かない（+11.4‰で失速する）局面での惰行は減点 ---
    if coast and not coast_ok and dist > 400.0:
        return 0.2

    # --- 巡航・遅延回復 ---
    dev = speed - v_std
    if mode == "delay_recovery":
        # 定時到達に制限速度びたづきが必要。力行の継続を高く評価する。
        # ただし標準運転曲線を上回っている分だけ評価を下げる（過剰加速の抑制）。
        if over >= 0.0:
            # 0〜10km/h の超過帯。力行・惰行とも中立寄りにする
            return 0.6 if accel else 0.6
        if accel:
            return 0.95
        if coast:
            return 0.4
        return 0.1
    # 通常運転: 標準運転曲線への追従を基準にする
    if speed > required + 3.0:
        return 0.2 if accel else 0.85          # 速すぎる。惰行・制動で落とすのが正しい
    if dev > 5.0:
        return 0.25 if accel else 0.8
    if dev < -5.0:
        return 0.85 if accel else 0.3          # 標準より遅い。力行で戻す
    # 標準運転曲線の近く。惰行の継続が最も省エネ
    if coast:
        return 0.9
    if accel:
        return 0.6 if speed < required else 0.35
    return 0.2                                   # 理由のない制動


# =============================================================================
# 入口
# =============================================================================
# --- ノッチ継続の加点（prompt_ymulti.py「# ノッチ継続の加点」と1対1）---
# ノコギリの減点だけだと「切り替えた方が得」になりやすい。実測でも報酬NNの
# 「継続 − 切替」が平均 −0.16〜−0.22 と切替寄りだった（2026-09-13）。
HOLD_BONUS_MID = 0.05      # holding_time 5〜15秒
HOLD_BONUS_LONG = 0.10     # holding_time 15秒以上
HOLD_BONUS_MIN_REWARD = 0.5  # 加点前の評価がこれ以上のときだけ加点する


def _hold_bonus(raw, value):
    """妥当なノッチを長く継続できていることへの加点。"""
    if value < HOLD_BONUS_MIN_REWARD:
        return 0.0                     # 基準に合わないノッチを漫然と続けても加点しない
    holding = _f(raw, "holding_time")
    prev_dur = _f(raw, "prev_notch_duration")
    if holding < 5.0:
        return 0.0
    if holding < 5.0 and prev_dur < 5.0:
        return 0.0                     # ノコギリ該当（保険。上の条件で既に除かれる）
    return HOLD_BONUS_LONG if holding >= 15.0 else HOLD_BONUS_MID


def evaluate(raw, mode=None):
    """生の状態辞書 → 0.0〜1.0 の評価値。"""
    mode = mode or raw.get("mode") or rf.decide_mode(raw)
    if mode == "hold_at_station":
        return evaluate_hold_at_station(raw)   # 停車中の発車判断に継続加点は適用しない
    value = evaluate_running(raw, mode)
    if value <= 0.0:
        return 0.0                     # 即0.0ルールに当たった行は加点しない
    return min(1.0, value + _hold_bonus(raw, value))
