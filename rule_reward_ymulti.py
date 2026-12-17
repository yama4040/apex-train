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


def _mode_of(raw, mode=None):
    """評価に使う運転モード（渡された mode・行の mode 列・判定〔rf.decide_mode〕の順）。【2026-11-05 v20】
    pandas で読んだ行では空の mode 列が NaN（真と判定される）になり、`mode or raw.get("mode")` が NaN を返してどのモードの規則にも当たらなかった
    （評価ランナーは csv.DictReader で読むので空欄は "" で、LLM に出す欄は正しかった）。文字列で "nan" でないものだけをモードとみなす。"""
    for m in (mode, raw.get("mode") if hasattr(raw, "get") else None):
        if isinstance(m, str) and m and m.lower() != "nan":
            return m
    return rf.decide_mode(raw)


def _s(raw, key):
    return rf._s(raw, key)


# =============================================================================
# 駅停車中の発車判断
# =============================================================================
def hold_even_case(raw):
    """【2026-11-26 v28・利用者の判断】駅で間隔がそろうまで留まる局面か: 山形の停車中で最低停車時間を過ぎ、指令で待っていない・状況①
    （先行クリア残 ≦ 停止限界到達 − 30秒）・ダイヤの発車時刻を過ぎていて、後続がいて、発車予定を過ぎて留まっていて（超過が正）、
    乖離が −60秒（SPACING_HOLD_DEVIATION_S）より大きく −10秒（SPACING_HOLD_END_S）以下（evaluate_hold_at_station の値は待機0.85・発車0.4）。
    報酬NN の特徴量 hold_even_rule にも使う。"""
    # 【2026-12-04 t28】東西線も当てる（CFG.T28_PORT_V28_V29。t27 までは山形だけ）
    if (not CFG.V28_HOLD_UNTIL_EVEN or (CFG.LINE == "tozai" and not getattr(CFG, "T28_PORT_V28_V29", False))
            or _f(raw, "is_dwelling") < 0.5):
        return False
    if _f(raw, "dwell_elapsed") < _f(raw, "dwell_min", CFG.DWELL_MIN) or dispatch_hold_waiting(raw):
        return False
    # 【2026-12-04 v31】先行の遅れを観測していなければ状況②③も状況①として扱う（evaluate_hold_at_station と同じ）
    if ((_f(raw, "forward_clear_remaining_time") > _f(raw, "time_to_stop_limit") - 30.0 and not station_hold_relaxed(raw))
            or rf.before_sched_dep(raw)):
        return False
    if "後続列車なし" in _s(raw, "backward_info"):
        return False
    dev = rf.hold_deviation(raw)                     # 【2026-12-11 t30】後続が取り戻せる分を足した乖離（t30 でなければ乖離そのもの）
    hold_s = rf.spacing_hold_threshold(raw)          # 【2026-12-04 日中の規則の下書き】日中は留まり始めるしきい値が違う（None なら留まらない）
    if hold_s is None:
        return False
    return (rf.dwell_over_plan(raw) > 0.0 and -hold_s < dev <= -CFG.SPACING_HOLD_END_S)


def leader_delay_observed(raw):
    """【2026-12-04 v31】先行の遅れを観測しているか: 先行が自列車の次駅で所定の停車を過ぎても止まっている（forward_observed_delay が正）・
    先行の遅れが CFG.LEADER_DELAYED_S（30秒）以上（先行クリア残時間の見込みに +15秒が入る）・指令がある（指令の駅の判断は Step B-1 か状況②③）。"""
    if _f(raw, "forward_observed_delay") > 0.5:
        return True
    if _f(raw, "forward_train_delay") >= float(getattr(CFG, "LEADER_DELAYED_S", 30.0)):
        return True
    return (_s(raw, "dispatch_type") or "none") != "none"


def station_hold_relaxed(raw):
    """【2026-12-04 v31（東西線 t29）・利用者の判断「先行が遅延しなければ自列車も遅延させたくない」】駅の発車判断で、先行の遅れを観測していないので
    状況②・③でも【状況①】（発車してよい）として扱うか（CFG.HOLD_ONLY_IF_LEADER_DELAYED のときだけ）。駅間に止まる見込みは走りながら早めに惰行して避ける。"""
    if rf.t30_hold_front():
        # 【2026-12-11 t30（東西線）・利用者の判断「P3」】後ろの列車は、遅れた先行のために駅で待たない（指令が無ければ状況②③でも状況①）。
        # 先行の突発的な遅延は走りながら早めに惰行して駅間停車を避け、列車の間隔は遅れた列車より前の列車が駅で調整する
        return (_s(raw, "dispatch_type") or "none") == "none"
    return bool(getattr(CFG, "HOLD_ONLY_IF_LEADER_DELAYED", False)) and not leader_delay_observed(raw)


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

    # 【2026-10-22（v11）利用者の判断】指令で長く止まる先行が当該駅（次駅）をまだ発車していなければ、運転再開まで駅で待つ。
    # 指令の時間は目安で実際はずれるので、先行クリア残時間（見込み）と停止限界到達時間から発車を決めない（状況①②でも待つ）
    # 【2026-11-15 v23】待つかどうかは指令の内容で LLM が判断する（dispatch_judgment）。待つなら運転再開を観測するまで
    if dispatch_hold_waiting(raw):
        return 0.05 if departing else 0.9

    clear = _f(raw, "forward_clear_remaining_time")
    reach = _f(raw, "time_to_stop_limit")
    # 【2026-10-20 v8】超過は「発車予定」（標準停車30秒の終わりとダイヤの発車時刻の遅い方）から数える。
    # 遅れている列車は従来の「標準停車からの超過」と同じ値。早着して発車時刻まで待った列車は、発車時刻を過ぎてから数える
    over = rf.dwell_over_plan(raw)
    # 発車予定からの超過に対する減点係数（0秒で1.0 → DWELL_PENALTY_FULL_S 秒で0.0）
    decay = max(0.0, 1.0 - over / CFG.DWELL_PENALTY_FULL_S)

    # 【2026-12-04 v31】先行の遅れを観測していなければ、状況②③でも状況①として扱う（駅で備えて待たない。駅間に止まる見込みは走りながら早めに惰行して避ける）
    relaxed = station_hold_relaxed(raw)
    if clear > reach and not relaxed:
        # 状況③: 今発車すると停止限界に着く時点で先行がまだ次駅にいる＝機外停車する。
        # 駅に留まるのが唯一の正解なので、標準停車超過による減点は適用しない。
        return 0.05 if departing else 0.9
    if rf.before_sched_dep(raw):
        # 【2026-10-20 v8（利用者の判断）】早着して、ダイヤの発車時刻（標準運転時分と標準停車時間を足した時刻）になっていない。
        # 時刻表どおりに発車するのが正解で、今の発車は早発。状況①②・間隔調整・後続の接近によらず待つ
        # （以前は標準停車30秒を超えた待機を減点しており、早着すると時刻より早く発車する方が得だった）
        return 0.1 if departing else 0.9
    if clear > reach - 30.0 and not relaxed:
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
    dev = rf.hold_deviation(raw)                     # 【2026-12-11 t30】後続が取り戻せる分を足した乖離（t30 でなければ乖離そのもの）
    has_bwd = "後続列車なし" not in _s(raw, "backward_info")
    hold_s = rf.spacing_hold_threshold(raw)          # 【2026-12-04 日中の規則の下書き】日中は CFG.DAYTIME_HOLD_DEVIATION_S（None なら留まらない）
    if has_bwd and hold_s is not None and dev <= -hold_s:
        # 前が詰まり後ろが開いている。間隔調整のための待機なので超過の減点は適用しない
        return 0.4 if departing else 0.85
    # 【2026-11-26 v28・利用者の判断】間隔調整のために発車予定を過ぎて留まっている（超過が正）なら、乖離が −SPACING_HOLD_END_S（10秒）を
    # 上回る（前後の間隔がほぼそろう）まで留まる（−60秒で発車すると約60秒ぶんの偏りが残る）。山形だけ（東西線 t27 は変えない）
    if hold_even_case(raw):
        return 0.4 if departing else 0.85
    if has_bwd and dev >= CFG.SPACING_HOLD_DEVIATION_S:
        # 後ろが詰まっている＝留まってはならない。
        # 【2026-10-09 v6】待機は「後続なしの状況①の待機」より高くしない（超過が約13秒を超えると
        # 0.35×decay が 0.2 を下回り、後続に詰められている方が点が高い逆転になっていた）
        return 0.9 if departing else min(0.2, 0.35 * decay)
    return 0.9 if departing else 0.35 * decay


# =============================================================================
# 走行中
# =============================================================================
def over_table_cap(speed, v_std, notch):
    """速すぎの段階的な上限（通常運転の巡航で v_std を V_STD_OVER_GRADE_START 以上上回るとき。プロンプトの表と1対1）。

    【2026-10-07】上回った分に応じて段階的に下げる。【2026-10-09 v6】継続の加点を足したあとも、この値を超えない。
    """
    over = speed - v_std
    if over >= CFG.V_STD_OVER_CAP:
        c, p_, b_ = 0.5, 0.0, (0.5 if over >= CFG.V_STD_OVER_TOL else 0.3)
    elif over >= 4.0:
        c, p_, b_ = 0.6, 0.0, 0.3
    elif over >= 3.0:
        c, p_, b_ = 0.7, 0.1, 0.4
    else:
        c, p_, b_ = 0.8, 0.2, 0.5
    return p_ if notch == "力行（加速）中" else (c if notch == "惰行中" else b_)


def _effective_mode(raw, mode):
    """指令の当該駅が2駅以上先なら、駅間停車防止は通常運転として評価する（evaluate_running と同じ読み替え）。
    【2026-10-23 v12】後続列車がいて、後続のことを考えると遅れを取り戻す必要がない遅延回復も通常運転として評価する。"""
    dtype = _s(raw, "dispatch_type") or "none"
    if mode == "anti_mid_stop" and dtype != "none" and _f(raw, "dispatch_station_ahead", -1.0) >= 2.0:
        return "normal"
    if mode == "spacing" and rf.is_daytime(raw):
        return "normal"                  # 【2026-12-04 日中の規則の下書き】日中は走行中の間隔調整をしない（行の mode 列が間隔調整でも通常運転で評価）
    if mode == "spacing" and t33_spacing_to_normal(raw):
        return "normal"                  # 【2026-12-17 t33】東西線は、後ろが空いていても走行中は遅く走って間隔を均さない（駅で調整する）
    if mode == "delay_recovery" and recovery_unneeded_for_backward(raw):
        return "normal"
    return mode


def t33_spacing_to_normal(raw):
    """【2026-12-17 t33（東西線だけ）・利用者の判断「案1」】間隔調整モード（乖離が負＝前が詰まり後ろが空いている）として示された走行中の行を
    通常運転で評価するか。モードの判定（rf.active_modes）は t33 の局面で間隔調整を示さないので、ここに来るのは行の mode 列が外から間隔調整と
    与えられた行。間隔調整を示す乖離（−SPACING_DEVIATION_S 以下）の行だけ（それより小さい乖離の駅接近の目安〔v16 approach_case〕は今までどおり）。"""
    return rf.t33_front_open(raw) and _f(raw, "headway_deviation") <= -CFG.SPACING_DEVIATION_S


# =============================================================================
# 【2026-10-23（v12）利用者の判断】後続列車がいるときの遅延回復・エピソードが失敗で終わる操作
# =============================================================================
def projected_deviation_after_recovery(raw):
    """遅れをすべて取り戻したときの乖離の見込み[秒]（v12）。取り戻すと先行に近づき後続から離れるので、
    乖離（headway_deviation。負＝前が詰まり後ろが開いている）は取り戻した秒のおよそ2倍だけ負の側へ動く（後続が今の走り方を続けると仮定）。"""
    return _f(raw, "headway_deviation") - 2.0 * max(_f(raw, "total_delay"), 0.0)


def backward_recovery_choice(raw):
    """後続列車がいて遅延回復モードが成立している走行中の行か（v12。遅れを取り戻す必要があるかを LLM が判断する局面）。
    プロンプトはこの行で通常運転（normal）も選べるようにする（prompt_ymulti.allowed_modes）。"""
    if _f(raw, "is_dwelling") >= 0.5:
        return False
    if rf.extract_backward_info(_s(raw, "backward_info"))[0] < 0.5:
        return False
    return "delay_recovery" in [m[0] for m in rf.active_modes(raw)]


def recovery_unneeded_for_backward(raw):
    """後続のことを考えると、これ以上遅れを取り戻す必要がないか。

    【2026-11-04 v18・利用者の判断】後続がいて、取り戻す遅れ（自列車の遅れ − 目標の遅れ〔到着間隔がそろうところ・rf.recovery_target_delay〕）が
    10秒未満なら不要（通常運転として評価する）。モードの判定（rf.active_modes）もこの条件で遅延回復を示さないので、ここに来るのは
    行の mode 列が外から遅延回復と与えられた行だけ。v12 は「遅れをすべて取り戻したときの乖離の見込みが −45秒より負なら不要」だった
    （取り戻すか取り戻さないかの二択で、後ろ詰まりの規則と境目で食い違う）。"""
    if rf.extract_backward_info(_s(raw, "backward_info"))[0] < 0.5:
        return False
    return _f(raw, "total_delay") >= rf.DELAY_RECOVERY_MIN_DELAY and not rf.recovery_needed(raw)


def failed_end(raw):
    """この操作のあとエピソードが失敗で終わる行か（v12。環境が episode_result に "失敗: <理由>" を書く）。"""
    return bool(rf.failure_reason(raw))


# =============================================================================
# 【2026-10-22（v11）利用者の判断】先行の突発的な停車延長（指令なし）での走り方・指令で長く止まる先行の運転再開まで待つ
# =============================================================================
def forward_overstaying(raw):
    """先行が自列車の次駅で標準停車（30秒）を過ぎても止まっているか（突発的な停車延長。指令で長く止まる場合も含む）。"""
    return (_s(raw, "forward_departed_next") == "未発車"
            and _f(raw, "forward_dwell_elapsed") >= rf.fwd_base_dwell(raw))     # 東西線はダイヤ待ちを含む


def crawl_top_speed(raw):
    """這って近づくとき、力行から惰行に移る目安の速度[km/h]（勾配を考える）。

    そこから惰行して CFG.CRAWL_RESTART_KMH に落ちるまで、およそ CFG.CRAWL_COAST_LEG_S 秒かかる速度（上り勾配ほど高い）を
    CFG.CRAWL_TOP_MIN_KMH〜CFG.CRAWL_TOP_MAX_KMH に収め、停止限界の制動パターン（CBTC の信号の速度）より
    CFG.CRAWL_SIGNAL_MARGIN_KMH 以上低くする。惰行の減速度は今の位置・速度の値（coast_accel。上り勾配で負）。
    """
    decel = max(0.0, -_f(raw, "coast_accel"))
    v = CFG.CRAWL_RESTART_KMH + decel * CFG.CRAWL_COAST_LEG_S
    v = min(max(v, CFG.CRAWL_TOP_MIN_KMH), CFG.CRAWL_TOP_MAX_KMH)
    sig = _f(raw, "signal_speed")
    if sig > 0.0:
        v = min(v, max(sig - CFG.CRAWL_SIGNAL_MARGIN_KMH, CFG.CRAWL_RESTART_KMH + 5.0))
    return round(v, 1)


def overstay_crawl_case(raw):
    """先行が次駅で標準停車を過ぎても止まっているときの走行の局面と3ノッチの値（当たらなければ None）。

    【2026-10-22（v11）利用者の判断】加速をやめて惰行する（惰行0.9・力行0.1・制動0.3）。惰行で駅間に止まるのは好ましくないので、
    速度が5km/h以下に落ちたら目安の速度（crawl_top_speed）まで力行してから惰行に戻り、這って駅に近づく。値は確定
    （ノコギリ運転の上限・継続の加点は当てない）。次の局面は今の規則のまま: 即0.0・信号の超過・停止限界の手前で止まって待つ（先行待ち0.5）・
    信号の制動パターンに沿う制動（速度が信号の速度−2km/h 超）・停止限界か駅に止まるための制動（実効停止余裕15m以下＝減速フェーズの表）。
    状態は1歩進めたあとに記録するので、切り替えた直後の行は1歩前の速度の見積もり（pre_step_speed）で判定する（v9 と同じ）。
    プロンプトの「先行が予告なく停車を延ばしているとき」と、算出済みの規則の欄と1対1。
    """
    if _f(raw, "is_dwelling") >= 0.5 or not forward_overstaying(raw):
        return None
    if _s(raw, "phase").startswith("駅停車完了") or waiting_at_limit(raw):
        return None
    # 【2026-10-26 v13・A案（利用者の判断）】駅間停車防止モードが成立しているとき（先行クリア残時間の見込みでは定時どおり走ると先行の
    # 発車前に追いつく・先行に迫って信号が下がっている・指令で長く止まる）だけ這う。成立していなければ（先行はまもなく発車する見込みで、
    # 自列車はまだ遠い）運転モードの規則で評価する。以前は距離・速さ・先行があとどれくらい止まりそうかによらず当てており、駅まで1km 近く
    # 離れていても加速をやめていた（設計メモ §10.56）
    if "anti_mid_stop" not in [m[0] for m in rf.active_modes(raw)]:
        return None
    return _crawl_phase(raw)


def _crawl_phase(raw):
    """先行が次駅で停車を延ばしているときの這う局面と3ノッチの値（overstay_crawl_case の後半。駅間停車防止が成立しているかは見ない）。
    【2026-10-29 v15】間隔調整で前が詰まっているとき（spacing_front_case）にも同じ走り方を使うので分けた（値・判定は変えていない）。"""
    speed, signal = _f(raw, "current_speed"), _f(raw, "signal_speed")
    if signal > 0.0 and speed > signal - 2.0:
        return None
    if _f(raw, "delta_stop_eff", 1e9) <= 15.0:
        return None
    top = crawl_top_speed(raw)
    low = CFG.CRAWL_RESTART_KMH
    notch = _s(raw, "current_notch")[:2]
    just = _f(raw, "holding_time") <= 1.0 + 1e-6
    pre = pre_step_speed(raw) if just else speed
    if speed <= low or (just and notch == "力行" and pre <= low + 0.5):
        return (f"先行の停車延長中・{low:g}km/h以下（このままでは駅間で止まる。目安の{top:g}km/hまで力行）",
                {"力行": 0.9, "惰行": 0.2, "制動": 0.05})
    if just and notch == "惰行" and pre >= top - 0.5:
        return (f"先行の停車延長中・目安の{top:g}km/hまで加速して惰行に移った直後",
                {"力行": 0.1, "惰行": 0.9, "制動": 0.3})
    # 目安の速度に届いた最後の力行の歩は、記録上は目安以上になる。1歩前の速度が目安より下なら、まだ力行している途中として扱う
    # （でないと正しく目安まで加速した歩が「加速をやめて惰行」の力行0.1になり、目安の手前で惰行に移る方が得になる）
    if recovery_leg(raw) == "力行" and (speed < top or (notch == "力行" and pre_step_speed(raw) < top)):
        # 【2026-12-14 t31（東西線だけ）・利用者の判断】力行を続けてよいのは、5km/h 以下から力行し直した（駅を発車した）這うための力行だけ。
        # 先行の延びを観測した時点で加速していた列車は、その時点で力行をやめて惰行する（文面「その時点で力行をやめて惰行する」と値をそろえる）
        if rf.t31_observed_coast() and not rf.crawl_leg_from_low(raw):
            return ("先行の停車延長中・延びを観測した時点で加速していた（目安の速度より遅くても力行をやめて惰行）",
                    {"力行": 0.1, "惰行": 0.9, "制動": 0.3})
        what = (f"{low:g}km/h 以下から（または駅を発車して）" if rf.t31_observed_coast() else "")
        return (f"先行の停車延長中・{what}目安の{top:g}km/hまで力行している途中",
                {"力行": 0.9, "惰行": 0.5, "制動": 0.1})
    return ("先行の停車延長中・加速をやめて惰行", {"力行": 0.1, "惰行": 0.9, "制動": 0.3})


def power_room(raw, max_s=180):
    """今から力行したとき、駅に止まるための制動を始めるまでの時間[秒]と距離[m]の目安（v11）。

    力行し続けて（制限速度−1km/h に届いたら惰行）、駅の制動パターン（brake_curve_ymulti の逆積分）に当たるまでを1秒刻みで進める。
    先行が次駅を発車したあとの「加速してよいか（すぐ制動しないか）」の判断材料としてプロンプトに示す。
    """
    import required_speed_ymulti as rsm
    x0 = x = _f(raw, "position")
    v = _f(raw, "current_speed")
    stop = x + _f(raw, "dist_to_next_station") / 1000.0
    limit = _f(raw, "speed_limit", 70.0) or 70.0
    t = 0
    while t < max_s and x < stop:
        if rsm.station_stop_distance_m(v, stop) >= (stop - x) * 1000.0:
            break
        a = rsm.power_accel(x, v) if v < limit - 1.0 else rsm.coast_accel(x, v)
        v2 = max(0.0, v + a)
        x += (v + v2) / 2.0 / 3600.0
        v = v2
        t += 1
    return t, (x - x0) * 1000.0


def after_overstay_departure(raw):
    """先行が停車を延ばしたあと次駅を発車した直後で、自列車が先行に抑えられて遅いまま駅まで100m超を走っているか（v11・v13 で範囲を広げた）。

    「直後」は先行が次駅から500m以内にいることで見る。止まっている・5km/h未満から動き出す行は「信号開通後の再加速」（確定値）なので含めない。
    v11 は這う速度（目安の速度＋5km/h以下）の行だけで、加速するか惰行のまま進むかを LLM が判断した（確定値なし）。
    【2026-10-26（v13）利用者の判断】加速して駅に向かってよい（目安の速度 40〜50km/h まで。値は確定。after_overstay_reaccel_case）。
    加速の途中も同じ規則で見るため、這う速度より速くても次のどちらかなら含める: v_std より CFG.REACCEL_SLOW_GAP_KMH 以上遅い／
    この歩の前まで続いていた力行を這う速度から始めた（_power_leg_from_crawl。この歩で選んだノッチによらない）。
    目安の速度の上限＋5km/h を超えたら含めない。
    """
    if _f(raw, "is_dwelling") >= 0.5 or _s(raw, "forward_departed_next") != "発車済み":
        return False
    phase = _s(raw, "phase")
    if not (phase.startswith("巡航") or phase.startswith("次駅への減速")):
        return False
    dist = _f(raw, "dist_to_next_station")
    if dist <= 100.0 or restart_after_clear(raw):
        return False
    f_exist, f_dist, _fv = rf.extract_forward_info(_s(raw, "forward_info"))
    if f_exist < 0.5 or f_dist - dist > 500.0:
        return False
    speed = _f(raw, "current_speed")
    crawl = crawl_top_speed(raw) + 5.0
    if speed <= crawl:
        return True
    if speed > CFG.REACCEL_TOP_KMH + 5.0:
        return False
    if _f(raw, "v_std") - speed >= CFG.REACCEL_SLOW_GAP_KMH:
        return True
    return _power_leg_from_crawl(raw, crawl)


def _power_leg_from_crawl(raw, crawl):
    """この歩の前まで続いていた脚が力行で、その力行を這う速度（crawl km/h）以下から始めたか（2026-10-26 v13）。

    **この歩で選んだノッチによらない**（同じ判断の状態で、力行を選んだ行だけ規則の範囲に入り、惰行・制動を選んだ行は範囲の外、とならないように）。
    今のノッチを続けていれば今の力行の継続時間、切り替えた直後なら直前の力行の継続時間（prev_notch_duration）と1歩前の速度から、始めた速度を
    見積もる（力行の加速度は速いほど小さいので、今の速度での加速度を使うと始めた速度を高めに見積もる＝含めすぎない側）。
    """
    notch, prev = _s(raw, "current_notch")[:2], _s(raw, "prev_notch")[:2]
    acc = max(_f(raw, "power_accel"), 0.0)
    if _f(raw, "holding_time") > 1.0 + 1e-6:
        if notch != "力行":
            return False
        start = _f(raw, "current_speed") - acc * _f(raw, "holding_time")
    else:
        if prev != "力行":
            return False
        start = pre_step_speed(raw) - acc * _f(raw, "prev_notch_duration")
    return start <= crawl


def reaccel_room_speed(raw, dt=0.2):
    """今から力行してその速度に達し、CFG.REACCEL_COAST_S 秒惰行しても駅の制動パターンに当たらない最も高い速度[km/h]（v13）。

    0.25km/h 刻みの二分探索（届くかどうかは速度について単調）。今の速度でも当たるなら今の速度を返す。上限は CFG.REACCEL_TOP_KMH。
    """
    import required_speed_ymulti as rsm
    x0 = _f(raw, "position")
    v0 = _f(raw, "current_speed")
    stop = x0 + _f(raw, "dist_to_next_station") / 1000.0

    def fits(vt):
        x, v = x0, v0
        for _ in range(2000):                      # 力行して vt まで
            if v >= vt:
                break
            v2 = min(vt, v + rsm.power_accel(x, v) * dt)
            x += (v + v2) / 2.0 / 3600.0 * dt
            v = v2
            if rsm.station_stop_distance_m(v, stop) >= (stop - x) * 1000.0:
                return False
        t = 0.0
        while t < CFG.REACCEL_COAST_S - 1e-9:      # 惰行して CFG.REACCEL_COAST_S 秒
            v2 = max(0.0, v + rsm.coast_accel(x, v) * dt)
            x += (v + v2) / 2.0 / 3600.0 * dt
            v = v2
            t += dt
            if rsm.station_stop_distance_m(v, stop) >= (stop - x) * 1000.0:
                return False
        return True

    lo, hi = v0, CFG.REACCEL_TOP_KMH
    if hi <= lo:
        return lo
    if fits(hi):
        return hi
    if not fits(lo):
        return lo
    while hi - lo > 0.25:
        mid = (lo + hi) / 2.0
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def reaccel_band(raw):
    """先行が停車を延ばしたあと発車した直後に加速する目安の速度の（下限, 上限）[km/h]（v13・利用者の判断で 40〜50km/h 程度）。

    上限 = min(CFG.REACCEL_TOP_KMH, reaccel_room_speed〔力行してから5秒惰行しても駅の制動パターンに当たらない速度〕,
    信号の速度 − CFG.CRAWL_SIGNAL_MARGIN_KMH)。下限 = min(CFG.REACCEL_LOW_KMH, 上限 − CFG.REACCEL_BAND_KMH)。
    駅が遠ければ 40〜50km/h、近ければ（加速するとすぐ制動することになるので）低くなる。
    """
    top = min(CFG.REACCEL_TOP_KMH, reaccel_room_speed(raw))
    sig = _f(raw, "signal_speed")
    if sig > 0.0:
        top = min(top, sig - CFG.CRAWL_SIGNAL_MARGIN_KMH)
    top = round(max(top, 0.0), 1)
    low = round(min(CFG.REACCEL_LOW_KMH, top - CFG.REACCEL_BAND_KMH), 1)
    return low, top


def coast_in_case(raw):
    """【2026-11-14 v22・利用者の判断（A）】先行が次駅を発車した直後の再加速（v13 の範囲）で、判断の時点（1歩前）に駅まで CFG.APPROACH_M 以内・
    CFG.APPROACH_LOW_KMH 以上出ていて、惰行で駅に届くなら、加速せず惰行で駅に入る（力行 CFG.REACCEL_COAST_IN_POWER・惰行0.9・制動0.1。当たらなければ None）。
    「先行が出発した時点で、駅までの残り距離によっては惰行のまま駅に入る」。目安の速度の上限以上（加速しすぎ）は v13 のまま。"""
    import required_speed_ymulti as rsm
    speed = _f(raw, "current_speed")
    pre = pre_step_speed(raw)
    dist = _f(raw, "dist_to_next_station")
    dist_pre = dist + (pre + speed) / 2.0 / 3.6
    if dist_pre > CFG.APPROACH_M or pre < CFG.APPROACH_LOW_KMH:
        return None
    # 30km/h 未満から再加速している途中（この歩の前まで続いていた力行を APPROACH_LOW_KMH 未満から始めた）なら当てない。v13 の目安まで加速しきってから
    # 惰行で入る（当てると 30km/h をまたぐたびに「惰行で入る」と「目安より遅いので力行」が入れ替わり、1秒力行・2秒惰行の往復が規則どおりになった）
    if _power_leg_from_crawl(raw, CFG.APPROACH_LOW_KMH):
        return None
    pos = _f(raw, "position")
    stop = pos + dist / 1000.0
    ok, _v = rsm.coast_probe(pos - (dist_pre - dist) / 1000.0, pre, stop)
    if not ok:
        return None
    return (f"先行は次駅を発車済み・駅まで {dist_pre:.0f}m で {pre:.0f}km/h 出ていて、惰行で駅に届く（加速せず惰行で駅に入る）",
            {"力行": CFG.REACCEL_COAST_IN_POWER, "惰行": 0.9, "制動": 0.1})


def after_overstay_reaccel_case(raw):
    """先行が停車を延ばしたあと発車した直後の走行の局面と3ノッチの値（当たらなければ None。2026-10-26 v13・利用者の判断）。

    「先行が出発したら加速しても構わないが、加速しすぎるとすぐ減速に移らないといけないので、加速する速度は40〜50km/h程度」。
    目安の速度（reaccel_band の下限〜上限）より遅ければ力行0.9、範囲の中は今の脚を続ける方を高く（加速している途中: 力行0.9・惰行0.85、
    惰行している途中: 惰行0.9・力行0.4）、上限以上は惰行0.9（加速しすぎ）。値は確定で、間隔調整の前詰まり・減速しすぎ・運転モードの表・
    ノコギリ運転の上限・継続の加点は当てない。次の局面は従来どおり: 即0.0・信号の超過・信号の制動パターンに沿う制動（速度が信号の速度−2km/h 超）・
    駅に止まるための制動（実効停止余裕15m以下＝減速フェーズの表）。状態は1歩進めたあとに記録するので、切り替えた直後の行は1歩前の速度
    （pre_step_speed）で判定する（v9・v11 と同じ。上限に届いた最後の力行の歩を「加速しすぎ」にしない）。
    プロンプトの「先行が停車を延ばしたあと発車した直後」と、算出済みの規則の欄と1対1。
    """
    if not after_overstay_departure(raw):
        return None
    if _f(raw, "delta_stop_eff", 1e9) <= 15.0:
        return None
    speed, signal = _f(raw, "current_speed"), _f(raw, "signal_speed")
    if signal > 0.0 and speed > signal - 2.0:
        return None
    # 【2026-10-30（v16）利用者の判断】後続がいて乖離が負なら、後続を考えた規則（前詰まりの目安・駅接近の目安）を優先する
    if departed_backward_override(raw):
        return None
    # 【2026-11-05（v20）利用者の判断（案C）】後続がいて、到着間隔がそろう着時刻より早く着きそうなら、加速しない（案C を先に当てる）
    if balance_case(raw) is not None:
        return None
    low, top = reaccel_band(raw)
    notch = _s(raw, "current_notch")[:2]
    just = _f(raw, "holding_time") <= 1.0 + 1e-6
    pre = pre_step_speed(raw) if just else speed
    rng = f"{low:g}〜{top:g}km/h"
    if speed >= top and not (notch == "力行" and pre < top):
        return (f"目安の速度（{rng}）の上限以上（加速しすぎ。すぐ制動することになるので惰行で駅へ）",
                {"力行": 0.1, "惰行": 0.9, "制動": 0.3})
    # 【2026-11-14 v22・利用者の判断（A）】駅まで CFG.APPROACH_M 以内で CFG.APPROACH_LOW_KMH 以上出ていて、惰行で駅に届くなら、加速せず惰行で駅に入る
    # （判断の時点〔1歩前〕の速度・位置で判定する。記録の値だと、30km/h をまたいで加速した力行の歩だけが当たって減点される）
    ci = coast_in_case(raw)
    if ci is not None:
        return ci
    if speed < low and not (notch == "惰行" and just and pre >= low):
        return (f"目安の速度（{rng}）より遅い（這うのをやめて加速する）",
                {"力行": 0.9, "惰行": 0.2, "制動": 0.05})
    leg = recovery_leg(raw)
    if notch == "力行" and just and pre < low:
        leg = "力行"                       # 下限より下から加速を始めた直後（記録上は範囲に入っている）
    if leg == "力行" or (notch == "力行" and pre < top and speed >= top):
        return (f"目安の速度（{rng}）の範囲で加速している途中（上限まで加速しても、惰行に移ってもよい）",
                {"力行": 0.9, "惰行": 0.85, "制動": 0.1})
    return (f"目安の速度（{rng}）の範囲で惰行している途中（そのまま惰行で駅へ）",
            {"力行": 0.4, "惰行": 0.9, "制動": 0.1})


# =============================================================================
# 【2026-10-29（v15）利用者の判断】間隔調整で前が詰まっているときの、駅を出たあとの加速の目安
# =============================================================================
def spacing_front_band(raw):
    """前が詰まっているときに加速する目安の速度の（下限, 上限）[km/h]（v15・利用者の判断で 40km/h 程度）。

    上限 = min(CFG.SPACING_FRONT_TOP_KMH, 力行してその速度に達し CFG.REACCEL_COAST_S 秒惰行しても駅の制動パターンに当たらない速度,
    信号の速度 − CFG.CRAWL_SIGNAL_MARGIN_KMH)。下限 = min(CFG.SPACING_FRONT_LOW_KMH, 上限 − CFG.SPACING_FRONT_BAND_KMH)。
    制動パターンの見積もり（reaccel_room_speed）は駅まで600m 未満のときだけ行う（それより遠ければ 40km/h で当たらない。毎歩の計算を軽くする）。
    """
    top = CFG.SPACING_FRONT_TOP_KMH
    if _f(raw, "dist_to_next_station") < 600.0:
        top = min(top, reaccel_room_speed(raw))
    sig = _f(raw, "signal_speed")
    if sig > 0.0:
        top = min(top, sig - CFG.CRAWL_SIGNAL_MARGIN_KMH)
    top = round(max(top, 0.0), 1)
    low = round(min(CFG.SPACING_FRONT_LOW_KMH, top - CFG.SPACING_FRONT_BAND_KMH), 1)
    return low, top


def spacing_front_case(raw, mode=None):
    """間隔調整で前が詰まっている（乖離が負）とき、駅を出たあとの走行の局面と3ノッチの目安の値（当たらなければ None。2026-10-29 v15）。

    利用者の判断: 先行が次駅に着いて所定の停車時間を過ぎても止まっていれば、その時点で惰行する（5km/h 以下に落ちたら這う速度まで力行。
    先行の停車延長〔_crawl_phase〕と同じ走り方）。まだ次駅に着いていない（着いて所定の停車時間内・次駅を発車済みも同じ）なら、駅間に停車しない
    程度の速度（目安 40km/h 程度）まで加速して惰行し、下限（30km/h 程度）まで落ちたら、止まる前に目安まで力行し直す（v26: 惰行で駅に届くかによらない。
    惰行を高く付けてよいのは、後続との間隔のため〔balance_case・評価の順で先〕か、駅の制動パターンにすぐ当たる〔力行の余地 CFG.SPACING_FRONT_ROOM_S 秒未満〕とき）。
    **値は目安**で、プロンプトでは先行・後続の状況（乖離の大きさ・後続の遅れ・先行がいつ発車しそうか）に応じて LLM が調整してよいとする
    （確定値ではない）。v14 までは、前詰まりの惰行0.9・力行0.2（惰行で駅に届かなければ力行0.85）で、LLM は駅を出た直後の力行も
    「前詰まりなのに加速」と平均0.25 で付けていた（ルール報酬は0.90。健全性チェックの不合格⑤⑥の原因）。
    範囲: 走行中・間隔調整モード・乖離が負・駅出発直後か巡航（駅手前400m からは減速フェーズの規則）・実効停止余裕15m 超・信号の速度−2km/h 以下。
    状態は1歩進めたあとに記録するので、切り替えた直後の行は1歩前の速度（pre_step_speed）で判定する（v9・v11・v13 と同じ）。
    """
    if _f(raw, "is_dwelling") >= 0.5:
        return None
    mode = _mode_of(raw, mode)
    if _effective_mode(raw, mode) != "spacing" or _f(raw, "headway_deviation") >= 0.0:
        return None
    # 【2026-10-30（v16）】先行の発車後の駅接近の目安（乖離 −45〜0秒）が当たる局面は、そちらで評価する（モードは間隔調整になる）
    if approach_case(raw) is not None:
        return None
    phase = _s(raw, "phase")
    if not (phase.startswith("駅出発直後") or phase.startswith("巡航")):
        return None
    if _f(raw, "delta_stop_eff", 1e9) <= 15.0:
        return None
    speed, signal = _f(raw, "current_speed"), _f(raw, "signal_speed")
    if signal > 0.0 and speed > signal - 2.0:
        return None
    if waiting_at_limit(raw):
        return None
    if forward_overstaying(raw):
        c = _crawl_phase(raw)
        if c is None:
            return None
        return ("前詰まり・先行が所定の停車時間を過ぎても止まっている（その時点で惰行）・" + c[0].replace("先行の停車延長中・", ""), c[1])
    low, top = spacing_front_band(raw)
    notch = _s(raw, "current_notch")[:2]
    just = _f(raw, "holding_time") <= 1.0 + 1e-6
    pre = pre_step_speed(raw) if just else speed
    rng = f"{low:g}〜{top:g}km/h"
    if speed >= top and not (notch == "力行" and pre < top):
        return (f"前詰まり・目安の速度（{rng}）の上限以上（加速しすぎ。惰行で間隔を調整する）",
                {"力行": 0.1, "惰行": 0.9, "制動": 0.3})
    if speed < low and not (notch == "惰行" and just and pre >= low):
        # 【2026-11-21 v26・利用者の判断】目安より遅いときに惰行を高く付けてよいのは、後続との間隔のため（後続がいるときの着時刻・balance_case。
        # 評価の順で先に当たる）か、駅の制動パターンにすぐ当たる（力行の余地 CFG.SPACING_FRONT_ROOM_S 秒未満）ときだけ。
        # v25 までの「惰行で駅まで届くなら惰行0.9」は理由にしない（長い下りでは遅いまま惰行で届き、駅間を低速で走る這う走りが得になった）
        room, _d = power_room(raw, max_s=CFG.SPACING_FRONT_ROOM_S)
        if room < CFG.SPACING_FRONT_ROOM_S and _f(raw, "coast_reachable") >= 0.5:
            return (f"前詰まり・目安の速度（{rng}）より遅いが、駅が近く、力行してもすぐ駅の制動パターンに当たる"
                    f"（力行の余地 {room:.0f}秒・惰行で駅に入る）", {"力行": 0.4, "惰行": 0.9, "制動": 0.1})
        return (f"前詰まり・目安の速度（{rng}）より遅い（このままでは駅間で止まるか、駅間を低速で走る。目安の速度まで加速する）",
                {"力行": 0.9, "惰行": 0.2, "制動": 0.05})
    leg = recovery_leg(raw)
    if notch == "力行" and just and pre < low:
        leg = "力行"                       # 下限より下から加速を始めた直後（記録上は範囲に入っている）
    if leg == "力行" or (notch == "力行" and pre < top and speed >= top):
        return (f"前詰まり・目安の速度（{rng}）の範囲で加速している途中（上限まで加速しても、惰行に移ってもよい）",
                {"力行": 0.9, "惰行": 0.85, "制動": 0.1})
    return (f"前詰まり・目安の速度（{rng}）の範囲で惰行している途中（惰行で間隔を調整する）",
            {"力行": 0.4, "惰行": 0.9, "制動": 0.1})


# =============================================================================
# 【2026-10-30（v16）利用者の判断】駅間停車の見込み（stop_forecast_ymulti）の規則と、先行の発車後の駅接近の目安（設計メモ §10.68〜§10.72）
# =============================================================================
def fc_state(raw):
    """(先行が次駅を塞いでいるか, 延びたら標準運転で駅間に止められるか信号に抑えられるか, 信号に抑えられない速度の上限)。
    【2026-11-01 v17】v16 は「止められるか・止められない速度の上限」だった（stop_forecast_ymulti.risk）。見込みが無い行（停車中・先行なし）は None。
    v15 までの行は先に v16 の形に直す（fc_* の列を計算し、signal_free_speed を見込みの上限に置き換える）。"""
    import stop_forecast_ymulti as SF          # 見込みのモジュールはこのモジュールを読まないが、読み込みを軽くするため使うときに読む
    SF.upgrade_row_v16(raw)
    return SF.fc_state(raw)


def band_case(raw, low, top, what, coast_ok=True):
    """帯（上端まで力行・下端まで惰行で落ちたら力行し直す）の局面と3ノッチの値（v16。v15 の前詰まりの目安と同じ形）。

    状態は1歩進めたあとに記録するので、切り替えた直後の行は1歩前の速度（pre_step_speed）で判定する（v9・v11・v13 と同じ）。
    coast_ok=False は「上端（信号に抑えられない速度の上限）を超えていて、惰行だけでは上限まで落とせず、止められるか信号に抑えられる」（制動で落とす）。
    """
    speed = _f(raw, "current_speed")
    notch = _s(raw, "current_notch")[:2]
    just = _f(raw, "holding_time") <= 1.0 + 1e-6
    pre = pre_step_speed(raw) if just else speed
    rng = f"{low:.0f}〜{top:.0f}km/h"
    # 【2026-12-15 t32（東西線だけ）】急な下りでは、帯は惰行（上がる）と制動（落ちる）で回す。上端を超えて制動を始めたら下端まで制動を続け、
    # 帯の中・下端より遅いときは惰行で上がる（力行しない）。急な下りの判定はすべて判断した時点の速度（t32_pre_speed）で行う（3ノッチの行で同じ値に
    # なる。1歩進めたあとの速度で判定すると、惰行の行は「上端+1km/h 超え（制動で落とす）」・制動の行は「帯の中（惰行）」と食い違い、どのノッチも低くなった）
    t32 = t32_steep_down_case(raw, low, top, what, rng, coast_ok)
    if t32 is not None:
        return t32
    if not coast_ok and speed > top + 1.0:
        return (f"{what}（{rng}）の上端を超え、惰行だけでは上限まで落とせず、止められるか信号に抑えられる（制動で落とす）",
                {"力行": 0.0, "惰行": 0.3, "制動": 0.9})
    if speed >= top and not (notch == "力行" and pre < top):
        return f"{what}（{rng}）の上端以上（惰行で落とす）", {"力行": 0.1, "惰行": 0.9, "制動": 0.3}
    if speed < low and not (notch == "惰行" and just and pre >= low):
        return f"{what}（{rng}）の下端より遅い（上端まで力行する）", {"力行": 0.9, "惰行": 0.2, "制動": 0.05}
    leg = recovery_leg(raw)
    if notch == "力行" and just and pre < low:
        leg = "力行"
    if leg == "力行" or (notch == "力行" and pre < top and speed >= top):
        return (f"{what}（{rng}）の中で加速している途中（上端まで加速しても、惰行に移ってもよい）",
                {"力行": 0.9, "惰行": 0.85, "制動": 0.1})
    return f"{what}（{rng}）の中で惰行している途中（下端まで惰行を続ける）", {"力行": 0.4, "惰行": 0.9, "制動": 0.1}


def t32_pre_speed(raw):
    """【t32】判断した時点（1歩前）の速度の見積もり[km/h]。pre_step_speed と違い、制動は その位置の惰行の加速度 − 常用制動 で戻す
    （急な下りでは制動で 2.5km/h/s より小さく落ちる。−35‰ で約1.4km/h/s）。3ノッチの行で同じ判断の時点の速度になる。"""
    notch = _s(raw, "current_notch")[:2]
    ca = _f(raw, "coast_accel")
    acc = _f(raw, "power_accel") if notch == "力行" else (ca if notch == "惰行" else ca - CFG.T32_BRAKE_DECEL)
    return _f(raw, "current_speed") - acc


def t32_steep_down_case(raw, low, top, what, rng, coast_ok=True):
    """【2026-12-15 t32（東西線だけ）・利用者の依頼】急な下りの帯の局面と3ノッチの値（当たらなければ None）。
    ①上端を超えて制動を始めたら（制動している途中・切り替えた直後なら1歩前が制動）、判断した時点の速度が下端より上のあいだ制動を続ける
    （制動0.9・惰行0.4・力行0.0。t31 までは上端を下回るとすぐ惰行に戻り、1〜2秒の制動と4秒の惰行を繰り返していた）
    ②帯の中・下端より遅いときは惰行で上がる（惰行0.9・力行0.4・制動0.1。急な下りでは惰行で加速するので力行しない）。
    上端以上（惰行0.9・制動0.3。惰行だけでは上限まで落とせず抑えられるなら上端+1km/h 超えで制動0.9）。判定はすべて判断した時点の速度。
    CFG.T32_STEEP_BAND（東西線）でなければ常に None。"""
    import stop_forecast_ymulti as SF
    if not SF.t32_steep_down_here(raw):
        return None
    dec = t32_pre_speed(raw)
    leg = recovery_leg(raw)
    if not coast_ok and dec > top + 1.0:
        return (f"{what}（{rng}）の上端を超え、惰行だけでは上限まで落とせず、止められるか信号に抑えられる（急な下り。制動で下端まで落とす）",
                {"力行": 0.0, "惰行": 0.3, "制動": 0.9})
    if getattr(CFG, "T32_BRAKE_LEG", True) and leg == "ブレ" and dec > low + 1e-9:
        return (f"{what}（{rng}）の上端を超えて制動している途中（急な下り。下端まで制動を続けてから惰行に移る）",
                {"力行": 0.0, "惰行": 0.4, "制動": 0.9})
    if dec >= top:
        return (f"{what}（{rng}）の上端以上（急な下り。惰行で抑えられない見込みになったら制動する）",
                {"力行": 0.1, "惰行": 0.9, "制動": 0.3})
    if dec < low:
        return (f"{what}（{rng}）の下端より遅いが、急な下りなので惰行で上がる（力行しない）",
                {"力行": 0.4, "惰行": 0.9, "制動": 0.05})
    return (f"{what}（{rng}）の中（急な下り。惰行で上端まで上がる）", {"力行": 0.4, "惰行": 0.9, "制動": 0.1})


def t32_anti_down_case(raw, mode=None):
    """【2026-12-15 t32（東西線だけ）】駅間停車防止モードの表（帯で走っていないとき）で、急な下りを信号に抑えられない速度の上限より遅く走る局面と
    3ノッチの値（当たらなければ None）。惰行でも速度が上がるので力行しない（惰行0.85・力行0.3・制動0.3）。t31 までは上限より10km/h 以上遅いと
    「遅すぎ」で力行0.5・惰行0.3 になり、−35‰ でも力行して上限を超え、信号に従って制動していた（先行が次駅を発車して帯が終わった直後）。
    評価の順で先に当たる局面（信号に従う・帯・這う・後続との着時刻・停車延長後の再加速・駅接近・ちんたら運転・次駅への減速）には当てない。
    判定は判断した時点の速度（t32_pre_speed）。"""
    import stop_forecast_ymulti as SF
    if not getattr(CFG, "T32_STEEP_BAND", False) or _f(raw, "is_dwelling") >= 0.5:
        return None
    if not SF.t32_steep_down_here(raw):
        return None
    if _s(raw, "phase").startswith(("次駅への減速", "駅停車完了")):
        return None
    m = _mode_of(raw, mode)
    if _effective_mode(raw, m) != "anti_mid_stop":
        return None
    if (_s(raw, "dispatch_type") or "none") != "none" and _f(raw, "dispatch_station_ahead", -1.0) >= 2.0:
        return None
    sfs = _f(raw, "signal_free_speed", None)
    if sfs is None:
        return None
    dec = t32_pre_speed(raw)
    if dec > sfs or _f(raw, "current_speed") < 5.0:
        return None
    if _f(raw, "coast_reachable", 1.0) < 0.5 and _f(raw, "dist_to_next_station") > 400.0:
        return None
    if (signal_follow_case(raw) is not None or forecast_case(raw) is not None or overstay_crawl_case(raw) is not None
            or balance_case(raw, m) is not None or after_overstay_reaccel_case(raw) is not None or approach_case(raw) is not None):
        return None
    return (f"駅間停車防止・急な下りで、信号に抑えられない速度の上限（{sfs:.1f}km/h）より遅い（惰行でも速度が上がるので力行しない）",
            {"力行": 0.3, "惰行": 0.85, "制動": 0.3})


def band_state(raw):
    """団子運転の帯 (帯か, 下端, 上端, 今の見込みで抑えられるか)（2026-11-02 v17・利用者の判断〔案1〕）。

    いったん帯に入ったら、先行が自列車の次駅を発車するまでは、見込みが「抑えられない」に戻っても帯を続ける（上端は1秒に
    CFG.FC_BAND_RELAX_KMH ずつ緩める）。帯は1歩前の帯で決まるので、環境が書いた fc_band_* の列を読む
    （stop_forecast_ymulti.band_next・band_from_raw）。列が無い行（v17 より前の学習データ・評価用CSV）はその行の見込みだけで決める。"""
    import stop_forecast_ymulti as SF
    SF.upgrade_row_v16(raw)
    return SF.band_from_raw(raw)


def sudden_delay_observed(raw):
    """先行の突発的な遅延を観測したか（2026-11-02 v17・利用者の判断）。先行が自列車の次駅に止まり、標準停車30秒を過ぎても発車していない
    （forward_overstaying と同じ判定）。指令で次駅に長く止まると分かっている先行は「突発的」ではないので含めない（駅間停車の見込み・
    指令の規則で評価する）。"""
    if not forward_overstaying(raw):
        return False
    # 【2026-11-15 v23】「待つ」と判断する指令（長くかかる）だけ除く。出発してよい指令（運転調整など）で先行がまだ止まっていれば、突発的な遅延と同じ
    return dispatch_judgment(raw) != "待つ"


def observed_delay_case(raw):
    """団子運転の帯の中で、先行の突発的な遅延を観測したときの局面と3ノッチの値（当たらなければ None。2026-11-02 v17・利用者の判断）。

    「先行の突発的遅延を観測したら、その段階で惰行することを評価して、CBTC の信号現示で停車するようにしましょう」。帯の中で先行が次駅の
    標準停車を過ぎても止まっていたら、その時点で力行をやめて惰行し、追いついたら CBTC の信号に従って停止限界で止まる（駅間で止まってよい）。
    惰行で CFG.CRAWL_RESTART_KMH 以下まで落ちたら、這って近づく目安の速度まで力行してから惰行に戻る（v11 の「先行が予告なく停車を延ばして
    いるとき」と同じ走り方・値〔_crawl_phase〕）。値は確定で、帯の規則（下端で力行し直す・上限を超えたら制動）より優先し、
    ノコギリ運転の上限・継続の加点は当てない（先行の遅延に反応して力行をやめるのは合理的理由）。次の局面は従来どおり:
    即0.0・信号の超過・信号の制動パターンに沿う制動・止まるための制動（実効停止余裕15m以下）・停止限界の手前で止まって待つ（0.5）。"""
    if _confirmed_rule_excluded(raw):
        return None
    on = band_state(raw)[0]
    if not on or not sudden_delay_observed(raw):
        return None
    # 【2026-11-16 v24・利用者の判断】「出発してよい」と判断した指令（運転調整など）の先行が当該駅で止まっているときは、延びを観測しても、
    # 見込みが「抑えられる」（追いつく）に変わるまでは帯を続ける（延びが短ければ追いつかないので、遠くから惰行して速度を落としすぎない。
    # 規則の1歩貪欲で、観測したらすぐ惰行する形は白兎→蚕桑の上り勾配で 9km/h まで落ち、先行が90秒で出たときに遅れが +38秒になった）
    if dispatch_judgment(raw) == "出発してよい" and not band_state(raw)[3]:
        return None
    if t31_power_ok(raw):
        return None
    c = _crawl_phase(raw)
    if c is None:
        return None
    over = max(_f(raw, "forward_dwell_elapsed") - rf.fwd_base_dwell(raw), 0.0)
    return (f"団子運転の帯の中で先行の突発的な遅延を観測（先行は次駅で標準停車を{over:.0f}秒超えて止まっている）・"
            + c[0].replace("先行の停車延長中・", ""), c[1])


def t31_power_ok(raw):
    """【2026-12-14 t31（東西線だけ）・利用者の判断「先行にぶつからず、かつ駅までまだ距離がある場合は加速してもよい」】帯の中で先行の延びを
    観測していても、延びを入れた見込み（所定＋観測した延び）で先行に追いつかず（抑えられない）、次駅まで CFG.T31_FAR_M 以上あるか。
    当たれば延びを観測した規則（惰行）を使わず、帯の規則のまま走る（下端で力行し直す・上端まで加速してよい）。t31 でなければ常に False。"""
    if not rf.t31_observed_coast():
        return False
    on, _low, _top, risk = band_state(raw)
    return bool(on) and not risk and _f(raw, "dist_to_next_station") >= float(CFG.T31_FAR_M)


def observed_coast_applies(raw):
    """帯の中で先行の延びを観測して惰行する局面か（observed_delay_case の局面の判定だけ。速度による除外〔信号に沿う制動など〕は見ない）。
    【2026-11-16 v24】「出発してよい」と判断した指令の先行は、見込みで抑えられるときだけ。プロンプトの状況欄・運転モードの根拠が使う。
    【2026-12-14 t31】東西線は、延びを入れた見込みで追いつかず次駅まで遠ければ当たらない（t31_power_ok）。"""
    on, _low, _top, risk = band_state(raw)
    if not on or not sudden_delay_observed(raw):
        return False
    if t31_power_ok(raw):
        return False
    return not (dispatch_judgment(raw) == "出発してよい" and not risk)


def go_band_waiting(raw):
    """【2026-11-16 v24】「出発してよい」と判断した指令の先行が当該駅で標準停車を過ぎても止まっているが、見込みではまだ抑えられない（帯を続ける）局面か。"""
    on, _low, _top, risk = band_state(raw)
    return bool(on and sudden_delay_observed(raw) and dispatch_judgment(raw) == "出発してよい" and not risk)


def fc_band(raw):
    """団子運転の帯の（下端, 上端）[km/h]。上端＝min(FC_BAND_TOP_KMH, 信号に抑えられない速度の上限)、
    下端＝max(min(FC_BAND_LOW_KMH, 上端−FC_BAND_WIDTH_KMH), 5)。【2026-11-02 v17】帯を先行の状態で続けている間は、緩めている上端
    （band_state）。"""
    on, low, top, _risk = band_state(raw)
    if on and low is not None and top is not None:
        return low, top
    import stop_forecast_ymulti as SF
    target = SF.band_target_top(raw)            # 【v22】50km/h（先行が次駅に止まっている・停止限界まで300m 以内なら45km/h）
    st = fc_state(raw)
    cap = st[2] if st is not None and st[2] is not None else target
    top = min(target, cap)
    low = SF._band_low(top, raw)                # 【t32】急な勾配の近くでは下端を下げる（東西線だけ。ほかは今までどおり）
    return low, top


def fc_approach_case(raw, what):
    """どの速度でも抑えられる（避けられない）見込み: 惰行で速度を落としながら停止限界へ近づく。惰行では届かずに止まってしまうなら
    FC_RESCUE_KMH 程度まで力行する（v16）。"""
    speed = _f(raw, "current_speed")
    reach = _f(raw, "fc_coast_reach_limit", 1.0) >= 0.5
    brake = 0.3 if _f(raw, "delta_stop_eff", 999.0) > 60.0 else 0.85
    if not reach and speed < CFG.FC_RESCUE_KMH - 2.0:
        return (f"{what}・惰行では停止限界まで届かず止まってしまう（{CFG.FC_RESCUE_KMH:.0f}km/h 程度まで力行する）",
                {"力行": 0.9, "惰行": 0.2, "制動": 0.05})
    return f"{what}（惰行で速度を落としながら停止限界へ近づく）", {"力行": 0.1, "惰行": 0.9, "制動": brake}


def _confirmed_rule_excluded(raw):
    """値が確定の規則を当てない局面（共通）: 停車中・次駅への減速フェーズ・停車完了・先行待ち・信号開通後の再加速・
    止まるための制動（実効停止余裕15m以下）・信号の制動パターンに沿う制動（速度が信号の速度−2km/h 超）。"""
    if _f(raw, "is_dwelling") >= 0.5:
        return True
    if _s(raw, "phase").startswith(("次駅への減速", "駅停車完了")):
        return True
    if waiting_at_limit(raw) or restart_after_clear(raw):
        return True
    if _f(raw, "delta_stop_eff", 1e9) <= 15.0:
        return True
    speed, signal = _f(raw, "current_speed"), _f(raw, "signal_speed")
    return signal > 0.0 and speed > signal - 2.0


def forecast_case(raw):
    """駅間停車の見込みの規則（v16・v17・確定値）。先行が次駅を塞いでいて、停車が延びたら標準運転では駅間で止められる〔v17: か信号に抑えられる〕見込みのときの局面と3ノッチの値
    （当たらなければ None）。帯（50km/h 程度まで加速・30km/h 程度で力行し直す）の上端を信号に抑えられない速度の上限で抑え、上限を超えていて
    惰行だけでは落とせなければ制動、どの速度でも抑えられるなら惰行で停止限界へ近づく。プロンプトの「駅間停車の見込みの判定」と1対1。"""
    if _confirmed_rule_excluded(raw):
        return None
    st = fc_state(raw)
    if st is None:
        return None
    # 【2026-11-02 v17・利用者の判断〔案1〕】帯は先行の状態で続ける（先行が次駅を発車するまで。見込みで抑えられないあいだは上端を緩める）
    on, low, top, risk = band_state(raw)
    if not on:
        return None
    # 【2026-11-02 v17・利用者の判断】帯の中で先行の突発的な遅延を観測したら、その時点で惰行（CBTC の信号に従って停止限界で止まってよい）
    ob = observed_delay_case(raw)
    if ob is not None:
        return ob
    cap = st[2]
    if risk and (cap is None or cap <= CFG.FC_UNAVOIDABLE_CAP_KMH):
        return fc_approach_case(raw, "どの速度でも止められるか信号に抑えられる見込み")
    coast_ok = (not risk) or _f(raw, "fc_coast_ok_max", 1.0) >= 0.5
    import stop_forecast_ymulti as SF
    tgt_txt = band_target_text(raw)
    if risk:
        how = "遅延回復の走りの見込み" if _f(raw, "fc_rec_on") >= 0.5 else "見込み"
        what = f"{how}で止められるか信号に抑えられる・団子運転の帯（上端は{tgt_txt}と、信号に抑えられない速度の上限の低い方）"
    elif SF.dispatch_go_band(raw):
        # 【2026-11-16 v24・利用者の判断】「出発してよい」と判断した指令で出発したあと、先行がまだ当該駅を発車していない
        wait = ("。先行は当該駅で標準停車を過ぎても止まっているが、今の見込みではまだ追いつかないので帯を続ける"
                if sudden_delay_observed(raw) else "")
        what = (f"指令で出発したあとの団子運転の帯（先行はまだ当該駅〔自列車の次駅〕を発車していない。運転再開までの時間は分からないので、"
                f"先行が当該駅を発車するまで帯で走る{wait}。上端の目標は{tgt_txt}）")
    else:
        what = (f"団子運転の帯を続けている（先行はまだ次駅を発車していない。今の見込みでは抑えられないので、上端を1秒に"
                f"{CFG.FC_BAND_RELAX_KMH:g}km/h ずつ{SF.band_target_top(raw):g}km/h まで緩めている。上端の目標は{tgt_txt}）")
    return band_case(raw, low, top, what, coast_ok)


def band_target_text(raw):
    """【v22】帯の上端の目標の説明（50km/h・先行が次駅に止まっている／停止限界まで300m 以内なら45km/h）。"""
    import stop_forecast_ymulti as SF
    if SF.forward_stopped_at_next(raw):
        return f"{CFG.FC_BAND_TOP_NEAR_KMH:g}km/h（先行が次駅に止まっていて、まだ発車していない）"
    if SF.band_near(raw):
        return f"{CFG.FC_BAND_TOP_NEAR_KMH:g}km/h（先行の停止限界まで{CFG.FC_BAND_NEAR_M:.0f}m 以内に近づいている）"
    return f"{CFG.FC_BAND_TOP_KMH:g}km/h"


def v29_overlap_band():
    """【2026-11-27 v29・利用者の判断】駅間停車防止と遅延回復が重なる局面は、遅れの取り戻しより駅間停車防止（帯）を優先するか（山形だけ）。"""
    # 【2026-12-04 t28】東西線も当てる（CFG.T28_PORT_V28_V29。t27 までは山形だけ）
    return bool(getattr(CFG, "V29_OVERLAP_BAND", False)) and (CFG.LINE != "tozai" or bool(getattr(CFG, "T28_PORT_V28_V29", False)))


def overlap_recovery_chosen(raw, mode):
    """【2026-11-14 v22・利用者の判断】駅間停車防止と遅延回復が重なる局面（stop_forecast_ymulti.rec_overlap）で、遅延回復を選んだ（mode）行か。
    この行は団子運転の帯（forecast_case）を当てず、遅延回復の表（delay_recovery_case）で評価する。重なる局面の既定のモード（rf.decide_mode）は
    駅間停車防止（帯）で、LLM は遅延回復も選べる（prompt_ymulti.allowed_modes・評価ランナーの llm_mode）。
    【2026-11-27 v29】山形はこの局面で帯を優先する（遅延回復は選べない）ので、いつも False（行の mode が遅延回復でも帯で評価する）。"""
    if mode != "delay_recovery" or v29_overlap_band():
        return False
    import stop_forecast_ymulti as SF
    return SF.rec_overlap(raw)


def approach_case(raw):
    """先行の発車後に駅へ近づくときの目安（v16・利用者の判断・確定値）。先行が次駅を発車済みで、後続がいて乖離が −45〜0秒（加速すると
    後続との間隔が開く）なら、駅接近時（駅まで APPROACH_M 以内）の巡航は 30〜40km/h 出ていれば加速しなくてよい（惰行で駅に入る）。
    当たらなければ None。乖離が −45秒以下は v15 の前詰まりの目安（spacing_front_case）。どちらも v13 の再加速より優先する。
    LLM はこの局面の運転モードを間隔調整として示したときだけ従った（§10.71）ので、モードも間隔調整にする（reward_features_ymulti.active_modes）。"""
    if _confirmed_rule_excluded(raw) or not _s(raw, "phase").startswith("巡航"):
        return None
    if rf.is_daytime(raw):
        return None                      # 【2026-12-04 日中の規則の下書き】日中は走行中の間隔調整（駅接近の目安）を当てない
    if _s(raw, "forward_departed_next") != "発車済み":
        return None
    if rf.extract_backward_info(_s(raw, "backward_info"))[0] < 0.5:
        return None
    dev = _f(raw, "headway_deviation")
    if not (-CFG.SPACING_DEVIATION_S < dev < 0.0):
        return None
    dist = _f(raw, "dist_to_next_station", 1e9)
    if dist > CFG.APPROACH_M:
        return None
    speed = _f(raw, "current_speed")
    lo, hi = CFG.APPROACH_LOW_KMH, CFG.APPROACH_TOP_KMH
    head = f"先行は次駅を発車済み・加速すると後続との間隔が開く（乖離 {dev:+.0f}秒）・駅まで {dist:.0f}m（駅接近時）"
    if speed < lo:
        return f"{head}・{lo:.0f}km/h より遅い（{lo:.0f}〜{hi:.0f}km/h まで力行する）", {"力行": 0.9, "惰行": 0.3, "制動": 0.05}
    if speed <= hi:
        return (f"{head}・{lo:.0f}〜{hi:.0f}km/h 出ている（加速しなくてよい。惰行で駅に入る）",
                {"力行": CFG.APPROACH_POWER_MID, "惰行": 0.9, "制動": 0.1})
    return (f"{head}・{hi:.0f}km/h より速い（これ以上加速しない。惰行で駅に入る）",
            {"力行": CFG.APPROACH_POWER_HIGH, "惰行": 0.9, "制動": 0.3})


def departed_backward_override(raw):
    """v16: 先行が次駅を発車済みで後続がいて乖離が負なら、後続を考えた規則（乖離 −45秒以下は v15 の前詰まりの目安・−45〜0秒は駅接近の目安）が
    当たる局面では、v13 の「停車延長後の発車直後は40〜50km/h まで加速」を当てない（加速して早く着くと後続との間隔が開く）。"""
    if _f(raw, "is_dwelling") >= 0.5 or _s(raw, "forward_departed_next") != "発車済み":
        return False
    if rf.extract_backward_info(_s(raw, "backward_info"))[0] < 0.5:
        return False
    dev = _f(raw, "headway_deviation")
    if dev >= 0.0:
        return False
    if dev <= -CFG.SPACING_DEVIATION_S:
        return spacing_front_case(raw) is not None
    return approach_case(raw) is not None


def dispatch_judgment(raw):
    """指令の当該駅が自列車の次駅のとき、指令の内容から「待つ」か「出発してよい」か（当たらなければ ""）。

    【2026-11-15 v23・利用者の判断】留まるか出発するかは LLM が指令の内容で判断する。評価済みの行は LLM の判断（評価ランナーの llm_dispatch 列）を
    使い、無い行（環境のルール報酬・規則貪欲・評価前の行・v22 までの行）は既定（CFG.DISPATCH_TYPES の hold_recommended。急病人・人身事故・ドア・
    非常停止ボタンは待つ・運転調整〔車いすのお客様のご案内・荷物捜索など〕は出発してよい）。"""
    dtype = _s(raw, "dispatch_type") or "none"
    if dtype not in CFG.DISPATCH_TYPES or dtype == "none" or _f(raw, "dispatch_station_ahead", -1.0) != 1.0:
        return ""
    j = _s(raw, "llm_dispatch")
    if j in getattr(CFG, "DISPATCH_JUDGMENTS", ()):
        return j
    # 【2026-11-15 v23】指令の本文ごとに LLM が判断した控え（dispatch_judgment_ymulti。評価の前に1回）。無ければ既定（hold_recommended）
    try:
        import dispatch_judgment_ymulti as _DJ
        j = _DJ.lookup(_s(raw, "dispatch_info"))
        if j:
            return j
    except Exception:
        pass
    return "待つ" if CFG.DISPATCH_TYPES[dtype]["hold_recommended"] else "出発してよい"


def dispatch_hold_waiting(raw):
    """駅停車中、待つと判断した指令の先行が当該駅（自列車の次駅）をまだ発車していないか（運転再開を観測するまで待つ局面）。"""
    return (_f(raw, "is_dwelling") >= 0.5 and dispatch_judgment(raw) == "待つ"
            and _f(raw, "forward_clear_remaining_time") > 0.0)


def waiting_at_limit(raw):
    """先行を待って、駅間のCBTC停止限界の手前（CFG.WAIT_AT_LIMIT_M 以内）で止まっているか。

    【2026-10-09 v6】この状態はどのノッチも中立0.5（ノコギリの上限・継続の加点も当てない）。
    プロンプトの「先行を待って駅間で止まっている状態」と1対1。
    """
    dist = _f(raw, "dist_to_next_station")
    lim = _f(raw, "dist_to_stop_limit", 1e9)
    f_exist = rf.extract_forward_info(_s(raw, "forward_info"))[0]
    if not (_f(raw, "current_speed") <= 0.5 and dist > 20.0 and f_exist >= 0.5
            and lim < dist and lim <= CFG.WAIT_AT_LIMIT_M):
        return False
    # 【2026-10-20 v8（利用者の判断）】先行が次駅を発車し（先行クリア残時間が0）、力行で動き出せるようになったら
    # 先行待ちではない（信号開通後の再加速 restart_after_clear で評価する）。以前は停止限界まで30m以内なら先行の発車後も
    # 先行待ち（0.5）のままで、止まったまま打ち切られる（駅間停車の失敗）方が、動き出して駅へ這うより収益が高かった
    # （先行が蚕桑に120〜180秒止まるテストの失敗の主因。設計メモ §10.43）。
    # 停止限界が近すぎて力行できない（環境が力行を禁止する）うちは、まだ待つしかないので先行待ちのまま
    if _f(raw, "forward_clear_remaining_time") > 0.0:
        return True
    return power_blocked_by_limit(raw)


def power_blocked_by_limit(raw, dt=1.0):
    """力行を1歩選ぶと、CBTC停止限界の手前（CFG.CBTC_GUARD_KM の余裕）で止まれなくなるか。

    環境の `_cbtc_forbid`（力行を禁止する判定）と同じ計算。停止限界までの距離は状態の dist_to_stop_limit[m]。
    歩の長さは1秒とする（精密停止の駅手前の短い歩では環境の方が少し早く力行を許すが、待つ側に倒れるだけ）。
    """
    import required_speed_ymulti as rsm
    lim_m = _f(raw, "dist_to_stop_limit", 1e9)
    if lim_m >= 1e8:
        return False
    v, x = _f(raw, "current_speed"), _f(raw, "position")
    v2 = max(0.0, v + rsm.power_accel(x, v) * dt)
    x2 = x + ((v + v2) / 2.0 / 3600.0) * dt
    need = rsm.moving_stop_distance_m(v2, x2) / 1000.0
    return (x + lim_m / 1000.0 - x2) - need <= CFG.CBTC_GUARD_KM


def restart_after_clear(raw):
    """先行が次駅を発車して信号が開通した直後に、5km/h未満から再加速する局面か（2026-10-12）。

    利用者の判断: 先行が発車して信号が開通したのなら加速が正解（力行0.9・惰行と制動0.05＝ちんたら運転）。
    先行がいないのに駅手前を這っているのは制動開始点の誤りなので、力行も含めて低評価（減速フェーズの規則＝減速しすぎ）。
    「開通した直後」は、先行がまだ信号現示を制限速度より10km/h以上下げていること（駅間停車防止モードの判定と同じ値）で見る。
    先行が次駅に停車中（まだ発車していない）の行は当たらない（減速フェーズの規則＝実効停止余裕の表で評価する）。
    プロンプトの「この状態に当てはまる規則（算出済み）」の「先行の発車で信号が開通した直後の再加速」と1対1。
    """
    if _f(raw, "is_dwelling") >= 0.5 or waiting_at_limit(raw):
        return False
    speed, dist = _f(raw, "current_speed"), _f(raw, "dist_to_next_station")
    signal, limit = rf.cbtc_signal(raw), _f(raw, "speed_limit")       # 東西線は CBTC の値で見る（ATC の線では下がらない）
    f_exist, f_dist, _fv = rf.extract_forward_info(_s(raw, "forward_info"))
    return (speed < 5.0 and dist > 30.0 and signal > 5.0 and f_exist >= 0.5
            and f_dist - dist > 1.0 and _f(raw, "forward_clear_remaining_time") <= 0.0
            and limit > 0.0 and signal < limit - 10.0 and _f(raw, "delta_stop_eff", dist) > 0.0)


# =============================================================================
# 【2026-11-05（v20）利用者の判断】信号（CBTC）に従って減速する（案B）（設計メモ §10.82・§10.83）
# =============================================================================
def signal_lowered(raw):
    """信号（CBTC）が先行列車で下がっているか（信号の速度が制限速度−1km/h より低い）。東西線は CBTC の値で見る（ATC の線は T1）"""
    signal, limit = rf.cbtc_signal(raw), _f(raw, "speed_limit")
    return signal > 0.0 and limit > 0.0 and signal < limit - 1.0


def decel_switch(prev, notch):
    """減速する側への切り替えか（力行→惰行・力行→制動・惰行→制動）。ノッチは先頭2文字（"力行"・"惰行"・"ブレ"）。"""
    order = {"力行": 0, "惰行": 1, "ブレ": 2}
    return prev in order and notch in order and order[notch] > order[prev]


def signal_follow_case(raw):
    """信号（CBTC）に従って減速する局面と3ノッチの値（当たらなければ None）。【2026-11-05 v20・利用者の判断（案B）・確定値】

    利用者の判断: 「信号現示にぶつかりそうであれば、信号現示に従って減速する。加速と減速を何度も繰り返して前との間隔を調整する動きは避けたい」。
    信号が先行で下がっている（制限速度−1km/h より低い）とき、信号との差（信号の速度−速度）で:
      差が CFG.SIGNAL_FOLLOW_KMH 未満（制動している途中は CFG.SIGNAL_NEAR_KMH 未満）→ 信号に従って制動（制動0.9・惰行0.3・力行0.0）
      差が CFG.SIGNAL_NEAR_KMH 未満 → 惰行で信号から離れる（惰行0.9・制動0.6・力行0.05）
      先行がまだ自列車の次駅を発車していないあいだ、差が CFG.SIGNAL_REPOWER_KMH 未満 → 力行し直さない（力行0.2・惰行0.9・制動0.3）
    状態は操作を1歩行ったあとに記録するので、差は1歩前の速度の見積もり（pre_step_speed）で数え、制動している途中かは1歩前までの脚（recovery_leg）で見る
    （1歩の制動で差は約2.5km/h 広がるので、記録の値で判定すると、信号に従って続けた制動がしきい値を越えた歩で「理由のない制動」になる）。
    当てないところ（今までの規則）: 停車中・停車完了・速度 CFG.SIGNAL_MIN_KMH 未満（這う・再加速の規則）・止まるための制動（実効停止余裕15m以下）・先行待ち・
    信号開通後の再加速・信号を +2km/h 超えた（即0.0）。力行し直さない規則は、先行の突発的な遅延・停車延長で這う局面（目安の速度が信号より5km/h 低い）にも当てない。
    ノコギリ運転の上限と継続の加点は当てない（信号に従う制動⇔惰行は運転操作の失敗ではない）。
    """
    if _f(raw, "is_dwelling") >= 0.5 or not signal_lowered(raw):
        return None
    if _s(raw, "phase").startswith("駅停車完了"):
        return None
    if waiting_at_limit(raw) or restart_after_clear(raw):
        return None
    if _f(raw, "delta_stop_eff", 1e9) <= 15.0:
        return None
    speed, signal = _f(raw, "current_speed"), rf.cbtc_signal(raw)
    if speed > signal + 2.0 or speed < CFG.SIGNAL_MIN_KMH:
        return None
    gap = signal - pre_step_speed(raw)
    braking = recovery_leg(raw) == "ブレ"
    head = f"信号（CBTC）が先行で {signal:.1f}km/h に下がっている・信号との差 {gap:+.1f}km/h（1歩前の速度で）"
    if gap < CFG.SIGNAL_FOLLOW_KMH or (braking and gap < CFG.SIGNAL_NEAR_KMH):
        tail = "制動している途中で、" if (braking and gap >= CFG.SIGNAL_FOLLOW_KMH) else ""
        return (f"{head}・{tail}信号にぶつかりそう（信号に従って制動で減速する）", {"力行": 0.0, "惰行": 0.3, "制動": 0.9})
    if gap < CFG.SIGNAL_NEAR_KMH:
        return f"{head}・信号のすぐ下（惰行で信号から離れる）", {"力行": 0.05, "惰行": 0.9, "制動": 0.6}
    if gap < CFG.SIGNAL_REPOWER_KMH and _s(raw, "forward_departed_next") != "発車済み":
        if overstay_crawl_case(raw) is not None or observed_delay_case(raw) is not None:
            return None
        return (f"{head}・信号がまだ近い（{CFG.SIGNAL_REPOWER_KMH:g}km/h 未満。力行し直さない）",
                {"力行": 0.2, "惰行": 0.9, "制動": 0.3})
    return None


# =============================================================================
# 遅延回復（2026-10-13 v7・利用者の判断）
# =============================================================================
# 遅延回復では標準運転曲線にこだわらず、制限速度ぎりぎりまで加速する。速度が落ちてきたら再力行する
# （ノコギリ運転にならない範囲＝各ノッチ5秒以上）。ある程度回復して定刻に着ける見込みなら加速は不要。
# 「定刻に着ける見込み」は、今から惰行（制動曲線に乗ったら制動）したときの次駅の定刻からの遅れで判断する。
# required_speed（この速度まで力行してから惰行すれば定刻に着く速度）で「現在速度＋α以下」と判断すると、
# ちょうど境目を惰行している列車で判定が行き来し、1秒の力行が挟まってノコギリ運転になった（惰行を続ける限り
# 見込みの遅れはほとんど変わらないので、こちらは行き来しない）。「理想速度が制限速度に張り付く」は required_speed で見る。
# プロンプトの遅延回復モードの表と1対1
RECOVERY_ONTIME_SLACK_S = 3.0   # 今惰行しても定刻からの遅れがこの秒数以内なら「定刻に着ける見込み」（加速は不要）
RECOVERY_PIN_TOL = 1.0      # required_speed が 天井−1km/h 以上なら「張り付き」（ぎりぎりまで出さないと着けない）
# 【2026-10-21 v9・利用者の判断】維持帯を5km/h幅にした（6→6.5・2→1.5）。「制限速度ぎりぎりまで加速し、速度が5km/h程度
# 低下したら再度ぎりぎりまで加速する」。帯の中は今の脚（1歩前のノッチ）を続ける方を高くする（recovery_leg）。以前は帯の中が
# 力行・惰行とも0.85で、途中で加速をやめる・早めに再力行する走り方と差が付かなかった（設計メモ §10.45）
RECOVERY_BAND_LOW = 6.5     # 維持帯の下端＝天井−6.5km/h（これより遅ければ再力行）
RECOVERY_BAND_HIGH = 1.5    # 維持帯の上端＝天井−1.5km/h（これより速ければ惰行）


def time_to_next_station_signed(raw):
    """次駅の定刻までの残り秒（負なら定刻を過ぎている）。【2026-11-04 v18】

    環境が書く time_to_next_station は0で切ってある（max(0, 残り)）ので、定刻を過ぎた列車では、切っていない終着までの残り
    （total_remaining_time）から、次駅の定刻より後の標準時分を引いて戻す。区間が分からない行は切った値のまま。
    v17 までは切った値で「今惰行したときの定刻からの遅れ」を数えていたので、定刻を過ぎた列車ではその値が残りの走行時間になっていた
    （定刻に着ける見込みにはならないので、目標の遅れが0のあいだは判定は同じ。目標の遅れがある v18 では本当の遅れが要る）。"""
    ttn = _f(raw, "time_to_next_station")
    if ttn > 0.0:
        return ttn
    # 【2026-11-20】環境が切らない値（next_arrival_remaining）を書いた行はそれを使う（駅を増やした ext5 でも正しい）
    v = raw.get("next_arrival_remaining", None)
    if v is not None and v != "":
        try:
            fv = float(v)
            if fv == fv:
                return fv
        except (TypeError, ValueError):
            pass
    try:
        tr, sec = float(raw.get("total_remaining_time")), int(float(raw.get("section")))
    except (TypeError, ValueError):
        return ttn
    # 列の無い古い行はすべて今の2区間（base）なので、base のダイヤで戻す（ext5 の設定で読んでも同じ値になるように）
    arr = CFG.scheduled_arrival_times_for(CFG.BASE_RUNNING_TIMES)
    if tr != tr or not (0 <= sec < len(arr) - 1):
        return ttn
    return tr - (arr[-1] - arr[sec + 1])


def projected_coast_delay(raw):
    """今から惰行し、制動曲線に乗ったら制動したときの、次駅の定刻からの遅れ[秒]（負なら早着・駅に届かなければ inf）。
    【2026-11-04 v18】定刻を過ぎた列車でも本当の遅れになるよう、次駅の定刻までの残りは切っていない値（time_to_next_station_signed）で数える。"""
    import required_speed_ymulti as rsm
    v, pos = _f(raw, "current_speed"), _f(raw, "position")
    stop = pos + _f(raw, "dist_to_next_station") / 1000.0
    t, _d, ok = rsm.simulate_trip(v, v, pos, stop)
    if not ok:
        return float("inf")
    return t - time_to_next_station_signed(raw)


def projected_coast_delay_pre(raw, dt=1.0):
    """この操作をする**前の時点**（1歩前）から惰行を続けたときの、次駅の定刻からの遅れ[秒]（届かなければ inf）。【2026-11-05 v20】

    状態は操作を1歩行ったあとに記録するので、projected_coast_delay は選んだノッチで値が変わる（力行した行は早く、制動した行は遅く見える）。
    3秒の境目を挟んで、惰行の行は v19 の「定刻に遅れそうなときの惰行」（力行で戻せ）・力行の行は案C の「目標より早く着かない」（惰行せよ）に当たり、
    どちらのノッチも低い値になって1〜2秒の力行⇔惰行を繰り返した（ルール貪欲の試算）。判断の時点の値で判定すれば、同じ状態の3ノッチの行は同じ局面になる。
    1歩前の速度は pre_step_speed、位置は1歩の平均の速さで戻し、定刻までの残りは1歩ぶん足す（1歩は1秒とみる。ざっくり停止の DQN と同じ）。"""
    import required_speed_ymulti as rsm
    v = _f(raw, "current_speed")
    v0 = max(0.0, pre_step_speed(raw))
    pos = _f(raw, "position")
    stop = pos + _f(raw, "dist_to_next_station") / 1000.0
    pos0 = pos - (v0 + v) / 2.0 / 3600.0 * dt
    t, _d, ok = rsm.simulate_trip(v0, v0, pos0, stop)
    if not ok:
        return float("inf")
    return t - (time_to_next_station_signed(raw) + dt)


def recovery_ceiling(raw):
    """遅延回復で使ってよい速度の天井[km/h]（制限速度・信号現示・現示回避速度の小さい方）。
    現示回避速度は先行がいるときに効く（先行がいなければ制限速度と同じ値）。"""
    vals = [v for v in (_f(raw, "speed_limit"), _f(raw, "signal_speed")) if v > 0.0]
    sfs = _f(raw, "signal_free_speed", None)
    if sfs is not None and sfs > 0.0:
        vals.append(sfs)
    return min(vals) if vals else 0.0


def recovery_leg(raw):
    """遅延回復の維持帯で、いまどちらの脚にいるか（1歩前のノッチ）。

    この行のノッチを続けていれば（継続が1歩より長い）そのノッチ、切り替えた直後なら直前のノッチ。
    「力行」＝天井−1.5km/h まで加速している途中、「惰行」＝天井−6.5km/h まで落ちるのを待っている途中。"""
    notch, prev = _s(raw, "current_notch")[:2], _s(raw, "prev_notch")[:2]
    return notch if _f(raw, "holding_time") > 1.0 + 1e-6 else prev


def pre_step_speed(raw):
    """この行（1歩進めたあと）の1歩前の速度の見積もり[km/h]。今の速度から、このノッチで1秒進んだぶんの加速度を引く。
    制動は2.5km/h/sとみなす（遅延回復の維持帯の判定でしか使わない）。"""
    notch = _s(raw, "current_notch")[:2]
    acc = (_f(raw, "power_accel") if notch == "力行" else (_f(raw, "coast_accel") if notch == "惰行" else -2.5))
    return _f(raw, "current_speed") - acc * 1.0


def recovery_required_speed(raw):
    """遅延回復で、目標の着時刻（定刻＋目標の遅れ）に着くのに必要な速度[km/h]（【2026-11-04 v18】）。
    目標の遅れが0（後続がいない・先行も後続も定時）なら環境が書いた required_speed（定刻に着くのに必要な速度）そのもの。"""
    tgt = rf.recovery_target_delay(raw)
    if tgt <= 0.0:
        return _f(raw, "required_speed")
    import required_speed_ymulti as rsm
    pos = _f(raw, "position")
    stop = pos + _f(raw, "dist_to_next_station") / 1000.0
    return rsm.calculate_required_speed(_f(raw, "current_speed"), pos, stop,
                                        max(time_to_next_station_signed(raw) + tgt, 0.0), _f(raw, "speed_limit"))


def _steep_here_or_behind(raw):
    """今の位置か2秒前あたりの位置の勾配が急な下り（CFG.STEEP_DOWN_GRADE 以下）か（v25。抑速のノコギリ運転の除外に使う）。"""
    if _f(raw, "current_gradient") <= CFG.STEEP_DOWN_GRADE + 1e-9:
        return True
    pos, v = _f(raw, "position"), _f(raw, "current_speed")
    if pos <= 0.0:
        return False
    import required_speed_ymulti as rsm
    return rsm.grade_at(pos - max(v, 0.0) / 3600.0 * 2.0) <= CFG.STEEP_DOWN_GRADE + 1e-9


def steep_down_case(raw):
    """遅延回復で急な下り（勾配が CFG.STEEP_DOWN_GRADE 以下）を走るときの抑速の局面（局面の名前, 値）。当たらなければ None。

    【2026-11-20 v25・利用者の判断】制限速度 −5km/h で惰行する。制限速度を超えそうになったら（制限速度の2km/h 手前で、惰行の加速度が正）
    制限速度 −5km/h まで制動で落とす。平坦や上り勾配に移ったらその時点で惰行し、上り勾配で速度が落ちたら今までの遅延回復の表で評価する。
    3ノッチでは定速が出せず、−12.5‰ では惰行で約0.23km/h/s ずつ速くなる（蚕桑→鮎貝。規則が無いと惰行のまま71.7km/h まで出た）。
    制限速度 −5km/h より遅いときは今までの表（維持帯の中の下り勾配は 力行0.4・惰行0.9）。局面の名前は特徴量の列（rf._RECOVERY_CASE_KEYS）と対応する。

    **判断した時点（1歩前）の速度・位置・ノッチで判定する**（pre_step_speed・recovery_leg）。状態は1歩進めたあとに記録するので、
    今の速度で判定すると、68km/h で正しく制動を始めた歩が「66km/h・惰行の途中」に見えて制動0.3になる（v9 の維持帯の判定と同じ落とし穴）。"""
    limit = _f(raw, "speed_limit")
    if limit <= 0.0:
        return None
    import required_speed_ymulti as rsm
    v, pos = _f(raw, "current_speed"), _f(raw, "position")
    pre = pre_step_speed(raw)                      # 判断した時点の速度
    leg = recovery_leg(raw)                        # 判断した時点のノッチ（切り替えた直後なら直前のノッチ）
    target = limit - CFG.STEEP_DOWN_MARGIN_KMH
    g_now = _f(raw, "current_gradient")
    g_dec = rsm.grade_at(pos - max(v, 0.0) / 3600.0) if pos > 0.0 else g_now      # 判断した位置（1秒前あたり）の勾配
    g = min(g_now, g_dec)
    if g <= CFG.STEEP_DOWN_GRADE + 1e-9:
        if pre >= limit - CFG.STEEP_DOWN_NEAR_KMH and _f(raw, "coast_accel") > 0.0:
            return (f"急な下りの抑速・制限速度の手前（勾配 {g:+.1f}‰・判断した時点の速度 {pre:.1f}km/h。惰行すると制限速度を超えるので、"
                    f"制限速度 −{CFG.STEEP_DOWN_MARGIN_KMH:g}km/h まで制動で落とす）",
                    {"力行": 0.0, "惰行": 0.3, "制動": 0.9})
        if leg == "ブレ" and pre > target:
            return (f"急な下りの抑速・制限速度 −{CFG.STEEP_DOWN_MARGIN_KMH:g}km/h まで落としている途中（勾配 {g:+.1f}‰・判断した時点の速度 {pre:.1f}km/h）",
                    {"力行": 0.0, "惰行": 0.4, "制動": 0.9})
        if pre >= target:
            return (f"急な下りの抑速・制限速度 −{CFG.STEEP_DOWN_MARGIN_KMH:g}km/h 以上で惰行（勾配 {g:+.1f}‰。重力で速度が上がる）",
                    {"力行": 0.2, "惰行": 0.9, "制動": 0.3})
        return None
    # 急な下りを出て平坦・上り勾配に移った直後で、1歩前が抑速の制動 → その時点で惰行（維持帯より遅ければ今までの表）
    if leg == "ブレ" and v >= recovery_ceiling(raw) - RECOVERY_BAND_LOW and pos > 0.0:
        if rsm.grade_at(pos - max(v, 0.0) / 3600.0 * 2.0) <= CFG.STEEP_DOWN_GRADE + 1e-9:     # 2秒前あたりの位置
            return (f"急な下りを出た直後・1歩前が抑速の制動（勾配 {g_now:+.1f}‰ に移った。その時点で惰行）",
                    {"力行": 0.5, "惰行": 0.9, "制動": 0.2})
    return None


def delay_recovery_case(raw):
    """遅延回復モードの局面と3ノッチの値（局面の名前, {"力行","惰行","制動": 値}）。

    【2026-11-04 v18・利用者の判断】後続がいるときは、取り戻すのは到着間隔がそろうところまで（目標の着時刻＝定刻＋目標の遅れ
    〔rf.recovery_target_delay〕）。「加速は不要」と「必要な速度」は目標の着時刻に対して判定する（目標の遅れが0なら v17 までと同じ）。"""
    # 【2026-11-20 v25】急な下りの抑速を最初に当てる（制限速度を超えないための制動が「加速は不要」などより優先する）
    sd = steep_down_case(raw)
    if sd is not None:
        return sd
    speed, req = _f(raw, "current_speed"), recovery_required_speed(raw)
    ceil = recovery_ceiling(raw)
    tgt = rf.recovery_target_delay(raw)
    if projected_coast_delay(raw) - tgt <= RECOVERY_ONTIME_SLACK_S:
        if tgt > 0.0:
            return (f"今惰行しても目標の着時刻（定刻＋{tgt:.0f}秒＝前後の到着間隔がそろうところ）に着ける見込み（加速は不要）",
                    {"力行": 0.3, "惰行": 0.9, "制動": 0.2})
        return "今惰行しても定刻に着ける見込み（加速は不要）", {"力行": 0.3, "惰行": 0.9, "制動": 0.2}
    if req < ceil - RECOVERY_PIN_TOL:
        if tgt > 0.0:
            return (f"目標の着時刻（定刻＋{tgt:.0f}秒）に必要な速度までまだ届いていない",
                    {"力行": 0.95, "惰行": 0.3, "制動": 0.05})
        return "定時到着に必要な速度までまだ届いていない", {"力行": 0.95, "惰行": 0.3, "制動": 0.05}
    if speed < ceil - RECOVERY_BAND_LOW:
        return "必要な速度が制限速度に張り付き・維持帯より遅い（再力行）", {"力行": 0.95, "惰行": 0.2, "制動": 0.05}
    if speed < ceil - RECOVERY_BAND_HIGH:
        if _f(raw, "coast_accel") > 0.0:
            return "必要な速度が制限速度に張り付き・維持帯の中・下り勾配", {"力行": 0.4, "惰行": 0.9, "制動": 0.1}
        if _f(raw, "power_accel", 9.9) < 0.45:
            return "必要な速度が制限速度に張り付き・維持帯の中・急な上り勾配", {"力行": 0.9, "惰行": 0.6, "制動": 0.1}
        # 【v9】切り替えた直後の行は、1歩前の速度で判定する。状態は1歩進めたあとに記録するので、下端（天井−6.5km/h）で
        # 正しく再力行した歩も、上端（天井−1.5km/h）で正しく惰行に移った歩も、記録上は帯の中に入り「途中で切り替えた」0.5になる
        notch = _s(raw, "current_notch")[:2]
        if _f(raw, "holding_time") <= 1.0 + 1e-6:
            pre = pre_step_speed(raw)
            if notch == "力行" and pre < ceil - RECOVERY_BAND_LOW:
                return (f"必要な速度が制限速度に張り付き・維持帯の下端（天井−{RECOVERY_BAND_LOW:g}km/h）まで落ちて再力行した直後",
                        {"力行": 0.95, "惰行": 0.2, "制動": 0.05})
            if notch == "惰行" and pre >= ceil - RECOVERY_BAND_HIGH:
                return (f"必要な速度が制限速度に張り付き・天井−{RECOVERY_BAND_HIGH:g}km/h まで加速しきって惰行に移った直後",
                        {"力行": 0.3, "惰行": 0.9, "制動": 0.2})
        leg = recovery_leg(raw)
        if leg == "力行":
            return (f"必要な速度が制限速度に張り付き・維持帯の中・加速している途中（天井−{RECOVERY_BAND_HIGH:g}km/h まで加速しきる）",
                    {"力行": 0.9, "惰行": 0.5, "制動": 0.1})
        if leg == "惰行":
            return (f"必要な速度が制限速度に張り付き・維持帯の中・惰行している途中（天井−{RECOVERY_BAND_LOW:g}km/h まで落ちてから再力行）",
                    {"力行": 0.5, "惰行": 0.9, "制動": 0.1})
        return "必要な速度が制限速度に張り付き・維持帯の中", {"力行": 0.85, "惰行": 0.85, "制動": 0.1}
    return "必要な速度が制限速度に張り付き・ぎりぎりまで出ている", {"力行": 0.3, "惰行": 0.9, "制動": 0.2}


def std_accel_case(raw, mode):
    """通常運転の巡航で、標準運転曲線の加速区間にいる局面の値（当たらなければ None）。

    2026-10-13 v7（利用者の判断）: 標準運転曲線がまだ全力で加速している区間では、v_std −5〜+0.5km/h の力行は
    標準運転曲線どおりの加速（0.9）。定速保持を想定した「v_std を少し上回ったときの力行」「下り勾配での力行」は当てない。
    惰行は定速保持の速度に届く前の早すぎる惰行（0.4。惰行で駅に届かないなら0.2）。プロンプトの通常運転の節と1対1。
    """
    if not (mode == "normal" and _s(raw, "phase").startswith("巡航") and rf.in_std_accel(raw)):
        return None
    over = _f(raw, "current_speed") - _f(raw, "v_std")
    if not (-CFG.V_STD_OVER_CAP <= over < 0.5):
        return None
    coast = 0.2 if (_f(raw, "coast_reachable") < 0.5 and _f(raw, "dist_to_next_station") > 400.0) else 0.4
    return {"力行": 0.9, "惰行": coast, "制動": 0.2}


# =============================================================================
# 【2026-11-24 v27・利用者の依頼】制限速度を超えないための制動（山形の行。どのモード・フェーズでも・値は確定）
# 「制限速度を超えそうな場合に制動をかけられるようにしたい。前方の制限速度に当たりそうな場合（制限速度の現示が低くなるような場合）、
#  または、下り勾配で次のステップで制限速度をオーバーしてしまうような状況」。東西線の行は T1（ATC の先読みの線・atc_brake_case）が受け持つ。
# 5駅の DQN（11/24）は蚕桑→鮎貝の −10〜−12.5‰ で制限70km/h を最大79.5km/h まで超えて惰行した（遅延回復1,001歩・通常運転87歩。
# 設計メモ §17.9）。遅延回復の急な下りは v25（steep_down_case）が制限速度−2km/h から −5km/h まで落とすが、ほかのモードには超える前の
# 制動の規則が無く、超えたあとも惰行と制動が同じ0.3（質問中）だった。prompt_ymulti の「# 制限速度を超えないための制動」と1対1
# =============================================================================
def yamagata_row(raw):
    """山形の行か（東西線の行だけが ATC の先読みの線 atc_signal_speed を持つ）。"""
    return _f(raw, "atc_signal_speed", 0.0) <= 0.0


def limit_guard_bound(raw):
    """制限速度を超えないための上限[km/h] と、前方の制限の制動パターンが効いているか（v27）。

    上限＝制限速度と、前方で制限速度が下がるなら「その地点で新しい制限速度まで常用制動で落とせる速さ」（制動パターン）の低い方。
    制動パターンは今の位置の制動の減速度 b（常用制動 − 惰行の加速度）が一定とみなす: v = √(v_new² + 7.2·b·d)（v[km/h]・b[km/h/s]・d[m]）。
    前方の制限は環境が500m 以内だけ示す（next_limit_info）。山形の今の路線（base・ext5）は全線70km/h なので、パターンは今のところ当たらない。"""
    import math
    import required_speed_ymulti as rsm
    limit = _f(raw, "speed_limit")
    flag, d_m, v_new = rf.extract_limit_info(_s(raw, "next_limit_info"))
    if flag < 0.5 or not (0.0 < v_new < limit):
        return limit, False
    b = max(0.5, rsm.BRAKE_NOTCH_DECEL_KMHS * rsm.WEIGHT_CORRECTION - _f(raw, "coast_accel"))
    pat = math.sqrt(v_new ** 2 + 7.2 * b * max(d_m, 0.0))
    return (pat, True) if pat < limit else (limit, False)


def coast_next_speed(raw):
    """判断した時点の状態から惰行で LIMIT_GUARD_LOOKAHEAD_S 秒進んだときの速度[km/h]（v27）。

    状態は操作を1歩行ったあとに記録するので、記録の速度から「この行のノッチの加速度 − 惰行の加速度」のぶんを戻す
    （惰行の行は記録の速度そのもの・制動の行は＋常用制動の減速度・力行の行は −〔力行と惰行の加速度の差〕）。"""
    import required_speed_ymulti as rsm
    notch, v = _s(raw, "current_notch")[:2], _f(raw, "current_speed")
    dt = CFG.LIMIT_GUARD_LOOKAHEAD_S
    if notch == "ブレ":
        return v + rsm.BRAKE_NOTCH_DECEL_KMHS * rsm.WEIGHT_CORRECTION * dt
    if notch == "力行":
        return v - (_f(raw, "power_accel") - _f(raw, "coast_accel")) * dt
    return v


def decision_speed(raw):
    """判断した時点の速度の見積もり[km/h]（v27）＝ 惰行で1秒進んだときの速度 − 惰行の加速度 × 1秒。"""
    return coast_next_speed(raw) - _f(raw, "coast_accel") * CFG.LIMIT_GUARD_LOOKAHEAD_S


def limit_over_case(raw):
    """v27: **判断した時点で**制限速度を LIMIT_OVER_TOL_KMH 超えていた（局面の名前, 値）。当たらなければ None。
    記録の速度（1歩あと）で判定すると、超えた状態から制動した行は記録の速度が制限速度の下に戻っていて超過に当たらず、
    今までの表（制動0.2 など）で評価されて、同じ状態からの惰行（超過の0.2）より低くなる（「超えたら惰行」が得になる）。
    即0.0（記録の速度が信号現示を＋2km/h 超えた）の行・東西線の行・停車中は None（東西線は v26 までと同じ 力行0.0・惰行と制動0.3）。"""
    if not yamagata_row(raw) or _f(raw, "is_dwelling") >= 0.5:
        return None
    speed, limit, signal = _f(raw, "current_speed"), _f(raw, "speed_limit"), _f(raw, "signal_speed")
    if limit <= 0.0 or (signal > 0.0 and speed > signal + 2.0):
        return None
    v_dec = decision_speed(raw)
    if v_dec <= limit + CFG.LIMIT_OVER_TOL_KMH:
        return None
    return (f"判断した時点で制限速度を超えていた（判断した時点の速度 {v_dec:.1f}km/h・制限速度 {limit:.0f}km/h。制動で制限速度の下へ落とす）",
            dict(CFG.LIMIT_OVER_VALUES))


def limit_guard_case(raw):
    """v27: 制限速度を超えないための制動の局面（局面の名前, 値）。当たらなければ None。

    判断した時点の状態から惰行のまま1秒進むと上限（limit_guard_bound）を超え、かつ ①惰行しても速度が上がる下り勾配（coast_accel が正）
    ②前方の制限の制動パターンが効いている、のどちらかなら、どのモード・フェーズでも LIMIT_GUARD_VALUES（制動0.9・惰行0.3・力行0.0）。
    判断した時点で制限速度を＋0.5km/h 超えていたら limit_over_case が先に当たる。平坦・上り勾配でわずかに超えた（＋0.5km/h 以内）ときは
    惰行で落ちるので当てない。停車中・駅停車完了・東西線の行・即0.0（信号現示を＋2km/h 超えた）の行は None。"""
    if not yamagata_row(raw) or _f(raw, "is_dwelling") >= 0.5 or _s(raw, "phase").startswith("駅停車完了"):
        return None
    speed, signal = _f(raw, "current_speed"), _f(raw, "signal_speed")
    if signal > 0.0 and speed > signal + 2.0:
        return None
    if decision_speed(raw) > _f(raw, "speed_limit") + CFG.LIMIT_OVER_TOL_KMH:
        return None                    # 判断した時点で超えていた（limit_over_case）
    bound, pat = limit_guard_bound(raw)
    if bound <= 0.0:
        return None
    nxt = coast_next_speed(raw)
    if nxt <= bound + 1e-6:
        return None
    c_acc = _f(raw, "coast_accel")
    if not (pat or c_acc > 0.0):
        return None
    if pat:
        _fl, d_m, v_new = rf.extract_limit_info(_s(raw, "next_limit_info"))
        name = (f"前方で制限速度が下がる（{d_m:.0f}m 先で {v_new:.0f}km/h）ので、判断した時点から惰行のまま1秒進むと {nxt:.1f}km/h になり、"
                f"その地点で {v_new:.0f}km/h まで常用制動で落とせる速さ（制動パターン {bound:.1f}km/h）を超える")
    else:
        name = (f"惰行しても速度が上がる下り勾配（惰行の加速度 {c_acc:+.2f}km/h/s）で、判断した時点から惰行のまま1秒進むと {nxt:.1f}km/h になり、"
                f"制限速度 {bound:.0f}km/h を超える")
    return f"制限速度を超えないための制動・{name}", dict(CFG.LIMIT_GUARD_VALUES)


def limit_guard_switch(raw):
    """v27: 制限速度を超えないための制動と、そのあとの惰行の切り替えか（ノコギリ運転の除外。山形の行）。

    惰行・制動に切り替えた歩で、速度が上限 −LIMIT_GUARD_SAW_KMH 以上、かつ ①前方の制限の制動パターンが効いている
    ②今の位置か2秒前あたりの位置で惰行しても速度が上がる（下り勾配を出た直後の惰行も含める）。"""
    if not yamagata_row(raw) or _s(raw, "current_notch")[:2] not in ("惰行", "ブレ"):
        return False
    bound, pat = limit_guard_bound(raw)
    v = _f(raw, "current_speed")
    if bound <= 0.0 or v < bound - CFG.LIMIT_GUARD_SAW_KMH:
        return False
    if pat or _f(raw, "coast_accel") > 0.0:
        return True
    pos = _f(raw, "position")
    if pos <= 0.0:
        return False
    import required_speed_ymulti as rsm
    return rsm.coast_accel(pos - max(v, 0.0) / 3600.0 * 2.0, v) > 0.0


# =============================================================================
# 【2026-11-20 東西線】東西線だけの規則 T1・T2（10/24 の rule_reward_tozai の下書きを写したもの。東西線の行だけが持つ列
# 〔atc_signal_speed・std_notch〕で判定するので、山形の行には当たらない。prompt_ymulti の東西線の節と1対1）
# =============================================================================
ATC_NEAR_KMH = 2.0             # T1: ATC の先読みの線からこの値以内なら「線の近く」
STD_BRAKE_BAND = (-3.0, 2.0)   # T2: 標準運転曲線が制動している所で「標準運転曲線どおり」とみなす v_std との差[km/h]


def atc_falling(raw):
    """ATC の先読みの線が今の現示より下がっている（現示が下がる地点の手前で、線に沿って落とす区間）か。"""
    atc = _f(raw, "atc_signal_speed", 0.0)
    return atc > 0.0 and atc < _f(raw, "speed_limit") - 0.5


def atc_brake_case(raw):
    """T1: ATC の現示を超えないための制動（局面の名前, {"力行","惰行","制動": 値}）。当たらなければ None。
    速度が ATC の先読みの線の ATC_NEAR_KMH 以内にあり、このまま惰行しても線を超える（現示が下がる手前で線が下がっている・
    惰行しても加速する下り勾配）とき、どのモード・フェーズでも 制動0.9・惰行0.3・力行0.0（線に沿う制動はノコギリ運転ではない）。"""
    if _f(raw, "is_dwelling") >= 0.5 or _s(raw, "phase").startswith("駅停車完了"):
        return None
    atc = _f(raw, "atc_signal_speed", 0.0)
    if atc <= 0.0 or _f(raw, "current_speed") <= atc - ATC_NEAR_KMH:
        return None
    if atc_falling(raw):
        return ("ATC 現示が下がる手前で、先読みの線の近く（線に沿って制動する）", {"力行": 0.0, "惰行": 0.3, "制動": 0.9})
    if _f(raw, "coast_accel") > 0.0:
        return ("惰行しても加速する下り勾配で、ATC 現示の近く（現示を超えないよう制動する）", {"力行": 0.0, "惰行": 0.3, "制動": 0.9})
    return None


def std_notch_case(raw, mode):
    """T2: 通常運転の巡航で、標準運転曲線どおりに走っているときは、標準運転曲線がこの地点で使っているノッチを高く評価する
    （{"力行","惰行","制動": 値}。当たらなければ None）。山形 v7 の「標準運転曲線の加速区間」（std_accel_case）を、東西線の標準運転曲線
    （動的計画法で引いた。上り勾配で力行し直し、急な下り勾配・ATC 現示が下がる手前で制動する）の全区間に広げたもの。"""
    notch = _s(raw, "std_notch")
    if notch not in ("力行", "制動") or not (mode == "normal" and _s(raw, "phase").startswith("巡航")):
        return None
    over = _f(raw, "current_speed") - _f(raw, "v_std")
    if notch == "力行" and -CFG.V_STD_OVER_CAP <= over < 0.5:
        coast = 0.2 if (_f(raw, "coast_reachable") < 0.5 and _f(raw, "dist_to_next_station") > 400.0) else 0.4
        return {"力行": 0.9, "惰行": coast, "制動": 0.2}
    if notch == "制動" and STD_BRAKE_BAND[0] <= over <= STD_BRAKE_BAND[1]:
        return {"力行": 0.0, "惰行": 0.4, "制動": 0.9}
    return None


def std_notch_departure_case(raw, mode):
    """T2（発車直後）: 通常運転の駅出発直後の加速フェーズ（20秒以内）で、標準運転曲線がこの地点ではもう惰行していて、速度が目標速度
    （v_std と required_speed の小さい方）+5km/h 以上なら、惰行が標準運転曲線どおり（力行0.25・惰行0.8・制動0.3。巡航の「v_std を5km/h 以上
    上回る」と同じ値）。東西線の行だけ（{"力行","惰行","制動": 値}。当たらなければ None）。
    山形の規則は発車から20秒は力行し続ける前提（目標+5km/h を超えても力行0.4・惰行0.3）。東西線8時台の東陽町→木場の標準運転曲線は8秒で
    27km/h まで力行して −16‰ の下りを惰行するので、その規則のままだと規則どおりの走りが20秒力行し（64km/h）、木場に26秒早着した"""
    if _s(raw, "std_notch") != "惰行" or mode != "normal" or not _s(raw, "phase").startswith("駅出発直後"):
        return None
    if getattr(CFG, "T28_DEPART_FOLLOW_STD", True):
        return std_follow_departure_values(raw)
    target = min(_f(raw, "required_speed"), _f(raw, "v_std"))
    if _f(raw, "current_speed") < target + 5.0:
        return None
    return {"力行": 0.25, "惰行": 0.8, "制動": 0.3}


DEPART_FOLLOW_BAND_KMH = 2.0     # t28: v_std からこの値以内（下側）なら「標準運転曲線に沿っている」（巡航の定速保持の帯 V_STD_OVER_GRADE_START と同じ幅）


def std_follow_departure_values(raw):
    """【2026-12-04 t28・利用者の判断「発車直後の20秒は加速フェーズであるが、基本は標準運転曲線に従って運転することが望ましい」】
    通常運転の駅出発直後の加速フェーズで、標準運転曲線がこの地点でもう惰行しているとき（std_notch_departure_case が呼ぶ）の値
    （{"力行","惰行","制動": 値}。当たらなければ None＝発車直後の加速の規則〔目標速度 +5km/h まで力行0.95〕のまま）。

    **判断した時点の速度**（decision_speed。記録の速度は操作を1歩行ったあと）と v_std の差 over で決める:
      over ≥ +2km/h        … 力行・惰行は巡航の「速すぎの段階的な上限」と同じ表（惰行0.8〜0.5・力行0.2〜0.0。over_table_cap）、
                              制動は +5km/h 未満 0.1・以上 0.3
      0 ≤ over < +2km/h    … 惰行が標準運転曲線どおり 0.9・力行 0.2・制動 0.1
      −2 ≤ over < 0km/h    … 1秒後に v_std に近いのはどちらか（depart_power_closer）。標準運転曲線もこの地点は惰行しているので、惰行すると
                              v_std との差はほぼそのまま、力行すると1秒で（力行の加速度 − 惰行の加速度）だけ上がる。
                              力行の方が近い → 力行0.9・惰行0.6・制動0.1、惰行の方が近い（または同じ）→ 惰行0.9・力行0.3・制動0.1
                              （東陽町→木場の −16‰ では v_std の 0.5km/h 下から力行すると1秒で +3km/h になる）
      over < −2km/h        … None（標準運転曲線より遅れている: 発車直後の加速〔力行0.95〕で追いつく）
    t27 は「目標速度（v_std と必要速度の小さい方）+5km/h まで力行0.95」で、規則どおりの走りが標準運転曲線より最大5km/h 速く走った。
    LLM（1〜3回目の評価・通常運転で標準運転曲線が惰行の行）は v_std 以上の力行を平均0.16〜0.24・惰行0.71、+2km/h 以上は段階表に近く、
    この局面の制動を 0.1 前後（+5km/h 以上で0.3）と付けていた（logs/tozai_20261204/departure_labels.py）。"""
    v_std = _f(raw, "v_std")
    if v_std <= 0.0:
        return None
    over = decision_speed(raw) - v_std
    if over >= CFG.V_STD_OVER_GRADE_START:
        s = v_std + over
        return {"力行": over_table_cap(s, v_std, "力行（加速）中"), "惰行": over_table_cap(s, v_std, "惰行中"),
                "制動": 0.3 if over >= CFG.V_STD_OVER_CAP else 0.1}
    if over >= 0.0:
        return {"力行": 0.2, "惰行": 0.9, "制動": 0.1}
    if over >= -DEPART_FOLLOW_BAND_KMH:
        if depart_power_closer(raw, over):
            return {"力行": 0.9, "惰行": 0.6, "制動": 0.1}
        return {"力行": 0.3, "惰行": 0.9, "制動": 0.1}
    return None


def depart_power_closer(raw, over):
    """t28: v_std との差 over（判断した時点）で、1秒後に v_std に近いのが力行か（惰行なら差はほぼそのまま・力行なら（力行 − 惰行の加速度）だけ上がる）。"""
    rise = max(_f(raw, "power_accel") - _f(raw, "coast_accel"), 0.0) * CFG.LIMIT_GUARD_LOOKAHEAD_S
    return abs(over + rise) < abs(over) - 1e-9


def normal_late_target(raw):
    """通常運転で定刻に遅れそうなときの惰行で比べる目標の遅れ[秒]（【2026-11-04 v19】）。到着間隔をそろえる目標の遅れ
    （rf.recovery_target_delay）が CFG.NORMAL_LATE_TARGET_MIN_S 秒未満なら0（定刻）とする。先行・後続とも定時でも乖離の測り方が数秒ずれ、
    目標の遅れが2〜4秒になって規則が当たらなくなるのを防ぐ（config_ymulti の NORMAL_LATE_TARGET_MIN_S の説明）。"""
    if rf.daytime_run_target() in ("0", "rec") and rf.is_daytime(raw):
        return 0.0                       # 【2026-12-04 日中の規則の下書き】日中の通常運転は定刻と比べる（到着間隔の目標で遅れてよいとしない）
    tgt = rf.run_target_delay(raw)       # 【2026-12-17 t33】t33 の局面では今の遅れより遅い目標を使わない（ふだんは recovery_target_delay と同じ）
    return tgt if tgt >= CFG.NORMAL_LATE_TARGET_MIN_S else 0.0


def normal_late_coast_case(raw, mode=None):
    """通常運転で定刻に遅れそうなときの惰行（局面の名前, {"力行","惰行","制動": 値}）。当たらなければ None。

    【2026-11-04 v19・利用者の判断】巡航・次駅への減速フェーズで、今惰行すると次駅に定刻（後続がいて目標の遅れが CFG.NORMAL_LATE_TARGET_MIN_S 秒
    以上あるときは目標の着時刻〔normal_late_target〕）から CFG.NORMAL_LATE_COAST_S 秒以上遅れる見込みで、v_std を CFG.NORMAL_LATE_UNDER_KMH 以上下回っていれば、
    惰行は早すぎる惰行（0.4。惰行で駅に届かないなら0.2）、力行で v_std まで戻すのが正しい（0.9）、制動は0.1。
    v18 までは、通常運転には「今惰行したら何秒遅れるか」を見る規則が無く、減速フェーズの「減速しすぎ」も v_std より15km/h 以上遅いときだけで、
    DQN（20261103004057_split）は区間1で加速が終わるとすぐ v_std−3〜5km/h で惰行し、蚕桑に6〜15秒遅れていた（報酬NN 0.82〜0.92・規則 0.84〜0.93。設計メモ §10.79）。
    当てないところ: 停車中・駅出発直後・停車完了・値が確定の局面（先行待ち・信号開通後の再加速）・減速しすぎ（v_std より15km/h 以上遅い減速フェーズ）・
    止まるための制動が要る所（実効停止余裕15m以下）・駅の制動パターンまで力行の余地が CFG.NORMAL_LATE_ROOM_S 秒未満の所（力行してすぐ制動になる）。
    """
    if _f(raw, "is_dwelling") >= 0.5:
        return None
    mode = _mode_of(raw, mode)
    if _effective_mode(raw, mode) != "normal":
        return None
    phase = _s(raw, "phase")
    if not (phase.startswith("巡航") or phase.startswith("次駅への減速")):
        return None
    speed, v_std = _f(raw, "current_speed"), _f(raw, "v_std")
    under = v_std - speed
    # 【2026-12-17 t34】東西線は 1km/h（CFG.normal_late_under_kmh）で、v_std をどれだけ下回るかも判断した時点（1歩前）の速度で見る。
    # 1歩進めたあとの速度で見ると、1秒の力行（約 +2〜3km/h）で 1km/h のしきい値を越え、力行の行だけがほかの規則（下り勾配での力行 0.3 など）で
    # 評価されて、惰行 0.4 ＞ 力行 0.3 のまま早めの惰行が直らなかった（定刻に遅れる見込み〔late〕は v20 から判断した時点で見ている）
    u_judge = (v_std - pre_step_speed(raw)) if CFG.T34_V19_TIGHT else under
    if u_judge < CFG.normal_late_under_kmh() or under >= CFG.V_STD_UNDER_TOL:
        return None
    if waiting_at_limit(raw) or restart_after_clear(raw) or _f(raw, "delta_stop_eff", 1e9) <= 15.0:
        return None
    # 【2026-11-05】評価の順（_evaluate_running_base）で先に当たる局面では当てない。特徴量（normal_late_rule）・プロンプトの欄・矛盾の判定が
    # この関数を見るので、先に当たる規則があるのに「当たる」としていた（v19 の評価用データの 02 で345行中44行が先行の停車延長後の再加速〔値が確定〕）
    if phase.startswith("巡航") and speed < 5.0 and _f(raw, "dist_to_next_station") > 30.0 and _f(raw, "signal_speed") > 5.0:
        return None                                      # ちんたら運転の再加速（0.9）が先
    if phase.startswith("巡航") and std_accel_case(raw, "normal") is not None:
        return None                                      # 標準運転曲線の加速区間（v7）が先
    if (forecast_case(raw) is not None or approach_case(raw) is not None or overstay_crawl_case(raw) is not None
            or after_overstay_reaccel_case(raw) is not None or signal_follow_case(raw) is not None):
        return None                                      # 値が確定の局面（見込みの帯・駅接近の目安・這う・停車延長後の再加速・【v20】信号に従う）が先
    tgt = normal_late_target(raw)
    # 【2026-11-05 v20】判断の時点（1歩前）から惰行を続けたときの見込みで判定する（v19 は記録の値〔1歩後〕で、選んだノッチで値が変わった。
    # 案C と境目がずれて、同じ状態の惰行の行は v19・力行の行は案C に当たり、1〜2秒の往復が得になった）
    late = projected_coast_delay_pre(raw) - tgt
    if late < CFG.normal_late_coast_s():                 # 【t34】東西線は 1秒
        return None
    if late <= CFG.BALANCE_SLACK_S + 1e-9 and balance_case(raw, mode) is not None:
        return None                                      # 【v20】境目（ちょうど3秒）では後続を考えた案C が先
    room_s = CFG.normal_late_room_s()                    # 【t34】東西線は 8秒
    room, _d = power_room(raw, max_s=room_s)
    if room < room_s:
        return None
    reach = not (_f(raw, "coast_reachable") < 0.5 and _f(raw, "dist_to_next_station") > 400.0)
    base = f"目標の着時刻（定刻＋{tgt:.0f}秒）" if tgt > 0.0 else "定刻"
    late_txt = "駅に届かない" if late == float("inf") else f"{late:.0f}秒遅れる"
    return (f"通常運転で定刻に遅れそうなときの惰行（この操作の前の時点から惰行を続けると次駅に{base}から{late_txt}見込み・"
            + (f"この操作の前の時点で v_std より {u_judge:.1f}km/h 遅い）" if CFG.T34_V19_TIGHT else f"v_std より {under:.1f}km/h 遅い）"),
            {"力行": 0.9, "惰行": 0.4 if reach else 0.2, "制動": 0.1})


def balance_case(raw, mode=None):
    """後続がいるときは、到着間隔がそろう着時刻より早く着かない（局面の名前, {"力行","惰行","制動": 値}）。当たらなければ None。

    【2026-11-05 v20・利用者の判断（案C）】「後続列車がいる場合は到着間隔を一定に保ちたい」「先行が定時通り発車した場合、後続との間隔を一定に
    保てるのであれば、標準運転曲線程度まで加速して駅へ向かう動作も評価したい」。後続がいて、到着間隔がそろう着時刻（定刻＋目標の遅れ。
    目標の遅れ＝max(0, 自列車の遅れ − 乖離÷2)・v18 の rf.recovery_target_delay）が定刻より CFG.BALANCE_MIN_TARGET_S 秒以上遅いとき、
    判断の時点（1歩前。projected_coast_delay_pre）から惰行を続けても目標の着時刻から CFG.BALANCE_SLACK_S 秒以上は遅れない見込みなら、
    惰行0.9・力行0.3・制動0.2（目標より早く着かないよう惰行で間隔を均す。v_std より遅いことを理由に惰行を減点しない）。
    惰行を続けると CFG.BALANCE_SLACK_S 秒以上遅れるなら当たらない（v19 の
    normal_late_coast_case が目標の着時刻に対して力行で戻す）。遅延回復モードの「今惰行しても目標の着時刻に着ける見込み（加速は不要）」（v18）を
    通常運転・間隔調整モードに広げたもの。
    当てないところ: 停車中・駅出発直後・停車完了・駅間停車防止モード（団子運転の帯など）・遅延回復モード（v18 の規則）・先行待ち・信号開通後の再加速・
    止まるための制動（実効停止余裕15m以下）・値が確定の局面（信号に従う〔案B〕・団子運転の帯・先行の停車延長で這う）。
    先行の発車後の再加速（v13）より先に当てる（再加速の規則の範囲は「先行が発車して自列車が v_std より8km/h 以上遅い」まで広く、
    後に当てると、1歩先の行が惰行なら再加速〔惰行0.2〕・力行なら案C〔力行0.3〕と別の規則で評価され、短い力行が得になった）。
    ノコギリ運転の上限と継続の加点は通常どおり当てる。
    """
    if _f(raw, "is_dwelling") >= 0.5:
        return None
    if rf.extract_backward_info(_s(raw, "backward_info"))[0] < 0.5:
        return None
    phase = _s(raw, "phase")
    if not (phase.startswith("巡航") or phase.startswith("次駅への減速")):
        return None
    mode = _mode_of(raw, mode)
    if _effective_mode(raw, mode) not in ("normal", "spacing"):
        return None
    if rf.daytime_run_target() in ("0", "rec") and rf.is_daytime(raw):
        return None                      # 【2026-12-04 日中の規則の下書き】日中は惰行で到着間隔を均さない（間隔の調整は駅で行う）
    if rf.t33_front_open(raw):
        return None                      # 【2026-12-17 t33】東西線は、後ろが空いていても走行中は惰行で到着間隔を均さない（間隔の調整は駅で行う）
    if waiting_at_limit(raw) or restart_after_clear(raw) or _f(raw, "delta_stop_eff", 1e9) <= 15.0:
        return None
    tgt = rf.recovery_target_delay(raw)
    if tgt < CFG.BALANCE_MIN_TARGET_S:
        return None
    if signal_follow_case(raw) is not None or forecast_case(raw) is not None or overstay_crawl_case(raw) is not None:
        return None
    pcd = projected_coast_delay_pre(raw)       # 判断の時点（1歩前）から惰行を続けたときの見込み（3ノッチの行で同じ値）
    late = pcd - tgt
    if not (late <= CFG.BALANCE_SLACK_S):
        return None
    when = f"{-late:.0f}秒早く" if late < -0.5 else ("ちょうど" if late <= 0.5 else f"{late:.0f}秒遅れて")
    return (f"後続がいて、到着間隔がそろう着時刻（定刻＋{tgt:.0f}秒）より早く着かない（この操作の前の時点から惰行を続けると、目標の着時刻に{when}着く見込み。"
            f"惰行で間隔を均す）", {"力行": 0.3, "惰行": 0.9, "制動": 0.2})


# =============================================================================
# 【2026-10-28（v14）利用者の判断】次駅への減速フェーズの「減速しすぎ」を当てる範囲（案2）
# =============================================================================
# 間隔調整・乖離が正（後ろが詰まっている）の巡航で、v_std をこれより多く下回ったら力行で戻す（通常運転の「標準より遅い」と同じ値）
SPACING_POS_SLOW_KMH = 5.0
_UNSET = object()


def overslow_core(raw, mode):
    """次駅への減速フェーズで「減速しすぎ」（力行0.40・惰行0.15・制動0.05）の条件に当たるか。値が確定の局面の除外は overslow_case。

    駅まで FINAL_APPROACH_M 超・v_std より V_STD_UNDER_TOL 以上遅く、駅間停車防止モードが成立していないとき
    （指令の当該駅が2駅以上先なら通常運転として扱う＝_effective_mode。プロンプトの算出済みの欄と同じ）。
    【2026-10-28 v14・利用者の判断（案2）】v13 までは間隔調整モードも除外していた（2026-09-29〜）。乖離の向きを見ておらず、
    後続がすぐ後ろにいる（乖離が正）のに駅手前を5〜9km/h で這う惰行に0.95が付き、DQN（20261027021528_split）が区間1の
    駅手前を約200秒這って稼いだ（設計メモ §10.63）。後ろが空いている（乖離が負）ときも、駅手前を這って待つより次駅で停車を
    延ばす方がよい（プロンプトの間隔調整の節）。除外は先行が塞いでいる局面（駅間停車防止）だけにする。
    """
    if not _s(raw, "phase").startswith("次駅への減速"):
        return False
    if _effective_mode(raw, mode) == "anti_mid_stop":
        return False
    return (_f(raw, "dist_to_next_station") > CFG.FINAL_APPROACH_M
            and _f(raw, "v_std") - _f(raw, "current_speed") >= CFG.V_STD_UNDER_TOL)


def overslow_case(raw, mode=None, crawl=_UNSET, reac=_UNSET):
    """「減速しすぎ」が実際に当たる状態か（2026-10-28 v14）。プロンプトの算出済みの欄・特徴量 overslow_rule・矛盾の判定が共有する。

    停車中と、値が確定の局面（先行待ち・先行の停車延長で這う・停車延長後の再加速・信号開通後の再加速）は、
    _evaluate_running_base で先に値が決まるので当たらない。crawl・reac は計算済みなら渡す
    （overstay_crawl_case・after_overstay_reaccel_case の結果。None は「当たらない」）。
    即0.0ルール（信号の超過・止まれない）はノッチで決まるので、ここでは見ない。
    """
    if _f(raw, "is_dwelling") >= 0.5:
        return False
    mode = _mode_of(raw, mode)
    if mode == "hold_at_station" or not overslow_core(raw, mode):
        return False
    if waiting_at_limit(raw):
        return False
    if (overstay_crawl_case(raw) if crawl is _UNSET else crawl) is not None:
        return False
    if (after_overstay_reaccel_case(raw) if reac is _UNSET else reac) is not None:
        return False
    speed, dist, signal = _f(raw, "current_speed"), _f(raw, "dist_to_next_station"), _f(raw, "signal_speed")
    if speed < 5.0 and dist > 30.0 and signal > 5.0 and restart_after_clear(raw):
        return False
    # 【v20】信号に従う（案B）・後続がいて到着間隔がそろう着時刻より早く着かない（案C）が先に当たる
    if signal_follow_case(raw) is not None or forecast_case(raw) is not None or balance_case(raw, mode) is not None:
        return False
    return True


def _pick(vals, notch):
    return vals["力行"] if notch == "力行（加速）中" else (vals["惰行"] if notch == "惰行中" else vals["制動"])


SAW_SWITCH_HOLD_S = 1.0     # 【v18】この秒数以下の継続＝この歩で切り替えた（精密停止の0.1秒刻みでは、切り替えてから1秒のあいだ）


def sawtooth_cap(raw):
    """ノコギリ運転の上限（プロンプトの「# ノコギリ運転」と Step9 と1対1。当たらなければ 1.0）。

    【2026-10-11】以前は巡航の経路の中だけで判定しており、減速フェーズ・駅間停車防止・間隔調整では
    先に値を返して上限が当たらなかった。また合理的理由の一覧のうち「信号現示の低下への対応」
    「駅手前100m以内・低速での制動⇔惰行（停止位置の調整）」が無く、プロンプトと食い違っていた。
    """
    phase = _s(raw, "phase")
    # 【2026-10-21 利用者の判断】信号開通後の再加速（restart_after_clear）も先行待ちと同じく上限を当てない。先行の発車直後は
    # 停止限界の先読みで力行が続けられず惰行を挟むことがあり、それは運転操作の失敗ではない。上限を当てると LLM が当てたり
    # 当てなかったりして、同じ行のラベルが 0.2 と 0.9 に割れた（設計メモ §10.43）。当てなくても収益の並びは変わらない
    # 【2026-10-26 v13】先行が停車を延ばしたあと発車した直後の再加速も値を確定にしたので当てない（after_overstay_reaccel_case）
    # 【2026-10-30 v16】這う規則（v11）の局面でも、駅間停車の見込みの規則が当たる（そちらが優先し、ノコギリ運転の上限はそのまま当てる）なら除外しない
    if (_f(raw, "is_dwelling") >= 0.5 or phase.startswith("駅停車完了") or phase.startswith("駅出発直後")
            or waiting_at_limit(raw) or restart_after_clear(raw)
            or (overstay_crawl_case(raw) is not None and forecast_case(raw) is None)
            or observed_delay_case(raw) is not None
            or after_overstay_reaccel_case(raw) is not None
            or signal_follow_case(raw) is not None       # 【v20】信号に従う（案B）も値を確定
            or limit_guard_case(raw) is not None or limit_over_case(raw) is not None):   # 【v27】制限速度を超えない制動・超過も値を確定
        return 1.0
    holding, prev_dur = _f(raw, "holding_time"), _f(raw, "prev_notch_duration")
    notch, prev = _s(raw, "current_notch")[:2], _s(raw, "prev_notch")[:2]
    # 【2026-11-04 v18・利用者の判断〔案2〕】上限は「5秒未満の相を終わらせて切り替えた歩」（今のノッチの継続が1秒以下）だけに当てる。
    # 短い相のあとでも、今のノッチを続ける歩には当てない（往復から抜け出す操作に、続けた1歩目から基準の値が付く）。v17 までは、短い相のあと
    # 次の相の最初の5秒間は続けても切り替えても上限で、1秒ごとの往復に入ると抜け出す操作にも報酬の差が無かった（設計メモ §10.73・§10.78）
    if holding > SAW_SWITCH_HOLD_S + 1e-6:
        return 1.0
    if not (holding < 5.0 and prev_dur < 5.0 and notch != prev and prev in ("力行", "惰行", "ブレ")):
        return 1.0
    speed, signal = _f(raw, "current_speed"), _f(raw, "signal_speed")
    # 【2026-11-05 v20・利用者の判断（案B）】信号現示の低下への対応は、減速する側の切り替え（力行→惰行・力行→制動・惰行→制動）だけ。
    # 信号の近くで制動のあと力行し直す（加速する側の切り替え）は合理的理由にしない（加速と減速の繰り返し）
    if signal > 0.0 and speed > signal - 2.0 and decel_switch(prev, notch):
        return 1.0                     # 信号現示の低下への対応
    if (_f(raw, "dist_to_next_station") <= 100.0 and speed < 25.0 and {notch, prev} == {"ブレ", "惰行"}):
        return 1.0                     # 駅手前の停止位置の調整（制動⇔惰行）
    if _f(raw, "power_accel") < 0.45 and "ブレ" not in (notch, prev):
        return 1.0                     # 急な上り勾配の 力行⇔惰行
    # 【2026-11-20 v25・利用者の判断】急な下り（−10‰ 以上）の抑速: 制限速度の手前から制限速度 −5km/h まで落とす制動と、そのあとの惰行
    # （制動で1〜2秒、惰行で十数秒の往復になる。制限速度 −5km/h より3km/h 遅いところまで〔1秒刻みの制動の行き過ぎ〕を含める）
    # 急な下りで制限速度 −5km/h 以上になって惰行に移る切り替え（力行→惰行）も含める（平坦で再力行した直後に急な下りへ入ったとき）
    if (notch in ("惰行", "ブレ") and speed >= _f(raw, "speed_limit") - CFG.STEEP_DOWN_MARGIN_KMH - 3.0
            and _steep_here_or_behind(raw)):
        return 1.0                     # 急な下りの抑速の 制動⇔惰行・力行→惰行（急な下りを出た直後の惰行も含む）
    # 【2026-11-24 v27】制限速度を超えないための制動と、そのあとの惰行（下り勾配・前方の制限の制動パターンの手前。上限−5km/h 以上）
    if limit_guard_switch(raw):
        return 1.0
    return 0.0 if prev_dur < 1.5 else (0.2 if prev_dur < 3.5 else 0.4)


def evaluate_running(raw, mode):
    """走行中の評価値。基準の値を求めてから、最後にノコギリ運転の上限を当てる（プロンプトの Step9）。"""
    return min(_evaluate_running_base(raw, mode), sawtooth_cap(raw))


def _evaluate_running_base(raw, mode):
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
    # 【2026-10-23 v12】後続のことを考えると遅れを取り戻す必要がない遅延回復は、通常運転として評価する（LLM が判断する局面の下書き）
    if mode == "delay_recovery" and recovery_unneeded_for_backward(raw):
        mode = "normal"
    # 【2026-12-17 t33】東西線は、後ろが空いていても走行中は間隔調整（遅く走る）をせず通常運転で評価する（行の mode 列が間隔調整でも）
    if mode == "spacing" and t33_spacing_to_normal(raw):
        mode = "normal"

    # --- 即reward0.0ルール（プロンプトの「# 即reward0.0ルール」と1対1。2026-10-09 v6）---
    # 信号現示を +2km/h 超えたら、ノッチに関わらず0.0（制動中でも0.0）
    if signal > 0.0 and speed > signal + 2.0:
        return 0.0
    # 止まるべき位置（駅。先行が次駅にいる間はCBTC停止限界）を越えることが確実
    if speed > 0.5 and ((not brake and delta_eff <= 0.0) or (brake and delta_eff < -5.0)):
        return 0.0
    # 先行列車の最後尾まで40m未満（＝CBTC停止限界を10m以上越えた）
    f_exist, _fd, _fv = rf.extract_forward_info(_s(raw, "forward_info"))
    if f_exist >= 0.5 and _f(raw, "dist_to_stop_limit", 1e9) < -10.0:
        return 0.0

    # --- 現示・制限をわずかに超えている（+2km/h 以内）---
    # 【2026-11-24 v27・利用者の依頼】山形の行は、制限速度の超過も信号の超過（v20 案B）と同じ値（制動0.5・惰行0.2・力行0.0。limit_over_case）
    lo = limit_over_case(raw)
    if lo is not None:
        return _pick(lo[1], notch)
    # 東西線の行は v26 までと同じ（プロンプトには値が無い〔「超えてはならない」だけ〕。力行0.0・それ以外0.3〔質問中〕）。
    # 山形の行は、1歩の力行で＋0.5km/h を超えた行だけ（力行0.0。惰行・制動は判断した時点の速度で上の超過か下の limit_guard_case）
    if limit > 0.0 and speed > limit + 0.5 and (accel or not yamagata_row(raw)):
        return 0.0 if accel else 0.3
    if signal > 0.0 and speed > signal + 0.5:
        # 【2026-11-05 v20・利用者の判断（案B）】信号を超えたら制動で信号に従う（制動0.5・惰行0.2・力行0.0。v19 までは惰行と制動が同じ0.3）
        return 0.0 if accel else (0.5 if brake else 0.2)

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

    # --- 【2026-11-20 東西線 T1】ATC の現示を超えないための制動（どのモード・フェーズでも。東西線の行だけ）---
    t1 = atc_brake_case(raw)
    if t1 is not None:
        return _pick(t1[1], notch)
    # --- 【2026-11-24 v27・利用者の依頼】制限速度を超えないための制動（山形の行。どのモード・フェーズでも・値は確定）---
    # 惰行のまま1秒進むと制限速度（前方の制限の制動パターン）を超える下り勾配・パターンの手前は、制動0.9・惰行0.3・力行0.0
    lg = limit_guard_case(raw)
    if lg is not None:
        return _pick(lg[1], notch)

    # --- 先行を待って停止限界の手前で止まっている（どのモードでも中立）---
    # 【2026-10-09 v6】止まって待つしかない局面なので、どのノッチも0.5（プロンプトの
    # 「先行を待って駅間で止まっている状態」と1対1）。以前は信号が開いているとみなして下の
    # ちんたら運転の分岐（力行0.9・他0.05）に入っていた（LLM は惰行を0.2と採点・236行）
    if waiting_at_limit(raw):
        return 0.5

    # --- 【2026-10-30（v16）利用者の判断】駅間停車の見込みの規則（値は確定。v11 の這う規則・v13 の再加速・モードの表より優先）---
    # 先行が次駅を塞いでいて、【v20】所定の停車（延びを観測したら観測した延びを含む。v19 までは突発的な遅延の上限30秒まで延びたら）で
    # 標準運転では駅間で止められる見込み → 団子運転の帯の上端を
    # 止められない速度の上限で抑える（上限を超えていて惰行で落とせなければ制動）。どの速度でも止められるなら惰行で停止限界へ近づく
    # --- 【2026-11-05（v20）利用者の判断（案B）】信号（CBTC）が先行で下がっているときは信号に従って減速し、信号の近くでは力行し直さない（値は確定）---
    sg = signal_follow_case(raw)
    if sg is not None:
        return _pick(sg[1], notch)
    # 【2026-11-14 v22】駅間停車防止と遅延回復が重なる局面で遅延回復を選んだ行は、帯を当てず遅延回復の表で評価する（overlap_recovery_chosen）
    fc = None if overlap_recovery_chosen(raw, mode) else forecast_case(raw)
    if fc is not None:
        return _pick(fc[1], notch)

    # --- 【2026-10-22（v11）利用者の判断】先行が次駅で標準停車を過ぎても止まっている（突発的な停車延長）---
    # 加速をやめて惰行し、5km/h以下に落ちたら目安の速度まで力行して這って近づく（値は確定。下のちんたら運転・減速しすぎ・モードの規則は当てない）
    crawl = overstay_crawl_case(raw)
    if crawl is not None:
        return _pick(crawl[1], notch)
    # 【2026-10-26（v13）利用者の判断】先行が停車を延ばしたあと発車した直後は、目安の速度（40〜50km/h 程度。駅が近ければ低く）まで加速して
    # 駅に向かう（値は確定。間隔調整の前詰まり・減速しすぎ・モードの表は当てない）。v12 までは LLM が判断する局面で、ここは
    # 「制動まで POWER_ROOM_OK_S 秒以上あれば力行0.9・惰行0.5、なければ力行0.4・惰行0.85」の目安だった。
    # 止まるための制動が要る局面（実効停止余裕15m以下）は減速フェーズの表のまま
    # 【v20】先行の発車後の駅接近の目安（approach_case）とは当たる局面が重ならない（後続を考える目安が当たるときは再加速を当てない。departed_backward_override）
    # 【2026-11-05（v20）利用者の判断（案C）】後続がいるときは、到着間隔がそろう着時刻（定刻＋目標の遅れ）より早く着かない（惰行で間隔を均す）。
    # 停車延長後の再加速（v13）・駅接近の目安（v16）・前詰まりの目安（v15）・減速しすぎ（v14）・定刻に遅れそうなときの惰行（v19）・モードの表より先に当てる
    bal = balance_case(raw, mode)
    if bal is not None:
        return _pick(bal[1], notch)
    reac = after_overstay_reaccel_case(raw)
    if reac is not None:
        return _pick(reac[1], notch)
    # 先行が次駅を発車したあと、後続がいて乖離が −45〜0秒なら、駅接近時（600m 以内）は 30〜40km/h 出ていれば加速しなくてよい
    ap = approach_case(raw)
    if ap is not None:
        return _pick(ap[1], notch)

    # --- ちんたら運転（極低速での惰性走行）は明確に減点する ---
    # 現示が開いているのに数km/hで這って進むのは、時間・エネルギーの両面で最悪であり、
    # 環境側の停滞検出でエピソードが打ち切られる領域でもある。
    # 「信号待ちから復帰したら速やかに加速する」という挙動をここで作る。
    if speed < 5.0 and dist > 30.0 and signal > 5.0:
        # 【2026-10-12 利用者の判断】次駅への減速フェーズでは、先行の発車で信号が開通した直後の再加速だけをここで評価する。
        # 先行がいない（またはとうに先にいる）のに駅手前を這っているのは制動開始点の誤りなので、力行も含めて
        # 下の減速フェーズの規則（減速しすぎ：力行0.40・惰行0.15・制動0.05）で評価する。次駅に停車中の先行の
        # 停止限界へ這って近づいている行も、プロンプトどおり減速フェーズの規則（実効停止余裕の表）で評価する
        if restart_after_clear(raw) or phase != "次駅への減速フェーズ（駅手前400m以内）":
            return 0.9 if accel else 0.05

    # --- 次駅への減速フェーズ ---
    if phase == "次駅への減速フェーズ（駅手前400m以内）":
        # 【最初に判定】標準運転曲線を大きく下回っている＝減速しすぎ。
        # delta_stop に余裕があるからと惰行を高評価にしてはならない
        # （DQN実測で駅47m手前・v_std比 −18km/h の惰行に旧基準が0.9を付けていた）。
        # 【2026-09-29】駅間停車防止で**意図的に**速度を落としている局面は除外する。
        # ここで力行を高評価にすると、先行が塞いでいる間ノコギリ運転になる。
        # 【2026-10-28 v14・利用者の判断】間隔調整モードは除外しない（v13 までは除外していた。overslow_core のコメント）
        if overslow_core(raw, mode):
            # 【2026-09-14】プロンプトの配点改訂に同期。旧 0.4/0.25/0.1 は幅が狭く、
            # 実ラベルが 力行0.345 / 惰行0.395 / 制動0.255 と順序まで逆転していた。
            if brake:
                return 0.05          # 【2026-10-09 v6】0.05刻みに合わせて 0.02 → 0.05
            return 0.40 if accel else 0.15
        # 【2026-11-04 v19・利用者の判断】通常運転で、今惰行すると次駅に定刻から3秒以上遅れる見込みのまま v_std を2km/h 以上下回っているなら、
        # 惰行は早すぎる惰行（0.4）・力行で v_std まで戻す（0.9）。駅の制動パターンまで力行の余地が15秒未満の所では当てない（下の表のまま）
        nl = normal_late_coast_case(raw, mode)
        if nl is not None:
            return _pick(nl[1], notch)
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
        sfs = _f(raw, "signal_free_speed", None)      # 空欄・NaN は「なし」
        if sfs is None:
            # 【2026-10-09 v6】どんな速度でも現示に当たる＝停止限界の手前で止まることは避けられない。
            # 早めの惰行で速度を落としながら停止限界へ向かうのが正しい（プロンプトと1対1）。
            # 以前は「駅に留まるべき局面」として制動・惰行0.7／力行0.1だった。
            # 後ろが詰まっている（乖離が正）なら、前へ詰める力行・惰行を減点しない（間隔調整の「乖離が正」と同じ値）
            hdev = _f(raw, "headway_deviation")
            if "後続列車なし" not in _s(raw, "backward_info") and hdev >= CFG.SPACING_DEVIATION_S:
                if brake and delta_eff > 60.0:
                    return 0.15
                if accel:
                    return 0.85 if speed < v_std else 0.4
                return 0.7
            if accel:
                return 0.1
            if coast:
                return 0.85
            return 0.3 if delta_eff > 60.0 else 0.85   # 制動: 余裕が60m超なら早すぎ（上限0.3）、以内は制動開始点
        margin = speed - sfs
        if speed <= 0.5 and dist > 20.0:
            return 0.5          # 既に機外停車している。ノッチ操作を責めても仕方ないので中立
        # 【2026-12-15 t32（東西線だけ）】急な下りで上限より遅いときは、惰行でも速度が上がるので力行しない
        t32a = t32_anti_down_case(raw, mode)
        if t32a is not None:
            return _pick(t32a[1], notch)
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
        # 【2026-10-29 v15・利用者の判断】前が詰まっているとき、駅を出たあとは目安の速度（40km/h 程度）まで加速してから惰行で間隔を
        # 調整し、下限まで落ちたら力行し直す（v26: 惰行で駅に届くかによらない。先行が所定の停車時間を過ぎても止まっていればその時点で惰行）。
        # 値は目安（LLM が状況に応じて調整してよい）。下の「惰行で駅に届かなければ力行0.85」は、この局面では目安の速度を超えて加速する理由にしない
        if dev < 0.0:
            sf = spacing_front_case(raw, mode)
            if sf is not None:
                return _pick(sf[1], notch)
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
        # 【2026-10-28 v14・利用者の判断】v_std を SPACING_POS_SLOW_KMH より多く下回っていたら、通常運転と同じく力行で戻す（惰行0.3）。
        # v13 までは v_std よりどれだけ遅くても惰行0.7で、プロンプトの「駅間を20〜30km/h でちんたら走るのは駅に留まるより悪い」と
        # 食い違っていた（LLM はこの局面の惰行を平均0.13と付けている）
        if v_std - speed > SPACING_POS_SLOW_KMH and not brake:
            return 0.85 if accel else 0.3
        if accel:
            return 0.85 if speed < v_std else 0.4
        return 0.7

    # --- 【2026-10-06】速すぎの上限（通常運転・プロンプトの「速すぎの上限」と1対1）---
    over_now = speed - v_std

    def _over_cap():
        return over_table_cap(speed, v_std, notch)

    # --- 出発直後の加速フェーズ ---
    # 出発直後には「速すぎの上限」を当てない。駅の数m手前に止まってから発車すると、駅より手前では
    # v_std が0なので、正しい加速まで「速すぎ」と判定してしまう（実測: 変換由来の行で v_std=0・速度8〜18km/h）。
    if phase == "駅出発直後の加速フェーズ（20秒以内）":
        t2d = std_notch_departure_case(raw, mode)     # 【2026-11-20 東西線 T2（発車直後）】東西線の行だけ
        if t2d is not None:
            return _pick(t2d, notch)
        if accel:
            return 0.95 if speed < min(required, v_std) + 5.0 else 0.4
        return 0.3

    steep_up = (p_acc < 0.45)

    def _base():
        """ノコギリの上限を当てる前の値。"""
        # --- 標準運転曲線を大きく上回る加速は、遅延回復でも勾配でも減点する ---
        # 【2026-10-09 v6】通常運転の巡航は「速すぎの段階的な上限」（+10km/h 以上の行も含む）が受け持つ。
        # 以前はこの分岐が先に返して惰行0.85になり、プロンプトの表（惰行0.5）と食い違っていた
        # （LLM は表に従っている: 該当26行の平均 0.43）
        # 【2026-10-13 v7】遅延回復は制限速度ぎりぎりまで使うので当てない（下の delay_recovery_case が受け持つ）
        if (over >= CFG.V_STD_OVER_TOL and not (mode == "normal" and phase.startswith("巡航"))
                and mode != "delay_recovery"):
            return 0.2 if accel else 0.85
        # --- 上り勾配で力行しても伸びない局面は、力行継続が正しい ---
        # 【2026-10-09 v6】通常運転では v_std を上回っていない場合に限る（v_std を上回ったら段階表が優先。
        # LLM は通常運転・急勾配・+2〜+5km/h の力行を段階表どおり平均 0.16 と採点している）。
        # 遅延回復はプロンプトが「勾配への対応を優先」としているので、従来どおり +5km/h 未満まで当てる
        # （LLM は +5km/h 未満の該当行を平均 0.87、+5〜+10km/h を表どおり 0.65 と採点している）
        steep_cap = 0.0 if mode == "normal" else CFG.V_STD_OVER_CAP
        if steep_up and accel and speed < required - 1.0 and over < steep_cap and mode != "delay_recovery":
            return 0.9

        cruise_normal = (mode == "normal" and phase.startswith("巡航"))
        # 【2026-11-20 東西線 T2】標準運転曲線のノッチ（v7 の加速区間を全区間に広げたもの。東西線の行だけ）
        t2 = std_notch_case(raw, mode)
        if t2 is not None:
            return _pick(t2, notch)
        # 【2026-10-13 v7】標準運転曲線の加速区間（定速保持を想定した下の規則より先に当てる）
        acc = std_accel_case(raw, mode)
        if acc is not None:
            return _pick(acc, notch)
        # 【2026-11-04 v19・利用者の判断】通常運転で定刻に遅れそうなときの惰行（下の「下り勾配での力行」「v_std の近くの惰行」より先に当てる）
        nl = normal_late_coast_case(raw, mode)
        if nl is not None:
            return _pick(nl[1], notch)
        # 【2026-10-09 v6】下り勾配（惰行しても速度が上がる）では、定速保持の力行にも「少し上回ったときの力行」にも
        # 当たらない。惰行で速度が戻るので力行は不要（減点）。v_std を5km/h以上下回っているときだけ、
        # 遅れを戻す力行として妥当（下の通常運転の分岐で0.85）。以前は定速保持の0.9が付いていた
        # （LLM は該当7行を 0.0×3・0.9×2 と割れて採点していた）
        if cruise_normal and accel and c_acc > 0.0 and -5.0 < over_now < CFG.V_STD_OVER_GRADE_START:
            return 0.3
        # 【2026-10-07 v5】定速保持の力行（巡航で v_std をわずかに下回るときの力行）は、惰行の継続と同じく高く評価する
        # （プロンプトの「定速保持の力行」と1対1）
        if cruise_normal and accel and -CFG.V_STD_OVER_GRADE_START <= over_now < 0.0:
            return 0.9
        # 【2026-10-09 v6】v_std を少し上回ったとき（0〜+2km/h）の力行。各ノッチを5秒保つ規則があるので、
        # v_std を下回ってから入れた力行が5秒のあいだに v_std を超えるのは正常（平坦なら5秒で約+4km/h）。
        # 入れてから5秒未満なら定速保持の続き、5秒以上なら入れっぱなし（以前はプロンプトに値が無く、
        # 該当218行のラベルが0.0〜1.0に散らばっていた）
        if cruise_normal and accel and 0.0 <= over_now < CFG.V_STD_OVER_GRADE_START:
            return 0.8 if holding < 5.0 else 0.4

        # 速すぎの上限（巡航のみ）
        if cruise_normal and over_now >= CFG.V_STD_OVER_GRADE_START:
            return _over_cap()

        # --- 惰行で駅に届かない（上り勾配で失速する）局面での惰行は減点 ---
        if coast and not coast_ok and dist > 400.0:
            return 0.2

        # --- 巡航・遅延回復 ---
        dev = speed - v_std
        if mode == "delay_recovery":
            # 【2026-10-13 v7・利用者の判断】制限速度ぎりぎりまで使い、落ちてきたら再力行、定刻に着ける見込みなら加速しない。
            # 以前は「v_std を上回ってまで加速しない（v_std 以上は力行・惰行とも0.6）」だった
            return _pick(delay_recovery_case(raw)[1], notch)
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

    over = speed - v_std
    return _base()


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
    # 【2026-10-30 v16】v15 までの行（学習データ・評価用CSV）は v16 の形に直す（fc_* の列を計算し、現示回避速度を見込みの上限に置き換える）
    import stop_forecast_ymulti as SF
    SF.upgrade_row_v16(raw)
    # 【2026-10-23 v12】この操作のあとエピソードが失敗で終わる行は LLM が評価する（下書きは FAIL_RULE_VALUE）。
    # ほかのどのノッチでも避けられなかった失敗（評価用CSVを作るときだけ分かる）は、その操作自体を通常どおり評価する
    if failed_end(raw) and _s(raw, "fail_avoidable") != "避けられなかった":
        return CFG.FAIL_RULE_VALUE
    mode = _mode_of(raw, mode)
    if mode == "hold_at_station":
        return evaluate_hold_at_station(raw)   # 停車中の発車判断に継続加点は適用しない
    value = evaluate_running(raw, mode)
    if value <= 0.0:
        return 0.0                     # 即0.0ルールに当たった行は加点しない
    if waiting_at_limit(raw):
        return value                   # 先行を待って止まっている状態は中立のまま（加点しない）
    if restart_after_clear(raw):
        return value                   # 【2026-10-21】信号開通後の再加速も値を確定（加点しない）
    if overstay_crawl_case(raw) is not None:
        return value                   # 【2026-10-22 v11】先行の停車延長中の惰行・這って近づく運転も値を確定（加点しない）
    if observed_delay_case(raw) is not None:
        return value                   # 【2026-11-02 v17】帯の中で先行の突発的な遅延を観測したあとの惰行・這う運転も値を確定（加点しない）
    if after_overstay_reaccel_case(raw) is not None:
        return value                   # 【2026-10-26 v13】先行が停車を延ばしたあと発車した直後の再加速も値を確定（加点しない）
    if signal_follow_case(raw) is not None:
        return value                   # 【2026-11-05 v20】信号に従って減速する（案B）も値を確定（加点しない）
    if limit_guard_case(raw) is not None or limit_over_case(raw) is not None:
        return value                   # 【2026-11-24 v27】制限速度を超えないための制動・制限速度の超過も値を確定（加点しない）
    v = min(1.0, value + _hold_bonus(raw, value))
    # 【2026-10-09 v6】継続の加点を足しても上限（速すぎの段階表）は超えない（プロンプトの Step9）。
    # 以前は上限0.8の惰行が15秒続くと0.9になっていた。ノコギリ運転の上限は、加点の条件（継続5秒以上）と
    # 両立しないので、ここで当てるのは段階表だけでよい
    if _effective_mode(raw, mode) == "normal" and _s(raw, "phase").startswith("巡航"):
        speed, v_std = _f(raw, "current_speed"), _f(raw, "v_std")
        if speed - v_std >= CFG.V_STD_OVER_GRADE_START:
            v = min(v, over_table_cap(speed, v_std, _s(raw, "current_notch")))
    return v
