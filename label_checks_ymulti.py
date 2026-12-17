# -*- coding: utf-8 -*-
"""
LLMラベルが**プロンプトの明示的な数値の規則と食い違っている行**（矛盾したラベル）を判定する
（2026-10-09・プロンプト v6・設計メモ §10.30）。

学習データの作り直し（refresh_train_data_ymulti.py）が毎回これを当て、当たった行を学習から外して
`train_reward_csv_direct_Yamagata_退避/` に理由つきで書き出す（作り直しのたびに元の評価済みファイルから
読み直すので、退避は作り直しの中で行わないと次の作り直しで元に戻ってしまう）。

**前提: 基準が変わった行（prompt_versions_ymulti.outdated_mask）を先に除いておくこと。**
残った行は、評価したときの世代の規則と v6 の規則が同じなので、v6 の数値で判定してよい。

判定するのは、プロンプトが数値で決めている規則だけ（「高評価」「減点」など数値の無い語は判定しない）。
LLMの評価には揺らぎ（同じ行を2回評価したときの差 σ=0.117・実験04）があるので、許容幅を持たせ、
規則の値から大きく外れた行だけを矛盾とする。

    即0.0            即reward0.0ルールに当たるのに reward が0でない
    ノコギリ          合理的理由に当たらないノコギリ運転で、上限（直前の保持 1.5秒未満0.0・3.5秒未満0.3・5秒未満0.5）を大きく超える
    急勾配            急な上り勾配の制動を含まない力行⇔惰行（減点しない規則）なのに大きく減点している
    停止位置の調整     駅手前100m以内・25km/h未満の制動⇔惰行（除外の一覧にある）を、理由文でノコギリとして0.3未満にしている
    制動開始点        次駅への減速フェーズで実効停止余裕 −5〜15m の制動（規則は高評価）を0.3未満にしている
    先行待ち          停止限界の手前で先行を待って止まっている状態（どのノッチも0.5）なのに0.5から0.2を超えて外れる
    信号開通後の再加速  先行が次駅を発車して信号が開通した直後の再加速（力行0.9・惰行と制動0.05）から大きく外れる
    v_std＋0〜2の力行  巡航・通常運転で v_std を0〜+2km/h 上回る力行が、継続5秒未満なのに0.55未満・5秒以上なのに0.65超
                      （合理的理由に当たらないノコギリ・減速しすぎ〔駅間停車防止では当てない。v13 までは間隔調整も〕・信号の超過の行は除く）
    停車完了          停止位置誤差の段階評価（1.0/0.8/0.6/0.4/0.1）から大きく外れている（継続5秒未満の行）
    最低停車前        停車経過が最低停車時間に達していないのに 0.5 でない
    状況③            発車が高い／待機が低い（規則は 発車0.0〜0.1・待機0.9）
    早着中            ダイヤの発車時刻より前（状況③を除く）なのに発車が高い／待機が低い（規則は 発車0.1・待機0.9。2026-10-20 v8）
    状況①②（後続なし） 発車・待機が規則の値から大きく外れている
    減速しすぎ        上限0.4を大きく超える
    速すぎの段階表     通常運転の巡航で v_std を2km/h以上上回るのに、段階表の上限を大きく超える
    v_std＋10         v_std を10km/h以上上回っているのに力行が高い（力行は減点の規則）
    停車延長後の再加速  先行が停車を延ばしたあと発車した直後の再加速（目安の速度 40〜50km/h 程度まで。rule_reward_ymulti.after_overstay_reaccel_case
                      の確定値）から大きく外れる（2026-10-26 v13）
    間隔調整で遅い惰行  間隔調整で後ろが詰まっている（乖離が正）巡航で、v_std を5km/h より多く下回っているのに惰行が0.55を超える（2026-10-28 v14）
    信号に従う（v20）  信号（CBTC）が先行で下がっているときの「信号に従って減速する」（rule_reward_ymulti.signal_follow_case の確定値）から大きく外れる
    到着間隔（v20）    後続がいるときの「到着間隔がそろう着時刻より早く着かない」（rule_reward_ymulti.balance_case の確定値）から大きく外れる
                      （2026-11-05 v20。どちらも評価の順で先に当たる局面は、後の規則の判定から外す。ノコギリ運転の「信号現示の低下への対応」は
                      減速する側の切り替えだけ）
    前詰まりの目安（v28b） 前詰まりの加速の目安（v15。30〜40km/h）が当たる走行中の行で、規則（evaluate）と 0.5 より食い違う（2026-11-27 利用者の判断）

使い方:
    uv run python label_checks_ymulti.py                # 学習データ置き場の各ファイルで件数を数える（書き換えない）
"""
import glob
import os

import numpy as np
import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf

TOL = 0.25           # 規則の値からの許容幅（LLMの評価の揺らぎ σ=0.117 の約2倍）
SAW_HOLD = 5.0
SAW_SWITCH_HOLD = 1.0      # 【2026-11-04 v18〔案2〕】この秒数以下の継続＝この歩で切り替えた（rule_reward_ymulti.SAW_SWITCH_HOLD_S）
GRADE_POWER_ACCEL = 0.45
GRADE_MIN_PERMIL = 5.0     # 急な上り勾配の判定に勾配そのものの条件も付ける（高速で power_accel が下がるだけの平坦を除く）


def _n(d, c, default=np.nan):
    return pd.to_numeric(d[c], errors="coerce") if c in d.columns else pd.Series(default, index=d.index)


def contradiction_parts(d):
    """矛盾したラベルを規則ごとのマスクで返す（{規則: マスク}）。"""
    r = _n(d, "reward")
    ok = r.between(0.0, 1.0)
    run = _n(d, "is_dwelling").fillna(0) < 0.5
    phase = d["phase"].astype(str)
    notch = d["current_notch"].astype(str)
    prevn = d["prev_notch"].astype(str)
    mode = d["mode"].astype(str)
    power, coast, brake = notch.str.startswith("力行"), notch.str.startswith("惰行"), notch.str.startswith("ブレーキ")
    spd, sig = _n(d, "current_speed"), _n(d, "signal_speed")
    dist = _n(d, "dist_to_next_station")
    eff = _n(d, "delta_stop_eff").fillna(_n(d, "delta_stop"))
    hold, prev = _n(d, "holding_time"), _n(d, "prev_notch_duration")
    over = spd - _n(d, "v_std")
    parts = {}

    # --- 即reward0.0ルール ---
    zero = run & ((spd > sig + 2.0) | ((spd > 0.5) & ~brake & (eff <= 0)) | ((spd > 0.5) & brake & (eff < -5))
                  | ((dist < -5.0) & (spd > 0.5)))
    parts["即0.0なのに0でない"] = ok & zero & (r > 0.05)

    # 停止限界の手前で先行を待って止まっている状態（どのノッチも0.5・ノコギリの上限は当てない）
    import rule_reward_ymulti as RR
    # 【2026-10-23 v12】後続列車がいて遅延回復が成立している行で LLM が normal を選んだ行は、通常運転として判定する
    # （プロンプトが「後続のことを考えて遅れを取り戻す必要がなければ normal」と認めている）。llm_mode が無い旧い行は従来どおり
    _recs_v12 = d.to_dict("records")
    llm_m = d["llm_mode"].astype(str) if "llm_mode" in d.columns else pd.Series("", index=d.index)
    llm_normal = (llm_m == "normal") & pd.Series([bool(RR.backward_recovery_choice(x)) for x in _recs_v12], index=d.index)
    mode = mode.where(~llm_normal, "normal")
    # 【2026-11-14 v22・利用者の判断】駅間停車防止と遅延回復が重なる局面（遅延回復の走りでは先行に追いつくが標準運転では追いつかない・
    # stop_forecast_ymulti.rec_overlap）で LLM が遅延回復を選んだ行は、遅延回復の表で判定する（団子運転の帯の判定は当てない）。
    # 駅間停車防止を選んだ行・llm_mode が無い行は、今までどおり帯で判定する
    import stop_forecast_ymulti as SF
    ovl = pd.Series([bool(rn and SF.rec_overlap(x)) for x, rn in zip(_recs_v12, run)], index=d.index)
    # 【2026-11-27 v29・利用者の判断】山形は重なる局面でも帯で判定する（遅れの取り戻しより駅間停車防止を優先。遅延回復は選べない）
    llm_rec = ovl & (llm_m == "delay_recovery") & (not RR.v29_overlap_band())
    mode = mode.where(~llm_rec, "delay_recovery")
    # 【2026-10-23 v12】この操作のあとエピソードが失敗で終わる行は「失敗で終わる操作」の節だけで判定する（ほかの規則より優先する）
    failed = pd.Series([bool(RR.failed_end(x)) for x in _recs_v12], index=d.index)
    avoid = (d["fail_avoidable"].astype(str) == "避けられた") if "fail_avoidable" in d.columns else pd.Series(False, index=d.index)
    wait = pd.Series([bool(RR.waiting_at_limit(x)) for x in d.to_dict("records")], index=d.index)
    # 先行の発車で信号が開通した直後の再加速（力行0.9・惰行と制動0.05。2026-10-12 の利用者の判断）
    restart = pd.Series([bool(RR.restart_after_clear(x)) for x in d.to_dict("records")], index=d.index)
    # 【2026-10-22 v11】先行が次駅で標準停車を過ぎても止まっている間の走行（惰行・這って近づく。確定値・ノコギリの上限は当てない）と、
    # 先行が停車を延ばしたあと発車した直後（LLM が判断する局面。減速しすぎ・遅延回復の判定は当てない）、指令で待つ駅停車（確定値）
    _recs0 = d.to_dict("records")
    crawl_case = [RR.overstay_crawl_case(x) for x in _recs0]
    crawl = pd.Series([c is not None for c in crawl_case], index=d.index)
    after = pd.Series([bool(RR.after_overstay_departure(x)) for x in _recs0], index=d.index)
    hold_wait = pd.Series([bool(RR.dispatch_hold_waiting(x)) for x in _recs0], index=d.index)
    # 【2026-10-26 v13】先行が停車を延ばしたあと発車した直後の再加速（目安の速度 40〜50km/h 程度まで。確定値・ノコギリの上限は当てない）
    reac_case = [RR.after_overstay_reaccel_case(x) if a else None for x, a in zip(_recs0, after)]
    reac = pd.Series([c is not None for c in reac_case], index=d.index)
    # 【2026-10-30 v16】駅間停車の見込みの規則・先行の発車後の駅接近の目安（確定値。ノコギリ運転の上限はそのまま当てる）。
    # 見込みの規則は v11 の這う規則より優先する（這う規則の局面でも、見込みの規則が当たればそちらの値で見る）
    fc_case = [RR.forecast_case(x) if (rn and not lr) else None for x, rn, lr in zip(_recs0, run, llm_rec)]
    fc_hit = pd.Series([c is not None for c in fc_case], index=d.index)
    ap_case = [RR.approach_case(x) if (rn and c is None) else None for x, rn, c in zip(_recs0, run, fc_case)]
    ap_hit = pd.Series([c is not None for c in ap_case], index=d.index)
    # 【2026-11-02 v17・利用者の判断】帯の中で先行の突発的な遅延を観測した行は、見込みの規則の中で這う規則の値（ノコギリ運転の上限は当てない）
    obs_hit = pd.Series([bool(rn and RR.observed_delay_case(x) is not None) for x, rn in zip(_recs0, run)], index=d.index)
    crawl = (crawl & ~fc_hit) | obs_hit
    # 【2026-11-05 v20・利用者の判断】信号（CBTC）に従って減速する（案B・確定値・ノコギリ運転の上限は当てない）と、後続がいるときは
    # 到着間隔がそろう着時刻より早く着かない（案C・確定値・ノコギリ運転の上限は当てる）。評価の順は 案B → 見込みの帯 → 這う → 案C → 再加速 → 駅接近の目安
    # → モードの規則なので、案B の行は帯・這う・再加速以降の判定から、案C の行は駅接近の目安以降の判定から外す
    sg_case = [RR.signal_follow_case(x) if rn else None for x, rn in zip(_recs0, run)]
    sg_hit = pd.Series([c is not None for c in sg_case], index=d.index)
    bal_case = [RR.balance_case(x, mode=m) if (rn and c is None) else None for x, m, rn, c in zip(_recs0, mode, run, sg_case)]
    bal_hit = pd.Series([c is not None for c in bal_case], index=d.index)
    fc_case = [None if s_ else c for c, s_ in zip(fc_case, sg_hit)]
    fc_hit = fc_hit & ~sg_hit
    ap_case = [None if (s_ or b_) else c for c, s_, b_ in zip(ap_case, sg_hit, bal_hit)]
    ap_hit = ap_hit & ~sg_hit & ~bal_hit
    crawl = crawl & ~sg_hit
    reac = reac & ~sg_hit
    # 【2026-11-24 v27・利用者の依頼】判断した時点で制限速度を超えていた・惰行のまま1秒進むと制限速度を超える（山形の行。確定値・ノコギリ運転の
    # 上限と継続の加点は当てない）。評価の順は 即0.0 → v27 → 案B → 見込みの帯 → … → モードの規則なので、v27 の行はほかの規則の判定から外し、v27 の値で見る
    v27_case = [(RR.limit_over_case(x) or RR.limit_guard_case(x)) if rn else None for x, rn in zip(_recs0, run)]
    v27_hit = pd.Series([c is not None for c in v27_case], index=d.index)
    sg_hit, bal_hit, fc_hit, ap_hit = sg_hit & ~v27_hit, bal_hit & ~v27_hit, fc_hit & ~v27_hit, ap_hit & ~v27_hit
    sg_case = [None if h else c for c, h in zip(sg_case, v27_hit)]
    crawl, reac = crawl & ~v27_hit, reac & ~v27_hit
    pre20 = sg_hit | bal_hit | v27_hit

    # --- ノコギリ運転（合理的理由の一覧に当たらない）---
    # 先行待ちの行は除く（2026-10-12 修正。止まる直前に短く切り替えた先行待ちの行で、規則どおりの0.5を
    # 「上限0.0を大きく超える」としていた。先行待ちの判定と両立せず、どの値を付けても矛盾になっていた）
    # 【2026-10-21】信号開通後の再加速の行も除く（利用者の判断で、この局面にはノコギリ運転の上限を当てない）
    saw_any = (run & (hold < SAW_HOLD) & (prev < SAW_HOLD) & ~phase.str.startswith("駅停車完了") & ~wait & ~restart & ~crawl
               & ~reac & ~sg_hit)
    # 【2026-11-04 v18・利用者の判断〔案2〕】ノコギリ運転の上限は「5秒未満の相を終わらせて切り替えた歩」（継続1秒以下）だけ。
    # 短い相のあとでも今のノッチを続けた歩には当てない（下の「続けた歩をノコギリとして減点」で、上限を当てて減点したラベルを外す）
    saw = saw_any & (hold <= SAW_SWITCH_HOLD + 1e-6)
    steep = ((_n(d, "power_accel") < GRADE_POWER_ACCEL) & (_n(d, "current_gradient") >= GRADE_MIN_PERMIL)
             & ~brake & ~prevn.str.startswith("ブレーキ"))
    # 駅手前100m以内・25km/h未満で除外になるのは**制動⇔惰行だけ**（プロンプトの「合理的理由の一覧」・
    # rule_reward_ymulti.sawtooth_cap と同じ。2026-10-11 修正。以前はノッチの組を見ずに除外しており、
    # 駅の数m手前の力行→制動〔規則どおりノコギリ〕に LLM が付けた0.0を「制動開始点の制動を大きく減点」としていた）
    bc = (brake & prevn.str.startswith("惰行")) | (coast & prevn.str.startswith("ブレーキ"))
    # 【2026-11-05 v20】信号現示の低下への対応は、減速する側の切り替え（力行→惰行・力行→制動・惰行→制動）だけ
    dsw = (prevn.str.startswith("力行") & (coast | brake)) | (prevn.str.startswith("惰行") & brake)
    # 【2026-11-20 v25・利用者の判断】急な下り（10‰ 以上の下り勾配）の抑速: 制動⇔惰行・力行→惰行（制動・惰行に移る切り替え）と、急な下りを
    # 出た直後の惰行（rule_reward_ymulti.sawtooth_cap と同じ。今か2秒前あたりの位置が急な下りで、制限速度 −5km/h より3km/h 遅いところまで）
    sdown = (pd.Series([bool(RR._steep_here_or_behind(x)) for x in d.to_dict("records")], index=d.index) & (coast | brake)
             & (spd >= _n(d, "speed_limit") - CFG.STEEP_DOWN_MARGIN_KMH - 3.0))
    # 【2026-11-24 v27・利用者の依頼】制限速度を超えないための制動と、そのあとの惰行（rule_reward_ymulti.limit_guard_switch）。
    # 制限速度を超えないための制動・制限速度の超過の行は値が確定で、ノコギリ運転の上限を当てない（limit_guard_case・limit_over_case。山形の行だけ）
    recs = d.to_dict("records")
    lguard = pd.Series([bool(RR.limit_guard_switch(x)) or RR.limit_guard_case(x) is not None or RR.limit_over_case(x) is not None
                        for x in recs], index=d.index)
    exempt = (phase.str.startswith("駅出発直後") | ((dist <= 100.0) & (spd < 25.0) & bc) | steep
              | ((spd > sig - 2.0) & dsw) | sdown | lguard)
    cap = np.where(prev < 1.5, 0.0, np.where(prev < 3.5, 0.3, 0.5))
    parts["ノコギリの上限を大きく超える"] = ok & saw & ~exempt & (r > cap + TOL)
    # 停止位置の調整（駅手前100m以内・25km/h未満の制動⇔惰行）を、理由文でノコギリとして大きく減点した行
    # （2026-10-09 の v6 の対比較で多発。除外の一覧にある切替なので、ノコギリを理由に下げるのは規則と矛盾する）
    reason = d["reason"].astype(str) if "reason" in d.columns else pd.Series("", index=d.index)
    # 急勾配の 力行⇔惰行 も、理由文がノコギリに触れている行だけを矛盾とする（2026-10-11 修正。以前は理由を見ずに
    # 0.3未満を全部矛盾にしており、v_std より遅いのに惰行した・惰行では届かない など正当な理由の減点まで外していた）
    parts["急勾配の力行⇔惰行を大きく減点"] = (ok & saw & steep & ~phase.str.startswith("駅出発直後") & (r < 0.3)
                                             & reason.str.contains("ノコギリ"))
    adj = saw & (dist <= 100.0) & (spd < 25.0) & bc
    parts["停止位置の調整をノコギリとして減点"] = ok & adj & reason.str.contains("ノコギリ") & (r < 0.3)
    # 【2026-11-04 v18〔案2〕】短い相のあとで今のノッチを続けた歩は、ノコギリ運転ではない（上限を当てず基準の値で評価する）。
    # 理由文でノコギリとして大きく減点し、規則の値（v18 のルール報酬）が0.6以上の行を矛盾とする
    cont = saw_any & (hold > SAW_SWITCH_HOLD + 1e-6) & ~exempt & ok & (r < 0.3) & reason.str.contains("ノコギリ")
    rule_cont = pd.Series(np.nan, index=d.index)
    for i in d.index[cont.fillna(False)]:
        try:
            rule_cont[i] = RR.evaluate(dict(d.loc[i].to_dict()))
        except Exception:
            pass
    parts["短い相のあとで続けた歩をノコギリとして減点（v18）"] = cont & (rule_cont >= 0.6)
    # 制動開始点（実効停止余裕 −5〜15m）の制動を大きく減点した行（2026-10-09 の確認で出た取り違え。規則は
    # 「0〜15m は制動を高評価・0以下は制動が正解」）。ほかの上限で正しく下がる行は除く:
    # 合理的理由に当たらないノコギリ／減速しすぎ（駅間停車防止には当てない。v13 までは間隔調整にも当てなかった）／信号の超過

    # --- 駅停車完了（継続5秒未満の行。5秒以上は v6 で加点が入ったので基準が変わった行として別に扱う）---
    stop = phase.str.startswith("駅停車完了") & (hold < 5)
    err = dist.abs()
    band = np.select([err <= 1, err <= 3, err <= 5, err <= 10], [1.0, 0.8, 0.6, 0.4], 0.1)
    parts["停車完了の段階評価から外れる"] = ok & stop & ((r - band).abs() > TOL)

    # --- 駅停車中の発車判断（後続がいない行。後続がいる状況①は v6 で基準が変わった）---
    dw = ~run
    el, dmin = _n(d, "dwell_elapsed"), _n(d, "dwell_min").fillna(CFG.DWELL_MIN)
    clear, reach = _n(d, "forward_clear_remaining_time"), _n(d, "time_to_stop_limit")
    departing = power
    # 【2026-10-20 v8】超過は発車予定（標準停車30秒の終わりとダイヤの発車時刻の遅い方）から数える。
    # 早着してダイヤの発車時刻より前の行（状況③を除く）は、待機0.9・発車0.1（早発）
    recs = d.to_dict("records")
    over_s = pd.Series([rf.dwell_over_plan(x) for x in recs], index=d.index)
    early = pd.Series([bool(rf.before_sched_dep(x)) for x in recs], index=d.index)
    decay = (1.0 - over_s / CFG.DWELL_PENALTY_FULL_S).clip(lower=0)
    nob = d["backward_info"].astype(str).str.contains("後続列車なし")
    parts["最低停車前なのに0.5でない"] = ok & dw & (el < dmin) & ((r - 0.5).abs() > 0.15)
    # 【2026-10-22 v11】指令で長く止まる先行がまだ当該駅にいる間は、運転再開まで待つ（待機0.9・発車0.05で確定。状況①②③・早着より優先）
    parts["指令で待つ駅停車の値から大きく外れる"] = ok & dw & (el >= dmin) & hold_wait & ((departing & (r > 0.05 + TOL))
                                                                                    | (~departing & (r < 0.9 - TOL)))
    # 【2026-12-04 v31】先行の遅れを観測していなければ、状況②③も状況①として扱う（rule_reward_ymulti.station_hold_relaxed）
    relaxed = pd.Series([bool(RR.station_hold_relaxed(x)) for x in recs], index=d.index)
    s3 = dw & (el >= dmin) & (clear > reach) & ~hold_wait & ~relaxed
    parts["状況③の発車が高い・待機が低い"] = ok & s3 & ((departing & (r > 0.1 + TOL)) | (~departing & (r < 0.9 - TOL - 0.05)))
    se = dw & (el >= dmin) & (~(clear > reach) | relaxed) & early & ~hold_wait
    parts["早着中（発車時刻前）の発車が高い・待機が低い"] = ok & se & ((departing & (r > 0.1 + TOL)) | (~departing & (r < 0.9 - TOL)))
    s2 = dw & (el >= dmin) & (clear <= reach) & (clear > reach - 30.0) & nob & ~early & ~hold_wait & ~relaxed
    want2 = np.where(departing, 0.5, 0.35 + 0.25 * decay)
    s1 = dw & (el >= dmin) & ((clear <= reach - 30.0) | relaxed) & nob & ~early & ~hold_wait
    want1 = np.where(departing, 0.9, 0.35 * decay)
    parts["状況①②の値から大きく外れる（後続なし）"] = ok & ((s2 & ((r - want2).abs() > TOL + 0.05))
                                                    | (s1 & ((r - want1).abs() > TOL + 0.05)))

    # --- 減速しすぎ（減速フェーズ・駅間停車防止の局面を除く）---
    # 【2026-10-28 v14】除外は駅間停車防止だけ（v13 までは間隔調整も除外していた）。範囲は rule_reward_ymulti.overslow_case と同じ
    slow_rule = pd.Series([bool(RR.overslow_case(x, mode=m, crawl=c, reac=rc))
                           for x, m, c, rc in zip(_recs0, mode, crawl_case, reac_case)], index=d.index)
    slow = run & slow_rule & ~after & ~pre20
    parts["減速しすぎの上限を大きく超える"] = ok & slow & (r > 0.4 + TOL)
    # 【2026-10-28 v14】間隔調整で後ろが詰まっている（乖離が正）巡航で、v_std を5km/h より多く下回っているのに惰行が高い（規則は惰行0.3）
    hdev = _n(d, "headway_deviation")
    sp_slow = (run & phase.str.startswith("巡航") & (mode == "spacing") & (hdev >= 0) & (-over > RR.SPACING_POS_SLOW_KMH)
               & (spd >= 5.0) & ~wait & ~restart & ~crawl & ~reac & ~(saw & ~exempt) & ~pre20)
    parts["間隔調整（後ろが詰まっている）で遅いのに惰行が高い"] = ok & sp_slow & coast & (r > 0.3 + TOL)
    # 【2026-10-29 v15・利用者の判断】間隔調整で前が詰まっているとき、駅を出て目安の速度（40km/h 程度）に届く前の力行は0.9（このままでは駅間で
    # 止まる。rule_reward_ymulti.spacing_front_case の「目安の速度より遅い」）。値は目安で LLM が先行・後続の状況で調整してよいので、
    # 大きく外れた行（0.4 未満）だけを矛盾とする。v14 までの LLM は「前詰まりなのに加速」と駅出発直後の力行を平均0.25 で付けていた（158行）
    sf_case = [RR.spacing_front_case(x, mode=m) if (rn and m == "spacing") else None for x, m, rn in zip(_recs0, mode, run)]
    sf_slow = pd.Series([c is not None and "より遅い（このままでは駅間で止まる" in c[0] for c in sf_case], index=d.index)
    parts["前詰まりで目安の速度に届く前の力行が低い（v15）"] = ok & run & sf_slow & power & ~(saw & ~exempt) & ~pre20 & (r < 0.9 - 2 * TOL)
    # 【2026-11-27 v28b・利用者の判断（設計図 §18.10・§18.11）】前詰まりの加速の目安（spacing_front_case）が当たる走行中の行で、ラベルが規則
    # （evaluate。v26 の例外〔後続との間隔・駅の制動パターンにすぐ当たる〕を含む）と 2×TOL（＝0.5。上の v15 の力行の判定と同じ幅）より食い違う行。
    # 利用者「先行が詰まっている場合は今まで通り30〜40km/hで惰行…理想の運転は変わりません」（11/27）。目安は LLM が状況で調整してよいが、
    # 0.5 を超えて外れたラベルは、ほとんどが否定済みの読み方（「前詰まりなので加速しない」〔v15〕・「惰行では駅に届かない」〔v26〕・
    # 下限より遅い惰行を「先行との間隔を広げる」で高く〔v26 で認めた理由ではない〕）だった。v28 の学び直しでこの局面の評価が揺れ、
    # 6種中4種が目安どおりより極端な低速運転（5〜15km/h）を得にした。logs/v28_20261126/make_v28b_data.py と同じ判定
    # （空欄は None にして規則を当てる。mode は行の mode 列＝学習に使う形に直したもの）
    sf_rule = pd.Series(np.nan, index=d.index)
    for i, (x, rn, ok_i) in enumerate(zip(_recs0, run, ok)):
        if not (rn and ok_i):
            continue
        xx = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in x.items()}
        if RR.spacing_front_case(dict(xx)) is not None:
            sf_rule.iloc[i] = RR.evaluate(dict(xx))
    parts["前詰まりの目安の局面で規則と0.5より食い違う（v28b）"] = ok & run & sf_rule.notna() & ((r - sf_rule).abs() > 2 * TOL)
    bp = (run & phase.str.startswith("次駅への減速") & brake & (eff >= -5.0) & (eff <= 15.0)
          & ~(saw & ~exempt) & ~slow & (spd <= sig + 0.5) & ~restart
          & (spd > 0.5))          # 止まっている行（駅の少し手前で止まったなど）は規則がはっきりしないので判定しない
    parts["制動開始点の制動を大きく減点"] = ok & bp & (r < 0.3)
    # 停止限界の手前で先行を待って止まっている状態はどのノッチも0.5（v6 の利用者の回答）。2026-10-11 の評価し直しで、
    # LLM がこの状態に気づかず減速フェーズの規則を当てる取り違えが多発した（惰行187行の平均0.16）
    parts["信号開通後の再加速の値から大きく外れる"] = (ok & restart & ~zero & ~(saw & ~exempt)
                                               & ((power & (r < 0.9 - TOL)) | (~power & (r > 0.05 + TOL))))
    parts["先行待ちなのに0.5から大きく外れる"] = ok & wait & ((r - 0.5).abs() > TOL - 0.05)
    # v_std を少し上回ったとき（0〜+2km/h）の力行は、入れて5秒未満0.8・5秒以上0.4（v6 の利用者の回答。巡航・通常運転・
    # 下り勾配でないとき）。継続時間で区別されていない取り違えが多かった
    # 【2026-10-13 v7】標準運転曲線の加速区間は下の別の判定で見る（ここでは 0.9 が正しい）
    recs = d.to_dict("records")
    in_acc = pd.Series([bool(rf.in_std_accel(x)) for x in recs], index=d.index)
    cz = (run & phase.str.startswith("巡航") & (mode == "normal") & power & (over >= 0) & (over < CFG.V_STD_OVER_GRADE_START)
          & (_n(d, "coast_accel") <= 0) & ~(saw & ~exempt) & ~in_acc & ~pre20)
    parts["v_std＋0〜2の力行の値から大きく外れる"] = ok & cz & (((hold < 5) & (r < 0.8 - TOL)) | ((hold >= 5) & (r > 0.4 + TOL)))

    # --- 【2026-10-13 v7】標準運転曲線の加速区間（通常運転の巡航・v_std −5〜+0.5km/h）: 力行0.9・惰行0.4（届かないなら0.2）---
    ac = (run & phase.str.startswith("巡航") & (mode == "normal") & in_acc & (over >= -CFG.V_STD_OVER_CAP) & (over < 0.5)
          & ~(saw & ~exempt) & ~pre20)
    parts["標準運転曲線の加速区間の値から大きく外れる"] = ok & ac & ((power & (r < 0.9 - TOL)) | (coast & (r > 0.4 + TOL)))

    # --- 【2026-10-13 v7】遅延回復（遅延回復だけが成立する走行中の行）: rule_reward_ymulti.delay_recovery_case の値 ---
    only_dr = pd.Series([(x.get("is_dwelling") not in (1, 1.0, "1", "1.0"))
                         and [m[0] for m in rf.active_modes(x)] == ["delay_recovery"] for x in recs], index=d.index) & ~llm_normal
    only_dr = only_dr | llm_rec          # 【v22】重なる局面で遅延回復を選んだ行も遅延回復の値で判定する
    want_dr = pd.Series(np.nan, index=d.index)
    # 【2026-11-24】即0.0 の行（信号現示を＋2km/h 超えた・停止位置を越えたほか）は除く（「即0.0なのに0でない」で見る。ほかの規則の判定と同じ）。
    # 5駅の DQN が急な下りで72km/h を超えて惰行した状態を評価すると、規則どおり0.0 と付けたラベルが遅延回復の値（惰行0.9 ほか）から外れるとされていた
    for i in d.index[ok & run & only_dr & ~(saw & ~exempt) & ~phase.str.startswith("駅出発直後") & ~crawl & ~after & ~sg_hit & ~v27_hit & ~zero]:
        x = recs[d.index.get_loc(i)]
        _case, vals = RR.delay_recovery_case(x)
        nt = str(x.get("current_notch", ""))
        w = vals["力行"] if nt.startswith("力行") else (vals["惰行"] if nt.startswith("惰行") else vals["制動"])
        if nt.startswith("惰行") and float(x.get("coast_reachable") or 0) < 0.5 and float(x.get("dist_to_next_station") or 0) > 400:
            w = 0.2
        want_dr[i] = w
    parts["遅延回復の値から大きく外れる"] = ok & want_dr.notna() & ((r - want_dr).abs() > TOL + 0.05)

    # --- 【2026-10-22 v11】先行の停車延長中の走行（惰行・這って近づく）: rule_reward_ymulti.overstay_crawl_case の値（確定）---
    want_cr = pd.Series([(c[1]["力行"] if str(x.get("current_notch", "")).startswith("力行") else
                          c[1]["惰行"] if str(x.get("current_notch", "")).startswith("惰行") else c[1]["制動"]) if c else np.nan
                         for c, x in zip(crawl_case, _recs0)], index=d.index)
    parts["先行の停車延長中の値から大きく外れる"] = ok & run & crawl & ~zero & ((r - want_cr).abs() > TOL)

    # --- 【2026-10-26 v13】先行が停車を延ばしたあと発車した直後の再加速: rule_reward_ymulti.after_overstay_reaccel_case の値（確定）---
    want_ra = pd.Series([(c[1]["力行"] if str(x.get("current_notch", "")).startswith("力行") else
                          c[1]["惰行"] if str(x.get("current_notch", "")).startswith("惰行") else c[1]["制動"]) if c else np.nan
                         for c, x in zip(reac_case, _recs0)], index=d.index)
    parts["停車延長後の再加速の値から大きく外れる"] = ok & run & reac & ~zero & ((r - want_ra).abs() > TOL)

    # --- 【2026-10-30 v16】駅間停車の見込みの規則・先行の発車後の駅接近の目安（確定値）---
    def _want(cases):
        return pd.Series([(c[1]["力行"] if str(x.get("current_notch", "")).startswith("力行") else
                           c[1]["惰行"] if str(x.get("current_notch", "")).startswith("惰行") else c[1]["制動"]) if c else np.nan
                          for c, x in zip(cases, _recs0)], index=d.index)
    parts["制限速度を超えないための制動の値から大きく外れる（v27）"] = ok & run & v27_hit & ~zero & ((r - _want(v27_case)).abs() > TOL)
    parts["駅間停車の見込みの規則の値から大きく外れる（v16）"] = (ok & run & fc_hit & ~zero & ~(saw & ~exempt)
                                                     & ((r - _want(fc_case)).abs() > TOL))
    parts["先行の発車後の駅接近の目安の値から大きく外れる（v16）"] = (ok & run & ap_hit & ~zero & ~(saw & ~exempt)
                                                       & ((r - _want(ap_case)).abs() > TOL))
    # --- 【2026-12-15 t32（東西線だけ）】駅間停車防止の表（帯で走っていない）で、急な下りを信号に抑えられない速度の上限より遅く走る
    # （惰行0.85・力行0.3・制動0.3。帯の中の急な下りの値は上の「駅間停車の見込みの規則（v16）」が見る）。山形では当たらない ---
    t32a_case = [RR.t32_anti_down_case(x, mode=m) if rn else None for x, m, rn in zip(_recs0, mode, run)]
    t32a_hit = pd.Series([c is not None for c in t32a_case], index=d.index)
    parts["急な下りで上限より遅いときの値から大きく外れる（t32）"] = (ok & run & t32a_hit & ~zero & ~(saw & ~exempt)
                                                      & ((r - _want(t32a_case)).abs() > TOL))
    # --- 【2026-11-04 v19・利用者の判断】通常運転で定刻に遅れそうなときの惰行（力行0.9・惰行0.4〔駅に届かないなら0.2〕・制動0.1）---
    nl_case = [RR.normal_late_coast_case(x, mode=m) if (rn and not (f or c is not None or a))
               else None for x, m, rn, f, c, a in zip(_recs0, mode, run, fc_hit, fc_case, ap_hit)]
    nl_hit = pd.Series([c is not None for c in nl_case], index=d.index) & ~wait & ~restart & ~crawl & ~reac & ~pre20
    parts["通常運転で定刻に遅れそうなときの惰行の値から大きく外れる（v19）"] = (ok & run & nl_hit & ~zero & ~(saw & ~exempt)
                                                          & ((r - _want(nl_case)).abs() > TOL))

    # --- 速すぎの段階表（通常運転の巡航・v4 以降の規則。v2/v3 の行は基準が変わった行として先に除かれる）---
    cn = run & phase.str.startswith("巡航") & (mode == "normal") & (over >= CFG.V_STD_OVER_GRADE_START) & ~pre20
    cap_c = np.select([over >= CFG.V_STD_OVER_CAP, over >= 4, over >= 3], [0.5, 0.6, 0.7], 0.8)
    cap_p = np.select([over >= 4, over >= 3], [0.0, 0.1], 0.2)
    cap_b = np.select([over >= CFG.V_STD_OVER_TOL, over >= CFG.V_STD_OVER_CAP, over >= 4, over >= 3], [0.5, 0.3, 0.3, 0.4], 0.5)
    capt = np.where(power, cap_p, np.where(coast, cap_c, cap_b))
    parts["速すぎの段階表の上限を大きく超える"] = ok & cn & (r > capt + TOL)

    # --- v_std を10km/h以上上回るのに力行が高い（通常運転の巡航以外。巡航は段階表で見る）---
    # 【2026-10-13 v7】遅延回復は制限速度ぎりぎりまで使うので除く（上の「遅延回復の値から大きく外れる」で見る）
    big = (run & (over >= CFG.V_STD_OVER_TOL) & ~phase.str.startswith("駅出発直後") & ~cn & (spd <= sig + 2.0)
           & (mode != "delay_recovery") & ~pre20)
    parts["v_std＋10km/h以上で力行が高い"] = ok & big & power & (r > 0.3 + TOL)
    # --- 【2026-11-05 v20・利用者の判断】信号に従って減速する（案B）・到着間隔がそろう着時刻より早く着かない（案C）の値（確定）---
    parts["信号に従って減速する規則の値から大きく外れる（v20）"] = ok & run & sg_hit & ~zero & ((r - _want(sg_case)).abs() > TOL)
    # 【2026-11-24】規則（rule_reward_ymulti.evaluate）は案C の値に継続の加点を足したあと、通常運転の巡航で v_std を V_STD_OVER_GRADE_START 以上
    # 上回るときは速すぎの段階表（over_table_cap）で抑える。上の「速すぎの段階表」は案C の行（pre20）を外しているので、ここで同じ上限を当てる
    # （5駅の急な下りで v_std を大きく上回る通常運転の行に、上限どおり付けた惰行0.6・力行0.0 などが外れるとされていた）
    want_bal = _want(bal_case)
    eff_n = pd.Series([bool(c is not None) and RR._effective_mode(x, m) == "normal" for c, x, m in zip(bal_case, _recs0, mode)], index=d.index)
    capped = run & bal_hit & eff_n & phase.str.startswith("巡航") & (over >= CFG.V_STD_OVER_GRADE_START)
    for i in d.index[capped.fillna(False)]:
        x = _recs0[d.index.get_loc(i)]
        want_bal[i] = min(want_bal[i], RR.over_table_cap(float(x.get("current_speed")), float(x.get("v_std")), str(x.get("current_notch"))))
    parts["到着間隔がそろう着時刻より早く着かない規則の値から大きく外れる（v20）"] = (ok & run & bal_hit & ~zero & ~(saw & ~exempt)
                                                                  & ((r - want_bal).abs() > TOL))
    # --- 【2026-12-04 t28・利用者の判断】東西線の発車直後も標準運転曲線に従う（通常運転・標準運転曲線がもう惰行している所。確定値・
    # rule_reward_ymulti.std_follow_departure_values）。評価の順で先に当たる局面（即0.0・T1・信号に従う・見込みの帯など）を外すため、
    # 規則（evaluate）の値がこの規則の値と同じ行だけを見る（東西線の行だけが std_notch を持つ）
    dep_want = pd.Series(np.nan, index=d.index)
    if "std_notch" in d.columns:
        for i, x, m, rn in zip(d.index, _recs0, mode, run):
            if not rn or str(x.get("std_notch", "")) != "惰行" or not str(x.get("phase", "")).startswith("駅出発直後"):
                continue
            c = RR.std_notch_departure_case(x, RR._effective_mode(x, m))
            if c is None:
                continue
            nt = str(x.get("current_notch", ""))
            w = c["力行"] if nt.startswith("力行") else (c["惰行"] if nt.startswith("惰行") else c["制動"])
            try:
                if abs(float(RR.evaluate(dict(x), mode=m)) - w) < 1e-9:
                    dep_want[i] = w
            except Exception:
                pass
    parts["発車直後も標準運転曲線に従う（t28）の値から大きく外れる"] = ok & run & dep_want.notna() & ~zero & ((r - dep_want).abs() > TOL)
    # 失敗で終わる行は、失敗の節（避けられた失敗を招いた操作は低く。目安0.0〜0.1）だけで判定する（v12）
    parts = {k: v & ~failed for k, v in parts.items()}
    parts["避けられた失敗を招いた操作の値が高い"] = ok & failed & avoid & (r > 0.1 + TOL)
    return {k: v.fillna(False) for k, v in parts.items()}


def contradiction_mask(d):
    """矛盾したラベルの行（contradiction_parts の和）と、行ごとの理由（複数なら「／」でつなぐ）。"""
    parts = contradiction_parts(d)
    m = pd.Series(False, index=d.index)
    why = pd.Series("", index=d.index)
    for k, v in parts.items():
        m |= v
        why = np.where(v, np.where(why == "", k, why + "／" + k), why)
    return m, pd.Series(why, index=d.index)


if __name__ == "__main__":
    from prompt_versions_ymulti import outdated_mask
    from refresh_train_data_ymulti import SOURCES, source_files
    tot = {}
    for src, gen in SOURCES:
        for p in source_files(src):
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig", keep_default_na=False)
            d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
            d = d[~outdated_mask(d, gen)]
            parts = contradiction_parts(d)
            m, _ = contradiction_mask(d)
            print(f"{p}（{gen}）: 基準が変わっていない {len(d):,} 行のうち矛盾 {int(m.sum())} 行")
            for k, v in parts.items():
                if v.any():
                    print(f"    {k:28s} {int(v.sum()):4d} 行  ラベル平均 {pd.to_numeric(d.loc[v, 'reward']).mean():.2f}")
                    tot[k] = tot.get(k, 0) + int(v.sum())
    print("合計:", tot)
