# -*- coding: utf-8 -*-
"""
プロンプトの世代と、**世代ごとに基準が変わった行**を1か所で定義する（設計メモ §10.26〜10.28）。

学習データを作り直すとき（refresh_train_data_ymulti.py）は、古い世代で評価された行のうち、
その後の修正で基準が変わった行を使わない（新しい基準で評価し直したラベルを使う）。

    v2  2026-09-29〜10-06   第2世代（後続列車・間隔調整・モードの重複）
    v3  2026-10-06          停車完了ではノコギリを判定しない／巡航の速すぎ（＋5km/h以上）は0.5上限
    v4  2026-10-07          巡航の速すぎを＋2km/hから段階的に下げる（＋2〜5km/hの帯が変わった）
    v5  2026-10-07          巡航の定速保持の力行（v_std −2〜0km/h）を高く評価する／車間の標準票を
                            標準運転で作り直した（後続列車がいる行は乖離とモードが変わった）
    v6  2026-10-09          プロンプトの全面整理（docs/ymulti_評価プロンプト見直し指摘_v5.md）と、値の決まって
                            いなかった局面の規則化。基準が変わった行は changed_in_v6() の11区分
        2026-10-12          v6 のまま規則を1つ足した: 先行が次駅を発車して信号が開通した直後の再加速は
                            力行0.9・惰行と制動0.05（減速フェーズの規則より優先。利用者の判断）。該当は少数
                            （学習データ7行）なので世代は分けず、規則から外れたラベルは label_checks_ymulti の
                            「信号開通後の再加速の値から大きく外れる」で外す（世代を問わず当たる）
"""
import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf

CURRENT = "v6"
ORDER = {"v2": 2, "v3": 3, "v4": 4, "v5": 5, "v6": 6}


def _cruise_normal(d):
    return ((d["mode"].astype(str) == "normal") & d["phase"].astype(str).str.startswith("巡航")
            & (pd.to_numeric(d["is_dwelling"], errors="coerce").fillna(0) < 0.5))


def _over(d):
    return pd.to_numeric(d["current_speed"], errors="coerce") - pd.to_numeric(d["v_std"], errors="coerce")


def changed_in_v3(d):
    """停車完了・通常運転の巡航で v_std を5km/h以上上回る行。"""
    stop = d["phase"].astype(str).str.startswith("駅停車完了")
    return stop | (_cruise_normal(d) & (_over(d) >= CFG.V_STD_OVER_CAP))


def changed_in_v4(d):
    """通常運転の巡航で v_std を2〜5km/h上回る行（＋5km/h以上の上限は v3 と同じ）。"""
    o = _over(d)
    return _cruise_normal(d) & (o >= CFG.V_STD_OVER_GRADE_START) & (o < CFG.V_STD_OVER_CAP)


def changed_in_v5(d):
    """後続列車がいる行（車間の標準票が変わった）と、通常運転の巡航で v_std −2〜0km/h の力行。"""
    bwd = ~d["backward_info"].astype(str).str.contains("後続列車なし")
    o = _over(d)
    hold = (_cruise_normal(d) & d["current_notch"].astype(str).str.startswith("力行")
            & (o >= -CFG.V_STD_OVER_GRADE_START) & (o < 0.0))
    return bwd | hold


def _num(d, c):
    return pd.to_numeric(d[c], errors="coerce") if c in d.columns else pd.Series(float("nan"), index=d.index)


def changed_in_v6_parts(d):
    """v6 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。

    文面だけを整えた箇所（役割・路線名・評価対象の書き方・用語・重複の削除）は基準の変更に数えない
    （v5 と v6 で同じ行を評価し比べる対比較で確かめる）。
    """
    import rule_reward_ymulti as rr        # 停止限界待ちの判定はルール報酬と同じ関数を使う
    run = _num(d, "is_dwelling").fillna(0) < 0.5
    phase = d["phase"].astype(str)
    notch = d["current_notch"].astype(str)
    cruise = run & phase.str.startswith("巡航")
    cruise_n = _cruise_normal(d)
    power, brake = notch.str.startswith("力行"), notch.str.startswith("ブレーキ")
    o = _over(d)
    hold, prev = _num(d, "holding_time"), _num(d, "prev_notch_duration")
    spd, sig, eff = _num(d, "current_speed"), _num(d, "signal_speed"), _num(d, "delta_stop_eff")
    rows = d.to_dict("records")
    n_modes = pd.Series([len(rf.active_modes(r)) if r.get("is_dwelling") not in (1, 1.0, "1", "1.0") else 1
                         for r in rows], index=d.index)
    clear, reach = _num(d, "forward_clear_remaining_time"), _num(d, "time_to_stop_limit")
    bwd = ~d["backward_info"].astype(str).str.contains("後続列車なし")
    sfs_none = d["signal_free_speed"].astype(str).str.strip().isin(["", "nan", "None"])
    return {
        "モードの重複（LLMが選ぶ）": run & (n_modes >= 2),
        "即0.0（delta_stop_eff）と信号のわずかな超過": run & (((spd > 0.5) & ((~brake & (eff <= 0)) | (brake & (eff < -5))))
                                                      | (spd > sig + 0.5)),
        "巡航のノコギリ（直前3.5〜5秒）": cruise & (hold < 5) & (prev >= 3.5) & (prev < 5),
        "速すぎの帯で加点が上限を超えていた": cruise_n & (o >= CFG.V_STD_OVER_GRADE_START) & (hold >= 5) & ~power,
        "v_std＋0〜2km/h の力行": cruise_n & power & (o >= 0) & (o < CFG.V_STD_OVER_GRADE_START),
        "下り勾配の v_std 付近の力行": cruise_n & power & (_num(d, "coast_accel") > 0) & (o > -5)
                                       & (o < CFG.V_STD_OVER_GRADE_START),
        "現示回避速度なしの走行": run & sfs_none,
        "停止限界の手前で先行待ち": pd.Series([bool(rr.waiting_at_limit(r)) for r in rows], index=d.index),
        "停車中・後続あり・状況①": (~run) & bwd & (_num(d, "dwell_elapsed") >= _num(d, "dwell_min"))
                                   & (clear <= reach - 30.0),
        "停車完了の継続加点": phase.str.startswith("駅停車完了") & (hold >= 5),
        "遅延回復の v_std 付近": run & (d["mode"].astype(str) == "delay_recovery") & (o >= 0) & (o < 1.0),
    }


def changed_in_v6(d):
    """v6 で基準が変わった行（changed_in_v6_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v6_parts(d).values():
        m |= part.fillna(False)
    return m


CHANGES = [("v3", changed_in_v3), ("v4", changed_in_v4), ("v5", changed_in_v5), ("v6", changed_in_v6)]


def outdated_mask(d, gen):
    """世代 gen で評価された行のうち、その後の修正で基準が変わった行。"""
    m = pd.Series(False, index=d.index)
    for v, fn in CHANGES:
        if ORDER[v] > ORDER[gen]:
            m |= fn(d)
    return m
