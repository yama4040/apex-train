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
    v7  2026-10-13          利用者の判断: ①標準運転曲線の加速区間（巡航でも標準運転曲線がまだ全力で加速している区間）の
                            力行を標準運転曲線どおりの加速（0.9）・惰行を早すぎる惰行（0.4）にする ②遅延回復は制限速度
                            ぎりぎりまで使う（落ちてきたら再力行・今惰行しても定刻に着ける見込みなら加速しない）。遅延回復の
                            成立条件から「v_std を10km/h以上上回っていない」を外した。基準が変わった行は changed_in_v7_parts()
                            （v6 と v7 のルール報酬で値が0.15以上動く行と、モードの判定が変わる行。v6 のルール報酬・モード判定は
                            控えのファイル *_backup_20261013_before_v7.py をそのまま使う）
    v8  2026-10-20          利用者の判断: ①先行待ち（どのノッチも0.5）は、先行がまだ次駅にいるか、停止限界が近すぎて
                            力行できない間だけ。先行が発車して動き出せるようになったら信号開通後の再加速で評価する
                            ②早着したら時刻表どおりに発車する（ダイヤの発車時刻より前の発車は早発: 待機0.9・発車0.1）。
                            超過は発車予定（標準停車30秒の終わりとダイヤの発車時刻の遅い方）から数える。基準が変わった行は
                            changed_in_v8_parts()（v7 と v8 のルール報酬で値が0.15以上動く行。v7 のルール報酬は控えの
                            ファイル *_backup_20261020_before_v8.py をそのまま使う）
        2026-10-21          v8 のまま: 信号開通後の再加速は値を確定（ノコギリ運転の上限・継続の加点を当てない。利用者の判断）
    v9  2026-10-21          利用者の判断: 遅延回復で必要な速度が天井に張り付いているときの維持帯を天井−6.5〜−1.5km/h（5km/h幅）
                            にし、帯の中は今の脚（1歩前のノッチ）を続ける方を高くする（加速している途中: 力行0.9・惰行0.5、
                            惰行している途中: 惰行0.9・力行0.5。以前は帯−6〜−2km/h の中が力行・惰行とも0.85）。基準が変わった行は
                            changed_in_v9_parts()（v8 と v9 のルール報酬で遅延回復の値が0.15以上動く行。v8 のルール報酬は控えの
                            ファイル rule_reward_ymulti_backup_20261021_before_v9.py をそのまま使う）。changed_in_v8 も v8 の控えと比べる
    v10 2026-10-22          利用者の判断（A案）: 先行クリア残時間の見込み方を変えた（環境。規則は変えていない）。見込み（標準停車・
                            指令の停車時間）を超えて先行が止まっている分は、超えた時間と同じくらいはまだ止まると見込む（最低15秒。
                            以前は「超過＋15秒」でクリア残が15秒に張り付いた）。基準が変わった行は changed_in_v10_parts()（行の値から
                            A案のクリア残・目標速度・現示回避速度を求め直し、ルール報酬が0.15以上動くかモードが変わる行）
    v11 2026-10-22          利用者の判断: ①先行が次駅で標準停車を過ぎても止まっている間は加速をやめて惰行（惰行0.9・力行0.1・制動0.3）、
                            5km/h以下に落ちたら勾配を考えた目安の速度まで力行して這って近づく（確定値）②先行が停車を延ばしたあと発車した直後の
                            加速か惰行かは LLM が判断（確定値なし）③指令で長く止まる先行が当該駅にいる間は駅で待つ（待機0.9・発車0.05）。
                            基準が変わった行は changed_in_v11_parts()（v10 と v11 のルール報酬で0.15以上動く行。v10 側は
                            rule_reward_ymulti_backup_20261022_before_v11.py）
    v12 2026-10-23          利用者の判断: ①後続列車がいて遅延回復が成立している行では、遅れを取り戻す必要があるかを LLM が判断する
                            （下書きは「遅れをすべて取り戻したときの乖離の見込み」が −45 秒より負なら通常運転）②失敗で終わる操作を LLM が評価する。
                            基準が変わった行は changed_in_v12_parts()（v11 側は rule_reward_ymulti_backup_20261023_before_v12.py）
    v13 2026-10-26          利用者の判断（3つ）: ②先行の停車延長で這う規則は駅間停車防止モードが成立しているときだけ（A案）③乖離は後続が途中の駅で
                            止まる標準停車を含めて見積もる（headway_table_ymulti。保存済みの行は v13_row で直す）。①は次のとおり。
                            ① 先行が停車を延ばしたあと発車した直後は、目安の速度（40〜50km/h 程度。駅が近ければ、力行してから
                            5秒惰行しても制動を始めなくてよい速度まで下げる）まで加速して駅に向かう（確定値。v12 までは LLM が判断する局面で、
                            間隔調整〔前詰まり〕と重なると力行を低く付けていた）。基準が変わった行は changed_in_v13_parts()（v12 と v13 の
                            ルール報酬で0.15以上動く、再加速の規則に当たる行。v12 側は rule_reward_ymulti_backup_20261026_before_v13.py）。
                            あわせて changed_in_v11_parts・changed_in_v12_parts の「新しい側」を v12 の控えに固定した（今のモジュールを読むと
                            v13 の変更まで v11・v12 の変更として数えるため。v9 で changed_in_v8 を v8 の控えに固定したのと同じ）
    v14 2026-10-28          利用者の判断（案2）: 次駅への減速フェーズの「減速しすぎ」を当てない除外を駅間停車防止モードだけにした
                            （v13 までは間隔調整モードも除外し、後続がすぐ後ろにいるのに駅手前を這う惰行に0.95が付いた）。あわせて
                            間隔調整で乖離が正の巡航で v_std を5km/h より多く下回ったら力行0.85・惰行0.3（変更B）。基準が変わった行は
                            changed_in_v14_parts()（v13 と v14 のルール報酬で0.15以上動く行。v13 側は rule_reward_ymulti_backup_20261028_before_v14.py）。
                            changed_in_v7・v9・v10・v13 の「新しい側」も v13 の控えに固定した（v14 の変更まで数えないため）
    v15 2026-10-29          利用者の判断: 間隔調整で前が詰まっている（乖離が負）とき、駅を出たあとは目安の速度（40km/h 程度）まで
                            加速してから惰行で間隔を調整し、惰行で駅に届かないまま下限（30km/h 程度）まで落ちたら力行し直す。先行が次駅で
                            所定の停車時間を過ぎても止まっていれば、その時点で惰行する（rule_reward_ymulti.spacing_front_case。値は目安）。
                            基準が変わった行は changed_in_v15_parts()（v14 と v15 のルール報酬で0.15以上動く、この局面の行。v14 側は
                            rule_reward_ymulti_backup_20261029_before_v15.py）。ルール報酬の値は同じでも v14 までの LLM が「前詰まりなのに加速」と
                            低く付けた駅出発直後の力行（158行）は、label_checks_ymulti の矛盾の判定で外して評価し直す。
                            changed_in_v14 の「新しい側」も v14 の控えに固定した（v15 の変更まで数えないため）
    v16 2026-10-30          利用者の判断: 駅間停車の見込み（stop_forecast_ymulti）で駅間停車防止モードを決め、現示回避速度を見込みの「止められない
                            速度の上限」に置き換え、延びたら止められる見込みのときは団子運転の帯（上端は上限）・どの速度でも止められるなら惰行で
                            停止限界へ（確定値）。先行の発車後、後続がいて乖離が −45〜0秒・駅600m 以内の巡航は間隔調整モードで、30〜40km/h なら
                            加速しなくてよい（確定値・力行0.4）。どちらも v13 の再加速より優先する。基準が変わった行は changed_in_v16_parts()
                            （v15 と v16 のルール報酬で0.15以上動く行と、モードが変わる行。v15 側は rule_reward_ymulti・reward_features_ymulti の
                            backup_20261030_before_v16 の控え）。**v3〜v15 の判定は v15 の特徴量・モードの判定（控え）で行う**（今の版は行を v16 の形に直し、
                            現示回避速度を置き換えるので、そのまま使うと過去の世代の判定がずれる）。changed_in_v6・v15 の「新しい側」も v15 の控えに固定した
    v17 2026-11-01          利用者の判断: 駅間停車の見込みの判定を「駅間で止められる」から「止められるか、信号（CBTC）に3秒を超えて抑えられる」に
                            広げ、上限を「信号に抑えられない速度の上限」にした（stop_forecast_ymulti.risk・CFG.FC_HOLD_TOL_S）。基準が変わった行は
                            changed_in_v17_parts()（v16 と v17 のルール報酬で0.15以上動く行と、モードが変わる行。v16 側は
                            stop_forecast・reward_features・rule_reward の backup_20261101_before_v17 の控えを、互いに v16 の控えを読むように
                            読み込む〔_frozen_v16〕）。changed_in_v16 の「新しい側」も v16 の控えに固定した
                            2026-11-02（利用者の判断・同じ v17）: 団子運転の帯を先行の状態で続ける（先行が次駅を発車するまで。環境が fc_band_* の列を書く。
                            列が無い過去の行はその行の見込みだけで帯を決めるので、この変更では基準は変わらない）・帯の中で先行の突発的な遅延を観測したら
                            その時点で惰行（v11 の這う規則の値。CBTC の信号に従って止まってよい）。基準が変わった行の区分に「帯の中で先行の突発的な遅延を観測」
    （v18〜v23 の記録は各 changed_in_vNN_parts の説明にある）
    v24 2026-11-16          利用者の判断: 「出発してよい」と判断した指令（運転調整など）で出発したあと、当該駅が次駅で先行がまだ当該駅を発車していない
                            あいだは、発車した直後から団子運転の帯で走る（stop_forecast_ymulti.dispatch_go_band）。延びを観測して惰行するのは見込みで
                            抑えられるときだけ（rule_reward_ymulti.observed_delay_case）。基準が変わった行は changed_in_v24_parts()（v23 と v24 の
                            ルール報酬で0.15以上動く行。v23 側は stop_forecast・reward_features・rule_reward の backup_20261116_before_v24 の控え〔_frozen_v23〕）。
                            changed_in_v22 の「新しい側」も v23 の控えに固定した（v24 の変更まで数えないため）
    v25 2026-11-20          利用者の判断: 遅延回復で急な下り（10‰ 以上の下り勾配）を走るときは制限速度 −5km/h で惰行し、超えそうなら（制限速度の
                            2km/h 手前で惰行の加速度が正）制限速度 −5km/h まで制動で落とす。平坦・上り勾配に移ったらその時点で惰行（rule_reward_ymulti.steep_down_case）。
                            抑速の制動⇔惰行はノコギリ運転にしない。駅を増やした ext5（蚕桑→鮎貝）のための規則で、今の2区間には急な下りが無い。
                            基準が変わった行は changed_in_v25_parts()（v24 と v25 のルール報酬で0.15以上動く行。v24 側は控え *_backup_20261120_before_ext5.py〔_frozen_v24〕。
                            調べるのは急な下りの行と、2秒前が急な下りの行だけ）
    v26 2026-11-21          利用者の判断: 前詰まり（間隔調整・乖離が負）で目安の速度より遅いとき、惰行を高く評価してよいのは「後続との間隔のため」
                            （後続がいるときの着時刻・案C が当たる）と「駅の制動パターンにすぐ当たる」（力行の余地 CFG.SPACING_FRONT_ROOM_S 秒未満）のときだけ
                            （rule_reward_ymulti.spacing_front_case）。v15〜v25 の「目安より遅いが惰行で駅まで届くなら惰行0.9」をやめた（長い下りで這う走りが得になった）。
                            基準が変わった行は changed_in_v26_parts()（v25 と v26 のルール報酬で0.15以上動く行。v25 側は控え
                            rule_reward_ymulti_backup_20261121_before_v26.py〔_frozen_v25〕。見込み・特徴量は v26 で変わらない。調べるのは後続がいて
                            乖離が負・駅出発直後か巡航・目安の下限＋2km/h より遅い走行中の行だけ）
    v27 2026-11-24          利用者の依頼（値は 11/24 に利用者が確定）: 制限速度を超えないための制動（山形の行・どのモード・フェーズでも・値は確定）。
                            判断した時点から惰行のまま1秒進むと制限速度（前方で下がるなら制動パターン）を超える下り勾配・パターンの手前は
                            制動0.9・惰行0.3・力行0.0、判断した時点で制限速度を＋0.5km/h 超えていたら制動0.5・惰行0.2・力行0.0
                            （rule_reward_ymulti.limit_guard_case・limit_over_case）。この制動と、そのあとの惰行はノコギリ運転にしない（limit_guard_switch）。
                            東西線の行は T1 が受け持ち、規則も文面（t27）も変えない。基準が変わった行は changed_in_v27_parts()（v26 と v27 の
                            ルール報酬で0.15以上動く行。v26 側は控え rule_reward_ymulti_backup_20261124_before_v27.py〔_frozen_v26〕。見込み・特徴量の
                            既存の列は v27 で変わらない。調べるのは山形の走行中で、制限速度〔前方で下がるならその速度〕の8km/h 手前より速い行だけ）
    v28 2026-11-26          利用者の判断（値は 11/26 に利用者が確定）: 遅延時は遅れている列車より前を走る列車も駅で間隔調整をして列車の間隔を一定にする。
                            駅で留まり始めるのは今までどおり乖離 −60秒以下（待機0.85・発車0.4）。発車予定を過ぎて留まっている間（dwell_over_plan が正）は、
                            乖離が −10秒（SPACING_HOLD_END_S）を上回るまで同じ値で留まる（rule_reward_ymulti.evaluate_hold_at_station・プロンプトの
                            Step B-2・Step C・状況欄）。山形の行だけ（東西線の文面 t27 は変えない）。基準が変わった行は changed_in_v28()（v27 と v28 の
                            ルール報酬で0.15以上動く停車中の行。v27 側は控え rule_reward_ymulti_backup_20261126_before_v28.py〔_frozen_v27〕）。
                            あわせてマルチのシミュレータで、指令の当該の列車の見込みの停車（種類の目安）を前の列車の H_b に入れる（LifeUnit._pub_hold）
    v29 2026-11-27          利用者の判断: 信号に当たる見込みがあれば早めに惰行する（テストケース21と同様な目安＝団子運転の帯）。駅間停車の見込みは
                            所定（先行の停車30秒＋観測した延び）のまま。駅間停車防止と遅延回復が重なる局面（遅延回復の規則どおりの走りでは先行に追いつくが
                            標準運転なら追いつかない・stop_forecast_ymulti.rec_overlap）は、遅れの取り戻しより駅間停車防止（帯）を優先する（v22〜v28 は
                            LLM がどちらで走るかを判断した）。突発的な延びを観測したら惰行・先行の発車後に状況で再加速は変えない。山形の行だけ
                            （東西線の文面 t27 は変えない）。基準が変わった行は changed_in_v29()（重なる局面で LLM が遅延回復を選んだ走行中の行）
    v30 2026-12-04          利用者の判断: 日中（予定の運転間隔 planned_interval〔無い行は standard_headway〕が240秒以上）は、走行中に列車間隔の調整をしない
                            （間隔調整モード・駅接近の目安・前詰まりの目安・案C・v19 の到着間隔の目標を使わない。遅れを取り戻すのは今までどおり到着間隔が
                            そろうところまで）。駅で間隔調整のために留まり始める乖離は120秒（ラッシュは60秒）。そろう（−10秒）まで留まるのは同じ
                            （rule_reward_ymulti・reward_features_ymulti.is_daytime・プロンプトの「# 日中の運転」）。山形の行だけ。基準が変わった行は
                            changed_in_v30()（v29 と v30 のルール報酬で0.15以上動く日中の行。v29 側は CFG.DAYTIME_HEADWAY_S を0にして求める）
    v31〜v36                東西線の t29〜t34（v31 t29・v32 t30・v33 t31・v34 t32・v35 t33〔2026-12-17 走行中は後ろが空いていても遅く走らず駅で調整〕・
                            v36 t34〔2026-12-17 通常運転の「定刻に遅れそうなときの惰行」〔v19〕のしきい値を 1km/h・1秒・8秒に締める〕）。
                            どれも切り替えの旗を外したとき・入れたときの規則で比べる（changed_in_v31〜v36。山形では空）
"""
import importlib.util
import os
import sys

import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf_now      # 【2026-10-30 v16】今の版（v16 の判定に使う）。v3〜v15 の判定の rf は下で v15 の控えにする

CURRENT = "v30"
# 【2026-11-14】v21 は写し v21_staging だけの版（本体へ写していない・学習データに入れていない）。v22 は本体の v20 から作った
ORDER = {"v2": 2, "v3": 3, "v4": 4, "v5": 5, "v6": 6, "v7": 7, "v8": 8, "v9": 9, "v10": 10, "v11": 11, "v12": 12,
         "v13": 13, "v14": 14, "v15": 15, "v16": 16, "v17": 17, "v18": 18, "v19": 19, "v20": 20, "v21": 21, "v22": 22, "v23": 23, "v24": 24, "v25": 25, "v26": 26, "v27": 27, "v28": 28, "v29": 29, "v30": 30, "v31": 31, "v32": 32, "v33": 33, "v34": 34, "v35": 35, "v36": 36}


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
    rr = _frozen("rule_reward_ymulti_v15", "rule_reward_ymulti_backup_20261030_before_v16.py")   # 【v16】v15 の控えに固定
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


_FROZEN = {}
_RF15 = None


def _frozen(name, fname):
    """世代の判定に使う、変更前の版のモジュール（控えのファイルをそのまま読み込む）。

    【2026-10-30 v16】控えのルール報酬が読み込む reward_features_ymulti は、v15 の控え（_RF15）にする（今の版は v16 のモードの判定で、
    行を v16 の形に直す〔現示回避速度を見込みの上限に置き換える〕ので、過去の世代の判定がずれる）。"""
    if name not in _FROZEN:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        saved = sys.modules.get("reward_features_ymulti")
        if _RF15 is not None and not fname.startswith("reward_features_ymulti"):
            sys.modules["reward_features_ymulti"] = _RF15
        try:
            spec.loader.exec_module(m)
        finally:
            if saved is not None:
                sys.modules["reward_features_ymulti"] = saved
        _FROZEN[name] = m
    return _FROZEN[name]


# 【2026-10-30 v16】v3〜v15 の判定は v15 の特徴量・モードの判定で行う
_RF15 = _frozen("reward_features_ymulti_v15", "reward_features_ymulti_backup_20261030_before_v16.py")
rf = _RF15


def _v15_frame(d):
    """v16 の形に直した行（signal_free_speed を見込みの上限に置き換えた行）を、v15 までの判定のために元の値に戻した写し。"""
    if "signal_free_speed_v15" not in d.columns:
        return d
    e = d.copy()
    has = _num(e, "fc_ver").fillna(0) >= 16
    e.loc[has, "signal_free_speed"] = e.loc[has, "signal_free_speed_v15"]
    return e.drop(columns=[c for c in list(rf_now.FC_COLS) + ["fc_ver", "signal_free_speed_v15"] if c in e.columns])


V7_VALUE_TOL = 0.15     # v6 と v7 のルール報酬の値がこれ以上動いた行を「基準が変わった」とする


def changed_in_v7_parts(d):
    """v7 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。

    遅延回復の行をすべて対象にすると、表が変わっても値がほとんど動かない行（v_std を大きく下回る遅延回復の力行など）まで
    評価し直しになるので、v6 と v7 のルール報酬（プロンプトの実行可能な下書き）で値が V7_VALUE_TOL 以上動く行に絞る。
    モードが重複していて遅延回復が成立する行は、LLM が遅延回復を重んじて評価した場合の値も比べる。
    """
    # 【2026-10-28 v14】新しい側は v13 の控えに固定（今のモジュールを読むと v14 の変更まで v7 の変更として数える）
    rr_new = _frozen("rule_reward_ymulti_v13", "rule_reward_ymulti_backup_20261028_before_v14.py")
    rf_old = _frozen("reward_features_ymulti_v6", "reward_features_ymulti_backup_20261013_before_v7.py")
    rr_old = _frozen("rule_reward_ymulti_v6", "rule_reward_ymulti_backup_20261013_before_v7.py")
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    acc, dr, mode_ch = [], [], []
    for i, r in enumerate(d.to_dict("records")):
        if not run[i]:
            acc.append(False); dr.append(False); mode_ch.append(False)
            continue
        mo = [m[0] for m in rf_old.active_modes(r)]
        mn = [m[0] for m in rf.active_modes(r)]
        dv = abs(rr_old.evaluate(dict(r), mode=mo[0]) - rr_new.evaluate(dict(r), mode=mn[0]))
        if "delay_recovery" in mo and "delay_recovery" in mn:
            dv = max(dv, abs(rr_old.evaluate(dict(r), mode="delay_recovery") - rr_new.evaluate(dict(r), mode="delay_recovery")))
        big = dv >= V7_VALUE_TOL
        in_acc = rf.in_std_accel(r)
        mode_ch.append(mo != mn)
        acc.append(big and in_acc and "delay_recovery" not in mn)
        dr.append(big and not (in_acc and "delay_recovery" not in mn))
    idx = d.index
    return {
        "標準運転曲線の加速区間": pd.Series(acc, index=idx),
        "遅延回復（制限速度ぎりぎりまで・定刻の見込み）": pd.Series(dr, index=idx),
        "モードの判定が変わった（遅延回復の条件）": pd.Series(mode_ch, index=idx),
    }


def changed_in_v7(d):
    """v7 で基準が変わった行（changed_in_v7_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v7_parts(d).values():
        m |= part.fillna(False)
    return m


V8_VALUE_TOL = 0.15     # v7 と v8 のルール報酬の値がこれ以上動いた行を「基準が変わった」とする


def changed_in_v8_parts(d):
    """v8 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。

    ①先行待ちの範囲: 走行中の行で、v7 と v8 で先行待ちの判定が変わり、値が V8_VALUE_TOL 以上動く行
      （先行が発車して動き出せるのに先行待ち〔0.5〕だった行）
    ②ダイヤの発車時刻: 駅停車中の行で、v7 と v8 の値が V8_VALUE_TOL 以上動く行（早着して発車時刻前の行、
      発車予定からの超過の数え方が変わった行）
    """
    # 【2026-10-21】v8 の基準は固定した v8（v9 にする前の控え）。今のルール報酬は v9 なので、比べると v9 の変更まで v8 に数えてしまう
    rr_new = _frozen("rule_reward_ymulti_v8", "rule_reward_ymulti_backup_20261021_before_v9.py")
    rr_old = _frozen("rule_reward_ymulti_v7", "rule_reward_ymulti_backup_20261020_before_v8.py")
    dw = (_num(d, "is_dwelling").fillna(0) >= 0.5).values
    wait, tt = [], []
    for i, r in enumerate(d.to_dict("records")):
        if dw[i]:
            dv = abs(rr_old.evaluate(dict(r), mode="hold_at_station") - rr_new.evaluate(dict(r), mode="hold_at_station"))
            tt.append(dv >= V8_VALUE_TOL)
            wait.append(False)
            continue
        tt.append(False)
        if bool(rr_old.waiting_at_limit(r)) == bool(rr_new.waiting_at_limit(r)):
            wait.append(False)
            continue
        m = [x[0] for x in rf.active_modes(r)][0]
        wait.append(abs(rr_old.evaluate(dict(r), mode=m) - rr_new.evaluate(dict(r), mode=m)) >= V8_VALUE_TOL)
    idx = d.index
    return {
        "先行待ちの範囲（先行の発車後は再加速）": pd.Series(wait, index=idx),
        "ダイヤの発車時刻（早発・発車予定からの超過）": pd.Series(tt, index=idx),
    }


def changed_in_v8(d):
    """v8 で基準が変わった行（changed_in_v8_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v8_parts(d).values():
        m |= part.fillna(False)
    return m


V9_VALUE_TOL = 0.15     # v8 と v9 のルール報酬の値がこれ以上動いた行を「基準が変わった」とする


def changed_in_v9_parts(d):
    """v9 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。

    遅延回復の維持帯: 走行中で遅延回復が成立する行のうち、v8 と v9 のルール報酬で遅延回復の値が V9_VALUE_TOL 以上動く行
    （維持帯の中で今の脚と違うノッチの行・帯の端が動いた天井−6.5〜−6・−2〜−1.5km/h の行）。モードが重複していれば、
    LLM が遅延回復を重んじて評価した場合の値も比べる（v7 と同じ考え方）。
    """
    rr_new = _frozen("rule_reward_ymulti_v13", "rule_reward_ymulti_backup_20261028_before_v14.py")   # 【2026-10-28 v14】v13 の控えに固定
    rr_old = _frozen("rule_reward_ymulti_v8", "rule_reward_ymulti_backup_20261021_before_v9.py")
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    band = []
    for i, r in enumerate(d.to_dict("records")):
        if not run[i]:
            band.append(False)
            continue
        modes = [m[0] for m in rf.active_modes(r)]
        if "delay_recovery" not in modes:
            band.append(False)
            continue
        dv = abs(rr_old.evaluate(dict(r), mode=modes[0]) - rr_new.evaluate(dict(r), mode=modes[0]))
        dv = max(dv, abs(rr_old.evaluate(dict(r), mode="delay_recovery") - rr_new.evaluate(dict(r), mode="delay_recovery")))
        band.append(dv >= V9_VALUE_TOL)
    return {"遅延回復の維持帯（ぎりぎりまで加速・5km/h落ちたら再力行）": pd.Series(band, index=d.index)}


def changed_in_v9(d):
    """v9 で基準が変わった行（changed_in_v9_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v9_parts(d).values():
        m |= part.fillna(False)
    return m


V10_VALUE_TOL = 0.15    # A案の前後の特徴量でルール報酬の値がこれ以上動いた行を「基準が変わった」とする


def v10_clear(r):
    """A案（2026-10-22）の先行クリア残時間を、評価済みの行の値から求め直す（変わらなければ None）。

    環境 `environment_ymulti.forward_clear_remaining_time` と同じ式: 先行が次駅に着いて標準停車30秒を過ぎてもまだ止まっていれば、
    見込み（標準停車・前駅の遅れが30秒以上なら45秒・指令の停車時間）を超えた分と同じくらいはまだ止まる（最低15秒）。
    以前は「超過＋15秒」（見込みの残りと15秒の大きい方）で、標準停車がちょうど終わる歩は0だった。
    """
    if str(r.get("forward_departed_next") or "") != "未発車":
        return None
    elapsed = float(r.get("forward_dwell_elapsed") or 0.0)
    if elapsed < CFG.STD_DWELL:
        return None
    old = float(r.get("forward_clear_remaining_time") or 0.0)
    base = 45.0 if float(r.get("forward_train_delay") or 0.0) >= 30.0 else CFG.STD_DWELL
    if float(r.get("dispatch_station_ahead") or -1.0) == 1.0 and float(r.get("dispatch_expected_dwell") or 0.0) > 0.0:
        base = max(base, float(r.get("dispatch_expected_dwell")))
    new = max(base - elapsed, CFG.expected_remaining_overstay(max(elapsed - base, 0.0)))
    return new if new > old + 0.5 else None


def v10_row(r):
    """A案の先行クリア残時間で、行の目標速度・現示回避速度を求め直した行（変わらなければ None）。環境の _build_raw_state と同じ式。"""
    import required_speed_ymulti as rsm
    new = v10_clear(r)
    if new is None:
        return None
    q = dict(r)
    pos = float(q["position"])
    arr = pos + float(q["dist_to_next_station"]) / 1000.0
    limit = float(q["speed_limit"])
    rem = float(q["time_to_next_station"])
    if float(q.get("is_dwelling") or 0.0) >= 0.5:
        v, rem = 0.0, max(rem, 0.0)
    else:
        v = float(q["current_speed"])
    q["forward_clear_remaining_time"] = new
    q["target_speed_no_stop"] = rsm.calculate_no_stop_target_speed(v, pos, arr, rem, new, limit)
    q["signal_free_speed"] = rsm.signal_free_speed(pos, v, arr, new, limit)
    return q


def changed_in_v10_parts(d):
    """v10 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。

    A案（先行クリア残時間の見込み方）で値が変わる行のうち、変える前と後の値（クリア残・目標速度・現示回避速度）で
    ルール報酬が V10_VALUE_TOL 以上動く行か、成立するモード（先頭）が変わる行。規則は変えていない。
    """
    rr = _frozen("rule_reward_ymulti_v13", "rule_reward_ymulti_backup_20261028_before_v14.py")   # 【2026-10-28 v14】v13 の控えに固定
    need = {"forward_departed_next", "forward_dwell_elapsed", "position", "dist_to_next_station", "speed_limit", "time_to_next_station"}
    if not need.issubset(d.columns):
        return {"先行の停車の延長の見込み（A案）": pd.Series(False, index=d.index)}
    out = []
    for r in d.to_dict("records"):
        try:
            q = v10_row(r)
        except Exception:
            q = None
        if q is None:
            out.append(False)
            continue
        m_old, m_new = rf.decide_mode(r), rf.decide_mode(q)
        dv = abs(rr.evaluate(dict(r), mode=m_old) - rr.evaluate(dict(q), mode=m_new))
        out.append(bool(dv >= V10_VALUE_TOL or m_old != m_new))
    return {"先行の停車の延長の見込み（A案）": pd.Series(out, index=d.index)}


def changed_in_v10(d):
    """v10 で基準が変わった行（changed_in_v10_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v10_parts(d).values():
        m |= part.fillna(False)
    return m


V11_VALUE_TOL = 0.15    # v10 と v11 のルール報酬の値がこれ以上動いた行を「基準が変わった」とする


def changed_in_v11_parts(d):
    """v11 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。

    v10 と v11 のルール報酬（v10 側は控えのファイルをそのまま読む）で値が V11_VALUE_TOL 以上動く行を、局面で分ける:
    走行中の先行の停車延長（惰行・這って近づく）／先行が停車を延ばしたあと発車した直後（LLM が判断する局面）／駅停車中の指令で待つ。
    """
    # 【2026-10-26】新しい側は v12 の控え（v13 の変更を v11 の変更として数えない。v12 は v11 の規則に後続の遅延回復を足しただけ）
    rr_new = _frozen("rule_reward_ymulti_v12", "rule_reward_ymulti_backup_20261026_before_v13.py")
    rr_old = _frozen("rule_reward_ymulti_v10", "rule_reward_ymulti_backup_20261022_before_v11.py")
    crawl, after, hold = [], [], []
    for r in d.to_dict("records"):
        try:
            m = rf.decide_mode(r)
            dv = abs(rr_old.evaluate(dict(r), mode=m) - rr_new.evaluate(dict(r), mode=m))
        except Exception:
            dv = 0.0
        big = dv >= V11_VALUE_TOL
        crawl.append(big and rr_new.overstay_crawl_case(r) is not None)
        after.append(big and rr_new.after_overstay_departure(r))
        hold.append(big and rr_new.dispatch_hold_waiting(r))
    return {"先行の停車延長中の惰行・這って近づく運転": pd.Series(crawl, index=d.index),
            "先行が停車を延ばしたあと発車した直後": pd.Series(after, index=d.index),
            "指令で長く止まる先行の運転再開まで駅で待つ": pd.Series(hold, index=d.index)}


def changed_in_v11(d):
    """v11 で基準が変わった行（changed_in_v11_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v11_parts(d).values():
        m |= part.fillna(False)
    return m


V12_VALUE_TOL = 0.15    # v11 と v12 のルール報酬の値がこれ以上動いた行を「基準が変わった」とする


def changed_in_v12_parts(d):
    """v12 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。

    【2026-10-23 v12・利用者の判断】後続列車がいて遅延回復が成立している行では、後続のことを考えて遅れを取り戻す必要があるかを
    LLM が判断する（不要なら通常運転）。v11 と v12 のルール報酬（下書き: 遅れをすべて取り戻したときの乖離の見込みが −45 秒より負なら
    通常運転）で値が V12_VALUE_TOL 以上動く行。エピソードが失敗で終わる行は v12 から評価するので、それより前の行には無い。
    v11 側は控えのファイル（rule_reward_ymulti_backup_20261023_before_v12.py）を読む。
    """
    # 【2026-10-26】新しい側は v12 の控え（v13 の変更を v12 の変更として数えない）
    rr_new = _frozen("rule_reward_ymulti_v12", "rule_reward_ymulti_backup_20261026_before_v13.py")
    rr_old = _frozen("rule_reward_ymulti_v11", "rule_reward_ymulti_backup_20261023_before_v12.py")
    out = []
    for r in d.to_dict("records"):
        try:
            if not rr_new.backward_recovery_choice(r):
                out.append(False)
                continue
            m = rf.decide_mode(r)
            dv = abs(rr_old.evaluate(dict(r), mode=m) - rr_new.evaluate(dict(r), mode=m))
        except Exception:
            dv = 0.0
        out.append(bool(dv >= V12_VALUE_TOL))
    return {"後続列車がいるときの遅延回復の選択": pd.Series(out, index=d.index)}


def changed_in_v12(d):
    """v12 で基準が変わった行（changed_in_v12_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v12_parts(d).values():
        m |= part.fillna(False)
    return m


V13_VALUE_TOL = 0.15    # v12 と v13 のルール報酬の値がこれ以上動いた行を「基準が変わった」とする


def changed_in_v13_parts(d):
    """v13 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。

    【2026-10-26 v13・利用者の判断】先行が停車を延ばしたあと発車した直後は、目安の速度（40〜50km/h 程度。駅が近ければ低く）まで加速して
    駅に向かう（確定値。rule_reward_ymulti.after_overstay_reaccel_case）。v12 と v13 のルール報酬（v12 側は控えのファイル
    rule_reward_ymulti_backup_20261026_before_v13.py）で値が V13_VALUE_TOL 以上動く、再加速の規則に当たる行。
    v12 まではこの局面を LLM が判断していたので、規則の値が動かなくても LLM のラベルが確定値から外れる行は、
    label_checks_ymulti の「停車延長後の再加速の値から大きく外れる」で外れる。
    """
    rr_new = _frozen("rule_reward_ymulti_v13", "rule_reward_ymulti_backup_20261028_before_v14.py")   # 【2026-10-28 v14】v13 の控えに固定
    rr_old = _frozen("rule_reward_ymulti_v12", "rule_reward_ymulti_backup_20261026_before_v13.py")
    reac, crawl, dev = [], [], []
    for r in d.to_dict("records"):
        q = v13_row(r)
        try:
            m_old, m_new = rf.decide_mode(r), rf.decide_mode(q)
            v_old, v_new = rr_old.evaluate(dict(r), mode=m_old), rr_new.evaluate(dict(q), mode=m_new)
            big = abs(v_old - v_new) >= V13_VALUE_TOL
            is_reac = rr_new.after_overstay_reaccel_case(q) is not None
            is_crawl = rr_old.overstay_crawl_case(r) is not None and rr_new.overstay_crawl_case(q) is None
            moved = q is not r and (m_old != m_new or big)
        except Exception:
            big = is_reac = is_crawl = moved = False
        reac.append(bool(big and is_reac))
        crawl.append(bool(big and is_crawl and not is_reac))
        dev.append(bool(moved and not is_reac and not is_crawl))
    return {"先行が停車を延ばしたあと発車した直後の再加速（目安の速度まで）": pd.Series(reac, index=d.index),
            "先行の停車延長で這う規則の範囲（A案: 駅間停車防止が成立しているときだけ）": pd.Series(crawl, index=d.index),
            "乖離の定義（後続が途中の駅で止まる停車を含める）でモードか値が変わる": pd.Series(dev, index=d.index)}


_HW_TABLE = None


def v13_row(r):
    """v13 の乖離の定義（後続が途中の駅で止まる標準停車を含める）に直した行（後続がいなければ同じ行を返す）。
    v12 までに評価した行の headway_backward・headway_std_imbalance・headway_deviation を直す（headway_table_ymulti.patch_row）。"""
    global _HW_TABLE
    import headway_table_ymulti as hwt
    if _HW_TABLE is None:
        _HW_TABLE = hwt.HeadwayTable()
    p = hwt.patch_row(r, _HW_TABLE)
    if p is None:
        return r
    q = dict(r)
    q.update(p)
    return q


def changed_in_v13(d):
    """v13 で基準が変わった行（changed_in_v13_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v13_parts(d).values():
        m |= part.fillna(False)
    return m


V14_VALUE_TOL = 0.15    # v13 と v14 のルール報酬の値がこれ以上動いた行を「基準が変わった」とする


def changed_in_v14_parts(d):
    """v14 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。

    【2026-10-28 v14・利用者の判断（案2）】次駅への減速フェーズの「減速しすぎ」を当てない除外を駅間停車防止モードだけにした
    （rule_reward_ymulti.overslow_core）。あわせて間隔調整で乖離が正の巡航で v_std を5km/h より多く下回ったら力行0.85・惰行0.3。
    v13 と v14 のルール報酬（v13 側は控えのファイル rule_reward_ymulti_backup_20261028_before_v14.py）で値が V14_VALUE_TOL 以上動く
    走行中の行を、フェーズで2つに分ける。v12 までに評価した行は v13 の乖離の定義に直してから比べる（v13_row）。
    """
    # 【2026-10-29 v15】新しい側は v14 の控えに固定（今のモジュールを読むと v15 の変更まで v14 の変更として数える）
    rr_new = _frozen("rule_reward_ymulti_v14", "rule_reward_ymulti_backup_20261029_before_v15.py")
    rr_old = _frozen("rule_reward_ymulti_v13", "rule_reward_ymulti_backup_20261028_before_v14.py")
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    dec, cru = [], []
    for i, r in enumerate(d.to_dict("records")):
        if not run[i]:
            dec.append(False); cru.append(False)
            continue
        try:
            q = v13_row(r)
            m = rf.decide_mode(q)
            big = abs(rr_old.evaluate(dict(q), mode=m) - rr_new.evaluate(dict(q), mode=m)) >= V14_VALUE_TOL
        except Exception:
            big = False
        in_dec = str(r.get("phase", "")).startswith("次駅への減速")
        dec.append(bool(big and in_dec))
        cru.append(bool(big and not in_dec))
    return {"減速フェーズの減速しすぎ（間隔調整を除外から外す）": pd.Series(dec, index=d.index),
            "間隔調整で後ろが詰まっているのに遅い巡航（力行で戻す）": pd.Series(cru, index=d.index)}


def changed_in_v14(d):
    """v14 で基準が変わった行（changed_in_v14_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v14_parts(d).values():
        m |= part.fillna(False)
    return m


V15_VALUE_TOL = 0.15    # v14 と v15 のルール報酬の値がこれ以上動いた行を「基準が変わった」とする


def changed_in_v15_parts(d):
    """v15 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。

    【2026-10-29 v15・利用者の判断】間隔調整で前が詰まっている（乖離が負）ときの、駅を出たあとの加速の目安（rule_reward_ymulti.spacing_front_case）。
    v14 と v15 のルール報酬（v14 側は控えのファイル rule_reward_ymulti_backup_20261029_before_v15.py）で値が V15_VALUE_TOL 以上動く、
    この局面の走行中の行を、フェーズ（駅出発直後・巡航）で2つに分ける。v12 までに評価した行は v13 の乖離の定義に直してから比べる（v13_row）。
    ルール報酬の値が同じでも v14 までの LLM が低く付けた駅出発直後の力行は、ここでは数えず、label_checks_ymulti の矛盾の判定で外す。
    """
    rr_new = _frozen("rule_reward_ymulti_v15", "rule_reward_ymulti_backup_20261030_before_v16.py")   # 【2026-10-30 v16】v15 の控えに固定
    rr_old = _frozen("rule_reward_ymulti_v14", "rule_reward_ymulti_backup_20261029_before_v15.py")
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    dep, cru = [], []
    for i, r in enumerate(d.to_dict("records")):
        if not run[i]:
            dep.append(False); cru.append(False)
            continue
        try:
            q = v13_row(r)
            m = rf.decide_mode(q)
            hit = rr_new.spacing_front_case(dict(q), mode=m) is not None
            big = hit and abs(rr_old.evaluate(dict(q), mode=m) - rr_new.evaluate(dict(q), mode=m)) >= V15_VALUE_TOL
        except Exception:
            big = False
        in_dep = str(r.get("phase", "")).startswith("駅出発直後")
        dep.append(bool(big and in_dep))
        cru.append(bool(big and not in_dep))
    return {"前詰まりの加速の目安（駅出発直後）": pd.Series(dep, index=d.index),
            "前詰まりの加速の目安（巡航）": pd.Series(cru, index=d.index)}


def changed_in_v15(d):
    """v15 で基準が変わった行（changed_in_v15_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v15_parts(d).values():
        m |= part.fillna(False)
    return m


V16_VALUE_TOL = 0.15
_V16F = {}


def _frozen_v16():
    """v16 の版（控え *_backup_20261101_before_v17.py）の (見込み, 特徴量, ルール報酬)。【2026-11-01 v17】
    控えをそのまま読み込むと、関数の中で読む stop_forecast_ymulti・rule_reward_ymulti・reward_features_ymulti が今の版（v17）になるので、
    読み込み先を v16 の控えどうしに書き換えて読み込む。"""
    if not _V16F:
        import types
        base = os.path.dirname(os.path.abspath(__file__))
        repl = [("import stop_forecast_ymulti as SF", "import stop_forecast_ymulti_v16f as SF"),
                ("import rule_reward_ymulti as RR", "import rule_reward_ymulti_v16f as RR"),
                ("import reward_features_ymulti as rf", "import reward_features_ymulti_v16f as rf")]
        for key, name, fname in (("sf", "stop_forecast_ymulti_v16f", "stop_forecast_ymulti_backup_20261101_before_v17.py"),
                                 ("rf", "reward_features_ymulti_v16f", "reward_features_ymulti_backup_20261101_before_v17.py"),
                                 ("rr", "rule_reward_ymulti_v16f", "rule_reward_ymulti_backup_20261101_before_v17.py")):
            path = os.path.join(base, fname)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            for a, b in repl:
                src = src.replace(a, b)
            m = types.ModuleType(name)
            m.__file__ = path
            sys.modules[name] = m
            exec(compile(src, path, "exec"), m.__dict__)
            _V16F[key] = m
    return _V16F["sf"], _V16F["rf"], _V16F["rr"]


def _strip_forecast(r):
    """v13 の乖離に直した行から、見込みの列を外して v15 までの現示回避速度に戻した辞書（v16・v17 の形に直す前の行）。"""
    q = dict(v13_row(r))
    try:
        ver = float(q.get("fc_ver") or 0.0)
    except (TypeError, ValueError):
        ver = 0.0
    if ver == ver and ver >= 16.0 and "signal_free_speed_v15" in q:
        q["signal_free_speed"] = q.get("signal_free_speed_v15")
    for c in list(rf_now.FC_COLS) + ["fc_ver", "signal_free_speed_v15"]:
        q.pop(c, None)
    return q


def v16_row(r):
    """v15 までに評価した行（v13 の乖離に直したもの）を v16 の形に直した辞書（fc_* の列・見込みの上限）。
    【2026-11-01 v17】v16 の控えの見込み（_frozen_v16）で直す（今の版は v17 の形に直すため）。"""
    sf16, _rf16, _rr16 = _frozen_v16()
    q = _strip_forecast(r)
    sf16.upgrade_row_v16(q)
    return q


def v17_row(r):
    """評価した行（v13 の乖離に直したもの）を今の形（v17）に直した辞書（stop_forecast_ymulti.upgrade_row_v16）。"""
    import stop_forecast_ymulti as SF
    q = _strip_forecast(r)
    SF.upgrade_row_v16(q)
    return q


def changed_in_v16_parts(d, gen=None):
    """v16 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。gen は行を評価した世代（_current_form。【2026-11-04】）。

    【2026-10-30 v16・利用者の判断】v15 と v16 のルール報酬で値が V16_VALUE_TOL 以上動くか、モードが変わる走行中の行を、当たる規則で分ける。
    v15 側は控え（rule_reward_ymulti・reward_features_ymulti の backup_20261030_before_v16）で、行は v13 の乖離に直したもの（v13_row）。
    v16 側は同じ行を v16 の形に直してから（v16_row）今の版で評価する。
    """
    # 【2026-11-01 v17】新しい側は v16 の控えに固定（今のモジュールを読むと v17 の変更まで v16 の変更として数える）
    _sf16, rf16, rr_new = _frozen_v16()
    rr_old = _frozen("rule_reward_ymulti_v15", "rule_reward_ymulti_backup_20261030_before_v16.py")
    e = _v15_frame(d)
    run = (_num(e, "is_dwelling").fillna(0) < 0.5).values
    keys = ["駅間停車の見込み（団子運転の帯）", "駅間停車の見込み（避けられない）", "先行の発車後の駅接近の目安",
            "v13 の再加速を後続を考えた規則に譲った", "駅間停車防止モードの判定（見込み）", "そのほか（止められない速度の上限への置き換えなど）"]
    out = {k: [] for k in keys}
    for i, r in enumerate(e.to_dict("records")):
        hit = None
        if run[i]:
            try:
                # 【2026-11-04】v13 以降に評価した行には乖離の直し（v13_row）を当てない（_current_form。二重に当てると後続の停車の分だけずれた）
                q15 = _current_form(r, gen)
                m15 = rf.decide_mode(dict(q15))
                v15 = rr_old.evaluate(dict(q15), mode=m15)
                q16 = _current_form(r, gen)
                _sf16.upgrade_row_v16(q16)
                m16 = rf16.decide_mode(dict(q16))
                v16 = rr_new.evaluate(dict(q16), mode=m16)
                if abs(v16 - v15) >= V16_VALUE_TOL or m16 != m15:
                    fc = rr_new.forecast_case(dict(q16))
                    if fc is not None:
                        hit = keys[1] if "どの速度でも止められる" in fc[0] else keys[0]
                    elif rr_new.approach_case(dict(q16)) is not None:
                        hit = keys[2]
                    elif rr_old.after_overstay_reaccel_case(dict(q15)) is not None and rr_new.after_overstay_reaccel_case(dict(q16)) is None:
                        hit = keys[3]
                    elif (m15 == "anti_mid_stop") != (m16 == "anti_mid_stop"):
                        hit = keys[4]
                    else:
                        hit = keys[5]
            except Exception:
                hit = None
        for k in keys:
            out[k].append(hit == k)
    return {k: pd.Series(v, index=d.index) for k, v in out.items()}


def changed_in_v16(d, gen=None):
    """v16 で基準が変わった行（changed_in_v16_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v16_parts(d, gen).values():
        m |= part.fillna(False)
    return m


V17_VALUE_TOL = 0.15


def changed_in_v17_parts(d, gen=None):
    """v17 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。gen は行を評価した世代（_current_form。【2026-11-04】）。

    【2026-11-01 v17・利用者の判断】見込みの判定を「止められる」から「止められるか信号に抑えられる」に広げた。v16 と v17 のルール報酬で
    値が V17_VALUE_TOL 以上動くか、モードが変わる走行中の行を、当たる規則で分ける。v16 側は控えの見込み・特徴量・ルール報酬（_frozen_v16）、
    v17 側は今の版で、どちらも行の見込みの列を計算し直してから評価する（v13 の乖離に直した行）。
    """
    sf17, rf17, rr_new = _frozen_v17()        # 【2026-11-04 v18】新しい側は v17 の控えに固定（今の版は v18 の変更まで含むため）
    sf16, rf16, rr_old = _frozen_v16()
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    keys = ["駅間停車の見込み（団子運転の帯の上限・判定）", "駅間停車の見込み（避けられない）",
            "駅間停車防止モードの判定（見込み）", "そのほか（見込みの上限・惰行で足りるかの置き換えなど）",
            "帯の中で先行の突発的な遅延を観測（惰行・這う規則。11/02）"]
    out = {k: [] for k in keys}
    for i, r in enumerate(d.to_dict("records")):
        hit = None
        if run[i]:
            try:
                # 【2026-11-04】v13 以降に評価した行には乖離の直し（v13_row）を当てない（_current_form）
                q16 = _current_form(r, gen)
                sf16.upgrade_row_v16(q16)
                m16 = rf16.decide_mode(dict(q16))
                v16 = rr_old.evaluate(dict(q16), mode=m16)
                q17 = _current_form(r, gen)
                sf17.upgrade_row_v16(q17)
                m17 = rf17.decide_mode(dict(q17))
                v17 = rr_new.evaluate(dict(q17), mode=m17)
                if abs(v17 - v16) >= V17_VALUE_TOL or m17 != m16:
                    fc = rr_new.forecast_case(dict(q17))
                    if fc is not None and rr_new.observed_delay_case(dict(q17)) is not None:
                        hit = keys[4]
                    elif fc is not None:
                        hit = keys[1] if "どの速度でも" in fc[0] else keys[0]
                    elif (m16 == "anti_mid_stop") != (m17 == "anti_mid_stop"):
                        hit = keys[2]
                    else:
                        hit = keys[3]
            except Exception:
                hit = None
        for k in keys:
            out[k].append(hit == k)
    return {k: pd.Series(v, index=d.index) for k, v in out.items()}


def changed_in_v17(d, gen=None):
    """v17 で基準が変わった行（changed_in_v17_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v17_parts(d, gen).values():
        m |= part.fillna(False)
    return m


_V17F = {}


def _frozen_v17():
    """v17 の版（控え *_backup_20261104_before_v18.py）の (見込み, 特徴量, ルール報酬)。【2026-11-04 v18】
    _frozen_v16 と同じく、関数の中で読む stop_forecast_ymulti・rule_reward_ymulti・reward_features_ymulti を v17 の控えどうしに書き換えて読み込む。"""
    if not _V17F:
        import types
        base = os.path.dirname(os.path.abspath(__file__))
        repl = [("import stop_forecast_ymulti as SF", "import stop_forecast_ymulti_v17f as SF"),
                ("import rule_reward_ymulti as RR", "import rule_reward_ymulti_v17f as RR"),
                ("import reward_features_ymulti as rf", "import reward_features_ymulti_v17f as rf")]
        for key, name, fname in (("sf", "stop_forecast_ymulti_v17f", "stop_forecast_ymulti_backup_20261104_before_v18.py"),
                                 ("rf", "reward_features_ymulti_v17f", "reward_features_ymulti_backup_20261104_before_v18.py"),
                                 ("rr", "rule_reward_ymulti_v17f", "rule_reward_ymulti_backup_20261104_before_v18.py")):
            path = os.path.join(base, fname)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            for a, b in repl:
                src = src.replace(a, b)
            m = types.ModuleType(name)
            m.__file__ = path
            sys.modules[name] = m
            exec(compile(src, path, "exec"), m.__dict__)
            _V17F[key] = m
    return _V17F["sf"], _V17F["rf"], _V17F["rr"]


V18_VALUE_TOL = 0.15
V18_KEYS = ["ノコギリ運転の上限（案2: 短い相のあと続けた歩には当てない）",
            "後ろ詰まり・後続がいるときの遅延回復の目標（到着間隔がそろうところまで）",
            "そのほか"]


def _current_form(r, gen):
    """評価した行を今の形に直した辞書（【2026-11-04 v18】）。v12 までに評価した行は乖離を v13 の定義に直し（v13_row）、
    v13 以降に評価した行はそのまま使う。見込みの列は外して、呼ぶ側がその版の upgrade_row_v16 で計算し直す。

    _strip_forecast は v13_row を世代によらず当てるが、headway_table_ymulti.patch_row は「後続が途中の駅で止まる標準停車」を毎回足すので、
    v13 以降の行に当てると後続の停車の分（30秒）だけ乖離がずれる（後続がこれから駅に止まる行。11/04 に見つけた。v18 を本体へ写すときに
    changed_in_v16・v17 もこの関数に直した〔学習データで判定が変わるのは v16 の13行だけ・v17 は0行〕。以下は直す前の説明: changed_in_v16・v17 も
    v13 以降の行をずれた状態で比べている）。v18 の判定はこの関数で正しい状態に直してから比べる。世代が分からなければ v12 までとみなす。"""
    q = dict(v13_row(r)) if (gen is None or ORDER.get(gen, 0) < ORDER["v13"]) else dict(r)
    try:
        ver = float(q.get("fc_ver") or 0.0)
    except (TypeError, ValueError):
        ver = 0.0
    if ver == ver and ver >= 16.0 and "signal_free_speed_v15" in q:
        q["signal_free_speed"] = q.get("signal_free_speed_v15")
    for c in list(rf_now.FC_COLS) + ["fc_ver", "signal_free_speed_v15"]:
        q.pop(c, None)
    return q


def changed_in_v18_parts(d, gen=None):
    """v18 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。gen は行を評価した世代（今の形に直すのに使う。_current_form）。

    【2026-11-04 v18・利用者の判断】①ノコギリ運転の上限は「5秒未満の相を終わらせて切り替えた歩」だけ（案2）②後ろが詰まっているときのモード
    （遅れが無ければ通常運転・遅れていれば遅延回復）と、後続がいるときの遅延回復の目標（到着間隔がそろうところまで。rf.recovery_target_delay）。
    v17 と v18 のルール報酬（v17 側は控え _frozen_v17）で値が V18_VALUE_TOL 以上動く走行中の行を、当たる規則で分ける
    （上限の値が変わる行は①、それ以外は②）。
    **モードだけが変わり値が動かない行は数えない**（v16・v17 はモードが変わる行も数えていた）。学習データ 20,917行で、②でモードだけ変わる行は867行
    （遅延回復→通常運転 399行＝v12 の下書きが既に通常運転として評価していた行・間隔調整→遅延回復 468行）あり、ラベルと v18 の規則の差は平均0.085
    （0.25超は43行で、矛盾の判定で外れる）。モードの one-hot は学習のときに今の判定で作るので、値が同じならラベルはそのまま使える。"""
    sf_new = _frozen_v19()[0]                 # 【2026-11-05 v20】見込みは v19 の控え（v18・v19 は同じ。今の版は v20 で「所定＋観測した延び」に変えた）
    rf_new, rr_new = _frozen_v18()            # 【2026-11-04 v19】新しい側は v18 の控えに固定（今の版は v19 の変更まで含むため）
    sf17, rf17, rr17 = _frozen_v17()
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    out = {k: [] for k in V18_KEYS}
    for i, r in enumerate(d.to_dict("records")):
        hit = None
        if run[i]:
            try:
                q17 = _current_form(r, gen)
                sf17.upgrade_row_v16(q17)
                m17 = rf17.decide_mode(dict(q17))
                v17 = rr17.evaluate(dict(q17), mode=m17)
                q18 = _current_form(r, gen)
                sf_new.upgrade_row_v16(q18)
                m18 = rf_new.decide_mode(dict(q18))
                v18 = rr_new.evaluate(dict(q18), mode=m18)
                if abs(v18 - v17) >= V18_VALUE_TOL:
                    c17, c18 = rr17.sawtooth_cap(dict(q17)), rr_new.sawtooth_cap(dict(q18))
                    if abs(c18 - c17) > 1e-9 and m18 == m17:
                        hit = V18_KEYS[0]
                    elif m18 != m17 or "delay_recovery" in (m17, m18) or m17 == "spacing":
                        hit = V18_KEYS[1]
                    else:
                        hit = V18_KEYS[2]
            except Exception:
                hit = None
        for k in V18_KEYS:
            out[k].append(hit == k)
    return {k: pd.Series(v, index=d.index) for k, v in out.items()}


def changed_in_v18(d, gen=None):
    """v18 で基準が変わった行（changed_in_v18_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v18_parts(d, gen).values():
        m |= part.fillna(False)
    return m


_V18F = {}


def _frozen_v18():
    """v18 の版（控え *_backup_20261104_before_v19.py）の (特徴量, ルール報酬)。【2026-11-04 v19】
    _frozen_v17 と同じく、関数の中で読む rule_reward_ymulti・reward_features_ymulti を v18 の控えどうしに書き換えて読み込む
    （見込み〔stop_forecast_ymulti〕は v19 で変えていないので今の版を使う）。"""
    if not _V18F:
        import types
        base = os.path.dirname(os.path.abspath(__file__))
        repl = [("import rule_reward_ymulti as RR", "import rule_reward_ymulti_v18f as RR"),
                ("import reward_features_ymulti as rf", "import reward_features_ymulti_v18f as rf")]
        for key, name, fname in (("rf", "reward_features_ymulti_v18f", "reward_features_ymulti_backup_20261104_before_v19.py"),
                                 ("rr", "rule_reward_ymulti_v18f", "rule_reward_ymulti_backup_20261104_before_v19.py")):
            path = os.path.join(base, fname)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            for a, b in repl:
                src = src.replace(a, b)
            m = types.ModuleType(name)
            m.__file__ = path
            sys.modules[name] = m
            exec(compile(src, path, "exec"), m.__dict__)
            _V18F[key] = m
    return _V18F["rf"], _V18F["rr"]


V19_VALUE_TOL = 0.15
V19_KEYS = ["通常運転で定刻に遅れそうなときの惰行（v19）", "そのほか"]


def changed_in_v19_parts(d, gen=None):
    """v19 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。gen は行を評価した世代（_current_form）。

    【2026-11-04 v19・利用者の判断】通常運転で、今惰行すると次駅に定刻（目標の着時刻）から3秒以上遅れる見込みのまま v_std を2km/h 以上下回っているなら、
    惰行は早すぎる惰行（0.4）・力行で v_std まで戻す（0.9）・制動0.1（rule_reward_ymulti.normal_late_coast_case）。v18 と v19 のルール報酬
    （v18 側は控え _frozen_v18）で値が V19_VALUE_TOL 以上動く走行中の行を、この規則が当たるかで分ける。モードの判定は v19 で変えていない。"""
    sf_new, rf_new, rr_new = _frozen_v19()    # 【2026-11-05 v20】新しい側は v19 の控えに固定（今の版は v20 の変更まで含むため）
    rf18, rr18 = _frozen_v18()
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    out = {k: [] for k in V19_KEYS}
    for i, r in enumerate(d.to_dict("records")):
        hit = None
        if run[i]:
            try:
                q18 = _current_form(r, gen)
                sf_new.upgrade_row_v16(q18)
                m18 = rf18.decide_mode(dict(q18))
                v18 = rr18.evaluate(dict(q18), mode=m18)
                q19 = _current_form(r, gen)
                sf_new.upgrade_row_v16(q19)
                m19 = rf_new.decide_mode(dict(q19))
                v19 = rr_new.evaluate(dict(q19), mode=m19)
                if abs(v19 - v18) >= V19_VALUE_TOL:
                    hit = V19_KEYS[0] if rr_new.normal_late_coast_case(dict(q19), m19) is not None else V19_KEYS[1]
            except Exception:
                hit = None
        for k in V19_KEYS:
            out[k].append(hit == k)
    return {k: pd.Series(v, index=d.index) for k, v in out.items()}


def changed_in_v19(d, gen=None):
    """v19 で基準が変わった行（changed_in_v19_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v19_parts(d, gen).values():
        m |= part.fillna(False)
    return m


_V19F = {}


def _frozen_v19():
    """v19 の版（控え *_backup_20261105_before_v20.py）の (見込み, 特徴量, ルール報酬)。【2026-11-05 v20】
    _frozen_v17 と同じく、関数の中で読む stop_forecast_ymulti・rule_reward_ymulti・reward_features_ymulti を v19 の控えどうしに書き換えて読み込む
    （v20 で見込みを「最大60秒」から「所定＋観測した延び」に変えたので、v19 の側は見込みも控えで計算する）。"""
    if not _V19F:
        import types
        base = os.path.dirname(os.path.abspath(__file__))
        repl = [("import stop_forecast_ymulti as SF", "import stop_forecast_ymulti_v19f as SF"),
                ("import rule_reward_ymulti as RR", "import rule_reward_ymulti_v19f as RR"),
                ("import reward_features_ymulti as rf", "import reward_features_ymulti_v19f as rf")]
        for key, name, fname in (("sf", "stop_forecast_ymulti_v19f", "stop_forecast_ymulti_backup_20261105_before_v20.py"),
                                 ("rf", "reward_features_ymulti_v19f", "reward_features_ymulti_backup_20261105_before_v20.py"),
                                 ("rr", "rule_reward_ymulti_v19f", "rule_reward_ymulti_backup_20261105_before_v20.py")):
            path = os.path.join(base, fname)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            for a, b in repl:
                src = src.replace(a, b)
            m = types.ModuleType(name)
            m.__file__ = path
            sys.modules[name] = m
            exec(compile(src, path, "exec"), m.__dict__)
            _V19F[key] = m
    return _V19F["sf"], _V19F["rf"], _V19F["rr"]


V20_VALUE_TOL = 0.15
V20_KEYS = ["信号に従って減速する（案B・v20）", "後続がいるときは到着間隔がそろう着時刻より早く着かない（案C・v20）",
            "駅間停車の見込み（案A: 所定＋観測した延び・v20）", "定刻に遅れそうなときの惰行の判定の時点（v20）", "そのほか"]


def changed_in_v20_parts(d, gen=None):
    """v20 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。gen は行を評価した世代（_current_form）。

    【2026-11-05 v20・利用者の判断】①案A: 駅間停車の見込みを「最大60秒」から「所定＋観測した延び」に（stop_forecast_ymulti.fields_from_raw）
    ②案C: 後続がいるときは到着間隔がそろう着時刻より早く着かない（rule_reward_ymulti.balance_case）③案B: 信号（CBTC）に従って減速する
    （signal_follow_case・信号を+0.5km/h 超えたときの値・ノコギリ運転の「信号現示の低下への対応」は減速する側だけ）。
    v19 と v20 のルール報酬（v19 側は控え _frozen_v19。見込みも控えで計算し直す）で値が V20_VALUE_TOL 以上動く走行中の行を、v20 の側で当たる規則で分ける
    （案B が当たる・信号の近くの行は①、案C は②、見込みの帯〔出入り・上端〕・モードが変わる行は③、v19 の規則の判定の時点〔1歩前の見込み〕で
    当たり方が変わる行は④、それ以外は「そのほか」）。"""
    sf_new, rf_new, rr_new = _frozen_v20()    # 【2026-11-14 v22】新しい側は v20 の控えに固定（今の版は v22 の変更まで含むため）
    sf19, rf19, rr19 = _frozen_v19()
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    out = {k: [] for k in V20_KEYS}
    for i, r in enumerate(d.to_dict("records")):
        hit = None
        if run[i]:
            try:
                q19 = _current_form(r, gen)
                sf19.upgrade_row_v16(q19)
                m19 = rf19.decide_mode(dict(q19))
                v19 = rr19.evaluate(dict(q19), mode=m19)
                q20 = _current_form(r, gen)
                sf_new.upgrade_row_v16(q20)
                m20 = rf_new.decide_mode(dict(q20))
                v20 = rr_new.evaluate(dict(q20), mode=m20)
                if abs(v20 - v19) >= V20_VALUE_TOL:
                    spd, sig = _num_one(q20, "current_speed"), _num_one(q20, "signal_speed")
                    b19 = sf19.band_from_raw(dict(q19))[0]
                    b20 = sf_new.band_from_raw(dict(q20))[0]
                    if rr_new.signal_follow_case(dict(q20)) is not None or (sig > 0.0 and spd > sig - 2.0):
                        hit = V20_KEYS[0]
                    elif rr_new.balance_case(dict(q20), m20) is not None:
                        hit = V20_KEYS[1]
                    elif (b19 != b20 or m19 != m20 or rr19.forecast_case(dict(q19)) is not None
                          or rr_new.forecast_case(dict(q20)) is not None):
                        hit = V20_KEYS[2]                # 帯の出入り・モード・帯の上端（信号に抑えられない速度の上限）が見込みで変わる
                    elif ((rr19.normal_late_coast_case(dict(q19), m19) is None)
                          != (rr_new.normal_late_coast_case(dict(q20), m20) is None)):
                        hit = V20_KEYS[3]                # v19 の規則を判断の時点（1歩前）の見込みで判定するようにした
                    else:
                        hit = V20_KEYS[4]
            except Exception:
                hit = None
        for k in V20_KEYS:
            out[k].append(hit == k)
    return {k: pd.Series(v, index=d.index) for k, v in out.items()}


def _num_one(r, k, default=0.0):
    try:
        v = float(r.get(k))
        return default if v != v else v
    except (TypeError, ValueError):
        return default


def changed_in_v20(d, gen=None):
    """v20 で基準が変わった行（changed_in_v20_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v20_parts(d, gen).values():
        m |= part.fillna(False)
    return m


_V20F = {}


def _frozen_v20():
    """v20 の版（控え *_backup_20261114_before_v22.py）の (見込み, 特徴量, ルール報酬)。【2026-11-14 v22】
    _frozen_v19 と同じく、関数の中で読む stop_forecast_ymulti・rule_reward_ymulti・reward_features_ymulti を v20 の控えどうしに書き換えて読み込む
    （v22 で見込み〔遅れているときは遅延回復の走り〕と帯の上端を変えたので、v20 の側は見込みも控えで計算する）。"""
    if not _V20F:
        import types
        base = os.path.dirname(os.path.abspath(__file__))
        repl = [("import stop_forecast_ymulti as SF", "import stop_forecast_ymulti_v20f as SF"),
                ("import rule_reward_ymulti as RR", "import rule_reward_ymulti_v20f as RR"),
                ("import reward_features_ymulti as rf", "import reward_features_ymulti_v20f as rf")]
        for key, name, fname in (("sf", "stop_forecast_ymulti_v20f", "stop_forecast_ymulti_backup_20261114_before_v22.py"),
                                 ("rf", "reward_features_ymulti_v20f", "reward_features_ymulti_backup_20261114_before_v22.py"),
                                 ("rr", "rule_reward_ymulti_v20f", "rule_reward_ymulti_backup_20261114_before_v22.py")):
            path = os.path.join(base, fname)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            for a, b in repl:
                src = src.replace(a, b)
            m = types.ModuleType(name)
            m.__file__ = path
            sys.modules[name] = m
            exec(compile(src, path, "exec"), m.__dict__)
            _V20F[key] = m
    return _V20F["sf"], _V20F["rf"], _V20F["rr"]


V22_VALUE_TOL = 0.15
V22_KEYS = ["帯の上端45km/h（先行が次駅に止まっている・停止限界まで300m 以内・v22）",
            "遅れているときの駅間停車の見込み（遅延回復の走り）と重なる局面（v22）",
            "先行の発車後に駅の近くは惰行で入る（A・v22）", "そのほか"]


def changed_in_v22_parts(d, gen=None):
    """v22 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。gen は行を評価した世代（_current_form）。

    【2026-11-14 v22・利用者の判断】①団子運転の帯の上端は50km/h のまま、先行が自列車の次駅に止まっている（まだ発車していない）か停止限界まで
    300m 以内なら45km/h（stop_forecast_ymulti.band_target_top）②遅れていて遅延回復が要るときの駅間停車の見込みは遅延回復の規則どおりの走りで計算し
    （fields_from_raw の rec）、遅延回復の走りでは追いつくが標準運転では追いつかない局面は駅間停車防止と遅延回復の両方を示す（rec_overlap。既定は帯）
    ③先行の発車後の再加速（v13）で、駅まで600m 以内・30km/h 以上で惰行で駅に届くなら惰行で入る（rule_reward_ymulti.coast_in_case）。
    v20 と v22 のルール報酬（v20 側は控え _frozen_v20。見込みも控えで計算し直す）で、既定のモード（decide_mode）で値が V22_VALUE_TOL 以上動く走行中の行を、
    v22 の側で当たる規則で分ける（③が当たる行・帯の上端が変わる行〔①〕・見込み／帯の出入り／モードが変わる行〔②〕・それ以外）。
    モードだけが変わり値が動かない行は数えない（v18 と同じ）。"""
    sf_new, rf_new, rr_new = _frozen_v23()    # 【2026-11-16 v24】新しい側は v23 の控えに固定（今の版は v24 の変更まで含むため。v23 は規則を変えていない）
    sf20, rf20, rr20 = _frozen_v20()
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    out = {k: [] for k in V22_KEYS}
    for i, r in enumerate(d.to_dict("records")):
        hit = None
        if run[i]:
            try:
                q20 = _current_form(r, gen)
                sf20.upgrade_row_v16(q20)
                m20 = rf20.decide_mode(dict(q20))
                v20 = rr20.evaluate(dict(q20), mode=m20)
                q22 = _current_form(r, gen)
                sf_new.upgrade_row_v16(q22)
                m22 = rf_new.decide_mode(dict(q22))
                v22 = rr_new.evaluate(dict(q22), mode=m22)
                if abs(v22 - v20) >= V22_VALUE_TOL:
                    b20 = sf20.band_from_raw(dict(q20))
                    b22 = sf_new.band_from_raw(dict(q22))
                    reac = rr_new.after_overstay_reaccel_case(dict(q22))
                    if reac is not None and "惰行で駅に入る" in reac[0]:
                        hit = V22_KEYS[2]
                    elif (b20[0] and b22[0] and m20 == m22 and b20[2] is not None and b22[2] is not None
                          and abs(float(b20[2]) - float(b22[2])) > 0.05):
                        hit = V22_KEYS[0]
                    elif b20[0] != b22[0] or m20 != m22 or sf_new.rec_overlap(dict(q22)) or _num_one(q22, "fc_rec_on") >= 0.5:
                        hit = V22_KEYS[1]
                    else:
                        hit = V22_KEYS[3]
            except Exception:
                hit = None
        for k in V22_KEYS:
            out[k].append(hit == k)
    return {k: pd.Series(v, index=d.index) for k, v in out.items()}


def changed_in_v22(d, gen=None):
    """v22 で基準が変わった行（changed_in_v22_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v22_parts(d, gen).values():
        m |= part.fillna(False)
    return m


def changed_in_v23_parts(d, gen=None):
    """【2026-11-15 v23・利用者の判断】指令の内容で留まるか出発するかを LLM が判断し、指令の時間（目安）を示さない・使わない。

    今までの学習データの行は基準が変わらない: 規則の下書きの既定の判断（rule_reward_ymulti.dispatch_judgment）は hold_recommended で、
    v22 の「長くかかる指令の先行がまだ当該駅にいれば待つ」と同じ行に当たる（運転調整は v22 も待たない）。v22 までの指令の行は指令の時間で
    見込んだ状態（特徴量 dispatch_expected_dwell が正・先行クリア残時間が指令の時間の残り）で、v23 の環境はこの状態を作らない（別の状態として残る）。
    v23 で新しく出会う状態（指令の時間なしの見込み・長い停車・運転調整の3通りの本文）は評価用データ v23 で評価する。"""
    return {"なし": pd.Series(False, index=d.index)}


def changed_in_v23(d, gen=None):
    m = pd.Series(False, index=d.index)
    for part in changed_in_v23_parts(d, gen).values():
        m |= part.fillna(False)
    return m


_V23F = {}


def _frozen_v23():
    """v23 の版（控え *_backup_20261116_before_v24.py）の (見込み, 特徴量, ルール報酬)。【2026-11-16 v24】
    _frozen_v20 と同じく、関数の中で読む stop_forecast_ymulti・rule_reward_ymulti・reward_features_ymulti を v23 の控えどうしに書き換えて読み込む。"""
    if not _V23F:
        import types
        base = os.path.dirname(os.path.abspath(__file__))
        repl = [("import stop_forecast_ymulti as SF", "import stop_forecast_ymulti_v23f as SF"),
                ("import rule_reward_ymulti as RR", "import rule_reward_ymulti_v23f as RR"),
                ("import reward_features_ymulti as rf", "import reward_features_ymulti_v23f as rf")]
        for key, name, fname in (("sf", "stop_forecast_ymulti_v23f", "stop_forecast_ymulti_backup_20261116_before_v24.py"),
                                 ("rf", "reward_features_ymulti_v23f", "reward_features_ymulti_backup_20261116_before_v24.py"),
                                 ("rr", "rule_reward_ymulti_v23f", "rule_reward_ymulti_backup_20261116_before_v24.py")):
            path = os.path.join(base, fname)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            for a, b in repl:
                src = src.replace(a, b)
            m = types.ModuleType(name)
            m.__file__ = path
            sys.modules[name] = m
            exec(compile(src, path, "exec"), m.__dict__)
            _V23F[key] = m
    return _V23F["sf"], _V23F["rf"], _V23F["rr"]


V24_VALUE_TOL = 0.15
V24_KEYS = ["指令で出発したあとの団子運転の帯（v24）", "そのほか"]


def changed_in_v24_parts(d, gen=None):
    """v24 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。gen は行を評価した世代（_current_form）。

    【2026-11-16 v24・利用者の判断】「出発してよい」と判断した指令（運転調整など）で出発したあと、当該駅が次駅で先行がまだ当該駅を発車していない
    あいだは、発車した直後から団子運転の帯で走る（stop_forecast_ymulti.dispatch_go_band）。延びを観測して惰行するのは見込みで抑えられるときだけ。
    v23 と v24 のルール報酬（v23 側は控え _frozen_v23）で、既定のモード（decide_mode）で値が V24_VALUE_TOL 以上動く走行中の行
    （指令の当該駅が次駅の行だけを調べる。ほかの行は v24 で変わらない）。帯（dispatch_go_band）が当たる行は「指令で出発したあとの帯」。"""
    import stop_forecast_ymulti as sf_new
    import reward_features_ymulti as rf_new
    import rule_reward_ymulti as rr_new
    sf23, rf23, rr23 = _frozen_v23()
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    dtype = d["dispatch_type"].astype(str) if "dispatch_type" in d.columns else pd.Series("none", index=d.index)
    ahead = _num(d, "dispatch_station_ahead").fillna(-1.0).values if "dispatch_station_ahead" in d.columns else [-1.0] * len(d)
    cand = run & ~dtype.isin(["none", "nan", ""]).values & (pd.Series(ahead, index=d.index) == 1.0).values
    out = {k: [] for k in V24_KEYS}
    for i, r in enumerate(d.to_dict("records")):
        hit = None
        if cand[i]:
            try:
                q23 = _current_form(r, gen)
                sf23.upgrade_row_v16(q23)
                m23 = rf23.decide_mode(dict(q23))
                v23 = rr23.evaluate(dict(q23), mode=m23)
                q24 = _current_form(r, gen)
                sf_new.upgrade_row_v16(q24)
                m24 = rf_new.decide_mode(dict(q24))
                v24 = rr_new.evaluate(dict(q24), mode=m24)
                if abs(v24 - v23) >= V24_VALUE_TOL:
                    hit = V24_KEYS[0] if sf_new.dispatch_go_band(dict(q24)) else V24_KEYS[1]
            except Exception:
                hit = None
        for k in V24_KEYS:
            out[k].append(hit == k)
    return {k: pd.Series(v, index=d.index) for k, v in out.items()}


def changed_in_v24(d, gen=None):
    """v24 で基準が変わった行（changed_in_v24_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v24_parts(d, gen).values():
        m |= part.fillna(False)
    return m


_V24F = {}


def _frozen_v24():
    """v24 の版（控え *_backup_20261120_before_ext5.py）の (見込み, 特徴量, ルール報酬)。【2026-11-20 v25】_frozen_v23 と同じ作り。"""
    if not _V24F:
        import types
        base = os.path.dirname(os.path.abspath(__file__))
        repl = [("import stop_forecast_ymulti as SF", "import stop_forecast_ymulti_v24f as SF"),
                ("import rule_reward_ymulti as RR", "import rule_reward_ymulti_v24f as RR"),
                ("import reward_features_ymulti as rf", "import reward_features_ymulti_v24f as rf")]
        for key, name, fname in (("sf", "stop_forecast_ymulti_v24f", "stop_forecast_ymulti_backup_20261120_before_ext5.py"),
                                 ("rf", "reward_features_ymulti_v24f", "reward_features_ymulti_backup_20261120_before_ext5.py"),
                                 ("rr", "rule_reward_ymulti_v24f", "rule_reward_ymulti_backup_20261120_before_ext5.py")):
            path = os.path.join(base, fname)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            for a, b in repl:
                src = src.replace(a, b)
            m = types.ModuleType(name)
            m.__file__ = path
            sys.modules[name] = m
            exec(compile(src, path, "exec"), m.__dict__)
            _V24F[key] = m
    return _V24F["sf"], _V24F["rf"], _V24F["rr"]


V25_VALUE_TOL = 0.15
V25_KEYS = ["急な下りの抑速（v25）"]


def changed_in_v25_parts(d, gen=None):
    """v25 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。gen は行を評価した世代（_current_form）。

    【2026-11-20 v25・利用者の判断】遅延回復の急な下り（10‰ 以上の下り勾配）の抑速（rule_reward_ymulti.steep_down_case）と、抑速の制動⇔惰行を
    ノコギリ運転にしない除外。v24 と v25 のルール報酬（v24 側は控え _frozen_v24）で、既定のモード（decide_mode）で値が V25_VALUE_TOL 以上動く走行中の行。
    調べるのは、今の勾配か2秒前あたりの位置の勾配が CFG.STEEP_DOWN_GRADE 以下の行だけ（ほかの行は v25 で変わらない）。"""
    import stop_forecast_ymulti as sf_new
    import reward_features_ymulti as rf_new
    import rule_reward_ymulti as rr_new
    import required_speed_ymulti as rsm
    sf24, rf24, rr24 = _frozen_v24()
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    g = _num(d, "current_gradient").fillna(0.0).values
    pos = _num(d, "position").values
    v = _num(d, "current_speed").fillna(0.0).values
    out = {k: [] for k in V25_KEYS}
    for i, r in enumerate(d.to_dict("records")):
        hit = None
        steep = g[i] <= CFG.STEEP_DOWN_GRADE + 1e-9
        if run[i] and not steep and pos[i] == pos[i]:
            steep = rsm.grade_at(pos[i] - max(v[i], 0.0) / 3600.0 * 2.0) <= CFG.STEEP_DOWN_GRADE + 1e-9
        if run[i] and steep:
            try:
                q24 = _current_form(r, gen)
                sf24.upgrade_row_v16(q24)
                v24 = rr24.evaluate(dict(q24), mode=rf24.decide_mode(dict(q24)))
                q25 = _current_form(r, gen)
                sf_new.upgrade_row_v16(q25)
                v25 = rr_new.evaluate(dict(q25), mode=rf_new.decide_mode(dict(q25)))
                if abs(v25 - v24) >= V25_VALUE_TOL:
                    hit = V25_KEYS[0]
            except Exception:
                hit = None
        for k in V25_KEYS:
            out[k].append(hit == k)
    return {k: pd.Series(v_, index=d.index) for k, v_ in out.items()}


def changed_in_v25(d, gen=None):
    """v25 で基準が変わった行（changed_in_v25_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v25_parts(d, gen).values():
        m |= part.fillna(False)
    return m


_V25F = {}


def _frozen_v25():
    """v25 の版のルール報酬（控え rule_reward_ymulti_backup_20261121_before_v26.py）。【2026-11-21 v26】見込み（stop_forecast）・特徴量（reward_features）は
    v26 で変わらないので今の版を使う（特徴量が見る spacing_front_case は「当たるか」と目安の速度だけで、v26 で変わらない）。"""
    if not _V25F:
        import types
        base = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(base, "rule_reward_ymulti_backup_20261121_before_v26.py")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        m = types.ModuleType("rule_reward_ymulti_v25f")
        m.__file__ = path
        sys.modules["rule_reward_ymulti_v25f"] = m
        exec(compile(src, path, "exec"), m.__dict__)
        _V25F["rr"] = m
    return _V25F["rr"]


V26_VALUE_TOL = 0.15
V26_KEYS = ["前詰まりで目安より遅いときの惰行（v26）"]


def changed_in_v26_parts(d, gen=None):
    """v26 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。gen は行を評価した世代（_current_form）。

    【2026-11-21 v26・利用者の判断】前詰まりで目安の速度より遅いときの惰行（rule_reward_ymulti.spacing_front_case）。v25 と v26 のルール報酬
    （v25 側は控え _frozen_v25）で、既定のモード（decide_mode）で値が V26_VALUE_TOL 以上動く走行中の行。調べるのは、後続がいて乖離が負・
    駅出発直後か巡航・目安の下限（CFG.SPACING_FRONT_LOW_KMH）＋2km/h より遅い行だけ（ほかの行は v26 で変わらない）。"""
    import stop_forecast_ymulti as sf_new
    import reward_features_ymulti as rf_new
    import rule_reward_ymulti as rr_new
    rr25 = _frozen_v25()
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    dev = _num(d, "headway_deviation").fillna(0.0).values
    v = _num(d, "current_speed").fillna(99.0).values
    ph = d["phase"].astype(str) if "phase" in d.columns else pd.Series("", index=d.index)
    phase_ok = (ph.str.startswith("駅出発直後") | ph.str.startswith("巡航")).values
    bi = d["backward_info"].astype(str) if "backward_info" in d.columns else pd.Series("後続列車なし", index=d.index)
    bwd = (~bi.str.contains("後続列車なし")).values
    cand = run & (dev < 0.0) & phase_ok & (v < CFG.SPACING_FRONT_LOW_KMH + 2.0) & bwd
    out = {k: [] for k in V26_KEYS}
    for i, r in enumerate(d.to_dict("records")):
        hit = None
        if cand[i]:
            try:
                q = _current_form(r, gen)
                sf_new.upgrade_row_v16(q)
                mode = rf_new.decide_mode(dict(q))
                if abs(rr_new.evaluate(dict(q), mode=mode) - rr25.evaluate(dict(q), mode=mode)) >= V26_VALUE_TOL:
                    hit = V26_KEYS[0]
            except Exception:
                hit = None
        for k in V26_KEYS:
            out[k].append(hit == k)
    return {k: pd.Series(v_, index=d.index) for k, v_ in out.items()}


def changed_in_v26(d, gen=None):
    """v26 で基準が変わった行（changed_in_v26_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v26_parts(d, gen).values():
        m |= part.fillna(False)
    return m


_V26F = {}


def _frozen_v26():
    """v26 の版のルール報酬（控え rule_reward_ymulti_backup_20261124_before_v27.py）。【2026-11-24 v27】見込み（stop_forecast）は v27 で変わらず、
    特徴量（reward_features）は v27 の列を末尾に足しただけ（既存の列の計算は同じ）なので今の版を使う。"""
    if not _V26F:
        import types
        base = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(base, "rule_reward_ymulti_backup_20261124_before_v27.py")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        m = types.ModuleType("rule_reward_ymulti_v26f")
        m.__file__ = path
        sys.modules["rule_reward_ymulti_v26f"] = m
        exec(compile(src, path, "exec"), m.__dict__)
        _V26F["rr"] = m
    return _V26F["rr"]


V27_VALUE_TOL = 0.15
V27_KEYS = ["制限速度を超えないための制動・制限速度の超過（v27）"]
V27_NEAR_KMH = 8.0     # 調べる行: 上限（制限速度。前方で下がるならその速度）の何km/h 手前より速いか（制動の行は判断した時点で＋2.5km/h 速い）


def changed_in_v27_parts(d, gen=None):
    """v27 で基準が変わった行を、理由ごとのマスクで返す（{理由: マスク}）。gen は行を評価した世代（_current_form）。

    【2026-11-24 v27・利用者の依頼】制限速度を超えないための制動（rule_reward_ymulti.limit_guard_case）・制限速度の超過（limit_over_case）・
    その制動と惰行の切り替えをノコギリ運転にしない除外（limit_guard_switch）。v26 と v27 のルール報酬（v26 側は控え _frozen_v26）で、
    既定のモード（decide_mode）で値が V27_VALUE_TOL 以上動く走行中の行。調べるのは山形の行（ATC の先読みの線 atc_signal_speed が無い）で、
    記録の速度が上限（制限速度。前方で制限速度が下がるならその速度）の V27_NEAR_KMH 手前より速い行だけ（ほかの行は v27 で変わらない）。"""
    import stop_forecast_ymulti as sf_new
    import rule_reward_ymulti as rr_new
    rr26 = _frozen_v26()
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    atc = (_num(d, "atc_signal_speed").fillna(0.0) if "atc_signal_speed" in d.columns
           else pd.Series(0.0, index=d.index)).values
    v = _num(d, "current_speed").fillna(0.0).values
    lim = _num(d, "speed_limit").fillna(0.0).values
    nli = d["next_limit_info"].astype(str).values if "next_limit_info" in d.columns else [""] * len(d)
    out = {k: [] for k in V27_KEYS}
    for i, r in enumerate(d.to_dict("records")):
        hit = None
        top = lim[i]
        if run[i] and atc[i] <= 0.0 and top > 0.0:
            fl, _dm, v_new = rf_now.extract_limit_info(nli[i]) if nli[i] not in ("", "nan", "None") else (0.0, 0.0, 0.0)
            if fl >= 0.5 and 0.0 < v_new < top:
                top = v_new
            if v[i] >= top - V27_NEAR_KMH:
                try:
                    q = _current_form(r, gen)
                    sf_new.upgrade_row_v16(q)
                    mode = rf_now.decide_mode(dict(q))
                    if abs(rr_new.evaluate(dict(q), mode=mode) - rr26.evaluate(dict(q), mode=mode)) >= V27_VALUE_TOL:
                        hit = V27_KEYS[0]
                except Exception:
                    hit = None
        for k in V27_KEYS:
            out[k].append(hit == k)
    return {k: pd.Series(v_, index=d.index) for k, v_ in out.items()}


def changed_in_v27(d, gen=None):
    """v27 で基準が変わった行（changed_in_v27_parts の和）。"""
    m = pd.Series(False, index=d.index)
    for part in changed_in_v27_parts(d, gen).values():
        m |= part.fillna(False)
    return m


_V27F = {}


def _frozen_v27():
    """v27 の版のルール報酬（控え rule_reward_ymulti_backup_20261126_before_v28.py）。【2026-11-26 v28】見込み・特徴量は v28 で変わらない。"""
    if not _V27F:
        import types
        base = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(base, "rule_reward_ymulti_backup_20261126_before_v28.py")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        m = types.ModuleType("rule_reward_ymulti_v27f")
        m.__file__ = path
        sys.modules["rule_reward_ymulti_v27f"] = m
        exec(compile(src, path, "exec"), m.__dict__)
        _V27F["rr"] = m
    return _V27F["rr"]


V28_VALUE_TOL = 0.15


def _t28_port():
    """【2026-12-04 t28】東西線の作り直し（YMULTI_ROUTE=tozai）で、v28・v29 を東西線にも当てているか（CFG.T28_PORT_V28_V29）。
    当てているなら、東西線の行（atc_signal_speed を持つ行）も v28・v29 の「基準が変わった行」を調べる。t27 で評価した東西線の行（世代 v26 扱い）の
    うち、駅で間隔がそろうまで留まる局面・重なる局面で遅延回復を選んだ行は、t28 の基準では使えない（評価し直す）。"""
    return CFG.LINE == "tozai" and bool(getattr(CFG, "T28_PORT_V28_V29", False))


def changed_in_v28(d, gen=None):
    """v28 で基準が変わった行（v27 と v28 のルール報酬で V28_VALUE_TOL 以上動く停車中の行）。【2026-11-26 v28・利用者の判断】
    発車予定を過ぎて留まっていて乖離 −60〜−10秒の行（間隔がそろうまで留まる）。調べるのは山形の停車中で、後続がいて乖離が −10秒以下の行だけ。"""
    import rule_reward_ymulti as rr_new
    rr27 = _frozen_v27()
    dw = (_num(d, "is_dwelling").fillna(0) >= 0.5).values
    atc = (_num(d, "atc_signal_speed").fillna(0.0) if "atc_signal_speed" in d.columns
           else pd.Series(0.0, index=d.index)).values
    dev = _num(d, "headway_deviation").fillna(0.0).values
    bwd = (~d["backward_info"].astype(str).str.contains("後続列車なし")).values if "backward_info" in d.columns else [False] * len(d)
    tz = _t28_port()          # 【2026-12-04 t28】東西線の行も調べる（東西線の作り直しのときだけ。t27 までの東西線の行は v28 の規則で評価していない）
    out = []
    for i, r in enumerate(d.to_dict("records")):
        hit = False
        if dw[i] and (atc[i] <= 0.0 or tz) and bwd[i] and dev[i] <= -CFG.SPACING_HOLD_END_S:
            try:
                q = _current_form(r, gen)
                hit = abs(rr_new.evaluate(dict(q), mode="hold_at_station") - rr27.evaluate(dict(q), mode="hold_at_station")) >= V28_VALUE_TOL
            except Exception:
                hit = False
        out.append(hit)
    return pd.Series(out, index=d.index)


def changed_in_v29(d, gen=None):
    """v29 で基準が変わった行: 駅間停車防止と遅延回復が重なる局面（今の形に直した行で stop_forecast_ymulti.rec_overlap）で、
    LLM が遅延回復を選んだ（llm_mode が delay_recovery）走行中の山形の行。【2026-11-27 v29・利用者の判断】v29 はこの局面で駅間停車防止（帯）を
    優先するので、遅延回復の表で付けたラベルは使えない（駅間停車防止を選んだ行は帯で付けているので変わらない）。"""
    import stop_forecast_ymulti as SF
    llm = d["llm_mode"].astype(str).values if "llm_mode" in d.columns else [""] * len(d)
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    atc = (_num(d, "atc_signal_speed").fillna(0.0) if "atc_signal_speed" in d.columns
           else pd.Series(0.0, index=d.index)).values
    tz = _t28_port()          # 【2026-12-04 t28】東西線の行も調べる
    out = []
    for i, r in enumerate(d.to_dict("records")):
        hit = False
        if run[i] and (atc[i] <= 0.0 or tz) and llm[i] == "delay_recovery":
            try:
                hit = bool(SF.rec_overlap(_current_form(r, gen)))
            except Exception:
                hit = False
        out.append(hit)
    return pd.Series(out, index=d.index)


V30_VALUE_TOL = 0.15


def changed_in_v30(d, gen=None):
    """v30 で基準が変わった行（v29 と v30 のルール報酬で V30_VALUE_TOL 以上動く日中の山形の行）。【2026-12-04 v30・利用者の判断】
    v29 の値は CFG.DAYTIME_HEADWAY_S を0にして同じ規則で求める（日中の規則はこの値が0なら使わない）。調べるのは予定の運転間隔（無ければ
    standard_headway）が CFG.DAYTIME_HEADWAY_S 以上の行だけ。"""
    import rule_reward_ymulti as rr_new
    th = float(getattr(CFG, "DAYTIME_HEADWAY_S", 0.0) or 0.0)
    if th <= 0.0 or CFG.LINE == "tozai":
        return pd.Series(False, index=d.index)
    hw = _num(d, "standard_headway").fillna(0.0)
    if "planned_interval" in d.columns:
        pi = _num(d, "planned_interval")
        hw = pi.where(pi > 0.0, hw).fillna(hw)
    cand = (hw >= th).values
    out = []
    for i, r in enumerate(d.to_dict("records")):
        hit = False
        if cand[i]:
            try:
                q = dict(_current_form(r, gen))
                q.pop("mode", None)
                v30 = rr_new.evaluate(dict(q))
                old = CFG.DAYTIME_HEADWAY_S
                CFG.DAYTIME_HEADWAY_S = 0.0
                try:
                    v29 = rr_new.evaluate(dict(q))
                finally:
                    CFG.DAYTIME_HEADWAY_S = old
                hit = abs(v30 - v29) >= V30_VALUE_TOL
            except Exception:
                hit = False
        out.append(hit)
    return pd.Series(out, index=d.index)


V31_VALUE_TOL = 0.15


def changed_in_v31(d, gen=None):
    """v31 で基準が変わった行（v31 の切り替え〔CFG.HOLD_ONLY_IF_LEADER_DELAYED〕を外したときと入れたときの規則の値が V31_VALUE_TOL 以上動く
    停車中の行）。【2026-12-04 v31（東西線 t29）・利用者の判断】先行の遅れを観測していなければ、状況②③でも状況①（駅で備えて待たない）。
    切り替えが入っていない路線（山形の既定）では空。"""
    import rule_reward_ymulti as rr_new
    if not bool(getattr(CFG, "HOLD_ONLY_IF_LEADER_DELAYED", False)):
        return pd.Series(False, index=d.index)
    dw = (_num(d, "is_dwelling").fillna(0) >= 0.5).values
    clear = _num(d, "forward_clear_remaining_time").fillna(0.0).values
    reach = _num(d, "time_to_stop_limit").fillna(0.0).values
    out = []
    for i, r in enumerate(d.to_dict("records")):
        hit = False
        if dw[i] and clear[i] > reach[i] - 30.0:
            try:
                q = dict(_current_form(r, gen))
                q.pop("mode", None)
                v_new = rr_new.evaluate(dict(q))
                CFG.HOLD_ONLY_IF_LEADER_DELAYED = False
                try:
                    v_old = rr_new.evaluate(dict(q))
                finally:
                    CFG.HOLD_ONLY_IF_LEADER_DELAYED = True
                hit = abs(v_new - v_old) >= V31_VALUE_TOL
            except Exception:
                hit = False
        out.append(hit)
    return pd.Series(out, index=d.index)


def changed_in_v32(d, gen=None):
    """v32（東西線 t30）で基準が変わった行（CFG.T30_HOLD_FRONT を外したときと入れたときの規則の値が V31_VALUE_TOL 以上動く停車中の行）。
    【2026-12-11 t30・利用者の判断「P3 を採用」】後ろの列車は遅れた先行のために駅で待たない（指令が無ければ状況②③でも状況①）・前の列車が駅で
    留まり始める乖離 30秒・乖離に後続が手前の区間の余裕時分で取り戻せる分を足す。切り替えが入っていない路線（山形）では空。"""
    import rule_reward_ymulti as rr_new
    if not bool(getattr(CFG, "T30_HOLD_FRONT", False)):
        return pd.Series(False, index=d.index)
    dw = (_num(d, "is_dwelling").fillna(0) >= 0.5).values
    out = []
    for i, r in enumerate(d.to_dict("records")):
        hit = False
        if dw[i]:
            try:
                q = dict(_current_form(r, gen))
                q.pop("mode", None)
                v_new = rr_new.evaluate(dict(q))
                CFG.T30_HOLD_FRONT = False
                try:
                    v_old = rr_new.evaluate(dict(q))
                finally:
                    CFG.T30_HOLD_FRONT = True
                hit = abs(v_new - v_old) >= V31_VALUE_TOL
            except Exception:
                hit = False
        out.append(hit)
    return pd.Series(out, index=d.index)


def changed_in_v33(d, gen=None):
    """v33（東西線 t31）で基準が変わった行（CFG.T31_OBSERVED_COAST を外したときと入れたときの規則の値が V31_VALUE_TOL 以上動く走行中の行）。
    【2026-12-14 t31・利用者の判断「東西線だけ惰行に合わせて（先行にぶつからず、かつ駅までまだ距離がある場合は加速してもよい）」】這う規則の
    「目安の速度まで力行している途中」は這うための力行（5km/h 以下から・駅の発車から）だけ・延びを観測した時点で加速していた列車は惰行・
    帯の中で延びを観測しても見込みで追いつかず次駅まで遠ければ帯のまま。切り替えが入っていない路線（山形）では空。"""
    import rule_reward_ymulti as rr_new
    if not bool(getattr(CFG, "T31_OBSERVED_COAST", False)):
        return pd.Series(False, index=d.index)
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    out = []
    for i, r in enumerate(d.to_dict("records")):
        hit = False
        if run[i]:
            try:
                q = dict(_current_form(r, gen))
                v_new = rr_new.evaluate(dict(q))
                CFG.T31_OBSERVED_COAST = False
                try:
                    v_old = rr_new.evaluate(dict(q))
                finally:
                    CFG.T31_OBSERVED_COAST = True
                hit = abs(v_new - v_old) >= V31_VALUE_TOL
            except Exception:
                hit = False
        out.append(hit)
    return pd.Series(out, index=d.index)


def changed_in_v34(d, gen=None):
    """v34（東西線 t32）で基準が変わった行（CFG.T32_STEEP_BAND を外したときと入れたときの規則の値が V31_VALUE_TOL 以上動く走行中の行）。
    【2026-12-15 t32・利用者の依頼「先行列車接近時に門前仲町-茅場町間で低速で走るのは良いが何度も加減速をしているのを解決したい」】
    急な勾配の近くでは団子運転の帯の下端を下げる（各ノッチを CFG.T32_PHASE_S 秒以上続けられる幅）・急な下りでは上端を超えて始めた制動を
    下端まで続け、帯の中・下端より遅いときは惰行で上がる。切り替えが入っていない路線（山形）では空。"""
    import rule_reward_ymulti as rr_new
    if not bool(getattr(CFG, "T32_STEEP_BAND", False)):
        return pd.Series(False, index=d.index)
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    out = []
    for i, r in enumerate(d.to_dict("records")):
        hit = False
        if run[i]:
            try:
                q = dict(_current_form(r, gen))
                v_new = rr_new.evaluate(dict(q))
                CFG.T32_STEEP_BAND = False
                try:
                    v_old = rr_new.evaluate(dict(q))
                finally:
                    CFG.T32_STEEP_BAND = True
                hit = abs(v_new - v_old) >= V31_VALUE_TOL
            except Exception:
                hit = False
        out.append(hit)
    return pd.Series(out, index=d.index)


def changed_in_v35(d, gen=None):
    """v35（東西線 t33）で基準が変わった行（CFG.T33_RUN_ON_SCHEDULE を外したときと入れたときで、規則の値が V31_VALUE_TOL 以上動くか、
    運転モードの判定〔reward_features_ymulti.decide_mode〕が変わる走行中の行）。
    【2026-12-17 t33・利用者の判断「案1」】走行中、後続がいて乖離が負（前が詰まり後ろが空いている）でも、先行に抑えられる見込み（駅間停車防止）が
    無ければ間隔調整モードを示さず通常運転（標準運転曲線に従う）で評価し、間隔の調整は駅の発車判断（t30）に任せる。案C を当てず、v19 の目標の着時刻を
    今の遅れまでにする。モードだけが変わる行も含める（プロンプトに示す運転モードが変わり、LLM はそのモードの考え方で評価するため）。
    切り替えが入っていない路線（山形）では空。"""
    import rule_reward_ymulti as rr_new
    import reward_features_ymulti as rf_cur
    if not bool(getattr(CFG, "T33_RUN_ON_SCHEDULE", False)):
        return pd.Series(False, index=d.index)
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    out = []
    for i, r in enumerate(d.to_dict("records")):
        hit = False
        if run[i]:
            try:
                q = dict(_current_form(r, gen))
                q.pop("mode", None)
                v_new, m_new = rr_new.evaluate(dict(q)), rf_cur.decide_mode(dict(q))
                CFG.T33_RUN_ON_SCHEDULE = False
                try:
                    v_old, m_old = rr_new.evaluate(dict(q)), rf_cur.decide_mode(dict(q))
                finally:
                    CFG.T33_RUN_ON_SCHEDULE = True
                hit = abs(v_new - v_old) >= V31_VALUE_TOL or m_new != m_old
            except Exception:
                hit = False
        out.append(hit)
    return pd.Series(out, index=d.index)



def changed_in_v36(d, gen=None):
    """v36（東西線 t34）で基準が変わった行（CFG.T34_V19_TIGHT を外したときと入れたときの規則の値が V31_VALUE_TOL 以上動く走行中の行）。
    【2026-12-17 t34・利用者の判断「t34を入れて」】通常運転の「定刻に遅れそうなときの惰行」（v19・rule_reward_ymulti.normal_late_coast_case）の
    しきい値を v_std より1km/h 以上遅い・定刻に1秒以上遅れる見込み・力行の余地8秒以上に締める（t33 は 2km/h・3秒・15秒）。
    切り替えが入っていない路線（山形）では空。"""
    import rule_reward_ymulti as rr_new
    if not bool(getattr(CFG, "T34_V19_TIGHT", False)):
        return pd.Series(False, index=d.index)
    run = (_num(d, "is_dwelling").fillna(0) < 0.5).values
    out = []
    for i, r in enumerate(d.to_dict("records")):
        hit = False
        if run[i]:
            try:
                q = dict(_current_form(r, gen))
                v_new = rr_new.evaluate(dict(q))
                CFG.T34_V19_TIGHT = False
                try:
                    v_old = rr_new.evaluate(dict(q))
                finally:
                    CFG.T34_V19_TIGHT = True
                hit = abs(v_new - v_old) >= V31_VALUE_TOL
            except Exception:
                hit = False
        out.append(hit)
    return pd.Series(out, index=d.index)

CHANGES = [("v3", changed_in_v3), ("v4", changed_in_v4), ("v5", changed_in_v5), ("v6", changed_in_v6),
           ("v7", changed_in_v7), ("v8", changed_in_v8), ("v9", changed_in_v9), ("v10", changed_in_v10),
           ("v11", changed_in_v11), ("v12", changed_in_v12), ("v13", changed_in_v13), ("v14", changed_in_v14),
           ("v15", changed_in_v15), ("v16", changed_in_v16), ("v17", changed_in_v17), ("v18", changed_in_v18),
           ("v19", changed_in_v19), ("v20", changed_in_v20), ("v22", changed_in_v22), ("v23", changed_in_v23),
           ("v24", changed_in_v24), ("v25", changed_in_v25), ("v26", changed_in_v26), ("v27", changed_in_v27), ("v28", changed_in_v28),
           ("v29", changed_in_v29), ("v30", changed_in_v30), ("v31", changed_in_v31), ("v32", changed_in_v32), ("v33", changed_in_v33),
           ("v34", changed_in_v34), ("v35", changed_in_v35), ("v36", changed_in_v36)]


def outdated_mask(d, gen):
    """世代 gen で評価された行のうち、その後の修正で基準が変わった行。

    【2026-10-30 v16】v15 までの判定は、v16 の形に直した行を元の値に戻した写し（_v15_frame）で行う。"""
    m = pd.Series(False, index=d.index)
    e = _v15_frame(d)
    for v, fn in CHANGES:
        if ORDER[v] > ORDER[gen]:
            m |= (fn(d, gen) if v in ("v16", "v17", "v18", "v19", "v20", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36") else fn(e))      # 【2026-11-04】v16・v17 も世代を渡す（_current_form）
    return m
