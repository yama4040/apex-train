# -*- coding: utf-8 -*-
"""
評価済みのLLMラベルから、報酬NNの学習データ置き場（train_reward_csv_direct_Yamagata/）を作り直す
（2026-10-06・設計メモ §10.26。2026-10-09 v6 で §10.30 の2点を追加）。

評価は追記され続けるので、その時点の正常な行をスナップショットとして書き出す（評価中の出力ファイルは
`--resume` が読むので動かさない）。**プロンプトの世代ごとに規則を当てる**:

    評価済ログ_Yamagata/              v2（2026-09-29〜10-06 のプロンプト）
    評価済ログ_Yamagata_visited/      v3（2026-10-06 修正後）。DQNが訪れた状態の評価
    評価済ログ_Yamagata_reeval/       v3。過去の世代の状態の評価し直し
    評価済ログ_Yamagata_reeval_hold/  v5（2026-10-07 修正後）。通常運転の巡航・後続ありの行など
    評価済ログ_Yamagata_v5/           v5。汎用CSVの続きの評価
    評価済ログ_Yamagata_v6_reeval/    v6（2026-10-09 修正後）。基準が変わった行・矛盾した行の評価し直し
    評価済ログ_Yamagata_v6_gap/       v6。網羅性の足りない状態の評価
    評価済ログ_Yamagata_v6/           v6。汎用CSVの続きの評価
    どの世代の行がどの修正で基準が変わったかは prompt_versions_ymulti.py にまとめてある。

学習から外す行（2026-10-09）
    ① 基準が変わった行（その世代より後の修正で規則が変わった行。新しい基準で評価し直したラベルを使う）
    ② 矛盾したラベル（プロンプトの数値の規則から大きく外れた行。label_checks_ymulti.py）
    ③ ノッチを切り替えた瞬間の行（2026-10-09 まで環境が記録の後にノッチの履歴を更新していたため、
       継続時間・直前のノッチが1つずれていた。replay_states_ymulti.py が直した環境で作り直して見分ける）。
       3ノッチの組は組ごと評価し直すので全部外す。v6 の評価（直した環境で作った行）には当てない
    駅停車中の行は、継続時間・直前のノッチを直した記録順の値に置き換えて使う（停車中の評価基準は
    これらを使わないのでラベルはそのまま使える）
    外した行は `train_reward_csv_direct_Yamagata_退避/作り直しで除外__<出力先>.csv` に理由つきで書き出す
    （作り直すたびに上書き。②は作り直しのたびに判定し直す必要がある＝元の評価済みファイルは書き換えないため）。

出力先のファイル名は `llm_evaluated_dataset_ymulti*.csv` を読む（手作業で名前を変えた場合も拾う）。
出力先のフォルダは作業フォルダの直下と `評価済ログ_Yamagata/` の中の両方を探す（2026-10-16。利用者が整理した置き場所）。
評価済みのファイルが見つからないのにスナップショットが残っている出力先があると、消さずに止める（`--keep-missing` で残して続ける）。
学習データ置き場に手作業で置かれた、取り込み元と同じ中身のファイルは退避する（同じ行が二重に入るのを防ぐ）。

最後に `reuse_old_solo_ymulti.py`（旧世代の単独走行データのうち基準が揃っている部分）を判定し直す。

使い方:
    uv run python refresh_train_data_ymulti.py            # 作り直す
    uv run python refresh_train_data_ymulti.py --plan     # 件数だけ表示
"""
import os
import sys
import glob
import datetime
import argparse
import subprocess

import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf
from prompt_versions_ymulti import outdated_mask, changed_in_v6_parts, CHANGES, ORDER
from label_checks_ymulti import contradiction_mask
import replay_states_ymulti as RS
from generate_eval_csv_reeval_ymulti import reeval_key
import re as _re

_PREFIX = _re.compile(r"^(\d\d__|P\d?__|R\d\d__)+")


def state_key(r):
    """評価し直しの番号（"05__" など）を外した、状態の鍵。"""
    rr = dict(r)
    rr["run_id"] = _PREFIX.sub("", str(r.get("run_id", "")))
    return reeval_key(rr)

OUT_NAME = "llm_evaluated_dataset_ymulti.csv"
SOURCES = [                                     # (評価済みの出力先, プロンプトの世代)
    ("評価済ログ_Yamagata", "v2"),
    ("評価済ログ_Yamagata_visited", "v3"),
    ("評価済ログ_Yamagata_reeval", "v3"),       # 過去の世代の状態を今のプロンプトで評価し直したもの（§10.27）
    ("評価済ログ_Yamagata_reeval_hold", "v5"),  # 通常運転の巡航・後続ありの行など（v5のプロンプトで評価・§10.29）
    ("評価済ログ_Yamagata_v5", "v5"),           # 汎用CSVの続き
    ("評価済ログ_Yamagata_v6_reeval", "v6"),    # 基準が変わった行・矛盾した行の評価し直し（§10.30）
    ("評価済ログ_Yamagata_v6_gap", "v6"),       # 網羅性の足りない状態（§10.30）
    ("評価済ログ_Yamagata_v6", "v6"),           # 汎用CSVの続き（v6）
    ("評価済ログ_Yamagata_v6_reeval2", "v6"),   # v6 で評価したのに矛盾した行を、算出済みの規則の欄つきで評価し直し（10/11）
    ("評価済ログ_Yamagata_v6_reeval3", "v6"),   # 評価し直し2でもまだ矛盾した行を、先行待ちなどの文面を直して評価し直し（10/12）
    ("評価済ログ_Yamagata_v6_reeval4", "v6"),   # 評価し直し3でもまだ矛盾した行を、減速フェーズの節に先行待ちの除外を足して評価し直し（10/12）
    ("評価済ログ_Yamagata_v7_gap", "v7"),       # 網羅性の足りない状態の続き（v6_gap の残りを v7 で。10/13〜）
    ("評価済ログ_Yamagata_v7_new", "v7"),       # v7 で新しく出会う状態（遅延回復で制限速度ぎりぎりまで出す走り・標準曲線どおりの加速）
    ("評価済ログ_Yamagata_v7_reeval", "v7"),    # v7 で基準が変わった行・v6 の矛盾した行の評価し直し（10/13〜）
    ("評価済ログ_Yamagata_v7_coverage2", "v7"), # 網羅性の評価用CSV（健全性チェックの取り違え・DQNのテスト走行の範囲外。10/17〜）
    ("評価済ログ_Yamagata_v7_trains", "v7"),    # 先行・後続がいる状況を厚くした評価用CSV（generate_eval_csv_trains_ymulti。10/18〜）
    ("評価済ログ_Yamagata_v7_coverage3", "v7"), # 駅停車中800行・走行中800行の網羅性（generate_eval_csv_coverage3_ymulti。10/19〜）
    ("評価済ログ_Yamagata_v8_reeval", "v8"),    # v8 で基準が変わった行の評価し直し（先行待ちの範囲・ダイヤの発車時刻。10/20〜）
    ("評価済ログ_Yamagata_v8_early", "v8"),     # 早着したときの発車判断（generate_eval_csv_v8_ymulti の C。10/20〜）
    ("評価済ログ_Yamagata_v8_restart", "v8"),   # 先行の発車後の再加速（generate_eval_csv_v8_ymulti の A。10/20〜）
    ("評価済ログ_Yamagata_v8_sanity", "v8"),    # 健全性チェックの取り違え（generate_eval_csv_sanity_gap_ymulti・ざっくり停止。10/21〜）
    ("評価済ログ_Yamagata_v9_recovery", "v9"),  # 遅延回復の局面（generate_eval_csv_recovery_ymulti・v9 の維持帯。10/22〜）
    ("評価済ログ_Yamagata_v9_reeval", "v9"),    # v9 で基準が変わった行の評価し直し（遅延回復の維持帯。10/22〜）
    ("評価済ログ_Yamagata_v11", "v11"),         # v11（先行の停車延長で這う・停車延長後の発車直後・指令の運転再開まで待つ）と A案で基準が変わった行・
                                                # 新しい状態・まだ解決できていない局面（generate_eval_csv_v11_ymulti。10/22〜。未評価の v10 の評価用データは使わない）
    ("評価済ログ_Yamagata_v12", "v12"),         # v12（後続列車がいるときの遅延回復の選択・失敗で終わる操作。generate_eval_csv_v12_ymulti。10/23〜）
    ("評価済ログ_Yamagata_v13", "v13"),         # v13（先行が停車を延ばしたあと発車した直後の再加速 40〜50km/h 程度。generate_eval_csv_v13_ymulti。10/26〜）
    ("評価済ログ_Yamagata_v14", "v14"),         # v14（減速しすぎの除外は駅間停車防止だけ・間隔調整で遅い巡航・指令の先行発車後の待ち・区間0の速すぎ。generate_eval_csv_v14_ymulti。10/28〜）
    ("評価済ログ_Yamagata_v14b", "v15"),        # 健全性チェックの穴（発車直後の加速・先行の停車延長で這う。generate_eval_csv_v14b_ymulti。10/29〜・v15 のプロンプトで評価）
    ("評価済ログ_Yamagata_v15", "v15"),         # v15（間隔調整で前が詰まっているときの加速の目安。generate_eval_csv_v15_ymulti。10/29〜）
    ("評価済ログ_Yamagata_v16", "v16"),         # v16（駅間停車の見込み・先行の発車後の駅接近の目安。generate_eval_csv_v16_ymulti。10/30〜）
    ("評価済ログ_Yamagata_v17", "v17"),         # v17（信号に抑えられる見込み・帯を先行の状態で続ける・帯の中で突発的な遅延を観測したら惰行。generate_eval_csv_v17_ymulti。11/02〜）
    ("評価済ログ_Yamagata_v17b", "v17"),        # 報酬NN の穴（遅延回復の局面・帯の中の脚・速すぎほか。generate_eval_csv_v17b_ymulti。11/03〜・v17 のプロンプトで評価する場合）
    ("評価済ログ_Yamagata_v18", "v18"),         # v18（案2・後ろ詰まりと目標の遅れ）の評価し直しと新しい状態・v17b の行（v18 のプロンプトで評価。11/04〜）
    ("評価済ログ_Yamagata_v19", "v19"),         # v19（通常運転で定刻に遅れそうなときの惰行）の評価し直しと新しい状態（generate_eval_csv_v19_ymulti。11/04〜）
    ("評価済ログ_Yamagata_v20", "v20"),         # v20（案A 見込みは所定＋観測した延び・案C 到着間隔がそろう着時刻・案B 信号に従って減速）の評価し直しと新しい状態（generate_eval_csv_v20_ymulti。11/05〜）
    ("評価済ログ_Yamagata_v20b", "v20"),        # 報酬NN の穴（帯を続ける局面・帯と遅延回復の脚・通常運転の v_std 付近ほか）と v20 で基準が変わった行の残り（generate_eval_csv_v20b_ymulti。11/06〜・v20 のプロンプトで評価）
    ("評価済ログ_Yamagata_v20c", "v20"),        # 古い世代のラベルの評価し直し（出発直後の力行ほか・元の行と同じ鍵で書くので古いラベルと置き換わる）と報酬NN の穴（帯・出発直後ほか）（generate_eval_csv_v20c_ymulti。11/08〜・v20 のプロンプトで評価）
    ("評価済ログ_Yamagata_v20d", "v20"),        # 報酬NN の穴その3（テストケースごとの穴・局面ごとの穴・古い世代のラベルの評価し直しの残り）（generate_eval_csv_v20d_ymulti。11/09〜・v20 のプロンプトで評価）
    ("評価済ログ_Yamagata_v20e", "v20"),        # 報酬NN の穴その4（v20d 種1 で判定した残りの穴・案1 の学習の状態・古い世代のラベルの評価し直しの残り）（generate_eval_csv_v20e_ymulti。11/11〜・v20 のプロンプトで評価）
    ("評価済ログ_Yamagata_v22", "v22"),         # 【2026-11-14 v22・利用者の判断】帯の上端45km/h・遅れているときの見込み（遅延回復の走り）と重なる局面・駅の近くは惰行で入る（v22_staging/generate_eval_csv_v22_ymulti。写しの v22 のプロンプトで評価）
    ("評価済ログ_Yamagata_v22b", "v22"),        # 報酬NN の穴（v22 種3 で判定・上端45km/h を超える力行・今の学習の状態）（generate_eval_csv_v22b_ymulti・generate_eval_csv_v22b_top45_ymulti。11/15〜・v22 のプロンプトで評価）
    ("評価済ログ_Yamagata_v23", "v23"),         # 【2026-11-15 v23・利用者の判断】指令の内容で留まるか出発するかを LLM が判断・運転再開を観測するまで待つ（v23_staging/generate_eval_csv_v23_ymulti。写しの v23 のプロンプトで評価）
    ("評価済ログ_Yamagata_v24", "v24"),         # 【2026-11-16 v24・利用者の判断】「出発してよい」の指令で出発したあとは団子運転の帯で走る（v23_staging/generate_eval_csv_v24_ymulti。写しの v24 のプロンプトで評価）
    # 評価済ログ_Yamagata_v8_check（v8 のプロンプトの確認）は学習に入れない
]
if CFG.ROUTE == "ext5":
    # 【2026-11-21】山形の5駅（YMULTI_ROUTE=ext5）の学習データ（train_reward_csv_direct_Yamagata_ext5/）だけに、5駅の評価（v25。
    # generate_eval_csv_ext5_ymulti・急な下り・短い区間・中間駅の発車判断）を足す。今の2区間（base）の学習データ置き場には入れない
    SOURCES.append(("評価済ログ_Yamagata_ext5", "v25"))
    # 【2026-11-21】5駅の報酬NN の穴（後続が遅れて前が詰まるとき、這う走りが目安どおりより得）を埋める評価と、v26 で基準が変わった16行の評価し直し
    # （generate_eval_csv_ext5b_ymulti・利用者の依頼「山形路線の穴を埋めるようLLMに追加の評価をお願いします」。プロンプトは v26）
    SOURCES.append(("評価済ログ_Yamagata_ext5b", "v26"))
    # 【2026-11-24 v27・利用者の依頼「その値で確定して、112行の評価を進めてください」】制限速度を超えないための制動（generate_eval_csv_v27_ymulti。
    # 5駅の DQN 42,800 の走りから選んだ制限速度の手前・超過・制動のあとの状態と、v27 で基準が変わった学習データの行〔元の鍵のまま〕の評価し直し）
    SOURCES.append(("評価済ログ_Yamagata_v27", "v27"))
    # 【2026-11-26 v28・利用者の判断（値も確定）】遅延時は前を走る列車も駅で間隔をそろえる（発車予定を過ぎて留まっていたら乖離 −10秒まで留まる）。
    # generate_eval_csv_v28_ymulti（写し v28_staging）の試し評価・本評価（駅で間隔をそろえる状態と、v28 で基準が変わった学習データの行〔元の鍵のまま〕）
    # 最初の試し評価（評価済ログ_Yamagata_v28_試し）は、状況欄の列車間隔の一言が「標準どおり」と v28 の確定値に食い違っていたので使わず、
    # 直した文面で同じ64行を評価し直した 試し2 を使う
    SOURCES.append(("評価済ログ_Yamagata_v28_試し2", "v28"))
    SOURCES.append(("評価済ログ_Yamagata_v28", "v28"))
    # 【2026-11-27 v29・利用者の判断】駅間停車防止と遅延回復が重なる局面は、遅れの取り戻しより駅間停車防止（団子運転の帯）を優先する。
    # generate_eval_csv_v29_ymulti（写し v29_staging）の試し評価24行・本評価247行（どちらも LLM が遅延回復を選んでいた学習データの行を元の鍵のまま評価し直した）
    SOURCES.append(("評価済ログ_Yamagata_v29_試し", "v29"))
    SOURCES.append(("評価済ログ_Yamagata_v29", "v29"))
    # 【2026-12-04 v30・利用者の判断／依頼「v30の評価が終わったら報酬NNの学び直しをお願いします」】日中の運転（予定の運転間隔が240秒以上）は
    # 走行中に間隔調整をしない・駅で留まり始める乖離は120秒（ラッシュは60秒のまま）。generate_eval_csv_v30_ymulti の試し評価83行・本評価670行
    # （どちらも日中の新しい状態。v29 と v30 で規則の値が動く今の学習データの行は0行だったので、評価し直しの行は無い）。
    # 控え refresh_train_data_ymulti_backup_20261204_before_v30.py
    SOURCES.append(("評価済ログ_Yamagata_v30_試し", "v30"))
    SOURCES.append(("評価済ログ_Yamagata_v30", "v30"))
if CFG.LINE == "tozai":
    # 【2026-11-23】東西線（YMULTI_ROUTE=tozai）の学習データ置き場（train_reward_csv_direct_Tozai_ymulti/）は東西線の評価だけで作る。
    # 山形の行の矛盾の判定・世代の判定は山形の設定で行う必要がある（東西線の設定で規則を計算すると値が変わる）ので、ここでは扱わない。
    # 東西線の報酬NN は、山形の5駅の学習データ置き場と、この置き場を、それぞれの路線の設定で特徴量にしてつないで学ぶ
    # （train_reward_network_tozai_ymulti.py）。
    # 世代: t27 ＝ 山形 v26 ＋東西線の値（案A のしきい値ほか）。試し評価の128行（t26 ＝ v25 ＋案A）は v26 の変更が当たる行が0行
    # （logs/tozai_20261121 で確かめた）なので、出力先全体を v26 として扱う
    SOURCES = [("評価済ログ_Tozai_ymulti", "v26")]
    # 【2026-12-02】2回目の評価（評価用csv_Tozai_ymulti_2回目・1回目の評価済みの行から遠い状態 3,335行・t27。11/28 に完了）。
    # 1回目と同じ t27 なので v26 として扱う（利用者の依頼「東西線で不足と思われる報酬の穴を見つけ、評価データを作成後、LLMによる評価を追加で」
    # の前に、穴を最新の評価まで学んだ報酬NN で判定するため。控え refresh_train_data_ymulti_backup_20261202_before_tozai2.py）
    SOURCES.append(("評価済ログ_Tozai_ymulti_2回目", "v26"))
    # 【2026-12-04 利用者の依頼「3回目のデータを足して報酬NNの学習を行う」】3回目の評価（評価用csv_Tozai_ymulti_3回目_穴・報酬NN と規則の
    # 食い違いで選んだ240状態 634行・t27。12/02 に完了）。1回目・2回目と同じ t27 なので v26 として扱う。
    # t28（発車直後も標準運転曲線に従う・v28・v29 を東西線にも）の規則で、v28・v29 の基準が変わった行は outdated_mask（changed_in_v28・v29 の東西線の行）で、
    # 発車直後の確定値から大きく外れる行は label_checks_ymulti（発車直後も標準運転曲線に従う〔t28〕）で外れる
    SOURCES.append(("評価済ログ_Tozai_ymulti_3回目_穴", "v26"))
    # 【2026-12-10 利用者の依頼「東西線用の報酬NNの学習を行う」】4回目の評価（評価用csv_Tozai_ymulti_4回目・t29 で評価。12/05〜12/06 に完了・失敗0）。
    # 試し101行と本評価1,863行（01 基準変更の評価し直し〔元の鍵のまま〕・02 マルチのシミュレータの状態・03・04 単独の環境の穴）。
    # t29 ＝ t28（山形 v29 相当＋発車直後も標準運転曲線＋東西線の値）＋ v31（先行の遅れを観測していなければ駅で備えて待たない）なので v31 として扱う。
    # 1〜3回目（v26）の行のうち v28・v29・v31 で基準が変わった行は outdated_mask で外れ、01 の評価し直しの新しいラベルに置き換わる。
    # 控え refresh_train_data_ymulti_backup_20261210_before_tozai4.py
    SOURCES.append(("評価済ログ_Tozai_ymulti_4回目_試し", "v31"))
    SOURCES.append(("評価済ログ_Tozai_ymulti_4回目", "v31"))
    # 【2026-12-11 利用者の判断「P3 を採用し、必要な場所については LLM による評価を行って」】5回目の評価（t30＝世代 v32。
    # 評価用csv_Tozai_ymulti_5回目〔_試し〕・generate_eval_csv_tozai_t30_ymulti.py）。控え refresh_train_data_ymulti_backup_20261211_before_t30.py
    SOURCES.append(("評価済ログ_Tozai_ymulti_5回目_試し", "v32"))
    SOURCES.append(("評価済ログ_Tozai_ymulti_5回目", "v32"))
    # 【2026-12-13 利用者の依頼「報酬NNに穴がある場合、追加のデータを作成後評価を開始してください」】6回目の評価（t30＝世代 v32 のまま。
    # 評価用csv_Tozai_ymulti_6回目〔_試し〕・generate_eval_csv_tozai_holes6_ymulti.py。協調のテストで DQN が通る状態のうち、報酬NN と規則が食い違う所
    # 〔帯の再力行・通常運転で v_std より遅い惰行・指令の停車〕）。控え refresh_train_data_ymulti_backup_20261213_before_holes6.py
    SOURCES.append(("評価済ログ_Tozai_ymulti_6回目_試し", "v32"))
    SOURCES.append(("評価済ログ_Tozai_ymulti_6回目", "v32"))
    # 【2026-12-14 利用者の判断「東西線だけ惰行に合わせて（先行にぶつからず、かつ駅までまだ距離がある場合は加速してもよい）」】7回目の評価
    # （t31＝世代 v33。評価用csv_Tozai_ymulti_7回目〔_試し〕・generate_eval_csv_tozai_t31_ymulti.py。01 は基準が変わった行を元の鍵のまま評価し直す）
    SOURCES.append(("評価済ログ_Tozai_ymulti_7回目_試し", "v33"))
    SOURCES.append(("評価済ログ_Tozai_ymulti_7回目", "v33"))
    # 【2026-12-15 利用者の依頼「先行列車接近時に門前仲町-茅場町間で低速で走るのは良いが何度も加減速をしているのを解決したい」】8回目の評価
    # （t32＝世代 v34。急な勾配の近くは帯を広げ・急な下りは惰行で上がり制動は下端まで続ける。評価用csv_Tozai_ymulti_8回目〔_試し〕・
    # generate_eval_csv_tozai_t32_ymulti.py。01 は基準が変わった行を元の鍵のまま評価し直す）
    SOURCES.append(("評価済ログ_Tozai_ymulti_8回目_試し", "v34"))
    SOURCES.append(("評価済ログ_Tozai_ymulti_8回目", "v34"))
    # 【2026-12-17 利用者の判断「案1で進めて」「t33の実装をそのまま進め、LLMに評価させてください」】9回目の評価（t33＝世代 v35。走行中は後ろが
    # 空いていても遅く走って間隔を均さず、間隔の調整は駅で行う。評価用csv_Tozai_ymulti_9回目〔_試し〕・generate_eval_csv_tozai_t33_ymulti.py。
    # 01・03 は基準が変わった行〔changed_in_v35〕を元の鍵のまま評価し直す）。控え refresh_train_data_ymulti_backup_20261217_before_t33.py
    SOURCES.append(("評価済ログ_Tozai_ymulti_9回目_試し", "v35"))
    SOURCES.append(("評価済ログ_Tozai_ymulti_9回目", "v35"))
    # 【2026-12-17 利用者の判断「t34を入れて」】11回目の評価（t34＝世代 v36。通常運転の「定刻に遅れそうなときの惰行」〔v19〕のしきい値を
    # 1km/h・1秒・8秒に締める。評価用csv_Tozai_ymulti_11回目〔_試し〕・generate_eval_csv_tozai_t34_ymulti.py。01 は基準が変わった行
    # 〔changed_in_v36〕を元の鍵のまま評価し直す）。控え refresh_train_data_ymulti_backup_20261217_before_t34.py
    SOURCES.append(("評価済ログ_Tozai_ymulti_11回目_試し", "v36"))
    SOURCES.append(("評価済ログ_Tozai_ymulti_11回目", "v36"))
    SOURCES.append(("評価済ログ_Tozai_ymulti_11回目_基準変更", "v36"))     # 9回目の本評価のあとで作る（logs/tozai_20261217/t34/after_eval_t34.sh）
    if CFG.TOZAI_TT == "7":
        # 【2026-12-17 利用者の依頼「一つの DQN で学習できるよう、追加の評価データを作成」】7時台（YMULTI_TOZAI_TT=7）の学習データ置き場
        # （train_reward_csv_direct_Tozai7_ymulti/）は7時台で評価した行だけで作る（7時台の設定で世代・矛盾の判定をする。8時台の行は8時台の設定で
        # 判定する必要があるので入れない）。10回目＝generate_eval_csv_tozai_tt7_ymulti.py（t33＝世代 v35・7時台の値のプロンプト）
        # 【2026-12-17 t34】10回目は t34 を本体へ入れたあとに評価する（世代 v36）。11回目の7時台の分（t34 で値が変わる状態）も足す
        SOURCES = [("評価済ログ_Tozai7_ymulti_10回目_試し", "v36"), ("評価済ログ_Tozai7_ymulti_10回目", "v36"),
                   ("評価済ログ_Tozai7_ymulti_11回目", "v36")]
# 同じ世代の中では後ろほど新しいとみなす（④の「最も新しいラベルだけを使う」の順位）。
# **評価し直しの出力先は、評価し直す元の出力先より後ろに置くこと**（2026-10-12。以前は v6_reeval2 が v6_gap より前にあり、
# 網羅性の行を評価し直したラベルより、元の矛盾したラベルの方が新しい扱いになっていた）
PREFIX = "snap__"
QUARANTINE_DIR = CFG.TRAIN_CSV_DIR + "_退避"
EXCLUDED_PREFIX = "作り直しで除外__"


# 【2026-10-16】評価済みの出力先は、作業フォルダの直下か、評価済ログ_Yamagata/ の中（利用者が整理した置き場所）にある。
# 以前は直下だけを見ていたため、整理したあとに作り直すと古いスナップショットを消したまま作り直せず、
# その出力先の行が学習データから黙って消えるところだった（12出力先が評価済ログ_Yamagata/ の中に移っていた）
ARCHIVE_DIR = "評価済ログ_Yamagata"


def source_dirs(src):
    """出力先のフォルダ（古い順）。整理後の置き場所（評価済ログ_Yamagata/<出力先>/）と作業フォルダの直下の両方を見る。
    両方にあるのは、整理したあとに同じ出力先の名前で評価を続けた場合（直下の方が新しい）。"""
    dirs = []
    nested = os.path.join(ARCHIVE_DIR, src)
    if os.path.normpath(nested) != os.path.normpath(src) and os.path.isdir(nested):
        dirs.append(nested)
    if os.path.isdir(src):
        dirs.append(src)
    return dirs


def source_files(src):
    """出力先の評価済みファイル（llm_evaluated_dataset_ymulti*.csv。失敗行の控えは除く）。古い置き場所から順に並べる。"""
    out = []
    for d in source_dirs(src):
        out += sorted(p for p in glob.glob(os.path.join(d, "llm_evaluated_dataset_ymulti*.csv"))
                      if "failed" not in os.path.basename(p))
    return out


def load_source(src):
    """出力先の評価済みファイルをまとめて読む（無ければ None）。
    同じ行（source_file・run_id・time）が整理後の置き場所と直下の両方にあるときは、直下（新しい評価）を使う。"""
    files = source_files(src)
    if not files:
        return None
    d = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig") for p in files], ignore_index=True)
    if len(source_dirs(src)) > 1:
        key = d["source_file"].astype(str) + "|" + d["run_id"].astype(str) + "|" + d["time"].astype(str)
        d = d[~key.duplicated(keep="last")].reset_index(drop=True)
    return d


def outdated_reasons(d, gen):
    """基準が変わった行の理由（どの世代の修正か。v6 は区分まで）。"""
    why = pd.Series("", index=d.index)
    for v, fn in CHANGES:
        if ORDER[v] <= ORDER[gen]:
            continue
        if v == "v6":
            for k, m in changed_in_v6_parts(d).items():
                m = m.fillna(False)
                why[m & (why == "")] = f"基準変更(v6: {k})"
        else:
            # 【2026-11-04 v18】v18 の判定は行を評価した世代で今の形に直してから比べる（prompt_versions_ymulti._current_form）
            # 【2026-11-04】v16・v17・v19 も世代を渡す（v13 以降の行に乖離の直しを二重に当てない）
            m = (fn(d, gen) if v in ("v16", "v17", "v18", "v19") else fn(d)).fillna(False)
            why[m & (why == "")] = f"基準変更({v})"
    return why


def patch_headway_v13(d):
    """v12 までに評価した行の headway_backward・headway_std_imbalance・headway_deviation を v13 の定義に直す（2026-10-26）。"""
    from prompt_versions_ymulti import v13_row
    if d.empty:
        return d
    rows = [v13_row(r) for r in d.to_dict("records")]
    out = d.copy()
    for c in ("headway_backward", "headway_std_imbalance", "headway_deviation"):
        if c in out.columns:
            out[c] = [r.get(c) for r in rows]
    return out


def patch_v16(d):
    """v16 までに評価した行を今の形（v17）に直す（v17 で v16 の行も直すようにした）。以下は v16 のときの説明。
    v15 までに評価した行を v16 の形に直す（fc_* の列を計算し、現示回避速度を駅間停車の見込みの「止められない速度の上限」に
    置き換える。v15 までの値は signal_free_speed_v15。stop_forecast_ymulti.upgrade_row_v16。2026-10-30）。
    モードか値が変わる行は「基準変更（v16）」で外れているので、ここで直す行のラベルはそのまま使える。"""
    import stop_forecast_ymulti as SF
    if d.empty:
        return d
    rows = d.to_dict("records")
    for r in rows:
        SF.upgrade_row_v16(r)
    return pd.DataFrame(rows, index=d.index)


def patch_mode_v18(d):
    """走行中の行の mode 列を今の判定（reward_features_ymulti.decide_mode・v18）で書き直す（【2026-11-04 v18】）。
    評価ランナーは mode 列をその時の Python の判定で上書きしてきた（LLM が選んだモードは llm_mode）ので、同じ決まりで今の判定に合わせる。
    値が変わる行は「基準変更（v18）」で外れているので、ここで直す行のラベルはそのまま使える。駅停車中の行は変えない。"""
    if d.empty or "mode" not in d.columns:
        return d
    out = d.copy()
    run = pd.to_numeric(out.get("is_dwelling", 0), errors="coerce").fillna(0) < 0.5
    out.loc[run, "mode"] = [rf.decide_mode(dict(r)) for r in out[run].to_dict("records")]
    return out


def main():
    ap = argparse.ArgumentParser(description="評価済みのLLMラベルから学習データ置き場を作り直す")
    ap.add_argument("--plan", action="store_true", help="件数だけ表示して書き出さない")
    ap.add_argument("--keep-missing", action="store_true",
                    help="評価済みのファイルが見つからない出力先は、今のスナップショットを残して作り直しを続ける")
    a = ap.parse_args()

    total = 0
    plans = []
    cache = RS.load_cache()
    if cache is None:
        print("  [注意] 作り直しの控え（notch_fix_ymulti/replay_cache.csv）がありません。"
              "切り替えの瞬間の行は「直前と同じノッチ」の行しか外せません"
              "（先に uv run python replay_states_ymulti.py）")
    sw_reason = {"switch": "記録のずれ（切替の瞬間・作り直して評価し直す）",
                 "switch_unfixable": "記録のずれ（切替の瞬間・作り直せない）",
                 "triplet": "記録のずれ（3ノッチの組・組ごと評価し直す）"}
    # ④ 状態ごとの最も新しい世代
    # 同じ世代の中では SOURCES の後ろ（後に評価した出力先）を新しいとみなす（世代, 出力先の順番）
    loaded = {}
    newest = {}
    rank = {src: (ORDER[gen], i) for i, (src, gen) in enumerate(SOURCES)}
    for src, gen in SOURCES:
        d = load_source(src)
        if d is None:
            continue
        d["_key"] = [state_key(r) for r in d.to_dict("records")]
        loaded[src] = d
        for k in d["_key"]:
            newest[k] = max(newest.get(k, (0, -1)), rank[src])
    for src, gen in SOURCES:
        d = loaded.get(src)
        if d is None:
            print(f"  {src:34s} （まだありません）")
            continue
        n0 = len(d)
        d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0) & d["mode"].isin(rf.MODE_CLASSES)]
        drop = outdated_mask(d, gen).fillna(False)
        why = outdated_reasons(d, gen)
        # 【2026-11-05】矛盾の判定は、学習に使う形（v13 の乖離・見込みの列・今のモード）に直した行で行う。直す前の行で判定すると、
        # v18 でモードが通常運転に変わった行の「標準運転曲線の加速区間の値から大きく外れる」などを見落としていた（v19 の評価用データの 01 で9行）。
        # 直し方は下で keep に当てるものと同じ（行ごとの変換だけ。停車中の記録順の直し patch_dwell_history は v6 より前の行の作り直しの判定と組なので当てない）
        dc = d[~drop]
        if ORDER[gen] < ORDER["v13"]:
            dc = patch_headway_v13(dc)
        if ORDER[gen] < ORDER["v17"]:
            dc = patch_v16(dc)
        if ORDER[gen] < ORDER["v18"]:
            dc = patch_mode_v18(dc)
        bad, bad_why = contradiction_mask(dc)
        bad = bad.reindex(d.index, fill_value=False)
        why[bad] = "矛盾(" + bad_why[bad[bad].index] + ")"
        # ③ 記録のずれ（v6 より前の世代＝直す前の環境で作った行だけ）
        if ORDER[gen] < ORDER["v6"]:
            st = RS.switch_status(d, cache)
            sw = (st != "ok") & ~drop & ~bad
            why[sw] = st[sw].map(sw_reason)
        else:
            sw = pd.Series(False, index=d.index)
        newer = pd.Series([newest.get(k, (0, -1)) > rank[src] for k in d["_key"]], index=d.index) & ~drop & ~bad & ~sw
        why[newer] = "新しい世代で評価し直し済み"
        keep = d[~drop & ~bad & ~sw & ~newer].drop(columns=["_key"])
        if ORDER[gen] < ORDER["v6"]:
            keep = RS.patch_dwell_history(keep)
        # 【2026-10-26 v13】v12 までに評価した行の乖離を、後続が途中の駅で止まる標準停車を含める定義に直す
        # （モードか値が変わる行は「基準変更」で外れているので、ここで直す行のラベルはそのまま使える）
        if ORDER[gen] < ORDER["v13"]:
            keep = patch_headway_v13(keep)
        # 【2026-10-30 v16】v15 までに評価した行は v16 の形に直す（見込みの列・止められない速度の上限）
        # 【2026-11-01 v17】v16 で評価した行も今の形（v17: 信号に抑えられない速度の上限）に直す（基準が変わる行は「基準変更（v17）」で外れている）
        if ORDER[gen] < ORDER["v17"]:
            keep = patch_v16(keep)
        # 【2026-11-04 v18】v17 までに評価した行の mode 列を今の判定（v18）に直す。後ろ詰まり・後続がいる遅延回復でモードだけが変わり
        # 値が動かない行（867行）は基準変更に数えずラベルを使うので、報酬NN の入力のモード（学習は mode 列で one-hot を作る）を DQN のときと同じにする
        if ORDER[gen] < ORDER["v18"]:
            keep = patch_mode_v18(keep)
        ex = drop | bad | sw | newer
        excluded = d[ex].drop(columns=["_key"]).assign(除外理由=why[ex], 世代=gen)
        print(f"  {src:34s} {gen}: {n0:,} 行 → 正常 {len(d):,} − 基準変更 {int(drop.sum()):,}"
              f" − 矛盾 {int(bad.sum()):,} − 切替の瞬間 {int(sw.sum()):,} − 評価し直し済み {int(newer.sum()):,} ＝ {len(keep):,} 行")
        plans.append((src, keep, excluded))
        total += len(keep)
    print(f"  合計 {total:,} 行（このあと旧世代の再利用分を判定し直す）")

    # 【2026-10-16】評価済みのファイルが見つからないのに、学習データ置き場にスナップショットが残っている出力先
    # （そのまま作り直すと古いスナップショットを消したあと作れず、その出力先の行が学習データから消える）
    missing = [src for src, _gen in SOURCES if src not in loaded
               and glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, f"{PREFIX}{src}__*rows.csv"))]
    if missing:
        print("  [注意] 評価済みのファイルが見つからないのに、スナップショットが残っている出力先: " + "・".join(missing)
              + f"\n         （作業フォルダの直下と {ARCHIVE_DIR}/ の中を探した）")
        if not a.plan and not a.keep_missing:
            print("[中止] 古いスナップショットを消さずに止めました。出力先のフォルダを戻すか、"
                  "--keep-missing（今のスナップショットを残して続ける）を付けてください。")
            return

    # 手作業でコピーされた、取り込み元と同じ中身のファイル（放っておくと同じ行が二重に入る）
    key_cols = ("source_file", "run_id", "time")
    src_keys = {}
    for src, _gen in SOURCES:
        for p in source_files(src):
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig", usecols=lambda c: c in key_cols)
            src_keys.setdefault(src, set()).update(map(tuple, d.astype(str).values))
    dups = []
    for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")):
        name = os.path.basename(p)
        if name.startswith(PREFIX) or name == "reuse_old_solo.csv" or name.startswith("llm_evaluated_dataset_ymulti_gen2_"):
            continue
        try:
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig", usecols=lambda c: c in key_cols)
        except Exception:
            continue
        if not set(key_cols) <= set(d.columns) or not len(d):
            continue
        keys = set(map(tuple, d[list(key_cols)].astype(str).values))
        for src, ks in src_keys.items():
            if len(keys & ks) >= 0.9 * len(keys):
                dups.append((p, src, len(keys)))
                break
    for p, src, n in dups:
        print(f"  [重複] {os.path.basename(p)}（{n} 行）は {src} と同じ中身なので学習データから退避します")
    if a.plan:
        return
    os.makedirs(QUARANTINE_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    for p, src, n in dups:
        # 日時を付けて、前に退避した同じ名前のファイルを上書きしない（2026-10-11）
        os.replace(p, os.path.join(QUARANTINE_DIR, f"手置きの重複__{stamp}__" + os.path.basename(p)))

    # 古いスナップショットを消す（初期の手作業の名前 llm_evaluated_dataset_ymulti_gen2_*rows.csv も含む）
    keep_snaps = {p for src in missing for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, f"{PREFIX}{src}__*rows.csv"))}
    for old in (glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, PREFIX + "*.csv"))
                + glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "llm_evaluated_dataset_ymulti_gen2_*rows.csv"))
                + glob.glob(os.path.join(QUARANTINE_DIR, EXCLUDED_PREFIX + "*.csv"))):
        if old not in keep_snaps:
            os.remove(old)
    for src, keep, excluded in plans:
        os.makedirs(CFG.TRAIN_CSV_DIR, exist_ok=True)       # 【2026-11-21】5駅（ext5）の置き場は初めて作るとき無い
        out = os.path.join(CFG.TRAIN_CSV_DIR, f"{PREFIX}{src}__{len(keep)}rows.csv")
        keep.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  → {out}")
        if len(excluded):
            q = os.path.join(QUARANTINE_DIR, f"{EXCLUDED_PREFIX}{src}.csv")
            excluded.to_csv(q, index=False, encoding="utf-8-sig")
            print(f"     学習から外した {len(excluded):,} 行 → {q}")
    if CFG.LINE == "tozai":
        # 【2026-11-23】旧世代の再利用分は山形の単独走行の行なので、東西線の置き場には入れない（山形の5駅の置き場に入っている）
        print("\n旧世代の再利用分（山形の単独走行）は東西線の置き場には入れません")
        return
    print("\n旧世代の再利用分を判定し直します:")
    subprocess.run([sys.executable, "reuse_old_solo_ymulti.py"], check=True)


if __name__ == "__main__":
    main()
