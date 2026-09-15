# -*- coding: utf-8 -*-
"""学習データから**プロンプトのノコギリ規則と矛盾するラベル**を退避する（設計メモ §10.13）。

【背景】2026-09-11 の実測
    巡航フェーズのノコギリ運転（1〜2秒周期のノッチ切替）について、ラベルの世代差が大きい。

      巡航×ノコギリ（v_std偏差を揃えた比較）  legacy(旧)  gap1    gap2(最新)
        力行・v_std±5                       0.241     0.808   0.682
        惰行・v_std−20〜−5                  0.023     0.983   0.850
        （対照）ノコギリでない力行・±5          0.766     0.563   0.609

    新しい世代では**ノコギリが定常運転より高く評価**されており、
    報酬NNも v_std 付近の惰行で「ノコギリの方が +0.32 高い」という逆転を引き継いでいた。
    DQNが巡航でノコギリ運転に落ちる直接の原因になっている。

【何を退避するか】
    `prompt_ymulti.py` のノコギリ規則（2026-09-11 改訂版）を**そのまま機械判定**し、
    「ノコギリに該当し、合理的理由にも当てはまらないのに reward > 0.5」の行を退避する。
    世代でまとめて切るのではなく**規則違反の行だけ**を落とすので、
    旧世代の正しいラベル（0.02〜0.24）はそのまま残る。

      ノコギリ判定 = holding_time < 5 かつ prev_notch_duration < 5 かつ 直前ノッチ ≠ 現ノッチ
      合理的理由（これに当たるものは退避しない・プロンプトの一覧と1対1）
        ・駅出発直後の加速フェーズ
        ・駅手前100m以内かつ25km/h未満（停止位置調整）
        ・power_accel < 0.45 km/h/s の急勾配で、制動を含まない力行⇔惰行
        ・信号現示に抑えられている（current_speed > signal_speed − 2）

【使い方】
    uv run python quarantine_contradictions_ymulti.py --dry-run   # 件数だけ数える
    uv run python quarantine_contradictions_ymulti.py             # 退避を実行
    uv run python quarantine_contradictions_ymulti.py --restore   # 退避した行を戻す

    退避先は `train_reward_csv_direct_Yamagata_退避/`。元ファイルは
    `--backup-dir` に丸ごと控えてから書き換える。
"""

import argparse
import glob
import os
import shutil
import datetime

import numpy as np
import pandas as pd

import config_ymulti as CFG

QUARANTINE_DIR = CFG.TRAIN_CSV_DIR + "_退避"
SAW_HOLD = 5.0          # ノコギリ判定の保持時間[秒]（プロンプトと同じ）
SAW_CEILING = 0.5       # ノコギリ該当時に許される reward の上限（プロンプトと同じ）
SAW_FLOOR_GRADE = 0.4   # 「急勾配で減点しない」はずなのに下回っていたら矛盾とみなす下限
GRADE_POWER_ACCEL = 0.45  # 「力行しても伸びない」勾配の閾値[km/h/s]
GRADE_MIN_PERMIL = 5.0    # 上り勾配とみなす最小値[‰]（高速域で power_accel が下がるだけの
                          # 平坦区間まで除外しないよう、勾配そのものにも条件を付ける）
# --- v_std 超過帯の規則（prompt_ymulti.py の遅延回復モードの表・2026-09-03 追加）---
#   v_std を 10km/h 以上上回る → 力行 0.1〜0.3 ／ 惰行・制動 0.8〜0.9
# legacy（2026-08-29）はこの規則より前の世代で、実測では力行0.409・制動0.449と規定と逆になっている。
OVER_ACC_MAX = 0.4        # v_std超過帯で力行に許される上限
OVER_BRK_MIN = 0.5        # v_std超過帯で制動に求められる下限
OVER_BRK_DELTA_STOP = 60.0  # 制動を判定する範囲[m]（delta_stop がこれ以下＝そろそろ落とす局面）


def _f(d, c):
    return pd.to_numeric(d[c], errors="coerce").fillna(0.0) if c in d.columns else pd.Series(0.0, index=d.index)


def contradiction_mask(d):
    """退避すべき行の真偽マスクと、判定の内訳を返す。"""
    notch = d["current_notch"].astype(str) if "current_notch" in d else pd.Series("", index=d.index)
    prev = d["prev_notch"].astype(str) if "prev_notch" in d else pd.Series("", index=d.index)
    phase = d["phase"].astype(str) if "phase" in d else pd.Series("", index=d.index)
    reward = pd.to_numeric(d["reward"], errors="coerce")

    saw = ((_f(d, "holding_time") < SAW_HOLD)
           & (_f(d, "prev_notch_duration") < SAW_HOLD)
           & (notch.str[:4] != prev.str[:4])
           & (_f(d, "is_dwelling") < 0.5))
    ex_depart = phase.str.startswith("駅出発直後")
    ex_stop = (_f(d, "dist_to_next_station") <= 100.0) & (_f(d, "current_speed") < 25.0)
    ex_grade = ((_f(d, "power_accel") < GRADE_POWER_ACCEL)
                & (_f(d, "current_gradient") >= GRADE_MIN_PERMIL)
                & (~notch.str.startswith("ブレーキ")) & (~prev.str.startswith("ブレーキ")))
    ex_signal = _f(d, "current_speed") > (_f(d, "signal_speed") - 2.0)
    exempt = ex_depart | ex_stop | ex_grade | ex_signal

    # ① 減点すべきなのに高評価（ノコギリを許してしまっているラベル）
    bad_hi = saw & (~exempt) & reward.notna() & (reward > SAW_CEILING)
    # ③ v_std を大きく上回っているのに力行が高評価／制動が低評価（プロンプトの表と逆）
    #    除外: 現示超過（即0.0が正しい）／駅出発直後（力行の継続が正しい）／
    #          anti_mid_stop（基準が v_std ではなく target_speed_no_stop）
    over_base = ((_f(d, "is_dwelling") < 0.5)
                 & (_f(d, "v_std_deviation") >= CFG.V_STD_OVER_TOL)
                 & (_f(d, "current_speed") <= _f(d, "signal_speed") + 2.0)
                 & (~phase.str.startswith("駅出発直後"))
                 & (d["mode"].astype(str) != "anti_mid_stop" if "mode" in d else True))
    bad_over_acc = over_base & notch.str.startswith("力行") & reward.notna() & (reward > OVER_ACC_MAX)
    bad_over_brk = (over_base & notch.str.startswith("ブレーキ")
                    & (_f(d, "delta_stop") <= OVER_BRK_DELTA_STOP)
                    & reward.notna() & (reward < OVER_BRK_MIN))
    # 惰行は「delta_stop ≦ 0 なら0.0が正しい」など除外条件が多く機械判定が難しいので対象外にする。

    # ② 逆向きの矛盾: 急な上り勾配の 力行⇔惰行 は「減点しない」と決めているのに減点されている。
    #    実測では legacy(旧世代) が勾配+9.6‰・61.7km/h の局面を 0.25 と評価し、
    #    新世代が同じ状況（+11.3‰・53km/h）を 0.73〜0.82 と評価していて食い違っていた。
    bad_lo = saw & ex_grade & reward.notna() & (reward < SAW_FLOOR_GRADE)
    bad = bad_hi | bad_lo | bad_over_acc | bad_over_brk
    info = dict(rows=len(d), saw=int(saw.sum()),
                ex_depart=int((saw & ex_depart).sum()), ex_stop=int((saw & ex_stop).sum()),
                ex_grade=int((saw & ex_grade).sum()), ex_signal=int((saw & ex_signal).sum()),
                judged=int((saw & ~exempt).sum()),
                bad_hi=int(bad_hi.sum()), bad_lo=int(bad_lo.sum()),
                bad_over=int((bad_over_acc | bad_over_brk).sum()), bad=int(bad.sum()),
                bad_mean=float(reward[bad].mean()) if bad.any() else float("nan"))
    return bad, info


def restore(train_dir, q_dir):
    """退避した行を元のファイルへ戻す。"""
    n = 0
    for p in sorted(glob.glob(os.path.join(q_dir, "*.csv"))):
        base = os.path.basename(p)
        tgt = os.path.join(train_dir, base)
        q = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        if os.path.exists(tgt):
            d = pd.read_csv(tgt, encoding="utf-8-sig", low_memory=False)
            out = pd.concat([d, q], ignore_index=True)
        else:
            out = q
        out.to_csv(tgt, index=False, encoding="utf-8-sig")
        n += len(q)
        print(f"  戻し: {base}  +{len(q)} 行 → {len(out)} 行")
    print(f"合計 {n} 行を戻しました。退避フォルダ {q_dir} は残してあります。")


def main(argv=None):
    ap = argparse.ArgumentParser(description="ノコギリ規則と矛盾するラベルを学習データから退避する")
    ap.add_argument("--train-dir", default=CFG.TRAIN_CSV_DIR)
    ap.add_argument("--quarantine-dir", default=QUARANTINE_DIR)
    ap.add_argument("--backup-dir", default=None, help="既定: <train-dir>_backup_YYYYmmdd_HHMM")
    ap.add_argument("--dry-run", action="store_true", help="件数を数えるだけ")
    ap.add_argument("--restore", action="store_true", help="退避した行を戻す")
    a = ap.parse_args(argv)

    if a.restore:
        restore(a.train_dir, a.quarantine_dir)
        return 0

    files = sorted(glob.glob(os.path.join(a.train_dir, "*.csv")))
    if not files:
        raise SystemExit(f"CSVがありません: {a.train_dir}")
    print(f"=== ノコギリ規則と矛盾するラベルの退避 ===")
    print(f"  対象: {a.train_dir}（{len(files)} ファイル）")
    print(f"  判定: 保持<{SAW_HOLD:.0f}秒 × 直前保持<{SAW_HOLD:.0f}秒 × ノッチ変化")
    print(f"    ① 合理的理由に当たらないのに reward > {SAW_CEILING}（ノコギリを許している）")
    print(f"    ② 急勾配(≧{GRADE_MIN_PERMIL:.0f}‰)の力行⇔惰行なのに reward < {SAW_FLOOR_GRADE}"
          f"（減点してはいけない局面を減点している）")
    print(f"  判定: v_std を {CFG.V_STD_OVER_TOL:.0f}km/h 以上上回る局面")
    print(f"    ③ 力行 reward > {OVER_ACC_MAX} ／ 制動(delta_stop≦{OVER_BRK_DELTA_STOP:.0f}m) reward < {OVER_BRK_MIN}"
          f"（プロンプトの表と逆）\n")
    hdr = (f"  {'ファイル':<36}{'全行':>7}{'ノコギリ':>8}{'判定対象':>9}"
           f"{'①高':>6}{'②低':>6}{'③超過':>7}{'退避':>7}{'平均':>7}")
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    tot = bad_tot = 0
    plan = []
    for p in files:
        d = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        if "reward" not in d.columns:
            print(f"  {os.path.basename(p):<36} reward列なし・対象外"); continue
        bad, info = contradiction_mask(d)
        ex = info["saw"] - info["judged"]
        print(f"  {os.path.basename(p):<36}{info['rows']:7d}{info['saw']:8d}"
              f"{info['judged']:9d}{info['bad_hi']:6d}{info['bad_lo']:6d}{info['bad_over']:7d}"
              f"{info['bad']:7d}{info['bad_mean']:7.3f}")
        tot += info["rows"]; bad_tot += info["bad"]
        plan.append((p, d, bad))
    print("  " + "-" * (len(hdr) - 2))
    print(f"  合計 {tot} 行中 {bad_tot} 行（{bad_tot/max(tot,1)*100:.2f}%）が退避対象\n")
    if a.dry_run:
        print("  --dry-run のため書き換えていません。")
        return 0

    backup = a.backup_dir or (a.train_dir + "_backup_" + datetime.datetime.now().strftime("%Y%m%d_%H%M"))
    shutil.copytree(a.train_dir, backup)
    print(f"  元データを {backup} に控えました")
    os.makedirs(a.quarantine_dir, exist_ok=True)
    for p, d, bad in plan:
        if not bad.any():
            continue
        base = os.path.basename(p)
        qp = os.path.join(a.quarantine_dir, base)
        q = d[bad]
        if os.path.exists(qp):
            q = pd.concat([pd.read_csv(qp, encoding="utf-8-sig", low_memory=False), q], ignore_index=True)
        q.to_csv(qp, index=False, encoding="utf-8-sig")
        d[~bad].to_csv(p, index=False, encoding="utf-8-sig")
        print(f"  {base}: {int(bad.sum())} 行を退避 → 残り {int((~bad).sum())} 行")
    print(f"\n退避先: {a.quarantine_dir}")
    print("戻すときは --restore を付けて実行してください。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
