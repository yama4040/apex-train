# -*- coding: utf-8 -*-
"""
旧世代の学習データから「先行・後続・指令なし」の行のうち、**新世代とラベルの基準が揃っている部分だけ**を
取り出し、新しいスキーマへ変換して学習データ置き場へ追加する。

背景（設計メモ §10.22）
    第2世代プロンプト（2026-09-29）の評価は途中で、先行も後続もいない行が走行301行しかない。
    旧データには同条件の行が約3.1万行あるが、ラベルを付けたプロンプトの世代が違う。
    そこで同じ状況（フェーズ×ノッチ×モード×v_stdとの差×停止余裕）のセル平均を新旧で比べ、
    **新世代を半分に分けたときに偶然出る差より小さいフェーズだけ**を採用する。

    実測（2026-10-05・新世代4,749行時点）
        フェーズ        偶然の大きさ  legacy  ymulti  ymulti2
        駅出発直後        0.063      0.010   0.034   0.013   ← 採用
        駅停車中          0.000        -     0.000     -     ← 採用
        巡航              0.065      0.200   0.125   0.097   ← 不採用
        次駅への減速      0.076      0.222   0.203   0.195   ← 不採用
    巡航・減速は新世代の方が規則どおりはっきり点を付けている（9/14の配点改訂の後の世代のため）。
    旧データを混ぜるとその差がぼやける。

新しく増えた11列は、先行・後続・指令がない行では一意に決まる（新世代の同条件385行で確認）。
    signal_free_speed = speed_limit / dist_to_stop_limit = dist_to_next_station /
    delta_stop_eff = delta_stop / 後続の各列 = 0（到達時間は600）/ headway_forward・backward = 600 /
    headway_deviation = 0 / headway_std_imbalance = 標準票の値

使い方:
    uv run python reuse_old_solo_ymulti.py --dry-run     # 判定表だけ表示（何も書かない）
    uv run python reuse_old_solo_ymulti.py               # 採用分を学習データ置き場へ書き出す
    uv run python reuse_old_solo_ymulti.py --remove      # 書き出したファイルを消す
評価が進んで新世代が厚くなったら、もう一度実行すれば判定し直して上書きする。
"""
import os
import glob
import argparse

import numpy as np
import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf
from headway_table_ymulti import HeadwayTable, SECTION_DISTANCE_KM as SECTION_LEN_KM

# 取り込み元（旧世代）。2つ目は停車判断を網羅させた評価（9/19）で、旧学習データには入っていなかった。
# _dqn・_gap・_gap2・旧評価済ログ_Yamagata は旧学習データの ymulti3・gap_batch1・ymulti2・ymulti と同じ評価なので、
# 指定しても重複は (run_id, time, current_notch, reward) で除く。
OLD_DIRS_DEFAULT = ["train_reward_csv_direct_Yamagata_旧世代_20261005150033",
                    "評価済ログ_Yamagata_dwell"]
OUT_NAME = "reuse_old_solo.csv"           # 学習データ置き場に置く名前（*.csv なので学習で読まれる）
MIN_MATCHED = 30                          # この行数未満しか比べられないフェーズは判定しない（不採用）
NULL_REPEATS = 400                        # 新世代を半分に分ける回数（2026-10-11 に20→400。20回だと乱数の種で
                                          # 駅出発直後の偶然の大きさが0.041〜0.059と揺れ、境目の判定が作り直しのたびに反転した）


# =============================================================================
# 抽出とセルの定義
# =============================================================================
def solo_rows(df):
    """先行・後続・指令がない行だけを残す（旧データには後続・指令の列が無い場合がある）。"""
    m = df["forward_info"].astype(str).str.contains("先行列車なし") & df["reward"].notna()
    # 区間の外にある行（単一区間から変換した legacy は出発位置が駅より約19m手前で、
    # そこでは v_std が0になり「v_std との差」が壊れる）は使わない（2026-10-06）
    if "dist_to_next_station" in df and "section" in df:
        L = df["section"].fillna(0).astype(int).map({i: d * 1000.0 for i, d in enumerate(SECTION_LEN_KM)})
        m &= df["dist_to_next_station"].astype(float) <= L + 1.0
    if "backward_info" in df:
        m &= df["backward_info"].astype(str).str.contains("後続列車なし")
    if "dispatch_type" in df:
        m &= df["dispatch_type"].fillna("none").astype(str) == "none"
    return df[m].copy()


def add_cells(d):
    """比較用のセル（状況）を付ける。走行中と停車中で軸を変える。"""
    d["mode"] = d.apply(lambda r: rf.decide_mode(r.to_dict()), axis=1)
    d["_ph"] = d["phase"].astype(str)
    notch = d["current_notch"].astype(str).str.slice(0, 2)
    run = d["is_dwelling"].astype(float) < 0.5
    vb = pd.cut(d["v_std_deviation"].astype(float), [-999, -15, -5, 5, 15, 999],
                labels=list("abcde")).astype(str)
    db = pd.cut(d["delta_stop"].astype(float), [-999, 0, 15, 60, 400, 99999],
                labels=list("vwxyz")).astype(str)
    ob = pd.cut(d.get("dwell_over_std", pd.Series(0.0, index=d.index)).astype(float),
                [-1, 0.5, 10, 30, 9999], labels=list("pqrs")).astype(str)
    d["_cell"] = np.where(run, d["_ph"] + "|" + notch + "|" + d["mode"] + "|" + vb + "|" + db,
                          d["_ph"] + "|" + notch + "|" + ob)
    return d


def systematic_diff(a, b):
    """セル平均どうしの差を a の行数で重み付けした平均（＝系統的なずれ）をフェーズ別に返す。"""
    ma = a.groupby(["_ph", "_cell"])["reward"].agg(["mean", "count"])
    mb = b.groupby("_cell")["reward"].mean().rename("mb")
    ma = ma.join(mb, on="_cell", how="inner")
    out = {}
    for ph, t in ma.groupby(level="_ph"):
        out[ph] = (float(np.average((t["mean"] - t["mb"]).abs(), weights=t["count"])),
                   int(t["count"].sum()))
    return out


# =============================================================================
# 新しい列を埋める
# =============================================================================
def fill_new_columns(d, table):
    """先行・後続・指令がない行で一意に決まる値を入れる（環境と同じ規約）。"""
    d["signal_free_speed"] = d["speed_limit"].astype(float)
    d["dist_to_stop_limit"] = d["dist_to_next_station"].astype(float)
    d["delta_stop_eff"] = d["delta_stop"].astype(float)
    d["backward_info"] = "後続列車なし"
    d["backward_train_delay"] = 0.0
    d["backward_dwell_elapsed"] = 0.0
    d["backward_departed"] = 0.0
    d["backward_time_to_ego"] = 600.0
    d["headway_forward"] = 600.0
    d["headway_backward"] = 600.0
    d["headway_deviation"] = 0.0
    if "dispatch_type" not in d:
        d["dispatch_type"] = "none"
        d["dispatch_info"] = "指令なし"
    d["headway_std_imbalance"] = [table.standard(int(s), float(p)) for s, p in
                                  zip(d["section"].fillna(0), d["position"].fillna(0.0))]
    return d


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="旧世代の単独走行データのうち基準が揃っている部分を再利用する")
    ap.add_argument("--old-dir", nargs="+", default=OLD_DIRS_DEFAULT, help="取り込み元（複数可）")
    ap.add_argument("--train-dir", default=CFG.TRAIN_CSV_DIR)
    ap.add_argument("--dry-run", action="store_true", help="判定表だけ表示して書き出さない")
    ap.add_argument("--remove", action="store_true", help="書き出したファイルを消す")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out_path = os.path.join(a.train_dir, OUT_NAME)
    if a.remove:
        if os.path.exists(out_path):
            os.remove(out_path)
            print(f"削除しました: {out_path}")
        else:
            print("書き出したファイルはありません")
        return

    # --- 新世代（学習データ置き場のうち、このスクリプトの出力以外） ---
    new_files = [p for p in glob.glob(os.path.join(a.train_dir, "*.csv"))
                 if os.path.basename(p) != OUT_NAME]
    g = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig") for p in new_files],
                  ignore_index=True)
    g = add_cells(solo_rows(g))
    print(f"新世代: {len(new_files)} ファイル / 先行・後続・指令なし {len(g):,} 行")

    # --- 偶然で出る大きさ（新世代を半分ずつに分けて測る） ---
    rng = np.random.default_rng(a.seed)
    acc = {}
    for _ in range(NULL_REPEATS):
        m = rng.random(len(g)) < 0.5
        for ph, (v, _n) in systematic_diff(g[m], g[~m]).items():
            acc.setdefault(ph, []).append(v)
    null = {ph: float(np.mean(v)) for ph, v in acc.items()}

    # --- 旧ファイルごと・フェーズごとに判定 ---
    table = HeadwayTable()
    picked, report = [], []
    seen = set()
    # 今のプロンプトで評価し直した状態は、古いラベルの方を使わない（同じ状態に2つのラベルが入るのを防ぐ）
    reeval = set()
    from refresh_train_data_ymulti import source_files      # 名前を変えた評価済みファイルも拾う（2026-10-09）
    # 【2026-11-08】評価済ログ_Yamagata_v20c: 古い世代の出発直後の力行などを v20 のプロンプトで評価し直した行（generate_eval_csv_v20c_ymulti。
    # 再利用分の行には reeval_key が付いている）
    # 【2026-11-09】評価済ログ_Yamagata_v20d: 古い世代のラベルの評価し直しの残り（generate_eval_csv_v20d_ymulti の 03）
    # 【2026-11-11】評価済ログ_Yamagata_v20e: その残り（generate_eval_csv_v20e_ymulti の 03）
    for d in ("評価済ログ_Yamagata_reeval", "評価済ログ_Yamagata_reeval_hold", "評価済ログ_Yamagata_v6_reeval", "評価済ログ_Yamagata_v20c",
              "評価済ログ_Yamagata_v20d", "評価済ログ_Yamagata_v20e"):
        for p in source_files(d):
            cols = pd.read_csv(p, nrows=0, encoding="utf-8-sig").columns
            if "reeval_key" in cols:
                reeval |= set(pd.read_csv(p, low_memory=False, encoding="utf-8-sig", usecols=["reeval_key"])["reeval_key"].astype(str))
    if reeval:
        print(f"評価し直し済みの状態 {len(reeval):,} 件は古いラベルを使いません")
    files = [p for d in a.old_dir for p in sorted(glob.glob(os.path.join(d, "*.csv")))
             if "failed" not in os.path.basename(p)]
    for p in files:
        name = os.path.join(os.path.basename(os.path.dirname(p)), os.path.basename(p))
        o = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        if "reward" not in o or "forward_info" not in o:
            continue
        # 取り込み元どうしの重複を除く（同じ評価が別名で残っている）
        key = list(zip(o.get("run_id", pd.Series([""] * len(o))).astype(str), o["time"].astype(str),
                       o["current_notch"].astype(str), o["reward"].astype(str)))
        dup = np.array([k in seen for k in key])
        seen.update(key)
        if reeval and "position" in o:
            rk = (o.get("run_id", pd.Series([""] * len(o), index=o.index)).astype(str) + "|" + o["time"].astype(str)
                  + "|" + o["current_notch"].astype(str) + "|" + o["position"].astype(float).map(lambda x: f"{x:.4f}"))
            dup |= rk.isin(reeval).values
        o = o[~dup]
        o = solo_rows(o)
        if not len(o):
            continue
        o = add_cells(o)
        diffs = systematic_diff(o, g)
        for ph, rows in o.groupby("_ph"):
            v, n = diffs.get(ph, (float("nan"), 0))
            ref = null.get(ph, float("nan"))
            ok = (n >= MIN_MATCHED) and (v <= ref + 1e-9)
            report.append((name, ph, len(rows), n, v, ref, ok))
            if ok:
                rows = rows.copy()
                rows["reuse_source"] = name
                picked.append(rows)

    print(f"\n判定（系統的なずれ ≦ 偶然の大きさ かつ 比べられた行 ≧ {MIN_MATCHED} なら採用）")
    print(f"{'取り込み元':46s} {'フェーズ':16s} {'候補':>6s} {'比較':>6s} {'ずれ':>7s} {'偶然':>7s}  判定")
    for name, ph, nr, n, v, ref, ok in report:
        print(f"{name[-46:]:46s} {ph[:14]:16s} {nr:6,} {n:6,} {v:7.3f} {ref:7.3f}  {'採用' if ok else '－'}")

    if not picked:
        print("\n採用できる行はありませんでした。")
        return
    out = pd.concat(picked, ignore_index=True)
    out = fill_new_columns(out, table)
    # 【2026-10-09】ノッチ履歴の記録のずれ（replay_states_ymulti.py）。旧世代の行は作り直せないので、
    # 切り替えの瞬間と確定する行（走行中で「直前と同じノッチ」）は使わず、停車中の行は記録を直して使う
    import replay_states_ymulti as RS
    sw = RS.definite_switch(out)
    if sw.any():
        print(f"切り替えの瞬間と確定する行 {int(sw.sum())} 行は使いません（記録のずれ）")
    out = RS.patch_dwell_history(out[~sw].reset_index(drop=True))
    # 【2026-10-09】旧世代のラベルは v2 より前のプロンプトで付いたものなので、v3〜v6 の修正で基準が変わった行
    # （停車完了・巡航の速すぎ帯・定速保持の力行・v6 の11区分など）と、数値の規則と矛盾するラベルは使わない。
    # 新世代の行が少ないフェーズでは新旧の比較の検出力が落ち、基準の違う行まで「採用」になってしまうため
    # （実測: 学習データを作り直したあと、停車完了566行・巡航139行が採用に回った）
    from prompt_versions_ymulti import outdated_mask
    from label_checks_ymulti import contradiction_mask
    od = outdated_mask(out, "v2").fillna(False)
    bad, _ = contradiction_mask(out[~od])
    bad = bad.reindex(out.index, fill_value=False)
    if od.any() or bad.any():
        print(f"基準が変わった行 {int(od.sum())} 行・矛盾したラベル {int(bad.sum())} 行は使いません")
    out = out[~od & ~bad].reset_index(drop=True)
    out = out.drop(columns=[c for c in ("_ph", "_cell") if c in out])
    if out.empty:
        # 【2026-11-21】v25 の判定では、採用のフェーズ（駅停車完了）の候補が切り替えの瞬間・基準が変わった行で全部外れて0行になった
        # （5駅の学習データを作るとき）。0行なら書き出さず、前に書いた再利用分も残さない
        print("\n採用できる行はありませんでした（切り替えの瞬間・基準が変わった行を除くと0行）。")
        if not a.dry_run and os.path.exists(out_path):
            os.remove(out_path)
            print(f"前に書いた再利用分を消しました: {out_path}")
        return
    # 学習スクリプトの整合を確かめる（モードの再判定・特徴量の非有限値）
    X, _ = rf.build_state_matrix(out)
    assert np.isfinite(X).all(), "特徴量に非有限値があります"
    print(f"\n採用 {len(out):,} 行（フェーズ別 {out['phase'].astype(str).str.slice(0, 8).value_counts().to_dict()}）")
    if a.dry_run:
        print("--dry-run のため書き出していません")
        return
    keep = [c for c in rf.RAW_COLS if c in out.columns] + ["checks", "reuse_source"]
    out[[c for c in keep if c in out.columns]].to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"書き出し: {out_path}")
    print("このあと `uv run python train_reward_network_ymulti.py` で学習し直してください。")


if __name__ == "__main__":
    main()
