# -*- coding: utf-8 -*-
"""
DQNが訪れた状態のうち、報酬NNの学習データの範囲外にあるものを選び、**同じ状態で3ノッチすべて**を作って
LLM評価用CSVにする（2026-10-06・設計メモ §10.26）。

背景（設計メモ §10.24〜10.25）
    DQNが訪れた状態の82〜86%（減速フェーズ）が学習データの範囲外で、報酬NNはそこで推測の点を付けていた。
    DQNはその穴（速度超過して惰行すると0.90・駅手前の力行⇔制動・区間1で這う方が得）を突き、
    学習を延ばすほど到達が減った（37 → 28/38）。汎用の評価用CSVを全部評価するとLLMの処理量では
    数百時間かかるので、**DQNが実際に行く所で、NNが知らない所**だけを評価させる。

選び方
    1. DQNのテスト走行ログ（`--cycles` の各サイクル × 全テストケース）の走行中の行について、
       学習データ（本番NNのスケーラで標準化した101次元）への最近傍距離を測り、
       学習データどうしの最近傍距離の95%点を超える行を「範囲外」とする。
    2. 範囲外の行をグループに分け、グループ内は層（区間×ノッチ×直前ノッチ×v_stdとの差×駅までの距離）ごとに
       √件数に比例して枠を配り、層の中では**互いに離れた状態から順に**選ぶ（最遠点の貪欲法）。
    3. 選んだ状態の直前に環境を戻し（同じ操作列で再生して `snapshot()`）、惰行・力行・制動の
       それぞれを1歩進めた状態を書き出す（禁止されている行動は除く）。

出力（`--out-dir`・既定 評価用csv_Yamagata_visited/）。評価ランナーはファイル名の順に処理するので、
重要なものほど番号を小さくしてある。
    01_再評価.csv        評価済みの行のうち、2026-10-06のプロンプト修正で基準が変わった行
                         （停車完了・通常運転の巡航で v_std を5km/h以上上回る行）。古いラベルは控えを
                         train_reward_csv_direct_Yamagata_退避/ に残す。学習データからの除外は
                         refresh_train_data_ymulti.py が世代の規則として毎回行う
    02_停車完了.csv      DQNが駅に止まった瞬間（実際の行のみ）
    03_減速_通常.csv     次駅への減速フェーズ・通常運転（駅手前の這い・力行⇔制動・減速しすぎ）
    04_巡航_速すぎ.csv   巡航・通常運転で v_std を2km/h以上上回る
    05_区間1_巡航.csv    区間1（白兎→蚕桑）の巡航（上り勾配）
    06_その他.csv        上記以外の範囲外（走行中）

使い方:
    uv run python generate_eval_csv_visited_ymulti.py --run data_ymulti/<run> --plan     # 件数だけ表示
    uv run python generate_eval_csv_visited_ymulti.py --run data_ymulti/<run>            # 書き出す
    uv run python generate_eval_csv_visited_ymulti.py --run data_ymulti/<run> --points 200 --cycles 3100 26800
"""
import os
import re
import csv
import glob
import json
import argparse
import contextlib
import io
from collections import defaultdict

import numpy as np
import pandas as pd
import joblib
from sklearn.neighbors import NearestNeighbors

import config_ymulti as CFG
import reward_features_ymulti as rf
from actions import Actions
from environment_ymulti import EnvironmentYMulti

OUT_DIR_DEFAULT = "評価用csv_Yamagata_visited"
QUARANTINE_DIR = "train_reward_csv_direct_Yamagata_退避"
# 再評価する行を探す元（修正前のプロンプトで評価された行）
RE_SOURCES = [os.path.join("評価済ログ_Yamagata", "llm_evaluated_dataset_ymulti.csv"),
              os.path.join(CFG.TRAIN_CSV_DIR, "reuse_old_solo.csv")]
NOTCH = {"惰行中": int(Actions.coasting), "力行（加速）中": int(Actions.acceleration),
         "ブレーキ（減速）中": int(Actions.deceleration)}
NOTCH_TAG = {int(Actions.coasting): "C", int(Actions.acceleration): "P", int(Actions.deceleration): "B"}
# 選ぶ状態の数の配分（走行中の範囲外のグループ）
SHARE = {"03_減速_通常": 0.40, "04_巡航_速すぎ": 0.20, "05_区間1_巡航": 0.25, "06_その他": 0.15}


# =============================================================================
def prompt_fix_mask(d):
    """2026-10-06 のプロンプト修正で基準が変わった行（停車完了・通常運転の巡航の速すぎ帯）。"""
    stop = d["phase"].astype(str).str.startswith("駅停車完了")
    over = ((d["mode"].astype(str) == "normal") & d["phase"].astype(str).str.startswith("巡航")
            & (d["is_dwelling"].astype(float) < 0.5)
            & (d["current_speed"].astype(float) - d["v_std"].astype(float) >= CFG.V_STD_OVER_CAP))
    return stop | over


def group_of(r):
    ph = str(r["phase"])
    if ph.startswith("駅停車完了"):
        return "02_停車完了"
    if ph.startswith("次駅への減速") and r["mode"] == "normal":
        return "03_減速_通常"
    if ph.startswith("巡航") and r["mode"] == "normal" and r["current_speed"] - r["v_std"] >= 2.0:
        return "04_巡航_速すぎ"
    if ph.startswith("巡航") and int(r["section"]) == 1:
        return "05_区間1_巡航"
    return "06_その他"


def stratum_of(r):
    dv = r["current_speed"] - r["v_std"]
    vb = int(np.digitize(dv, [-15, -5, 2, 5, 10]))
    db = int(np.digitize(r["dist_to_next_station"], [20, 100, 400]))
    return (int(r["section"]), str(r["current_notch"])[:2], str(r["prev_notch"])[:2], vb, db)


def farthest_points(X, k, seed_d):
    """最遠点の貪欲法。最初は学習データから最も遠い点、以降は選んだ点から最も遠い点。"""
    if k >= len(X):
        return list(range(len(X)))
    picked = [int(np.argmax(seed_d))]
    dmin = np.linalg.norm(X - X[picked[0]], axis=1)
    while len(picked) < k:
        i = int(np.argmax(dmin))
        # 【2026-10-19】残りがすべて選んだ点と同じ（距離0）なら止める。以前は止めずに、選び終えた点を何度も返していた
        # （起点駅の停車から始めるシナリオでは、発車するまで走らせ方によらず同じ状態になり、同じ候補が並ぶ）
        if dmin[i] <= 0.0:
            break
        picked.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(X - X[i], axis=1))
    return picked


def available_cycles(run):
    """テストが最後まで終わった（サマリがある）サイクル。0サイクル目は学習前のランダムな方策なので除く。"""
    cs = sorted({int(m.group(1)) for p in glob.glob(os.path.join(run, "*_summary.json"))
                 if (m := re.match(r"(\d+)_summary\.json$", os.path.basename(p)))})
    return [c for c in cs if c > 0]


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="DQNが訪れた状態から、報酬NNが知らない所を選んでLLM評価用CSVにする")
    ap.add_argument("--run", required=True, help="DQNの run ディレクトリ（data_ymulti/<run>）")
    ap.add_argument("--cycles", type=int, nargs="*", default=None,
                    help="使うサイクル（省略時は最初・最後を含む4点を等間隔に選ぶ）")
    ap.add_argument("--points", type=int, default=120, help="走行中に選ぶ状態の数（1状態あたり最大3行）")
    ap.add_argument("--stops", type=int, default=40, help="停車完了の行の上限")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--plan", action="store_true", help="件数だけ表示して書き出さない")
    a = ap.parse_args()

    cyc = a.cycles or available_cycles(a.run)
    if not a.cycles and len(cyc) > 4:
        cyc = [cyc[int(round(i))] for i in np.linspace(0, len(cyc) - 1, 4)]
    print(f"run: {a.run} / サイクル: {cyc}")

    # --- 学習データと範囲外の基準 ---
    tr_files = glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))
    tr = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig") for p in tr_files], ignore_index=True)
    sc = joblib.load(CFG.REWARD_SCALER_PATH)
    Xt = sc.transform(rf.build_state_matrix(tr)[0])
    nn = NearestNeighbors(n_neighbors=2).fit(Xt)
    thr = float(np.percentile(nn.kneighbors(Xt)[0][:, 1], 95))
    print(f"学習データ {len(tr):,} 行 / 範囲外の基準（学習データどうしの最近傍距離の95%点）{thr:.2f}")

    # --- 1. 訪れた状態（走行中）を集める ---
    logs, metas = [], {}
    for c in cyc:
        for p in glob.glob(os.path.join(a.run, f"{c}_*.csv")):
            m = re.match(rf"{c}_(\d+)\.csv$", os.path.basename(p))
            if not m:
                continue
            ci = int(m.group(1))
            meta = json.load(open(p[:-4] + "_meta.json", encoding="utf-8"))
            metas[(c, ci)] = meta
            d = pd.read_csv(p, low_memory=False)
            d["_cycle"], d["_ci"], d["_k"] = c, ci, np.arange(len(d))
            logs.append(d)
    v = pd.concat(logs, ignore_index=True)
    v = v[v["is_dwelling"] < 0.5].reset_index(drop=True)
    v["mode"] = v["mode"].astype(str)
    Xv = sc.transform(rf.build_state_matrix(v)[0])
    v["_dist"] = nn.kneighbors(Xv, n_neighbors=1)[0][:, 0]
    v["_group"] = [group_of(r) for r in v.to_dict("records")]
    stop_rows = v[v["_group"] == "02_停車完了"]
    run_rows = v[(v["_group"] != "02_停車完了") & (v["_dist"] > thr)]
    print(f"訪れた状態（走行中）{len(v):,} 歩 / 範囲外 {int((v['_dist'] > thr).sum()):,} 歩 / 停車完了 {len(stop_rows)} 回")

    # --- 2. 選ぶ ---
    picks = {}
    for g, share in SHARE.items():
        gv = run_rows[run_rows["_group"] == g]
        quota = int(round(a.points * share))
        if not len(gv) or quota <= 0:
            picks[g] = gv.iloc[0:0]
            continue
        st = defaultdict(list)
        for i, r in zip(gv.index, gv.to_dict("records")):
            st[stratum_of(r)].append(i)
        w = {k: np.sqrt(len(ix)) for k, ix in st.items()}
        tot = sum(w.values())
        chosen = []
        for k, ix in sorted(st.items(), key=lambda kv: -len(kv[1])):
            q = max(1, int(round(quota * w[k] / tot)))
            sub = Xv[ix]
            sel = farthest_points(sub, min(q, len(ix)), v.loc[ix, "_dist"].values)
            chosen += [ix[j] for j in sel]
        chosen = sorted(chosen, key=lambda i: -v.loc[i, "_dist"])[:quota]
        picks[g] = v.loc[chosen]
    if len(stop_rows) > a.stops:
        idx = np.linspace(0, len(stop_rows) - 1, a.stops).round().astype(int)
        stop_rows = stop_rows.iloc[idx]
    picks["02_停車完了"] = stop_rows

    # 再評価（学習データのうちプロンプト修正で基準が変わった行）
    re_rows = []
    for p in RE_SOURCES:
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        d = d[pd.to_numeric(d["reward"], errors="coerce").notna()]
        m = prompt_fix_mask(d)
        if m.any():
            re_rows.append((p, d, m))
    n_re = sum(int(m.sum()) for _, _, m in re_rows)

    print("\n■ 書き出す予定")
    print(f"  01_再評価        {n_re:4d} 行（古いラベルの控えは {QUARANTINE_DIR}/ へ）")
    print(f"  02_停車完了      {len(picks['02_停車完了']):4d} 行")
    for g in SHARE:
        print(f"  {g:14s} {len(picks[g]):4d} 状態 × 最大3ノッチ")
    total = n_re + len(picks["02_停車完了"]) + sum(3 * len(picks[g]) for g in SHARE)
    print(f"  合計 最大 {total} 行（LLMが毎時20行なら約{total/20:.0f}時間・毎時6行なら約{total/6:.0f}時間）")
    if a.plan:
        return

    # --- 3. 再生して3ノッチの組を作る ---
    os.makedirs(a.out_dir, exist_ok=True)
    runname = os.path.basename(os.path.normpath(a.run))
    want = defaultdict(dict)          # (cycle, ci) -> {k: group}
    for g, df in picks.items():
        for r in df[["_cycle", "_ci", "_k"]].itertuples(index=False):
            want[(int(r[0]), int(r[1]))][int(r[2])] = g
    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule")
    out = defaultdict(list)
    n_mismatch = 0
    for (c, ci), ks in sorted(want.items()):
        meta = metas[(c, ci)]
        log = pd.read_csv(os.path.join(a.run, f"{c}_{ci}.csv"), low_memory=False)
        env.reset(**meta.get("kw", {}))
        last = max(ks)
        for k, row in enumerate(log.itertuples(index=False)):
            if k > last:
                break
            act = NOTCH[row.current_notch]
            g = ks.get(k)
            if g is not None:
                snap = env.snapshot()
                trial = [act] if g == "02_停車完了" else [b for b in range(3) if not env.forbidden_action[b]]
                for b in trial:
                    env.restore(snap)
                    env.step(b)
                    raw = dict(env.last_raw_state)
                    raw["run_id"] = f"{g[:2]}__{runname}__c{c}__ci{ci}__k{k}__{NOTCH_TAG[b]}"
                    raw["visit_src"] = f"{runname}/{c}_{ci}.csv#{k}"
                    raw["visit_actual"] = int(b == act)
                    out[g].append(raw)
                env.restore(snap)
            env.step(act)
            # 走行ログの位置は「駅に止まった瞬間に駅位置へそろえる前」の値なので、同じ生の状態どうしで比べる
            if abs(env.last_raw_state["position"] - row.position) > 1e-6:
                n_mismatch += 1
                break
    if n_mismatch:
        print(f"[注意] 再生が走行ログと一致しなかったケース {n_mismatch} 件（そのケースの以降の行は使っていない）")

    cols = list(rf.RAW_COLS) + ["visit_src", "visit_actual"]
    for g, rows in sorted(out.items()):
        path = os.path.join(a.out_dir, f"{g}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                r = {k: ("" if r.get(k) is None else r.get(k, "")) for k in cols}
                for k in rf.LLM_OUTPUT_COLS:
                    r[k] = ""
                w.writerow(r)
        print(f"  → {path}  {len(rows)} 行")

    # 再評価の行（古いラベルは退避する）
    path = os.path.join(a.out_dir, "01_再評価.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for p, d, m in re_rows:
            for r in d[m].to_dict("records"):
                r = {k: ("" if pd.isna(r.get(k, "")) else r.get(k, "")) for k in cols}
                r["run_id"] = f"01__{r['run_id']}"
                r["visit_src"] = os.path.basename(p)
                for k in rf.LLM_OUTPUT_COLS:
                    r[k] = ""
                w.writerow(r)
    print(f"  → {path}  {n_re} 行")
    if n_re:
        os.makedirs(QUARANTINE_DIR, exist_ok=True)
        for p, d, m in re_rows:
            q = os.path.join(QUARANTINE_DIR, "prompt_fix_20261006__" + os.path.basename(p))
            d[m].to_csv(q, index=False, encoding="utf-8-sig")
            print(f"  [控え] 古いラベル {int(m.sum())} 行 → {q}")
    print("\nこのあと `uv run python refresh_train_data_ymulti.py` で学習データを作り直してください"
          "（修正前の世代から基準が変わった行を除く）。")


if __name__ == "__main__":
    main()
