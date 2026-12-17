# -*- coding: utf-8 -*-
"""
学習データのうち**今の世代（v6）で評価し直す必要がある行**を集め、LLM評価用CSVにする
（2026-10-07 作成・2026-10-09 v6 で全面改訂・設計メモ §10.30）。

評価し直す行（refresh_train_data_ymulti.py が学習から外す行と同じ判定）
    01_切替の瞬間_作り直し   ノッチを切り替えた瞬間の行。2026-10-09 まで環境が記録の後にノッチの履歴を
                            更新していたので、継続時間・直前のノッチが1つずれていた（replay_states_ymulti.py）。
                            直した環境で同じ状態を作り直した値で書き出す
    02_3ノッチの組_作り直し  同じ状態で3ノッチを作った組（2/3が切り替えの瞬間）。組ごと作り直す
    03_基準変更_v6          v6 の修正で基準が変わった行（prompt_versions_ymulti.changed_in_v6_parts の11区分）と、
                            それより前の修正で基準が変わったのにまだ評価し直していない行
    04_矛盾したラベル        プロンプトの数値の規則から大きく外れたラベルの行（label_checks_ymulti.py）
    どの行も、作り直せた行は直した環境の値で、作り直せない行は元の値（停車中は記録を直した値）で書く。
    作り直せない「切り替えの瞬間」の行は正しい値が分からないので書かない（学習からも外す）。
    同じ状態は最初に当てはまったファイルにだけ入れる。新しい世代ですでに評価し直された状態は除く。

対比較（--paired N・既定120行）
    基準が変わっていない行から N 行を選び、**評価したときと同じ値のまま** 評価用csv_Yamagata_v6_paired/ に書く。
    v6 で評価し直したラベルと元のラベルを比べ、文面の整理だけでラベルが動いていないかを確かめる
    （学習データには入れない＝出力先を refresh の SOURCES に入れない）。

使い方:
    uv run python generate_eval_csv_outdated_ymulti.py --plan      # 件数だけ表示
    uv run python generate_eval_csv_outdated_ymulti.py             # → 評価用csv_Yamagata_v6_reeval/ と _v6_paired/
"""
import os
import glob
import re
import csv
import argparse

import numpy as np
import pandas as pd

import reward_features_ymulti as rf
import prompt_versions_ymulti as PV
import replay_states_ymulti as RS
from refresh_train_data_ymulti import SOURCES, source_files
from label_checks_ymulti import contradiction_mask
from generate_eval_csv_reeval_ymulti import reeval_key
from headway_table_ymulti import HeadwayTable

# 出力先・ファイル名は今の世代から作る（2026-10-13 v7。以前は v6 の決め打ち）
OUT_DIR_DEFAULT = f"評価用csv_Yamagata_{PV.CURRENT}_reeval"
PAIRED_DIR_DEFAULT = f"評価用csv_Yamagata_{PV.CURRENT}_paired"
FILES = ["01_切替の瞬間_作り直し", "02_3ノッチの組_作り直し", f"03_基準変更_{PV.CURRENT}", "04_矛盾したラベル"]
_PREFIX = re.compile(r"^(\d\d__|P\d?__|R\d\d__)+")


def base_key(r):
    """評価し直しの接頭辞（"05__" など）を外した、元の行の鍵。"""
    rr = dict(r)
    rr["run_id"] = _PREFIX.sub("", str(r.get("run_id", "")))
    return reeval_key(rr)


def write_current_contradictions(out_dir, plan=False):
    """今の世代（v6）で評価した行のうち矛盾と判定された行を、理由ごとのファイルに評価したときの値のまま書き出す
    （2026-10-11。直した環境で作った行なので作り直しは要らない。プロンプトの直しのあとで評価し直す）。"""
    from label_checks_ymulti import contradiction_parts
    # 同じ状態は最も新しいラベルだけで判定する（refresh_train_data_ymulti の「最も新しいラベルだけを使う」と同じ順位。
    # 2026-10-12。以前は評価し直して規則どおりになった状態も、元のラベルが矛盾していれば書き出していた）
    rank = {src: (PV.ORDER[gen], i) for i, (src, gen) in enumerate(SOURCES)}
    loaded, newest = [], {}
    for src, gen in SOURCES:
        if PV.ORDER[gen] < PV.ORDER[PV.CURRENT]:
            continue
        for p in source_files(src):
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
            d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
            keys = [base_key(r) for r in d.to_dict("records")]
            loaded.append((src, d, keys))
            for k in keys:
                newest[k] = max(newest.get(k, (-1, -1)), rank[src])
    rows_by = {}
    seen = set()
    for src, d, keys in loaded:
        d = d[[newest[k] == rank[src] for k in keys]]
        parts = contradiction_parts(d)
        for k, m in parts.items():
            for r in d[m].to_dict("records"):
                key = base_key(r)
                if key in seen:
                    continue
                seen.add(key)
                r["_src"], r["_why"] = src, k
                rows_by.setdefault(k, []).append(r)
    total = sum(len(v) for v in rows_by.values())
    print(f"今の世代で評価したのに矛盾した行 {total} 行（LLMが毎時60行なら約{total/60:.1f}時間）")
    for k, v in sorted(rows_by.items(), key=lambda kv: -len(kv[1])):
        print(f"   {k:28s} {len(v):4d} 行")
    if plan:
        return
    os.makedirs(out_dir, exist_ok=True)
    # 前に書き出したファイルを消す（判定を直すと理由ごとの件数と番号が変わり、古い番号のファイルが残るため）
    for old in glob.glob(os.path.join(out_dir, "[0-9][0-9]_*.csv")):
        os.remove(old)
    cols = list(rf.RAW_COLS) + ["reeval_src", "reeval_key", "paired_old_reward"]
    for i, (k, v) in enumerate(sorted(rows_by.items(), key=lambda kv: -len(kv[1])), 1):
        path = os.path.join(out_dir, f"{i:02d}_{k}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in v:
                r["paired_old_reward"] = r["reward"]
                r["reeval_src"] = f"{r['_src']}/{r.get('source_file', '')}"
                r["reeval_key"] = base_key(r)
                r["run_id"] = f"R{i:02d}__" + _PREFIX.sub("", str(r.get("run_id", "")))
                out = {c: ("" if (r.get(c) is None or (isinstance(r.get(c), float) and np.isnan(r.get(c))))
                           else r.get(c)) for c in cols}
                for c in rf.LLM_OUTPUT_COLS:
                    out[c] = ""
                w.writerow(out)
        print(f"  → {path}  {len(v)} 行")


def main():
    ap = argparse.ArgumentParser(description=f"今の世代（{PV.CURRENT}）で評価し直す行をLLM評価用CSVにする")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--paired-dir", default=PAIRED_DIR_DEFAULT)
    ap.add_argument("--paired", type=int, default=120, help="対比較に使う行数（0で作らない）")
    ap.add_argument("--paired-overwrite", action="store_true", help="対比較のCSVが既にあっても作り直す")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan", action="store_true", help="件数だけ表示して書き出さない")
    ap.add_argument("--current-contradictions", default=None, metavar="出力先",
                    help="今の世代で評価したのに矛盾と判定された行だけを、評価したときの値のまま書き出す（例: 評価用csv_Yamagata_v6_reeval2）")
    a = ap.parse_args()
    if a.current_contradictions:
        write_current_contradictions(a.current_contradictions, a.plan)
        return

    cache = RS.load_cache()
    if cache is None:
        raise SystemExit("作り直しの控えがありません。先に uv run python replay_states_ymulti.py を実行してください")
    frames = []
    for src, gen in SOURCES:
        for p in source_files(src):
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
            d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
            d["_src"], d["_gen"] = src, gen
            d["_key"] = [base_key(r) for r in d.to_dict("records")]
            frames.append(d)
    alld = pd.concat(frames, ignore_index=True)
    order = PV.ORDER

    # 新しい世代ですでに評価し直された状態（元の鍵で持つ）
    newest = alld.groupby("_key")["_gen"].agg(lambda g: max(order[x] for x in g)).to_dict()

    picked = {f: [] for f in FILES}
    seen = set()
    paired_pool = []
    for (src, gen), d in alld.groupby(["_src", "_gen"], sort=False):
        if order[gen] >= order[PV.CURRENT]:
            continue
        outd = PV.outdated_mask(d, gen).fillna(False)
        bad, _why = contradiction_mask(d[~outd])
        bad = bad.reindex(d.index, fill_value=False)
        st = RS.switch_status(d, cache)
        cat = pd.Series("", index=d.index)
        cat[(st == "switch")] = FILES[0]
        cat[(st == "triplet")] = FILES[1]
        cat[(cat == "") & outd & (st != "switch_unfixable")] = FILES[2]
        cat[(cat == "") & bad & (st != "switch_unfixable")] = FILES[3]
        for r, c, s_ in zip(d.to_dict("records"), cat, st):
            k = r["_key"]
            if newest.get(k, 0) > order[gen]:
                continue                         # この状態は新しい世代で評価し直されている
            if not c:
                if s_ == "ok":                   # 学習にそのまま残る行だけを対比較の候補にする
                    paired_pool.append(r)
                continue
            if k in seen:
                continue
            seen.add(k)
            picked[c].append(r)
    paired_pool = [r for r in paired_pool if r["_key"] not in seen]

    print(f"今の世代 {PV.CURRENT} で評価し直す行")
    for f in FILES:
        rows = picked[f]
        by = pd.Series([r["_src"] for r in rows]).value_counts().to_dict() if rows else {}
        print(f"   {f:28s} {len(rows):5d} 行  {by}")
    total = sum(len(v) for v in picked.values())
    print(f"   合計 {total:,} 行（LLMが毎時60行なら約{total/60:.0f}時間）")
    if a.plan:
        return

    # --- 書き出し（作り直せた行は直した環境の値に置き換える）---
    HW = HeadwayTable()
    os.makedirs(a.out_dir, exist_ok=True)
    cols = list(rf.RAW_COLS) + ["reeval_src", "reeval_key"]
    cidx = cache.index
    for i, f in enumerate(FILES, 1):
        path = os.path.join(a.out_dir, f"{f}.csv")
        n_new = 0
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in picked[f]:
                key = RS.keys_of(pd.DataFrame([r]))[0]
                hit = key in cidx and str(cache.loc[key, "replay_ok"]) == "1"
                if hit:
                    new = cache.loc[key]
                    for c in rf.RAW_COLS:
                        if "new__" + c in new.index:
                            r[c] = new["new__" + c]
                    n_new += 1
                else:
                    r = RS.patch_dwell_history(pd.DataFrame([r])).iloc[0].to_dict()
                    if "後続列車なし" not in str(r.get("backward_info", "")):
                        std = HW.standard(int(float(r["section"])), float(r["position"]))
                        r["headway_std_imbalance"] = std
                        r["headway_deviation"] = (float(r["headway_forward"]) - float(r["headway_backward"])) - std
                r["reeval_src"] = f"{r['_src']}/{r.get('source_file', '')}"
                r["reeval_key"] = r["_key"]
                r["run_id"] = f"{i:02d}__" + _PREFIX.sub("", str(r.get("run_id", "")))
                out = {c: ("" if (r.get(c) is None or (isinstance(r.get(c), float) and np.isnan(r.get(c))))
                           else r.get(c)) for c in cols}
                for c in rf.LLM_OUTPUT_COLS:
                    out[c] = ""
                w.writerow(out)
        print(f"  → {path}  {len(picked[f])} 行（うち直した環境で作り直した {n_new} 行）")

    # --- 対比較（評価したときと同じ値のまま）---
    paired_path = os.path.join(a.paired_dir, "00_対比較_基準が変わっていない行.csv")
    if a.paired > 0 and paired_pool and os.path.exists(paired_path) and not a.paired_overwrite:
        print(f"  対比較のCSVは既にあるので作り直しません（{paired_path}。作り直すなら --paired-overwrite）")
    elif a.paired > 0 and paired_pool:
        pool = pd.DataFrame(paired_pool)
        rng = np.random.default_rng(a.seed)
        pool["_strat"] = (pool["_src"].astype(str) + "|" + pool["phase"].astype(str).str[:6] + "|"
                          + pool["is_dwelling"].astype(str))
        groups = list(pool.groupby("_strat"))
        quota = {k: max(1, int(round(a.paired * len(g) / len(pool)))) for k, g in groups}
        sel = []
        for k, g in groups:
            n = min(quota[k], len(g))
            sel.append(g.iloc[rng.choice(len(g), n, replace=False)])
        ps = pd.concat(sel).sample(frac=1.0, random_state=a.seed).head(a.paired)
        os.makedirs(a.paired_dir, exist_ok=True)
        path = os.path.join(a.paired_dir, "00_対比較_基準が変わっていない行.csv")
        cols_p = list(rf.RAW_COLS) + ["reeval_src", "reeval_key", "paired_old_reward", "paired_old_gen"]
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols_p, extrasaction="ignore")
            w.writeheader()
            for r in ps.to_dict("records"):
                r["paired_old_reward"] = r["reward"]
                r["paired_old_gen"] = r["_gen"]
                r["reeval_src"] = f"{r['_src']}/{r.get('source_file', '')}"
                r["reeval_key"] = r["_key"]
                r["run_id"] = "P__" + _PREFIX.sub("", str(r.get("run_id", "")))
                out = {c: ("" if (r.get(c) is None or (isinstance(r.get(c), float) and np.isnan(r.get(c))))
                           else r.get(c)) for c in cols_p}
                for c in rf.LLM_OUTPUT_COLS:
                    out[c] = ""
                w.writerow(out)
        print(f"  → {path}  {len(ps)} 行（対比較用・学習データには入れない）")


if __name__ == "__main__":
    main()
