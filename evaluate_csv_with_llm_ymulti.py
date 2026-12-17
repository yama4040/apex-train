# -*- coding: utf-8 -*-
"""
複数駅間版（羽前成田→白兎→蚕桑・3ノッチ）のLLM評価ランナー。

既存 `evaluate_csv_with_llm.py`（単一区間）も東西線版 `evaluate_csv_with_llm_multi.py` も
**一切変更しない**。プロンプト本文は `prompt_ymulti.py` に分離してあり、本スクリプトは
「CSVを読む → プロンプトを組む → LLMへ送る → 応答を検証して書き戻す」だけを行う。

    入力  評価用csv_Yamagata/*.csv       （generate_eval_csv_ymulti.py の出力）
    出力  評価済ログ_Yamagata/llm_evaluated_dataset_ymulti.csv   （mode/reward/reason/checks 付き）
          評価済ログ_Yamagata/llm_evaluation_failed_rows.csv     （評価に失敗した行の退避先）

【重要】既存の `評価用csv/` `train_reward_csv_direct/` とは絶対に混ぜないこと。
プロンプト世代の混在は過去にラベル矛盾の実害を出している。

使い方:
    python evaluate_csv_with_llm_ymulti.py --dry-run            # APIを呼ばずプロンプトを検証
    python evaluate_csv_with_llm_ymulti.py --limit 20           # 20行だけ試す
    python evaluate_csv_with_llm_ymulti.py --workers 6          # 本番（並列6）
    python evaluate_csv_with_llm_ymulti.py --resume             # 中断した続きから
    python evaluate_csv_with_llm_ymulti.py --prompt-variant K1 --in-dir <入力> --out-dir <出力>
        # 運転の知識を与えた変種（prompt_knowledge_ymulti.py。K1〜K3 は学習データの取り込み元には書けない）
"""
import os
import re
import csv
import glob
import json
import time
import argparse
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv

import config_ymulti as CFG
import prompt_ymulti as PY
import reward_features_ymulti as rf

load_dotenv()

IN_DIR = CFG.EVAL_CSV_DIR
OUT_DIR = CFG.EVALUATED_DIR
OUT_NAME = "llm_evaluated_dataset_ymulti.csv"
FAIL_NAME = "llm_evaluation_failed_rows.csv"

MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

# --- 通信の設定（2026-10-06・設計メモ §10.25）---
# 【ストリーミング受信を既定にする】研究室のサーバ（vLLM）は手前の中継（openresty）が要求を順に流し、
# vLLMでは常に1件ずつ処理される。他の利用者の要求が常に1件流れているため、こちらの要求は
# 中継で約140秒待たされ、一括受信だと「待ち＋生成」が約270秒を超えた時点で 504 Gateway Time-out に
# なっていた（実測: 同じ1行が一括受信は271.5秒で504、ストリーミングは207.6秒で完了）。
# さらに vLLM 側では切られた要求も最後まで生成されており（abort が0件）、サーバの時間を二重に使っていた。
# ストリーミングならトークンが流れ続けるので切られず、切断されたときは vLLM が生成を止められる。
STREAM = True
TIMEOUT_S = 900.0          # ストリーミングでは「受信が途切れてよい時間」の上限として効く
REASONING_EFFORT = None    # None＝サーバの既定（gpt-oss は medium）。"low" で推論が約半分（品質は要確認）

# CSVの文字列 → float に直す列
NUMERIC = {
    "time", "position", "holding_time", "prev_notch_duration",
    "current_speed", "speed_limit", "signal_speed",
    "required_speed", "target_speed_no_stop", "v_std", "v_std_deviation",
    "dist_to_next_station", "time_to_next_station", "req_stop_dist", "delta_stop",
    "current_gradient", "coast_accel", "power_accel",
    "coast_reachable", "coast_arrival_speed",
    "delay", "total_delay", "total_remaining_distance", "total_remaining_time",
    "is_dwelling", "dwell_elapsed", "dwell_min", "dwell_max", "dwell_over_std",
    "time_to_stop_limit",
    "dist_to_stop_limit", "delta_stop_eff",
    "forward_train_delay", "standard_headway",
    "forward_clear_remaining_time", "forward_observed_delay", "forward_dwell_elapsed",
    "backward_train_delay", "backward_dwell_elapsed", "backward_departed",
    "backward_time_to_ego",
    "headway_forward", "headway_backward", "headway_std_imbalance", "headway_deviation",
    "dispatch_station_ahead", "dispatch_elapsed", "dispatch_expected_dwell",
}
# 【2026-11-20 東西線】東西線の行だけが持つ数の列（std_notch は文字列なので入れない）
if PY.TOZAI:
    NUMERIC = NUMERIC | {"atc_signal_speed", "cbtc_signal_speed", "dwell_std", "forward_sched_dep_remaining", "forward_base_dwell",
                         "standard_arrival_interval"}   # origin_interval_remaining は空＝始発駅でない、なので入れない（0 に潰さない）

_write_lock = threading.Lock()
# Ctrl+C で「新しいリクエストを出すのをやめる」ためのフラグ。
# 実行中の応答は待って書き込ませる（途中で強制終了するとCSVに壊れた行が残りうるため）。
_stop = threading.Event()


# =========================================================================
# 1. 行 → プロンプト
# =========================================================================
def row_to_features(row):
    f = dict(row)
    for k in NUMERIC:
        v = f.get(k)
        f[k] = float(v) if v not in (None, "") else 0.0
    f["is_dwelling"] = bool(f.get("is_dwelling", 0) >= 0.5)
    f["stations_remaining"] = int(float(row.get("stations_remaining") or 0))
    f["forward_departed_next"] = row.get("forward_departed_next") or None
    f["dispatch_type"] = row.get("dispatch_type") or "none"
    f["dispatch_info"] = row.get("dispatch_info") or "指令なし"
    # **signal_free_speed は空欄＝「どんな速度でも現示に当たる」**という意味を持つ。
    # NUMERIC に入れて 0.0 に潰すと「0km/hなら当たらない」と真逆に読める。
    v = row.get("signal_free_speed")
    f["signal_free_speed"] = None if v in (None, "", "nan", "None") else float(v)
    missing = [k for k in PY.FEATURE_KEYS if k not in f]
    if missing:
        raise KeyError(f"CSVに必要な列がありません: {missing}")
    return f


# =========================================================================
# 2. LLM呼び出し
# =========================================================================
def _call_once(prompt_text):
    from openai import OpenAI
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_API_URL")
    if not api_key or not base_url:
        raise RuntimeError(".env に LLM_API_KEY / LLM_API_URL が設定されていません")
    client = OpenAI(api_key=api_key, base_url=base_url)
    kw = dict(
        model=MODEL,
        messages=[
            # 役割はプロンプトの世代と一緒に管理する（prompt_ymulti.SYSTEM_MESSAGE。2026-10-09 v6〜）
            {"role": "system", "content": PY.SYSTEM_MESSAGE},
            {"role": "user", "content": prompt_text},
        ],
        temperature=0.0,
        # 一括受信のときの経緯: プロンプト約12500文字・1件あたり59秒（1〜2並列）、4並列で平均81秒・
        # 最大142秒、8並列で平均154秒。120秒だと正常な応答がタイムアウト扱いになり投げ直しで遅くなった。
        timeout=TIMEOUT_S if STREAM else 300.0,
    )
    if REASONING_EFFORT:
        kw["reasoning_effort"] = REASONING_EFFORT
    if not STREAM:
        r = client.chat.completions.create(**kw)
        return r.choices[0].message.content
    parts = []
    for ch in client.chat.completions.create(stream=True, **kw):
        if ch.choices and ch.choices[0].delta.content:
            parts.append(ch.choices[0].delta.content)
    return "".join(parts)


def _parse_json(text):
    t = text.strip().replace("```json", "").replace("```", "")
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",(\s*[}\]])", r"\1", t))     # 末尾カンマを除去して再試行


def _validate(d, row):
    """応答の妥当性を検証する。問題があれば理由の文字列を返す（正常なら None）。"""
    mode = d.get("mode")
    if mode not in PY.MODES:
        return f"mode が不正: {mode!r}（許可: {PY.MODES}）"
    # spacing は**後続列車が実在する行に限り**許可する
    if mode == "spacing" and "後続列車なし" in str(row.get("backward_info", "")):
        return "mode=spacing なのに後続列車が存在しない"
    # 複数モードが成立している場合、LLMは**成立しているモードの中から**選ばなければならない
    # （知識の変種 K3 は、前後に列車がいるときの遅延回復で normal も選べる。prompt_knowledge_ymulti.allowed_modes_k3）
    act = (PY.allowed_modes(row) if hasattr(PY, "allowed_modes")
           else [m[0] for m in rf.active_modes(row)])
    if mode not in act:
        return f"mode={mode} は成立していない（成立しているのは {act}）"
    # 停車中／走行中とモードの整合
    dwelling = float(row.get("is_dwelling") or 0) >= 0.5
    if dwelling and mode != "hold_at_station":
        return f"駅停車中の行なのに mode={mode}（hold_at_station であるべき）"
    if not dwelling and mode == "hold_at_station":
        return "走行中の行なのに mode=hold_at_station"
    try:
        rw = float(d.get("reward"))
    except (TypeError, ValueError):
        return f"reward が数値でない: {d.get('reward')!r}"
    if not (0.0 <= rw <= 1.0):
        return f"reward が範囲外: {rw}"
    ch = d.get("checks")
    if not isinstance(ch, dict):
        return "checks が辞書でない"
    lack = [k for k in PY.CHECK_KEYS if k not in ch]
    if lack:
        return f"checks のキー不足: {lack}"
    if str(ch.get("immediate_zero_rule", "")).upper().startswith("NG") and rw != 0.0:
        return f"immediate_zero_rule=NG なのに reward={rw}（0.0であるべき）"
    return None


def evaluate_row(row, max_retries=3, dry_run=False):
    """1行を評価して (mode, reward, reason, checks, error, prompt) を返す。"""
    prompt = PY.build_prompt(row_to_features(row))
    if dry_run:
        return None, None, "", "", None, prompt
    last = "不明なエラー"
    for att in range(max_retries):
        try:
            txt = _call_once(prompt)
        except Exception as e:
            last = f"通信エラー: {e}"
            if att < max_retries - 1:
                time.sleep(3 * (att + 1))
            continue
        try:
            d = _parse_json(txt)
        except Exception as e:
            last = f"JSON解析エラー: {e} / 応答冒頭: {txt[:120]!r}"
            if att < max_retries - 1:
                time.sleep(2.0)
            continue
        bad = _validate(d, row)
        if bad:
            last = f"検証エラー: {bad}"
            if att < max_retries - 1:
                time.sleep(2.0)
            continue
        ch = dict(d["checks"])
        dj = str(d.get("dispatch_judgment", "") or "").strip()
        if dj:
            ch["dispatch_judgment"] = dj          # 【2026-11-15 v23】書き出しで llm_dispatch 列に取り出す
        return (d["mode"], float(d["reward"]), d.get("reason", ""),
                json.dumps(ch, ensure_ascii=False), None, prompt)
    return None, None, f"評価失敗: {last}", "", last, prompt


# =========================================================================
# 3. CSV処理
# =========================================================================
def load_rows(in_dir):
    out = []
    for path in sorted(glob.glob(os.path.join(in_dir, "*.csv"))):
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                r["_src"] = os.path.basename(path)
                out.append(r)
    return out


def row_key(r):
    return (r["_src"], r.get("run_id", ""), r.get("time", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default=IN_DIR)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=4, help="並列数（APIはI/O待ちなので効く）")
    ap.add_argument("--limit", type=int, default=None, help="先頭N行だけ処理（試験用）")
    ap.add_argument("--sample", type=int, default=None,
                    help="全体からN行を等間隔で抽出（試験用。先頭N行だと偏るため）")
    ap.add_argument("--resume", action="store_true", help="既存の出力に無い行だけ処理する")
    ap.add_argument("--skip-done-in", nargs="*", default=None, metavar="DIR",
                    help="これらの出力先で評価済みの行も飛ばす（プロンプトの世代ごとに出力先を分けて続きを評価するとき）")
    ap.add_argument("--overwrite", action="store_true",
                    help="既存の出力を破棄して最初からやり直す（安全装置の解除）")
    ap.add_argument("--dry-run", action="store_true", help="APIを呼ばずプロンプトだけ検証する")
    ap.add_argument("--progress-every", type=int, default=10, metavar="N",
                    help="進捗行を何件ごとに出すか（既定10。1件あたり約60秒なので10件で約7分間隔）")
    ap.add_argument("--no-stream", action="store_true",
                    help="一括受信に戻す（従来動作）。既定はストリーミング受信（504 Gateway Time-out 対策）")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None,
                    help="gpt-oss の推論の強さ（既定はサーバの既定＝medium）。low は出力が約半分だが品質の確認が必要")
    ap.add_argument("--verbose", action="store_true",
                    help="1行ごとに評価結果（mode / reward / 理由の冒頭）を出力する。"
                         "ターミナルで流れを見ながら回したいときに使う")
    ap.add_argument("--prompt-variant", choices=["K0", "K1", "K2", "K3"], default="K0",
                    help="運転の知識を与えたプロンプトの変種（prompt_knowledge_ymulti.py）。既定 K0＝prompt_ymulti.py そのもの。"
                         "K1〜K3 は --out-dir の指定が必須で、学習データの取り込み元には書けない")
    a = ap.parse_args()
    global STREAM, REASONING_EFFORT, PY
    STREAM = not a.no_stream
    REASONING_EFFORT = a.reasoning_effort
    if a.prompt_variant != "K0":
        # 【2026-10-16】知識の変種のラベルは実験用で、学習データに混ぜない（プロンプトの世代の混在は過去に実害を出している）
        import prompt_knowledge_ymulti as PK
        import refresh_train_data_ymulti as RT
        sources = ({os.path.normpath(d) for d, _ in RT.SOURCES}
                   | {os.path.normpath(os.path.join(RT.ARCHIVE_DIR, d)) for d, _ in RT.SOURCES})
        if a.out_dir == OUT_DIR or os.path.normpath(a.out_dir) in sources:
            print(f"[中止] --prompt-variant {a.prompt_variant} のラベルは学習データに混ぜないため、"
                  f"既定の出力先・学習データの取り込み元（refresh_train_data_ymulti.SOURCES）には書けません。\n"
                  f"  例: --out-dir 評価済ログ_Yamagata_knowledge_{a.prompt_variant}")
            return
        PY = PK.get(a.prompt_variant)
    print(f"通信: {'ストリーミング受信' if STREAM else '一括受信（従来）'}"
          f" / 推論の強さ: {REASONING_EFFORT or 'サーバの既定'}"
          f" / プロンプトの世代: {PY.PROMPT_VERSION}")

    rows = load_rows(a.in_dir)
    if not rows:
        print(f"'{a.in_dir}' にCSVがありません。"
              f"先に python generate_eval_csv_ymulti.py を実行してください。")
        return
    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, OUT_NAME)
    fail_path = os.path.join(a.out_dir, FAIL_NAME)
    # 【2026-10-17】列は全ファイルの列を出てきた順に合わせる。以前は最初の行の列だけを使っていたため、
    # ファイルごとに列が違うと（00_健全性チェックの取り違え.csv だけに sg_* の4列がある等）2つ目以降のファイルの行が
    # 書き込みで KeyError になり、並列処理の中で黙って捨てられていた（評価は返っているのに1行も増えない）。
    cols = []
    for r in rows:
        for c in r:
            # 【2026-12-15】入力の source_file 列は使わない（出力の先頭に自分で書くので、入力にもあると見出しに source_file が2つでき、
            # --resume の鍵が後ろの空の列を読んで評価済みの行を見分けられず、同じ行を評価し直した〔東西線7回目の 01〕）
            if c not in ("_src", "source_file") and c not in cols:
                cols.append(c)
    if a.resume and os.path.exists(out_path):
        # 続きから書くときは、既にある出力の見出しの並びに合わせる（並びが違うと列がずれる）。
        # 見出しに無い列（例: 01〜04 の cov_stratum）は書かない
        with open(out_path, encoding="utf-8-sig") as f:
            h = next(csv.reader(f), None)
        if h:
            tail = list(rf.LLM_OUTPUT_COLS) + ["checks", "llm_mode", "llm_dispatch"]
            cols = [c for c in h[1:] if c not in tail]
    headers = (["source_file"] + [c for c in cols if c not in rf.LLM_OUTPUT_COLS + ["llm_dispatch"]]
               + rf.LLM_OUTPUT_COLS + ["checks", "llm_mode", "llm_dispatch"])

    done = set()
    if a.resume and os.path.exists(out_path):
        # 【2026-12-15】鍵の source_file は先頭の列で読む（見出しに source_file が2つある古い出力でも、先頭がその行の入力ファイル）
        with open(out_path, encoding="utf-8-sig") as f:
            rd = csv.reader(f)
            h = next(rd, None) or []
            i_run = h.index("run_id") if "run_id" in h else None
            i_time = h.index("time") if "time" in h else None
            for row in rd:
                if not row:
                    continue
                done.add((row[0], row[i_run] if i_run is not None and i_run < len(row) else "",
                          row[i_time] if i_time is not None and i_time < len(row) else ""))
        print(f"[resume] 既に評価済み: {len(done)} 行")
    # 別の出力先で評価済みの行も飛ばす（プロンプトの世代ごとに出力先を分けるため・2026-10-06）
    for d in a.skip_done_in or []:
        pth = os.path.join(d, OUT_NAME)
        if not os.path.exists(pth):
            print(f"[skip-done-in] {pth} がありません")
            continue
        n0 = len(done)
        with open(pth, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                done.add((r["source_file"], r.get("run_id", ""), r.get("time", "")))
        print(f"[skip-done-in] {d} で評価済みの {len(done) - n0} 行を飛ばします")
    todo = [r for r in rows if row_key(r) not in done]
    if a.sample and a.sample < len(todo):
        step = len(todo) / a.sample
        todo = [todo[int(i * step)] for i in range(a.sample)]
    elif a.limit:
        todo = todo[:a.limit]

    if a.dry_run:
        print(f"[dry-run] 対象 {len(todo)} 行。APIは呼びません。\n")
        shown = 0
        for r in todo:
            if shown >= 2:
                break
            if shown == 0 and float(r.get("is_dwelling") or 0) < 0.5:
                continue      # 1件目は停車中の行を見せる
            _, _, _, _, _, p = evaluate_row(r, dry_run=True)
            print("=" * 90)
            print(f"{r['_src']} / run_id={r.get('run_id')} / t={r.get('time')}s / "
                  f"{r.get('current_notch')} / {r.get('current_speed')} km/h / "
                  f"停車中={r.get('is_dwelling')}")
            print(f"プロンプト長 {len(p)} 文字")
            print(p[p.index("# 現在の走行状況と運転操作"):][:1600])
            shown += 1
        print("=" * 90)
        ng = 0
        for r in todo:
            try:
                PY.build_prompt(row_to_features(r))
            except Exception as e:
                ng += 1
                if ng <= 5:
                    print(f"  ✗ {row_key(r)}: {e}")
        print(f"プロンプト生成: 成功 {len(todo)-ng} / 失敗 {ng}")
        n_dwell = sum(1 for r in todo if float(r.get("is_dwelling") or 0) >= 0.5)
        print(f"内訳: 走行中 {len(todo)-n_dwell} 行 / 駅停車中 {n_dwell} 行")
        return

    new_out = not (a.resume and os.path.exists(out_path))
    if new_out and os.path.exists(out_path) and not a.overwrite:
        # 【安全装置】--resume なしで起動すると出力ファイルをヘッダだけに初期化する。
        # 既に評価済みの行がある状態でこれをやると、それまでの結果が消える。
        # 39時間かかる処理なので、うっかり実行（別の窓で試しに --limit を回す等）の被害が大きい。
        # 実際に、本番実行中に別プロセスで --limit 3 を走らせて累計を消す事故が起きた。
        with open(out_path, encoding="utf-8-sig") as f:
            existing = max(0, sum(1 for _ in f) - 1)
        if existing > 0:
            print(f"[中止] '{out_path}' に既に {existing} 行の評価結果があります。\n"
                  f"  このまま起動するとヘッダだけに初期化され、その {existing} 行が失われます。\n"
                  f"  続きから処理する場合:  --resume を付けてください\n"
                  f"  最初からやり直す場合:  --overwrite を付けるか、出力ファイルを手で消してください")
            return
    if new_out:
        for p in (out_path, fail_path):
            with open(p, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(headers)

    print(f"対象 {len(todo)} 行 / 並列 {a.workers} / モデル {MODEL}")
    t0 = time.time()
    stat = {"ok": 0, "ng": 0, "mode_mismatch": 0, "internal": 0}
    modes = {}

    def work(r):
        if _stop.is_set():
            return None                      # Ctrl+C 後は新しいリクエストを出さない
        mode, rw, reason, checks, err, _ = evaluate_row(r)
        # 【重要】モードは状態量から決まる決定的な関数なので、**Python の判定を正とする**。
        # LLMの mode をそのまま採用すると、
        #   学習時の one-hot（LLMラベル） ≠ 実行時の one-hot（decide_mode）
        # となり、報酬NNが別のモード分布で問い合わせられることになる。
        # 実測でもLLMのモード判定は走行フェーズやノッチ種別に引きずられ、
        # 同じ数値条件（制限70・required70・現示70）で delay_recovery と normal に割れた（一致率81%）。
        # なお **LLMが選んだ優先は捨てずに `llm_mode` 列に残す**。
        # モードが重複する局面でLLMが既定の優先を覆したかを後から解析できるようにする
        # （one-hot はあくまで decide_mode 側を使う）。
        llm_mode = mode or ""
        if not err:
            decided = rf.decide_mode(r)
            if mode != decided:
                stat["mode_mismatch"] += 1
            mode = decided
        base = [r["_src"]] + [r.get(c, "") for c in cols if c not in rf.LLM_OUTPUT_COLS + ["llm_dispatch"]]   # そのファイルに無い列は空欄
        # 【2026-11-15 v23】プロンプトに示した「指令の内容に対する判断」（LLM が指令の本文ごとに判断した控え）を残す（当該駅が次の駅で停車中の行だけ）
        llm_dispatch = ""
        try:
            fr = row_to_features(r)
            if PY.dispatch_judgment_required(fr):
                llm_dispatch = PY._dispatch_judgment_of(fr)
        except Exception:
            llm_dispatch = ""
        out_row = base + [mode or "", "" if rw is None else rw, reason, checks, llm_mode, llm_dispatch]
        with _write_lock:
            path = fail_path if err else out_path
            with open(path, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(out_row)
            if err:
                stat["ng"] += 1
            else:
                stat["ok"] += 1
                modes[mode] = modes.get(mode, 0) + 1
            n = stat["ok"] + stat["ng"]
            if a.verbose:
                if err:
                    print(f"  [{n:>5}/{len(todo)}] ✗ {err[:70]}", flush=True)
                else:
                    tag = "停車" if float(r.get("is_dwelling") or 0) >= 0.5 else "走行"
                    print(f"  [{n:>5}/{len(todo)}] {tag} {mode:<15} reward={rw:.1f}  "
                          f"{(reason or '')[:44]}", flush=True)
            if n % max(1, a.progress_every) == 0 or n == len(todo):
                el = time.time() - t0
                rate = n / el if el > 0 else 0
                eta = (len(todo) - n) / rate if rate > 0 else 0
                done_all = len(done) + n
                print(f"  ── {n}/{len(todo)} 件（累計 {done_all}/{len(rows)}）"
                      f" 成功{stat['ok']} 失敗{stat['ng']}"
                      f" / {rate*3600:.0f} 行/時 / 残り約 {eta/3600:.1f} 時間"
                      f" / 経過 {el/3600:.1f} 時間", flush=True)
        return err

    interrupted = False
    ex = ThreadPoolExecutor(max_workers=a.workers)
    futures = [ex.submit(work, r) for r in todo]
    try:
        for fut in as_completed(futures):
            # 【2026-10-17】work の中の例外を表示する。以前は読み捨てていたため、書き込みの失敗が黙って起き続けた。
            # 書き込めなかった行は出力にも失敗行にも入らないので、--resume で評価し直される
            if fut.cancelled() or fut.exception() is None:
                continue
            e = fut.exception()
            with _write_lock:
                stat["internal"] += 1
                k = stat["internal"]
            if k <= 3:
                print(f"  [内部エラー] 評価の結果を書き込めませんでした（{type(e).__name__}: {e}）。"
                      f"この行は --resume で評価し直されます", flush=True)
                if k == 1:
                    traceback.print_exception(e)
            elif k == 4:
                print("  [内部エラー] 以降は件数だけを最後に表示します", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        _stop.set()
        for f in futures:
            f.cancel()
        print(f"\n[中断] 新しいリクエストの送信を止めました。"
              f"実行中の最大 {a.workers} 件の応答だけ待ちます（1〜2分）。"
              f"書き込み済みの行は失われません。", flush=True)
    finally:
        ex.shutdown(wait=True)

    head = "中断" if interrupted else "完了"
    print(f"\n{head}: 成功 {stat['ok']} / 失敗 {stat['ng']} / 所要 {(time.time()-t0)/60:.1f} 分")
    if modes:
        print("  モード分布: " + " / ".join(f"{k}={v}" for k, v in sorted(modes.items())))
    if stat["ok"]:
        print(f"  LLMのmodeがPython判定と食い違った行: {stat['mode_mismatch']} / {stat['ok']} "
              f"（{stat['mode_mismatch']/stat['ok']*100:.1f}%。CSVにはPython判定を書いてある）")
    print(f"  出力: {out_path}")
    if stat["ng"]:
        print(f"  失敗行: {fail_path}（原因を確認して --resume で再実行できます）")
    if stat["internal"]:
        print(f"  書き込めなかった行: {stat['internal']}（上の内部エラーを確認してください。--resume で評価し直されます）")
    with open(out_path, encoding="utf-8-sig") as f:
        total_done = max(0, sum(1 for _ in f) - 1)
    print(f"  評価済み合計: {total_done} / {len(rows)} 行"
          f"（残り {len(rows) - total_done} 行）")
    if interrupted or total_done < len(rows):
        print(f"\n  続きから再開するには:\n"
              f"    uv run python evaluate_csv_with_llm_ymulti.py --in-dir {a.in_dir} --out-dir {a.out_dir} --resume "
              f"--workers {a.workers}" + (" --verbose" if a.verbose else "")
              + (f" --prompt-variant {a.prompt_variant}" if a.prompt_variant != "K0" else ""))
    # 【2026-10-17】以前は「出力CSVを学習データ置き場に手で置く」と案内していた（手で置くと二重に入る。2026-10-16 に1,769行が重複した）
    if a.prompt_variant != "K0":
        print(f"\n次の手順: 知識の変種（{a.prompt_variant}）のラベルは学習データに入れない。"
              f"比べるには uv run python compare_knowledge_variants_ymulti.py")
    else:
        import refresh_train_data_ymulti as RT
        reg = os.path.normpath(a.out_dir) in ({os.path.normpath(d) for d, _ in RT.SOURCES}
                                             | {os.path.normpath(os.path.join(RT.ARCHIVE_DIR, d)) for d, _ in RT.SOURCES})
        print(f"\n次の手順: uv run python refresh_train_data_ymulti.py で学習データ置き場を作り直してから、"
              f"uv run python train_reward_network_ymulti.py を実行してください（出力を手でコピーしない）。")
        if not reg:
            print(f"  ※ 出力先 {a.out_dir} は refresh_train_data_ymulti.SOURCES に登録されていません。"
                  f"学習データに入れるなら、プロンプトの世代と一緒に登録してください。")


if __name__ == "__main__":
    main()
