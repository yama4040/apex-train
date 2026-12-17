# -*- coding: utf-8 -*-
"""
今の LLM 評価が終わるのを待ち、問題が無ければ次の評価を始める（2026-10-18・利用者の依頼）。

手順
  1. --after-pid のプロセス（今の評価ランナー）が終わるのを待つ
  2. 今の評価で、出力に無い行（失敗した行・書き込めなかった行）を --resume で1回だけ評価し直す
  3. 今の評価に問題が無いかを確かめる（すべて満たせば次へ進む）
       ・評価済みの行が入力の行数の --min-done（既定 0.98）以上
       ・この手順で起動したときのログに「内部エラー」が無い
       ・出力のどの行も見出しと同じ列数
  4. 次の評価の入力で --dry-run（API を呼ばずに全行のプロンプトを作れるか）。失敗が1行でもあれば止める
  5. 次の評価を --resume で始め、終わったら出力に無い行を1回だけ評価し直す
問題があれば次へ進まず、理由をログに書いて終わる。次の出力先に STOP というファイルを置くと、次の評価を始める前に止まる。

ログ: <次の出力先>/chain.log（この手順の判断）と、<出力先>/run.log（評価ランナーの出力。起動ごとに ===== の行で区切る）。
端末から切り離して動かす（この会話・VSCode を閉じても止まらないように）。

使い方:
    nohup setsid uv run python -u chain_eval_ymulti.py --after-pid 13555 \\
        --prev-in 評価用csv_Yamagata_coverage2 --prev-out 評価済ログ_Yamagata_v7_coverage2 \\
        --next-in 評価用csv_Yamagata_v7_trains --next-out 評価済ログ_Yamagata_v7_trains \\
        > /dev/null 2>&1 < /dev/null &
    uv run python chain_eval_ymulti.py --check-only --prev-in ... --prev-out ...   # 3. の確かめだけ（何も起動しない）
"""
import os
import re
import sys
import csv
import glob
import time
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = "evaluate_csv_with_llm_ymulti.py"
OUT_NAME = "llm_evaluated_dataset_ymulti.csv"
LOG = None


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                   # 終わったのに回収されていない（zombie）は終わったとみなす
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


def runners_on(out_dir):
    """その出力先に書いている評価ランナーのプロセス番号（このスクリプト自身の子も含む）。"""
    pids, want = [], os.path.normpath(out_dir)
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            args = open(p, "rb").read().decode("utf-8", "ignore").split("\0")
        except OSError:
            continue
        if not any(a.endswith(RUNNER) for a in args) or "--out-dir" not in args:
            continue
        i = args.index("--out-dir")
        if i + 1 < len(args) and os.path.normpath(args[i + 1]) == want:
            pids.append(int(p.split("/")[2]))
    return pids


def input_keys(in_dir):
    keys = set()
    for p in sorted(glob.glob(os.path.join(in_dir, "*.csv"))):
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                keys.add((os.path.basename(p), r.get("run_id", ""), r.get("time", "")))
    return keys


def output_check(out_dir):
    """(評価済みの行のキー, 見出しと列数が違う行の数)。"""
    path = os.path.join(out_dir, OUT_NAME)
    if not os.path.exists(path):
        return set(), 0
    keys, bad = set(), 0
    with open(path, encoding="utf-8-sig") as f:
        rd = csv.reader(f)
        hdr = next(rd, [])
        ix = {c: i for i, c in enumerate(hdr)}
        for row in rd:
            if len(row) != len(hdr):
                bad += 1
                continue
            keys.add((row[ix["source_file"]], row[ix.get("run_id", 0)], row[ix.get("time", 0)]))
    return keys, bad


def run_eval(in_dir, out_dir, workers, purpose, extra=()):
    """評価ランナーを動かして終わるまで待つ。ログは <out_dir>/run.log に足す。(終了コード, この起動のログ) を返す。"""
    os.makedirs(out_dir, exist_ok=True)
    rl = os.path.join(out_dir, "run.log")
    marker = f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} {purpose}（chain_eval_ymulti が起動）"
    with open(rl, "a", encoding="utf-8") as f:
        f.write(marker + "\n")
    cmd = [sys.executable, "-u", RUNNER, "--in-dir", in_dir, "--out-dir", out_dir,
           "--workers", str(workers), "--resume", "--verbose", *extra]
    log(f"  起動: {' '.join(cmd[1:])}（ログ {rl}）")
    with open(rl, "a", encoding="utf-8") as f:
        code = subprocess.call(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    text = open(rl, encoding="utf-8", errors="ignore").read()
    return code, text[text.rfind(marker):]


def check_prev(in_dir, out_dir, min_done, logs):
    """今の評価に問題が無いか。(問題なし?, 理由の一覧)"""
    want = input_keys(in_dir)
    done, bad = output_check(out_dir)
    n_done = len(want & done)
    reasons = []
    log(f"  評価済み {n_done:,} / {len(want):,} 行（{n_done / max(1, len(want)):.1%}）/ 列数が見出しと違う行 {bad}")
    if n_done < min_done * len(want):
        reasons.append(f"評価済みの行が {min_done:.0%} に届かない（{n_done}/{len(want)}）")
    if bad:
        reasons.append(f"出力に列数が見出しと違う行が {bad} 行ある")
    for name, text in logs:
        if "内部エラー" in text:
            reasons.append(f"{name} のログに内部エラーがある")
        if "Traceback" in text and "内部エラー" not in text:
            reasons.append(f"{name} のログに例外（Traceback）がある")
    return not reasons, reasons


def main():
    global LOG
    ap = argparse.ArgumentParser(description="今の LLM 評価が終わるのを待ち、問題が無ければ次の評価を始める")
    ap.add_argument("--after-pid", type=int, default=None, help="このプロセスが終わるまで待つ（今の評価ランナー）")
    ap.add_argument("--prev-in", required=True)
    ap.add_argument("--prev-out", required=True)
    ap.add_argument("--next-in", default=None)
    ap.add_argument("--next-out", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-done", type=float, default=0.98, help="今の評価で評価済みとみなす割合の下限（既定0.98）")
    ap.add_argument("--poll", type=int, default=60, help="待つときの確認の間隔[秒]")
    ap.add_argument("--check-only", action="store_true", help="今の評価の確かめだけ（何も起動しない）")
    a = ap.parse_args()
    os.chdir(HERE)
    if not a.check_only:
        if not (a.next_in and a.next_out):
            ap.error("--next-in と --next-out が必要です（確かめだけなら --check-only）")
        os.makedirs(a.next_out, exist_ok=True)
        LOG = os.path.join(a.next_out, "chain.log")
    log(f"開始（PID {os.getpid()}）: 今の評価 {a.prev_out} → 次の評価 {a.next_out or '（確かめだけ）'}")

    # 1. 今の評価が終わるのを待つ
    if a.after_pid:
        t0 = time.time()
        while pid_alive(a.after_pid):
            time.sleep(a.poll)
        log(f"1. 今の評価ランナー（PID {a.after_pid}）が終わった（待ち {(time.time() - t0) / 3600:.1f} 時間）")
    others = runners_on(a.prev_out)
    if others:
        log(f"[止める] 今の評価の出力先にまだ評価ランナーが書いている（PID {others}）。二重に評価しないよう、ここで終わる")
        return 1
    if a.check_only:
        rl = os.path.join(a.prev_out, "run.log")
        ok, reasons = check_prev(a.prev_in, a.prev_out, a.min_done,
                                 [("今の評価", open(rl, encoding="utf-8", errors="ignore").read())] if os.path.exists(rl) else [])
        log("問題なし" if ok else "問題あり: " + " / ".join(reasons))
        return 0 if ok else 1

    # 2. 出力に無い行を1回だけ評価し直す
    want, (done, _) = input_keys(a.prev_in), output_check(a.prev_out)
    rl = os.path.join(a.prev_out, "run.log")       # 今の評価のログ全体も確かめる（内部エラーの表示は 10/17 の修正から）
    logs = [("今の評価", open(rl, encoding="utf-8", errors="ignore").read())] if os.path.exists(rl) else []
    if want - done:
        log(f"2. 出力に無い行 {len(want - done)} 行を評価し直す")
        code, _text = run_eval(a.prev_in, a.prev_out, a.workers, "出力に無い行の評価し直し")
        logs = [("今の評価", open(rl, encoding="utf-8", errors="ignore").read())]     # 評価し直しの分も含めて読み直す
        log(f"  終了コード {code}")
    else:
        log("2. 出力に無い行はない")

    # 3. 今の評価を確かめる
    log("3. 今の評価を確かめる")
    ok, reasons = check_prev(a.prev_in, a.prev_out, a.min_done, logs)
    if not ok:
        log("[止める] 問題あり: " + " / ".join(reasons) + "。次の評価は始めない")
        return 1
    log("  問題なし")

    # 4. 次の評価の入力で、全行のプロンプトを作れるか
    log(f"4. 次の評価の入力 {a.next_in} で --dry-run")
    r = subprocess.run([sys.executable, "-u", RUNNER, "--in-dir", a.next_in, "--out-dir", a.next_out, "--resume", "--dry-run"],
                       cwd=HERE, capture_output=True, text=True)
    m = re.search(r"プロンプト生成: 成功 (\d+) / 失敗 (\d+)", r.stdout)
    if r.returncode != 0 or not m or int(m.group(2)) > 0:
        log("[止める] --dry-run で失敗: " + (m.group(0) if m else (r.stdout + r.stderr)[-600:].replace("\n", " ")))
        return 1
    log(f"  {m.group(0)}")
    if os.path.exists(os.path.join(a.next_out, "STOP")):
        log(f"[止める] {a.next_out}/STOP があるので、次の評価は始めない")
        return 1
    others = runners_on(a.next_out)
    if others:
        log(f"[止める] 次の評価の出力先にすでに評価ランナーが書いている（PID {others}）")
        return 1

    # 5. 次の評価を始め、終わったら出力に無い行を1回だけ評価し直す
    log("5. 次の評価を始める")
    code, text = run_eval(a.next_in, a.next_out, a.workers, "次の評価")
    log(f"  終了コード {code}" + ("（内部エラーあり。run.log を確認）" if "内部エラー" in text else ""))
    want, (done, _) = input_keys(a.next_in), output_check(a.next_out)
    if want - done and code == 0:
        log(f"  出力に無い行 {len(want - done)} 行を評価し直す")
        code, text = run_eval(a.next_in, a.next_out, a.workers, "出力に無い行の評価し直し")
        log(f"  終了コード {code}")
    want, (done, bad) = input_keys(a.next_in), output_check(a.next_out)
    log(f"終わり: 次の評価は {len(want & done):,} / {len(want):,} 行（列数が見出しと違う行 {bad}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
