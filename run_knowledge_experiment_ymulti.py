# -*- coding: utf-8 -*-
"""
知識を与えたプロンプトの変種 K0〜K3 の試験を回す（2026-10-16）。

`generate_eval_csv_knowledge_ymulti.py` が作った同じ状態（既定100状態・286行）を、K0〜K3 の4変種で評価する。
評価ランナー（evaluate_csv_with_llm_ymulti.py）を変種ごとに1つずつ**同時に**起動する。研究室のサーバは要求を
1件ずつ処理するので、4本は交互に進み、サーバの混み具合の時間変化が変種の間で偏らない。途中で止めても
`--resume` で続きから回せる（変種ごとに出力先が分かれている）。全部終わったら比べる（compare_knowledge_variants_ymulti.py）。

出力先: 評価済ログ_Yamagata_knowledge_<K0〜K3>/（評価ランナーのログは各出力先の run.log）。学習データには入れない。

使い方:
    uv run python run_knowledge_experiment_ymulti.py                    # 4変種を同時に1並列ずつ
    uv run python run_knowledge_experiment_ymulti.py --after-pid 12345   # その評価が終わってから始める
    uv run python run_knowledge_experiment_ymulti.py --variants K0 K3    # 変種を選ぶ
    uv run python run_knowledge_experiment_ymulti.py --dry-run           # APIを呼ばずにプロンプトだけ確かめる
止めるときは Ctrl+C（各評価ランナーは送信中の応答を書き込んでから止まる）。
"""
import os
import sys
import csv
import glob
import time
import argparse
import subprocess

IN_DIR = "評価用csv_Yamagata_knowledge"
OUT_PREFIX = "評価済ログ_Yamagata_knowledge_"
OUT_NAME = "llm_evaluated_dataset_ymulti.csv"
FAIL_NAME = "llm_evaluation_failed_rows.csv"


def count_rows(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8-sig") as f:
        return max(0, sum(1 for _ in csv.reader(f)) - 1)


def total_rows(in_dir):
    return sum(count_rows(p) for p in glob.glob(os.path.join(in_dir, "*.csv")))


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser(description="知識を与えたプロンプトの変種 K0〜K3 の試験を回す")
    ap.add_argument("--variants", nargs="+", default=["K0", "K1", "K2", "K3"], choices=["K0", "K1", "K2", "K3"])
    ap.add_argument("--in-dir", default=IN_DIR)
    ap.add_argument("--out-prefix", default=OUT_PREFIX)
    ap.add_argument("--workers", type=int, default=1, help="変種ごとの並列数（既定1。4変種なら同時に4件）")
    ap.add_argument("--after-pid", type=int, default=None, help="このプロセスが終わるまで待ってから始める")
    ap.add_argument("--dry-run", action="store_true", help="APIを呼ばずにプロンプトだけ確かめる")
    ap.add_argument("--interval", type=int, default=300, help="進み具合を表示する間隔[秒]（既定300）")
    ap.add_argument("--no-compare", action="store_true", help="終わったあとに比べない")
    a = ap.parse_args()

    n_total = total_rows(a.in_dir)
    if n_total == 0:
        print(f"'{a.in_dir}' に評価する行がありません。先に uv run python generate_eval_csv_knowledge_ymulti.py を実行してください。")
        return 1
    if a.after_pid:
        print(f"PID {a.after_pid} が終わるのを待っています…（Ctrl+C でやめる）", flush=True)
        while pid_alive(a.after_pid):
            time.sleep(30)
        print("終わりました。始めます。", flush=True)

    procs = {}
    for k in a.variants:
        out = f"{a.out_prefix}{k}"
        os.makedirs(out, exist_ok=True)
        cmd = [sys.executable, "evaluate_csv_with_llm_ymulti.py", "--prompt-variant", k, "--in-dir", a.in_dir,
               "--out-dir", out, "--workers", str(a.workers), "--resume", "--progress-every", "10"]
        if a.dry_run:
            cmd.append("--dry-run")
        log = open(os.path.join(out, "run.log"), "a", encoding="utf-8")
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        log.flush()
        procs[k] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, out)
        print(f"  {k}: 起動（PID {procs[k][0].pid}・ログ {os.path.join(out, 'run.log')}）", flush=True)

    t0 = time.time()
    done0 = {k: count_rows(os.path.join(out, OUT_NAME)) for k, (_, _, out) in procs.items()}
    try:
        while any(p.poll() is None for p, _, _ in procs.values()):
            for _ in range(a.interval):
                if all(p.poll() is not None for p, _, _ in procs.values()):
                    break
                time.sleep(1)
            el = time.time() - t0
            parts = []
            new_total = 0
            for k, (p, _, out) in procs.items():
                n = count_rows(os.path.join(out, OUT_NAME))
                ng = count_rows(os.path.join(out, FAIL_NAME))
                new_total += n - done0[k]
                parts.append(f"{k} {n}/{n_total}" + (f"（失敗{ng}）" if ng else "") + ("" if p.poll() is None else " 終了"))
            rate = new_total / el * 3600 if el > 0 else 0.0
            left = sum(n_total - count_rows(os.path.join(out, OUT_NAME)) for _, _, out in procs.values())
            eta = left / rate if rate > 0 else float("nan")
            print(f"  [{time.strftime('%H:%M')}] " + " / ".join(parts)
                  + f" / {rate:.0f} 行/時 / 残り約 {eta:.1f} 時間", flush=True)
    except KeyboardInterrupt:
        # 端末の Ctrl+C は子の評価ランナーにも届く（各ランナーは送信中の応答を書き込んでから止まる）
        print("\n[中断] 各評価ランナーが送信中の応答を書き込むのを待っています…", flush=True)
        for p, _, _ in procs.values():
            p.wait()
    for p, log, _ in procs.values():
        log.close()

    codes = {k: p.returncode for k, (p, _, _) in procs.items()}
    left = {k: n_total - count_rows(os.path.join(out, OUT_NAME)) for k, (_, _, out) in procs.items()}
    print(f"終了コード: {codes} / 未評価の行: {left}")
    if a.dry_run:
        return 0
    if any(left.values()):
        print("  続きから回すには、同じコマンドをもう一度実行してください（--resume で続きから評価します）。")
    if not a.no_compare and all(c == 0 for c in codes.values()):
        print("\n比べます: uv run python compare_knowledge_variants_ymulti.py", flush=True)
        subprocess.run([sys.executable, "compare_knowledge_variants_ymulti.py", "--out-prefix", a.out_prefix,
                        "--variants", *a.variants])
    return 0


if __name__ == "__main__":
    sys.exit(main())
