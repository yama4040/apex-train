# -*- coding: utf-8 -*-
"""
LLM 評価の順番待ち（2026-11-26・利用者の依頼「山形路線について LLM で評価する対象がない場合は、その時間に東西線の評価を行う。
山形路線で追加評価が必要になった場合は、東西線を止めて山形路線の評価を優先する」）。

  ・順番待ちは llm_queue/ に置いたジョブの JSON（1ファイル1ジョブ）。山形（"line": "yamagata"）を先に、東西線（"tozai"）は山形のジョブが
    無いときだけ評価する。同じ線どうしはファイル名の順（先頭に日時を付ける）。
  ・東西線を評価している間に山形のジョブが置かれたら、東西線の評価を止め（SIGINT。評価のスクリプトは新しい問い合わせを止め、実行中の
    最大 workers 件の応答を待って書き込む。書き込み済みの行は失われない）、山形を評価し終えてから東西線を --resume で続ける。
  ・終わりは評価のログの「評価済み合計: X / Y 行（残り Z 行）」で決める（中断でも完了でも終了コードは0のため）。残りが0なら llm_queue/done/ へ。
    残りがあっても進まなかった回が2回続いたら（LLM が答えない行だけが残った）、done/ へ移して残りを記録する。
  ・プロンプトの世代の確かめ: ジョブに "expect_prompt"（例 "t27"）があれば、評価のログの「プロンプトの世代: …」が違うときに止めて failed/ へ移す
    （規則を直した本体で古いジョブを続けると、1つの評価の中で世代が混ざるため）。
  ・llm_queue/stop を置くと、評価中のジョブを止めてこのプログラムも終わる（ジョブは順番待ちに残る）。

ジョブの例（llm_queue/20261126160000_tozai_2回目.json）:
  {"name": "東西線の評価用データ 2回目", "line": "tozai", "route": "tozai",
   "in_dir": "評価用csv_Tozai_ymulti_2回目", "out_dir": "評価済ログ_Tozai_ymulti_2回目", "workers": 3, "expect_prompt": "t27",
   "cwd": "/home/haru1/apex-train", "env": {}, "args": []}
  作業用の写しの評価ランナーで評価するときは "script": "t32_staging/evaluate_csv_with_llm_ymulti.py" を足す（cwd は本体のまま）。

  cd /home/haru1/apex-train
  nohup uv run python llm_eval_queue.py > /dev/null 2>&1 &      # 常駐（ログは llm_queue/queue.log・今の状態は llm_queue/status.json）
  uv run python llm_eval_queue.py --status                       # 順番待ちと今の状態を表示
  touch llm_queue/stop                                           # 止める
"""
import argparse
import datetime
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
QDIR = os.path.join(ROOT, "llm_queue")
LOG = os.path.join(QDIR, "queue.log")
STATUS = os.path.join(QDIR, "status.json")
STOP = os.path.join(QDIR, "stop")
POLL_S = 30
PRIO = {"yamagata": 0, "tozai": 1}
STOP_WAIT_S = 240          # SIGINT のあと応答を待つ最長（並列3の応答 1〜2分）


def log(msg):
    os.makedirs(QDIR, exist_ok=True)
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def pending_jobs():
    jobs = []
    for p in sorted(glob.glob(os.path.join(QDIR, "*.json"))):
        if os.path.basename(p) == "status.json":
            continue
        try:
            j = json.load(open(p, encoding="utf-8"))
        except Exception as e:                       # 書きかけ
            log(f"[読めない] {os.path.basename(p)}: {e}")
            continue
        j["_path"] = p
        jobs.append(j)
    return sorted(jobs, key=lambda j: (PRIO.get(j.get("line", "tozai"), 9), os.path.basename(j["_path"])))


def job_log_path(job):
    return os.path.join(job.get("cwd", ROOT), job["out_dir"], "run.log")


def start(job):
    cwd = job.get("cwd", ROOT)
    os.makedirs(os.path.join(cwd, job["out_dir"]), exist_ok=True)
    env = dict(os.environ)
    env.update({"YMULTI_ROUTE": job["route"], "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"})
    env.update({k: str(v) for k, v in (job.get("env") or {}).items()})
    # 仮想環境の python を直接起動する（uv run を挟むと SIGINT で uv が先に終わり、応答を待って書き込む python が残る）
    py = os.path.join(ROOT, ".venv", "bin", "python")
    head = [py] if os.path.exists(py) else ["uv", "run", "python"]
    # "script" を書けば作業用の写しの評価ランナーも動かせる（例 "t32_staging/evaluate_csv_with_llm_ymulti.py"。既定は本体の評価ランナー・2026-12-15）
    script = job.get("script", "evaluate_csv_with_llm_ymulti.py")
    cmd = head + ["-u", script, "--in-dir", job["in_dir"], "--out-dir", job["out_dir"],
           "--workers", str(job.get("workers", 3)), "--resume", "--verbose"] + list(job.get("args") or [])
    lp = job_log_path(job)
    logf = open(lp, "a", encoding="utf-8")
    logf.write(f"\n===== {datetime.datetime.now().isoformat(timespec='seconds')} 順番待ちから開始（{job['name']}）: {' '.join(cmd)}\n")
    logf.flush()
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    return p, logf, os.path.getsize(lp)


def stop_proc(p, why):
    if p.poll() is not None:
        return
    log(f"  止める（{why}）: SIGINT → 実行中の応答を待つ（最長 {STOP_WAIT_S} 秒）")
    try:
        os.killpg(p.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        p.wait(timeout=STOP_WAIT_S)
        return
    except subprocess.TimeoutExpired:
        pass
    log("  応答が無いので SIGTERM")
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()


def read_new(lp, pos):
    try:
        with open(lp, encoding="utf-8", errors="ignore") as f:
            f.seek(pos)
            return f.read()
    except FileNotFoundError:
        return ""


def remaining_of(text):
    m = re.findall(r"評価済み合計:\s*(\d+)\s*/\s*(\d+)\s*行（残り\s*(\d+)\s*行）", text)
    return (int(m[-1][0]), int(m[-1][1]), int(m[-1][2])) if m else None


def prompt_of(text):
    m = re.findall(r"プロンプトの世代:\s*([^\s/（]+)", text)
    return m[-1] if m else None


def move(job, sub, note=None):
    d = os.path.join(QDIR, sub)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, os.path.basename(job["_path"]))
    j = {k: v for k, v in job.items() if not k.startswith("_")}
    if note:
        j["結果"] = note
    json.dump(j, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    os.remove(job["_path"])


def write_status(st):
    json.dump(st, open(STATUS, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def run():
    os.makedirs(QDIR, exist_ok=True)
    log(f"順番待ちを始めた（pid {os.getpid()}）")
    cur = None            # {"job", "proc", "logf", "pos", "started"}
    stalls = {}           # ジョブのファイル名 → 進まなかった回数
    last_done = {}
    while True:
        if os.path.exists(STOP):
            if cur:
                stop_proc(cur["proc"], "llm_queue/stop")
                cur["logf"].close()
            os.remove(STOP)
            log("止めた（llm_queue/stop）")
            write_status({"状態": "止めた", "時刻": datetime.datetime.now().isoformat(timespec="seconds")})
            return 0
        jobs = pending_jobs()
        if cur is not None:
            job, p = cur["job"], cur["proc"]
            text = read_new(job_log_path(job), cur["pos"])
            pv = prompt_of(text)
            exp = job.get("expect_prompt")
            if exp and pv and pv != exp:
                stop_proc(p, f"プロンプトの世代が {pv}（ジョブは {exp}）")
                cur["logf"].close()
                move(job, "failed", f"プロンプトの世代が {pv}（{exp} のはず）なので止めた")
                log(f"[止めた] {job['name']}: プロンプトの世代 {pv} ≠ {exp}")
                cur = None
                continue
            if p.poll() is None:
                # 東西線の評価中に山形のジョブが来たら止めて山形を先に
                if job.get("line") == "tozai" and any(j.get("line") == "yamagata" for j in jobs):
                    stop_proc(p, "山形の評価を先にする")
                    cur["logf"].close()
                    log(f"[中断] {job['name']}（順番待ちに残す。山形のあとで --resume で続ける）")
                    cur = None
                    continue
                write_status({"状態": "評価中", "ジョブ": job["name"], "線": job.get("line"), "pid": p.pid,
                              "開始": cur["started"], "プロンプトの世代": pv or cur.get("pv"),
                              "順番待ち": [j["name"] for j in jobs if j["_path"] != job["_path"]]})
                if pv:
                    cur["pv"] = pv
                time.sleep(POLL_S)
                continue
            # 終わった
            cur["logf"].close()
            rem = remaining_of(text)
            name = os.path.basename(job["_path"])
            if rem is None:
                stalls[name] = stalls.get(name, 0) + 1
                log(f"[終わった・残りが読めない] {job['name']}（終了コード {p.returncode}・{stalls[name]}回目）")
            else:
                done, total, left = rem
                log(f"[終わった] {job['name']}: 評価済み {done}/{total}・残り {left}（終了コード {p.returncode}）")
                if left == 0:
                    move(job, "done", f"完了 {done}/{total}")
                    cur = None
                    continue
                if last_done.get(name) is not None and done <= last_done[name]:
                    stalls[name] = stalls.get(name, 0) + 1
                else:
                    stalls[name] = 0
                last_done[name] = done
            if stalls.get(name, 0) >= 2:
                move(job, "done", f"残り {rem[2] if rem else '?'} 行が評価できないまま終わった（失敗行は評価済ログの失敗行の CSV）")
                log(f"[打ち切り] {job['name']}: 進まない回が続いたので done/ へ")
            cur = None
            time.sleep(5)
            continue
        if not jobs:
            write_status({"状態": "待機（ジョブなし）", "時刻": datetime.datetime.now().isoformat(timespec="seconds")})
            time.sleep(POLL_S)
            continue
        job = jobs[0]
        p, logf, pos = start(job)
        cur = {"job": job, "proc": p, "logf": logf, "pos": pos,
               "started": datetime.datetime.now().isoformat(timespec="seconds")}
        log(f"[開始] {job['name']}（{job.get('line')}・{job['in_dir']} → {job['out_dir']}・並列 {job.get('workers', 3)}・pid {p.pid}）")


def status():
    if os.path.exists(STATUS):
        print(json.dumps(json.load(open(STATUS, encoding="utf-8")), ensure_ascii=False, indent=2))
    print("順番待ち:")
    for j in pending_jobs():
        print(f"  [{j.get('line')}] {os.path.basename(j['_path'])}: {j['name']}（{j['in_dir']} → {j['out_dir']}）")
    for sub in ("done", "failed"):
        ps = sorted(glob.glob(os.path.join(QDIR, sub, "*.json")))
        if ps:
            print(f"{sub}:")
            for p in ps:
                j = json.load(open(p, encoding="utf-8"))
                print(f"  {os.path.basename(p)}: {j.get('name')} … {j.get('結果', '')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LLM 評価の順番待ち（山形が先・空いている時間に東西線）")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        status()
    else:
        sys.exit(run())
