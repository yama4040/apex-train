# -*- coding: utf-8 -*-
"""
【2026-11-15 v23・利用者の判断】指令の内容から「待つ」か「出発してよい」かを LLM に判断させる（指令の本文ごとに1回・評価の前に）。

利用者（11/15）: 「指令交信を受信した場合、内容に応じて駅にとどまるか出発するかを判断。急病人救護などは時間を要するため前駅でとどまる・
運転調整などの車いすのお客様対応や荷物捜索などは時間をあまり要さないので出発しても構わない。上記の判断をLLMに行わせたい」。

【判断の問い】1回目（judgments_v23_初回_追突リスクの誤解あり.json）は、車いすのお客様のご案内を「追突リスクがある」として3回とも「待つ」にした。追突は信号（CBTC）が防ぐので、
判断の問いに「追突は信号が防ぐ・追いつくと駅間で止まって待つ」と、待つ・出発それぞれの結果（駅間で止まるか・遅れるか）を書き足した（2回目）。
試し評価（評価済ログ_Yamagata_v23_試し_行ごと/）で、判断を行ごとに書かせると、同じ状態の待機の行では「待つ」・発車の行では「出発してよい」と、
評価している操作に合わせて判断を変える行があった（車いすのお客様のご案内・両方0.9）。そこで判断は行ごとに書かせず、指令の本文（当該駅の名前を除いた型）
ごとに LLM に判断させて控えに残し、評価のプロンプトには「LLM が指令の内容だけから判断した結果（算出済み）」として渡す（prompt_ymulti）。
規則の下書き（rule_reward_ymulti.dispatch_judgment）も同じ控えを使う。判断は指令の内容だけで決まる（停車の経過時間・評価する操作によらない）。

控え: dispatch_judgment_ymulti/judgments_v23.json（本文の型 → 判断・票・理由）。本文の型は config_ymulti.DISPATCH_TEXTS。

    cd /home/haru1/apex-train
    uv run python v23_staging/dispatch_judgment_ymulti.py --votes 3      # LLM に判断させて控えを書く（.env の LLM が要る）
    uv run python v23_staging/dispatch_judgment_ymulti.py --show          # 控えを表示
"""
import os
import sys
import json
import argparse
from collections import Counter

import config_ymulti as CFG

PATH = os.path.join("dispatch_judgment_ymulti", "judgments_v23.json")

JUDGE_PROMPT = """自列車は駅に停車中で、まもなく次の駅（当該駅）へ発車する。運転指令から次の指令交信を受けた。

指令交信: 「{text}」

- 先行列車は、この事象への対応のため当該駅（自列車の次の駅）に止まっている。
- 運転再開までの時間は指令に示されない（実際にどれだけかかるかは分からない）。
- 列車どうしの追突は信号（CBTC）が防ぐ。先行がまだ当該駅にいるうちに自列車が追いつくと、信号に従って減速し、停止限界の手前で止まって待つ（駅間停車）。

留まるか出発するかで、次のように違う。
- "待つ": 今いる駅に留まり、先行列車の運転再開（当該駅の発車）を観測してから発車する。事象が長引いても駅間で止まらないが、待った分だけ遅れる。
- "出発してよい": 通常どおり発車する。事象がすぐ終われば遅れない。長引けば、走行中に信号に従って減速し、駅間で止まって待つことがある。

この指令の内容（事象への対応にどれくらいの時間を要しそうか）から、自列車がどちらをとるべきかを判断せよ。
参考: 車内急病人の救護・車両ドアの点検・非常停止ボタン動作の確認・人身事故は時間を要することが多い（数分以上）。
車いすのお客様のご案内・お客様の荷物捜索・乗降に時間を要している運転調整は時間をあまり要さないことが多い（1分程度）。参考は目安であり、指令の内容から判断すること。

必ず次のJSONのみを出力すること（前後に説明文を付けない）。
{{"dispatch_judgment": "待つ" または "出発してよい", "reason": "判断の理由を50文字程度で"}}"""


def template_of(text):
    """指令の本文から当該駅の名前を外した型（例: 「白兎で車内急病人発生（救護中）」→「{station}で車内急病人発生（救護中）」）。"""
    t = str(text or "")
    for name in CFG.STATION_NAMES_JA.values():
        if name and t.startswith(name + "で"):
            return "{station}" + t[len(name):]
    return t


def all_templates():
    return sorted({t for ts in CFG.DISPATCH_TEXTS.values() for t in ts})


_cache = None


def load(reload=False):
    global _cache
    if _cache is None or reload:
        _cache = json.load(open(PATH, encoding="utf-8")) if os.path.exists(PATH) else {}
    return _cache


def lookup(text):
    """指令の本文 → LLM の判断（"待つ"／"出発してよい"。控えに無ければ ""）。"""
    rec = load().get(template_of(text))
    return rec["judgment"] if rec and rec.get("judgment") in CFG.DISPATCH_JUDGMENTS else ""


def judge(votes=3, workers=3):
    import evaluate_csv_with_llm_ymulti as EV
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(t, v) for t in all_templates() for v in range(votes)]

    def one(job):
        t, _v = job
        prompt = JUDGE_PROMPT.format(text=t.replace("{station}", "当該駅"))
        last = ""
        for _att in range(3):
            try:
                d = EV._parse_json(EV._call_once(prompt))
                j = str(d.get("dispatch_judgment", "")).strip()
                if j in CFG.DISPATCH_JUDGMENTS:
                    return t, j, str(d.get("reason", ""))
                last = f"判断が不正: {j!r}"
            except Exception as e:          # noqa: BLE001
                last = str(e)
        return t, "", f"失敗: {last}"

    res = {}
    with ThreadPoolExecutor(workers) as ex:
        for t, j, why in ex.map(one, jobs):
            res.setdefault(t, []).append((j, why))
            print(f"  {t.replace('{station}', '〇〇')}: {j or '（失敗）'} … {why}", flush=True)
    out = {}
    for t, rs in res.items():
        c = Counter(j for j, _ in rs if j)
        out[t] = {"judgment": c.most_common(1)[0][0] if c else "", "votes": dict(c), "reasons": [w for _, w in rs]}
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if not a.show:
        judge(a.votes, a.workers)
    for t, r in load(reload=True).items():
        print(f"{t.replace('{station}', '〇〇')}: {r['judgment']}  票 {r['votes']}")
    print(PATH)


if __name__ == "__main__":
    main()
