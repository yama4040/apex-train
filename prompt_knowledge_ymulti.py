# -*- coding: utf-8 -*-
"""
LLM評価プロンプトに「運転の知識」（運転士・指令の判断の考え方）を文脈として与える実験用の変種（2026-10-16）。

  K0  今のプロンプト（prompt_ymulti.py・v7）。**本モジュールは K0 を一切変更しない**
  K1  K0 ＋ 運転の知識（数値を使わない文脈）。規則が値を決めているところは規則が優先する
  K2  K1 ＋ 判断の事例（局面ごとに1件。**下書き**・運転士の確認が必要）
  K3  K2 のうち、判断の余地がある局面の数値の規則を外し、知識で置き換える（安全・物理の規則は残す）

K0 → K1 → K2 → K3 と1つずつ変える並びにしてある（K1 と K0 の差＝知識の効果、K2 と K1 の差＝事例の効果、
K3 と K2 の差＝規則を知識に置き換えた効果）。出力の形（mode / checks / reason / reward）と、1行に1つのノッチを
評価するやり方は K0 と同じにしてある（比べる条件を知識だけにするため）。

「時間帯」は入力に無い。先行列車・後続列車が標準の間隔（120秒）で走っている場面（先行だけ・後続だけも含む）を
朝ラッシュ時、前後に列車がいない場面を日中と想定する（利用者の定義・2026-10-16）。K1〜K3 は状況欄にこの読み替えを
「前後の列車」として示す。
2026-10-16 の利用者の回答で知識の中身を確定した（下り勾配の経験則〔下り10‰で目標の速度の約2km/h手前・20‰で3〜5km/h手前・
35‰で5〜10km/h手前で惰行に移る〕を足した）。K3 にも事例を入れる。K3 の採点の目安は暫定（今後決める）。
変更前は prompt_knowledge_ymulti_backup_20261016_before_review_answers.py

K1〜K3 は K0 の本文（prompt_ymulti.SYSTEM_INSTRUCTION・状況欄・出力指示）に差し込み・置き換えをして作る。
置き換える箇所は K0 の文面を目印に探し、見つからない・2か所以上あるときは例外にする
（K0 を直したときに、変種が黙って古い文面のまま残るのを防ぐ）。

使い方:
    uv run python prompt_knowledge_ymulti.py                          # 各変種の長さと差し替えの一覧
    uv run python prompt_knowledge_ymulti.py --dump <出力先> --states <CSV>   # レビュー用に本文・差分・状態ごとの全文を書き出す
    uv run python evaluate_csv_with_llm_ymulti.py --prompt-variant K1 \\
        --in-dir <入力> --out-dir <出力> --dry-run                    # 評価ランナーで使う（出力先の指定は必須）

【注意】K1〜K3 のラベルは学習データに混ぜない（refresh_train_data_ymulti.SOURCES に入れない）。
"""
import os
import types
from functools import lru_cache

import config_ymulti as CFG
import prompt_ymulti as PY
import reward_features_ymulti as RF
import rule_reward_ymulti as RR

VARIANTS = ("K0", "K1", "K2", "K3")
DESCRIPTIONS = {
    "K0": "今のプロンプト（prompt_ymulti.py。試験をした10/16〜17は v7）",
    "K1": "K0 ＋ 運転の知識",
    "K2": "K1 ＋ 判断の事例",
    "K3": "K2 ＋ 判断の余地がある局面の数値の規則を知識に置き換え",
}

KNOWLEDGE_TITLE = "# 運転士・指令の判断の考え方（知識）"

# =========================================================================
# 1. 運転の知識（K1〜K3 に共通。数値を使わない）
# =========================================================================
# この考え方の使い方（K1・K2）。規則が値を決めているところは規則が優先する
_USAGE_RULES_FIRST = """
## この考え方の使い方
- 安全（信号・止まるべき位置・先行列車への接近）と、規則が値を決めているところ（即reward0.0ルール・上限・
  表の値・状況欄の「この状態に当てはまる規則（算出済み）」）は、規則に従う。この考え方で覆してはならない。
- この考え方は、規則が判断を委ねているところで使う。運転モードが重なってどれを重んじるかを決めるとき、
  規則が「自分で判断すること」「数値基準は与えない」としているとき、規則の値の幅の中で点を決めるとき。
- 規則とこの考え方が食い違うように見えたら規則に従い、そのことを reason に書く。
"""

# この考え方の使い方（K3）。判断の余地がある局面は規則に数値を置かず、考え方で判断する。
# 採点の目安（0.85〜0.95／0.5〜0.7／0.1〜0.3）は**暫定**（2026-10-16 利用者の回答: 今後決める）
_USAGE_KNOWLEDGE = """
## この考え方の使い方
- 安全（信号・止まるべき位置・先行列車への接近）と、物理で決まる規則（即reward0.0ルール・制動の開始・
  惰行で駅に届くか・ノコギリ運転の上限・駅停車中の【状況③】）は、規則に従う。この考え方で覆してはならない。
- 次の局面は、規則に数値の基準を置いていない。この考え方に照らして判断し、点を付ける。
  - 運転モードが重なったとき、どれを重んじるか
  - 前後に列車が走っているとき（朝ラッシュ時の想定）に、遅れの回復を重んじるかどうか
  - 間隔調整で、どれだけ速度を落とすか
  - 駅停車中の【状況①】で、間隔を均すために待つか、後続のために発車するか
  - 遅延回復で、勾配と先の制限をどう使うか
- これらの局面の点の目安: 考え方に照らして最も良い操作 0.85〜0.95／許容できるが最善ではない操作 0.5〜0.7／
  考え方に反する操作 0.1〜0.3。そのうえで、上限と即reward0.0ルールを当てる。
- 判断の根拠（どの目的を重んじたか、考え方のどの項目に照らしたか）を reason に書く。
"""

_KNOWLEDGE_BODY = """
## 前後の列車と時間帯
- この評価では、先行列車や後続列車が標準の間隔で続いて走っている場面（先行列車だけ・後続列車だけの場面も含む）を
  朝ラッシュ時、前後に列車がいない場面を日中と想定している。どちらに当たるかは状況欄の「前後の列車」に示す。
- 同じ遅れでも、朝ラッシュ時と日中では重んじることが違う。

## 列車の間隔（朝ラッシュ時にいちばん大切なこと）
- 朝ラッシュ時の乗客にとって大切なのは、列車が一定の間隔で来ることである。間隔が開くと、次の駅で待つ乗客が
  増えてその列車が混み、乗り降りに時間がかかってさらに遅れる。すぐ後ろの列車は空いたまま追いついてしまう
  （団子運転）。間隔のばらつきは自然には直らず、放っておくと広がる。
- 間隔を均すための速度の調整は、ブレーキではなく早めの惰行で行う。ブレーキは運動エネルギーを捨てる。
- 駅間をのろのろ走って時間を合わせるより、駅で停車時間を少し延ばして合わせる方がよい。駅なら乗客は
  乗り降りでき、駅間で止められる不安もない。
- ただし、間隔を均すために自列車が大きく遅れるのは行き過ぎである。調整のために作る遅れは小さくとどめる。

## 遅れの回復
- 日中に遅れが出たら、次の列車までの間隔が開いて乗客を待たせるので、エネルギーより遅れの回復を優先する。
  制限速度に近い速さを保ち、速度が落ちてきたら力行し直す。ただし乗り心地を損なう細かな切替は避ける。
- 朝ラッシュ時の遅れの回復は、前の列車との間隔が大きく開いているときに行う。前の列車がすぐ前にいるのに急いでも、
  追いついて信号に抑えられるだけで遅れは取り戻せず、後ろとの間隔だけが開く。
- 前が詰まって進めなかったために生じた遅れは、急いでも取り戻せない。間隔を保つことを優先する。
- 今の速さのまま惰行しても定刻に着けるなら、それ以上急ぐ必要はない。

## 駅間で止まらない（機外停車を避ける）
- 先行が次の駅で長く止まると分かったら、駅間で止まるより、手前の駅で待つ方がよい。駅ならドアを開けて
  乗客に案内でき、駅間に列車を溜めずに済む。
- 先行がまもなく発車しそうなら、落としすぎずに走る方が、遅れも少なく駅間で止まらずに済む。
- 先行に塞がれて止まるしかないときは、早めの惰行でゆっくり近づき、止まっている時間をできるだけ短くする。
- 自列車が駅に留まると、後続列車が駅の手前で止まることになる。後続が迫っているなら、自列車が先へ進んで
  場所を空ける方が全体として良い。ただし自列車の先が塞がれていて、進めば駅間で止まるなら、後続も手前の駅で
  待つので、自列車は駅で待ってよい。どの列車を駅に置くのが乗客と全体にとって良いかを考える。

## 勾配と先の制限
- 下り勾配では惰行しても速度が上がるので、目標の速度に届く前に力行をやめて惰行に移り、勾配の力で目標の速度まで
  上げる（ブレーキを使わずに済む）。惰行に移る目安は、下り10‰なら目標の速度の約2km/h手前、20‰なら約3〜5km/h手前、
  35‰なら約5〜10km/h手前で、急な下りほど早めに移る。これより緩い下りでは、目標の速度に近いところで移ってよい。
- 上り勾配の手前では速度を付けておき、上りで失速しないようにする。惰行で駅まで届かないなら、惰行に頼らず
  力行で速度を確保する。
- 先で制限速度や信号が下がるなら、手前から惰行で落としてブレーキを減らす。

## 乗り心地とエネルギー
- ノッチの切替は少なく、一つの操作をある程度続ける。惰行を長く使うのが最も省エネである。
- 加速してすぐ減速する（またはその逆の）操作は、乗り心地とエネルギーの両方を損なう。

## 指令交信の受け止め方
- 指令の内容から、先がどれだけ詰まりそうかを考える。運転見合わせ・救護・点検は長く、乗降の案内や
  運転調整は短い。
- この評価では、指令が示す見込みの停車時間は先行クリア残時間などの算出値に反映してある。指令の文面から
  時間を推測し直さず、算出値と合わせて「どこで待つのがよいか」を考える。
"""


def knowledge_block(rules_first=True):
    """運転の知識のブロック。rules_first=False（K3）は使い方の節だけが違う。"""
    head = ("\n--------------------------------------------------\n" + KNOWLEDGE_TITLE +
            "\n--------------------------------------------------\n"
            "熟練した運転士と運転指令が、運転の判断で大切にしている考え方である。"
            "数値の基準ではなく、判断の拠り所である。\n")
    return head + (_USAGE_RULES_FIRST if rules_first else _USAGE_KNOWLEDGE) + _KNOWLEDGE_BODY


# =========================================================================
# 2. 判断の事例（K2・K3）。**下書き**：運転士・運転の指導者に確かめてもらう前提
# =========================================================================
# K2 の事例は K0 の規則と食い違わないものだけにする（規則が残っている K2 で事例が規則と食い違うと、判断が割れる。
# Xie et al. ICLR 2024）。K3 だけに載せる事例（9・10）は、K3 で規則を外した局面のもの。
EXEMPLARS_K2 = [
    ("後ろが詰まり、自列車も遅れている（間隔調整と遅延回復が重なる）",
     "後続列車が迫っていて、前後の間隔は後ろが詰まっている。自列車も定刻より遅れている。巡航中。",
     "力行して遅れずに走る。間隔調整として見ても遅延回復として見ても、急ぐ向きは同じである。",
     "自列車が遅れたままだと後続がさらに詰まる。前は開いているので、急いでも先行に追いつく心配はない。"),
    ("先行がまもなく次の駅を発車する（駅間停車防止と遅延回復が重なる）",
     "先行列車が次の駅に停車中で、標準の停車時間に近づいている。自列車は遅れている。",
     "落としすぎず、遅れを広げない速さで進む（遅延回復を重んじる）。",
     "先行は自列車が近づくころには発車している。今落とすと、駅間停車は防げても遅れだけが増える。"),
    ("先行の発車がまだ先（駅間停車防止と遅延回復が重なる）",
     "先行列車が次の駅で長く止まっている。自列車は遅れているが、定時どおり走ると先行に追いつく。",
     "惰行で速度を落とし、先行の発車に合わせて近づく（駅間停車防止を重んじる）。",
     "急いでも先行に追いついて駅間で止まるだけで、遅れは取り戻せない。止まらずに着く方が乗客にも良い。"),
    ("先行に塞がれ、後ろも開いている（駅間停車防止と間隔調整が重なる・前詰まり）",
     "先行が次の駅にいて、前後の間隔は前が詰まり後ろが開いている。",
     "早めの惰行でゆっくり進む。どちらの目的から見ても向きは同じである。",
     "前が詰まっているので急ぐ理由がない。惰行で落とせば、ブレーキも駅間停車も避けられる。"),
    ("先行に塞がれているが、後続が迫っている（駅間停車防止と間隔調整が重なる・後詰まり）",
     "先行が次の駅にいて信号が下がっている。後続列車も迫っていて、後ろが詰まっている。",
     "停止限界の手前まで詰めて進み、後続のために場所を空ける（間隔調整を重んじる）。",
     "ここで足を止めると、後続が駅の手前で止まる。進んだ先で停止限界に止まるのは失敗ではない。"),
    ("駅停車中・発車してよいが、前が詰まり後ろが大きく開いている",
     "先行は自列車が着くころには次の駅を出ている（発車してよい局面）。ただし前後の間隔は前が詰まり、"
     "後ろが大きく開いている。",
     "駅でしばらく待って間隔を均す。",
     "駅間をのろのろ走って合わせるより、駅で待つ方が乗客にとって良い（乗り降りでき、駅間で止められない）。"),
    ("駅停車中・今発車すると駅間で止まる局面で、後続が近づいている",
     "先行が次の駅で長く止まっていて、今発車すると駅間で止まる。後続列車は一つ手前の駅にいる。",
     "駅で待つ。",
     "後続も先が塞がれているので手前の駅で待つ。後続に押されて発車する理由はない。"),
    ("遅延回復中、この先が下り勾配（日中）",
     "前後に列車はいない。遅れを取り戻すため制限速度の近くで走っていて、この先は下り勾配である。",
     "下りに入る手前で惰行に移り、勾配の力で速度を保つ。",
     "下りで力行すると制限速度を超えそうになりブレーキが要る。惰行で保てば回復とエネルギーを両立できる。"),
]
EXEMPLARS_K3_EXTRA = [
    ("朝ラッシュ時・先行もすぐ前を走っている遅れ",
     "先行列車が標準の間隔で前を走っている。自列車は先行に塞がれて遅れたが、今は信号が開通している。"
     "前後の間隔は標準に近い。",
     "急がず、標準運転曲線の速度（v_std）で走って先行との間隔を保つ（遅延回復を重んじない）。",
     "前の列車がすぐ前にいるので、急いでも追いついて信号に抑えられるだけで、遅れは取り戻せない。"),
    ("朝ラッシュ時・前が大きく開いている遅れ",
     "先行列車は定刻どおり走っていて、自列車だけが遅れている。前の列車との間隔は大きく開いている。",
     "遅れを取り戻す（遅延回復を重んじる）。",
     "前との間隔が開いているので、急いでも先行に追いつかない。後ろとの間隔も、急ぐほど標準に近づく。"),
]


def exemplars_block(cases):
    lines = ["\n--------------------------------------------------",
             "# 判断の事例（運転士の判断の例）",
             "--------------------------------------------------",
             "運転士が判断した事例である。数値がそのまま当てはまるとは限らない。どの目的を重んじ、なぜそのノッチが",
             "良いのかという考え方を参考にすること。事例には点数を示さない（点は規則と「# 運転士・指令の判断の考え方」で決める）。",
             ""]
    for i, (title, sit, judge, why) in enumerate(cases, 1):
        lines += [f"【事例{i}】{title}", f"状況: {sit}", f"判断: {judge}", f"理由: {why}", ""]
    return "\n".join(lines)


# =========================================================================
# 3. K0 の本文への差し込み・置き換え
# =========================================================================
def _replace_once(text, old, new, what):
    n = text.count(old)
    if n != 1:
        raise ValueError(f"[{what}] K0 の文面の目印が {n} か所あります（1か所であるべき）: {old[:60]!r}")
    return text.replace(old, new, 1)


def _replace_span(text, start, end, new, what):
    """start から end（end を含む）までを new に置き換える。start は1か所だけ、end は start の後の最初の1つ。"""
    n = text.count(start)
    if n != 1:
        raise ValueError(f"[{what}] K0 の文面の目印が {n} か所あります（1か所であるべき）: {start[:60]!r}")
    i = text.index(start)
    j = text.find(end, i)
    if j < 0:
        raise ValueError(f"[{what}] 終わりの目印が見つかりません: {end[:60]!r}")
    return text[:i] + new + text[j + len(end):]


_ANCHOR_AFTER_PRIORITY = "上位の項目に問題がある操作に、下位の項目（省エネなど）を理由に高い点を付けてはならない。\n"
# 【2026-10-23】K0 の v12 で「次の後続列車がいるときの normal を除く」が付いたのに合わせた
_ANCHOR_MULTI_MODE = ("- **複数が示された場合**は、どれを重んじてこのノッチ操作を評価するかを判断し、その1つを \"mode\" に書き、\n"
                      "  その理由を \"reason\" に必ず含める。示されていないモードを選んではならない（次の後続列車がいるときの normal を除く）。\n")
_ANCHOR_STEP3 = ("Step3  運転モードの確認 → \"mode\"\n"
                 "        1つだけ示されていればそれを書く。複数示されていれば、どれを重んじるかを判断して1つを書く\n")
_ANCHOR_OUTPUT_RULES = ("--------------------------------------------------\n"
                        "# 出力ルール\n")


_K1_MULTI_LINE = "  どれを重んじるかの判断の拠り所には、「" + KNOWLEDGE_TITLE[2:] + "」を使う。\n"


def _instruction_k1(text):
    """K1・K2・K3 に共通の差し込み（知識の参照）。"""
    text = _replace_once(text, _ANCHOR_MULTI_MODE, _ANCHOR_MULTI_MODE + _K1_MULTI_LINE, "複数モードの判断の拠り所")
    text = _replace_once(
        text, _ANCHOR_STEP3,
        _ANCHOR_STEP3.rstrip("\n") + "（判断の拠り所は「" + KNOWLEDGE_TITLE[2:] + "」）\n",
        "Step3")
    return text


# --- K3 の置き換え（判断の余地がある局面の数値の規則 → 知識） ---------------------------------
_K3_OVERLAP = f"""複数が示されたときに、どれを重んじるかの既定の順位は示さない。**「{KNOWLEDGE_TITLE[2:]}」に照らして、
乗客と前後の列車にとって今いちばん大切なことは何かから決める**（駅間で止まらないこと・列車の間隔を保つこと・
遅れを取り戻すことのどれを重んじるか）。
- 前が詰まって進めなかったために生じた遅れを、急いで取り戻そうとしない（考え方の「遅れの回復」）。
  なお、前詰まりの間隔調整が成立しているときは、遅延回復は成立しない（算出の段階で外してある）。
- 重んじたモードの基準で評価し、判断の根拠を reason に書く。
"""

_K3_RECOVERY_PREMISE = f"""- 前が詰まって進めなかったために生じた遅れは、このモードの対象ではない（前詰まりの間隔調整が成立しているときは、
  このモードは示されない）。
- **前後に列車が走っている（朝ラッシュ時の想定）ときは、このモードを重んじるかどうかを「{KNOWLEDGE_TITLE[2:]}」の
  「遅れの回復」に照らして判断する。** 重んじないと判断したら、通常運転モードの基準で評価し、mode に normal と書いてよい
  （状況欄に、通常運転として評価する場合の値も示す）。前後に列車がいない（日中の想定）ときは、このモードの基準で評価する。
"""

_K3_RECOVERY_GRADIENT = f"""  - 維持帯で勾配と先の制限をどう使うか（下りに入る手前で惰行に移る、上りの手前で速度を付けておく、など）は、
    「{KNOWLEDGE_TITLE[2:]}」の「勾配と先の制限」に照らして判断する（前方の勾配情報・前方の制限速度も見ること）。
"""

_K3_SPACING = f"""- どこまで落とすか、駅間で調整するか次の駅で停車時間を延ばして調整するかは、「{KNOWLEDGE_TITLE[2:]}」の
  「列車の間隔」に照らして判断する（駅間をのろのろ走って合わせるより、駅で待って合わせる方がよい。
  後続が遅れを取り戻しつつあるなら、自列車が落としすぎると間隔がかえって詰まる）。
"""

_K3_DWELL_B2 = f"""**間隔を均すために駅で待つか、後続のために発車するかは、「{KNOWLEDGE_TITLE[2:]}」に照らして判断する。**
- 前が詰まり後ろが大きく開いているなら、駅でしばらく待って間隔を均す方が、駅間をのろのろ走るより良い。
- 後ろが詰まっている（後続が迫っている）なら、自列車が駅に留まると後続が駅の手前で止まる。発車して場所を空ける。
- 乖離が小さいなら、間隔は考えなくてよい。Step B の状況判定だけで決める。
"""

_K3_DWELL_TABLE = ("| 【状況①】で、間隔を均すために待つか後続のために発車するかを判断した場合（Step B-2） "
                   "| 考え方に照らして判断する | 考え方に照らして判断する |\n")

_K3_DWELL_EXCESS = ("- **間隔を均すための待機だと判断したなら、発車予定からの超過による減点は当てない。**\n"
                    "  理由のない延発（間隔のためでも先行のためでもない待機）とは区別すること。\n")


def _instruction_k3(text):
    """K3 の置き換え。安全・物理の規則（即0.0・制動・惰行到達・ノコギリ・状況③）は触らない。"""
    S = text
    # R1 運転モードが重なったときの既定の順位・覆す例（先行クリア残30秒・乖離の符号）・禁止事項
    S = _replace_span(S, "複数が示されたときの既定の優先順位は",
                      "（乖離が正＝後ろが詰まっているなら、遅延回復と方向が一致するので併せて考えてよい。）\n",
                      _K3_OVERLAP, "R1 モードの重複")
    S = _replace_once(S, _ANCHOR_MULTI_MODE + _K1_MULTI_LINE,
                      _ANCHOR_MULTI_MODE.replace(
                          "示されていないモードを選んではならない（次の後続列車がいるときの normal を除く）。\n",
                          "示されていないモードを選んではならない（前後に列車が走っているときの遅延回復で、\n"
                          "  状況欄に「通常運転として評価してもよい」と示された場合の normal を除く）。\n") + _K1_MULTI_LINE,
                      "R1 示されていないモード")
    # R2 遅延回復：朝ラッシュ時に重んじるかどうか・維持帯での勾配の使い方
    S = _replace_once(S, "- **前提: 乖離が負（前詰まり）のあいだはこのモードを選ばない**（上の禁止事項）。\n",
                      _K3_RECOVERY_PREMISE, "R2 遅延回復の前提")
    S = _replace_span(S, "  - 維持帯で下り勾配（coast_accel が正）なら", "（惰行すると大きく落ちる）。\n",
                      _K3_RECOVERY_GRADIENT, "R2 維持帯の勾配")
    S = _replace_once(S, "遅延回復モードでは、遅延回復の表（急な上り勾配の欄を含む）に従う。",
                      "遅延回復モードでは、遅延回復の表に従い、維持帯での勾配の使い方は考え方に照らして判断する。",
                      "R2 勾配への対応")
    # R3 間隔調整：走行中に吸収できる量・ちんたら運転の速度・後続の回復
    S = _replace_span(S, "- 走行中に吸収できるのは乖離 60 秒程度まで。", "落としすぎを減点する。\n",
                      _K3_SPACING, "R3 間隔調整")
    # R4 駅停車中：状況①での間隔調整の待機・後続のための発車
    S = _replace_span(S, "**(a) 間隔調整のための抑止（乖離が負のときだけ）**",
                      "| 乖離が ±60 秒未満 | 間隔は考えなくてよい。Step B の状況判定だけで決める |\n",
                      _K3_DWELL_B2, "R4 Step B-2")
    S = _replace_span(S, "| 【状況①】だが**間隔調整のため留まるのが正しい**",
                      "の行の待機の値の方が低ければ、その値） |\n",
                      _K3_DWELL_TABLE, "R4 Step C の表")
    # 【2026-10-22】K0 の v8（10/20）で「標準停車からの超過」が「発車予定からの超過」になったのに合わせた（目印が見つからず K3 が組み立てられなかった）
    S = _replace_span(S, "- **間隔調整のための待機には、発車予定からの超過による減点を適用しない。**",
                      "通常の【状況①】に戻り、超過の減点を適用する。\n",
                      _K3_DWELL_EXCESS, "R4 超過の減点")
    # Step3（K1 の差し込みのあと）
    S = _replace_once(S, "1つだけ示されていればそれを書く。複数示されていれば、どれを重んじるかを判断して1つを書く"
                         "（判断の拠り所は「" + KNOWLEDGE_TITLE[2:] + "」）\n",
                      "1つだけ示されていればそれを書く（前後に列車が走っているときの遅延回復だけは、考え方に照らして"
                      " normal を選んでよい）。\n        複数示されていれば、考え方に照らしてどれを重んじるかを判断して1つを書く\n",
                      "R1 Step3")
    return S


@lru_cache(maxsize=None)
def system_instruction(variant):
    if variant == "K0":
        return PY.SYSTEM_INSTRUCTION
    text = _instruction_k1(PY.SYSTEM_INSTRUCTION)
    if variant == "K3":
        text = _instruction_k3(text)
    # 知識は評価優先順位のすぐあと（冒頭）に置く
    text = _replace_once(text, _ANCHOR_AFTER_PRIORITY,
                         _ANCHOR_AFTER_PRIORITY + knowledge_block(rules_first=(variant != "K3")),
                         "知識の位置")
    if variant in ("K2", "K3"):
        cases = EXEMPLARS_K2 + (EXEMPLARS_K3_EXTRA if variant == "K3" else [])
        # 事例は出力ルールの直前（状況欄に近い末尾側）に置く
        text = _replace_once(text, _ANCHOR_OUTPUT_RULES, exemplars_block(cases) + "\n" + _ANCHOR_OUTPUT_RULES,
                             "事例の位置")
    return text


@lru_cache(maxsize=None)
def output_format(variant):
    if variant == "K0":
        return PY.OUTPUT_FORMAT
    return _replace_once(PY.OUTPUT_FORMAT, "# 出力指示\n",
                         "# 出力指示\n判断の余地がある局面では、冒頭の「" + KNOWLEDGE_TITLE[2:] +
                         "」に照らして判断すること。\n", "出力指示")


# =========================================================================
# 4. 状況欄
# =========================================================================
def trains_present(f):
    """(先行がいるか, 後続がいるか)。"""
    fe, _, _ = RF.extract_forward_info(str(f.get("forward_info", "")))
    be, _, _ = RF.extract_backward_info(str(f.get("backward_info", "")))
    return fe >= 0.5, be >= 0.5


def trains_context(f):
    """前後の列車の有無から、時間帯の想定（朝ラッシュ時／日中）を文にする。時間帯の入力は無い。"""
    fwd, bwd = trains_present(f)
    if fwd and bwd:
        return "先行列車と後続列車が続いて走っている（**朝ラッシュ時を想定**）"
    if fwd:
        return "先行列車が前を走っている（**朝ラッシュ時を想定**。後続列車はいない）"
    if bwd:
        return "後続列車が後ろを走っている（**朝ラッシュ時を想定**。先行列車はいない）"
    return "前後に列車はいない（**日中を想定**）"


def rush_recovery_choice(f):
    """K3: 前後に列車が走っていて、成立しているモードが遅延回復だけの走行中の行（normal を選んでもよい）。"""
    if float(f.get("is_dwelling") or 0) >= 0.5:
        return False
    modes = [m[0] for m in RF.active_modes(f)]
    return modes == ["delay_recovery"] and any(trains_present(f))


_STATUS_HEAD = "\n# 現在の走行状況と運転操作\n"
# K0 の _mode_block が重複のときに出す2行（目印。K0 の文面が変わったら例外になる）
_K0_OVERLAP_HINT = ("  （既定の優先順位は **駅間停車防止 ＞ 間隔調整 ＞ 遅延回復** だが、"
                    f"先行クリア残時間が {CFG.ANTI_MID_STOP_OVERRIDE_CLEAR_S:.0f} 秒以下（まもなく発車する見込み）なら遅延回復を、"
                    "乖離が正（後ろが詰まっている）なら間隔調整を優先してよい。）")
_K3_OVERLAP_HINT = "  （既定の順位は示さない。「" + KNOWLEDGE_TITLE[2:] + "」に照らして決めること。）"
_K0_OVERLAP_ASK = ("  **どれを重んじてこのノッチ操作を評価するかを、"
                   "先行・後続の状況から判断し、その1つを mode に書くこと。"
                   "判断の根拠を reason に必ず含めること。**")
_K1_OVERLAP_ASK = ("  **どれを重んじてこのノッチ操作を評価するかを、"
                   "先行・後続の状況と「" + KNOWLEDGE_TITLE[2:] + "」から判断し、その1つを mode に書くこと。"
                   "判断の根拠を reason に必ず含めること。**")
_K3_RECOVERY_NOTE = ("\n    - **前後に列車が走っている（朝ラッシュ時の想定）ので、遅延回復を重んじるかどうかは「"
                     + KNOWLEDGE_TITLE[2:] + "」の「遅れの回復」に照らして判断する。"
                     "重んじないなら、通常運転（`normal`）の基準で評価し、mode に normal と書いてよい"
                     "（通常運転として評価してもよい）。**")


def _k3_recovery_line(f, modes):
    """K3 の遅延回復の判定の行。維持帯の勾配による値の上げ下げ（K0 の規則）を外し、考え方に委ねる。"""
    case, vals = RR.delay_recovery_case(f)
    note = ""
    if "維持帯の中・" in case:              # 下り勾配・急な上り勾配の欄（K3 では規則にしない）
        case = case.split("・下り勾配")[0].split("・急な上り勾配")[0]
        vals = {"力行": 0.85, "惰行": 0.85, "制動": 0.1}
        note = "（勾配と先の制限の使い方は、考え方に照らしてこの幅の中で判断する）"
    late = RR.projected_coast_delay(f)
    late_txt = "駅に届かない" if late == float("inf") else f"{late:+.1f}秒"
    coast_v = vals["惰行"]
    try:
        if float(f.get("coast_reachable") or 0) < 0.5 and float(f.get("dist_to_next_station") or 0) > 400.0:
            coast_v = 0.2
    except (TypeError, ValueError):
        pass
    head = ("遅延回復の判定" if modes == ["delay_recovery"] and not rush_recovery_choice(f)
            else "遅延回復の判定（遅延回復を重んじて評価する場合）")
    speed = float(f.get("current_speed") or 0.0)
    return (f"- **{head}**: 今から惰行したときの定刻からの遅れ {late_txt}・required_speed "
            f"{float(f.get('required_speed') or 0.0):.1f}km/h・使ってよい速度の天井 {RR.recovery_ceiling(f):.1f}km/h・"
            f"現在 {speed:.1f}km/h → **{case}** → **力行 {vals['力行']:.2f}・惰行 {coast_v:.2f}・制動 {vals['制動']:.2f}**"
            + ("（惰行では駅に届かないので惰行は0.2）" if coast_v != vals["惰行"] else "") + note)


def _rules_lines_k3(f):
    """K3 の「この状態に当てはまる規則（算出済み）」の行。"""
    lines = PY._applicable_rules(f)
    modes = [m[0] for m in RF.active_modes(f)]
    run = float(f.get("is_dwelling") or 0) < 0.5
    phase = str(f.get("phase", ""))
    out = []
    for ln in lines:
        if ln.startswith("- **遅延回復の判定"):
            out.append(_k3_recovery_line(f, modes))
        else:
            out.append(ln)
    if run and rush_recovery_choice(f) and not phase.startswith("次駅への減速"):
        # 通常運転として評価する場合の値（遅れを0として K0 の判定を通すと、通常運転の規則の行が得られる）
        normal = PY._applicable_rules(dict(f, total_delay=0.0))
        extra = [ln for ln in normal if ln not in lines]
        if extra:
            out.append("- **通常運転として評価する場合（遅延回復を重んじない場合）の値**:")
            out += ["  " + ln for ln in extra]
        else:
            out.append("- **通常運転として評価する場合（遅延回復を重んじない場合）**: 通常運転モードの基準"
                       "（v_std への追従など）で評価する")
    return out


def _rules_block_from(lines):
    if not lines:
        return ""
    return ("\n- **この状態に当てはまる規則（算出済み。当てはまるかを判定し直さず、示された値に従うこと）**:\n  "
            + "\n  ".join(lines))


def _mode_block_variant(f, variant):
    """運転モードの欄。K1〜K3 は重複の判断の拠り所に知識を足し、K3 は既定の順位を外す。"""
    mb = PY._mode_block(f)
    if _K0_OVERLAP_ASK in mb:
        mb = _replace_once(mb, _K0_OVERLAP_ASK, _K1_OVERLAP_ASK, "重複の判断の依頼")
        if variant == "K3":
            mb = _replace_once(mb, _K0_OVERLAP_HINT, _K3_OVERLAP_HINT, "重複の既定の順位")
    if variant == "K3" and rush_recovery_choice(f):
        mb += _K3_RECOVERY_NOTE
    return mb


def build_current_status(f, variant):
    s = PY.build_current_status(f)
    if variant == "K0":
        return s
    if float(f.get("is_dwelling") or 0) < 0.5:
        # 走行中の欄は「モード」と「算出済みの規則」が続けて並ぶ（prompt_ymulti.build_current_status）
        rules = _rules_block_from(_rules_lines_k3(f)) if variant == "K3" else PY._rules_block(f)
        s = _replace_once(s, PY._mode_block(f) + PY._rules_block(f), _mode_block_variant(f, variant) + rules,
                          "モードと算出済みの規則")
    return _replace_once(s, _STATUS_HEAD, _STATUS_HEAD + f"- **前後の列車**: {trains_context(f)}\n", "状況欄の見出し")


# =========================================================================
# 5. 変種（評価ランナーが prompt_ymulti の代わりに使うもの）
# =========================================================================
def build_prompt_variant(features, variant):
    missing = [k for k in PY.FEATURE_KEYS if k not in features]
    if missing:
        raise KeyError(f"プロンプトに必要なキーがありません: {missing}")
    return system_instruction(variant) + build_current_status(features, variant) + output_format(variant)


def allowed_modes_k3(row):
    act = [m[0] for m in RF.active_modes(row)]
    if rush_recovery_choice(row) and "normal" not in act:
        act.append("normal")
    return act


def get(variant):
    """prompt_ymulti と同じ名前を持つ変種を返す（K0 は prompt_ymulti そのもの）。"""
    if variant not in VARIANTS:
        raise ValueError(f"変種は {VARIANTS} のどれか: {variant!r}")
    if variant == "K0":
        return PY
    ns = types.SimpleNamespace(
        NAME=variant, DESCRIPTION=DESCRIPTIONS[variant],
        PROMPT_VERSION=f"{PY.PROMPT_VERSION}-{variant}",
        SYSTEM_MESSAGE=PY.SYSTEM_MESSAGE, MODES=PY.MODES, CHECK_KEYS=PY.CHECK_KEYS, FEATURE_KEYS=PY.FEATURE_KEYS,
        SYSTEM_INSTRUCTION=system_instruction(variant), OUTPUT_FORMAT=output_format(variant),
        build_current_status=lambda f, v=variant: build_current_status(f, v),
        build_prompt=lambda f, v=variant: build_prompt_variant(f, v),
    )
    # 【2026-10-23】K0 の v12 は後続列車がいる遅延回復で normal も選べる（prompt_ymulti.allowed_modes）。K3 は前後どちらかの列車で選べる
    ns.allowed_modes = allowed_modes_k3 if variant == "K3" else PY.allowed_modes
    return ns


# =========================================================================
# 6. レビュー用の書き出し
# =========================================================================
def _stats(text):
    lines = text.splitlines()
    musts = sum(text.count(w) for w in ("してはならない", "必ず", "禁止", "ならない"))
    numeric = sum(1 for ln in lines if any(ch.isdigit() for ch in ln))
    return {"文字数": len(text), "行数": len(lines), "禁止・必須の言い回し": musts, "数字を含む行": numeric}


def dump(out_dir, states_csv=None):
    """本文（状況欄を除く）・K0 との差分・状態ごとの全文を書き出す。"""
    import csv
    import difflib
    os.makedirs(out_dir, exist_ok=True)
    texts = {v: system_instruction(v) + output_format(v) for v in VARIANTS}
    for v, t in texts.items():
        with open(os.path.join(out_dir, f"本文_{v}.txt"), "w", encoding="utf-8") as fp:
            fp.write(t)
    for v in VARIANTS[1:]:
        d = difflib.unified_diff(texts["K0"].splitlines(keepends=True), texts[v].splitlines(keepends=True),
                                 fromfile="本文_K0.txt", tofile=f"本文_{v}.txt", n=2)
        with open(os.path.join(out_dir, f"差分_K0_{v}.diff"), "w", encoding="utf-8") as fp:
            fp.writelines(d)
    if states_csv:
        import evaluate_csv_with_llm_ymulti as EV
        with open(states_csv, encoding="utf-8-sig") as fp:
            rows = list(csv.DictReader(fp))
        for i, r in enumerate(rows, 1):
            f = EV.row_to_features(r)
            label = r.get("review_label") or f"状態{i}"
            sub = os.path.join(out_dir, f"{i:02d}_{label}")
            os.makedirs(sub, exist_ok=True)
            for v in VARIANTS:
                with open(os.path.join(sub, f"{v}.txt"), "w", encoding="utf-8") as fp:
                    fp.write(get(v).build_prompt(f))
                st = build_current_status(f, v)
                with open(os.path.join(sub, f"状況欄_{v}.txt"), "w", encoding="utf-8") as fp:
                    fp.write(st)
    return {v: _stats(t) for v, t in texts.items()}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="運転の知識を与えたプロンプトの変種（K1〜K3）")
    ap.add_argument("--dump", metavar="DIR", help="本文・差分・状態ごとの全文を書き出す先")
    ap.add_argument("--states", metavar="CSV", help="書き出す状態（評価用CSVと同じ列。review_label 列があれば名前に使う）")
    a = ap.parse_args()
    if a.dump:
        st = dump(a.dump, a.states)
        print(f"書き出し先: {a.dump}")
    else:
        st = {v: _stats(system_instruction(v) + output_format(v)) for v in VARIANTS}
    for v in VARIANTS:
        s = st[v]
        print(f"  {v}  {DESCRIPTIONS[v]:<40} 文字数 {s['文字数']:>6} / 行数 {s['行数']:>4} / "
              f"禁止・必須 {s['禁止・必須の言い回し']:>3} / 数字を含む行 {s['数字を含む行']:>3}")
