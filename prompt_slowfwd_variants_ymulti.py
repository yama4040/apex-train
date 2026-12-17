# -*- coding: utf-8 -*-
"""
【試作・2026-10-30・利用者の依頼】先行の団子で LLM に渡す情報・規則の変種（比較の実験用。設計メモ §10.69）。
K0＝prompt_ymulti.py（v15）は変更しない。K0 の文面に差し込んで作る（目印の文面が見つからない／2か所以上あれば例外）。
**このラベルは学習データに入れない**（slowfwd_experiment_ymulti.py run が出力先を確かめる）。

  K0  今のプロンプト（v15）
  A   ＋ 今のノッチを始めたときの速度（惰行なら惰行を始めた速度）を、保持時間と一緒に渡す（利用者の案・情報）
  B   ＋ 駅間停車の見込み（先行の発車の見込み・標準運転で止められる秒・止まらない速度の上限）と、
        それを判定に使う規則（最大＝先行の停車が60秒まで延びる見込み。上限−5km/h〜上限の帯）（Claude の案）
  C   ＋ 先行が近いとき（団子運転）の場合分け B1〜B6（利用者の案。50km/h 程度を保つ・追加20秒の見込み・20〜30km/h で這う）
  D   ＋ A と B の情報 ＋ 利用者の帯（50km/h 程度まで加速・30km/h 程度で再力行）を止まらない速度の上限で抑える規則（組み合わせ）
  D2  D の書き直し（確定値の行に、使わない規則をすべて挙げる）
  D3  D2 ＋ 現示回避速度を見込みの上限に置き換え・駅間停車防止モードを見込みで決める（§10.69 で最良）
  D3a D3 の採用版（先行の発車後の前詰まりの帯の上端を40km/h に）
  D4〜D4d 先行が発車したあと駅に近づくときの利用者の目安（後続との間隔が開く〔乖離が負〕なら、駅600m 以内は 30〜40km/h で加速しなくてよい。§10.71）
      D4 確定値の行を足す／D4b v13 の「停車延長後の発車直後」の行を出さず1本に／D4c v_std との差・惰行到達可能性の行に書き添え・惰行を始めた速度の行を外す／
      D4d その局面の運転モードを間隔調整だけにして示す（10/30 の試験で効いたのはこれだけ）

行（評価用CSV）には slowfwd_experiment_ymulti.py make-rows が見込みの値を x_ で始まる列に入れておく。
"""
import types

import config_ymulti as CFG
import prompt_ymulti as PY
import reward_features_ymulti as RF
import rule_reward_ymulti as RR

VARIANTS = ("K0", "A", "B", "C", "D", "D2", "D3", "D3a", "D4", "D4b", "D4c", "D4d")
DESCRIPTIONS = {
    "K0": "今のプロンプト（v15）",
    "A": "＋今のノッチを始めたときの速度（利用者の案）",
    "B": "＋駅間停車の見込みと止まらない速度の上限（最大60秒の見込み・上限−5km/h の帯）",
    "C": "＋団子運転の場合分け B1〜B6（利用者の案・追加20秒の見込み）",
    "D": "＋A・Bの情報＋利用者の帯（50/30km/h）を上限で抑える（組み合わせ）",
    "D2": "D の書き直し（使わない規則をすべて挙げ、制動が要る理由と帯の中で減点しない理由を書く）",
    "D3": "D2 ＋ 現示回避速度を見込みの上限に置き換え・駅間停車防止モードを見込みで決める（Claude の案の全部）",
    "D3a": "D3 の採用版（先行が発車したあとの前詰まりの帯の上端を v15 と同じ 40km/h に）",
    "D4": "D3a ＋ 利用者の目安: 先行が発車済みで後続との間隔が開く（乖離が負）なら、駅接近時は 30〜40km/h で加速しなくてよい",
    "D4b": "D4 の書き直し: 後続との間隔が開く（乖離が負）ときは v13 の「停車延長後の発車直後は40〜50km/h まで加速」の行を出さず、"
           "後続を考えた目安の行を1本だけにする（D4 では2本の確定値が並び、LLM は v13 に従った）。ノコギリ運転の上限を当てる範囲も書き分ける",
    "D4c": "D4b ＋ 目安が当たる行では、状況欄の惰行到達可能性（届かない＝駅間停車する）と v_std との差の行に「この局面では30km/h 程度で力行し直すので"
           "駅間では止まらない・遅いことや届かないことを理由に減点しない」と書き添える（D4b でも LLM はこの2行で惰行を減点した）。惰行を始めた速度の行は出さない",
    "D4d": "D4c ＋ 利用者の目安が当たる局面（乖離 −45〜0秒・駅600m以内）では、運転モードを間隔調整（spacing）だけにして示す"
           "（遅延回復・通常運転と「遅れを取り戻す必要があるか」の欄を出さない。D4c でも LLM は遅延回復→通常運転と読んで v_std への追従で評価した）",
}
B3_TOP_ADOPTED = 40.0           # 採用版: 先行が発車したあと前詰まりなら v15 の目安（30〜40km/h）の帯（10/30 の比較で 50km/h より間隔がそろう）
APPROACH_M = 600.0              # D4: 駅接近時＝駅まで 600m 以内（10/30 の比較で遅れの増え方が最も小さい）
APPROACH_LOW, APPROACH_TOP = 30.0, 40.0
# D2: 確定値の行で「この局面では使わない規則」をすべて挙げる（10/30 の試験で、LLM が「制動は極力使わない」と通常運転の規則で判断し直したため）
D2_EXCLUDE = ("算出済み・確定。当てはまるかを判定し直さず、この値に従うこと。この局面では次の規則を使わない: "
              "運転モードの表（通常運転の v_std への追従・速すぎの段階表・定速保持の力行／駅間停車防止の現示回避速度の表・「制動は極力使わない」／"
              "間隔調整の前詰まりの目安／遅延回復の判定）・惰行到達可能性による減点・減速しすぎ。即reward0.0ルール・信号現示・ノコギリ運転の上限はそのまま当てる")
# D4b: 先行が発車したあとの、後続を考えた加速の行（v13 の「停車延長後の発車直後」の行の代わりに出す）
D4B_LABEL = "先行が発車したあとの加速（後続列車を考える）"
D4B_EXCLUDE = ("算出済み・確定。当てはまるかを判定し直さず、この値に従うこと。この局面では次の規則を使わない: "
               "「先行が停車を延ばしたあと発車した直後」の目安（40〜50km/h まで加速）・"
               "運転モードの表（通常運転の v_std への追従・速すぎの段階表・定速保持の力行／遅延回復の判定）・間隔調整の前詰まりの目安・"
               "惰行到達可能性による減点・減速しすぎ。即reward0.0ルール・信号現示・ノコギリ運転の上限はそのまま当てる")
D2_NOTE = {
    "制動": "（止められるより、制動で上限まで落とす方がよい。この局面の制動は過剰ではない）",
    "上端以上": "（力行は、v_std より遅くても減点する）",
    "下端": "（帯の下端まで落ちたので、上端まで力行し直す）",
    "惰行途中": "（v_std より遅いこと・惰行だけでは駅に届かないことを理由に減点しない。帯の下端で力行し直すので駅間では止まらない）",
    "加速途中": "（上端まで加速しても、惰行に移ってもよい）",
}
U_TOP, U_LOW = 50.0, 30.0
U_CRAWL_TOP, U_CRAWL_LOW = 30.0, 20.0
U_RESCUE = 20.0
UNAVOIDABLE_CAP = 5.5
DANGO_TRIGGER = "見込み"          # C の「団子運転」とみなす条件（"見込み"＝所定の見込みで標準運転が先行に抑えられる／"遅れか見込み"）
DANGO_FWD_DELAY_S = 15.0


def _x(f, k, default=None):
    v = f.get(k)
    if v in (None, "", "nan", "None"):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _replace_once(text, old, new, what):
    n = text.count(old)
    if n != 1:
        raise ValueError(f"[変種] 目印の文面（{what}）が {n} か所あります（1か所であること）。prompt_ymulti.py を直したら目印も直すこと")
    return text.replace(old, new)


def _running(f):
    """走行中か。CSV の文字列の行（"0.0000"）でも、row_to_features を通した行（bool）でも正しく判定する。"""
    v = f.get("is_dwelling")
    if isinstance(v, str):
        try:
            return float(v or 0.0) < 0.5
        except ValueError:
            return True
    return not bool(v)


# =============================================================================
# A: 今のノッチを始めたときの速度
# =============================================================================
def notch_start_line(f):
    v0, ago = _x(f, "x_notch_start_speed"), _x(f, "x_notch_start_ago")
    if v0 is None or ago is None:
        return ""
    notch = str(f.get("current_notch", ""))[:2]
    kind = {"惰行": "惰行を始めた速度", "力行": "力行を始めた速度", "ブレ": "制動を始めた速度"}.get(notch, "今の運転操作を始めた速度")
    sp = float(f.get("current_speed") or 0.0)
    return (f"\n- **{kind}（算出済み）**: {v0:.1f}km/h（{ago:.0f}秒前にこの運転操作に切り替えた。今は {sp:.1f}km/h・"
            f"切り替えてから {sp - v0:+.1f}km/h）")


INSTR_A = """
## 運転操作を始めたときの速度
状況欄に「惰行を始めた速度」（力行なら「力行を始めた速度」）と、切り替えてからの秒が示される。
今の運転操作の保持時間と合わせて、**どの速度でこの運転操作に切り替えたか**を、切り替えた判断の良し悪しの手がかりにする
（例: 先行が近いときに何km/h で惰行に移ったか、惰行を始めてから何秒でどれだけ落ちたか）。
"""


# =============================================================================
# 帯（上端まで力行・下端まで惰行）の判定（rule_reward_ymulti の前詰まりの目安と同じ形）
# =============================================================================
def band_case(f, low, top, what, coast_ok=True):
    """(局面の名前, {"力行","惰行","制動"}) 。状態は1歩進めたあとに記録するので、切り替えた直後は1歩前の速度で判定する。
    coast_ok=False は「上限を超えていて、惰行だけでは上限まで落とせず止められる」（制動で落とす）。"""
    speed = float(f.get("current_speed") or 0.0)
    notch = str(f.get("current_notch", ""))[:2]
    just = float(f.get("holding_time") or 0.0) <= 1.0 + 1e-6
    pre = RR.pre_step_speed(f) if just else speed
    rng = f"{low:.0f}〜{top:.0f}km/h"
    if not coast_ok and speed > top + 1.0:
        return (f"{what}（{rng}）の上端を超え、惰行だけでは上限まで落とせず止められる（制動で落とす）",
                {"力行": 0.0, "惰行": 0.3, "制動": 0.9})
    if speed >= top and not (notch == "力行" and pre < top):
        return f"{what}（{rng}）の上端以上（惰行で落とす）", {"力行": 0.1, "惰行": 0.9, "制動": 0.3}
    if speed < low and not (notch == "惰行" and just and pre >= low):
        return f"{what}（{rng}）の下端より遅い（上端まで力行する）", {"力行": 0.9, "惰行": 0.2, "制動": 0.05}
    leg = RR.recovery_leg(f)
    if notch == "力行" and just and pre < low:
        leg = "力行"
    if leg == "力行" or (notch == "力行" and pre < top and speed >= top):
        return f"{what}（{rng}）の中で加速している途中（上端まで加速しても、惰行に移ってもよい）", {"力行": 0.9, "惰行": 0.85, "制動": 0.1}
    return f"{what}（{rng}）の中で惰行している途中（下端まで惰行を続ける）", {"力行": 0.4, "惰行": 0.9, "制動": 0.1}


def approach_case(f, what):
    """止められることが避けられない／追加20秒を超えて止まっている: 惰行で停止限界へ近づく。届かず遅くなれば 20km/h 程度まで力行。"""
    speed = float(f.get("current_speed") or 0.0)
    reach = _x(f, "x_coast_reach_limit", 1.0) >= 0.5
    eff = _x(f, "delta_stop_eff", 999.0)
    brake = 0.3 if eff > 60.0 else 0.85
    if not reach and speed < U_RESCUE - 2.0:
        return (f"{what}・惰行では停止限界まで届かず止まってしまう（{U_RESCUE:.0f}km/h 程度まで力行する）",
                {"力行": 0.9, "惰行": 0.2, "制動": 0.05})
    return f"{what}（惰行で速度を落としながら停止限界へ近づく）", {"力行": 0.1, "惰行": 0.9, "制動": brake}


def approach_rule(f):
    """D4（利用者の目安・10/30）: 先行が次駅を発車済みで、後続がいて乖離が負（加速すると後続との間隔が開く）なら、駅接近時（駅まで APPROACH_M 以内）は
    30〜40km/h 出ていれば加速しなくてよい（惰行で駅に入る）。当たらなければ None。"""
    if not _running(f) or not str(f.get("phase", "")).startswith("巡航"):
        return None
    if str(f.get("forward_departed_next") or "") != "発車済み":
        return None
    if "後続列車なし" in str(f.get("backward_info", "")):
        return None
    hdev = _x(f, "headway_deviation", 0.0)
    dist = _x(f, "dist_to_next_station", 1e9)
    if hdev >= 0.0 or dist > APPROACH_M:
        return None
    speed = float(f.get("current_speed") or 0.0)
    head = (f"先行は次駅を発車済み・加速すると後続との間隔が開く（乖離 {hdev:+.0f}秒）・駅まで {dist:.0f}m（駅接近時）")
    if speed < APPROACH_LOW:
        return (f"{head}・{APPROACH_LOW:.0f}km/h より遅い（{APPROACH_LOW:.0f}〜{APPROACH_TOP:.0f}km/h まで力行する）",
                {"力行": 0.9, "惰行": 0.3, "制動": 0.05})
    if speed <= APPROACH_TOP:
        return (f"{head}・{APPROACH_LOW:.0f}〜{APPROACH_TOP:.0f}km/h 出ている（加速しなくてよい。惰行で駅に入る。加速しても大きくは減点しない）",
                {"力行": 0.7, "惰行": 0.9, "制動": 0.1})
    return (f"{head}・{APPROACH_TOP:.0f}km/h より速い（これ以上加速しない。惰行で駅に入る）",
            {"力行": 0.3, "惰行": 0.9, "制動": 0.3})


INSTR_D4 = """
## 先行が発車したあと、駅に近づくときの加速（後続列車を考える）
先行が次駅を発車したあと、後続がいて乖離が負（前が詰まり後ろが開いている側。加速すると後続との間隔がさらに開く）なら、
**駅接近時（駅まで600m 以内）は 30〜40km/h 程度出ていれば加速しなくてよい**（惰行でそのまま駅に入る。v_std より遅いこと・遅れを理由に減点しない）。
30km/h を切ったら 30〜40km/h まで力行する。乖離が正（後ろが詰まっている）なら、遅れずに走るのが正しい（標準運転曲線に沿う）。
"""

# D4b: D4 の目安を v13 の「停車延長後の発車直後」の節より優先させる（10/30 の試験で、D4 の行と v13 の確定値の行が並び、LLM は v13 に従った）
INSTR_D4B = """
## 先行が発車したあとの加速（後続列車を考える）
先行が次駅を発車したあとは、先行に追いつく心配はもう無い。ただし後続がいて乖離が負（前が詰まり後ろが開いている側）なら、
加速して早く着くほど後続との間隔がさらに開く。このときは「先行が停車を延ばしたあと発車した直後」の目安（40〜50km/h まで加速）は使わず、次のように走る。
- 乖離が −45秒以下（前詰まりが強い）: 30〜40km/h 程度の帯で走る（40km/h 程度より上に加速せず惰行を続け、30km/h 程度まで落ちたら力行し直す）。
- 乖離が −45〜0秒で、駅接近時（駅まで600m 以内）: **30〜40km/h 程度出ていれば加速しなくてよい**（惰行でそのまま駅に入る。
  v_std より遅いこと・遅れていること・惰行だけでは駅に届かないことを理由に減点しない）。30km/h を切ったら 30〜40km/h まで力行する。
  40km/h より速ければ加速しない。
- 乖離が正（後ろが詰まっている）・後続がいない・駅まで600m より遠いときは、この節は使わない（遅れずに走る）。
当てはまる場合と値は、状況欄の「この状態に当てはまる規則（算出済み）」に「先行が発車したあとの加速（後続列車を考える）」として示す（値は確定）。
"""
_REACCEL_ANCHOR = "止まっている・5km/h未満から動き出すときは「先行の発車で信号が開通した直後の再加速」（確定値）に従う。\n"
_REACCEL_ADD = ("**ただし、後続がいて乖離が負（加速すると後続との間隔が開く）なら、この節の目安は使わず、"
                "「先行が発車したあとの加速（後続列車を考える）」の節に従う**（状況欄にはその行だけが示される）。\n")
_STEP1_D2_TAIL = "現示回避速度の表・惰行到達可能性による減点・減速しすぎより優先する。即reward0.0ルール・信号現示・ノコギリ運転の上限はそのまま当てる）\n"
_STEP1_D4B_TAIL = ("現示回避速度の表・惰行到達可能性による減点・減速しすぎより優先する。即reward0.0ルール・信号現示・ノコギリ運転の上限はそのまま当てる。\n"
                   "        この行が示されていない局面には関係しない。「ノコギリ運転の上限は当てない」と示された局面〔先行が停車を延ばしたあと発車した直後など〕はそれに従う）\n"
                   "        同じく、状況欄に「先行が発車したあとの加速（後続列車を考える）」が示されていれば、そこに示された値で確定する\n"
                   "        （「先行が停車を延ばしたあと発車した直後」の目安・運転モードの表・前詰まりの目安・遅延回復の判定・惰行到達可能性による減点・減速しすぎより優先する。\n"
                   "        即reward0.0ルール・信号現示・ノコギリ運転の上限はそのまま当てる）\n")


def _vals_txt(vals):
    return f"力行 {vals['力行']:.2f}・惰行 {vals['惰行']:.2f}・制動 {vals['制動']:.2f}"


def _pick(vals, f):
    n = str(f.get("current_notch", ""))[:2]
    return vals["力行"] if n == "力行" else (vals["惰行"] if n == "惰行" else vals["制動"])


# =============================================================================
# B・D: 駅間停車の見込み
# =============================================================================
def _sec(v):
    return "—" if v is None else f"{v:.0f}秒"


def forecast_block(f):
    if not _running(f) or f.get("forward_info", "").startswith("先行列車なし"):
        return ""
    dep_n, dep_m = _x(f, "x_fc_dep_nom"), _x(f, "x_fc_dep_max")
    st_n, st_m = _x(f, "x_fc_stop_nom", 0.0), _x(f, "x_fc_stop_max", 0.0)
    cap = _x(f, "x_fc_cap_max")
    if dep_n is None:
        return ""
    if dep_n <= 0.0:
        dep_txt = "先行は自列車の次駅を発車済み"
    else:
        dep_txt = (f"所定どおりなら **{dep_n:.0f}秒後**、突発的な遅延（最大30秒）まで延びたら **{dep_m:.0f}秒後**")
    if st_m <= 0.0:
        judge = "**延びても止められない**（先行はこの駅間の走りを妨げない）"
    elif cap is None or cap <= UNAVOIDABLE_CAP:
        judge = f"**どの速度でも止められる（避けられない）**（標準運転なら 所定 {st_n:.0f}秒・延びたら {st_m:.0f}秒）"
    else:
        arr_std, arr_cap = _x(f, "x_fc_arr_std"), _x(f, "x_fc_arr_cap_max")
        late = "" if (arr_std is None or arr_cap is None) else f"。この上限で走ると、次駅に標準運転より {arr_cap - arr_std:+.0f}秒で着く"
        judge = (f"**延びたら止められる**（標準運転なら 所定 {st_n:.0f}秒・延びたら {st_m:.0f}秒 止められる）。"
                 f"**延びても止められない速度の上限: {cap:.1f}km/h**{late}"
                 "（先行が塞いでいる分は、止まって待っても着く時刻はほとんど変わらない）")
    return ("\n\n## 駅間停車の見込み（算出済み。先行の今の位置・速度と次駅での停車の見込みから、自列車を標準運転で先に走らせた結果）\n"
            f"- 先行が自列車の次駅を発車するまでの見込み: {dep_txt}\n"
            f"- このまま標準運転（v_std に沿う）で走ると: {judge}")


INSTR_FORECAST = """
# 駅間停車の見込み（算出済み）【重要】
--------------------------------------------------
状況欄の「駅間停車の見込み」は、先行列車の今の位置・速度と次駅での停車の見込みから先行の動きを見積もり、自列車をこのまま
標準運転（v_std に沿う）で走らせたときに、停止限界（先行の先頭から70m手前）で止められるかを先に計算した結果である。
- 先行の次駅での停車は、所定（30秒。先行が30秒以上遅れていれば45秒）のほか、乗降の延びなどの突発的な遅延で最大30秒延びる（60秒）ことがある。
  **駅間停車は極力避けるので、延びた場合の見込みで判断する。**
- 「延びたら止められる」: 止められない速度の上限（算出済み）を超える力行は減点し、上限へ向けて惰行で速度を落とす操作を高く評価する
  （惰行だけでは上限まで落とせず止められるときは、制動で落とす）。上限の近くでは、各ノッチを5秒以上保って惰行と力行を往復するのが正しい。
  上限より大きく遅いまま惰行を続けるのは遅れを無駄に増やす。
- 「延びても止められない」: 先行はこの駅間の走りを妨げない。駅間停車を理由に速度を落とすことは減点し、運転モードの規則
  （通常運転なら v_std への追従）で評価する。
- 「どの速度でも止められる（避けられない）」: 惰行で速度を落としながら停止限界へ近づく。惰行では届かずに止まってしまうなら、
  20km/h 程度まで力行してよい。
- この見込みは現示回避速度より正確である（現示回避速度は、先行の発車後の加速を遅く見積もり、まだ走っている先行も駅に止まっているとみなすので、
  止められない場面でも低く出る）。**駅間停車の判断にはこの見込みを使い、現示回避速度は使わない。**
- 当てはまる値は、状況欄の「この状態に当てはまる規則（算出済み）」に示す。
"""

INSTR_D2_EXTRA = """この帯で走っているときは、v_std より遅いこと・惰行だけでは駅に届かないことを理由に減点しない（帯の下端で力行し直すので駅間では止まらない）。
上限を超えていて惰行だけでは上限まで落とせないときの制動は過剰ではない（駅間で止められるより良い）。
"""

INSTR_D_BAND = """
## 先行が近いとき（団子運転）の速度の保ち方
「延びたら止められる」ときは、**50km/h 程度（止められない速度の上限がそれより低ければ上限）まで加速し、30km/h 程度
（上限−5km/h の方が低ければその値）まで惰行で落ちたら力行し直す**。各ノッチは5秒以上保つ（ノコギリ運転にしない）。
先行が次駅を発車したら標準運転曲線に沿う。先行が発車しても、後続が遅れていて間隔が空いている（乖離が負）なら、惰行を続ける
（30km/h 程度まで落ちたら力行し直す）。
"""


def forecast_rule(f, variant):
    """B・D の「駅間停車の見込みの判定」の行（当てはまらなければ None）。(行, 値)。"""
    if not _running(f) or str(f.get("phase", "")).startswith(("次駅への減速", "駅停車完了")):
        return None
    if RR.waiting_at_limit(f) or RR.restart_after_clear(f):
        return None
    dep_n = _x(f, "x_fc_dep_nom")
    if dep_n is None:
        return None
    st_m = _x(f, "x_fc_stop_max", 0.0)
    cap = _x(f, "x_fc_cap_max")
    blocking = dep_n > 0.0
    if variant in ("D", "D3a", "D4", "D4b", "D4c", "D4d") and not blocking:
        hdev = _x(f, "headway_deviation", 0.0)
        has_b = "後続列車なし" not in str(f.get("backward_info", ""))
        top = U_TOP if variant == "D" else B3_TOP_ADOPTED
        if has_b and hdev <= -CFG.SPACING_DEVIATION_S and (_x(f, "x_dango", 0.0) >= 0.5 or variant != "D"):
            case, vals = band_case(f, U_LOW, top, "先行は発車したが後続が遅れて間隔が空いている・惰行を続ける帯")
            return case, vals
        if variant in ("D4", "D4b", "D4c", "D4d"):
            return approach_rule(f)
        return None
    if not blocking or st_m <= 0.0:
        return None
    if cap is None or cap <= UNAVOIDABLE_CAP:
        return approach_case(f, "どの速度でも止められる見込み")
    coast_ok = _x(f, "x_fc_coast_ok_max", 1.0) >= 0.5
    if variant == "B":
        return band_case(f, max(cap - 5.0, 5.0), cap, "延びたら止められる・止められない速度の上限の帯", coast_ok)
    top = min(U_TOP, cap)
    low = max(min(U_LOW, top - 5.0), 5.0)
    return band_case(f, low, top, "延びたら止められる・団子運転の帯（上端は止められない速度の上限まで）", coast_ok)


# =============================================================================
# C: 利用者の場合分け（団子運転）
# =============================================================================
INSTR_C = """
# 先行が近いとき（団子運転）の走り方【重要】
--------------------------------------------------
先行が遅れて自列車のすぐ前を遅く走っているとき（団子運転）は、標準運転曲線にこだわらず、次のように走るのが正しい。
- **B1** 50km/h 程度まで加速する。先行が次駅で標準停車（30秒）の内に発車しそうなら、その速度を保つ（30km/h 程度に落ちたら加速する）。
- **B2** 先行が次駅を発車したら、標準運転曲線に沿って加速する（駅の制動曲線に当たる5秒前には惰行する）。
- **B3** ただし、先行が発車しても、後続が遅れていて間隔が空いている（乖離が負）なら、引き続き惰行する（速度が落ちすぎたら再力行）。
- **B4** 先行が標準停車時間を超えて止まり、今の速度では CBTC の制動曲線に当たる恐れがあるなら、惰行して 20〜30km/h でゆっくり近づく。
- **B5** 先行が標準停車を5秒超えたら、ドアの再開閉で追加20秒ほどかかることが多い。これを目安に先行の発車を見込み、走るべき速度に反映する
  （状況欄の「追加20秒の見込みで止められない速度の上限」）。
- **B6** 先行がその追加20秒より長く止まっているなら、惰行し続けて停止限界まで近づく。途中で止まりそうなら 20km/h 程度まで加速する。
- いずれもノコギリ運転（5秒未満の往復）は許されない。
当てはまる場合と値は、状況欄の「この状態に当てはまる規則（算出済み）」に示す。
"""


def user_case(f):
    """C の場合分け。(局面の名前, 値) か、標準運転曲線に沿う局面なら ("B2", None)。当てはまらなければ None。"""
    if not _running(f) or str(f.get("phase", "")).startswith(("次駅への減速", "駅停車完了")):
        return None
    if RR.waiting_at_limit(f) or RR.restart_after_clear(f):
        return None
    dep_n = _x(f, "x_fc_dep_nom")
    if dep_n is None:
        return None
    dango = _x(f, "x_dango_user", 0.0) >= 0.5
    if dep_n <= 0.0:
        hdev = _x(f, "headway_deviation", 0.0)
        if dango and "後続列車なし" not in str(f.get("backward_info", "")) and hdev <= -CFG.SPACING_DEVIATION_S:
            return band_case(f, U_LOW, U_TOP, "B3 先行は発車したが後続が遅れて間隔が空いている・惰行を続ける帯")
        if dango:
            return "B2", None
        return None
    if not dango:
        return None
    el = _x(f, "forward_dwell_elapsed", 0.0)
    over = el - CFG.STD_DWELL
    if el <= 0.0 or over <= 0.0:
        return band_case(f, U_LOW, U_TOP, "B1 先行は標準停車の内・50km/h 程度を保つ帯")
    if over <= 25.0:
        cap = _x(f, "x_fc_cap_user")
        speed = float(f.get("current_speed") or 0.0)
        if cap is not None and speed > cap:
            return band_case(f, U_CRAWL_LOW, U_CRAWL_TOP, f"B4 先行が標準停車を超えて止まり今の速度では止められる（追加20秒の見込みで上限 {cap:.1f}km/h）・20〜30km/h で這う帯")
        top = min(U_TOP, cap) if cap is not None else U_TOP
        low = max(min(U_LOW, top - 5.0), 5.0)
        return band_case(f, low, top, "B5 先行が標準停車を超えた・追加20秒の見込みで決めた帯")
    return approach_case(f, "B6 先行が追加20秒を超えて止まっている")


# =============================================================================
# 状況欄・本文の組み立て
# =============================================================================
_STEP1_ANCHOR = "        同じく、状況欄に「先行が停車を延ばしたあと発車した直後」が示されていれば、そこに示された値で確定する\n"
_SECTION_ANCHOR = "# 駅間停車防止モードの評価基準（mode = \"anti_mid_stop\" の場合のみ適用）\n"
_NOTCH_ANCHOR = "（継続時間: {holding}） \n"     # 使わない（下で行を作り直す）


def system_instruction(variant):
    s = PY.SYSTEM_INSTRUCTION
    if variant == "K0":
        return s
    add = ""
    if variant in ("A", "D", "D2"):
        add += INSTR_A
    if variant in ("B", "D", "D2"):
        add += INSTR_FORECAST
    if variant in ("D", "D2"):
        add += INSTR_D_BAND
    if variant == "D2":
        add += INSTR_D2_EXTRA
    if variant == "C":
        add += INSTR_C
    s = _replace_once(s, _SECTION_ANCHOR, add.lstrip("\n") + "\n--------------------------------------------------\n" + _SECTION_ANCHOR, "駅間停車防止の節の前")
    if variant in ("B", "C", "D", "D2"):
        what = "「先行が近いとき（団子運転）の判定」" if variant == "C" else "「駅間停車の見込みの判定」"
        s = _replace_once(s, _STEP1_ANCHOR, _STEP1_ANCHOR
                          + f"        同じく、状況欄に{what}が示されていれば、そこに示された値で確定する（運転モードの表・前詰まりの目安・遅延回復の判定・\n"
                            "        現示回避速度の表・惰行到達可能性による減点・減速しすぎより優先する。即reward0.0ルール・信号現示・ノコギリ運転の上限はそのまま当てる）\n",
                          "Step1 の確定値の並び")
    return s


def _d2_note(case):
    if "制動で落とす" in case:
        return D2_NOTE["制動"]
    if "上端以上" in case:
        return D2_NOTE["上端以上"]
    if "下端より遅い" in case:
        return D2_NOTE["下端"]
    if "惰行している途中" in case:
        return D2_NOTE["惰行途中"]
    if "加速している途中" in case:
        return D2_NOTE["加速途中"]
    return ""


def _departed_line(f, variant):
    """D4b: 先行が次駅を発車したあとの、後続を考えた加速の行か（v13 の行の代わりに出す）。"""
    return variant in ("D4b", "D4c", "D4d") and (_x(f, "x_fc_dep_nom", 1.0) or 0.0) <= 0.0


def _variant_rule_line(f, variant):
    if variant in ("D2", "D3a", "D4", "D4b", "D4c", "D4d"):
        r = forecast_rule(f, "D" if variant == "D2" else variant)
        if r is None:
            return ""
        case, vals = r
        head, excl = (D4B_LABEL, D4B_EXCLUDE) if _departed_line(f, variant) else ("駅間停車の見込みの判定", D2_EXCLUDE)
        return (f"- **{head}（{excl}）**: {case}{_d2_note(case)} → **{_vals_txt(vals)}**"
                f"（この行の操作は {str(f.get('current_notch', ''))[:2]}・値は {_pick(vals, f):.2f}）")
    if variant in ("B", "D"):
        r = forecast_rule(f, variant)
        head = "駅間停車の見込みの判定"
    elif variant == "C":
        r = user_case(f)
        head = "先行が近いとき（団子運転）の判定"
    else:
        return ""
    if r is None:
        return ""
    case, vals = r
    if vals is None:
        return (f"- **{head}（算出済み）**: {case}（先行は次駅を発車した。標準運転曲線に沿って加速する局面。"
                "通常運転の規則で評価する。駅の制動曲線に当たる5秒前からの力行は減点する）")
    return (f"- **{head}（算出済み・確定。運転モードの表・前詰まりの目安・遅延回復の判定・現示回避速度・惰行到達可能性による減点・"
            f"減速しすぎは使わない）**: {case} → **{_vals_txt(vals)}**（この行の操作は {str(f.get('current_notch', ''))[:2]}・値は {_pick(vals, f):.2f}）")


def build_current_status(f, variant):
    s = PY.build_current_status(f)
    if variant == "K0" or not _running(f):
        return s
    if variant in ("B", "C", "D", "D2", "D3a", "D4", "D4b", "D4c", "D4d"):
        line = _variant_rule_line(f, variant)
        if line:
            rb = PY._rules_block(f)
            if rb:
                new_rb = rb + "\n  " + line
                if _departed_line(f, variant):
                    # D4b: v13 の「停車延長後の発車直後」の確定値の行は出さない（後続を考えた行と食い違う2本の確定値を並べない）
                    new_rb = "\n  ".join(x for x in new_rb.split("\n  ") if not x.startswith("- **先行が停車を延ばしたあと発車した直後**"))
                s = _replace_once(s, rb, new_rb, "算出済みの規則の欄")
            else:
                s = _replace_once(s, PY._mode_block(f), PY._mode_block(f)
                                  + "\n- **この状態に当てはまる規則（算出済み。当てはまるかを判定し直さず、示された値に従うこと）**:\n  " + line,
                                  "モードの欄")
    if variant in ("A", "D", "D2", "D3a", "D4", "D4b"):
        prev = f"- **直前の運転操作**: {f['prev_notch']}"
        idx = s.find(prev)
        if idx < 0:
            raise ValueError("[変種] 「直前の運転操作」の行が見つからない")
        s = s[:idx] + notch_start_line(f).lstrip("\n") + "\n" + s[idx:]
    if variant in ("B", "D", "D2", "D3a", "D4", "D4b", "D4c", "D4d"):
        anchor = "\n\n## 停止位置\n"
        s = _replace_once(s, anchor, forecast_block(f) + anchor, "停止位置の見出し")
    return s


def build_prompt_variant(features, variant):
    missing = [k for k in PY.FEATURE_KEYS if k not in features]
    if missing:
        raise KeyError(f"プロンプトに必要なキーがありません: {missing}")
    return system_instruction(variant) + build_current_status(features, variant) + PY.OUTPUT_FORMAT


def rule_value(f, variant):
    """変種の規則が当たる行の値（当たらなければ None）。比較の参考に使う。"""
    if variant in ("B", "D", "D2", "D3", "D3a", "D4", "D4b", "D4c", "D4d"):
        r = forecast_rule(f, "D" if variant in ("D2", "D3") else variant)
    elif variant == "C":
        r = user_case(f)
    else:
        return None
    if r is None or r[1] is None:
        return None
    return _pick(r[1], f)


# =============================================================================
# D3: 現示回避速度を見込みの上限に置き換え、駅間停車防止モードを見込みで決める
# =============================================================================
D3_NAME = "止められない速度の上限"
INSTR_FORECAST_D3 = INSTR_FORECAST.replace(
    "- この見込みは現示回避速度より正確である（現示回避速度は、先行の発車後の加速を遅く見積もり、まだ走っている先行も駅に止まっているとみなすので、\n"
    "  止められない場面でも低く出る）。**駅間停車の判断にはこの見込みを使い、現示回避速度は使わない。**\n", "")
_BRAKE_ANCHOR = "**早めの惰行で速度を落とせば制動は要らない。** 惰行で足りる局面での制動は過剰である。\n"
_BRAKE_ADD = ("**ただし、駅間停車の見込みで「惰行だけでは上限まで落とせず止められる」と示されたときの制動は過剰ではない"
              "（駅間で止められるより良い）。**\n")


def _fc_state(f):
    """(先行が塞いでいるか, 延びたら止められるか, 上限)。見込みの列が無ければ None。"""
    dep_n = _x(f, "x_fc_dep_nom")
    if dep_n is None or not _running(f):
        return None
    return dep_n > 0.0, _x(f, "x_fc_stop_max", 0.0) > 0.0, _x(f, "x_fc_cap_max")


def _sub_sfs(f):
    """現示回避速度の値を、見込みの上限に置き換えた f（止められない見込みなら制限速度＝上限なし、避けられないなら「なし」）。"""
    st = _fc_state(f)
    g = dict(f)
    if st is None:
        return g
    blocking, stop, cap = st
    if not blocking or not stop:
        g["signal_free_speed"] = float(f.get("speed_limit") or 70.0)
    elif cap is None or cap <= UNAVOIDABLE_CAP:
        g["signal_free_speed"] = None
    else:
        g["signal_free_speed"] = cap
    return g


def modes_d3(f):
    """駅間停車防止モードを見込みで決めたモードの並び（RF.active_modes と同じ形）。"""
    ms = RF.active_modes(f)
    st = _fc_state(f)
    if st is None:
        return ms
    blocking, stop, cap = st
    ev_fc = (f"駅間停車の見込み: 先行の次駅での停車が延びたら、標準運転では停止限界で止められる（最大 {_x(f, 'x_fc_stop_max', 0.0):.0f}秒）"
             if blocking and stop else None)
    out = []
    for k, ja, ev in ms:
        if k == "anti_mid_stop":
            ev2 = [e for e in ev if "定時どおり走ると追いつく" not in e]
            if ev_fc:
                ev2 = [ev_fc] + ev2
            if ev2:
                out.append((k, ja, ev2))
        else:
            out.append((k, ja, ev))
    if ev_fc and not any(k == "anti_mid_stop" for k, _, _ in out):
        out.insert(0, ("anti_mid_stop", "駅間停車防止（機外停車を避けるため速度を抑える）", [ev_fc]))
    if len(out) > 1:
        out = [m for m in out if m[0] != "normal"]
    if not out:
        out = [("normal", "通常運転（標準運転曲線 v_std への追従）", [])]
    return out


def _mode_block_d3(f):
    ms = modes_d3(f)
    if len(ms) == 1:
        k, ja, ev = ms[0]
        body = f"- **運転モード（算出済み）: `{k}` = {ja}**"
        if ev:
            body += "".join(f"\n    - {e}" for e in ev)
        return body
    lines = [f"- **運転モードが {len(ms)} つ同時に成立しています。**"]
    for k, ja, ev in ms:
        lines.append(f"    **[{k}]** {ja}")
        lines += [f"      - {e}" for e in ev]
    lines.append("  （既定の優先順位は **駅間停車防止 ＞ 間隔調整 ＞ 遅延回復** だが、"
                 f"先行クリア残時間が {CFG.ANTI_MID_STOP_OVERRIDE_CLEAR_S:.0f} 秒以下（まもなく発車する見込み）なら遅延回復を、"
                 "乖離が正（後ろが詰まっている）なら間隔調整を優先してよい。）")
    lines.append("  **どれを重んじてこのノッチ操作を評価するかを、"
                 "先行・後続の状況から判断し、その1つを mode に書くこと。"
                 "判断の根拠を reason に必ず含めること。**")
    return "\n".join(lines)


def allowed_modes_d3(row):
    act = [m[0] for m in modes_d3(row)]
    if RR.backward_recovery_choice(row) and "normal" not in act:
        act.append("normal")
    return act


def _sfs_line_d3(f):
    st = _fc_state(f)
    if st is None:
        return None
    blocking, stop, cap = st
    if not blocking or not stop:
        v = "**上限なし**（先行の停車が延びても、標準運転で駅間に止められない）"
    elif cap is None or cap <= UNAVOIDABLE_CAP:
        v = "**なし（どの速度で走っても止められる・避けられない）**← 惰行で速度を落としながら停止限界へ向かう"
    else:
        v = f"**{cap:.1f} km/h**"
    return (f"- **{D3_NAME}（駅間停車防止モードの基準。算出済み）**: {v}\n"
            "  （先行の次駅での停車が最大60秒まで延びても、この速度以下で走れば駅間で止められないという上限。"
            "駅間停車防止モードの巡航ではこの付近まで速度を落とすのが最良で、大きく下回る必要はない。"
            "次駅への減速フェーズでは駅（または停止限界）に止まるための減速が優先し、この値は使わない）")


def system_instruction_d3(variant="D3"):
    s = system_instruction("D2")
    if variant in ("D3a", "D4", "D4b", "D4c", "D4d"):
        s = s.replace("先行が発車しても、後続が遅れていて間隔が空いている（乖離が負）なら、惰行を続ける\n（30km/h 程度まで落ちたら力行し直す）。",
                      "先行が発車しても、後続が遅れていて間隔が空いている（乖離が −45秒以下）なら、40km/h 程度より上に加速せず惰行を続ける\n（30km/h 程度まで落ちたら力行し直す）。")
    if variant == "D4":
        s = _replace_once(s, _SECTION_ANCHOR, INSTR_D4.lstrip("\n") + "\n" + _SECTION_ANCHOR, "駅間停車防止の節の前（D4）")
    if variant in ("D4b", "D4c", "D4d"):
        s = _replace_once(s, _SECTION_ANCHOR, INSTR_D4B.lstrip("\n") + "\n" + _SECTION_ANCHOR, "駅間停車防止の節の前（D4b）")
        s = _replace_once(s, _REACCEL_ANCHOR, _REACCEL_ANCHOR + _REACCEL_ADD, "停車延長後の発車直後の節の終わり（D4b）")
        s = _replace_once(s, _STEP1_D2_TAIL, _STEP1_D4B_TAIL, "Step1 の確定値の並び（D4b）")
    if variant in ("D4c", "D4d"):
        s = _replace_once(s, _COAST_ANCHOR, _COAST_ANCHOR + _COAST_ADD, "惰行到達可能性の節（D4c）")
    s = s.replace(INSTR_FORECAST, INSTR_FORECAST_D3)
    s = s.replace("現示回避速度", D3_NAME).replace("signal_free_speed", D3_NAME)
    s = _replace_once(s, _BRAKE_ANCHOR, _BRAKE_ANCHOR + _BRAKE_ADD, "制動は極力使わない")
    return s


def build_current_status_d3(f, variant="D3"):
    g = _sub_sfs(f)
    s = build_current_status(g, "D2" if variant == "D3" else variant)   # 見込みの欄・惰行を始めた速度・確定値の行（D2 の書き方）
    if _running(f) and _fc_state(f) is not None:
        s = _replace_once(s, PY._mode_block(g), _mode_block_d3(g), "モードの欄")
        start = s.find("- **現示回避速度（signal_free_speed、駅間停車防止モードの基準）**:")
        end_mark = "間隔調整のためにこれより低い速度で走るのは正しい）"
        end = s.find(end_mark, start)
        if start < 0 or end < 0:
            raise ValueError("[変種D3] 現示回避速度の行が見つからない")
        s = s[:start] + _sfs_line_d3(f) + s[end + len(end_mark):]
    if variant in ("D4c", "D4d") and _departed_line(f, variant) and forecast_rule(f, variant) is not None:
        s = _rewrite_for_departed(s)
    if variant == "D4d" and _approach_spacing(f):
        # D4d: 利用者の目安が当たる局面は、モードを間隔調整だけにする（遅れを取り戻すかの判断の欄も出さない）
        s = _replace_once(s, _mode_block_d3(g), _mode_block_d4d(f), "モードの欄（D4d）")
        rb = PY._recovery_backward_block(g)
        if rb:
            s = _replace_once(s, rb, "", "遅れを取り戻すかの判断の欄（D4d）")
        dev = _x(f, "headway_deviation", 0.0)
        old = f"→ 標準どおり（乖離 {abs(dev):.0f} 秒 ＜ {CFG.SPACING_DEVIATION_S:.0f} 秒）"
        if old in s:
            s = _replace_once(s, old, (f"→ 乖離は {CFG.SPACING_DEVIATION_S:.0f} 秒より小さいが、先行は次駅を発車済みで駅接近時（駅まで{APPROACH_M:.0f}m 以内）。"
                                       "**加速して早く着くと後続との間隔が開く（前が詰まり後ろが開いている側）ので、間隔調整の局面**"),
                              "列車間隔の乖離の行（D4d）")
    return s.replace("現示回避速度", D3_NAME).replace("signal_free_speed", D3_NAME)


# D4c: 後続を考えた目安の行が当たる状態では、状況欄の v_std との差・惰行到達可能性を目安と食い違わない書き方にする
# （10/30 の D4b の試験で、確定値の行を1本にしても、LLM は「v_std より遅い」「惰行を続けると駅間停車する」で惰行を0.2にした）
_COAST_ANCHOR = "  **この状態での惰行は減点**（0.1〜0.3）。**力行で速度を確保するのが正しい。**\n"
_COAST_ADD = ("  ただし、状況欄に「先行が発車したあとの加速（後続列車を考える）」が示された局面では、30km/h 程度まで落ちたら力行し直すので\n"
              "  駅間では止まらない。届かないことを理由に惰行を減点しない。\n")
_VSTD_DIFF_END = "。正＝標準より速い）"
_VSTD_DIFF_ADD = "。正＝標準より速い。**この局面では後続との間隔を開かないために v_std より遅く走るのが正しい。遅いことを理由に減点しない**）"
_COAST_NG = "- このまま惰行を続けて次駅の制動開始点に届くか: **届かない（惰行を続けると駅間停車する）**"
_COAST_NG_NEW = ("- このまま惰行を続けて次駅の制動開始点に届くか: 届かない（惰行だけでは途中で速度が落ちきる）。"
                 "**ただしこの局面では 30km/h 程度まで落ちたら力行し直す（「先行が発車したあとの加速」の規則）ので、駅間では止まらない。"
                 "届かないことを理由に惰行を減点しない**")


def _approach_spacing(f):
    """D4d: 利用者の目安（乖離 −45〜0秒・駅600m以内・先行は発車済み・後続あり・巡航）が当たる局面か。"""
    if approach_rule(f) is None:
        return False
    return _x(f, "headway_deviation", 0.0) > -CFG.SPACING_DEVIATION_S


def _mode_block_d4d(f):
    dev = _x(f, "headway_deviation", 0.0)
    dist = _x(f, "dist_to_next_station", 0.0)
    return ("- **運転モード（算出済み）: `spacing` = 間隔調整（前後の車間を均す）**\n"
            f"    - 先行は次駅を発車済みで、後続がいて乖離が負（{dev:+.0f}秒＝前が詰まり後ろが開いている側）。駅まで {dist:.0f}m（駅接近時）。"
            "加速して早く着くほど後続との間隔が開く")


def allowed_modes_d4d(row):
    if _running(row) and _approach_spacing(row):
        return ["spacing"]
    return allowed_modes_d3(row)


def _rewrite_for_departed(s):
    s = _replace_once(s, _VSTD_DIFF_END, _VSTD_DIFF_ADD, "v_std との差の行（D4c）")
    if _COAST_NG in s:
        s = _replace_once(s, _COAST_NG, _COAST_NG_NEW, "惰行到達可能性（D4c）")
        i = s.find("\n- 惰行を続けたときに制動開始点に達する速度:")
        if i >= 0:
            j = s.find("\n", i + 1)
            s = s[:i] + s[j:]
    return s


def get(variant):
    if variant not in VARIANTS:
        raise ValueError(f"変種は {VARIANTS} のどれか: {variant!r}")
    if variant == "K0":
        return PY
    if variant in ("D3", "D3a", "D4", "D4b", "D4c", "D4d"):
        si = system_instruction_d3(variant)
        return types.SimpleNamespace(
            NAME=variant, DESCRIPTION=DESCRIPTIONS[variant], PROMPT_VERSION=f"{PY.PROMPT_VERSION}-slowfwd-{variant}",
            SYSTEM_MESSAGE=PY.SYSTEM_MESSAGE, MODES=PY.MODES, CHECK_KEYS=PY.CHECK_KEYS, FEATURE_KEYS=PY.FEATURE_KEYS,
            SYSTEM_INSTRUCTION=si, OUTPUT_FORMAT=PY.OUTPUT_FORMAT,
            build_current_status=lambda f, v=variant: build_current_status_d3(f, v),
            build_prompt=lambda f, v=variant, si=si: si + build_current_status_d3(f, v) + PY.OUTPUT_FORMAT,
            allowed_modes=(allowed_modes_d4d if variant == "D4d" else allowed_modes_d3),
        )
    return types.SimpleNamespace(
        NAME=variant, DESCRIPTION=DESCRIPTIONS[variant], PROMPT_VERSION=f"{PY.PROMPT_VERSION}-slowfwd-{variant}",
        SYSTEM_MESSAGE=PY.SYSTEM_MESSAGE, MODES=PY.MODES, CHECK_KEYS=PY.CHECK_KEYS, FEATURE_KEYS=PY.FEATURE_KEYS,
        SYSTEM_INSTRUCTION=system_instruction(variant), OUTPUT_FORMAT=PY.OUTPUT_FORMAT,
        build_current_status=lambda f, v=variant: build_current_status(f, v),
        build_prompt=lambda f, v=variant: build_prompt_variant(f, v),
        allowed_modes=PY.allowed_modes,
    )
