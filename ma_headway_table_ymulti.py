# -*- coding: utf-8 -*-
"""
**マルチのシミュレータの列車間隔の標準表**（2026-11-26・利用者の判断「案A: マルチのシミュレータだけ、全列車が定時なら偏り0になる表で補正する」・
設計図 `docs_マルチエージェント_設計.md` §18.7）。

【なぜ要るか】
乖離 headway_deviation ＝（H_f − H_b）− 標準 の「標準」は、本体の表（headway_table_ymulti）では**単独版の場面**
（先行＝走行表〔惰行65km/h〕・後続＝後続モデル・間隔120秒）で作ってある。5駅の先行の走行表は蚕桑→鮎貝の下りで速く、
鮎貝に49秒・四季の郷に58秒早く着くので、マルチのシミュレータで全列車が標準運転・定時で走っても、乖離が
区間0〜3で +26／+13／−15／−76秒（120秒間隔）になる。区間3 では A〜D が区間の間ずっと間隔調整モードになり、
遅れが後ろの列車へ広がり、最後尾の手前（D→E）の到着間隔が短くなっていた（設計図 §18.5c）。

さらに H_f・H_b は「距離 ÷ 区間の平均速度」に後続の停車の残り・途中の駅の標準停車を足した値なので、標準の偏りは
  ・運転間隔で変わる（定時の 90秒と120秒で、同じ位置でも最大で ±35〜49秒違う）
  ・停車中も動く（定時で30秒止まる間に約60秒動く。先行は離れ、後続は近づくため）。
そこで、**運転間隔ごと・停車中は停車してからの秒ごと**の表にする。

【表の作り方】
マルチのシミュレータで、間隔 H の5本を全列車 標準運転・定時（乱れなし。先頭の前は標準運転の先行）で走らせ、
後続のいる列車（A〜D）の1歩ごとの H_f − H_b を記録する。
  走行中: 区間 × 位置（1秒ごとの点。列車どうしの中央値。引くときは位置で線形補間）
  停車中: 区間（＝止まっている駅。羽前成田＝0）× 停車してからの秒（1秒ごと。標準停車を過ぎたら最後の値のまま＝
          延びた分だけ「後ろが詰まっている」が乖離に出る）
H は 90〜360秒を15秒ごと（H_GRID）。引くときは H で線形補間し、範囲の外は端の表を使う。

【引き方（train_agent_env_ymulti.TrainAgentEnv._build_raw_state）】
  乖離 ＝（H_f − H_b）− 標準(H, 区間, 位置か停車の秒)   ／ headway_std_imbalance も同じ標準に置き換える
  H は列車ごとの予定の間隔＝（前の列車との間隔＋後ろの列車との間隔）÷ 2（ダイヤの羽前成田の発車の差。先頭の前の走行表の先行は
  実際に羽前成田を出た時刻。multi_train_sim_ymulti.planned_spacing）。等間隔・定時なら0、間隔が不揃いなら
  （M5_10 の 90・150秒の交互）前後の差が乖離に出る（今までどおり「そろえる」向きに働く）。
単独版の環境・学習データ・報酬NN・本体の表は変えない（使うのはマルチのシミュレータの中だけ）。

表の作成:  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python ma_headway_table_ymulti.py
確かめ:    YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python ma_headway_table_ymulti.py --check
"""
import argparse
import bisect
import csv
import datetime
import json
import math
import os

import config_ymulti as CFG

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "headway_table_ma_ymulti" + CFG.ROUTE_SUFFIX)
TABLE_FILE = "standard.csv"
INFO_FILE = "build_info.json"
H_GRID = list(range(90, 361, 15))      # 運転間隔[秒]（学習の 90〜120秒・テストの 90／120／300秒・M5_10 の A の 105秒を含む）
if CFG.LINE == "tozai":
    # 【2026-12-04 東西線】8時台の運転間隔140秒・詰まり始め110〜139秒・MT_10 の 110・170秒の交互（予定の間隔140秒）・走行表の先行の出発間隔を含む
    H_GRID = list(range(80, 301, 10))
SPIKE_WIN = 7                          # 跳ねを除く中央値の窓（歩。前後3歩ずつ。2歩続く跳ねがあるため）
N_TRAINS = 5


def default_mode():
    """マルチのシミュレータの乖離の標準の既定: 5駅（ext5）は "ma"（この表）、今の2区間（base）は "single"（本体の表のまま・今までと同じ）。"""
    return "ma" if CFG.ROUTE in ("ext5", "tozai") else "single"      # 【2026-12-04】東西線も "ma"


def _interp(xs, ys, q):
    if q <= xs[0]:
        return ys[0]
    if q >= xs[-1]:
        return ys[-1]
    k = bisect.bisect_left(xs, q)
    x0, x1, y0, y1 = xs[k - 1], xs[k], ys[k - 1], ys[k]
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (q - x0) / (x1 - x0)


class MAHeadwayTable:
    """マルチのシミュレータの標準の偏り H_f − H_b[秒]を、運転間隔・区間・位置（停車中は停車してからの秒）で引く。"""

    def __init__(self, path=None):
        path = path or os.path.join(OUT_DIR, TABLE_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"マルチの間隔の標準表が見つかりません: {path}\n"
                f"  先に `YMULTI_ROUTE={CFG.ROUTE} CUDA_VISIBLE_DEVICES=\"\" uv run python ma_headway_table_ymulti.py` で作ってください"
                f"（本体の表のままにするなら --hw-std single）。")
        self.path = path
        tab = {}
        with open(path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                H, kind, sec = float(r["H"]), r["kind"], int(r["section"])
                tab.setdefault(H, {"run": {}, "dwell": {}})[kind].setdefault(sec, []).append((float(r["key"]), float(r["value"])))
        self.H = sorted(tab)
        self.tab = {}
        for H, kinds in tab.items():
            self.tab[H] = {}
            for kind, secs in kinds.items():
                self.tab[H][kind] = {}
                for sec, pts in secs.items():
                    pts.sort()
                    self.tab[H][kind][sec] = ([p[0] for p in pts], [p[1] for p in pts])
        info = os.path.join(os.path.dirname(path), INFO_FILE)
        self.info = json.load(open(info, encoding="utf-8")) if os.path.exists(info) else {}

    def _at(self, H, section, position, dwelling, elapsed):
        t = self.tab[H]
        if dwelling:
            s = t["dwell"].get(section)
            if s is not None:
                return _interp(s[0], s[1], elapsed)
        s = t["run"].get(section)
        if s is None:
            # 表に無い区間（起こらないはず）: 近い区間の端の値
            secs = sorted(t["run"])
            near = min(secs, key=lambda k: abs(k - section))
            s = t["run"][near]
            return s[1][0] if section > near else s[1][-1]
        return _interp(s[0], s[1], position)

    def standard(self, H, section, position, dwelling, elapsed):
        """運転間隔 H[秒]・区間・位置[km]（停車中は停車してからの秒）での、全列車が標準運転・定時のときの H_f − H_b[秒]。"""
        hs = self.H
        if H <= hs[0]:
            return self._at(hs[0], section, position, dwelling, elapsed)
        if H >= hs[-1]:
            return self._at(hs[-1], section, position, dwelling, elapsed)
        k = bisect.bisect_right(hs, H)
        h0, h1 = hs[k - 1], hs[k]
        w = (H - h0) / (h1 - h0)
        v0 = self._at(h0, section, position, dwelling, elapsed)
        if w < 1e-9:
            return v0
        return (1.0 - w) * v0 + w * self._at(h1, section, position, dwelling, elapsed)


# =============================================================================
# 表の作成と確かめ
# =============================================================================
def _scenario(H, D=None, name=None):
    import ma_scenarios_ymulti as MSC
    trains = MSC._trains(N_TRAINS, float(H)) if D is None else MSC._trains(len(D), D=D)
    return MSC._case(name or f"HW{H:g}", f"{len(trains)}本・{H:g}秒・乱れなし（全列車 標準運転）", trains)


def _run_std(job):
    """全列車 標準運転で1本走らせ、後続のいる列車の1歩ごとの記録を返す（ワーカーで動かす）。"""
    H, hw_std, D = job["H"], job["hw_std"], job.get("D")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import multi_train_sim_ymulti as MS
    import eval_ma_ymulti as E
    E._reset_approx_caches()
    sim = MS.MultiTrainSim(None, est_method="tstd", stop_mode="rough", ato_factory=E.ATODriver, hw_std=hw_std)
    scen = _scenario(H, D, job.get("name"))
    sim.setup(scen, [E.make_driver("std") for _ in scen["trains"]])
    sim.run()
    rows, trains = [], []
    for u in sim.units:
        if not isinstance(u, MS.LifeUnit):
            continue
        arr = u.event("arr", MS.LAST)
        trains.append({"H": H, "train": u.name, "fail": u.fail[1] if u.fail else "",
                       "arr_delay": (arr - u.sched_arr(MS.LAST)) if arr is not None else float("nan"),
                       "held_s": sum(r["held"] for r in u.recs), "hw_H": getattr(u, "hw_H", None),
                       "has_follower": u.follower is not None})
        if u.follower is None:
            continue
        for r in u.recs:
            # 引くときと同じく、生の状態の区間・位置・停車中か（raw_*）で分ける（着いた歩の生の状態は停車に入る前の値）
            rows.append({"H": H, "train": u.name, "T": float(r["T"]), "section": int(r["raw_sec"]), "x": float(r["raw_x"]),
                         "dw": int(r["raw_dw"]), "el": float(r["dwell_el"]), "imb": float(r["hf"]) - float(r["hb"]),
                         "hdev": float(r["hdev"]), "hdev_single": float(r["hdev_single"])})
    return {"H": H, "rows": rows, "trains": trains}


def _aggregate(rows):
    """1つの H の記録から表の行を作る。

    走行中: 区間ごとに、点の多い列車の1秒ごとの位置を基準にし、後続のいる各列車の値をその位置で補間した中央値（spread は列車どうしの差）。
            5m ごとにまとめると、発車・到着の前後（速度が低く同じ5m に何秒も入る）で1つの刻みの中の値が最大28秒動くため、まとめない。
    停車中: 区間（＝止まっている駅）× 停車してからの秒（1秒ごと）の中央値。
    どちらも先に、列車ごとに時刻の順で前後3歩ずつ（SPIKE_WIN＝7点）の中央値をとり、1〜2歩だけの跳ねを除く: 前後の列車の状態が
    切り替わる歩（後ろの列車が羽前成田で運転者に替わる歩・後ろの列車が駅に着く2歩・自列車が駅に着いた歩など）で H_f − H_b が
    約±29秒跳ねる（補正の前からの、生の状態の性質）。
    跳ねる位置は運転間隔・遅れで動くので、表に残すと、表と表の間の運転間隔や遅れた列車で、ずれた位置に逆向きの跳ねを作るため。"""
    import numpy as np
    import pandas as pd
    d = pd.DataFrame(rows).sort_values(["train", "T"]).reset_index(drop=True)
    sm = []
    for _nm, g in d.groupby("train", sort=False):
        sm.append(g.imb.rolling(SPIKE_WIN, center=True, min_periods=1).median())
    d["imb_raw"] = d["imb"]
    d["imb"] = pd.concat(sm).sort_index()
    out = []
    run = d[d.dw == 0]
    for sec, g in run.groupby("section"):
        per = {}
        for nm, gt in g.groupby("train"):
            gt = gt.sort_values("x").drop_duplicates("x", keep="first")
            per[nm] = (gt.x.to_numpy(), gt.imb.to_numpy())
        ref = max(per, key=lambda k: len(per[k][0]))
        xs = per[ref][0]
        vals = np.vstack([np.interp(xs, px, pv) for px, pv in per.values()])
        med = np.median(vals, axis=0)
        spr = vals.max(axis=0) - vals.min(axis=0)
        for x, v, sp in zip(xs, med, spr):
            out.append({"kind": "run", "section": int(sec), "key": float(x), "value": float(v), "n": len(per), "spread": float(sp)})
    dw = d[d.dw == 1].copy()
    dw["k"] = dw.el.round().astype(int)
    for (sec, k), g in dw.groupby(["section", "k"]):
        out.append({"kind": "dwell", "section": int(sec), "key": float(k), "value": float(g.imb.median()),
                    "n": int(len(g)), "spread": float(g.imb.max() - g.imb.min())})
    return out


def _count_spikes(rows):
    import pandas as pd
    d = pd.DataFrame(rows).sort_values(["train", "T"])
    n = 0
    for _nm, g in d.groupby("train"):
        m = g.imb.rolling(SPIKE_WIN, center=True, min_periods=1).median()
        n += int(((g.imb - m).abs() > 5.0).sum())
    return n


def build(workers=10):
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = [{"H": float(H), "hw_std": "single"} for H in H_GRID]
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
        res = list(ex.map(_run_std, jobs))
    table, trains = [], []
    n_spk = 0
    for r in sorted(res, key=lambda z: z["H"]):
        n_spk += _count_spikes(r["rows"])
        for row in _aggregate(r["rows"]):
            row["H"] = r["H"]
            table.append(row)
        trains += r["trains"]
    tdf = pd.DataFrame(table)[["H", "kind", "section", "key", "value", "n", "spread"]]
    path = os.path.join(OUT_DIR, TABLE_FILE)
    tdf.to_csv(path, index=False, encoding="utf-8", float_format="%.6f")
    trd = pd.DataFrame(trains)
    trd.to_csv(os.path.join(OUT_DIR, "build_trains.csv"), index=False, encoding="utf-8-sig")
    info = {"作成": datetime.datetime.now().isoformat(timespec="seconds"), "route": CFG.ROUTE, "H_grid": H_GRID,
            "n_trains": N_TRAINS,
            "how": "マルチのシミュレータで全列車 標準運転・定時（乱れなし・先頭の前は標準運転の先行）・後続のいる列車の H_f − H_b の中央値",
            "max_spread_run_s": float(tdf[tdf.kind == "run"].spread.max()),
            "max_spread_dwell_s": float(tdf[tdf.kind == "dwell"].spread.max()),
            "spikes_removed": int(n_spk),
            "fails": int((trd.fail != "").sum()), "held_s_total": int(trd.held_s.sum()),
            "arr_delay_absmax_s": float(trd.arr_delay.abs().max())}
    json.dump(info, open(os.path.join(OUT_DIR, INFO_FILE), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[表] {path}（{len(tdf)} 行・H {H_GRID[0]}〜{H_GRID[-1]}秒）")
    print(f"  標準運転の5本: 失敗 {info['fails']}・信号に抑えられた歩 {info['held_s_total']}・終着の遅れの最大 {info['arr_delay_absmax_s']:.1f}秒")
    print(f"  同じ位置での列車どうしの違い（最大）: 走行中 {info['max_spread_run_s']:.1f}秒・停車中 {info['max_spread_dwell_s']:.1f}秒"
          f"（H 345・360秒の終着の手前は、前の列車との間隔が上限600秒に当たり列車で違う）")
    print(f"  除いた跳ね（前後3歩ずつの中央値との差が5秒超）: {info['spikes_removed']} 歩（全 H・全列車）")
    names = [CFG.STATION_NAMES_JA[i] for i in CFG.STATION_INDICES]
    for H in (90.0, 120.0, 300.0):
        if H not in set(tdf.H):
            continue
        s = tdf[tdf.H == H]
        run = s[s.kind == "run"].groupby("section").value.agg(["min", "median", "max"]).round(0)
        dw = s[s.kind == "dwell"].groupby("section").value.agg(["first", "last"]).round(0)
        print(f"  H={H:.0f}秒 走行中の標準 H_f−H_b（区間: 最小／中央／最大）: "
              + "  ".join(f"{k}: {int(v['min']):+d}/{int(v['median']):+d}/{int(v['max']):+d}" for k, v in run.iterrows()))
        print(f"           停車中（駅: 着いた直後 → 発車のとき）: "
              + "  ".join(f"{names[k]}: {int(v['first']):+d}→{int(v['last']):+d}" for k, v in dw.iterrows() if k < len(names)))
    return path


def check(workers=10):
    """全列車 標準運転・定時で、補正した乖離が0付近になるか（表の H と、表の間の H）・不揃いの間隔（M5_10）で前後の差が出るかを見る。"""
    from concurrent.futures import ProcessPoolExecutor
    import numpy as np
    import pandas as pd
    if CFG.LINE == "tozai":        # 【2026-12-04 東西線】
        jobs = [{"H": float(H), "hw_std": "ma"} for H in (110, 115, 125, 140, 145, 200, 300)]
        jobs.append({"H": 140.0, "hw_std": "ma", "D": [0.0, 110.0, 280.0, 390.0, 560.0], "name": "MT_10型"})
        if getattr(CFG, "TOZAI_TT", "8") == "7":
            # 【2026-12-17】7時台の型: 7時台の東陽町の発車間隔（135〜215秒）と hikaku の5本（B650T〜B641SR: 150・190・175・155秒）
            jobs = [{"H": float(H), "hw_std": "ma"} for H in (135, 145, 150, 155, 175, 190, 215, 300)]
            jobs.append({"H": 167.5, "hw_std": "ma", "D": [0.0, 150.0, 340.0, 515.0, 670.0], "name": "hikaku型（7時台 B650T〜B641SR）"})
    else:
        jobs = [{"H": float(H), "hw_std": "ma"} for H in (90, 100, 105, 112, 120, 135, 200, 300)]
        jobs.append({"H": 120.0, "hw_std": "ma", "D": [0.0, 90.0, 240.0, 330.0, 480.0], "name": "M5_10型"})
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:
        res = list(ex.map(_run_std, jobs))
    print("=== 確かめ: 全列車 標準運転・定時の乖離[秒]（後続のいる列車の全歩。補正後 hdev ／ 本体の表 hdev_single）===")
    for job, r in zip(jobs, res):
        d = pd.DataFrame(r["rows"])
        tr = pd.DataFrame(r["trains"])
        if job.get("D"):
            print(f"\n{job['name']}（ダイヤ {job['D']}・列車ごとの予定の間隔 {tr.hw_H.tolist()}）: 列車ごとの走行中の乖離の中央値（補正後／本体の表）")
            run = d[d.dw == 0]
            for nm, g in run.groupby("train"):
                print(f"  {nm}: {g.hdev.median():+6.1f} ／ {g.hdev_single.median():+6.1f}")
            continue
        a, s = d.hdev.abs(), d.hdev_single.abs()
        d = d.sort_values(["train", "T"])
        a, s = d.hdev.abs(), d.hdev_single.abs()
        spk = (d.imb - d.groupby("train").imb.transform(lambda v: v.rolling(SPIKE_WIN, center=True, min_periods=1).median())).abs() > 5.0
        on_grid = "表の H" if job["H"] in H_GRID else "表の間"
        by_sec = d[d.dw == 0].groupby("section").hdev_single.median().round(0).astype(int).tolist()
        print(f"  H={job['H']:5.0f}（{on_grid}）: 補正後 |乖離| 中央 {a.median():4.1f}・95% {np.percentile(a, 95):4.1f}・最大 {a.max():5.1f}"
              f" ／ 本体の表 |乖離| 中央 {s.median():4.1f}・95% {np.percentile(s, 95):5.1f}・最大 {s.max():5.1f}"
              f"（本体の表の走行中の区間ごとの中央 {by_sec}）・|乖離|≥45秒の歩 {int((a >= 45).sum())} ／ {int((s >= 45).sum())}"
              f"・跳ねの歩を除いた補正後の最大 {a[~spk].max():4.1f}（跳ね {int(spk.sum())} 歩）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="マルチのシミュレータの列車間隔の標準表（作成・確かめ）")
    ap.add_argument("--check", action="store_true", help="作った表で、全列車 標準運転・定時の乖離が0付近になるかを見る")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if a.check:
        check(a.workers)
    else:
        print(f"マルチの間隔の標準表を作ります（路線 {CFG.ROUTE}・{N_TRAINS}本・全列車 標準運転・定時・H {H_GRID}）")
        build(a.workers)
