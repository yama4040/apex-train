# -*- coding: utf-8 -*-
"""
東西線の標準運転曲線を、運転パターンを仮定しない**動的計画法（DP）**で求める（2026-10-24・利用者の依頼・設計メモ §10.59）。
standard_curve_tozai.py から呼ぶ（--method）。単体でも1区間を解いて、パターン探索と比べられる。

なぜ必要か:
  standard_curve_tozai.StandardCurve3（パターン探索）は「力行 → 定速保持 → 惰行 → 制動」の形を仮定し、定速保持の速度と惰行開始点の
  2つだけを探す。門前仲町→茅場町（55km/h の現示の中に +9‰ → −35‰ → +35‰ が続く）では、この形のせいで「上り勾配で保持の速度まで
  力行 → 下り勾配で上限に当たって制動」を繰り返した（力行した分を制動で捨てる）。DP は形を仮定しないので、下り勾配で速度が戻る分を
  見込んで手前の上り勾配を惰行で越える、といった運転を自分で見つける。

解き方（後ろ向きの DP。段＝発車からの秒）:
  状態  : 位置（1m 刻み）× 速度（0.25km/h 刻み）× 今のノッチ（力行・惰行・制動）× 今のノッチを続けた秒（1〜5。5は5秒以上）
  判断  : 1秒ごと（DQN・パターン探索と同じ周期）。自分から切り替えたノッチは T_MIN（5）秒以上続ける
          （プロンプトのノコギリ運転＝直前と今のノッチがどちらも5秒未満、にしない）
  遷移  : 1秒を0.01秒刻みの列車モデル（train_multi.Vehicle.accel と同じ式）で進める。周期の途中でも、パターン探索と同じく
          ① 駅にちょうど止まる制動曲線に当たったら止まるまで制動（ここで着いたとみなし、残りは制動曲線に沿って止まるまでの秒）
          ② 現示が下がる手前の先読みの線（上限）に当たったら制動（線に沿う。この制動は最短の秒の制約を受けない）
  制約  : 上限（ATC 現示 − 余裕を先読みした線）を超えない・駅間で止まらない・締め切り D 秒までに着く
  目的  : 力行仕事 + μ × ノッチの切り替え回数（μ は切り替え1回を力行仕事に換算した重み。既定 2 kJ/t）
  再生  : 方策を、格子に丸めない位置・速度で0.01秒刻みに再生する（停止位置の誤差は数cm）。格子の丸めで標準運転時分を
          わずかに超えたら締め切り D を下げて、早く着きすぎたら上げて解き直す

用語:
  動的計画法（DP）: 終点から逆向きに「この状態から先の最小コスト」を表に埋めていき、最適な操作を全状態について一度に求める方法。
                    運転の形を仮定しないので、仮定した形の中で探すパターン探索より良い解（理論上の最適に近い解）が得られる
  方策            : 各状態（時刻・位置・速度・今のノッチ）でどのノッチを選ぶかの表

使い方:
  uv run python standard_curve_dp_tozai.py --section 2              # 門前仲町→茅場町を解いてパターン探索と比べる
  uv run python standard_curve_dp_tozai.py --section 2 --mu 0 2000 5000
"""
import argparse
import time as _time

import numpy as np

import line_config as LC
from actions_multi import ActionsMulti

NOTCHES = ("P1", "C", "B1")
P1, C, B1 = 0, 1, 2
BIG = 1e18
T_MIN = 5            # 自分から切り替えたノッチを続ける最短の秒（standard_curve_tozai.T_SLOW と同じ）
MU = 2000.0          # 切り替え1回の重み[J/t]（力行仕事に換算。2 kJ/t ≒ 門前仲町→茅場町の力行仕事の0.7%）
DX_M = 1.0           # 位置の格子[m]
DV = 0.25            # 速度の格子[km/h]
TOL_DP = 0.1         # 上限を超えてよい幅[km/h]（DP の遷移。上限の表が0.5m の階段なので、その段差より少し広く）
TOL_RUN = 0.2        # 同（再生。格子に丸めない状態が少しずれても引っかからないよう少し広く）
# 判断の刻みのずらし[秒]。判断は発車から1秒ごとだと、惰行に移る時刻も整数秒に限られ、標準運転時分に合わせられずに早く着く
# （茅場町→日本橋で1.6秒早着・力行仕事+11%）。発車の力行を φ 秒延ばしてから1秒ごとに判断する（判断どうしの間隔は1秒のまま）
PHIS = (0.0, 0.2, 0.4, 0.6, 0.8)


class TimeDP:
    """1区間の DP。sol は standard_curve_tozai.StandardCurve3（路線・車両・上限・制動曲線・標準運転時分を借りる）。"""

    def __init__(self, sol, dx_m=DX_M, dv=DV, t_min=T_MIN, tol=TOL_DP, tol_run=TOL_RUN):
        self.sol = sol
        self.veh = sol.vehicle
        self.track = sol.track
        self.x0, self.x1 = sol.x0, sol.x1
        self.dx_km = dx_m / 1000.0
        self.dv = float(dv)
        self.t_min = int(t_min)
        self.tol, self.tol_run = float(tol), float(tol_run)
        L = (self.x1 - self.x0) * 1000.0
        self.nx = int(np.floor(L / dx_m)) + 1
        self.xg = self.x0 + self.dx_km * np.arange(self.nx)
        vmax = max(sol.ceiling(x) for x in np.arange(self.x0, self.x1, 0.0005)) + 1.0
        self.nv = int(np.ceil(vmax / self.dv)) + 2
        self.vg = self.dv * np.arange(self.nv)
        self._prep_tables()
        self.trans = None

    # ------------------------------------------------------------------ 路線・車両の表（配列でまとめて引く）
    def _prep_tables(self):
        tr, s = self.track, self.sol
        self._gs = np.asarray(tr.grade_starts, float)
        self._ge = np.asarray(tr.grade_ends, float)
        self._gv = np.asarray(tr.grade_vals, float)
        self._cs = np.asarray(tr.curve_starts, float)
        self._cv = np.asarray(tr.curve_vals, float)
        self._ls = np.asarray(tr.limit_starts, float)
        self._lv = np.asarray(tr.limit_vals, float)
        self._c0, self._cdx, self._ctab = s._ceil_x0, s._ceil_dx, np.asarray(s._ceil, float)
        self._b0, self._bdx, self._btab = s._bx0, s._bdx, np.asarray(s._btab, float)
        # 制動曲線に沿って止まるまでの秒（generate_standard_curve_multi._build_brake_curve と同じ逆積分で時刻も持つ）
        h = LC.SUB_DT
        xs, ts = [self.x1], [0.0]
        x, v, t = self.x1, 0.0, 0.0
        while v < 95.0 and x > self.x0 - 0.5:
            a = self.veh.accel(ActionsMulti.braking, v, tr.grade(x), tr.curve(x))
            if a >= 0.0:
                a = -0.0001
            vp = v - a * h
            x = x - (vp / 3600.0) * h - (a / 3600.0) * (h ** 2)
            v, t = vp, t + h
            xs.append(x)
            ts.append(t)
        self._tbx, self._tbt = np.asarray(xs[::-1]), np.asarray(ts[::-1])

    def grade(self, x):
        i = np.searchsorted(self._gs, x, side="right") - 1
        ic = np.clip(i, 0, len(self._gs) - 1)
        return np.where((i >= 0) & (x <= self._ge[ic]), self._gv[ic], 0.0)

    def curve(self, x):
        if len(self._cs) == 0:
            return np.zeros_like(x)
        i = np.searchsorted(self._cs, x, side="right") - 1
        return np.where(i >= 0, self._cv[np.clip(i, 0, None)], 0.0)

    def atc(self, x):
        i = np.searchsorted(self._ls, x, side="right") - 1
        return self._lv[np.clip(i, 0, None)]

    def ceil(self, x):
        i = ((x - self._c0) / self._cdx).astype(np.int64)
        return self._ctab[np.clip(i, 0, len(self._ctab) - 1)]

    def bspd(self, x):
        i = ((x - self._b0) / self._bdx).astype(np.int64)
        out = self._btab[np.clip(i, 0, len(self._btab) - 1)]
        out = np.where(i < 0, np.inf, out)
        return np.where(i >= len(self._btab), 0.0, out)

    def tb(self, x):
        return np.interp(x, self._tbx, self._tbt)

    def force(self, v):
        veh = self.veh
        if veh._legacy:
            return np.where(v < 42.0, -1.489 * v + 92.408, np.where(v < 68.0, -0.4 * v + 46.68, -0.0963 * v + 26.0284))
        vv = np.maximum(v, 1e-9)
        return np.where(v <= veh.V1, veh.F0, np.where(v <= veh.V2, veh.F0 * veh.V1 / vv, veh.F0 * veh.V1 * veh.V2 / (vv * vv)))

    def resist(self, v):
        return self.veh.A + self.veh.B * v + self.veh.C * v * v

    def check_physics(self, n=2000, seed=0):
        """配列で引く表・加速度が、路線（track_multi）・車両（train_multi）の1点ずつの関数と一致するかを確かめる。"""
        from actions_multi import FROM_CODE
        rng = np.random.default_rng(seed)
        xs = rng.uniform(self.x0 - 0.001, self.x1 + 0.001, n)
        vs = rng.uniform(0.0, self.vg[-1], n)
        g = self.grade(xs) + self.curve(xs)
        worst = 0.0
        for k, code in enumerate(NOTCHES):
            F = self.force(vs) if k == P1 else 0.0
            acc = ((F - self.resist(vs)) - g) / LC.FACTOR_OF_INERTIA + (self.veh.DECELERATE if k == B1 else 0.0)
            ref = np.array([self.veh.accel(FROM_CODE[code], v, self.track.grade(x), self.track.curve(x)) for x, v in zip(xs, vs)])
            worst = max(worst, float(np.max(np.abs(acc - ref))))
        dc = float(np.max(np.abs(self.ceil(xs) - np.array([self.sol.ceiling(x) for x in xs]))))
        db = np.array([self.sol.brake_speed(x) for x in xs])
        bb = self.bspd(xs)
        fin = np.isfinite(db)
        dbr = float(np.max(np.abs(bb[fin] - db[fin]))) if fin.any() else 0.0
        if worst > 1e-9 or dc > 1e-9 or dbr > 1e-9 or not np.array_equal(np.isfinite(bb), fin):
            raise AssertionError(f"DP の表が路線・車両の関数と一致しません（加速度 {worst:.2e}・上限 {dc:.2e}・制動曲線 {dbr:.2e}）")
        return worst

    # ------------------------------------------------------------------ 1秒の遷移（DP と再生で共有）
    def _advance(self, x, v, nb, n_sub, tol, rows=None, t0=0.0):
        """位置 x[km]・速度 v[km/h]・ノッチ nb（同じ長さの配列）から n_sub × 0.01秒進める。

        返り値: st（0 走行中・1 制動曲線に当たった・2 実行できない）, x, v, nb（最後のノッチ）, pat（先読みの線・ATC の安全で
        制動に替わった）, e（力行仕事[J/t]）, eb（制動仕事）, tau（制動曲線に当たった秒）, xh（その位置）
        rows を渡すと（1要素のとき）0.01秒ごとの記録 (t, x, v, ノッチ, 勾配, 上限, 現示) を足す（パターン探索の記録と同じ形）。
        """
        h = LC.SUB_DT
        FI, GRAV, DEC = LC.FACTOR_OF_INERTIA, LC.GRAVITY, self.veh.DECELERATE
        n = len(x)
        x = np.array(x, float)
        v = np.array(v, float)
        nb = np.array(nb, np.int8)
        st = np.zeros(n, np.int8)
        pat = np.zeros(n, bool)
        e, eb, tau, xh = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        idx = np.arange(n)
        for s in range(n_sub):
            if idx.size == 0:
                break
            xr, vr, nr = x[idx], v[idx], nb[idx]
            # ① 制動曲線に当たった → ここで着いたとみなす（格子の状態が曲線より大きく上なら、止まり切れないので実行できない）
            bs = self.bspd(xr)
            hit = (vr >= bs - 1e-9) & (vr > 0.0)
            if hit.any():
                over = hit & (vr > bs + 0.5)
                st[idx[over]] = 2
                ok = hit & ~over
                st[idx[ok]] = 1
                tau[idx[ok]] = s * h
                xh[idx[ok]] = xr[ok]
                keep = ~hit
                idx, xr, vr, nr = idx[keep], xr[keep], vr[keep], nr[keep]
                if idx.size == 0:
                    break
            # ② 先読みの線に当たった・ATC 現示−0.5km/h に達した → 制動（パターン探索と同じ）
            cl = self.ceil(xr)
            fall = self.ceil(xr + np.maximum(vr, 10.0) / 3600.0 * 1.0) < cl - 0.3
            at = self.atc(xr)
            sw = (nr != B1) & (((vr >= cl) & fall) | (vr >= at - 0.5))
            if sw.any():
                nr = np.where(sw, np.int8(B1), nr)
                pat[idx[sw]] = True
            g = self.grade(xr)
            G = g + self.curve(xr)
            F = np.where(nr == P1, self.force(vr), 0.0)
            acc = ((F - self.resist(vr)) - G) / FI + np.where(nr == B1, DEC, 0.0)
            dxm = (vr / 3.6) * h
            e[idx] += F * GRAV * dxm
            eb[idx] += np.where(nr == B1, -DEC * FI * GRAV * dxm, 0.0)
            if rows is not None:
                rows.append((t0 + s * h, float(xr[0]), float(vr[0]), NOTCHES[int(nr[0])], float(g[0]), float(cl[0]), float(at[0])))
            vn = np.maximum(0.0, vr + acc * h)
            xn = xr + (vr / 3600.0) * h + (acc / 3600.0) * (h ** 2)
            x[idx], v[idx], nb[idx] = xn, vn, nr
            # 実行できない: 上限を超えた・駅間で止まった・駅を過ぎた
            bad = (vn > self.ceil(xn) + tol) | (vn <= 1e-9) | (xn >= self.x1)
            if bad.any():
                st[idx[bad]] = 2
                idx = idx[~bad]
        return dict(st=st, x=x, v=v, nb=nb, pat=pat, e=e, eb=eb, tau=tau, xh=xh)

    def _transitions(self):
        """格子のすべての状態から、3ノッチそれぞれで1秒進めた先を求めておく（段によらないので1回だけ）。"""
        X, V = np.meshgrid(self.xg, self.vg, indexing="ij")
        X, V = X.ravel(), V.ravel()
        valid = V <= self.ceil(X) + self.tol
        S = X.size
        self.trans = []
        for b in (P1, C, B1):
            r = self._advance(X[valid], V[valid], np.full(int(valid.sum()), b, np.int8), int(round(1.0 / LC.SUB_DT)), self.tol)
            st = np.full(S, 2, np.int8)
            st[valid] = r["st"]
            xe = np.zeros(S)
            ve = np.zeros(S)
            xe[valid], ve[valid] = r["x"], r["v"]
            ne = np.full(S, b, np.int8)
            ne[valid] = r["nb"]
            pat = np.zeros(S, bool)
            pat[valid] = r["pat"]
            e = np.zeros(S)
            e[valid] = r["e"]
            arr = np.full(S, np.inf)
            term = np.zeros(S, bool)
            term[valid] = r["st"] == 1
            tt = np.zeros(S)
            tt[valid] = r["tau"] + self.tb(r["xh"])
            arr[term] = tt[term]
            # 次の状態の格子: 位置は最も近い点、速度は線形補間（下の点 jl と重み w）
            ix = np.clip(np.rint((xe - self.x0) / self.dx_km), 0, self.nx - 1).astype(np.int64)
            fv = ve / self.dv
            jl = np.clip(np.floor(fv), 0, self.nv - 2).astype(np.int64)
            w = np.clip(fv - jl, 0.0, 1.0)
            self.trans.append(dict(st=st, ne=ne, pat=pat, e=e, arr=arr, w=w,
                                   base=ne.astype(np.int64) * (self.t_min + 1) * S + ix * self.nv + jl))

    # ------------------------------------------------------------------ 後ろ向きの DP
    def solve(self, D, mu):
        """締め切り D 秒までに着く中で 力行仕事 + μ×切り替え が最小の方策 pol[段, 今のノッチ, 状態] を返す（続けた秒が5以上の状態の判断）。"""
        if self.trans is None:
            self._transitions()
        K = int(np.ceil(D - 1e-9))
        S = self.nx * self.nv
        TM = self.t_min
        Jn = np.full((3, TM + 1, S), BIG)          # 段 K: まだ着いていない状態はすべて実行できない
        pol = np.zeros((K, 3, S), np.int8)
        for k in range(K - 1, -1, -1):
            Jf = Jn.ravel()
            val = {}
            for b in range(3):
                T = self.trans[b]
                run = T["st"] == 0
                term_ok = (T["st"] == 1) & (k + T["arr"] <= D + 1e-9)
                imm = T["e"] + mu * T["pat"]
                term = np.where(term_ok, imm + mu * (T["ne"] != B1), BIG)
                for dp in range(1, TM + 1):
                    base = T["base"] + np.where(T["pat"], TM, dp) * S
                    j0 = Jf[base]
                    j1 = Jf[base + 1]
                    ok0, ok1 = j0 < BIG / 2, j1 < BIG / 2
                    # 両隣が実行できれば補間、片方だけなら実行できる方（上限・制動曲線のすぐ下に入る動きを実行できないとみなさない）
                    fut = np.where(ok0 & ok1, (1.0 - T["w"]) * j0 + T["w"] * j1, np.where(ok0, j0, j1))
                    val[(b, dp)] = np.where(run & (fut < BIG / 2), imm + fut, term)
            newJ = np.empty_like(Jn)
            for a in range(3):
                for d in range(TM):
                    newJ[a, d] = val[(a, min(d + 1, TM))]          # 5秒未満は続けるしかない
                cands = np.stack([val[(a, TM)] if b == a else val[(b, 1)] + mu for b in range(3)])
                kb = np.argmin(cands, axis=0)
                newJ[a, TM] = np.take_along_axis(cands, kb[None], 0)[0]
                pol[k, a] = kb
            Jn = newJ
        self.J0 = Jn
        return pol

    # ------------------------------------------------------------------ 再生（0.01秒刻み・格子に丸めない）
    def _finish(self, x, v, t, rows):
        """制動曲線に当たったあと、止まるまで制動する（パターン探索の終わり方と同じ）。"""
        h = LC.SUB_DT
        eb = 0.0
        while t < 600.0:
            g, cu = self.track.grade(x), self.track.curve(x)
            a = self.veh.accel(ActionsMulti.braking, v, g, cu)
            rows.append((t, x, v, "B1", g, self.sol.ceiling(x), self.track.atc_limit(x)))
            eb += -self.veh.DECELERATE * LC.FACTOR_OF_INERTIA * LC.GRAVITY * (v / 3.6) * h
            nv = max(0.0, v + a * h)
            x += (v / 3600.0) * h + (a / 3600.0) * (h ** 2)
            v = nv
            t += h
            if x >= self.x1 or v <= 1e-6:
                break
        return x, v, t, eb

    def rollout(self, pol, phi=0.0):
        """方策を再生する。発車から phi 秒は力行し、そこから1秒ごとに方策のノッチを選ぶ（pol は締め切り D−phi で解いたもの）。"""
        x, v, t = self.x0, 0.0, 0.0
        a, d = P1, self.t_min
        rows = []
        e = eb = 0.0
        guards = 0
        n_sub = int(round(1.0 / LC.SUB_DT))
        arrived = False
        n_phi = int(round(phi / LC.SUB_DT))
        if n_phi > 0:
            r = self._advance(np.array([x]), np.array([v]), np.array([P1], np.int8), n_phi, self.tol_run, rows=rows, t0=0.0)
            x, v, t = float(r["x"][0]), float(r["v"][0]), n_phi * LC.SUB_DT
            e += float(r["e"][0])
        for k in range(pol.shape[0]):
            ix = int(np.clip(round((x - self.x0) / self.dx_km), 0, self.nx - 1))
            jv = int(np.clip(round(v / self.dv), 0, self.nv - 1))
            b = int(pol[k, a, ix * self.nv + jv]) if d >= self.t_min else a
            r = None
            for i, bb in enumerate([b] + [c for c in (C, B1, P1) if c != b]):
                rr = []
                r = self._advance(np.array([x]), np.array([v]), np.array([bb], np.int8), n_sub, self.tol_run, rows=rr, t0=t)
                if r["st"][0] != 2:
                    break
            if i > 0:
                guards += 1                     # 方策のノッチでは上限を超える・止まる（格子の丸め）→ ほかのノッチ
            rows += rr
            e += float(r["e"][0])
            eb += float(r["eb"][0])
            if r["st"][0] == 1:
                x, v, t, eb2 = self._finish(float(r["xh"][0]), float(r["v"][0]), t + float(r["tau"][0]), rows)
                eb += eb2
                arrived = True
                break
            x, v, t = float(r["x"][0]), float(r["v"][0]), t + 1.0
            if bb != a:
                a, d = bb, 1
            else:
                d = min(d + 1, self.t_min)
            if r["pat"][0]:
                a, d = B1, self.t_min
            if r["st"][0] == 2:
                break
        changes = sum(1 for i in range(1, len(rows)) if rows[i][3] != rows[i - 1][3])
        stop_err = (x - self.x1) * 1000.0
        ok = arrived and abs(stop_err) < 1.0 and v < 3.0          # 制動曲線の終わりは駅の位置で 1〜2km/h（パターン探索と同じ）
        return dict(ok=ok, time=t, x_end=x, v_end=v, stop_err=stop_err, energy=e, e_brake=eb, changes=changes,
                    rows=rows, coast=last_coast_start(rows, self.x0), v_hold=float("nan"), guards=guards)

    # ------------------------------------------------------------------ 締め切りを合わせて解く
    def optimize(self, mu=MU, phis=PHIS, max_iter=3, verbose=True):
        """標準運転時分までに着く中で 力行仕事 + μ×切り替え が最小の運転曲線。判断の刻みのずらし φ ごとに解き、再生の到着が
        標準運転時分を超えたら締め切りを下げ、0.5秒より早く着いたら上げて解き直す（間に合う中で目的の値が最も小さいものを返す）。"""
        if self.trans is None:
            t0 = _time.time()
            self._transitions()
            if verbose:
                print(f"    [DP] 遷移の表 {self.nx}×{self.nv}×3 を作成（{_time.time() - t0:.0f}秒）")
        target = self.sol.target_time
        best = None
        for phi in phis:
            D, tried = target, []
            for it in range(max_iter):
                t0 = _time.time()
                pol = self.solve(D - phi, mu)
                r = self.rollout(pol, phi)
                fit = r["ok"] and r["time"] <= target + 1e-9
                score = r["energy"] + mu * r["changes"]
                tried.append(round(D, 3))
                if verbose:
                    print(f"    [DP] ずらし {phi:.1f}s 締め切り {D:7.2f}s → 到着 {r['time']:7.2f}s  誤差 {r['stop_err']:+.3f}m"
                          f"  力行 {r['energy'] / 1000:6.1f} kJ/t  切替 {r['changes']:2d}  方策の置き換え {r['guards']}"
                          f"  {'間に合う' if fit else '× 間に合わない'}（{_time.time() - t0:.0f}秒）")
                if fit and (best is None or score < best["score"]):
                    best = {**r, "score": score, "deadline": D, "phi": phi, "mu": mu}
                if not fit:
                    D = D - max(r["time"] - target, 0.0) - 0.05
                elif r["time"] < target - 0.5:
                    D = D + 0.8 * (target - r["time"])
                else:
                    break
                if any(abs(D - p) < 0.02 for p in tried):
                    break
        return best


def last_coast_start(rows, x0):
    """最後の惰行（駅への制動の直前）を始めた位置[km]。無ければ出発駅の位置（図の「惰行開始」の線）。"""
    for i in range(len(rows) - 1, 0, -1):
        if rows[i][3] == "C" and rows[i - 1][3] != "C":
            return rows[i][1]
    return x0


def phases(rows, x0):
    """ノッチの相の一覧 [(ノッチ, 秒, 始めの位置 m, 終わりの位置 m, 始めの速度, 終わりの速度)]。"""
    out, i = [], 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1][3] == rows[i][3]:
            j += 1
        dur = rows[j][0] - rows[i][0] + LC.SUB_DT
        out.append((rows[i][3], dur, (rows[i][1] - x0) * 1000.0, (rows[j][1] - x0) * 1000.0, rows[i][2], rows[j][2]))
        i = j + 1
    return out


def short_phases(rows, x0, t_min=T_MIN):
    """続いた秒が t_min 未満の相の数と、ノコギリ運転（直前と今の相がどちらも t_min 未満）に当たる切り替えの数。

    最後の制動（駅に止まる）と、ATC 現示−2km/h を超える速さで始まった相（現示が下がる手前の先読みの線に沿う制動など。
    プロンプトのノコギリ運転の「信号現示の低下への対応」と同じ除外）は数えない。
    """
    ph = phases(rows, x0)[:-1]
    starts = []
    i = 0
    while i < len(rows):                       # 相の始めの行（速度と現示）
        starts.append(rows[i])
        j = i
        while j + 1 < len(rows) and rows[j + 1][3] == rows[i][3]:
            j += 1
        i = j + 1
    short = [p[1] < t_min - 1e-6 and not (starts[k][2] > starts[k][6] - 2.0) for k, p in enumerate(ph)]
    n_short = sum(short)
    saw = sum(1 for k in range(1, len(ph)) if short[k] and ph[k - 1][1] < t_min - 1e-6)
    return n_short, saw


def main(argv=None):
    import standard_curve_tozai as SCT
    ap = argparse.ArgumentParser(description="東西線の標準運転曲線を動的計画法で解き、パターン探索と比べる（1区間）")
    ap.add_argument("--section", type=int, default=2)
    ap.add_argument("--mu", type=float, nargs="+", default=[MU], help="切り替え1回の重み[J/t]（複数なら順に解く）")
    ap.add_argument("--atc-margin", type=float, default=SCT.ATC_MARGIN)
    ap.add_argument("--dx", type=float, default=DX_M)
    ap.add_argument("--dv", type=float, default=DV)
    ap.add_argument("--t-min", type=int, default=T_MIN, help="自分から切り替えたノッチを続ける最短の秒（既定5。1なら毎秒切り替えてよい）")
    a = ap.parse_args(argv)
    sol = SCT.StandardCurve3(SCT.LINE, a.section, atc_margin=a.atc_margin)
    print(f"[{a.section}] {SCT.ja(sol.dep['name'])} → {SCT.ja(sol.arr['name'])}  標準 {sol.target_time:.0f} 秒")
    pr, _vh = sol.optimize(verbose=False)
    ns, saw = short_phases(pr["rows"], sol.x0)
    print(f"  パターン探索: 到着 {pr['time']:.2f}s  力行 {pr['energy'] / 1000:.1f} kJ/t  制動 {pr['e_brake'] / 1000:.1f}  切替 {pr['changes']}"
          f"  5秒未満の相 {ns}（ノコギリ {saw}）")
    dp = TimeDP(sol, dx_m=a.dx, dv=a.dv, t_min=a.t_min)
    print(f"  表の一致の確認: 加速度の差の最大 {dp.check_physics():.1e}")
    for mu in a.mu:
        r = dp.optimize(mu=mu)
        if r is None:
            print(f"  DP μ={mu:.0f}: 間に合う解なし")
            continue
        ns, saw = short_phases(r["rows"], sol.x0)
        print(f"  DP μ={mu:6.0f}: 到着 {r['time']:.2f}s  誤差 {r['stop_err']:+.3f}m  力行 {r['energy'] / 1000:.1f} kJ/t  制動 {r['e_brake'] / 1000:.1f}"
              f"  切替 {r['changes']}  5秒未満の相 {ns}（ノコギリ {saw}）  最高 {max(q[2] for q in r['rows']):.1f}"
              f"  現示との差の最大 {max(q[2] - q[6] for q in r['rows']):+.2f}")
        for p in phases(r["rows"], sol.x0):
            print(f"      {LC.NOTCH_LABEL_JA[p[0]]:<3} {p[1]:5.1f}s  {p[2]:6.0f}–{p[3]:5.0f}m  {p[4]:5.1f}→{p[5]:5.1f} km/h")


if __name__ == "__main__":
    main()
