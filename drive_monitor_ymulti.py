"""運転曲線モニター（複数駅間・複数列車版）— 山形の複数駅間（羽前成田 → 白兎 → 蚕桑）のテストケースを動画のように再生する

apex_ymulti.py・apex_ymulti_split.py の Tester が出力したテストケースのログ（data_ymulti/<run>/<サイクル>_<ケース>.csv と
_meta.json）を読み込み、時間に沿って
  ・運転曲線（3駅の全線。自列車はモードで色分け・先行・後続・信号現示・制限速度・標準運転曲線）
  ・ダイヤグラム（自列車・先行・後続と標準ダイヤ。自列車が蚕桑に着いたあとの続きも）
  ・列車の動き（上段＝全線の3列車と駅／下段＝自列車の周りを実スケールで。列車長20m・CBTC の停止限界）
  ・実況（自列車のモード・ノッチ・信号・遅れ・評価値・Q値、先行・後続の距離と状態、指令、到着後は列車間隔）
をリアルタイムに描く（PyQt5 + matplotlib・黒背景）。2本まで重ねて比べられる（DQN の別のサイクル・既存 ATO の走行）。
単一区間版の drive_monitor.py（apex2.py 用）は変えていない（テーマ・フォントの部品だけ読み込む）。

    uv run python drive_monitor_ymulti.py                                        # GUI でログを選ぶ
    uv run python drive_monitor_ymulti.py data_ymulti/<run>/<サイクル>_<ケース>.csv   # 起動時に読み込む
    uv run python drive_monitor_ymulti.py data_ymulti/<run> --cycle 5000 --case 32  # run のフォルダ（既定は最新のサイクル・ケース0）
    uv run python drive_monitor_ymulti.py A.csv B.csv                            # 2本を重ねて比べる（B は破線・下段の線路）

■ 先行・後続の動きの求め方
  記録したノッチ（CSV の current_notch。既存 ATO の走行記録は a 列）を、走ったときと同じ条件（meta.json の kw と停止のモード）の
  環境（environment_ymulti）に同じ順に入れて再生し、先行・後続の位置と速度・停車の状態を毎歩取り出す（headway_measure_ymulti と同じ再生）。
  自列車が蚕桑に着いたあとも、先行と後続を動かし続け（自列車は標準停車30秒のあと先行と同じ走り方で発車したと仮定）、
  後続の到着・発車と列車間隔を求める。古い run などで再生の位置が記録と食い違ったときは、CSV の forward_info・backward_info の
  文字列から先行・後続の位置を復元する（後続は自列車の後尾から5km 以内のときだけ・着いたあとの続きは無し）。
  環境は報酬NN を読まない（ルール報酬で進める。表示する評価値と Q 値は CSV の値）。GPU は使わない（学習中の DQN と取り合わない）。
"""

from __future__ import annotations

import os

# 学習中の DQN の GPU を取らない（環境を読み込むときに TensorFlow を使う道があっても CPU だけにする）
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import glob  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import Optional  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# 単一区間版のモニターから Qt の起動の設定・黒背景のテーマ・日本語フォントの部品を借りる（drive_monitor.py は変えない）
import drive_monitor as DM  # noqa: E402
from drive_monitor import (BG_FIG, BG_AXES, FG_TEXT, FG_DIM, GRID_COLOR, RAIL_COLOR,  # noqa: E402
                           FORWARD_COLOR, CBTC_COLOR, DARK_STYLESHEET)

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.image import AxesImage  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402

import matplotlib  # noqa: E402

import config_ymulti as CFG  # noqa: E402

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# ---- 色（黒背景で見える明るめの色。自列車はモードで塗る） ------------------------------------------
MODE_COLORS = dict(DM.MODE_COLORS)
MODE_COLORS["hold_at_station"] = "#c9d1dc"
MODE_LABELS = dict(DM.MODE_LABELS)
MODE_LABELS["hold_at_station"] = "駅停車中"
BACKWARD_COLOR = "#f0abfc"     # 後続列車
SIGNAL_COLOR = CBTC_COLOR      # 信号現示（自列車が受けた値）
STD_COLOR = "#7f8a9c"          # 標準運転曲線・標準ダイヤ
POST_COLOR = "#9aa3b2"         # 自列車が着いたあとの続き（仮定の走り）
RUN_LINESTYLES = ["-", "--"]   # 1本目=実線・2本目（比較）=破線

TRAIN_LEN_M = float(getattr(CFG, "TRAIN_LENGTH_KM", 0.020)) * 1000.0         # 列車長20m
STOP_LIMIT_M = float(getattr(CFG, "CBTC_HEAD_MARGIN_KM", 0.070)) * 1000.0     # 停止限界＝先行の先頭から70m手前（後尾から50m）
BACKWARD_START_INDEX = 10      # 後続列車が出る駅（input/Station.csv の行。あやめ公園）
STATION_JA = dict(CFG.STATION_NAMES_JA)
STATION_JA.setdefault(BACKWARD_START_INDEX, "あやめ公園")

NOTCH_FROM_TEXT = {"惰行中": 0, "力行（加速）中": 1, "ブレーキ（減速）中": 2}
RUN_NOTCH_JA = {0: "惰行", 1: "力行", 2: "制動"}
DWELL_NOTCH_JA = {1: "発車", 2: "待機", 0: "待機"}
CSV_NAME_RE = re.compile(r"^(\d+)_(\d+)\.csv$")


# ---- 列車の絵（img/train.bmp。縁につながる真っ黒の画素は透明にし、車体の帯〔赤い線〕を列車ごとの色に塗り替える） ----
TRAIN_IMG_PATH = os.path.join(BASE_DIR, "img", "train.bmp")
SPRITE_SCALE_MAX = 2           # 全線の図での絵の倍率の上限（画素の倍率。線路の間隔に収まる大きさの整数倍で描く）
LABEL_LINE_PT = 10.0           # 列車の札を段に分けるときの1段の高さ[pt]
ZOOM_PRESETS = {"300 m": (-120.0, 180.0), "600 m": (-250.0, 350.0), "1.2 km": (-500.0, 700.0), "2.5 km": (-1000.0, 1500.0)}


def _flood_background(black: np.ndarray) -> np.ndarray:
    """縁につながる真っ黒の画素（絵の背景）を求める（車体の中の黒い画素は残す）。"""
    h, w = black.shape
    bg = np.zeros_like(black)
    stack = [(i, j) for i in range(h) for j in (0, w - 1)] + [(i, j) for j in range(w) for i in (0, h - 1)]
    while stack:
        i, j = stack.pop()
        if 0 <= i < h and 0 <= j < w and black[i, j] and not bg[i, j]:
            bg[i, j] = True
            stack += [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
    return bg


def _load_sprite():
    """img/train.bmp → (RGBA の配列〔列車の部分だけ切り出す〕, 帯の画素の印, 絵を読めたか)。読めなければ簡単な箱の絵。"""
    try:
        from PIL import Image
        rgb = np.asarray(Image.open(TRAIN_IMG_PATH).convert("RGB"), dtype=float) / 255.0
        bg = _flood_background(np.all(rgb == 0.0, axis=2))
        if bg.all():
            raise ValueError("絵が真っ黒です")
        rgba = np.dstack([rgb, (~bg).astype(float)])
        ys, xs = np.where(~bg)
        rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
        r, g, b, a = (rgba[..., c] for c in range(4))
        stripe = (a > 0) & (r > 0.55) & (r - g > 0.2) & (r - b > 0.2)
        return rgba, stripe, True
    except Exception:          # noqa: BLE001
        h, w = 14, 30
        rgba = np.ones((h, w, 4))
        rgba[..., :3] = 0.92
        rgba[:, [0, -1], 3] = 0.0
        stripe = np.zeros((h, w), dtype=bool)
        stripe[8:10, 1:-1] = True
        return rgba, stripe, False


_SPRITE = None
_TINTED: dict = {}


def sprite_shape() -> tuple:
    """列車の絵の (高さ, 幅)[画素]。"""
    return train_sprite(MODE_COLORS["normal"]).shape[:2]


def train_sprite(color: str) -> np.ndarray:
    """帯を color に塗った列車の絵（RGBA）。明るさの濃淡は元の帯のまま。"""
    global _SPRITE
    if _SPRITE is None:
        _SPRITE = _load_sprite()
    if color not in _TINTED:
        rgba, stripe, _ok = _SPRITE
        img = rgba.copy()
        if stripe.any():
            lum = rgba[..., :3].max(axis=2)
            shade = np.clip(lum / lum[stripe].max(), 0.55, 1.0)
            img[stripe, :3] = np.asarray(to_rgb(color))[None, :] * shade[stripe][:, None]
        _TINTED[color] = img
    return _TINTED[color]


def _text_px(text: str, fontsize: float = 8.0) -> float:
    """文字列の幅の目安[px]（dpi 100。全角は文字の大きさと同じ・半角はその0.56倍）。"""
    k = fontsize * 100.0 / 72.0
    return sum(k if ord(c) > 255 else 0.56 * k for c in text)


def _local_copy(path: str) -> str:
    """WSL から Windows のフォント（/mnt/c/…）を直接読むと、文字列1つの描画に約20ms かかる（ローカルのディスクなら約0.5ms）。
    matplotlib のキャッシュのフォルダ（~/.cache/matplotlib/fonts_local/）へ写したものを使う。写せなければ元のまま。"""
    if not (path.startswith("/mnt/") and os.path.exists(path)):
        return path
    try:
        dst = os.path.join(matplotlib.get_cachedir(), "fonts_local", os.path.basename(path))
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(path):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(path, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        return dst
    except OSError:
        return path


def setup_fonts() -> Optional[str]:
    """黒背景のテーマと日本語フォントを設定する（drive_monitor の設定を、フォントのファイルをローカルに写してから呼ぶ）。"""
    DM._JP_FONT_FILES = [_local_copy(p) for p in DM._JP_FONT_FILES]
    DM._JP_MONO_FONT_FILES = [_local_copy(p) for p in DM._JP_MONO_FONT_FILES]
    return DM._setup_japanese_font()


# =============================================================================
# 環境（記録したノッチで再生する）。最初に使うときに読み込む
# =============================================================================
_ENVS: dict = {}


def _env(stop_mode: str):
    """停止のモードごとに環境を1つ作って使い回す（報酬NN は読まない）。"""
    if stop_mode not in _ENVS:
        from environment_ymulti import EnvironmentYMulti
        with contextlib.redirect_stdout(io.StringIO()):
            _ENVS[stop_mode] = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=stop_mode)
    return _ENVS[stop_mode]


@dataclass
class Route:
    """路線の静的な情報（駅・制限速度・標準運転曲線・標準ダイヤ）。"""
    stations: list                  # [(名前, 位置[km])] 羽前成田・白兎・蚕桑
    backward_start: tuple           # (名前, 位置[km]) 後続が出る駅（あやめ公園）
    limit_secs: list                # [{"start", "distance", "speed_limit"}]
    vstd: list                      # 区間ごとの (位置の配列, v_std の配列)
    std_diag: tuple                 # 自列車の標準ダイヤ (時刻の配列, 位置の配列)


_ROUTE: Optional[Route] = None


def get_route() -> Route:
    global _ROUTE
    if _ROUTE is not None:
        return _ROUTE
    env = _env("precise")
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset()
    stations = [(STATION_JA.get(int(s.get("index", -1)), str(s["name"])), float(s["position"])) for s in env.stations]
    x0, x1 = stations[0][1], stations[-1][1]
    secs, pos = [], x0
    for s in env.train.track.get_front_sections(x0, x1):
        secs.append({"start": pos, "distance": float(s["distance"]), "speed_limit": float(s["speed_limit"])})
        pos += float(s["distance"])
    vstd, dt, dx = [], [], []
    arr_t = CFG.scheduled_arrival_times()
    dep_t = CFG.scheduled_departure_times()
    for k, sec in enumerate(env.v_std_table.sections):
        xs, vs, ts = (np.asarray(sec[c], dtype=float) for c in ("x", "v", "t"))
        vstd.append((xs, vs))
        dt += list(dep_t[k] + ts)
        dx += list(xs)
        if k + 1 < len(stations) - 1:          # 途中の駅の標準停車（到着から発車まで同じ位置）
            dt += [arr_t[k + 1], dep_t[k + 1]]
            dx += [stations[k + 1][1], stations[k + 1][1]]
    try:
        from backward_train_ymulti import _station_positions
        bpos = float(_station_positions()[0])
    except Exception:          # noqa: BLE001
        bpos = x0 - 1.927
    _ROUTE = Route(stations=stations, backward_start=(STATION_JA[BACKWARD_START_INDEX], bpos), limit_secs=secs,
                   vstd=vstd, std_diag=(np.asarray(dt), np.asarray(dx)))
    return _ROUTE


# =============================================================================
# ログの読み込み
# =============================================================================
@dataclass
class RunM:
    """1テストケース分の記録。T〜BV は「走行の各歩（先頭は発車前の状態）＋着いたあとの続き」の同じ長さの配列。"""
    path: str
    label: str
    kind: str                     # 'dqn'（Tester の記録）／'ato'（ato_curve_ymulti の既存 ATO の走行）
    meta: dict
    T: np.ndarray                 # 時刻[s]（環境の時計。自列車の羽前成田の標準発車が0）
    EX: np.ndarray                # 自列車の先頭の位置[km]
    EV: np.ndarray                # 自列車の速度[km/h]
    FX: np.ndarray                # 先行列車の先頭の位置[km]（いなければ nan）
    FV: np.ndarray
    BX: np.ndarray                # 後続列車の先頭の位置[km]（いなければ nan）
    BV: np.ndarray
    n_ep: int                     # 走行の部分の長さ（これより後ろは自列車が着いたあとの続き）
    info: list                    # 走行の各歩の生の状態（CSV の列。長さ n_ep）
    mode: list                    # 走行の各歩のモード（長さ n_ep）
    action: np.ndarray            # 走行の各歩の操作（0 惰行・1 力行・2 制動。長さ n_ep。先頭は -1）
    dwell: np.ndarray             # 走行の各歩で駅に止まっているか（長さ n_ep）
    sig: np.ndarray               # 自列車の信号現示[km/h]（長さ n_ep）
    b_dwell: np.ndarray           # 後続が駅に止まっているか（長さ n_ep。不明は False）
    intervals: list = field(default_factory=list)
    source: str = "replay"        # 'replay'（再生）／'csv'（CSV の文字列から復元）
    notes: list = field(default_factory=list)

    @property
    def has_fwd(self) -> bool:
        return bool(np.any(np.isfinite(self.FX)))

    @property
    def has_bwd(self) -> bool:
        return bool(np.any(np.isfinite(self.BX)))

    @property
    def t_arrival(self) -> float:
        return float(self.T[self.n_ep - 1])

    @property
    def caption(self) -> str:
        return str(self.meta.get("caption") or self.meta.get("desc") or os.path.basename(self.path))


def _f(d: dict, key: str, default=np.nan) -> float:
    v = d.get(key, default) if d else default
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return default if v != v else v


def _s(d: dict, key: str) -> str:
    v = d.get(key, "") if d else ""
    return "" if v is None or (isinstance(v, float) and v != v) else str(v)


def _norm_kw(kw: dict) -> dict:
    """meta.json の kw を環境の reset に渡せる形に戻す（JSON で文字列になった辞書のキーを数に）。"""
    kw = dict(kw or {})
    if isinstance(kw.get("forward_dwell"), dict):
        kw["forward_dwell"] = {int(k): float(v) for k, v in kw["forward_dwell"].items()}
    return kw


def _parse_name(path: str):
    """<サイクル>_<ケース>.csv → (サイクル, ケース)。ATO走行/<ケース>.csv → (None, ケース)。"""
    base = os.path.basename(path)
    m = CSV_NAME_RE.match(base)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.match(r"^(\d+)\.csv$", base)
    if m:
        return None, int(m.group(1))
    return None, None


def _meta_for(path: str, kind: str, meta_hint: Optional[dict]) -> dict:
    cyc, ci = _parse_name(path)
    if kind == "dqn":
        mp = os.path.splitext(path)[0] + "_meta.json"
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                return json.load(f)
        return dict(meta_hint or {})
    # 既存 ATO の走行: <run>/ATOとの比較/<サイクル>/ATO走行/<ケース>.csv なら、その run の同じケースの meta を使う
    parts = os.path.normpath(path).split(os.sep)
    if len(parts) >= 5 and parts[-2] == "ATO走行" and parts[-4] == "ATOとの比較":
        run_dir = os.sep.join(parts[:-4])
        mp = os.path.join(run_dir, f"{parts[-3]}_{ci}_meta.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                return json.load(f)
    if meta_hint and (ci is None or int(meta_hint.get("case", -1)) == ci):
        return dict(meta_hint)
    return {}


def _replay(kw: dict, stop_mode: str, actions, rec_x):
    """記録した操作で再生する。戻り値は (各歩の記録, Tracker)。位置が記録と食い違ったら (None, 食い違った歩)。"""
    import headway_measure_ymulti as HM
    env = _env(stop_mode)
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(**kw)
    tr = HM.Tracker(env, kw)

    def snap():
        f, b = env.fowerd_train, env.backward_train
        return {"t": float(env.t), "x": float(env.position), "v": float(env.speed),
                "fx": float(f.position) if f is not None else np.nan, "fv": float(f.speed) if f is not None else np.nan,
                "bx": float(b.position) if b is not None else np.nan, "bv": float(b.speed) if b is not None else np.nan,
                "b_dw": bool(b.dwelling) if b is not None else False,
                "raw": dict(env.last_raw_state) if getattr(env, "last_raw_state", None) else {}}

    recs = [snap()]
    for i, a in enumerate(actions):
        with contextlib.redirect_stdout(io.StringIO()):
            _o, _r, done = env.step(int(a))
        tr.record(env)
        x_raw = float(env.last_raw_state.get("position", env.position))
        if rec_x is not None and min(abs(x_raw - rec_x[i]), abs(float(env.position) - rec_x[i])) > 1e-6:
            return None, i
        recs.append(snap())
        if done:
            break
    with contextlib.redirect_stdout(io.StringIO()):
        tr.continue_after_arrival(env)
    return recs, tr


def _post_arrays(tr, t_arr: float, has_fwd: bool, has_bwd: bool):
    """Tracker の着いたあとの続き → (時刻, 自列車の位置, 先行の位置, 後続の位置)。"""
    if tr is None or not tr.post["t"] or len(tr.post["t"]) < 2:
        return None
    pt = np.asarray(tr.post["t"][1:], dtype=float)
    pex = np.asarray(tr.post["x"][1:], dtype=float)
    n = len(pt)

    def tail(d):
        t = np.asarray(d["t"], dtype=float)
        x = np.asarray(d["x"], dtype=float)
        m = t > t_arr + 1e-9
        out = np.full(n, np.nan)
        if m.sum() >= 1:
            out[:min(n, int(m.sum()))] = x[m][:n]
        return out

    pfx = tail(tr.fwd) if has_fwd else np.full(n, np.nan)
    pbx = tail(tr.bwd) if has_bwd else np.full(n, np.nan)
    return pt, pex, pfx, pbx


def _speed_from_x(t, x):
    if len(t) < 2:
        return np.zeros(len(t))
    with np.errstate(invalid="ignore"):
        return np.abs(np.gradient(x, t)) * 3600.0


def load_run(path: str, label: Optional[str] = None, meta_hint: Optional[dict] = None) -> RunM:
    """テストケースのログ（Tester の記録・既存 ATO の走行記録）を読み込む。"""
    path = os.path.abspath(path)
    df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig", usecols=lambda c: not str(c).startswith("obs_"))
    if len(df) == 0:
        raise ValueError(f"行が1件もありません: {path}")
    if {"current_notch", "position", "time"} <= set(df.columns):
        kind = "dqn"
    elif {"a", "x", "t"} <= set(df.columns):
        kind = "ato"
    else:
        raise ValueError("複数駅間版のテストケースの記録ではないようです（current_notch・position・time の列も、"
                         f"既存 ATO の a・x・t の列もありません）: {path}\n単一区間（apex2.py）の記録は drive_monitor.py で開いてください")
    meta = _meta_for(path, kind, meta_hint)
    cyc, ci = _parse_name(path)
    if label is None:
        if kind == "dqn":
            label = f"{cyc}サイクル test{ci}" if cyc is not None else os.path.splitext(os.path.basename(path))[0]
        else:
            label = f"既存ATO test{ci}" if ci is not None else "既存ATO"
    notes = []
    rows = df.to_dict("records")
    if kind == "dqn":
        actions = []
        for s in df["current_notch"].astype(str):
            if s in NOTCH_FROM_TEXT:
                actions.append(NOTCH_FROM_TEXT[s])
            else:
                actions.append(1 if "力行" in s else 2 if ("ブレーキ" in s or "制動" in s) else 0)
        rec_x = df["position"].to_numpy(float)
        infos = rows
    else:
        actions = df["a"].astype(int).tolist()
        rec_x = df["x"].to_numpy(float)
        infos = []
        for r in rows:          # 既存 ATO の列を生の状態の名前にそろえる（再生が使えないときの表示用）
            infos.append({"time": r.get("t"), "position": r.get("x"), "current_speed": r.get("v"), "v_std": r.get("v_std"),
                          "signal_speed": r.get("signal"), "speed_limit": r.get("limit"), "dist_to_next_station": r.get("dist_m"),
                          "dist_to_stop_limit": r.get("stop_limit_m"), "total_delay": r.get("delay"), "mode": r.get("mode"),
                          "phase": r.get("phase"), "is_dwelling": 1.0 if str(r.get("dwelling")) == "True" else 0.0,
                          "llm_reward": r.get("eval"), "step_reward": r.get("reward"), "ato_state": r.get("state"),
                          "section": r.get("section")})

    stop_mode = str(meta.get("stop_mode") or "precise")
    recs, tr = None, None
    if meta.get("kw") is not None or meta.get("desc"):
        try:
            recs, tr = _replay(_norm_kw(meta.get("kw") or {}), stop_mode, actions, rec_x)
        except Exception as e:          # noqa: BLE001
            recs, tr = None, None
            notes.append(f"再生できませんでした（{type(e).__name__}: {e}）")
        if recs is None and tr is not None:
            notes.append(f"再生の位置が記録と {tr + 1} 歩目で食い違いました（記録したあとに環境が変わった古い run など）")
            tr = None
    else:
        notes.append("meta.json が無いので再生できません（先行・後続は CSV の値から）")

    if recs is not None and len(recs) == len(infos) + 1:
        source = "replay"
        if kind == "ato":          # 既存 ATO は再生の生の状態を基に、ATO の状態と評価値を足す
            infos = [{**(rec["raw"] or {}), "ato_state": inf.get("ato_state"), "llm_reward": inf.get("llm_reward"),
                      "step_reward": inf.get("step_reward")} for rec, inf in zip(recs[1:], infos)]
        T = np.array([r["t"] for r in recs])
        EX = np.array([r["x"] for r in recs])
        EV = np.array([r["v"] for r in recs])
        FX = np.array([r["fx"] for r in recs])
        FV = np.array([r["fv"] for r in recs])
        BX = np.array([r["bx"] for r in recs])
        BV = np.array([r["bv"] for r in recs])
        b_dw = np.array([r["b_dw"] for r in recs])
        intervals = tr.intervals() if tr is not None else []
    else:
        source = "csv"
        if recs is not None:
            notes.append("再生の歩の数が記録と合いませんでした")
        tr = None
        t = np.array([_f(r, "time") for r in infos])
        x = np.array([_f(r, "position") for r in infos])
        v = np.array([_f(r, "current_speed") for r in infos])
        fx, fv, bx = np.full(len(t), np.nan), np.full(len(t), np.nan), np.full(len(t), np.nan)
        if kind == "dqn":
            import reward_features_ymulti as rf
            for i, r in enumerate(infos):
                on, d, sp = rf.extract_forward_info(_s(r, "forward_info"))
                if on >= 0.5:
                    fx[i], fv[i] = x[i] + d / 1000.0, sp
                on, gap, _sp = rf.extract_backward_info(_s(r, "backward_info"))
                if on >= 0.5:
                    bx[i] = x[i] - TRAIN_LEN_M / 1000.0 - gap / 1000.0
            notes.append("先行・後続は CSV の文字列から復元しました（後続は自列車の後尾から5km 以内のときだけ・着いたあとの続きは無し）")
        else:
            fx = df["fx"].to_numpy(float)
            fv = df["fv"].to_numpy(float)
            bx = df["bx"].to_numpy(float)
            notes.append("先行・後続は既存 ATO の記録の値から描きました（着いたあとの続きは無し）")
        # 発車前の状態は記録に無いので、最初の歩を先頭に重ねる（再生のときと同じ長さにそろえる）
        T, EX, EV, FX, FV, BX = (np.concatenate([a[:1], a]) for a in (t, x, v, fx, fv, bx))
        BV = _speed_from_x(T, BX)
        b_dw = np.zeros(len(T), dtype=bool)
        intervals = meta.get("intervals") or []
    n_ep = len(T)
    infos = [infos[0]] + list(infos) if infos else [{}]
    mode = []
    for r in infos:
        m = _s(r, "mode")
        mode.append(m if m in MODE_COLORS else ("hold_at_station" if _f(r, "is_dwelling", 0.0) >= 0.5 else "normal"))
    action = np.array([-1] + [int(a) for a in actions[:n_ep - 1]])
    dwell = np.array([_f(r, "is_dwelling", 0.0) >= 0.5 for r in infos])
    sig = np.array([_f(r, "signal_speed") for r in infos])

    # 自列車が着いたあとの続き（再生できたときだけ）
    has_fwd, has_bwd = bool(np.any(np.isfinite(FX))), bool(np.any(np.isfinite(BX)))
    post = _post_arrays(tr, float(T[-1]), has_fwd, has_bwd) if source == "replay" else None
    if post is not None:
        pt, pex, pfx, pbx = post
        T = np.concatenate([T, pt])
        EX = np.concatenate([EX, pex])
        EV = np.concatenate([EV, _speed_from_x(np.concatenate([T[n_ep - 1:n_ep], pt]),
                                              np.concatenate([EX[n_ep - 1:n_ep], pex]))[1:]])
        FX = np.concatenate([FX, pfx])
        FV = np.concatenate([FV, _speed_from_x(pt, pfx) if has_fwd else np.full(len(pt), np.nan)])
        BX = np.concatenate([BX, pbx])
        BV = np.concatenate([BV, _speed_from_x(pt, pbx) if has_bwd else np.full(len(pt), np.nan)])
    return RunM(path=path, label=label, kind=kind, meta=meta, T=T, EX=EX, EV=EV, FX=FX, FV=FV, BX=BX, BV=BV,
                n_ep=n_ep, info=infos, mode=mode, action=action, dwell=dwell, sig=sig, b_dwell=b_dw,
                intervals=intervals, source=source, notes=notes)


def result_text(run: RunM) -> str:
    """タイトルに添える結果の一行。"""
    m = run.meta
    bits = []
    if m.get("arrival_t") is not None:
        sched = float(m.get("schedule_t") or CFG.total_scheduled_time())
        arr = float(m["arrival_t"])
        bits.append(f"蚕桑着 {arr:.0f}s（標準 {sched:.0f}s・{arr - sched:+.0f}s）")
    else:
        bits.append(f"終わり {run.t_arrival:.0f}s")
    if m.get("dwell_s") is not None:
        bits.append(f"白兎の停車 {float(m['dwell_s']):.0f}s")
    if m.get("reward") is not None:
        bits.append(f"報酬 {float(m['reward']):+.1f}")
    if m.get("failed"):
        bits.append(f"失敗: {m.get('reason') or ''}")
    elif m.get("suspended"):
        bits.append("運転見合わせ")
    return f"{run.label}：" + "・".join(bits)


# =============================================================================
# 描画（運転曲線・ダイヤグラム・列車の動き）
# =============================================================================
class MonitorFigureM:
    """上段の Figure（運転曲線・ダイヤグラム）と下段の Figure（全線・自列車の周り）を管理する。

    blit（差分描画）: 静的な軸・線を一度だけ描いてキャッシュし、動く要素だけを毎フレーム重ねる（drive_monitor.py と同じ）。
    """

    def __init__(self, fig_top: Figure, fig_bottom: Figure, set_info):
        self.fig_top, self.fig_bottom, self.set_info = fig_top, fig_bottom, set_info
        gs_t = fig_top.add_gridspec(1, 2, left=0.055, right=0.915, top=0.83, bottom=0.21, wspace=0.17)
        self.ax_curve = fig_top.add_subplot(gs_t[0, 0])
        self.ax_diag = fig_top.add_subplot(gs_t[0, 1])
        gs_b = fig_bottom.add_gridspec(2, 1, left=0.04, right=0.985, top=0.90, bottom=0.12, hspace=0.62)
        self.ax_line = fig_bottom.add_subplot(gs_b[0, 0])
        self.ax_zoom = fig_bottom.add_subplot(gs_b[1, 0])
        self._suptitle = fig_top.suptitle("ログを読み込んでください", fontsize=11)
        self._legend = None
        self.runs: list = []
        self._bg = {}
        self._dyn = {fig_top: [], fig_bottom: []}
        self.show_post = True
        self.zoom_xlim = ZOOM_PRESETS["600 m"]
        for fig in (fig_top, fig_bottom):
            fig.canvas.mpl_connect("resize_event", lambda _e: self.invalidate_background())

    @property
    def figures(self):
        return (self.fig_top, self.fig_bottom)

    def invalidate_background(self):
        self._bg = {}

    # ---------------------------------------------------------------- 静的描画
    def set_runs(self, runs: list):
        self.runs = runs
        for ax in (self.ax_curve, self.ax_diag, self.ax_line, self.ax_zoom):
            ax.clear()
        for ax in self.fig_top.axes[2:]:          # 前回の副軸を消す
            ax.remove()
        self.invalidate_background()
        self._dyn = {self.fig_top: [], self.fig_bottom: []}
        if not runs:
            self._suptitle.set_text("ログを読み込んでください")
            for fig in self.figures:
                fig.canvas.draw_idle()
            return
        self.route = get_route()
        self._suptitle.set_text(runs[0].caption + "\n" + "　／　".join(result_text(r) for r in runs))
        self._setup_curve()
        self._setup_diag()
        self._setup_line()
        self._setup_zoom()
        self._add_legend()
        for fig in self.figures:
            fig.canvas.draw_idle()

    def _dyn_add(self, fig, *artists):
        self._dyn[fig].extend(artists)
        return artists[0] if len(artists) == 1 else artists

    def _setup_curve(self):
        ax, r0 = self.ax_curve, self.route
        ax.set_title("運転曲線", fontsize=10)
        ax.set_xlabel("位置 [km]")
        ax.set_ylabel("速度 [km/h]")
        ax.grid(True, alpha=0.25)
        xs, ys = [], []
        for sec in r0.limit_secs:
            xs += [sec["start"], sec["start"] + sec["distance"]]
            ys += [sec["speed_limit"], sec["speed_limit"]]
        ax.step(xs, ys, where="post", color=RAIL_COLOR, lw=1.0)
        for xv, vv in r0.vstd:
            ax.plot(xv, vv, color=STD_COLOR, lw=1.0, ls=(0, (4, 3)), zorder=2)
        x0, x1 = r0.stations[0][1], r0.stations[-1][1]
        vmax = max(80.0, max(float(np.nanmax(r.EV[:r.n_ep])) for r in self.runs) + 8.0)
        ax.set_xlim(x0 - 0.05, x1 + 0.05)
        ax.set_ylim(-9, vmax)
        ax.axhline(0.0, color=RAIL_COLOR, lw=1.0)
        for k, (name, x) in enumerate(r0.stations):
            ax.axvline(x, color=RAIL_COLOR, lw=1.6)
            ax.text(x, -1.5, name, ha="left" if k == 0 else "right" if k == len(r0.stations) - 1 else "center",
                    va="top", fontsize=8, color=FG_TEXT, bbox=dict(fc=BG_FIG, ec=RAIL_COLOR, lw=0.5, pad=1.5))
        self.c_ego, self.c_sig, self.c_fwd, self.c_bwd, self.c_heads = [], [], [], [], []
        for i, run in enumerate(self.runs):
            ls = RUN_LINESTYLES[i % 2]
            lc = LineCollection([], linewidths=2.0, linestyles=ls, zorder=4)
            ax.add_collection(lc)
            sig, = ax.plot([], [], color=SIGNAL_COLOR, lw=0.9, alpha=0.75, ls=ls, zorder=3)
            fw, = ax.plot([], [], color=FORWARD_COLOR, ls=":" if i == 0 else (0, (1, 3)), lw=1.6, alpha=1.0 if i == 0 else 0.6, zorder=3)
            bw, = ax.plot([], [], color=BACKWARD_COLOR, ls=":" if i == 0 else (0, (1, 3)), lw=1.6, alpha=1.0 if i == 0 else 0.6, zorder=3)
            he, = ax.plot([], [], "o", ms=7, color=FG_TEXT, mfc=BG_AXES, mew=1.6, zorder=6)
            hf, = ax.plot([], [], "s", ms=5, color=FORWARD_COLOR, zorder=6)
            hb, = ax.plot([], [], "s", ms=5, color=BACKWARD_COLOR, zorder=6)
            self.c_ego.append(lc)
            self.c_sig.append(sig)
            self.c_fwd.append(fw)
            self.c_bwd.append(bw)
            self.c_heads.append((he, hf, hb))
            self._dyn_add(self.fig_top, lc, sig, fw, bw, he, hf, hb)

    def _setup_diag(self):
        ax, r0 = self.ax_diag, self.route
        ax.set_title("ダイヤグラム", fontsize=10)
        ax.set_xlabel("時刻 [s]")
        ax.set_ylabel("位置 [km]")
        ax.grid(True, alpha=0.25)
        t_min = min(float(r.T[0]) for r in self.runs)
        t_max = max(float(r.T[-1] if self.show_post else r.T[r.n_ep - 1]) for r in self.runs)
        t_min = min(t_min, float(np.nanmin([np.nanmin(r.T) for r in self.runs])))
        ys = [s[1] for s in r0.stations]
        y_lo = ys[0]
        if any(r.has_bwd for r in self.runs):
            y_lo = min(y_lo, r0.backward_start[1], *[float(np.nanmin(r.BX)) for r in self.runs if r.has_bwd])
        ax.set_xlim(t_min - 5, t_max + 5)
        ax.set_ylim(y_lo - 0.05, ys[-1] + 0.08)
        names, ticks = [], []
        for name, y in r0.stations:
            ax.axhline(y, color=RAIL_COLOR, lw=1.2)
            names.append(name)
            ticks.append(y)
        if y_lo < ys[0] - 0.01:
            ax.axhline(r0.backward_start[1], color=RAIL_COLOR, lw=0.8, ls="--")
            names.append(r0.backward_start[0])
            ticks.append(r0.backward_start[1])
        st, sx = r0.std_diag
        ax.plot(st, sx, color=STD_COLOR, lw=1.0, ls=(0, (4, 3)), zorder=2)
        sec = ax.secondary_yaxis("right")
        sec.set_yticks(ticks)
        sec.set_yticklabels(names, fontsize=8)
        sec.tick_params(colors=FG_TEXT)
        self.d_ego, self.d_post, self.d_fwd, self.d_bwd, self.d_heads = [], [], [], [], []
        for i, run in enumerate(self.runs):
            ls = RUN_LINESTYLES[i % 2]
            lc = LineCollection([], linewidths=2.0, linestyles=ls, zorder=4)
            ax.add_collection(lc)
            po, = ax.plot([], [], color=POST_COLOR, lw=1.4, ls=(0, (2, 2)), zorder=3)
            fw, = ax.plot([], [], color=FORWARD_COLOR, lw=1.5, ls="-" if i == 0 else "--", alpha=1.0 if i == 0 else 0.6, zorder=3)
            bw, = ax.plot([], [], color=BACKWARD_COLOR, lw=1.5, ls="-" if i == 0 else "--", alpha=1.0 if i == 0 else 0.6, zorder=3)
            he, = ax.plot([], [], "o", ms=6, color=FG_TEXT, mfc=BG_AXES, mew=1.5, zorder=6)
            self.d_ego.append(lc)
            self.d_post.append(po)
            self.d_fwd.append(fw)
            self.d_bwd.append(bw)
            self.d_heads.append(he)
            self._dyn_add(self.fig_top, lc, po, fw, bw, he)
        self.d_cursor = ax.axvline(t_min, color=FG_DIM, lw=1.0, alpha=0.7, zorder=1)
        self._dyn_add(self.fig_top, self.d_cursor)

    def _strip_axes(self, ax, title):
        ax.set_title(title, fontsize=9)
        ax.set_yticks([])
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID_COLOR)
        ax.set_facecolor(BG_FIG)
        ax.tick_params(labelsize=8)

    def _tracks_title(self):
        if len(self.runs) < 2:
            return ""
        return f"　上段＝{self.runs[0].label}・下段＝{self.runs[1].label}"

    def _new_sprite(self, ax, color, zorder=6):
        """列車の絵（AxesImage）を1つ作る。位置と大きさは毎フレーム set_extent で決める。"""
        im = AxesImage(ax, interpolation="nearest", origin="upper", zorder=zorder)
        im.set_data(train_sprite(color))
        im.set_extent((0.0, 1e-9, 0.0, 1e-9))
        im._tint = color
        ax.add_image(im)
        return im

    @staticmethod
    def _tint(im, color):
        if im._tint != color:
            im.set_data(train_sprite(color))
            im._tint = color

    def _new_label(self, ax, color, fig):
        ann = ax.annotate("", xy=(0.0, 0.0), xytext=(0.0, 2.0), textcoords="offset points", ha="left", va="bottom",
                          fontsize=8, color=color, zorder=8, annotation_clip=False)
        self._dyn_add(fig, ann)
        return ann

    @staticmethod
    def _px(ax):
        """軸の1画素あたりのデータの幅 (x, y)。"""
        bb = ax.get_window_extent()
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        return (x1 - x0) / max(bb.width, 1.0), (y1 - y0) / max(bb.height, 1.0)

    @staticmethod
    def _stack_labels(ax, items, dx):
        """[(左端の x〔データ〕, 上端の y〔データ〕, 文字列, 注釈)] を、重ならないよう段に分けて置く。

        左から順に、空いている最も低い段へ入れる。軸の右端からはみ出す札は左へずらす。"""
        x0, x1 = ax.get_xlim()
        width_px = (x1 - x0) / dx
        ends: list = []
        for xl, yt, text, ann in sorted(items, key=lambda t: t[0]):
            w = _text_px(text) + 8.0
            left = float(np.clip((xl - x0) / dx, 0.0, max(width_px - w, 0.0)))
            for lv, e in enumerate(ends):
                if left >= e:
                    ends[lv] = left + w
                    break
            else:
                lv = len(ends)
                ends.append(left + w)
            ann.xy = (x0 + left * dx, yt)
            ann.xyann = (0.0, 2.0 + lv * LABEL_LINE_PT)

    def _setup_line(self):
        """全線の模式図（列車は img/train.bmp の絵を元の画素の大きさで描く＝長さは実際より長い）。"""
        ax, r0 = self.ax_line, self.route
        x0, x1 = r0.stations[0][1], r0.stations[-1][1]
        lo = x0
        if any(r.has_bwd for r in self.runs):
            lo = min(lo, r0.backward_start[1], *[float(np.nanmin(r.BX)) for r in self.runs if r.has_bwd])
        span = x1 - lo
        xmin, xmax = lo - 0.03 * span, x1 + max(0.4, 0.08 * span)
        self.l_xmax = xmax
        n = len(self.runs)
        self.l_ys = [-float(i) for i in range(n)]
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-(n - 1) - 0.40, 0.85)
        ax.set_autoscale_on(False)
        self._strip_axes(ax, "列車の動き（全線・列車の絵は見やすいよう実際より長く表示）" + self._tracks_title())
        sts = list(r0.stations)
        if any(r.has_bwd for r in self.runs):
            sts = [r0.backward_start] + sts
        for y in self.l_ys:
            ax.plot([xmin, xmax], [y, y], color=RAIL_COLOR, lw=2.0, solid_capstyle="butt", zorder=2)
            for _name, x in sts:
                ax.plot([x, x], [y - 0.07, y + 0.07], color=RAIL_COLOR, lw=1.2, zorder=1)
        for name, x in sts:
            ax.annotate(name, xy=(x, self.l_ys[-1]), xytext=(0, -6), textcoords="offset points", ha="center", va="top",
                        fontsize=8, color=FG_TEXT, bbox=dict(fc=BG_AXES, ec=RAIL_COLOR, lw=0.8, boxstyle="round,pad=0.2"))
        self.l_art = []
        for _i in self.l_ys:
            arts = {}
            for key, col in (("bwd", BACKWARD_COLOR), ("ego", MODE_COLORS["normal"]), ("fwd", FORWARD_COLOR)):
                im = self._new_sprite(ax, col)
                ann = self._new_label(ax, FG_TEXT if key == "ego" else col, self.fig_bottom)
                self._dyn_add(self.fig_bottom, im)
                arts[key] = (im, ann)
            self.l_art.append(arts)

    def _setup_zoom(self):
        """自列車の周り（自列車の先頭を0とした実スケール。列車長20m・停止限界）。"""
        ax = self.ax_zoom
        lo, hi = self.zoom_xlim
        n = len(self.runs)
        self.z_ys = [-float(i) for i in range(n)]
        ax.set_xlim(lo, hi)
        ax.set_ylim(-(n - 1) - 0.40, 0.85)
        ax.set_autoscale_on(False)
        self._strip_axes(ax, f"自列車の周り（実スケール・列車長{TRAIN_LEN_M:.0f}m・赤線＝先行に対する停止限界"
                             f"〔先行の後尾から{STOP_LIMIT_M - TRAIN_LEN_M:.0f}m〕）" + self._tracks_title())
        ax.set_xlabel("自列車の先頭からの距離 [m]", fontsize=8)
        n_st = len(self.route.stations) + 1
        edge_tf = blended_transform_factory(ax.transAxes, ax.transData)
        self.z_art = []
        for y in self.z_ys:
            ax.plot([lo, hi], [y, y], color=RAIL_COLOR, lw=2.0, solid_capstyle="butt", zorder=2)
            a = {}
            for key, col in (("bwd", BACKWARD_COLOR), ("ego", MODE_COLORS["normal"]), ("fwd", FORWARD_COLOR)):
                im = self._new_sprite(ax, col)
                ann = self._new_label(ax, FG_TEXT if key == "ego" else col, self.fig_bottom)
                self._dyn_add(self.fig_bottom, im)
                a[key] = (im, ann)
            a["limit"], = ax.plot([], [], color=SIGNAL_COLOR, lw=2.0, zorder=5)
            a["fwd_edge"] = ax.annotate("", xy=(0.995, y), xycoords=edge_tf, xytext=(0, 3), textcoords="offset points",
                                        ha="right", va="bottom", fontsize=8, color=FORWARD_COLOR, zorder=7)
            a["bwd_edge"] = ax.annotate("", xy=(0.005, y), xycoords=edge_tf, xytext=(0, 3), textcoords="offset points",
                                        ha="left", va="bottom", fontsize=8, color=BACKWARD_COLOR, zorder=7)
            a["st"] = []
            for _ in range(n_st):
                ln, = ax.plot([], [], color=RAIL_COLOR, lw=1.4, zorder=1)
                tx = ax.annotate("", xy=(0.0, y), xytext=(0, -6), textcoords="offset points", ha="center", va="top",
                                 fontsize=8, color=FG_TEXT, zorder=3, annotation_clip=False,
                                 bbox=dict(fc=BG_AXES, ec=RAIL_COLOR, lw=0.6, boxstyle="round,pad=0.2"))
                a["st"].append((ln, tx))
            self.z_art.append(a)
            self._dyn_add(self.fig_bottom, a["limit"], a["fwd_edge"], a["bwd_edge"], *[o for st in a["st"] for o in st])

    def _add_legend(self):
        used = []
        for r in self.runs:
            for m in dict.fromkeys(r.mode):
                if m not in used:
                    used.append(m)
        h = [Line2D([], [], color=MODE_COLORS.get(m, FG_DIM), lw=2.4, label=f"自列車（{MODE_LABELS.get(m, m)}）") for m in used]
        if any(r.has_fwd for r in self.runs):
            h.append(Line2D([], [], color=FORWARD_COLOR, ls=":", lw=2.0, label="先行列車"))
        if any(r.has_bwd for r in self.runs):
            h.append(Line2D([], [], color=BACKWARD_COLOR, ls=":", lw=2.0, label="後続列車"))
        h += [Line2D([], [], color=SIGNAL_COLOR, lw=1.0, label="信号現示"),
              Line2D([], [], color=RAIL_COLOR, lw=1.0, label="制限速度"),
              Line2D([], [], color=STD_COLOR, lw=1.0, ls=(0, (4, 3)), label="標準運転曲線・標準ダイヤ")]
        if any(r.T.size > r.n_ep for r in self.runs):
            h.append(Line2D([], [], color=POST_COLOR, lw=1.4, ls=(0, (2, 2)), label="着いたあと（仮定）"))
        if len(self.runs) > 1:
            h.append(Line2D([], [], color=FG_DIM, ls="--", lw=2.0, label=f"比較: {self.runs[1].label}（破線）"))
        if self._legend is not None:
            self._legend.remove()
        self._legend = self.fig_top.legend(handles=h, loc="lower center", ncol=min(len(h), 6), fontsize=8,
                                           frameon=False, bbox_to_anchor=(0.5, 0.0))
        for txt in self._legend.get_texts():
            txt.set_color(FG_TEXT)

    # ------------------------------------------------------------ フレーム更新
    def _blit(self, fig):
        arts = self._dyn[fig]
        if self._bg.get(fig) is None:
            vis = [a.get_visible() for a in arts]
            for a in arts:
                a.set_visible(False)
            fig.canvas.draw()
            self._bg[fig] = fig.canvas.copy_from_bbox(fig.bbox)
            for a, v in zip(arts, vis):
                a.set_visible(v)
        fig.canvas.restore_region(self._bg[fig])
        for a in arts:
            if a.get_visible():
                a.axes.draw_artist(a)
        fig.canvas.blit(fig.bbox)

    @staticmethod
    def _segments(x, y):
        pts = np.column_stack([x, y]).reshape(-1, 1, 2)
        return np.concatenate([pts[:-1], pts[1:]], axis=1)

    def index(self, run: RunM, sim_t: float) -> int:
        last = len(run.T) - 1 if self.show_post else run.n_ep - 1
        return int(np.clip(np.searchsorted(run.T, sim_t, side="right") - 1, 0, last))

    def update(self, sim_t: float):
        if not self.runs:
            return
        states = []
        for i, run in enumerate(self.runs):
            k = self.index(run, sim_t)
            ke = min(k, run.n_ep - 1)
            self._update_curve(i, run, k, ke)
            self._update_diag(i, run, k, ke)
            self._update_line(i, run, k, ke)
            self._update_zoom(i, run, k, ke)
            states.append((run, k, ke))
        self.d_cursor.set_xdata([sim_t, sim_t])
        self.set_info(states)
        for fig in self.figures:
            try:
                self._blit(fig)
            except Exception:          # noqa: BLE001
                self._bg.pop(fig, None)
                fig.canvas.draw_idle()

    def _ego_colors(self, run, ke):
        return [MODE_COLORS.get(m, FG_DIM) for m in run.mode[1:ke + 1]]

    def _update_curve(self, i, run, k, ke):
        if ke >= 1:
            self.c_ego[i].set_segments(self._segments(run.EX[:ke + 1], run.EV[:ke + 1]))
            self.c_ego[i].set_color(self._ego_colors(run, ke))
            self.c_sig[i].set_data(run.EX[1:ke + 1], np.where(run.dwell[1:ke + 1], np.nan, run.sig[1:ke + 1]))
        else:
            self.c_ego[i].set_segments([])
            self.c_sig[i].set_data([], [])
        self.c_fwd[i].set_data(run.FX[:k + 1], run.FV[:k + 1])
        self.c_bwd[i].set_data(run.BX[:k + 1], run.BV[:k + 1])
        he, hf, hb = self.c_heads[i]
        he.set_data([run.EX[k]], [run.EV[k]])
        hf.set_data([run.FX[k]], [run.FV[k]])
        hb.set_data([run.BX[k]], [run.BV[k]])

    def _update_diag(self, i, run, k, ke):
        if ke >= 1:
            self.d_ego[i].set_segments(self._segments(run.T[:ke + 1], run.EX[:ke + 1]))
            self.d_ego[i].set_color(self._ego_colors(run, ke))
        else:
            self.d_ego[i].set_segments([])
        if k >= run.n_ep:
            self.d_post[i].set_data(run.T[run.n_ep - 1:k + 1], run.EX[run.n_ep - 1:k + 1])
        else:
            self.d_post[i].set_data([], [])
        self.d_fwd[i].set_data(run.T[:k + 1], run.FX[:k + 1])
        self.d_bwd[i].set_data(run.T[:k + 1], run.BX[:k + 1])
        self.d_heads[i].set_data([run.T[k]], [run.EX[k]])

    def _ego_state_text(self, run, k, ke):
        if k >= run.n_ep:
            return "自列車（着いたあと・仮定）"
        r = run.info[ke]
        if run.dwell[ke]:
            return f"自列車 停車中 {_f(r, 'dwell_elapsed', 0.0):.0f}s"
        return f"自列車 {run.EV[k]:.0f}km/h"

    @staticmethod
    def _other_state(run, k, key):
        v = run.FV[k] if key == "fwd" else run.BV[k]
        stopped = bool(np.isfinite(v) and v < 0.5)
        if key == "bwd" and k < run.n_ep and run.b_dwell[min(k, len(run.b_dwell) - 1)]:
            stopped = True
        return "停車" if stopped else f"{v:.0f}km/h"

    def _ego_color(self, run, k, ke):
        return MODE_COLORS.get(run.mode[ke], FG_DIM) if k < run.n_ep else POST_COLOR

    def _update_line(self, i, run, k, ke):
        ax = self.ax_line
        dx, dy = self._px(ax)
        hpx, wpx = sprite_shape()
        sc = max(1, min(SPRITE_SCALE_MAX, int(0.42 / dy // hpx)))      # 線路の間隔（1）の4割に収まる整数倍
        wd, hd = wpx * sc * dx, hpx * sc * dy
        y = self.l_ys[i]
        x_end = self.route.stations[-1][1]
        items = []
        for key, x, color, text in (
                ("ego", run.EX[k], self._ego_color(run, k, ke), self._ego_state_text(run, k, ke)),
                ("fwd", run.FX[k], FORWARD_COLOR, None),
                ("bwd", run.BX[k], BACKWARD_COLOR, None)):
            im, ann = self.l_art[i][key]
            if not np.isfinite(x):
                im.set_visible(False)
                ann.set_visible(False)
                continue
            if text is None:
                text = ("先行 " if key == "fwd" else "後続 ") + self._other_state(run, k, key)
            if x > self.l_xmax - 0.2 * wd:          # 蚕桑の先へ進んだ列車は右端に置き、蚕桑からの距離を書く
                text += f"（蚕桑の先 {x - x_end:.1f}km ▶）"
                x = self.l_xmax - 0.2 * wd
            im.set_visible(True)
            ann.set_visible(True)
            self._tint(im, color)
            im.set_extent((x - wd, x, y, y + hd))
            ann.set_text(text)
            items.append((x - wd, y + hd, text, ann))
        self._stack_labels(ax, items, dx)

    def _update_zoom(self, i, run, k, ke):
        ax = self.ax_zoom
        a, y = self.z_art[i], self.z_ys[i]
        dx, dy = self._px(ax)
        hpx, wpx = sprite_shape()
        hd = (TRAIN_LEN_M / dx) * (hpx / wpx) * dy          # 実スケールの長さ20m に合わせ、絵の縦横の比を保つ
        interp = "nearest" if TRAIN_LEN_M / dx >= 0.9 * wpx else "antialiased"
        xe = float(run.EX[k])
        lo, hi = self.zoom_xlim
        items = []
        im, ann = a["ego"]
        self._tint(im, self._ego_color(run, k, ke))
        im.set_interpolation(interp)
        im.set_extent((-TRAIN_LEN_M, 0.0, y, y + hd))
        txt = self._ego_state_text(run, k, ke)
        ann.set_text(txt)
        items.append((-TRAIN_LEN_M, y + hd, txt, ann))
        # 先行・後続
        for key in ("fwd", "bwd"):
            im, ann = a[key]
            edge = a[f"{key}_edge"]
            xo = run.FX[k] if key == "fwd" else run.BX[k]
            if not np.isfinite(xo):
                im.set_visible(False)
                ann.set_visible(False)
                edge.set_text("")
                if key == "fwd":
                    a["limit"].set_data([], [])
                continue
            rel = (xo - xe) * 1000.0                         # 先頭の位置（自列車の先頭が0）
            state = self._other_state(run, k, key)
            if key == "fwd":
                gap = rel - TRAIN_LEN_M                       # 自列車の先頭から先行の後尾まで
                txt = f"先行 {state}・後尾まで {gap:,.0f}m"
                lim = rel - STOP_LIMIT_M
                a["limit"].set_data(([lim, lim], [y - 0.05, y + 1.4 * hd]) if lo < lim < hi else ([], []))
                visible = lo < rel and rel - TRAIN_LEN_M < hi
                edge_txt = f"先行 {state}・後尾まで {gap:,.0f} m ▶" if rel > 0 else ""
            else:
                gap = -rel - TRAIN_LEN_M                      # 自列車の後尾から後続の先頭まで
                txt = f"後続 {state}・自列車まで {gap:,.0f}m"
                visible = rel - TRAIN_LEN_M > lo - TRAIN_LEN_M and rel < hi
                edge_txt = f"◀ 後続 {state}・自列車の後尾まで {gap:,.0f} m"
            if visible:
                im.set_visible(True)
                ann.set_visible(True)
                im.set_interpolation(interp)
                im.set_extent((rel - TRAIN_LEN_M, rel, y, y + hd))
                ann.set_text(txt)
                items.append((rel - TRAIN_LEN_M, y + hd, txt, ann))
                edge.set_text("")
            else:
                im.set_visible(False)
                ann.set_visible(False)
                edge.set_text(edge_txt)
        self._stack_labels(ax, items, dx)
        # 駅
        sts = list(self.route.stations) + ([self.route.backward_start] if run.has_bwd else [])
        for j, (ln, tx) in enumerate(a["st"]):
            if j < len(sts):
                name, sx = sts[j]
                rel = (sx - xe) * 1000.0
                if lo < rel < hi:
                    ln.set_data([rel, rel], [y - 0.10, y + 0.10])
                    tx.xy = (rel, y)
                    tx.set_text(name)
                    tx.set_visible(True)
                    continue
            ln.set_data([], [])
            tx.set_visible(False)


# =============================================================================
# 実況（Qt のラベルに HTML の表で描く）
# =============================================================================
def _sec_name(run: RunM, r: dict, ke: int) -> str:
    st = get_route().stations
    sec = int(_f(r, "section", 0.0)) if np.isfinite(_f(r, "section")) else 0
    sec = int(np.clip(sec, 0, len(st) - 2))
    if run.dwell[ke]:
        return f"{st[sec][0]}に停車中"
    return f"{st[sec][0]} → {st[sec + 1][0]}"


def _q_text(r: dict, dwelling: bool) -> str:
    qc, qp, qb = (_f(r, k) for k in ("q_coasting", "q_acceleration", "q_deceleration"))
    if not np.isfinite(qp) and not np.isfinite(qb):
        return "―"
    if dwelling:
        return f"発車 {qp:.2f}／待機 {qb:.2f}"
    return f"惰 {qc:.2f}／力 {qp:.2f}／制 {qb:.2f}"


def _other_rows(c: dict, run: RunM, k: int, ke: int, r: dict, post: bool, dim: str):
    """実況の先行・後続・指令の行。"""
    c["■ 先行列車"] = ""
    if run.has_fwd and np.isfinite(run.FX[k]):
        gap = (run.FX[k] - run.EX[k]) * 1000.0 - TRAIN_LEN_M
        stopped = np.isfinite(run.FV[k]) and run.FV[k] < 0.5
        c["後尾まで"] = f"{gap:,.0f} m" + ("" if post else f" {dim}（停止限界まで {_f(r, 'dist_to_stop_limit'):,.0f} m）</span>")
        fd = _f(r, "forward_dwell_elapsed", 0.0)
        c["先行の状態"] = (f"停車中 {fd:.0f} s" if stopped and fd > 0 and not post else "停車中" if stopped
                      else f"{run.FV[k]:.0f} km/h で走行中")
        if not post:
            c["次駅の発車"] = _s(r, "forward_departed_next") or "―"
            cr = _f(r, "forward_clear_remaining_time")
            c["クリア残（見込み）"] = f"{cr:.0f} s" if np.isfinite(cr) else "―"
    else:
        c["後尾まで"] = f"{dim}― （先行列車なし）</span>"
    c["■ 後続列車"] = ""
    if run.has_bwd and np.isfinite(run.BX[k]):
        gap = (run.EX[k] - run.BX[k]) * 1000.0 - TRAIN_LEN_M
        stopped = (np.isfinite(run.BV[k]) and run.BV[k] < 0.5) or (not post and bool(run.b_dwell[ke]))
        c["自列車の後尾まで"] = f"{gap:,.0f} m"
        c["後続の状態"] = "停車中" if stopped else f"{run.BV[k]:.0f} km/h で走行中"
        if not post:
            c["後続の遅れ"] = f"{_f(r, 'backward_train_delay', 0.0):+.0f} s"
            hd = _f(r, "headway_deviation")
            c["間隔の乖離"] = f"{hd:+.0f} s" if np.isfinite(hd) else "―"
    else:
        c["自列車の後尾まで"] = f"{dim}― （後続列車なし）</span>"
    if not post:
        c["指令"] = _s(r, "dispatch_info") or "指令なし"


def build_info_html(states: list) -> str:
    """[(RunM, 全体の添字, 走行の添字)] → 実況の表の HTML（比べるときは横に並べる）。"""
    if not states:
        return ""
    dim = f'<span style="color:{FG_DIM};">'
    cols = []
    for run, k, ke in states:
        r = run.info[ke] if run.info else {}
        post = k >= run.n_ep
        dw = bool(run.dwell[ke])
        c = {}
        c["■ 自列車"] = ""
        c["時刻"] = f"{run.T[k]:.1f} s" + (f" {dim}（着いたあと）</span>" if post else "")
        if post:
            x_end = get_route().stations[-1][1]
            c["区間・状態"] = ("蚕桑を発車（仮定: 標準停車30秒のあと先行と同じ走り）" if run.EX[k] > x_end + 1e-3
                           else "蚕桑に到着（以後は仮定: 標準停車30秒）")
            c["速度"] = f"{run.EV[k]:.1f} km/h"
            c["遅れ（蚕桑着）"] = f"{_f(r, 'total_delay', 0.0):+.1f} s"
            _other_rows(c, run, k, ke, r, post, dim)
            cols.append(c)
            continue
        c["区間・状態"] = _sec_name(run, r, ke)
        mode = run.mode[ke]
        c["モード"] = f'<span style="color:{MODE_COLORS.get(mode, FG_DIM)};">■</span> {MODE_LABELS.get(mode, mode)}'
        a = int(run.action[ke])
        c["ノッチ"] = "―" if a < 0 else (DWELL_NOTCH_JA.get(a, "-") if dw else RUN_NOTCH_JA.get(a, "-"))
        if run.kind == "ato" and _s(r, "ato_state"):
            c["ノッチ"] += f" {dim}（ATO: {_s(r, 'ato_state')}）</span>"
        vstd = _f(r, "v_std")
        c["速度"] = (f"{run.EV[k]:.1f} km/h" + (f" {dim}（標準 {vstd:.1f}・差 {run.EV[k] - vstd:+.1f}）</span>"
                                             if np.isfinite(vstd) and not dw and not post else ""))
        c["信号現示／制限"] = f"{_f(r, 'signal_speed'):.1f}／{_f(r, 'speed_limit'):.0f} km/h"
        c["勾配"] = f"{_f(r, 'current_gradient', 0.0):+.1f} ‰" if np.isfinite(_f(r, "current_gradient")) else "―"
        if dw:
            sd = _f(r, "sched_dep_remaining")
            c["停車"] = (f"{_f(r, 'dwell_elapsed', 0.0):.0f} s" +
                       (f" {dim}（ダイヤの発車まで {sd:.0f} s）</span>" if np.isfinite(sd) and sd > 0 else ""))
        else:
            c["次駅まで"] = f"{_f(r, 'dist_to_next_station'):.0f} m"
        c["遅れ"] = f"{_f(r, 'total_delay', 0.0):+.1f} s"
        lr = _f(r, "llm_reward")
        c["評価値（報酬NN）"] = f"{lr:.2f}" if np.isfinite(lr) else "―"
        c["Q値"] = _q_text(r, dw)
        _other_rows(c, run, k, ke, r, post, dim)
        cols.append(c)

    keys = []
    for c in cols:
        for key in c:
            if key not in keys:
                keys.append(key)
    multi = len(cols) > 1
    html = [f'<table cellspacing="0" cellpadding="2" width="100%" style="color:{FG_TEXT};">']
    if multi:
        heads = "".join(f'<th align="right">{run.label}</th>' for run, _k, _ke in states)
        html.append(f'<tr><th align="left" style="color:{FG_DIM};">項目</th>{heads}</tr>')
    for key in keys:
        if key.startswith("■"):
            html.append(f'<tr><td colspan="{len(cols) + 1}" style="color:{FG_DIM}; padding-top:5px;"><b>{key}</b></td></tr>')
            continue
        cells = "".join(f'<td align="right"><b>{c.get(key, "")}</b></td>' for c in cols)
        html.append(f'<tr><td style="color:{FG_DIM};">{key}</td>{cells}</tr>')
    html.append("</table>")
    iv_html = []
    # 列車間隔（白兎・蚕桑の到着と出発）。自列車が着いたあとに出す
    for run, k, _ke in states:
        if k >= run.n_ep - 1 and run.intervals:
            iv_html.append(f'<div style="color:{FG_DIM}; margin-top:6px;"><b>列車間隔（{run.label}）</b> 標準はどちらも'
                        f'{CFG.STD_DEPARTURE_INTERVAL:.0f}秒</div>')
            iv_html.append(f'<table cellspacing="0" cellpadding="2" style="color:{FG_TEXT};">'
                        f'<tr style="color:{FG_DIM};"><td>駅</td><td align="right">先行→自列車</td>'
                        f'<td align="right">自列車→後続</td><td align="right">差</td></tr>')
            for iv in run.intervals:
                fe, eb, df_ = iv.get("先行→自列車[s]"), iv.get("自列車→後続[s]"), iv.get("間隔の差[s]")
                fmt = (lambda v: "―" if v is None or (isinstance(v, float) and v != v) else f"{float(v):.0f} s")
                mark = "※" if iv.get("自列車の時刻は仮定") else ""
                iv_html.append(f'<tr><td>{iv.get("駅")}{iv.get("種別")}{mark}</td><td align="right">{fmt(fe)}</td>'
                            f'<td align="right">{fmt(eb)}</td><td align="right">{fmt(df_)}</td></tr>')
            iv_html.append(f'</table><div style="color:{FG_DIM};">※ 自列車の蚕桑の発車は仮定</div>')
    if iv_html:
        html = iv_html + ['<div style="margin-top:6px;"></div>'] + html
    return "".join(html)


# =============================================================================
# メインウィンドウ
# =============================================================================
EXTRA_STYLESHEET = f"""
QComboBox {{ background: {BG_AXES}; border: 1px solid {GRID_COLOR}; border-radius: 4px; padding: 3px 6px; color: {FG_TEXT}; }}
QComboBox QAbstractItemView {{ background: {BG_AXES}; color: {FG_TEXT}; selection-background-color: #293142; }}
QCheckBox {{ color: {FG_TEXT}; }}
"""


def list_cycles(run_dir: str) -> list:
    cyc = set()
    for p in os.listdir(run_dir):
        m = CSV_NAME_RE.match(p)
        if m:
            cyc.add(int(m.group(1)))
    return sorted(cyc)


def list_cases(run_dir: str, cycle: int) -> list:
    """[(ケース, 表示名)]"""
    out = []
    for p in glob.glob(os.path.join(run_dir, f"{cycle}_*.csv")):
        m = CSV_NAME_RE.match(os.path.basename(p))
        if not m or int(m.group(1)) != cycle:
            continue
        ci = int(m.group(2))
        cap = ""
        mp = os.path.splitext(p)[0] + "_meta.json"
        if os.path.exists(mp):
            try:
                with open(mp, encoding="utf-8") as f:
                    mj = json.load(f)
                cap = mj.get("caption") or mj.get("desc") or ""
                if mj.get("failed"):
                    cap += f"  ［失敗: {mj.get('reason') or ''}］"
            except Exception:          # noqa: BLE001
                pass
        out.append((ci, cap or f"test{ci}"))
    return sorted(out)


class MonitorWindowM(QtWidgets.QMainWindow):
    FPS = 20

    def __init__(self, initial_paths: Optional[list] = None):
        super().__init__()
        if getattr(DM, "JP_FONT", None) is None:          # 黒背景のテーマと日本語フォント（main から呼ばれていなければここで）
            setup_fonts()
        self.setWindowTitle("運転曲線モニター（複数駅間・複数列車）")
        self.resize(1560, 980)
        self.setStyleSheet(DARK_STYLESHEET + EXTRA_STYLESHEET)
        self.runs: list = []
        self._cache: dict = {}
        self.sim_t, self.t_start, self.t_end = 0.0, 0.0, 1.0
        self._slider_busy = False
        self._combo_busy = False
        self.run_dir: Optional[str] = None

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.addLayout(self._build_file_bar())
        self.fig_top = Figure(figsize=(15, 5.2), dpi=100)
        self.canvas_top = FigureCanvas(self.fig_top)
        lay.addWidget(self.canvas_top, stretch=5)
        lower = QtWidgets.QHBoxLayout()
        self.fig_bottom = Figure(figsize=(9, 3.6), dpi=100)
        self.canvas_bottom = FigureCanvas(self.fig_bottom)
        lower.addWidget(self.canvas_bottom, stretch=3)
        lower.addWidget(self._build_info_panel(), stretch=2)
        lay.addLayout(lower, stretch=4)
        self.monitor = MonitorFigureM(self.fig_top, self.fig_bottom, self._set_info)
        lay.addLayout(self._build_control_bar())
        self.status = self.statusBar()
        self.status.showMessage("ログ（data_ymulti/<run>/<サイクル>_<ケース>.csv）を開いてください")
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(int(1000 / self.FPS))
        self.timer.timeout.connect(self._on_tick)
        self._clock = QtCore.QElapsedTimer()
        if initial_paths:
            self._load_paths(initial_paths)

    # ------------------------------------------------------------------- UI
    def _build_file_bar(self):
        box = QtWidgets.QVBoxLayout()
        row1 = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("ログ1 を開く…")
        b1.clicked.connect(lambda: self._choose_file(0))
        self.lbl1 = QtWidgets.QLabel("（未選択）")
        self.lbl1.setStyleSheet(f"color:{FG_DIM};")
        self.lbl1.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)   # 長いパスで窓を広げない
        row1.addWidget(b1)
        row1.addWidget(self.lbl1, stretch=1)
        row1.addWidget(QtWidgets.QLabel("サイクル:"))
        self.cmb_cycle = QtWidgets.QComboBox()
        self.cmb_cycle.setMinimumWidth(90)
        self.cmb_cycle.currentIndexChanged.connect(self._on_cycle)
        row1.addWidget(self.cmb_cycle)
        row1.addWidget(QtWidgets.QLabel("ケース:"))
        self.cmb_case = QtWidgets.QComboBox()
        self.cmb_case.setMinimumWidth(420)
        self.cmb_case.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_case.setMinimumContentsLength(30)
        self.cmb_case.currentIndexChanged.connect(self._on_case)
        row1.addWidget(self.cmb_case, stretch=2)
        row2 = QtWidgets.QHBoxLayout()
        b2 = QtWidgets.QPushButton("ログ2（比較）を開く…")
        b2.clicked.connect(lambda: self._choose_file(1))
        self.lbl2 = QtWidgets.QLabel("（未選択）")
        self.lbl2.setStyleSheet(f"color:{FG_DIM};")
        self.lbl2.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.btn_ato = QtWidgets.QPushButton("既存ATOと比べる")
        self.btn_ato.setEnabled(False)
        self.btn_ato.clicked.connect(self._load_ato)
        bc = QtWidgets.QPushButton("比較をクリア")
        bc.clicked.connect(self._clear_second)
        self.chk_post = QtWidgets.QCheckBox("着いたあとも再生（後続の到着まで）")
        self.chk_post.setChecked(True)
        self.chk_post.toggled.connect(self._on_post_toggled)
        row2.addWidget(b2)
        row2.addWidget(self.lbl2, stretch=1)
        row2.addWidget(self.btn_ato)
        row2.addWidget(bc)
        row2.addSpacing(12)
        row2.addWidget(self.chk_post)
        box.addLayout(row1)
        box.addLayout(row2)
        return box

    def _build_info_panel(self):
        box = QtWidgets.QGroupBox("実況")
        inner = QtWidgets.QVBoxLayout(box)
        self.info_label = QtWidgets.QLabel("")
        self.info_label.setTextFormat(QtCore.Qt.RichText)
        self.info_label.setAlignment(QtCore.Qt.AlignTop)
        self.info_label.setStyleSheet(f"font-size: 12px; color:{FG_TEXT};")
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(self.info_label)
        inner.addWidget(scroll)
        return box

    def _set_info(self, states):
        html = build_info_html(states)
        if html != getattr(self, "_info_html", None):
            self._info_html = html
            self.info_label.setText(html)

    def _build_control_bar(self):
        bar = QtWidgets.QHBoxLayout()
        self.btn_start = QtWidgets.QPushButton("▶ 開始")
        self.btn_stop = QtWidgets.QPushButton("■ 停止")
        self.btn_reset = QtWidgets.QPushButton("⟲ リセット")
        for b in (self.btn_start, self.btn_stop, self.btn_reset):
            b.setMinimumWidth(100)
            b.setEnabled(False)
            bar.addWidget(b)
        self.btn_start.clicked.connect(self.start)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_reset.clicked.connect(self.reset)
        bar.addSpacing(12)
        bar.addWidget(QtWidgets.QLabel("倍速:"))
        self.spin_speed = QtWidgets.QDoubleSpinBox()
        self.spin_speed.setRange(0.1, 100.0)
        self.spin_speed.setSingleStep(1.0)
        self.spin_speed.setValue(5.0)
        self.spin_speed.setDecimals(1)
        self.spin_speed.setSuffix(" ×")
        bar.addWidget(self.spin_speed)
        bar.addSpacing(12)
        bar.addWidget(QtWidgets.QLabel("自列車の周り:"))
        self.cmb_zoom = QtWidgets.QComboBox()
        for key in ZOOM_PRESETS:
            self.cmb_zoom.addItem(key)
        self.cmb_zoom.setCurrentText("600 m")          # MonitorFigureM の既定と同じ
        self.cmb_zoom.currentTextChanged.connect(self._on_zoom)
        bar.addWidget(self.cmb_zoom)
        bar.addSpacing(12)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 2000)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._on_slider)
        bar.addWidget(self.slider, stretch=1)
        self.time_label = QtWidgets.QLabel("t =    0.0 s")
        self.time_label.setMinimumWidth(130)
        font = QtGui.QFont("monospace")
        font.setStyleHint(QtGui.QFont.TypeWriter)
        self.time_label.setFont(font)
        bar.addWidget(self.time_label)
        return bar

    # ---------------------------------------------------------------- ファイル
    def _choose_file(self, slot):
        start = os.path.dirname(self.runs[0].path) if self.runs else os.path.join(BASE_DIR, "data_ymulti")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "テストケースの記録（CSV）を選ぶ", start,
                                                        "CSVファイル (*.csv);;すべて (*)")
        if not path:
            return
        paths = [r.path for r in self.runs]
        while len(paths) <= slot:
            paths.append(None)
        paths[slot] = path
        self._load_paths([p for p in paths if p])

    def _clear_second(self):
        if len(self.runs) > 1:
            self._load_paths([self.runs[0].path])

    def _get_run(self, path, meta_hint=None):
        key = (os.path.abspath(path), os.path.getmtime(path))
        if key not in self._cache:
            self._cache[key] = load_run(path, meta_hint=meta_hint)
        return self._cache[key]

    def _load_paths(self, paths):
        runs, notes = [], []
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        self.status.showMessage("記録したノッチで再生して読み込んでいます…")
        QtWidgets.QApplication.processEvents()
        try:
            for i, p in enumerate(paths[:2]):
                try:
                    run = self._get_run(p, meta_hint=runs[0].meta if runs else None)
                except Exception as e:          # noqa: BLE001
                    QtWidgets.QApplication.restoreOverrideCursor()
                    QtWidgets.QMessageBox.critical(self, "読み込みエラー", f"{os.path.basename(p)} を読み込めませんでした。\n\n{e}")
                    return
                runs.append(run)
                notes += [f"{run.label}: {n}" for n in run.notes]
        finally:
            if QtWidgets.QApplication.overrideCursor() is not None:
                QtWidgets.QApplication.restoreOverrideCursor()
        if not runs:
            return
        self.stop()
        self.runs = runs
        self.monitor.show_post = self.chk_post.isChecked()
        self.monitor.set_runs(runs)
        self._update_range()
        self.lbl1.setText(os.path.relpath(runs[0].path, BASE_DIR))
        self.lbl1.setToolTip(runs[0].path)
        self.lbl2.setText(os.path.relpath(runs[1].path, BASE_DIR) if len(runs) > 1 else "（未選択）")
        self.lbl2.setToolTip(runs[1].path if len(runs) > 1 else "")
        for b in (self.btn_start, self.btn_stop, self.btn_reset):
            b.setEnabled(True)
        self.slider.setEnabled(True)
        self._sync_combos(runs[0])
        self._update_ato_button()
        self.reset()
        src = "・".join(f"{r.label}＝{'再生' if r.source == 'replay' else 'CSV から復元'}" for r in runs)
        msg = f"{len(runs)}件を読み込みました（{self.t_start:.0f}〜{self.t_end:.0f} s・{src}）"
        if notes:
            msg += " ｜ " + " ／ ".join(dict.fromkeys(notes))
        self.status.setToolTip(msg)
        self.status.showMessage(msg)

    def _update_range(self):
        self.t_start = min(float(r.T[0]) for r in self.runs)
        self.t_end = max(float(r.T[-1] if self.monitor.show_post else r.T[r.n_ep - 1]) for r in self.runs)

    def _on_zoom(self, key):
        self.monitor.zoom_xlim = ZOOM_PRESETS.get(key, ZOOM_PRESETS["600 m"])
        if self.runs:
            self.monitor.set_runs(self.runs)
            self._refresh()

    def _on_post_toggled(self, on):
        if not self.runs:
            return
        self.monitor.show_post = bool(on)
        self.monitor.set_runs(self.runs)
        self._update_range()
        self.sim_t = min(self.sim_t, self.t_end)
        self._refresh()

    # ----------------------------------------------------------- サイクル・ケース
    def _sync_combos(self, run):
        cyc, ci = _parse_name(run.path)
        if run.kind != "dqn" or cyc is None:
            return
        self._combo_busy = True
        try:
            d = os.path.dirname(run.path)
            if d != self.run_dir:
                self.run_dir = d
                self.cmb_cycle.clear()
                for c in list_cycles(d):
                    self.cmb_cycle.addItem(str(c), c)
            self.cmb_cycle.setCurrentIndex(max(0, self.cmb_cycle.findData(cyc)))
            self._fill_cases(cyc)
            self.cmb_case.setCurrentIndex(max(0, self.cmb_case.findData(ci)))
        finally:
            self._combo_busy = False

    def _fill_cases(self, cyc):
        self.cmb_case.clear()
        for ci, cap in list_cases(self.run_dir, cyc):
            self.cmb_case.addItem(cap if cap.startswith("test") else f"test{ci}：{cap}", ci)

    def _on_cycle(self, _i):
        if self._combo_busy or self.run_dir is None or self.cmb_cycle.currentData() is None:
            return
        cyc = int(self.cmb_cycle.currentData())
        cur = self.cmb_case.currentData()
        self._combo_busy = True
        try:
            self._fill_cases(cyc)
            if cur is not None and self.cmb_case.findData(cur) >= 0:
                self.cmb_case.setCurrentIndex(self.cmb_case.findData(cur))
        finally:
            self._combo_busy = False
        self._on_case(0)

    def _on_case(self, _i):
        if self._combo_busy or self.run_dir is None or self.cmb_case.currentData() is None:
            return
        cyc, ci = int(self.cmb_cycle.currentData()), int(self.cmb_case.currentData())
        p1 = os.path.join(self.run_dir, f"{cyc}_{ci}.csv")
        paths = [p1]
        if len(self.runs) > 1:          # 比較も同じケースに切り替える（あれば）
            p2 = self._same_case(self.runs[1], ci)
            if p2 and os.path.exists(p2):
                paths.append(p2)
        self._load_paths(paths)

    @staticmethod
    def _same_case(run, ci):
        d = os.path.dirname(run.path)
        cyc, _ = _parse_name(run.path)
        if cyc is not None:
            return os.path.join(d, f"{cyc}_{ci}.csv")
        return os.path.join(d, f"{ci}.csv")

    def _ato_path(self):
        if not self.runs or self.runs[0].kind != "dqn":
            return None
        cyc, ci = _parse_name(self.runs[0].path)
        if ci is None:
            return None
        cands = []
        if cyc is not None:
            cands.append(os.path.join(os.path.dirname(self.runs[0].path), "ATOとの比較", str(cyc), "ATO走行", f"{ci}.csv"))
        # run に無ければ ato_curve_ymulti の既存 ATO（今のテストケースで作ったもの）。ケースの名前が同じときだけ使う
        ato_dir = os.path.join(BASE_DIR, "ato_curve_ymulti", str(self.runs[0].meta.get("stop_mode") or "precise"))
        try:
            summ = pd.read_csv(os.path.join(ato_dir, "まとめ.csv"), encoding="utf-8-sig")
            names = dict(zip(summ["ケース"].astype(int), summ["名前"].astype(str)))
            if names.get(ci) == str(self.runs[0].meta.get("desc")):
                cands.append(os.path.join(ato_dir, f"{ci}.csv"))
        except Exception:          # noqa: BLE001
            pass
        return next((p for p in cands if os.path.exists(p)), None)

    def _update_ato_button(self):
        p = self._ato_path()
        self.btn_ato.setEnabled(p is not None)
        if p is None and self.runs:
            cyc, ci = _parse_name(self.runs[0].path)
            run_dir = os.path.relpath(os.path.dirname(self.runs[0].path), BASE_DIR)
            self.btn_ato.setToolTip("既存ATO の走行記録がありません。作るには:\n"
                                    f"uv run python ato_curve_ymulti.py {run_dir} {cyc} --cases {ci}")
        else:
            self.btn_ato.setToolTip(p or "")

    def _load_ato(self):
        p = self._ato_path()
        if p:
            self._load_paths([self.runs[0].path, p])

    # ------------------------------------------------------------------ 再生
    def start(self):
        if not self.runs:
            return
        if self.sim_t >= self.t_end:
            self.sim_t = self.t_start
        self._clock.start()
        self.timer.start()

    def stop(self):
        self.timer.stop()

    def reset(self):
        self.stop()
        self.sim_t = self.t_start
        self._refresh()

    def _on_tick(self):
        el = min(self._clock.restart() / 1000.0, 1.0)
        self.sim_t += el * self.spin_speed.value()
        if self.sim_t >= self.t_end:
            self.sim_t = self.t_end
            self.stop()
        self._refresh()

    def _on_slider(self, value):
        if self._slider_busy or not self.runs:
            return
        self.stop()
        self.sim_t = self.t_start + (self.t_end - self.t_start) * value / 2000.0
        self._refresh(update_slider=False)

    def _refresh(self, update_slider=True):
        if not self.runs:
            return
        self.monitor.update(self.sim_t)
        post = any(self.monitor.index(r, self.sim_t) >= r.n_ep for r in self.runs)
        self.time_label.setText(f"t = {self.sim_t:6.1f} s" + ("＊" if post else ""))
        if update_slider:
            span = max(self.t_end - self.t_start, 1e-9)
            self._slider_busy = True
            self.slider.setValue(int((self.sim_t - self.t_start) / span * 2000))
            self._slider_busy = False


def resolve_paths(args) -> list:
    """コマンドラインの引数（CSV か run のフォルダ）→ 読み込む CSV のパス。"""
    out = []
    for p in args.paths:
        if os.path.isdir(p):
            cycles = list_cycles(p)
            if not cycles:
                raise SystemExit(f"テストケースの記録（<サイクル>_<ケース>.csv）がありません: {p}")
            cyc = args.cycle if args.cycle is not None else cycles[-1]
            out.append(os.path.join(p, f"{cyc}_{args.case}.csv"))
        else:
            out.append(p)
    for p in out:
        if not os.path.exists(p):
            raise SystemExit(f"見つかりません: {p}")
    return out


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="複数駅間（羽前成田→白兎→蚕桑）のテストケースの記録を再生する運転曲線モニター")
    ap.add_argument("paths", nargs="*", help="記録の CSV（1〜2件。2件目は比較）か run のフォルダ")
    ap.add_argument("--cycle", type=int, default=None, help="run のフォルダを渡したときのサイクル（既定は最新）")
    ap.add_argument("--case", type=int, default=0, help="run のフォルダを渡したときのケース（既定0）")
    args = ap.parse_args(argv)
    paths = resolve_paths(args)
    app = QtWidgets.QApplication(sys.argv[:1])
    font = setup_fonts()
    if font:
        app.setFont(QtGui.QFont(font, 10))
    else:
        print("[警告] 日本語フォントが見つかりませんでした。文字が豆腐表示になる場合があります。")
    win = MonitorWindowM(initial_paths=paths)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
