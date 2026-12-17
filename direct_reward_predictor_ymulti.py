# -*- coding: utf-8 -*-
"""
複数駅間版（羽前成田→白兎→蚕桑）の報酬予測器（LLM蒸留の推論側）。

既存 `direct_reward_predictor2.py` は**一切変更しない**（apex2.py 系がそのまま使い続ける）。
成果物ファイル名も分離してあるので、既存の `direct_reward_model2.h5` 等を上書きすることはない。

推論パイプライン:
    生の状態辞書 → 状態特徴量(reward_features_ymulti) → **モードをルールで決定** → mode one-hot
                 → [正規化状態 | mode one-hot] → 評価NN（ゲート＋HL-Gaussian回帰）→ 報酬

既存版との違い
  * **モード分類NNを持たない。** モードは `reward_features_ymulti.decide_mode()` で決定的に決める。
    既存版はモードNNのargmaxを併用していたが、条件が成立し続ける区間でも
    normal ↔ delay_recovery が反転する問題が実測されている
    （`direct_reward_predictor2._infer_mode` のコメント参照）。プロンプトに書くモード定義と
    実行時の判定を1対1で対応させるため、本系統ではルールに一本化した。
  * モードに `hold_at_station`（駅停車中の発車判断）を含む。

回帰器のヘッドは `direct_reward_manifest_ymulti.json` の `regressor_head` で判別する
（HL-Gaussian / スカラー回帰）。定義は既存と同じ `histogram_loss.py` を共有する。
"""
import os
import json

import numpy as np
import tensorflow as tf
import joblib

import config_ymulti as CFG
import reward_features_ymulti as rf
import histogram_loss as hl


# ゲート確率の上限。1.0 にすると合成が完全に 0 になり行動の区別が消えるため、
# わずかに回帰器の順序を残す（**soft合成のときだけ**効く）。
GATE_MAX_PROB = 0.9

# hard_floor 合成で「0.0 側に倒す」ときに残す順序の係数。
# 出力は eps × reg（reg ≤ 1.05）なので最大 0.021 ＝ 0.1刻みでは 0.0 に丸まる。
# hard と同じ 0.0 再現率を保ったまま、3ノッチの順序が生き残る。
HARD_FLOOR_EPS = 0.02

# HL-Gaussian の読み出しの既定（マニフェストに無い旧世代モデル用）。
# 旧モデルは素の期待値で学習・評価されているので "expect" にしておく（後方互換）。
DEFAULT_READOUT = "expect"
READOUT_PMIN = 0.30
READOUT_EPS = 0.02


class DirectRewardPredictorYMulti:
    def __init__(self,
                 model_path=CFG.REWARD_MODEL_PATH,
                 scaler_path=CFG.REWARD_SCALER_PATH,
                 gate_path=CFG.REWARD_GATE_PATH,
                 manifest_path=CFG.REWARD_MANIFEST_PATH,
                 quiet=False):
        self.is_loaded = False
        self.model = self.gate_model = self.scaler = None
        self.last_mode = "normal"
        self.head = "scalar"
        self.composition = "hard"
        self.bin_centers = None
        self.state_cols = list(rf.STATE_FEATURE_COLS)   # マニフェストに並びがあればそれを使う（旧世代のモデルも読める）
        self._load_manifest(manifest_path, quiet)
        self.state_dim = len(self.state_cols)

        if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
            if not quiet:
                print(f"[報酬NN(ymulti)] {model_path} または {scaler_path} が見つかりません。"
                      f"train_reward_network_ymulti.py で学習してください。")
            return

        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.scaler = joblib.load(scaler_path)
        self._check_head_matches_model()

        n_state = getattr(self.scaler, "n_features_in_", self.state_dim)
        if n_state != self.state_dim:
            raise ValueError(
                f"スケーラの特徴量数({n_state})が現行の状態特徴量数({self.state_dim})と一致しません。"
                f"reward_features_ymulti.STATE_FEATURE_COLS を変えたら"
                f"train_reward_network_ymulti.py で再学習してください。")
        input_dim = n_state + rf.MODE_DIM

        @tf.function(input_signature=[tf.TensorSpec(shape=[1, input_dim], dtype=tf.float32)])
        def predict_fn(x):
            return self.model(x, training=False)
        self.predict_fn = predict_fn

        if os.path.exists(gate_path):
            self.gate_model = tf.keras.models.load_model(gate_path, compile=False)

            @tf.function(input_signature=[tf.TensorSpec(shape=[1, input_dim], dtype=tf.float32)])
            def predict_gate_fn(x):
                return self.gate_model(x, training=False)
            self.predict_gate_fn = predict_gate_fn
        elif not quiet:
            print(f"[報酬NN(ymulti)] {gate_path} が見つかりません。ゲートなし（回帰器のみ）で動作します。")

        self.is_loaded = True
        if not quiet:
            print(f"[報酬NN(ymulti)] ロード完了: ヘッド={self.head} / 合成={self.composition} / 読み出し={self.readout} / "
                  f"状態{self.state_dim}次元 + モード{rf.MODE_DIM}次元")

    # ------------------------------------------------------------ マニフェスト
    def _load_manifest(self, path, quiet):
        if not os.path.exists(path):
            if not quiet:
                print(f"[報酬NN(ymulti)] {path} が無いため、回帰器をスカラー回帰として扱います。")
            return
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        cols = info.get("state_feature_cols")
        if cols and cols != rf.STATE_FEATURE_COLS:
            # 【2026-10-15】以前は並びが違えば例外にしていた。特徴量は名前で取り出せるので、作れる列ならマニフェストの並びで使う
            # （hunting_score を外してルールの判定を足す前のモデル＝控えのモデルもそのまま読める）
            known = set(rf.STATE_FEATURE_COLS) | set(rf.LEGACY_FEATURE_COLS)
            missing = [c for c in cols if c not in known]
            if missing:
                raise ValueError(
                    f"マニフェストの状態特徴量 {missing[:5]} は今の reward_features_ymulti で作れません。"
                    f"train_reward_network_ymulti.py で再学習してください。")
            if not quiet:
                print(f"[報酬NN(ymulti)] マニフェストの特徴量の並び（{len(cols)}列）で読み込みます（今の既定は{rf.STATE_DIM}列）")
            self.state_cols = list(cols)
        head = info.get("regressor_head")
        if not head:
            return
        self.head = head.get("head", "scalar")
        self.composition = head.get("composition", "hard")
        # モードの渡し方。キーが無い旧世代のマニフェストは onehot（従来どおり）
        self.mode_encoding = info.get("mode_encoding", "onehot")
        # hard / hard_floor のパラメータ。マニフェストに無い旧世代は既定値を使う。
        self.gate_threshold = float(head.get("gate_threshold", 0.5))
        self.hard_floor_eps = float(head.get("hard_floor_eps", HARD_FLOOR_EPS))
        # 読み出し。マニフェストに無い旧世代は素の期待値（従来どおり動く）
        self.readout = head.get("readout", DEFAULT_READOUT)
        self.readout_pmin = float(head.get("readout_pmin", READOUT_PMIN))
        self.readout_eps = float(head.get("readout_eps", READOUT_EPS))
        if self.head == "hl_gauss":
            centers = head.get("centers")
            if not centers:
                centers, _ = hl.make_centers(head.get("bins", hl.DEFAULT_BINS),
                                             head.get("guard_bins", hl.DEFAULT_GUARD))
            self.bin_centers = np.asarray(centers, dtype=np.float64)

    def _check_head_matches_model(self):
        """モデルの出力次元とマニフェストのヘッド情報が食い違っていないか検証する。
        片方だけ更新すると報酬が黙って壊れたまま学習が進むため、起動時に必ず突き合わせる。"""
        units = int(self.model.output_shape[-1])
        if self.head == "hl_gauss":
            n = 0 if self.bin_centers is None else len(self.bin_centers)
            if units != n:
                raise ValueError(
                    f"回帰器の出力次元({units})とマニフェストのビン数({n})が一致しません。"
                    f"{CFG.REWARD_MODEL_PATH} と {CFG.REWARD_MANIFEST_PATH} の世代を揃えてください。")
        elif units != 1:
            raise ValueError(
                f"マニフェストはスカラー回帰ヘッドですが、回帰器の出力次元は{units}です。")

    # ------------------------------------------------------------------ 読み出し
    def _readout(self, probs):
        """HL-Gaussianのsoftmax出力(1行) → スカラー予測値。
        **`train_reward_network_ymulti.regressor_value` と同一にすること。**

        素の期待値 Σfᵢcᵢ は **値域の端(1.0)で構造的に縮む**（設計メモ §10.18）。
        ラベル1.0の行では最頻ビンが1.00/1.05である割合が80.5%なのに、
        各ビン0.002〜0.012の「薄く広い裾」が期待値を0.9072まで引き下げていた。
        1.0は値域の端なので分布の広がりが下方向にしか出られないのが原因で、
        0.0側はゲート分類器（ハード判定）が担当するためこの非対称性は上端だけに出る。

        expect      素の期待値（2026-09-17以前の挙動）
        tail_clip   確率が eps 未満のビンを捨てて正規化してから期待値
        argmax      最頻ビンの中心（上端に強いが中間ラベルのMAEが 0.119→0.165 に壊れる）
        conf_argmax 最頻ビンの確率が pmin 以上の行だけ argmax、他は tail_clip
                    （ラベル1.0のpmax中央値は0.369なのに中間ラベルは0.178〜0.223なので、
                      確信度がそのまま「上端かどうか」の振り分けとして効く）
        """
        p = np.asarray(probs, dtype=np.float64)
        c = np.asarray(self.bin_centers, dtype=np.float64)
        if self.readout == "argmax":
            return float(c[int(p.argmax())])
        if self.readout in ("tail_clip", "conf_argmax") and self.readout_eps > 0.0:
            q = np.where(p >= self.readout_eps, p, 0.0)
            t = q.sum()
            q = q / t if t > 0.0 else p
        else:
            q = p
        v = float(np.dot(q, c))
        if self.readout == "conf_argmax" and float(p.max()) >= self.readout_pmin:
            return float(c[int(p.argmax())])
        return v

    # ------------------------------------------------------------------ 合成
    def _compose(self, reg, zero_prob):
        """ゲート確率と回帰値 → 報酬。**`train_reward_network_ymulti.compose_reward` と同一にすること。**

        soft
            `(1 − min(gate, GATE_MAX_PROB)) × reg`。
            【2026-09-11・設計メモ §10.14】上限を掛ける理由は、`delta_stop < 0`（もう止まれない）
            局面でゲートが3ノッチとも 0.9999 を返し、合成が全部 0.000 になって
            **行動の区別が消えた**ため（実測: 残94mで回帰器は 制動0.467 / 惰行0.210 / 力行0.180 と
            正しい順序を出していたのに合成後は全て 0.0000。DQNから「ブレーキをかける理由」が
            失われ、54km/h で蚕桑を通過する挙動の直接原因になっていた）。
            代償として **ラベル0.0 の 42.8% が 0.1 側へ丸まり 0.0 を出せない**（設計メモ §10.15）。

        hard
            `gate ≥ 閾値 → 0.0`。0.0 は厳密に出る（再現率 57.2%→91.8%）が、
            **上の「3ノッチとも0.0で並ぶ」問題が戻る**。DQN実測（run 20260915022118 cycle 9900・
            訪問20,333状態）では該当 8行（0.04%）だったが、その方策は既に
            「止まれない領域」へ入らないよう学習済みなので、学習の初期には出やすい点に注意。

        hard_floor
            `gate ≥ 閾値 → eps × reg`（eps=0.02）。出力は最大0.021＝0.1刻みでは 0.0 に丸まるので
            **hard と同じ 0.0 再現率を保ったまま、回帰器の順序が生き残る**。
            soft の上限と hard の 0.0 再現の両取りを狙った形。
        """
        if self.gate_model is None:
            return reg
        if self.composition == "soft":
            return (1.0 - min(zero_prob, GATE_MAX_PROB)) * reg
        if self.composition == "hard_floor":
            return self.hard_floor_eps * reg if zero_prob >= self.gate_threshold else reg
        return 0.0 if zero_prob >= self.gate_threshold else reg

    # ------------------------------------------------------------------ 推論
    def predict_reward(self, state_info):
        """生の状態辞書 → 0.0〜1.0 の報酬。"""
        if not self.is_loaded:
            return 0.0
        try:
            mode_str = state_info.get("mode") or rf.decide_mode(state_info)
            self.last_mode = mode_str
            x_state = rf.state_vector(state_info, self.state_cols).reshape(1, -1)
            mode_oh = rf.mode_vector(state_info, getattr(self, "mode_encoding", "onehot")).reshape(1, -1)
            X = np.hstack([self.scaler.transform(x_state), mode_oh]).astype(np.float32)
            xt = tf.convert_to_tensor(X, dtype=tf.float32)

            out = self.predict_fn(xt).numpy()[0]
            zero_prob = (float(self.predict_gate_fn(xt).numpy()[0][0])
                         if self.gate_model is not None else 0.0)

            reg = self._readout(out) if self.head == "hl_gauss" else float(out[0])
            return float(min(max(self._compose(reg, zero_prob), 0.0), 1.0))
        except Exception as e:
            print(f"[推論例外(ymulti)] {e}")
            return 0.0


if __name__ == "__main__":
    p = DirectRewardPredictorYMulti()
    print(f"is_loaded={p.is_loaded}")
