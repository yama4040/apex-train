# -*- coding: utf-8 -*-
"""
東西線（`YMULTI_ROUTE=tozai`・東陽町→木場→門前仲町→茅場町→日本橋・8時台の型）の単独版 DQN の学習（2026-11-20・docs_東西線_設計.md §8 T7。
apex_ext5_ymulti.py〔山形の5駅〕と同じ作り）。**東西線の報酬NN（reward_nn_tozai_ymulti/）ができてから**動かす。

apex_ymulti_split の学習をそのまま使い、次だけを変える:
  ・路線は tozai（この入口が config などを読む前に環境変数 YMULTI_ROUTE=tozai にする。Ray のワーカーにも引き継がれる）
  ・山形で学んだ重み（--init-run・--init-cycle。既定は今の2区間の data_ymulti/20261117105142_split の 23,000。5駅の学習が済めばそちらも選べる）
    から始め、学習率を --lr-warmup-cycles（既定1000）サイクルかけて立ち上げる。観測は63次元で同じ（東西線の値は ATC 現示・駅ごとの停車など
    意味が少し違うので、山形の重みは出発点にするだけ。--init-run '' で初めから）
  ・学習の場面（apex_ymulti.sample_scenario）は山形と同じ割合（出発間隔は 運転間隔140秒 −80〜0秒・先行の停車は駅ごとの標準停車＋突発的な遅延・
    指令の停車は駅ごとの標準停車との差を足す）。テストは75ケース（apex_ymulti.build_test_cases_ext5 を東西線の値で）
  ・報酬NN は reward_nn_tozai_ymulti/（山形の学習データ＋東西線の評価で学んだもの。--reward-nn-dir で変えられる）。無いときは始めない
出力は data_ymulti_tozai/<日時>_split/（山形の data_ymulti/・data_ymulti_ext5/ とは別）。

  cd /home/haru1/apex-train
  uv run python apex_tozai_ymulti.py                                   # 既定（今の2区間の 23,000 から・テスト200サイクルごと）
  uv run python apex_tozai_ymulti.py --init-run '' --lr-warmup-cycles 0 # 初めから
  uv run python apex_tozai_ymulti.py --dry-run                         # 設定・テストケース・重みの読み込みだけ確かめて終わる
"""
import os
import sys
import argparse

# 【2026-11-22】Ray は RAY_ENABLE_UV_RUN_RUNTIME_ENV を `import ray` の時点で読む（ray/_private/ray_constants.py）。
# main() の中で apex_ymulti_split より先に import ray すると「uv 連携を切る」設定が効かず、ray.init() がプロジェクトの
# フォルダ全体（14GB）を /tmp（メモリ上の 16GB）に固めて満杯にする（5駅の apex_ext5_ymulti.py で起きた）。
# どの import ray よりも前に、ここで切る（apex_ma_ymulti.py と同じ）
os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"


def _args():
    ap = argparse.ArgumentParser(description="東西線（tozai）の単独版 DQN の学習（山形の重みから始める）")
    ap.add_argument("--init-run", default=os.path.join("data_ymulti", "20261117105142_split"),
                    help="始める重みの run（山形）。空なら重みを読まずに初めから")
    ap.add_argument("--init-cycle", type=int, default=23000)
    ap.add_argument("--lr-warmup-cycles", type=int, default=1000, help="学習率を0から立ち上げるサイクル数（0で立ち上げない）")
    ap.add_argument("--reward-nn-dir", default="reward_nn_tozai_ymulti", help="東西線の報酬NN のフォルダ（YMULTI_REWARD_NN_DIR）")
    ap.add_argument("--actors", type=int, default=6)
    ap.add_argument("--test-interval", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true", help="設定・テストケース・重みの読み込みだけ確かめて終わる")
    return ap.parse_args()


def main():
    a = _args()
    os.environ["YMULTI_ROUTE"] = "tozai"                      # config_ymulti を読む前（Ray のワーカーにも引き継がれる）
    os.environ["YMULTI_REWARD_NN_DIR"] = a.reward_nn_dir
    root = os.path.abspath(os.path.dirname(__file__))
    os.chdir(root)
    import ray
    import apex_ymulti_split as S
    import apex_ymulti as A
    import config_ymulti as CFG
    assert CFG.ROUTE == "tozai" and CFG.LINE == "tozai" and len(A.TEST_CASES) == 75, (CFG.ROUTE, len(A.TEST_CASES))
    man = os.path.join(a.reward_nn_dir, "direct_reward_manifest_ymulti.json")
    if not a.dry_run and not os.path.exists(man):
        raise FileNotFoundError(f"東西線の報酬NN がありません: {man}（東西線の評価が終わったら学習してから始める）")
    init_run = os.path.abspath(a.init_run) if a.init_run else None
    if init_run:
        for suf in ("", "_dwell"):
            p = os.path.join(init_run, f"{a.init_cycle}{suf}.weights.h5")
            if not os.path.exists(p):
                raise FileNotFoundError(p)

    base = S.LearnerSplit.__ray_metadata__.modified_class.__mro__[1]      # @ray.remote の前の LearnerSplit

    class LearnerTozai(base):
        """INIT_RUN の重みから始め、LR_WARMUP サイクルかけて学習率を立ち上げる（apex_ma_ymulti.LearnerMA と同じ）。"""
        INIT_RUN, INIT_CYCLE, LR_WARMUP, LR_BASE = init_run, a.init_cycle, int(a.lr_warmup_cycles), 1e-4

        def update_network(self, run_minibatchs, dwell_minibatchs):
            if self.LR_WARMUP > 0:
                lr = self.LR_BASE * min(1.0, (self.n_cycles + 1) / float(self.LR_WARMUP))
                for opt in (self.opt_run, self.opt_dw):
                    try:
                        opt.learning_rate.assign(lr)
                    except AttributeError:
                        opt.learning_rate = lr
            return super().update_network(run_minibatchs, dwell_minibatchs)

        def define_network(self):
            w = super().define_network()
            if self.INIT_RUN:
                return self.load_weight_files(os.path.join(self.INIT_RUN, f"{self.INIT_CYCLE}.weights.h5"),
                                              os.path.join(self.INIT_RUN, f"{self.INIT_CYCLE}_dwell.weights.h5"))
            return w

    S.LearnerSplit = ray.remote(num_gpus=1)(LearnerTozai)
    print(f"[apex_tozai_ymulti] 路線 {CFG.ROUTE}（{' → '.join(CFG.STATION_NAMES_JA[i] for i in CFG.STATION_INDICES)}・"
          f"運転時分 {CFG.RUNNING_TIMES}）・テスト {len(A.TEST_CASES)} ケース（{a.test_interval} サイクルごと）・"
          f"報酬NN {a.reward_nn_dir}・始める重み {init_run}（{a.init_cycle}）・学習率の立ち上げ {a.lr_warmup_cycles} サイクル・"
          f"出力 {CFG.DATA_DIR}/", flush=True)
    if a.dry_run:
        return 0
    S.main(num_actors=a.actors, stop_mode="rough", test_interval=a.test_interval, long_dwell_obs=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
