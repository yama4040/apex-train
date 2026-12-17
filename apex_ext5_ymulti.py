# -*- coding: utf-8 -*-
"""
山形の5駅（`YMULTI_ROUTE=ext5`・羽前成田→白兎→蚕桑→鮎貝→四季の郷）の単独版 DQN の学習（2026-11-20・利用者の判断
「山形の DQN を延長する（今の2区間の学習版は別に残す）」・設計図 docs_マルチエージェント_設計.md §17.5）。

apex_ymulti_split の学習をそのまま使い、次だけを変える:
  ・路線は ext5（この入口が config などを読む前に環境変数 YMULTI_ROUTE=ext5 にする。Ray のワーカーにも引き継がれる）
  ・**今の2区間で学んだ重み**（--init-run・--init-cycle。既定は data_ymulti/20261117105142_split の 23,000）から始め、学習率を
    --lr-warmup-cycles（既定1000）サイクルかけて0から本来の値（1e-4）まで立ち上げる。観測は63次元のままで、残りの駅数・時間は
    「2駅先まで」で数えるので今の2区間では値が同じ。重みはそのまま使える（マルチの M2 では、立ち上げなしだと始めに崩れた）
  ・学習の場面（apex_ymulti.sample_scenario）は今と同じ割合で、突発的な遅延・指令の当該駅・先行の団子の停車・運転再開のタイミング
    （指令の停車の最短＋指数分布）を全駅で引く。発車を規則どおりにする開始（--ontime-depart-prob）も中間駅すべて（白兎・蚕桑・鮎貝）
  ・テストは75ケース（apex_ymulti.build_test_cases_ext5。1回に約12分）なので、既定のテストの間隔を200サイクルにする
    （学習器はテストが終わるのを待つので、100サイクルでは学習が約2倍遅くなる）
  ・報酬NN は reward_nn_ext5_ymulti/（今の学習データ＋5駅の評価で学んだもの。--reward-nn-dir で変えられる）。無いときは始めない
  ・【2026-11-25 利用者の判断・設計メモ §17.12】制限速度に近づいた歩から、次の駅に止まるまで規則どおりの走りに切り替える経験を混ぜる
    （--demo-limit-prob 既定0.5・--demo-limit-margin 既定1km/h・--demo-limit-delay-max 既定40歩。apex_ymulti_split の説明を参照）。
    区間2（蚕桑→鮎貝）の下りで DQN が制限速度を超えて惰行し、v27 の報酬NN でも10,000 サイクルで減らなかったため（§17.11）。
    --demo-limit-prob 0 で 11/25 の run（data_ymulti_ext5/20261125004748_split）と同じ学習
  ・学習率の立ち上げは、1000 サイクルごとのメモリ対策で学習器を作り直すたびに0からやり直す（学習器のサイクル数が0に戻るため。
    11/25 の run も同じ。--lr-warmup-cycles 1000 なら各1000サイクルの中で0→1e-4 を繰り返す）
出力は data_ymulti_ext5/<日時>_split/（今の2区間の data_ymulti/ とは別）。

  cd /home/haru1/apex-train
  uv run python apex_ext5_ymulti.py                                    # 既定（今の2区間の 23,000 から・テスト200サイクルごと）
  uv run python apex_ext5_ymulti.py --init-run data_ymulti/20261117105142_split --init-cycle 23000 --test-interval 200
  uv run python apex_ext5_ymulti.py --init-run data_ymulti_ext5/20261123001506_split --init-cycle 42800   # 11/25 の続き（5駅の 42,800 から）
  uv run python apex_ext5_ymulti.py --dry-run                          # 設定・テストケース・重みの読み込みだけ確かめて終わる
  # 【2026-11-26 利用者の依頼】制限速度の余裕の観測（65次元）と超過の打ち切りで 42,800 から続ける（設計図 §18.8）。重みは先に65次元に広げる
  uv run python expand_dqn_obs_ymulti.py --src data_ymulti_ext5/20261123001506_split --cycle 42800 --out data_ymulti_ext5/20261126_limitobs_init
  uv run python apex_ext5_ymulti.py --init-run data_ymulti_ext5/20261126_limitobs_init --init-cycle 42800 --limit-obs --overspeed-fail --demo-limit-prob 0
"""
import os
import sys
import argparse

# 【2026-11-22】Ray は RAY_ENABLE_UV_RUN_RUNTIME_ENV を `import ray` の時点で読む（ray/_private/ray_constants.py）。
# main() の中で apex_ymulti_split より先に import ray していたので、apex_ymulti_split の「uv 連携を切る」設定が効かず、
# ray.init() がプロジェクトのフォルダ全体（14GB）を /tmp（メモリ上の 16GB）に固めて満杯にし、学習が始まる前に止まった。
# どの import ray よりも前に、ここで切る（apex_ma_ymulti.py と同じ）
os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"


def _args():
    ap = argparse.ArgumentParser(description="山形の5駅（ext5）の単独版 DQN の学習（今の2区間の重みから延長）")
    ap.add_argument("--init-run", default=os.path.join("data_ymulti", "20261117105142_split"),
                    help="始める重みの run（今の2区間）。空なら重みを読まずに初めから")
    ap.add_argument("--init-cycle", type=int, default=23000)
    ap.add_argument("--lr-warmup-cycles", type=int, default=1000, help="学習率を0から立ち上げるサイクル数（0で立ち上げない）")
    ap.add_argument("--reward-nn-dir", default="reward_nn_ext5_ymulti", help="5駅の報酬NN のフォルダ（YMULTI_REWARD_NN_DIR）")
    ap.add_argument("--actors", type=int, default=6)
    ap.add_argument("--test-interval", type=int, default=200)
    # 【2026-11-25 §17.12】制限速度に近づいた歩から、次の駅に止まるまで規則どおりの走りに切り替える
    ap.add_argument("--demo-limit-prob", type=float, default=0.5,
                    help="エピソードごとにこの確率で有効にする（既定0.5。0で 11/25 の run と同じ）")
    ap.add_argument("--demo-limit-margin", type=float, default=1.0,
                    help="きっかけ: 惰行のまま1秒進むと「制限速度 − この値[km/h]」を超える下り勾配、または制限速度を超えている（既定1）")
    ap.add_argument("--demo-limit-delay-max", type=int, default=40,
                    help="きっかけから切り替えるまで DQN がそのまま走る歩（0〜この値の一様乱数。既定40）")
    # 【2026-11-26 利用者の依頼】制限速度の超過への対策（config_ymulti の LIMIT_OBS・OVERSPEED_FAIL。設計図 §18.8）
    ap.add_argument("--limit-obs", action="store_true",
                    help="観測の末尾に制限速度の余裕を2次元足す（63 → 65次元。始める重みは65次元に広げたもの〔expand_dqn_obs_ymulti.py〕）")
    ap.add_argument("--overspeed-fail", action="store_true",
                    help="走行中に制限速度を +0.5km/h より超えたら失敗として打ち切る（学習・テストとも）")
    # 【2026-12-04 設計図 §18.25】
    ap.add_argument("--rule-obs", action="store_true",
                    help="観測の末尾に規則の状況を10次元足す（65 → 75次元。--limit-obs と一緒に使う。始める重みは expand_dqn_obs_ymulti.py --to 75 で広げたもの）")
    ap.add_argument("--dry-run", action="store_true", help="設定・テストケース・重みの読み込みだけ確かめて終わる")
    return ap.parse_args()


def main():
    a = _args()
    os.environ["YMULTI_ROUTE"] = "ext5"                       # config_ymulti を読む前（Ray のワーカーにも引き継がれる）
    os.environ["YMULTI_REWARD_NN_DIR"] = a.reward_nn_dir
    os.environ["YMULTI_LIMIT_OBS"] = "1" if a.limit_obs else "0"
    os.environ["YMULTI_OVERSPEED_FAIL"] = "1" if a.overspeed_fail else "0"
    if a.rule_obs and not a.limit_obs:
        raise SystemExit("--rule-obs は --limit-obs と一緒に使う")
    os.environ["YMULTI_RULE_OBS"] = "1" if a.rule_obs else "0"      # 【2026-12-04】規則の状況の観測（75次元）
    root = os.path.abspath(os.path.dirname(__file__))
    os.chdir(root)
    import ray
    import apex_ymulti_split as S
    import apex_ymulti as A
    import config_ymulti as CFG
    assert CFG.ROUTE == "ext5" and len(A.TEST_CASES) == 75, (CFG.ROUTE, len(A.TEST_CASES))
    man = os.path.join(a.reward_nn_dir, "direct_reward_manifest_ymulti.json")
    if not a.dry_run and not os.path.exists(man):
        raise FileNotFoundError(f"5駅の報酬NN がありません: {man}（評価が終わったら学習してから始める）")
    init_run = os.path.abspath(a.init_run) if a.init_run else None
    if init_run:
        import json
        ns_init = int(json.load(open(os.path.join(init_run, "run_config.json"), encoding="utf-8")).get("num_states", 63))
        from environment_ymulti import EnvironmentYMulti
        ns_now = EnvironmentYMulti.obs_size(True)
        if ns_init != ns_now:
            raise SystemExit(f"始める重みの観測 {ns_init} 次元と今の観測 {ns_now} 次元が違います（--limit-obs なら65次元・--rule-obs も付けるなら75次元に "
                             f"expand_dqn_obs_ymulti.py で広げた重みを --init-run に）: {init_run}")
        for suf in ("", "_dwell"):
            p = os.path.join(init_run, f"{a.init_cycle}{suf}.weights.h5")
            if not os.path.exists(p):
                raise FileNotFoundError(p)

    base = S.LearnerSplit.__ray_metadata__.modified_class.__mro__[1]      # @ray.remote の前の LearnerSplit

    class LearnerExt5(base):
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

    S.LearnerSplit = ray.remote(num_gpus=1)(LearnerExt5)
    print(f"[apex_ext5_ymulti] 路線 {CFG.ROUTE}（{' → '.join(CFG.STATION_NAMES_JA[i] for i in CFG.STATION_INDICES)}・"
          f"運転時分 {CFG.RUNNING_TIMES}）・テスト {len(A.TEST_CASES)} ケース（{a.test_interval} サイクルごと）・"
          f"報酬NN {a.reward_nn_dir}・始める重み {init_run}（{a.init_cycle}）・学習率の立ち上げ {a.lr_warmup_cycles} サイクル・"
          f"制限速度に近づいた歩からの切り替え 確率{a.demo_limit_prob:g}・余裕{a.demo_limit_margin:g}km/h・0〜{a.demo_limit_delay_max}歩・"
          f"制限速度の余裕の観測 {'あり' if CFG.LIMIT_OBS else 'なし'}・規則の状況の観測 {'あり' if CFG.RULE_OBS and CFG.LIMIT_OBS else 'なし'}・"
          f"超過の打ち切り {'あり' if CFG.OVERSPEED_FAIL else 'なし'}・"
          f"出力 {CFG.DATA_DIR}/", flush=True)
    if a.dry_run:
        return 0
    S.main(num_actors=a.actors, stop_mode="rough", test_interval=a.test_interval, long_dwell_obs=True,
           demo_limit_prob=a.demo_limit_prob, demo_limit_margin=a.demo_limit_margin,
           demo_limit_delay_max=a.demo_limit_delay_max)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
