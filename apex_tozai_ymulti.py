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

【2026-12-04 利用者の依頼「山形路線のマルチエージェント化や DQN の学習において変更した部分（QNetwork の入力など）を東西線にも適用」】
  ・観測: --limit-obs（制限速度の余裕2次元・65次元。東西線の上限は ATC の先読みの線）・--rule-obs（規則の状況10次元・75次元。
    運転モード・惰行したときの着の遅れ・帯の上端と下端との差・遅れと目標の遅れ。値は報酬の規則〔t28〕と同じ関数）。山形の 11/26・12/04 と同じ
  ・学習: --adv-alpha/--adv-clip（アドバンテージ学習）・--dwell-lr-scale/--dwell-tau（停車用の網をゆっくり）・--dwell-to-depart（停車の目標を
    発車の先まで延ばす）・--max-cycles（最後の重みの保存とテストを待って止める）。どれも山形の apex_ma_ymulti と同じ意味で、指定しなければ今までどおり
  ・始める重み: 観測の次元に合う山形の重み（75次元 data_ymulti_ext5/20261204_ruleobs_init の 2,200・65次元 data_ymulti_ext5/20261126145652_split の
    2,200・63次元 今の2区間の 23,000）。山形の重みは出発点にするだけ（東西線の値は ATC 現示・駅ごとの停車など意味が少し違う）
  ・超過の打ち切り（山形の --overspeed-fail）は東西線では使わない（ATC の先読みの線を超える力行・惰行を環境が禁止しているので超えない）
  ・マルチの学習（M2）は apex_ma_ymulti.py --route tozai（この入口で学んだ重みから続ける）

【2026-12-10 利用者の依頼「東西線で違うのは時刻表に従って運行すること。これを可能にできるよう Q網の入力など必要な所を変更」】
  ・--tt-obs（--limit-obs --rule-obs と一緒に）: 観測の末尾に時刻表の観測を10次元足す（75 → 85次元。environment_ymulti._tt_obs）。
    発車してよい時刻までの残り（±60秒で頭打ちの観測59 を ±120秒に広げた）・時刻表の停車の残り・停車駅の時刻表の停車・区間の運転時分・
    区間の余裕時分（運転時分 − 最短）・取り戻せる余地（次駅の定刻 − 最短で走ったときの着）・予定の列車間隔・先行の遅れ・先行の停車の延び・
    先行が次駅をダイヤどおりに発車するまでの残り。山形（--route ext5 など）では効かない（山形の観測は変わらない）
  ・始める重みは 75次元の山形の 2,200 を85次元に広げたもの（data_ymulti_tozai/20261210_ttobs_init・足した10次元の重みは0＝始めは75次元と同じ出力）

  uv run python apex_tozai_ymulti.py --limit-obs --rule-obs --tt-obs --dry-run     # 85次元の設定の確かめ
  uv run python apex_tozai_ymulti.py --limit-obs --rule-obs --tt-obs --adv-alpha 0.9 --adv-clip 10 --dwell-lr-scale 0.25 --dwell-tau 0.01 \
      --dwell-to-depart 90 --max-cycles 10000

  uv run python apex_tozai_ymulti.py --limit-obs --rule-obs --dry-run     # 75次元（山形の 2,200 を広げた重みから）の設定の確かめ
  uv run python apex_tozai_ymulti.py --limit-obs --rule-obs --adv-alpha 0.9 --adv-clip 10 --dwell-lr-scale 0.25 --dwell-tau 0.01 --dwell-to-depart 90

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


# 【2026-12-04】観測の次元ごとの既定の始める重み（山形）
INIT_BY_OBS = {63: (os.path.join("data_ymulti", "20261117105142_split"), 23000),
               65: (os.path.join("data_ymulti_ext5", "20261126145652_split"), 2200),
               75: (os.path.join("data_ymulti_ext5", "20261204_ruleobs_init"), 2200),
               # 【2026-12-10】85次元（時刻表の観測）: 75次元の 2,200 を expand_dqn_obs_ymulti.py --to 85 で広げたもの（東西線の置き場）
               85: (os.path.join("data_ymulti_tozai", "20261210_ttobs_init"), 2200)}


def _args():
    ap = argparse.ArgumentParser(description="東西線（tozai）の単独版 DQN の学習（山形の重みから始める）")
    ap.add_argument("--init-run", default=None,
                    help="始める重みの run（山形）。既定は観測の次元に合うもの（INIT_BY_OBS）。空なら重みを読まずに初めから")
    ap.add_argument("--init-cycle", type=int, default=None)
    ap.add_argument("--lr-warmup-cycles", type=int, default=1000, help="学習率を0から立ち上げるサイクル数（0で立ち上げない）")
    ap.add_argument("--reward-nn-dir", default="reward_nn_tozai_ymulti", help="東西線の報酬NN のフォルダ（YMULTI_REWARD_NN_DIR）")
    ap.add_argument("--actors", type=int, default=6)
    ap.add_argument("--test-interval", type=int, default=200)
    # 【2026-12-04】山形の学習の変更（apex_ext5_ymulti・apex_ma_ymulti と同じ意味）
    ap.add_argument("--limit-obs", action="store_true",
                    help="観測の末尾に制限速度の余裕を2次元足す（63 → 65次元。東西線の上限は ATC の先読みの線）")
    ap.add_argument("--rule-obs", action="store_true",
                    help="観測の末尾に規則の状況を10次元足す（65 → 75次元。--limit-obs と一緒に使う）")
    ap.add_argument("--tt-obs", action="store_true",
                    help="観測の末尾に時刻表の観測を10次元足す（75 → 85次元。--limit-obs --rule-obs と一緒に使う。2026-12-10）")
    ap.add_argument("--adv-alpha", type=float, default=0.0, help="アドバンテージ学習の α（0＝使わない＝今までどおり）")
    ap.add_argument("--adv-clip", type=float, default=10.0, help="アドバンテージ学習の補正の上限")
    ap.add_argument("--dwell-lr-scale", type=float, default=1.0, help="停車用の網の学習率の倍率（1＝今までどおり）")
    ap.add_argument("--dwell-tau", type=float, default=0.0, help="停車用のターゲットネットを毎サイクル τ で近づける（0＝10サイクルごとに写す）")
    ap.add_argument("--dwell-to-depart", type=int, default=0, help="停車中に始まる遷移を発車の先まで延ばす歩の上限（0＝今までどおり）")
    ap.add_argument("--max-cycles", type=int, default=None, help="このサイクルのテストを書いたら止める（既定は止めない）")
    ap.add_argument("--dry-run", action="store_true", help="設定・テストケース・重みの読み込みだけ確かめて終わる")
    return ap.parse_args()


def main():
    a = _args()
    os.environ["YMULTI_ROUTE"] = "tozai"                      # config_ymulti を読む前（Ray のワーカーにも引き継がれる）
    os.environ["YMULTI_REWARD_NN_DIR"] = a.reward_nn_dir
    if a.rule_obs and not a.limit_obs:
        raise SystemExit("--rule-obs は --limit-obs と一緒に使う")
    if a.tt_obs and not a.rule_obs:
        raise SystemExit("--tt-obs は --limit-obs --rule-obs と一緒に使う（75 → 85次元）")
    os.environ["YMULTI_LIMIT_OBS"] = "1" if a.limit_obs else "0"
    os.environ["YMULTI_RULE_OBS"] = "1" if a.rule_obs else "0"
    os.environ["YMULTI_TT_OBS"] = "1" if a.tt_obs else "0"    # 【2026-12-10】時刻表の観測（85次元。Ray のワーカーにも引き継がれる）
    os.environ["YMULTI_OVERSPEED_FAIL"] = "0"                 # 東西線は ATC の禁止で超えない
    os.environ["YMULTI_ADV_ALPHA"] = str(float(a.adv_alpha))
    os.environ["YMULTI_ADV_CLIP"] = str(float(a.adv_clip))
    os.environ["YMULTI_DWELL_LR_SCALE"] = str(float(a.dwell_lr_scale))
    os.environ["YMULTI_DWELL_TAU"] = str(float(a.dwell_tau))
    os.environ["YMULTI_DWELL_TO_DEPART"] = str(int(a.dwell_to_depart))
    ns_want = 85 if a.tt_obs else (75 if a.rule_obs else (65 if a.limit_obs else 63))
    if a.init_run is None:
        a.init_run, c0 = INIT_BY_OBS[ns_want]
        a.init_cycle = c0 if a.init_cycle is None else a.init_cycle
    elif a.init_cycle is None and a.init_run:
        raise SystemExit("--init-run を指定したら --init-cycle も指定する")
    root = os.path.abspath(os.path.dirname(__file__))
    os.chdir(root)
    import ray
    import apex_ymulti_split as S
    import apex_ymulti as A
    import config_ymulti as CFG
    from environment_ymulti import EnvironmentYMulti
    assert CFG.ROUTE == "tozai" and CFG.LINE == "tozai" and len(A.TEST_CASES) == 75, (CFG.ROUTE, len(A.TEST_CASES))
    # 【2026-12-10】環境変数が効いて、観測が求めた次元になっているか（Ray のワーカーも同じ環境変数で同じ次元になる）
    assert EnvironmentYMulti.obs_size(True) == ns_want, (EnvironmentYMulti.obs_size(True), ns_want)
    man = os.path.join(a.reward_nn_dir, "direct_reward_manifest_ymulti.json")
    if not a.dry_run and not os.path.exists(man):
        raise FileNotFoundError(f"東西線の報酬NN がありません: {man}（東西線の評価が終わったら学習してから始める）")
    init_run = os.path.abspath(a.init_run) if a.init_run else None
    if init_run:
        import json
        from environment_ymulti import EnvironmentYMulti
        ns_now = EnvironmentYMulti.obs_size(True)
        rc = os.path.join(init_run, "run_config.json")
        ns_init = int(json.load(open(rc, encoding="utf-8")).get("num_states", 63)) if os.path.exists(rc) else ns_now
        if ns_init != ns_now:
            raise SystemExit(f"始める重みの観測 {ns_init} 次元と今の観測 {ns_now} 次元が違います（--limit-obs なら65次元・--rule-obs も付けるなら75次元・"
                             f"--tt-obs も付けるなら85次元の重み。"
                             f"expand_dqn_obs_ymulti.py で広げられる）: {init_run}")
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
                # 【2026-12-04】停車用の網は学習率を DWELL_LR_SCALE 倍（apex_ma_ymulti.LearnerMA と同じ。既定1＝今までどおり）
                for opt, x in ((self.opt_run, lr), (self.opt_dw, lr * S.DWELL_LR_SCALE)):
                    try:
                        opt.learning_rate.assign(x)
                    except AttributeError:
                        opt.learning_rate = x
            return super().update_network(run_minibatchs, dwell_minibatchs)

        def define_network(self):
            w = super().define_network()
            if self.INIT_RUN:
                return self.load_weight_files(os.path.join(self.INIT_RUN, f"{self.INIT_CYCLE}.weights.h5"),
                                              os.path.join(self.INIT_RUN, f"{self.INIT_CYCLE}_dwell.weights.h5"))
            return w

    S.LearnerSplit = ray.remote(num_gpus=1)(LearnerTozai)
    if a.max_cycles:
        S.MAX_CYCLES = int(a.max_cycles)
    print(f"[apex_tozai_ymulti] 路線 {CFG.ROUTE}（{' → '.join(CFG.STATION_NAMES_JA[i] for i in CFG.STATION_INDICES)}・"
          f"運転時分 {CFG.RUNNING_TIMES}）・テスト {len(A.TEST_CASES)} ケース（{a.test_interval} サイクルごと）・"
          f"報酬NN {a.reward_nn_dir}・始める重み {init_run}（{a.init_cycle}）・学習率の立ち上げ {a.lr_warmup_cycles} サイクル・"
          f"観測 {EnvironmentYMulti.obs_size(True)} 次元（制限速度の余裕 {'あり' if CFG.LIMIT_OBS else 'なし'}・規則の状況 "
          f"{'あり' if CFG.RULE_OBS and CFG.LIMIT_OBS else 'なし'}・時刻表 {'あり' if CFG.TT_OBS and CFG.RULE_OBS and CFG.LIMIT_OBS else 'なし'}）・"
          f"アドバンテージ学習 α={S.ADV_ALPHA:g}・停車用の学習率 ×{S.DWELL_LR_SCALE:g}"
          f"（τ {S.DWELL_TAU:g}）・停車の目標を発車の先まで {S.DWELL_TO_DEPART_MAX} 歩・最大サイクル {a.max_cycles or 'なし'}・"
          f"出力 {CFG.DATA_DIR}/", flush=True)
    if a.dry_run:
        return 0
    S.main(num_actors=a.actors, stop_mode="rough", test_interval=a.test_interval, long_dwell_obs=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
