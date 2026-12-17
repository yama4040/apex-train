# スクリプトを作ったら uv の実行コマンドを書く

- スクリプトを新しく作った・引数を変えたときは、返答の中に uv 環境での実行コマンドを必ず書く
  - 形は `uv run python <スクリプト> <引数>`。環境変数が要るものは前に付ける（例 `YMULTI_ROUTE=tozai uv run python ...`）
  - 学習中に回す解析・評価用データの生成は `CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python ...`（GPU を学習と取り合わない）
  - 既存の `apex.py`・`apex2.py`・`apex3.py` は `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python apex2.py`
  - 長く動かすもの（評価・学習・段取り）は端末から切り離す: `setsid nohup bash <起動スクリプト> > <ログ> 2>&1 < /dev/null &`
- `uv run` で起動したプロセスを止めるときは、python のプロセスに直接 INT を送る（`timeout -s INT … uv run` では子に届かない）
- スクリプトの冒頭の docstring にも同じ実行コマンドを書いておく
- よく使うコマンドは `.claude/memory/reference_commands_*.md` に足す
