# ロボット実験場

書籍『ロボット実験場で作る フィジカルAI入門』（彭剛 著）の配布コードである。
書籍は Amazon で販売している：[Kindle 版](https://www.amazon.co.jp/dp/B0HV1BVTYB)／[ペーパーバック](https://www.amazon.co.jp/dp/B0HV1PHTFR)

GPU もロボット実機も使わずに、Windows のノートパソコンで次のことを体験できる。

- 単振り子とロボットアームの関節を PD 制御で動かす
- ロボットアーム（Franka Panda）でブロックをつかんで置く
- 四足ロボット（Unitree Go2）を手書きの歩容で歩かせ、キーボードで操作し、横から押して試す
- 強化学習で Go2 に歩き方を学ばせ、手書きの歩容と比べる
- カメラ画像で色を見分けて、ロボットに判断させる

物理シミュレーションには [MuJoCo](https://mujoco.org/) を使う。

![完成したロボット実験場：関節モード、アームモード、方策モード、仕分けモード](docs/lab.webp)

## 必要なもの

- Windows 10/11（macOS・Linux でも動くように書いているが、本書の手順は Windows でのみ確認している）
- CPU 4 コア以上、メモリ 8 GB 以上、ディスクの空き 3 GB 程度。GPU は使わない
  （第5章の学習は、ふつうのノートパソコンで 20 分〜1 時間ほど）
- インターネット接続（ライブラリとロボットモデルのダウンロードに使う）
- [Git](https://git-scm.com/) と [uv](https://docs.astral.sh/uv/)（Python 本体とライブラリは uv が入れる）
- Python の基礎知識：関数やクラス、NumPy を使ったプログラムを読み書きできること
  （本書は Python の文法を説明しない）

## はじめかた

```powershell
git clone https://github.com/PGlarry/robot-jikkenjo.git
cd robot-jikkenjo

uv sync                              # Python とライブラリを入れる
uv run python -m jikkenjo fetch      # ロボットモデルをダウンロードする（約 60 MB）
uv run python -m jikkenjo doctor     # 環境をチェックする
uv run python -m jikkenjo            # 実験場を起動する
```

Git を使わない場合は、このページの「Code」ボタンから「Download ZIP」でダウンロードし、
展開したフォルダ `robot-jikkenjo-main` を `robot-jikkenjo` に名前を変えてから、`cd` 以降を実行する。

第5章（強化学習）に入るときは、追加のライブラリを入れる（PyTorch CPU 版など、約 600 MB）。

```powershell
uv sync --extra rl
```

## キー操作

ビューアのウィンドウを選んだ状態で押す。

| キー | 動作 |
| --- | --- |
| Space | 一時停止 / 再開 |
| Backspace | 最初の状態に戻す |
| Enter | ロボットをランダムな向きに押す |
| 9 | GIF の録画を始める / 止める（`output/gif/` に保存） |
| 矢印キー | ロボットへの指令（章によって意味が変わる） |
| マウス左ドラッグ | 視点を回す |
| Ctrl + 右ドラッグ | 物体をつかんで引っ張る（物体をダブルクリックで選んでから） |

英字キーは MuJoCo のビューアが表示の切り替えに使っている（例：W で針金表示）。
押してしまったら、もう一度同じキーを押せば元に戻る。

## フォルダ構成

```
jikkenjo/        実験場の本体（章を追うごとに機能が増えていく完成版）
  scenes/        本書で作ったシーン（床、箱、単振り子、仕分けの作業台など）
  policies/      著者が強化学習で学ばせた Go2 の方策（第5章。NumPy の重み）
chapters/        各章のサンプルコード（本文の「リスト」に対応。章ごとの説明は chapters/README.md）
  ch01/ … ch06/
tests/           動作確認用のテスト
docs/            この README の画像
models/          ダウンロードしたロボットモデル（Git では管理しない）
output/          実験のログや GIF の保存先（Git では管理しない）
```

## うまく動かないとき

- まず `uv run python -m jikkenjo doctor` の結果を確認する。
- 日本語の表示やファイルの読み書きで文字化けする場合は、環境変数 `PYTHONUTF8=1` を設定する。
- `fetch` が途中で止まった場合は、もう一度実行する。取得済みのファイルは飛ばして続きから取得する。
- macOS では、ビューアを開くコマンドを `uv run mjpython -m jikkenjo` のように `python` の代わりに `mjpython` で実行する（MuJoCo の制約）。
- 本書の付録B「うまく動かないとき」もあわせて参照してほしい。

## ライセンス

- このリポジトリのコード：[MIT License](LICENSE)
- ロボットモデル：[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) から取得する。各モデルのライセンス（Franka Emika Panda は Apache-2.0、Unitree Go2 は BSD-3-Clause）は、ダウンロード後の各フォルダにある `LICENSE` に従う。

## 参考にしたプロジェクト

- [Dive into Embodied AI](https://github.com/datawhalechina/dive-into-embodied-ai)（Datawhale、CC BY-NC-SA 4.0）：フィジカルAI（研究分野ではエンボディドAIとも呼ばれる）の基礎から実践までを扱う中国語のオープン教材である。より広い範囲を学びたい読者におすすめする。本リポジトリのコードは独自に書いたもので、同プロジェクトのコードは含まない。
