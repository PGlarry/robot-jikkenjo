# 各章のサンプルコード

本文の「リスト」に対応するコードである。リポジトリのルートで実行する。

```powershell
uv run python chapters/ch01/list1_1_drop_box.py
```

| 章 | 内容 | 実験場に加わる機能 |
| --- | --- | --- |
| [ch01](ch01/) | 開発環境と実験場の骨組み | シーン選択、一時停止、リセット、押す |
| [ch02](ch02/) | 関節を PD 制御で狙った角度に止める | 関節モード、応答グラフ |
| [ch03](ch03/) | ロボットアームでつかんで置く | アームモジュール |
| [ch04](ch04/) | ロボット犬を立たせて歩かせる | 四足モジュール（手書きの歩容） |
| [ch05](ch05/) | 強化学習で歩き方を学ばせる | 方策モード |
| [ch06](ch06/) | 総合演習：見て判断するロボット | 仕分けモード（カメラと色認識）、GIF の録画 |
| [appendix](appendix/) | 付録C：自分のモードを作る | 風モード（箱に横から力を加える例） |

各章のコードは、その章だけで動くように書いてある。ただし、次の点に注意する。

- `ch04/column_g1_push.py`（第4章のコラム）は、人形ロボット G1 のモデルが要る。先に `uv run python -m jikkenjo fetch g1` を実行しておく。
- 第5章のコードは、強化学習のライブラリが要る。先に `uv sync --extra rl` を実行しておく。
- `ch05/list5_5_same.py` は、`ch05/train.py` で学習させた結果（`output/ch05/swing/`）を読む。
- `ch05/list5_6_push.py` は、第4章の `ch04/list4_8_push.py` が保存した `output/ch04/push_test.csv` を読む。
- `ch05/list5_4_check.py` と `ch05/list5_6_push.py` は、著者が学習させた方策（`jikkenjo/policies/go2_walk.npz`）で動く。
  自分で学習させた方策を試すときは、`output/ch05/swing/policy.npz` のようにファイルを最後に付けて実行する。

章の終わりで、同じ機能を実験場本体（`jikkenjo/`）に組み込む。
