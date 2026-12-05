"""ファイルの置き場所を1か所にまとめる。"""

import os
from pathlib import Path

# リポジトリのルート（このファイルの1つ上のフォルダ）
ROOT = Path(__file__).resolve().parent.parent

# MuJoCo Menagerie から取ってきたロボットモデルの置き場所。
# 環境変数 JIKKENJO_MODELS で別の場所を指定することもできる。
MODELS = Path(os.environ.get("JIKKENJO_MODELS", ROOT / "models"))
MENAGERIE = MODELS / "menagerie"

# 本書で作ったシーン（床・箱・単振り子など）の置き場所
SCENES = Path(__file__).resolve().parent / "scenes"

# 実験のログや GIF の保存先
OUTPUT = ROOT / "output"


def robot_dir(name: str) -> Path:
    """Menagerie のロボットフォルダ（例: "unitree_go2"）を返す。"""
    return MENAGERIE / name
