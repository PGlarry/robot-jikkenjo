"""グラフ描画の小さな道具。"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

from .paths import OUTPUT

# 日本語を表示できるフォントの候補（上から順に、見つかったものを使う）
JAPANESE_FONTS = [
    "Yu Gothic", "Meiryo", "BIZ UDGothic", "MS Gothic",  # Windows
    "Hiragino Sans",  # macOS
    "Noto Sans JP", "Noto Sans CJK JP", "IPAexGothic",  # Linux など
]


def use_japanese_font() -> str | None:
    """グラフで日本語が「□」にならないよう、日本語フォントを設定する。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in JAPANESE_FONTS:
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False  # マイナス記号の文字化けを防ぐ
            return name
    print("日本語フォントが見つかりませんでした。グラフの日本語は表示されないことがあります。")
    return None


def output_dir(chapter: str) -> Path:
    """実験結果の保存先（output/ch02 など）を作って返す。"""
    path = OUTPUT / chapter
    path.mkdir(parents=True, exist_ok=True)
    return path
