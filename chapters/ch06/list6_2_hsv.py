"""リスト6-2　画素の色を RGB と HSV で比べ、色ごとのマスクを作る。"""

import imageio.v3 as iio
import numpy as np
from matplotlib.colors import rgb_to_hsv

from jikkenjo.plot import output_dir
from jikkenjo.vision import HUES, color_mask

folder = output_dir("ch06")
image = iio.imread(folder / "look.png")  # リスト6-1で撮った、腕をよけた写真
hsv = rgb_to_hsv(image / 255.0)  # RGB（0〜1）を HSV（どれも 0〜1）に直す

# 調べる画素の (行, 列)。写真の左上が (0, 0)
POINTS = {"赤（上の面）": (327, 516), "赤（横の面）": (325, 499),
          "黄（上の面）": (257, 402), "緑（上の面）": (309, 315),
          "床（暗いマス）": (281, 257), "赤のトレイ": (365, 106)}
for name, (r, c) in POINTS.items():
    h, s, v = hsv[r, c]
    print(f"{name}: RGB {image[r, c]}  H {h * 360:3.0f} 度  S {s:.2f}  V {v:.2f}")

for color in HUES:
    mask = color_mask(hsv, color)  # 色の範囲に入る画素が True
    iio.imwrite(folder / f"mask_{color}.png", mask.astype(np.uint8) * 255)
    print(f"{color} の範囲に入る画素: {mask.sum()} 個")
