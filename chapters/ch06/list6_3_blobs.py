"""リスト6-3　マスクの画素を、つながったかたまりに分けて数える。"""

import imageio.v3 as iio
from matplotlib.colors import rgb_to_hsv

from jikkenjo.plot import output_dir
from jikkenjo.vision import HUES, color_mask, find_blobs

folder = output_dir("ch06")
for picture in ["home.png", "look.png"]:  # リスト6-1で撮った 2 枚
    hsv = rgb_to_hsv(iio.imread(folder / picture) / 255.0)
    print(picture)
    for color in HUES:
        blobs = find_blobs(color_mask(hsv, color), min_area=1)  # 小さくても捨てない
        sizes = sorted(len(pixels) for pixels in blobs)
        print(f"  {color}: かたまり {len(blobs)} 個、画素の数 {sizes}")
