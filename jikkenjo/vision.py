"""第6章：カメラの画像から、色のついたブロックを見つける道具。

  Camera          シーンのカメラで写真を撮り、画素の位置を机の上の位置に直す
  color_mask()    HSV の色の範囲に入る画素を True にした画像（マスク）を作る
  find_blobs()    マスクの True の画素を、つながったかたまりごとに分ける
  block_pose()    かたまりの点の集まりから、ブロックの中心・向き・大きさを求める
  find_blocks()   写真から、色ごとにブロックを見つける
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np
from matplotlib.colors import rgb_to_hsv

# 色相（Hue）の範囲 [度]。赤は 0 度をまたぐので、-15〜15 度と書く
HUES = {"red": (-15, 15), "yellow": (35, 70), "green": (90, 160)}
MIN_S = 0.5  # 彩度（Saturation）がこれより小さい画素は、色がついていないとみなす
MIN_V = 0.3  # 明度（Value）がこれより小さい画素は、暗すぎるので使わない
MIN_AREA = 200  # これより画素の少ないかたまりは、ブロックではないとみなす
BLOCK_TOP = 0.04  # ブロックの上の面の高さ [m]（高さ 4 cm）


def color_mask(hsv, color):
    """HSV の画像から、color の範囲に入る画素を True にしたマスクを返す。"""
    lo, hi = HUES[color]
    hue = hsv[..., 0] * 360  # 0〜1 の値を、0〜360 度に直す
    hue = np.where(hue > 180, hue - 360, hue)  # 350 度を -10 度のように直す
    return ((lo <= hue) & (hue <= hi)
            & (hsv[..., 1] >= MIN_S) & (hsv[..., 2] >= MIN_V))


def find_blobs(mask, min_area=MIN_AREA):
    """マスクの True の画素を、上下左右でつながったかたまりに分ける。

    戻り値はかたまりのリスト。1 つのかたまりは、画素の (行, 列) を並べた配列である。
    """
    height, width = mask.shape
    seen = np.zeros_like(mask)  # もう調べた画素
    blobs = []
    for start in zip(*np.nonzero(mask)):  # True の画素を 1 つずつ見ていく
        if seen[start]:
            continue
        seen[start] = True
        todo, pixels = [start], []  # これから調べる画素、かたまりの画素
        while todo:
            r, c = todo.pop()
            pixels.append((r, c))
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if (0 <= rr < height and 0 <= cc < width
                        and mask[rr, cc] and not seen[rr, cc]):
                    seen[rr, cc] = True
                    todo.append((rr, cc))
        if len(pixels) >= min_area:  # 小さすぎるかたまりは捨てる
            blobs.append(np.array(pixels))
    return blobs


@dataclass
class Block:
    """見つけたブロック 1 つ分の情報。"""

    color: str
    x: float  # 中心の位置 [m]
    y: float
    yaw: float  # 長い辺の向き [rad]（-90〜90 度）
    length: float  # 長い辺と短い辺の長さ [m]
    width: float
    pixels: np.ndarray  # 写真の中の画素の (行, 列)


def block_pose(points):
    """机の上の点の集まり（N 行 2 列）から、中心、長い辺の向き、辺の長さを求める。"""
    center = points.mean(axis=0)
    cov = np.cov((points - center).T)  # 点の広がり方（共分散行列）
    yaw = 0.5 * math.atan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])
    spread = np.linalg.eigvalsh(cov)[::-1]  # 長い向きと短い向きの広がり（大きい順）
    length, width = np.sqrt(12 * spread)  # 長方形なら、辺の長さ = √(12 × 広がり)
    return center, yaw, length, width


class Camera:
    """シーンに置いたカメラ。写真を撮り、写真の中の位置を机の上の位置に直す。"""

    def __init__(self, m, name="overhead", width=640, height=480):
        self.m, self.name = m, name
        self.id = m.camera(name).id
        self.width, self.height = width, height
        self.renderer = mujoco.Renderer(m, height, width)
        # 焦点距離 [画素]：画像の中心から上端までの画素数 ÷ tan（縦の画角の半分）
        fovy = math.radians(m.cam_fovy[self.id])
        self.focal = (height / 2) / math.tan(fovy / 2)

    def take(self, d):
        """いまの状態を撮る。戻り値は 高さ × 幅 × 3 の RGB の画像（0〜255）。"""
        self.renderer.update_scene(d, self.name)
        return self.renderer.render()

    def to_table(self, d, pixels, z=BLOCK_TOP):
        """画素の (行, 列) を、高さ z の水平な面の上の位置 (x, y) に直す。"""
        rows = pixels[:, 0] + 0.5  # 画素の中心
        cols = pixels[:, 1] + 0.5
        # カメラから見た光線の向き（右が x、上が y、カメラは -z の向きを見ている）
        ray = np.stack([(cols - self.width / 2) / self.focal,
                        -(rows - self.height / 2) / self.focal,
                        -np.ones(len(pixels))])
        ray = d.cam_xmat[self.id].reshape(3, 3) @ ray  # 世界の向きに直す
        origin = d.cam_xpos[self.id]  # カメラの位置
        t = (z - origin[2]) / ray[2]  # 光線が高さ z に届くまでの長さ
        return (origin[:, None] + ray * t)[:2].T

    def find_blocks(self, d, image):
        """写真から、色ごとにブロックを見つける。"""
        hsv = rgb_to_hsv(image / 255.0)  # 0〜1 の RGB を HSV に直す
        blocks = []
        for color in HUES:
            for pixels in find_blobs(color_mask(hsv, color)):
                center, yaw, length, width = block_pose(self.to_table(d, pixels))
                blocks.append(Block(color, *center, yaw, length, width, pixels))
        return blocks

    def close(self):
        self.renderer.close()


def draw_blocks(image, blocks):
    """写真に、見つけたブロックの印（かたまりを白く縁取り、中心に十字）を描く。"""
    out = image.copy()
    for b in blocks:
        mask = np.zeros(image.shape[:2], bool)
        mask[b.pixels[:, 0], b.pixels[:, 1]] = True
        inner = mask.copy()  # 上下左右がすべてかたまりの画素なら、縁ではない
        inner[1:-1, 1:-1] &= (mask[:-2, 1:-1] & mask[2:, 1:-1]
                              & mask[1:-1, :-2] & mask[1:-1, 2:])
        out[mask & ~inner] = 255
        r, c = b.pixels.mean(axis=0).astype(int)
        out[r - 1:r + 2, c - 6:c + 7] = 255
        out[r - 6:r + 7, c - 1:c + 2] = 255
    return out
