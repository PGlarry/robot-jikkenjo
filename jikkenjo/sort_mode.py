"""第6章：仕分けモード。カメラで見て、ブロックを色ごとにトレイへ仕分ける。

キー操作は第3章のアームモードと同じ（矢印キーと PageUp/PageDown で指先、6 でグリッパー）。
  7     カメラで見て、作業エリアのブロックを色ごとにトレイへ仕分ける
  8     ブロックを作業エリアにばらまく

画面の右下に、カメラの映像を出す。最後に写真を撮ったときに見つけたブロックを、
白い縁取りと十字で示す。
"""

from . import keys
from .arm import N_ARM, gravity_offset
from .arm_mode import DIRECTIONS, ArmMode
from .sort import scatter_blocks, sort_blocks
from .vision import Camera, draw_blocks


class SortMode(ArmMode):
    name = "仕分けモード"
    help = "Arrows, PageUp/PageDown: move hand\n6: gripper  7: auto sort  8: scatter blocks"

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.camera = None

    def reset(self, m, d):
        if self.camera is None:
            self.camera = Camera(m)
        self.reset_hand(m, d)
        self.job = None  # 仕分けの手順（sort_blocks のジェネレーター）
        self.blocks = []  # 最後に写真を撮ったときに見つけたブロック

    def control(self, m, d):
        if self.job is None:  # キー操作で動かす（第3章のアームモードと同じ）
            super().control(m, d)
            return
        try:
            self.q, self.grip = next(self.job)  # 仕分けの手順を 1 ステップ進める
        except StopIteration:  # 仕分けが終わった
            self.job = None
            self.reset_hand(m, d)  # ここからは、いまの指先の位置からキーで動かせる
            super().control(m, d)
            return
        self.q_now = self.q.copy()
        d.ctrl[:N_ARM] = self.q + gravity_offset(m, d)
        d.ctrl[N_ARM] = self.grip

    def seen(self, image, blocks):
        """sort_blocks() が写真を撮るたびに呼ばれる。"""
        self.blocks = blocks
        print(f"写真を撮りました。ブロックを {len(blocks)} 個見つけました。")

    def on_key(self, key):
        if self.job is not None and key in (keys.KEY_6, keys.KEY_7, keys.KEY_8, *DIRECTIONS):
            print("仕分けている最中です。終わるまで待つか、Backspace で止めてください。")
        elif key == keys.KEY_7:
            print("仕分けを始めます。")
            self.job = sort_blocks(self.m, self.d, self.camera, seen=self.seen)
        elif key == keys.KEY_8:
            scatter_blocks(self.m, self.d, self.rng)
            self.blocks = []
            print("ブロックをばらまきました。")
        else:
            return super().on_key(key)
        return True

    def image(self, m, d):
        """画面の右下に出す画像：カメラの映像に、見つけたブロックの印を描いたもの。"""
        picture = draw_blocks(self.camera.take(d), self.blocks)
        return picture[::2, ::2]  # 縦横 1/2 に縮める（320 × 240）

    def status(self, m, d):
        text = super().status(m, d)
        return text + ("  auto: sorting" if self.job is not None else "")

    def close(self):
        if self.camera is not None:
            self.camera.close()
