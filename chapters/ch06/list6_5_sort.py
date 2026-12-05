"""リスト6-5　カメラで見て、ブロックを色ごとに仕分ける。並べ方を変えて 10 回試す。"""

import mujoco
import numpy as np

from jikkenjo.arm import N_ARM, gravity_offset
from jikkenjo.scene import load_model
from jikkenjo.sort import BLOCKS, scatter_blocks, sort_blocks
from jikkenjo.vision import Camera

m = load_model("sort.xml", "franka_emika_panda")
d = mujoco.MjData(m)
camera = Camera(m)


def sorted_count():
    """正しい色のトレイの上に置けたブロックの数。"""
    count = 0
    for name in BLOCKS:
        x, y, z = d.body(name).xpos
        tx, ty, _ = d.site(f"tray_{name[:-1]}").xpos  # "red1" なら "tray_red"
        count += abs(x - tx) < 0.05 and abs(y - ty) < 0.06 and z < 0.03
    return count


total = 0
for trial in range(10):
    mujoco.mj_resetDataKeyframe(m, d, 0)
    if trial > 0:  # 1 回目はシーンのままの並べ方、2 回目からはランダム
        scatter_blocks(m, d, np.random.default_rng(trial))
    say = print if trial == 0 else (lambda text: None)  # 途中経過は 1 回目だけ表示
    for q, grip in sort_blocks(m, d, camera, say=say):
        d.ctrl[:N_ARM] = q + gravity_offset(m, d)
        d.ctrl[N_ARM] = grip
        mujoco.mj_step(m, d)
    total += sorted_count()
    print(f"{trial + 1} 回目: {sorted_count()}/6 個を仕分けた（{d.time:.1f} 秒）")
print(f"合計: {total}/60 個")
camera.close()
