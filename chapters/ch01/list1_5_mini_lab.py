"""リスト1-5　実験場の骨組み：一時停止、リセット、押すをキーで操作する。"""

import queue
import time

import mujoco
import mujoco.viewer
import numpy as np

from jikkenjo import keys
from jikkenjo.scene import load_model

m = load_model("box_drop.xml")
d = mujoco.MjData(m)
rng = np.random.default_rng()  # 乱数（押す向きを決める）
pressed = queue.Queue()  # 押されたキーを、順番に入れておく箱
paused = False


def on_key(key):
    """キーが押されると、ビューアから呼ばれる。ここでは箱に入れるだけ。"""
    pressed.put(key)


def handle_key(key):
    """押されたキーに応じて、実験場を操作する。"""
    global paused
    if key == keys.SPACE:  # 一時停止 / 再開
        paused = not paused
    elif key == keys.BACKSPACE:  # 最初の状態に戻す
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
    elif key == keys.ENTER:  # ランダムな向きに、水平に 1 m/s で押す
        angle = rng.uniform(0, 2 * np.pi)
        d.qvel[0] += np.cos(angle)
        d.qvel[1] += np.sin(angle)


with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
    last = time.perf_counter()
    while viewer.is_running():
        while not pressed.empty():
            handle_key(pressed.get())
        now = time.perf_counter()
        elapsed, last = min(now - last, 0.1), now  # 前の回から実際にたった時間
        if not paused:
            goal = d.time + elapsed
            while d.time < goal:
                mujoco.mj_step(m, d)
        state = "PAUSED" if paused else f"t = {d.time:.2f} s"
        viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, state,
                          "Space: pause  Backspace: reset  Enter: push"))
        viewer.sync()
        time.sleep(1 / 60)
