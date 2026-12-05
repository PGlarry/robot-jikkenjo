"""リスト1-4　ビューアのウィンドウを開いて、箱が落ちるようすを見る。"""

import time

import mujoco
import mujoco.viewer

from jikkenjo.scene import load_model

m = load_model("box_drop.xml")
d = mujoco.MjData(m)

with mujoco.viewer.launch_passive(m, d) as viewer:  # ウィンドウを開く
    start = time.perf_counter()  # 始めた時刻（秒）
    while viewer.is_running():  # ウィンドウが閉じられるまで繰り返す
        # シミュレーションの時刻が、実際にたった時間に追いつくまで進める
        while d.time < time.perf_counter() - start:
            mujoco.mj_step(m, d)
        viewer.sync()  # いまの状態を画面に描く
        time.sleep(0.01)  # 少し休んで、パソコンに余裕を残す
print("ウィンドウが閉じられました。")
