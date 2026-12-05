"""リスト6-1　真上のカメラで写真を撮る。初期姿勢と、腕を横へよけた姿勢の 2 枚。"""

import imageio.v3 as iio
import mujoco

from jikkenjo.plot import output_dir
from jikkenjo.scene import load_model
from jikkenjo.sort import look_pose
from jikkenjo.vision import Camera

m = load_model("sort.xml", "franka_emika_panda")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)  # 初期姿勢
mujoco.mj_forward(m, d)  # 位置を計算し直す（カメラの位置も決まる）
camera = Camera(m)
folder = output_dir("ch06")

image = camera.take(d)
print(f"写真の形: {image.shape}、値の型: {image.dtype}")
iio.imwrite(folder / "home.png", image)

d.qpos[:7] = look_pose(m)  # 腕を横へよけた姿勢にする（関節角度を直接書き換える）
mujoco.mj_forward(m, d)
iio.imwrite(folder / "look.png", camera.take(d))
print("home.png と look.png を保存しました:", folder)
camera.close()
