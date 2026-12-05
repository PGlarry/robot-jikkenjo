"""リスト1-1　箱を床に落として、0.1 秒ごとに高さを表示する。"""

import mujoco

from jikkenjo.scene import load_model

m = load_model("box_drop.xml")  # シーンを読み込んで、モデルを作る
d = mujoco.MjData(m)  # 動いている状態（位置や速度）を入れる入れ物
print("時間の刻み:", m.opt.timestep, "秒")

for i in range(751):  # 0.002 秒 × 750 回 = 1.5 秒
    if i % 50 == 0:  # 50 回に 1 回（0.1 秒ごと）表示する
        line = f"t = {d.time:.1f} s  高さ {d.qpos[2]:.3f} m"
        fall = 1.0 - 0.5 * 9.81 * d.time**2  # 床がないときの高さ（自由落下の式）
        if fall > 0:  # 床の上にあるあいだだけ、式の値も並べる
            line += f"  （式では {fall:.3f} m）"
        print(line)
    mujoco.mj_step(m, d)  # 物理を 1 刻み進める
