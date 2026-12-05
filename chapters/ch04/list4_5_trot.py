"""リスト4-5　トロットで 0.3 m/s で歩かせ、1 秒ごとに様子を表示する。"""

import mujoco

from jikkenjo.quad import Trot, load_go2, pd_torque, stand_up, support_torque, tilt

m, d = load_go2()
stand_up(m, d)  # まず 1 秒立たせる
gait = Trot()
vx, wz = 0.3, 0.0  # 進ませたい速さ [m/s] と旋回の速さ [rad/s]
start, x_start = d.time, d.qpos[0]
x_last = x_start
for second in range(1, 9):  # 8 秒歩かせる
    while d.time - start < second:
        # 関節角度の目標と、地面についている脚
        q, stance = gait.joints(d.time - start, vx, wz)
        d.ctrl[:] = pd_torque(d, q) + support_torque(m, d, stance)
        mujoco.mj_step(m, d)
    x = d.qpos[0]
    print(f"{second} 秒: 進んだ距離 {x - x_start:.2f} m、"
          f"この 1 秒の速さ {x - x_last:.2f} m/s、"
          f"高さ {d.qpos[2] * 100:.1f} cm、傾き {tilt(d):.1f} 度")
    x_last = x
print(f"平均の速さ {(x_last - x_start) / 8:.3f} m/s（指令 {vx} m/s）")
