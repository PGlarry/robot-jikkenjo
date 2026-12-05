"""リスト2-6　Panda のアクチュエータの中にある PD 制御を調べる。"""

import math

import mujoco

from jikkenjo.paths import robot_dir

m = mujoco.MjModel.from_xml_path(str(robot_dir("franka_emika_panda") / "scene.xml"))
d = mujoco.MjData(m)

# アクチュエータの力 = gain × 指令 + bias0 + bias1 × 角度 + bias2 × 角速度
# bias1 = −Kp、bias2 = −Kd のとき、力 = Kp × (指令 − 角度) − Kd × 角速度
print("関節      Kp     Kd   トルク上限 [N·m]")
for i in range(7):
    kp = m.actuator_gainprm[i, 0]
    kd = -m.actuator_biasprm[i, 2]
    limit = m.actuator_forcerange[i, 1]
    print(f"joint{i + 1}  {kp:6.0f}  {kd:5.0f}  {limit:6.0f}")

# 初期姿勢 home にする（指令 ctrl も home の角度になる）
mujoco.mj_resetDataKeyframe(m, d, 0)
for _ in range(1000):  # 2 秒待って落ち着かせる
    mujoco.mj_step(m, d)

print("\n関節    目標とのずれ   重力トルク ÷ Kp")
for i in range(7):
    error = d.ctrl[i] - d.qpos[i]  # 指令（目標角度）と実際の角度の差
    # 止まっているときの重力トルク ÷ Kp
    predicted = d.qfrc_bias[i] / m.actuator_gainprm[i, 0]
    print(f"joint{i + 1}  {math.degrees(error):+8.3f} 度   "
          f"{math.degrees(predicted):+8.3f} 度")
