"""第4章コラム　人形ロボット G1 と Go2 を、立たせたまま押して、倒れる強さを比べる。"""

import mujoco

from jikkenjo.paths import robot_dir
from jikkenjo.quad import load_go2, pd_torque, stand_pose, support_torque, tilt
from jikkenjo.scene import load_model


def load_g1():
    """G1 のモデルとデータを作り、キーフレーム（立った姿勢）に置く。"""
    m = load_model(robot_dir("unitree_g1") / "scene.xml")
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    return m, d


def stands(robot, axis, speed):
    """立たせて 1 秒後に胴体を押し、3 秒後も立っていれば True。"""
    if robot == "G1":
        m, d = load_g1()
        q = d.qpos[7:].copy()  # 立った姿勢の関節角度
    else:
        m, d = load_go2()
        q = stand_pose()
    while d.time < 4.0:
        if abs(d.time - 1.0) < m.opt.timestep / 2:
            d.qvel[axis] += speed  # 胴体に速度を一瞬で加える
        if robot == "G1":
            d.ctrl[:] = q  # 位置サーボに目標の角度を渡す（第2章の Panda と同じ）
        else:
            d.ctrl[:] = pd_torque(d, q) + support_torque(m, d, [True] * 4)
        mujoco.mj_step(m, d)
        if tilt(d) > 45:  # 45 度より傾いたら転倒とする
            return False
    return True


for name, axis, sign in [("前へ", 0, 1.0), ("後ろへ", 0, -1.0), ("横へ", 1, 1.0)]:
    found = []
    for robot in ("G1", "Go2"):
        speed = 0.05
        while speed < 3.0 and stands(robot, axis, sign * speed):
            speed += 0.05  # 0.05 m/s ずつ強くして、初めて倒れた強さを探す
        found.append(f"{robot} は {speed:.2f} m/s")
    print(f"{name}押す: 初めて転倒した強さ " + "、".join(found))
