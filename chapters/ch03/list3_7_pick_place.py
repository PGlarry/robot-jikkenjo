"""リスト3-7　手順（状態）を順に進めて、ブロックをつかんで置く。位置を変えて 10 回試す。"""

import math

import mujoco
import numpy as np

from jikkenjo.arm import Sequencer, cube_yaw, gravity_offset, pick_and_place
from jikkenjo.scene import load_model


def trial(seed, verbose=False):
    """ブロックをランダムな位置と向きに置き、つかんで置き場所へ運ぶ。"""
    rng = np.random.default_rng(seed)
    m = load_model("pick.xml", "franka_emika_panda")
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    a = m.joint("cube").qposadr[0]  # ブロックの位置と向きが qpos のどこにあるか
    yaw = rng.uniform(-math.pi / 4, math.pi / 4)
    d.qpos[a:a + 3] = (rng.uniform(0.35, 0.65), rng.uniform(-0.25, 0.25), 0.02)
    d.qpos[a + 3:a + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
    mujoco.mj_forward(m, d)
    goal = d.site("goal").xpos.copy()

    steps = pick_and_place(d.qpos[a:a + 3], cube_yaw(d.qpos[a + 3:a + 7]), goal)
    seq = Sequencer(m, steps, d.qpos[:7], d.time)
    state = None
    while not seq.done:
        if verbose and seq.name != state:  # 状態が変わったら表示する
            state = seq.name
            print(f"  {d.time:5.2f} 秒: {state}")
        q, d.ctrl[7] = seq.command(d.time)  # 関節角度とグリッパーの指令
        d.ctrl[:7] = q + gravity_offset(m, d)
        mujoco.mj_step(m, d)

    cube = d.qpos[a:a + 3]
    # 置き場所の中心からのずれ
    error = math.hypot(cube[0] - goal[0], cube[1] - goal[1])
    ok = error < 0.02 and cube[2] < 0.03  # 2 cm 以内に、床の上に置けたら成功
    return ok, error, math.degrees(yaw)


print("1 回目の動き:")
trial(0, verbose=True)
results = [trial(seed) for seed in range(10)]
for seed, (ok, error, yaw) in enumerate(results):
    print(f"{seed + 1:2d} 回目: ブロックの向き {yaw:+5.1f} 度、"
          f"ずれ {error * 1000:4.1f} mm  {'成功' if ok else '失敗'}")
print(f"成功 {sum(ok for ok, _, _ in results)} / {len(results)}")
