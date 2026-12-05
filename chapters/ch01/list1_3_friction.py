"""リスト1-3　摩擦係数を変えて、押した箱が滑る距離を比べる。"""

import mujoco

from jikkenjo.scene import load_model

m = load_model("box_drop.xml")
d = mujoco.MjData(m)
box = d.body("box")  # 名前で箱のボディを取り出す（位置は box.xpos で読める）
print("geom の数:", m.ngeom, " 名前:", [m.geom(i).name for i in range(m.ngeom)])


def slide(mu, speed=1.0):
    """摩擦係数 mu のとき、床に置いた箱を speed [m/s] で押して、滑った距離を返す。"""
    m.geom_friction[:, 0] = mu  # 床と箱の両方の摩擦係数（1 列目が滑りの摩擦）
    mujoco.mj_resetData(m, d)  # 最初の状態（空中）に戻す
    while d.time < 2.0:  # 落ちて止まるまで待つ
        mujoco.mj_step(m, d)
    start = box.xpos.copy()  # 押す前の位置（copy しないと、あとで値が変わる）
    d.qvel[0] += speed  # x の向きに押す
    while d.time < 4.0:
        mujoco.mj_step(m, d)
    return box.xpos[0] - start[0]


for mu in (1.0, 0.6, 0.3):
    formula = 1.0**2 / (2 * mu * 9.81)  # v² / (2 μ g)
    print(f"摩擦係数 {mu:.1f}: 滑った距離 {slide(mu) * 100:4.1f} cm  "
          f"（式では {formula * 100:4.1f} cm）")
