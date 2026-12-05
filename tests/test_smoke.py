"""最低限の動作確認。uv run pytest で実行する。"""

import mujoco
import pytest

from jikkenjo.paths import SCENES, robot_dir


@pytest.mark.parametrize("name", ["box_drop.xml", "pendulum.xml"])
def test_own_scenes_load_and_step(name):
    m = mujoco.MjModel.from_xml_path(str(SCENES / name))
    d = mujoco.MjData(m)
    for _ in range(500):
        mujoco.mj_step(m, d)
    assert d.time > 0.99


def test_box_falls_to_floor():
    m = mujoco.MjModel.from_xml_path(str(SCENES / "box_drop.xml"))
    d = mujoco.MjData(m)
    for _ in range(1500):  # 3 秒
        mujoco.mj_step(m, d)
    z = d.body("box").xpos[2]
    assert 0.09 < z < 0.11  # 一辺 0.2 m の箱が床に静止している


def test_pendulum_rests_without_push():
    m = mujoco.MjModel.from_xml_path(str(SCENES / "pendulum.xml"))
    d = mujoco.MjData(m)
    for _ in range(1000):
        mujoco.mj_step(m, d)
    assert abs(d.qpos[0]) < 1e-6  # 支柱にぶつかって勝手に揺れていないこと


def test_lab_runs_in_real_time_and_keys_work():
    from jikkenjo.app import KEY_BACKSPACE, KEY_ENTER, KEY_SPACE, Lab
    from jikkenjo.scene import load_model

    lab = Lab(load_model("pendulum.xml"))
    for _ in range(60):  # 60 コマ = 1 秒
        lab.step_frame()
    assert abs(lab.d.time - 1.0) < 0.003
    lab.handle_key(KEY_ENTER)
    assert lab.d.qvel[0] != 0.0
    lab.handle_key(KEY_SPACE)
    assert lab.paused
    lab.handle_key(KEY_BACKSPACE)
    assert lab.d.time == 0.0


needs_models = pytest.mark.skipif(
    not (robot_dir("unitree_go2") / "go2.xml").exists(),
    reason="モデル未取得（python -m jikkenjo fetch）",
)


@needs_models
@pytest.mark.parametrize("robot,xml", [("franka_emika_panda", "scene.xml"), ("unitree_go2", "scene.xml")])
def test_menagerie_models_load(robot, xml):
    m = mujoco.MjModel.from_xml_path(str(robot_dir(robot) / xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    for _ in range(100):
        mujoco.mj_step(m, d)
    assert m.nu > 0
