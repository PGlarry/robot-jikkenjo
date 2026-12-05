"""最低限の動作確認。uv run pytest で実行する。"""

import mujoco
import numpy as np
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
    from jikkenjo import keys
    from jikkenjo.app import Lab
    from jikkenjo.scene import load_model

    lab = Lab(load_model("pendulum.xml"))
    for _ in range(60):  # 60 コマ = 1 秒
        lab.step_frame()
    assert abs(lab.d.time - 1.0) < 0.003
    lab.handle_key(keys.ENTER)
    assert lab.d.qvel[0] != 0.0
    lab.handle_key(keys.SPACE)
    assert lab.paused
    lab.handle_key(keys.BACKSPACE)
    assert lab.d.time == 0.0


def test_joint_mode_pendulum_reaches_target(tmp_path, monkeypatch):
    import math

    from jikkenjo import keys, plot
    from jikkenjo.app import Lab
    from jikkenjo.joint_mode import JointMode
    from jikkenjo.scene import load_model

    monkeypatch.setattr(plot, "OUTPUT", tmp_path)
    lab = Lab(load_model("pendulum.xml"), JointMode())
    for _ in range(30):  # 0.5 秒たってからキーを押す
        lab.step_frame()
    for _ in range(12):  # 5 度 × 12 回 = 60 度
        lab.handle_key(keys.UP)
    for _ in range(120):  # 2 秒
        lab.step_frame()
    assert abs(math.degrees(lab.d.qpos[0]) - 60.0) < 0.5  # 重力補償があるので目標で止まる
    lab.mode.close()
    assert (tmp_path / "ch02" / "joint_response.png").exists()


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


@needs_models
def test_joint_mode_panda_moves_joint4():
    import math

    from jikkenjo import keys
    from jikkenjo.app import Lab
    from jikkenjo.joint_mode import JointMode
    from jikkenjo.scene import load_model

    lab = Lab(load_model(robot_dir("franka_emika_panda") / "scene.xml"), JointMode())
    assert len(lab.mode.acts) == 7  # グリッパーは対象外
    for _ in range(3):
        lab.handle_key(keys.RIGHT)  # 関節 4 を選ぶ
    for _ in range(6):
        lab.handle_key(keys.UP)  # +30 度
    for _ in range(90):
        lab.step_frame()
    q4 = math.degrees(lab.d.qpos[3])
    assert abs(q4 - (-90.0 + 30.0)) < 1.0  # 位置サーボなので重力でわずかにずれる


def test_arm2_fk_matches_formula():
    import math

    from jikkenjo.scene import load_model

    m = load_model("arm2.xml")
    d = mujoco.MjData(m)
    d.qpos[:] = (math.radians(30), math.radians(60))
    mujoco.mj_kinematics(m, d)
    x = 0.30 * math.cos(math.radians(30)) + 0.25 * math.cos(math.radians(90))
    y = 0.30 * math.sin(math.radians(30)) + 0.25 * math.sin(math.radians(90))
    assert abs(d.site("hand").xpos[0] - x) < 1e-9
    assert abs(d.site("hand").xpos[1] - y) < 1e-9


@needs_models
def test_arm_mode_moves_hand_and_picks_block():
    from jikkenjo import keys
    from jikkenjo.app import Lab
    from jikkenjo.arm import tcp_pose
    from jikkenjo.arm_mode import ArmMode
    from jikkenjo.scene import load_model

    lab = Lab(load_model("pick.xml", "franka_emika_panda"), ArmMode())
    p0, _ = tcp_pose(lab.m, lab.d)
    for _ in range(5):
        lab.handle_key(keys.PAGE_DOWN)  # 10 cm 下げる
    for _ in range(90):  # 1.5 秒
        lab.step_frame()
    p1, _ = tcp_pose(lab.m, lab.d)
    assert abs((p0[2] - p1[2]) - 0.10) < 0.01

    lab.handle_key(keys.KEY_8)  # ブロックを置き直してから
    lab.handle_key(keys.KEY_7)  # 自動でつかんで置く
    for _ in range(60 * 10):
        lab.step_frame()
    assert lab.mode.seq is None  # 手順が最後まで終わった
    cube = lab.d.body("cube").xpos
    goal = lab.d.site("goal").xpos
    assert np.hypot(*(cube - goal)[:2]) < 0.02 and cube[2] < 0.03

    lab.handle_key(keys.BACKSPACE)
    assert lab.mode.seq is None and lab.d.time == 0.0


def test_go2_leg_ik_inverts_fk():
    from jikkenjo.quad import leg_fk, leg_ik

    for side in (1, -1):
        for p in [(0.0, side * 0.0955, -0.27), (0.08, side * 0.12, -0.22), (-0.1, side * 0.05, -0.3)]:
            assert np.allclose(leg_fk(leg_ik(p, side), side), p, atol=1e-9)


@needs_models
def test_go2_leg_fk_matches_model():
    from jikkenjo.quad import HIP_POS, LEGS, SIDE, leg_fk, load_go2

    m, d = load_go2()
    d.qpos[:7] = (0, 0, 0, 1, 0, 0, 0)  # 胴体を原点に、まっすぐ置く
    d.qpos[7:19] = [0.2, 0.8, -1.5, -0.1, 1.0, -2.0, 0.3, 0.7, -1.2, 0.0, 1.1, -1.9]
    mujoco.mj_kinematics(m, d)
    for i, leg in enumerate(LEGS):
        foot = HIP_POS[i] + leg_fk(d.qpos[7 + 3 * i:10 + 3 * i], SIDE[i])
        assert np.linalg.norm(d.geom(leg).xpos - foot) < 0.003  # 足の球の位置のずれ 2 mm を許す


@needs_models
def test_quad_mode_walks_turns_and_stops(tmp_path, monkeypatch):
    from jikkenjo import keys, quad_mode
    from jikkenjo.app import Lab
    from jikkenjo.quad import heading, load_go2

    monkeypatch.setattr(quad_mode, "output_dir", lambda chapter: tmp_path)
    m, _ = load_go2()
    lab = Lab(m, quad_mode.QuadMode())
    for _ in range(3):
        lab.handle_key(keys.UP)  # 0.3 m/s
    for _ in range(60 * 4):
        lab.step_frame()
    assert 0.9 < lab.d.qpos[0] < 1.4  # 0.3 m/s で約 4 秒（加速の分だけ少ない）
    lab.handle_key(keys.KEY_6)
    lab.handle_key(keys.LEFT)
    lab.handle_key(keys.LEFT)  # その場で 0.6 rad/s で回る
    for _ in range(60 * 3):
        lab.step_frame()
    assert heading(lab.d) > 60  # 3 秒で 103 度の指令。少なくとも 60 度は回る
    lab.handle_key(keys.KEY_6)
    for _ in range(60 * 2):
        lab.step_frame()
    assert not lab.mode.walking and not lab.mode.down
    lab.push(1.5)
    for _ in range(60 * 4):
        lab.step_frame()
    assert len(lab.mode.log) == 1
    lab.mode.close()
    assert (tmp_path / "lab_pushes.csv").exists()


@needs_models
def test_policy_numpy_matches_layers():
    from jikkenjo.policy import OBS_SIZE, Policy
    rng = np.random.default_rng(0)
    weights = {"w0": rng.normal(size=(8, OBS_SIZE)), "b0": rng.normal(size=8),
               "w1": rng.normal(size=(12, 8)), "b1": rng.normal(size=12)}
    obs = rng.normal(size=OBS_SIZE)
    expected = np.clip(weights["w1"] @ np.tanh(weights["w0"] @ obs + weights["b0"])
                       + weights["b1"], -1, 1)
    assert np.allclose(Policy(weights)(obs), expected)


@needs_models
def test_walk_env_rhythm_reward_cannot_tell_standing_from_walking():
    pytest.importorskip("gymnasium")
    from jikkenjo.walk_env import WalkEnv
    env = WalkEnv(reward="rhythm", cmd=(0.5, 0.0), push=False, seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    total = 0.0
    for _ in range(175):  # 3.5 秒 = トロット 10 周期
        obs, reward, terminated, truncated, terms = env.step(np.zeros(12))
        total += terms["rhythm"]
    assert not terminated
    assert abs(total / 175 - 0.6) < 0.02  # 立っているだけで、支持期の割合と同じ点


@needs_models
def test_policy_mode_walks_with_author_policy(tmp_path, monkeypatch):
    from jikkenjo import keys, quad_mode
    from jikkenjo.app import Lab
    from jikkenjo.policy_mode import PolicyMode
    from jikkenjo.quad import load_go2

    monkeypatch.setattr(quad_mode, "output_dir", lambda chapter: tmp_path)
    m, _ = load_go2()
    lab = Lab(m, PolicyMode())
    for _ in range(60):
        lab.step_frame()
    for _ in range(3):
        lab.handle_key(keys.UP)  # 0.3 m/s
    for _ in range(60 * 4):
        lab.step_frame()
    assert 0.8 < lab.d.qpos[0] < 1.6
    lab.push(1.5)
    for _ in range(60 * 4):
        lab.step_frame()
    assert len(lab.mode.log) == 1 and not lab.mode.down
    lab.mode.close()
    assert (tmp_path / "lab_pushes.csv").exists()


def test_find_blobs_separates_touching_corners():
    from jikkenjo.vision import find_blobs
    mask = np.zeros((10, 10), bool)
    mask[1:4, 1:4] = True  # 9 画素
    mask[4:6, 4:6] = True  # 角だけで接する 4 画素（上下左右ではつながらない）
    mask[8, 8] = True  # 1 画素
    sizes = sorted(len(b) for b in find_blobs(mask, min_area=2))
    assert sizes == [4, 9]


def test_block_pose_of_rectangle():
    from jikkenjo.vision import block_pose
    xs, ys = np.meshgrid(np.linspace(-0.03, 0.03, 61), np.linspace(-0.015, 0.015, 31))
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1)
    yaw = np.radians(30)
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    center, est, length, width = block_pose(pts @ R.T + (0.5, -0.1))
    assert np.allclose(center, (0.5, -0.1))
    assert abs(est - yaw) < 1e-6
    assert abs(length - 0.06) < 0.002 and abs(width - 0.03) < 0.002


@needs_models
def test_camera_finds_blocks_where_they_are():
    import math
    from jikkenjo.scene import load_model
    from jikkenjo.sort import BLOCKS, look_pose
    from jikkenjo.vision import Camera
    m = load_model("sort.xml", "franka_emika_panda")
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.qpos[:7] = look_pose(m)
    mujoco.mj_forward(m, d)
    camera = Camera(m)
    blocks = camera.find_blocks(d, camera.take(d))
    camera.close()
    assert sorted(b.color for b in blocks) == sorted(n[:-1] for n in BLOCKS)
    for b in blocks:
        nearest = min(math.dist(d.body(n).xpos[:2], (b.x, b.y)) for n in BLOCKS
                      if n.startswith(b.color))
        assert nearest < 0.002


@needs_models
def test_sort_mode_sorts_and_gives_up(monkeypatch):
    from jikkenjo import keys
    from jikkenjo.app import Lab
    from jikkenjo.scene import load_model
    from jikkenjo.sort import BLOCKS
    from jikkenjo.sort_mode import SortMode

    lab = Lab(load_model("sort.xml", "franka_emika_panda"), SortMode())
    lab.handle_key(keys.KEY_7)
    for _ in range(60 * 75):
        lab.step_frame()
    assert lab.mode.job is None
    for name in BLOCKS:
        x, y, z = lab.d.body(name).xpos
        tray = lab.d.site(f"tray_{name[:-1]}").xpos
        assert abs(x - tray[0]) < 0.05 and abs(y - tray[1]) < 0.06 and z < 0.03
    assert lab.mode.image(lab.m, lab.d).shape == (240, 320, 3)

    # グリッパーが閉じない（つかめない）ときは、2 回目であきらめて止まる
    lab.handle_key(keys.KEY_8)
    real = lab.mode.control

    def never_grip(m, d):
        real(m, d)
        d.ctrl[7] = 255
    monkeypatch.setattr(lab.mode, "control", never_grip)
    lab.handle_key(keys.KEY_7)
    for _ in range(60 * 150):
        lab.step_frame()
        if lab.mode.job is None:
            break
    assert lab.mode.job is None
    lab.mode.close()
