"""ロボット実験場の本体：シーンを選んで、MuJoCo のビューアで動かす。

使い方:
    uv run python -m jikkenjo              メニューからシーンを選ぶ
    uv run python -m jikkenjo pendulum     シーン名を直接指定する

キー操作（ビューアのウィンドウを選択した状態で押す）:
    Space      一時停止 / 再開
    Backspace  最初の状態に戻す
    Enter      ロボットをランダムな向きに押す
    9          GIF の録画を始める / 止める（output/gif に保存）
    矢印キー   モードごとの操作（関節モードでは関節の選択と目標角度の変更、
               アームモードでは指先の移動、四足モードと方策モードでは速さと向きの変更。
               仕分けモードではアームモードと同じ。PageUp/PageDown と数字キー 6〜8 も使う）
    マウス     ドラッグで視点を回す。Ctrl を押しながら右ドラッグで物体を引っ張る
"""

import queue
import sys
import time
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mujoco
import imageio.v3 as iio
import mujoco.viewer
import numpy as np

from . import keys
from .arm_mode import ArmMode
from .joint_mode import JointMode
from .mode import Mode
from .paths import OUTPUT
from .paths import SCENES as SCENE_DIR
from .paths import robot_dir
from .policy_mode import PolicyMode
from .quad_mode import QuadMode
from .scene import load_model
from .sort_mode import SortMode

FPS = 60  # 画面の更新回数（1 秒あたり）
GIF_FPS = 15  # GIF のコマ数（1 秒あたり）
GIF_SIZE = (360, 480)  # GIF の高さと幅 [画素]
GIF_MAX = 600  # GIF の最大のコマ数（40 秒分）。これを超えたら自動で止める


@dataclass
class Scene:
    """メニューに並べるシーン1つ分の情報。"""

    name: str  # コマンドで指定する短い名前
    title: str  # メニューに表示する説明
    path: Path  # MJCF ファイル
    robot: str | None = None  # Menagerie のロボットを取り込むときのフォルダ名
    mode: Callable[[], Mode] = field(default=Mode)  # このシーンで使うモードを作る関数

    def available(self) -> bool:
        return self.path.exists() and (self.robot is None or robot_dir(self.robot).exists())


SCENES = [
    Scene("box", "箱を落とす（第1章）", SCENE_DIR / "box_drop.xml"),
    Scene("pendulum", "単振り子：関節モード（第2章）", SCENE_DIR / "pendulum.xml",
          mode=JointMode),
    Scene("panda", "ロボットアーム Franka Panda：関節モード（第2章）",
          robot_dir("franka_emika_panda") / "scene.xml", mode=JointMode),
    Scene("arm2", "2 リンクアーム：関節モード（第3章）", SCENE_DIR / "arm2.xml", mode=JointMode),
    Scene("pick", "Panda でつかんで置く：アームモード（第3章）", SCENE_DIR / "pick.xml",
          robot="franka_emika_panda", mode=ArmMode),
    Scene("go2", "四足ロボット Unitree Go2：四足モード（第4章）",
          robot_dir("unitree_go2") / "scene.xml", mode=QuadMode),
    Scene("go2rl", "四足ロボット Unitree Go2：方策モード（第5章）",
          robot_dir("unitree_go2") / "scene.xml", mode=PolicyMode),
    Scene("sort", "Panda で色ごとに仕分ける：仕分けモード（第6章）", SCENE_DIR / "sort.xml",
          robot="franka_emika_panda", mode=SortMode),
]


class Lab:
    """1つのシーンを動かす。一時停止・リセット・押すの機能を持ち、動かし方はモードに任せる。"""

    def __init__(self, model: mujoco.MjModel, mode: Mode | None = None, seed: int = 0,
                 name: str = "lab"):
        self.m = model
        self.name = name  # GIF のファイル名に使う
        self.frames: list[np.ndarray] | None = None  # 録画中のコマ（録画していないときは None）
        self.recorder: mujoco.Renderer | None = None
        self.d = mujoco.MjData(model)
        self.mode = mode if mode is not None else Mode()
        self.paused = False
        self.rng = np.random.default_rng(seed)
        # キーはビューアのスレッドから届くので、キューに入れて本体のループで処理する
        self.keys: queue.Queue[int] = queue.Queue()
        self.reset()

    # ---- 操作 ----
    def reset(self) -> None:
        """最初の状態に戻す。キーフレーム（初期姿勢）があればそれを使う。"""
        if self.m.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        else:
            mujoco.mj_resetData(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        self.frame_target = self.d.time
        self.mode.reset(self.m, self.d)

    def push(self, speed: float | None = None) -> None:
        """ランダムな向きに押す（速度を一瞬で加える）。強さはモードが決める。"""
        if self.m.nv == 0:
            return
        if speed is None:
            speed = self.mode.push_speed
        if self.m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
            # 宙に浮いた物体やロボット：水平方向に speed [m/s] だけ速度を足す
            angle = self.rng.uniform(0, 2 * np.pi)
            self.d.qvel[0] += speed * np.cos(angle)
            self.d.qvel[1] += speed * np.sin(angle)
        else:
            # 土台に固定されたもの（振り子やアーム）：各関節を回転方向に押す
            self.d.qvel[:] += self.rng.uniform(-2.0, 2.0, self.m.nv) * speed
        self.mode.on_push(speed, self.d)

    def on_key(self, key: int) -> None:
        """ビューアから呼ばれる。ここでは記録するだけにする。"""
        self.keys.put(key)

    def handle_key(self, key: int) -> None:
        if key == keys.SPACE:
            self.paused = not self.paused
            print("一時停止" if self.paused else "再開")
        elif key == keys.BACKSPACE:
            self.reset()
            print("リセット")
        elif key == keys.ENTER:
            self.push()
            print("押した！")
        elif key == keys.KEY_9:
            self.toggle_recording()
        else:
            self.mode.on_key(key)

    def toggle_recording(self) -> None:
        """GIF の録画を始める。録画中なら止めて、output/gif に保存する。"""
        if self.frames is None:
            self.frames = []
            print("録画を始めます。もう一度 9 キーを押すと止めて保存します。")
            return
        frames, self.frames = self.frames, None
        if not frames:
            return
        folder = OUTPUT / "gif"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.name}_{datetime.now():%Y%m%d_%H%M%S}.gif"
        iio.imwrite(path, np.array(frames), duration=1000 / GIF_FPS, loop=0)
        print(f"録画を保存しました（{len(frames) / GIF_FPS:.1f} 秒）: {path}")

    def record(self, viewer) -> None:
        """録画中なら、ビューアと同じ視点で 1 コマ撮る。"""
        if self.recorder is None:
            self.recorder = mujoco.Renderer(self.m, *GIF_SIZE)
        with viewer.lock():
            self.recorder.update_scene(self.d, viewer.cam, viewer.opt)
        self.frames.append(self.recorder.render())
        if len(self.frames) >= GIF_MAX:
            print("録画が長くなったので止めます。")
            self.toggle_recording()

    def show_image(self, viewer) -> None:
        """モードが出す画像（第6章のカメラの映像など）を、画面の右下に重ねる。"""
        image = self.mode.image(self.m, self.d)
        rect = viewer.viewport  # 3D の画面が表示されている範囲
        if image is None or rect is None:
            return
        h, w = image.shape[:2]
        place = mujoco.MjrRect(rect.left + rect.width - w, rect.bottom, w, h)
        viewer.set_images((place, image))

    # ---- 実行 ----
    def step_frame(self, seconds: float = 1.0 / FPS) -> None:
        """物理を seconds 秒だけ進める（ふつうは画面1コマ分）。

        1コマ = 1/60 秒は、刻み 0.002 秒のちょうど倍数にならない。
        そこで「この時刻まで進める」という目標を増やしていき、
        シミュレーション時刻が目標に届くまで mj_step を繰り返す。
        """
        self.frame_target += seconds
        while self.d.time < self.frame_target - 1e-9:
            self.mode.control(self.m, self.d)
            mujoco.mj_step(self.m, self.d)

    def overlay(self) -> tuple[str, str]:
        """画面左上の表示（1行目: 状態、2行目: キー操作）。"""
        state = "PAUSED" if self.paused else f"t = {self.d.time:6.2f} s"
        status = self.mode.status(self.m, self.d)
        help_ = "Space: pause  Backspace: reset  Enter: push  9: record GIF"
        if self.mode.help:
            help_ += "\n" + self.mode.help
        return (state + ("\n" + status if status else ""), help_)

    def run(self, max_seconds: float | None = None) -> None:
        """ビューアを開いて動かす。ウィンドウを閉じるか max_seconds 秒たつと終わる。"""
        start = last = time.perf_counter()
        next_frame = next_shot = start
        with mujoco.viewer.launch_passive(self.m, self.d, key_callback=self.on_key) as viewer:
            if self.mode.track:
                # 歩き回るロボットを追いかけるカメラにする（マウスで視点も回せる）
                with viewer.lock():
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                    viewer.cam.trackbodyid = self.m.body(self.mode.track).id
                    viewer.cam.distance = 1.6
            while viewer.is_running():
                now = time.perf_counter()
                if max_seconds is not None and now - start > max_seconds:
                    break
                # 前のコマから実際にたった時間だけ物理を進める（画面の更新が遅れても実時間に合う）。
                # 0.1 秒を上限にして、ウィンドウを動かしたときなどに一気に進みすぎないようにする。
                elapsed, last = min(now - last, 0.1), now
                reset_again = False
                while not self.keys.empty():
                    key = self.keys.get()
                    self.handle_key(key)
                    reset_again |= key == keys.BACKSPACE
                if not self.paused:
                    self.step_frame(elapsed)
                left, right = self.overlay()
                if self.frames is not None:
                    left += "\nREC"  # 録画中の印
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
                self.show_image(viewer)
                viewer.sync()
                if self.frames is not None and now >= next_shot:
                    self.record(viewer)
                    next_shot = now + 1.0 / GIF_FPS
                if reset_again:
                    # ビューア自身も Backspace でリセットする（sync の中で全関節を 0 にする）。
                    # そのあとでもう一度リセットして、キーフレームの姿勢とモードの状態に戻す。
                    self.reset()
                # 実時間に合わせる：次のコマの予定時刻まで待つ。
                # 「1/60 秒ずつ待つ」と待ち時間の誤差が積み重なるので、予定時刻で管理する。
                next_frame += 1.0 / FPS
                delay = next_frame - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_frame = time.perf_counter()  # 計算が間に合わないときは追いかけない
            if self.frames is not None:  # 録画中に閉じたら、そこまでを保存する
                self.toggle_recording()
            # 画像を作る道具は、ビューアが閉じる前に片づける
            self.mode.close()
            if self.recorder is not None:
                self.recorder.close()


def choose_scene(args: list[str]) -> Scene | None:
    if args:
        for s in SCENES:
            if s.name == args[0]:
                return s
        print(f"シーン '{args[0]}' はありません。")
    print("ロボット実験場 ―― シーンを選んでください")
    for i, s in enumerate(SCENES, 1):
        mark = "" if s.available() else "  ※モデル未取得（python -m jikkenjo fetch）"
        print(f"  {i}. {s.title}{mark}")
    answer = input("番号> ").strip()
    if not answer.isdigit() or not 1 <= int(answer) <= len(SCENES):
        print("番号が正しくありません。")
        return None
    return SCENES[int(answer) - 1]


def main(args: list[str] | None = None) -> int:
    scene = choose_scene(sys.argv[1:] if args is None else args)
    if scene is None:
        return 1
    if not scene.available():
        print(f"{scene.path} がありません。先に uv run python -m jikkenjo fetch を実行してください。")
        return 1
    mode = scene.mode()
    print(f"「{scene.title}」を開きます。")
    print("Space: 一時停止  Backspace: リセット  Enter: 押す  9: 録画  （ウィンドウを閉じると終了）")
    if mode.help:
        print(f"{mode.name}: {mode.help}")
    Lab(load_model(scene.path, scene.robot), mode, name=scene.name).run()
    return 0
