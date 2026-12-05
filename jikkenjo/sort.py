"""第6章：カメラで見て、ブロックを色ごとにトレイへ仕分ける手順。

  sort_blocks()    見る → 選ぶ → つかんで置く を、ブロックがなくなるまで繰り返す
  scatter_blocks() ブロックを作業エリアにばらまく
"""

import math

import mujoco
import numpy as np

from .arm import N_ARM, OPEN, Sequencer, pick_and_place

COLORS = ("red", "green", "yellow")
BLOCKS = [f"{color}{i}" for color in COLORS for i in (1, 2)]  # シーンのブロックの名前
WORK_LO = np.array([0.30, -0.25])  # 作業エリア（ブロックを置く範囲）の x, y の下限 [m]
WORK_HI = np.array([0.70, 0.20])  # 上限
SLOT = 0.025  # トレイの中心から、ブロックを置く位置までの y 方向の距離 [m]
SAME_PLACE = 0.01  # 前回つかもうとした位置からこの距離 [m] 以内なら、同じブロックとみなす


def home_pose(m):
    """初期姿勢（Panda のキーフレーム home の関節角度）。"""
    return m.key("home").qpos[:N_ARM].copy()


def look_pose(m):
    """写真を撮るときの姿勢。初期姿勢から根元の関節を -90 度回し、腕を横へよける。"""
    q = home_pose(m)
    q[0] = -math.pi / 2
    return q


def move_joints(d, q_goal, seconds):
    """関節角度を q_goal へなめらかに変える。

    1 ステップごとに (関節角度, グリッパーの指令) を返すジェネレーター。
    """
    q_from, t0 = d.qpos[:N_ARM].copy(), d.time
    while d.time - t0 < seconds:
        s = (d.time - t0) / seconds  # 進み具合（0〜1）
        s = 3 * s**2 - 2 * s**3  # はじめと終わりをゆっくりにする（第3章と同じ）
        yield q_from + (q_goal - q_from) * s, OPEN


def in_work_area(block):
    """ブロックが作業エリアの中にあるか（トレイの中のブロックは False）。"""
    p = np.array([block.x, block.y])
    return bool(np.all(WORK_LO <= p) and np.all(p <= WORK_HI))


def free_slot(m, color, blocks):
    """color のトレイの 2 つの置き場所のうち、すでにあるブロックから遠いほうを返す。"""
    x, y, _ = m.site(f"tray_{color}").pos
    slots = [(x, y - SLOT), (x, y + SLOT)]
    there = [(b.x, b.y) for b in blocks if b.color == color and not in_work_area(b)]
    return max(slots, key=lambda s: min((math.dist(s, p) for p in there), default=1.0))


def sort_blocks(m, d, camera, seen=None, say=print):
    """作業エリアのブロックがなくなるまで、見る → 選ぶ → つかんで置く を繰り返す。

    1 ステップごとに (関節角度 7 個, グリッパーの指令) を返すジェネレーター。
    seen を渡すと、写真を撮るたびに seen(写真, 見つけたブロック) を呼ぶ。
    say は、途中経過を知らせる関数（ふつうは print）。
    """
    home, look = home_pose(m), look_pose(m)
    last, skip = None, []  # 前回つかもうとした位置、あきらめた位置
    while True:
        yield from move_joints(d, look, 1.5)  # 腕をカメラの視野の外へよける
        yield from move_joints(d, look, 0.3)  # 揺れが収まるまで待つ
        image = camera.take(d)
        blocks = camera.find_blocks(d, image)
        if seen is not None:
            seen(image, blocks)
        # 作業エリアの中にあり、あきらめていないブロックだけを候補にする
        todo = [b for b in blocks if in_work_area(b)
                and all(math.dist((b.x, b.y), p) > SAME_PLACE for p in skip)]
        if not todo:
            say("作業エリアに、仕分けるブロックはありません。")
            return
        # ロボットの根元（原点）に近いものから運ぶ
        block = min(todo, key=lambda b: math.hypot(b.x, b.y))
        if last is not None and math.dist((block.x, block.y), last) < SAME_PLACE:
            say(f"{block.color} のブロックをつかめませんでした。"
                "このブロックはあきらめます。")
            skip.append(last)
            last = None
            continue
        last = (block.x, block.y)
        goal = free_slot(m, block.color, blocks)
        say(f"{block.color} のブロック（x = {block.x:.3f}, y = {block.y:.3f} m、"
            f"向き {math.degrees(block.yaw):+.0f} 度）を、{block.color} のトレイへ")
        yield from move_joints(d, home, 1.0)  # 初期姿勢に戻ってから、つかみに行く
        steps = pick_and_place((block.x, block.y), block.yaw, goal)  # 第3章の手順
        seq = Sequencer(m, steps, home, d.time)
        while not seq.done:
            yield seq.command(d.time)


def scatter_blocks(m, d, rng):
    """ブロックを、作業エリアの中のランダムな位置と向きに置き直す（9 cm 以上離す）。"""
    placed = []
    for name in BLOCKS:
        while True:
            p = rng.uniform(WORK_LO + 0.05, WORK_HI - 0.05)
            if all(np.linalg.norm(p - q) > 0.09 for q in placed):
                break
        placed.append(p)
        yaw = rng.uniform(-math.pi, math.pi)
        a, v = m.joint(name).qposadr[0], m.joint(name).dofadr[0]
        d.qpos[a:a + 3] = (*p, 0.02)
        d.qpos[a + 3:a + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        d.qvel[v:v + 6] = 0
    mujoco.mj_forward(m, d)
