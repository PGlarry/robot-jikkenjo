"""環境チェック：本書のコードを動かす準備ができているかを確かめる。

使い方:  uv run python -m jikkenjo doctor
"""

import codecs
import importlib
import locale
import os
import platform
import sys
import time

from .paths import MENAGERIE, robot_dir

OK, NG, WARN = "[ OK ]", "[ NG ]", "[注意]"


def _check_import(name: str, required: bool) -> bool:
    try:
        mod = importlib.import_module(name)
    except ImportError:
        mark = NG if required else WARN
        hint = "uv sync を実行してください" if required else "第5章で uv sync --extra rl を実行します"
        print(f"{mark} {name}: 見つかりません（{hint}）")
        return not required
    print(f"{OK} {name} {getattr(mod, '__version__', '')}")
    return True


def _check_encoding() -> bool:
    enc = locale.getpreferredencoding(False)
    if sys.flags.utf8_mode or codecs.lookup(enc).name == "utf-8":  # cp65001 も UTF-8
        print(f"{OK} 文字コード: UTF-8")
        return True
    print(f"{WARN} 文字コード: {enc}（ファイル読み書きで文字化けすることがあります。"
          "環境変数 PYTHONUTF8=1 の設定をおすすめします）")
    return True


def _check_models() -> bool:
    import mujoco

    good = True
    for name, xml in (("franka_emika_panda", "panda.xml"), ("unitree_go2", "go2.xml")):
        path = robot_dir(name) / xml
        if not path.exists():
            print(f"{NG} モデル {name}: 見つかりません（uv run python -m jikkenjo fetch を実行してください）")
            good = False
            continue
        try:
            m = mujoco.MjModel.from_xml_path(str(path))
        except Exception as e:  # 壊れたファイルなど
            print(f"{NG} モデル {name}: 読み込めません: {e}")
            good = False
            continue
        print(f"{OK} モデル {name}: 関節 {m.njnt} 個、アクチュエータ {m.nu} 個")
    return good


def _check_speed() -> None:
    import mujoco

    path = robot_dir("unitree_go2") / "scene.xml"
    if not path.exists():
        return
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    n, t0 = 5000, time.perf_counter()
    for _ in range(n):
        mujoco.mj_step(m, d)
    elapsed = time.perf_counter() - t0
    ratio = n * m.opt.timestep / elapsed
    print(f"{OK} 計算速度: Go2 を実時間の約 {ratio:.0f} 倍で計算できます")


def main() -> int:
    print(f"Python {platform.python_version()}  /  {platform.system()} {platform.release()}"
          f"  /  CPU {os.cpu_count()} スレッド")
    good = _check_import("mujoco", True)
    good &= _check_import("numpy", True)
    good &= _check_import("matplotlib", True)
    good &= _check_import("imageio", True)
    for name in ("gymnasium", "stable_baselines3", "torch"):
        _check_import(name, False)
    _check_encoding()
    if good:
        good &= _check_models()
        if good:
            _check_speed()
    print()
    print("準備ができています。" if good else "[ NG ] の項目を直してから、もう一度実行してください。")
    print(f"（モデルの場所: {MENAGERIE}）")
    return 0 if good else 1
