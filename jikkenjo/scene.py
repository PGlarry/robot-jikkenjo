"""シーン（MJCF ファイル）を読み込んで、MuJoCo のモデルを作る。"""

from pathlib import Path

import mujoco

from .paths import SCENES, robot_dir


def _folder_as_assets(folder: Path) -> dict[str, bytes]:
    """フォルダ内のファイルを {相対パス: 中身} の辞書にする。

    MuJoCo は、XML の中で参照されたファイル（include やメッシュ）を
    まずこの辞書から探す。これで本書のシーンとロボットのファイルが
    別のフォルダにあっても組み合わせられる。
    """
    if not folder.exists():
        raise FileNotFoundError(
            f"{folder} がありません。uv run python -m jikkenjo fetch を実行してください。"
        )
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file()
    }


def load_model(scene: str | Path, robot: str | None = None) -> mujoco.MjModel:
    """シーンを読み込む。

    scene: jikkenjo/scenes/ の中のファイル名、またはファイルのパス
    robot: シーンが <include file="panda.xml"/> のように Menagerie の
           ロボットを取り込むときは、そのフォルダ名（例 "franka_emika_panda"）
    """
    path = Path(scene)
    if not path.is_absolute() and not path.exists():
        path = SCENES / path
    if robot is None:
        return mujoco.MjModel.from_xml_path(str(path))
    xml = path.read_text(encoding="utf-8")
    return mujoco.MjModel.from_xml_string(xml, _folder_as_assets(robot_dir(robot)))
