"""python -m jikkenjo の入口。

    uv run python -m jikkenjo            実験場を起動する（シーンを選ぶメニュー）
    uv run python -m jikkenjo go2        シーンを直接指定して起動する
    uv run python -m jikkenjo doctor     環境をチェックする
    uv run python -m jikkenjo fetch      ロボットモデルをダウンロードする
    uv run python -m jikkenjo fetch g1   人形ロボット G1 のモデルも取得する（第4章のコラム）
"""

import sys


def main() -> int:
    args = sys.argv[1:]
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if args and args[0] == "doctor":
        from .doctor import main as doctor
        return doctor()
    if args and args[0] == "fetch":
        from .fetch import fetch
        names = [a for a in args[1:] if not a.startswith("--")]
        return fetch(force="--force" in args, names=names)
    from .app import main as lab
    return lab(args)


if __name__ == "__main__":
    sys.exit(main())
