"""python -m jikkenjo の入口。

    uv run python -m jikkenjo            実験場を起動する（シーンを選ぶメニュー）
    uv run python -m jikkenjo go2        シーンを直接指定して起動する
    uv run python -m jikkenjo doctor     環境をチェックする
    uv run python -m jikkenjo fetch      ロボットモデルをダウンロードする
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
        return fetch(force="--force" in args)
    from .app import main as lab
    return lab(args)


if __name__ == "__main__":
    sys.exit(main())
