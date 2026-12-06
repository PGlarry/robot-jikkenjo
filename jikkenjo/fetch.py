"""MuJoCo Menagerie からロボットモデルをダウンロードする。

使い方:  uv run python -m jikkenjo fetch
        uv run python -m jikkenjo fetch g1   （人形ロボット G1。第4章のコラムで使う）

- 本書と同じ結果になるよう、Menagerie の特定のコミットに固定している。
- 標準ライブラリだけで動く（git は不要）。
- ダウンロードした各ファイルは Git のハッシュで検証する。
"""

import hashlib
import http.client
import json
import socket
import sys
import time
import urllib.request

from .paths import MENAGERIE

REPO = "google-deepmind/mujoco_menagerie"
COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"

# 本書で使うロボット: Menagerie のフォルダ名 → 説明
ROBOTS = {
    "franka_emika_panda": "Franka Emika Panda（7軸アーム、Apache-2.0）",
    "unitree_go2": "Unitree Go2（四足ロボット、BSD-3-Clause）",
}

# 名前を指定したときだけ取得するロボット: コマンドで使う名前 → (フォルダ名, 説明)
OPTIONAL = {
    "g1": ("unitree_g1", "Unitree G1（人形ロボット、BSD-3-Clause）"),
}

# 本書では使わないファイル（MJX 用の別バージョンと画像）
SKIP_WORDS = ("mjx",)
SKIP_SUFFIXES = (".png",)

# ネットワークの失敗（つながらない、応答が途中で切れた、など）
NETWORK_ERRORS = (OSError, http.client.HTTPException)


_original_getaddrinfo = socket.getaddrinfo


def _ipv4_first(*args, **kwargs):
    """IPv4 のアドレスを先に試すようにする。

    IPv6 がうまくつながらないネットワークでは、Python は IPv6 の接続が
    タイムアウトするまで待ってから IPv4 を試すため、1ファイルに1分以上かかる
    ことがある。IPv4 を先に並べれば、すぐにつながる。
    """
    infos = _original_getaddrinfo(*args, **kwargs)
    return sorted(infos, key=lambda info: info[0] != socket.AF_INET)


def _get(url: str, retries: int = 4) -> bytes:
    """URL の中身を取得する。ネットワークが不安定なときのために何度か再試行する。"""
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "jikkenjo-fetch"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except NETWORK_ERRORS as e:
            if attempt == retries:
                raise
            print(f"  再試行 {attempt}/{retries - 1}: {e}")
            time.sleep(2 * attempt)
    raise RuntimeError("unreachable")


def _git_blob_sha(data: bytes) -> str:
    """Git がファイルにつけるハッシュ値を計算する。"""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _wanted(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return not any(w in name for w in SKIP_WORDS) and not name.endswith(SKIP_SUFFIXES)


def list_files(robots) -> list[dict]:
    """固定コミットのファイル一覧から、必要なロボットのファイルだけを取り出す。"""
    url = f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"
    tree = json.loads(_get(url))
    files = []
    for item in tree["tree"]:
        top = item["path"].split("/", 1)[0]
        if item["type"] == "blob" and top in robots and _wanted(item["path"]):
            files.append(item)
    return files


def fetch(force: bool = False, names=()) -> int:
    """モデルを取得する。names を指定すると、OPTIONAL のロボットだけを取得する。"""
    unknown = [n for n in names if n not in OPTIONAL]
    if unknown:
        print(f"知らない名前です: {', '.join(unknown)}（指定できる名前: {', '.join(OPTIONAL)}）")
        return 1
    robots = dict(OPTIONAL[n] for n in names) if names else ROBOTS
    socket.getaddrinfo = _ipv4_first
    print(f"MuJoCo Menagerie（コミット {COMMIT[:7]}）からモデルを取得します")
    print(f"保存先: {MENAGERIE}")
    try:
        files = list_files(robots)
    except NETWORK_ERRORS as e:
        print(f"ファイル一覧を取得できませんでした: {e}")
        print("ネットワーク接続を確認して、もう一度実行してください。")
        return 1

    done = skipped = 0
    for i, item in enumerate(files, 1):
        dest = MENAGERIE / item["path"]
        if not force and dest.exists() and _git_blob_sha(dest.read_bytes()) == item["sha"]:
            skipped += 1
            continue
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{item['path']}"
        print(f"[{i}/{len(files)}] {item['path']}")
        try:
            data = _get(url)
        except NETWORK_ERRORS as e:
            print(f"取得できませんでした: {e}")
            print("もう一度実行すると、取得済みのファイルを飛ばして続きから取得します。")
            return 1
        if _git_blob_sha(data) != item["sha"]:
            print(f"  ハッシュが一致しません。もう一度実行してください: {item['path']}")
            return 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        done += 1

    (MENAGERIE / "COMMIT").write_text(COMMIT + "\n", encoding="utf-8")
    print(f"完了: 新規 {done} 件、取得済み {skipped} 件")
    for name, desc in robots.items():
        print(f"  {name}: {desc}")
    print("各モデルのライセンスは、それぞれのフォルダの LICENSE を参照してください。")
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(fetch(force="--force" in args, names=[a for a in args if not a.startswith("--")]))
