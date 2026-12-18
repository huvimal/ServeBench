"""Download the newest llama.cpp build for CPU on Linux x64 into bin/ and print the server's path."""
from __future__ import annotations

import json
import os
import re
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}"} if os.environ.get("GH_TOKEN") and "api.github.com" in url else {})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def choose(releases: list[dict]) -> tuple[str, str, str]:
    """Not every release has finished uploading its files, so take the newest one that has a plain CPU build."""
    for release in releases:
        for asset in release["assets"]:
            if re.fullmatch(r"llama-[\w.]+-bin-ubuntu(?:-[\d.]+)?(?:-cpu)?-x64\.(?:zip|tar\.gz)", asset["name"]):
                return release["tag_name"], asset["name"], asset["browser_download_url"]
    raise SystemExit("No CPU build found. Newest files: " + ", ".join(a["name"] for r in releases[:2] for a in r["assets"]))


def main():
    tag, name, url = choose(json.loads(get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20")))
    print(f"llama.cpp {tag} ({name})", file=sys.stderr)
    folder = Path("bin")
    folder.mkdir(exist_ok=True)
    archive = folder / name
    archive.write_bytes(get(url))
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as file:
            file.extractall(folder)
    else:
        with tarfile.open(archive) as file:
            file.extractall(folder, filter="data")
    server = next(p for p in folder.rglob("llama-server") if p.is_file())
    server.chmod(0o755)
    print(server.resolve())


if __name__ == "__main__":
    main()
