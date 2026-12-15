"""Download the 4K Poly Haven ground and wood textures listed in assets/textures.json.

Files are stored as <texture_dir>/<texture id>/<file name> (about 40 GB in total).
"""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://dl.polyhaven.org/file/ph-assets/Textures/{ext}/4k/{id}/{name}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "assets" / "textures.json")
    parser.add_argument("--texture_dir", type=Path, default=ROOT / "assets" / "textures")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    files = {}
    for entries in json.loads(args.manifest.read_text()).values():
        for entry in entries:
            for key in ("diffuse", "normal", "roughness"):
                if entry[key]:
                    files[args.texture_dir / entry["id"] / entry[key]] = URL.format(
                        ext=entry[key].rsplit(".", 1)[1], id=entry["id"], name=entry[key])
    todo = [(path, url) for path, url in files.items() if not path.exists()]
    print(f"{len(files) - len(todo)} of {len(files)} files present, downloading {len(todo)}")

    def fetch(item):
        path, url = item
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
        print(path.relative_to(args.texture_dir), flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(fetch, todo))


if __name__ == "__main__":
    main()
