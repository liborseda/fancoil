"""Assemble the static site: the page, the bridge module and the fancoil sources.

    python web/build_site.py [output_dir]      (default: _site)

The browser loads Pyodide from a CDN, then fetches py/manifest.json and writes
the listed Python files into its virtual file system before importing fancoil.
Package data (the radiator catalogue) is left out: the page does not use it.
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
PKG = ROOT / "src" / "fancoil"


def build(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("index.html", "style.css", "app.js", "house.html", "house.css", "house.js", "house_worker.js"):
        shutil.copy2(WEB / name, out / name)
    data = WEB / "data"  # optional house description(s) for house.html, e.g. data/dum.json
    if data.is_dir():
        shutil.copytree(data, out / "data")
    py = out / "py"
    (py / "fancoil").mkdir(parents=True)
    files = []
    for src in sorted(PKG.rglob("*.py")):  # the package and its subpackages (core)
        rel = src.relative_to(PKG).as_posix()
        if "__pycache__" in rel:
            continue
        (py / "fancoil" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, py / "fancoil" / rel)
        files.append(f"fancoil/{rel}")
    for name in ("fancoil_web.py", "house_web.py"):
        shutil.copy2(WEB / name, py / name)
        files.append(name)
    (py / "manifest.json").write_text(json.dumps({"files": files}, indent=1))
    (out / ".nojekyll").write_text("")
    print(f"site written to {out} ({len(files)} python files)")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_site")
