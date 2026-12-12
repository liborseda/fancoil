"""Assemble the static site: the page, the bridge module and the fancoil sources.

    python web/build_site.py [output_dir]      (default: _site)

The browser loads Pyodide from a CDN, then fetches py/manifest.json and writes
the listed Python files into its virtual file system before importing fancoil.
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
    for name in ("index.html", "style.css", "app.js"):
        shutil.copy2(WEB / name, out / name)
    py = out / "py"
    (py / "fancoil").mkdir(parents=True)
    files = []
    for src in sorted(PKG.glob("*.py")):
        shutil.copy2(src, py / "fancoil" / src.name)
        files.append(f"fancoil/{src.name}")
    shutil.copy2(WEB / "fancoil_web.py", py / "fancoil_web.py")
    files.append("fancoil_web.py")
    (py / "manifest.json").write_text(json.dumps({"files": files}, indent=1))
    (out / ".nojekyll").write_text("")
    print(f"site written to {out} ({len(files)} python files)")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_site")
