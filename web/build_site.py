"""Assemble the static sites.

    python web/build_site.py [output_dir]                       (default: _site)
    python web/build_site.py --house output_dir [house.json]
    python web/build_site.py --single output.html house.json

The first is the public fan-coil page: the page, the bridge module and the
fancoil sources. The browser loads Pyodide from a CDN, then fetches
py/manifest.json and writes the listed Python files into its virtual file
system before importing fancoil. Package data (the radiator catalogue) is left
out: the page does not use it.

The second is the house page (house.html as index.html) with its model in
JavaScript (house_engine.js, a port of fancoil.building that
tests/test_house_engine.py checks against the Python), and optionally the house
description as data/dum.json. It loads nothing from other sites, so it also
runs where a page may only fetch its own files. It is not part of the public
site: a house is private, so host it where only its owner can open it.

The third is the same house page as one HTML file, which opens from a disk with
no server and no network: a backup, or something to send to a friend.
"""

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
PKG = ROOT / "src" / "fancoil"
PUBLIC_URL = "https://liborseda.github.io/fancoil/"


def _sources() -> dict:
    """Python sources the pages need: {path in the virtual file system: text}."""
    files = {}
    for src in sorted(PKG.rglob("*.py")):  # the package and its subpackages (core)
        rel = src.relative_to(PKG).as_posix()
        if "__pycache__" in rel:
            continue
        files[f"fancoil/{rel}"] = src.read_text()
    files["fancoil_web.py"] = (WEB / "fancoil_web.py").read_text()
    return files


MARK = ".fancoil-build"  # marks a folder this script wrote, so it never deletes anything else


def _fresh(out: Path) -> None:
    if out.exists():
        if any(out.iterdir()) and not (out / MARK).exists():
            sys.exit(f"{out} is not empty and was not written by this script: not deleting it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / MARK).write_text("")


def build(out: Path) -> None:
    _fresh(out)
    for name in ("index.html", "style.css", "app.js"):
        shutil.copy2(WEB / name, out / name)
    py = out / "py"
    files = _sources()
    for rel, text in files.items():
        (py / rel).parent.mkdir(parents=True, exist_ok=True)
        (py / rel).write_text(text)
    (py / "manifest.json").write_text(json.dumps({"files": list(files)}, indent=1))
    (out / ".nojekyll").write_text("")
    print(f"site written to {out} ({len(files)} python files)")


def build_house(out: Path, spec: Path | None = None) -> None:
    data = spec.read_bytes() if spec else None  # before _fresh: the file may lie in the old output
    _fresh(out)
    html = (WEB / "house.html").read_text().replace('href="index.html"', f'href="{PUBLIC_URL}"')
    (out / "index.html").write_text(html)
    for name in ("style.css", "house.css", "house.js", "house_worker.js", "house_engine.js"):
        shutil.copy2(WEB / name, out / name)
    if data is not None:
        (out / "data").mkdir()
        (out / "data" / "dum.json").write_bytes(data)
    print(f"house page written to {out}{' with ' + str(spec) if spec else ''}")


def build_single(out: Path, spec: Path) -> None:
    """Everything inline. A page opened from a disk may not load modules or fetch files,
    so the worker is started from a blob and the house is a string in the script."""

    def swap(text: str, old: str, new: str) -> str:
        if text.count(old) != 1:
            sys.exit(f"build_single: expected exactly once in the sources: {old}")
        return text.replace(old, new)

    def js(text: str) -> str:  # a JavaScript string that is safe inside <script>
        return json.dumps(text, ensure_ascii=False).replace("<", "\\u003c")

    read = lambda name: (WEB / name).read_text()
    engine = re.sub(r"^export (?=function )", "", read("house_engine.js"), flags=re.M)
    engine = swap(engine, "export { Building };", "")
    worker = engine + swap(read("house_worker.js"), 'import * as engine from "./house_engine.js";',
                           "const engine = { load, circuits, design, run };")
    page = swap(read("house.js"), 'new Worker(new URL("house_worker.js", import.meta.url), { type: "module" })',
                f'new Worker(URL.createObjectURL(new Blob([{js(worker)}], {{ type: "text/javascript" }})))')
    page = swap(page, 'await fetch("data/dum.json")', f"new Response({js(json.dumps(json.loads(spec.read_text()), ensure_ascii=False))})")
    if "</script" in page.lower():
        sys.exit("build_single: house.js must not contain a closing script tag")
    html = swap(read("house.html").replace('href="index.html"', f'href="{PUBLIC_URL}"'),
                '<script type="module" src="house.js"></script>', f'<script type="module">\n{page}</script>')
    for name in ("style.css", "house.css"):
        html = swap(html, f'<link rel="stylesheet" href="{name}">', f"<style>\n{read(name)}</style>")
    out.write_text(html)
    print(f"house page written to {out} as one file ({out.stat().st_size // 1024} kB)")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--single":
        build_single(Path(args[1]), Path(args[2]))
        sys.exit()
    if args and args[0] == "--house":
        build_house(Path(args[1]), Path(args[2]) if len(args) > 2 else None)
    else:
        build(Path(args[0]) if args else ROOT / "_site")
