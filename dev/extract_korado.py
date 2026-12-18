"""Extract Korado RADIK catalogue data from Korado's output calculator.

Input: Korado's Excel calculator "vypocet-tepelnych-vykonu-radik" (.xlsm, Czech
edition), which ships the EN 442 data of every RADIK product line. The workbook
itself is not part of this repository; this script reads its hidden sheets
"Qn" (nominal output per metre and exponent per type and height) and
"Sortiment" (which lengths exist) and writes src/fancoil/data/korado_radik.json.

Usage:  python -I dev/extract_korado.py path/to/workbook.xlsm
Needs openpyxl. Macros are not run (openpyxl does not execute VBA).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import openpyxl

OUT = Path(__file__).resolve().parents[1] / "src" / "fancoil" / "data" / "korado_radik.json"


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None


def read_ratings(ws):
    """Blocks of 4 rows (typ / výška / n / Qn) per pair of types, two types side by side."""
    lines: dict[str, dict] = {}
    names: dict[str, str] = {}
    rows = list(ws.iter_rows(min_row=1, max_row=ws.max_row, values_only=True))
    # product-line names sit in column E, a row above the first block
    last_name = None
    for r, row in enumerate(rows):
        e = row[4] if len(row) > 4 else None
        if isinstance(e, str) and e.strip() and r > 16:
            last_name = e.strip()
        b = row[1]
        if not (isinstance(b, str) and b.endswith("typ")) or r < 16:
            continue
        code = b[:-4]  # '50-001typ' -> '50-00'
        if last_name is None:
            continue
        names.setdefault(code, last_name)
        heights_row, n_row, q_row = rows[r + 1], rows[r + 2], rows[r + 3]
        for type_col, first in ((6, 3), (13, 10)):  # G / N hold the type; D..J / K..Q the data
            typ = row[type_col]
            if not isinstance(typ, (int, float)):
                continue
            for c in range(first, first + 7):
                h, n, q = _num(heights_row[c]), _num(n_row[c]), _num(q_row[c])
                if h and n and q:
                    t = lines.setdefault(code, {}).setdefault(str(int(typ)), {})
                    t[str(int(h))] = [int(q), round(float(n), 4)]
    return lines, names


def read_line_names(ws):
    """Product-line names from the Sortiment header (code in row 6, name in row 7)."""
    return {c6.value: c7.value for c6, c7 in zip(ws[6], ws[7]) if isinstance(c6.value, str) and isinstance(c7.value, str)}


def read_lengths(ws):
    header = [c.value for c in ws[6]]
    out: dict[str, dict] = {}
    for row in ws.iter_rows(min_row=8, max_row=ws.max_row, values_only=True):
        art = row[1]
        if not isinstance(art, str) or len(art) != 9:
            continue
        typ, h_cm, l_cm = art[:2], int(art[3:6]), int(art[6:9])
        for col, flag in enumerate(row):
            code = header[col] if col < len(header) else None
            if col < 2 or not isinstance(code, str) or flag != 1:
                continue
            d = out.setdefault(code, {}).setdefault(typ, {}).setdefault(str(h_cm * 10), [])
            d.append(l_cm * 10)
    return out


def main(path: str) -> None:
    wb = openpyxl.load_workbook(path, data_only=True)
    ratings, names = read_ratings(wb["Qn"])
    lengths = read_lengths(wb["Sortiment"])
    names.update(read_line_names(wb["Sortiment"]))
    const = wb["Logic"]["D113"].value
    data = {
        "source": "Korado a.s., RADIK heat output calculator (EN 442), Czech edition, sheets Qn and Sortiment",
        "rating": {"t_supply": 75.0, "t_return": 65.0, "t_air": 20.0, "dt_lm": const},
        "units": {"qn": "W per metre of radiator length at 75/65/20 degC", "height": "mm", "length": "mm"},
        "lines": {},
    }
    for code, types in ratings.items():
        if code not in names or len(code) != 5:
            continue  # an unnamed internal variant ("bez krytování")
        entry = {"name": names[code], "types": types}
        if code in lengths:
            entry["lengths"] = {
                t: {h: sorted(v) for h, v in hs.items() if h in types.get(t, {})}
                for t, hs in lengths[code].items()
                if t in types
            }
        data["lines"][code] = entry
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    n = sum(len(h) for e in data["lines"].values() for h in e["types"].values())
    print(f"{len(data['lines'])} product lines, {n} type/height ratings -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
