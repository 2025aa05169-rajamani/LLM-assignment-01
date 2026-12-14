"""Split a notebook into per-member section files (percent format) and rebuild it.

  python tools/nbsections.py split llm-assignment01.ipynb     # notebook -> sections/*.py
  python tools/nbsections.py build llm-assignment01.ipynb     # sections/*.py -> notebook

Section file format (one file per owner):
  # %% id=<cell-id> [markdown]     <- markdown cell, each line prefixed with '# '
  # %% id=<cell-id>                <- code cell
`id=` is optional for new cells (generated on build).
"""
import json
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECTIONS = ROOT / "sections"

# Ordered (regex on first markdown line) -> section file. First match switches the current section.
RULES = [
    (r"^#+\s*Part A\s*[—-]\s*Step 1|^#+\s*A1\)", "s01_data_cleaning.py"),
    (r"^#+\s*Part A\s*[—-]\s*Step [23]\b|^#+\s*A[23]\)", "s02_tokenize_model.py"),
    (r"^#+\s*Part A\s*[—-]\s*Step [45]|^#+\s*A[45]\)", "s03_cpt_eval.py"),
    (r"^#+\s*Part B|^#+\s*B[123]\)|^#\s*Part C|^#+\s*C[123]\)", "s04_qlora_inference.py"),
    (r"^#+\s*Recommended Metrics|^#+\s*Team Assignment|^#+\s*Final (Checklist|Recommendation|deployment)|^#+\s*Deliverables"
     r"|^#+\s*Consolidated Results|^#+\s*Brief analysis",
     "s05_wrapup.py"),
]
FIRST = "s00_setup.py"
ORDER = ["s00_setup.py", "s01_data_cleaning.py", "s02_tokenize_model.py", "s03_cpt_eval.py",
         "s04_qlora_inference.py", "s05_wrapup.py"]
MARK = re.compile(r"^# %%(?: id=(\S+))?(?: \[(markdown)\])?\s*$")


def _src(cell):
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def split(nb_path, force=False):
    existing = [n for n in ORDER if (SECTIONS / n).exists()]
    if existing and not force:
        sys.exit(f"Refusing to overwrite existing section files {existing}: members' work would be lost.\n"
                 f"split is a ONE-TIME bootstrap. Use 'build' to assemble. Re-run with --force only if you are sure.")
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    files = {name: [] for name in ORDER}
    cur = FIRST
    for c in nb["cells"]:
        src = _src(c)
        if c["cell_type"] == "markdown":
            first = src.strip().splitlines()[0] if src.strip() else ""
            for rx, name in RULES:
                if re.search(rx, first):
                    cur = name
                    break
        head = "# %%" + (f" id={c['id']}" if c.get("id") else "")
        if c["cell_type"] == "markdown":
            body = "\n".join(("# " + l) if l else "#" for l in src.split("\n"))
            files[cur].append(f"{head} [markdown]\n{body}\n")
        else:
            files[cur].append(f"{head}\n{src}\n")
    SECTIONS.mkdir(exist_ok=True)
    for name, cells in files.items():
        (SECTIONS / name).write_text("\n".join(cells), encoding="utf-8")
        print(f"{name}: {len(cells)} cells")


def parse_section(text):
    cells, cur = [], None
    for line in text.split("\n"):
        m = MARK.match(line)
        if m:
            cur = {"id": m.group(1) or uuid.uuid4().hex[:8], "md": bool(m.group(2)), "lines": []}
            cells.append(cur)
        elif cur is not None:
            cur["lines"].append(line)
    out = []
    for c in cells:
        lines = c["lines"]
        while lines and lines[-1] == "":
            lines.pop()
        if c["md"]:
            lines = [l[2:] if l.startswith("# ") else ("" if l == "#" else l) for l in lines]
        src = "\n".join(lines)
        cell = {"cell_type": "markdown" if c["md"] else "code", "id": c["id"],
                "metadata": {"language": "markdown" if c["md"] else "python"},
                "source": src.splitlines(keepends=True)}
        if not c["md"]:
            cell.update({"execution_count": None, "outputs": []})
        out.append(cell)
    return out


def build(nb_path):
    cells = []
    for name in ORDER:
        p = SECTIONS / name
        if p.exists():
            cells += parse_section(p.read_text(encoding="utf-8"))
    ids = [c["id"] for c in cells]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        sys.exit(f"Duplicate cell ids across sections: {dup}")
    nb = {"cells": cells, "metadata": {"language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    Path(nb_path).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built {nb_path} with {len(cells)} cells")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--force"]
    if len(args) != 2 or args[0] not in ("split", "build"):
        sys.exit(__doc__)
    if args[0] == "split":
        split(args[1], force="--force" in sys.argv)
    else:
        build(args[1])
