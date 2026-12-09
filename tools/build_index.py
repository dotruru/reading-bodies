"""Build the root README's index table from papers/*/results.json.

Usage: uv run tools/build_index.py          # print the table
       uv run tools/build_index.py --write  # rewrite the block in README.md
"""
import json
import re
import sys
from pathlib import Path

START, END = "<!-- index:start -->", "<!-- index:end -->"
ASTART, AEND = "<!-- abstracts:start -->", "<!-- abstracts:end -->"


def _fmt(x) -> str:
    return f"{x:g}" if isinstance(x, (int, float)) else str(x)


def build_index(root: Path) -> str:
    rows = ["| paper | lab | signal | target | theirs | mine | in real life | status |",
            "|---|---|---|---|---|---|---|---|"]
    for res in sorted(Path(root).glob("papers/*/results.json")):
        folder = res.parent
        if (folder / "FAILED.md").exists():
            continue
        r = json.loads(res.read_text())
        head = r["rows"][0]
        status = "reproduced (scoped)" if r.get("scoped") else "reproduced"
        if r.get("dissected"):
            status += " · dissected"
        rows.append(f"| [{r['slug']}](papers/{folder.name}/) | {r['lab']} | {r['signal']} | "
                    f"{head['name']} | {_fmt(head['paper'])} | {_fmt(head['ours'])} | "
                    f"{r.get('outside_lab') or '—'} | {status} |")
    return "\n".join(rows) + "\n"


def build_abstracts(root: Path) -> str:
    """One heading and short abstract per paper, linking to the paper's own README."""
    parts = []
    for res in sorted(Path(root).glob("papers/*/results.json")):
        folder = res.parent
        if (folder / "FAILED.md").exists():
            continue
        r = json.loads(res.read_text())
        parts.append(f"### [{r['title']}](papers/{folder.name}/)\n\n{r.get('abstract', '').strip()}".rstrip())
    return "\n\n".join(parts) + "\n"


def write_index(root: Path) -> None:
    readme = Path(root) / "README.md"
    text = readme.read_text()
    text = re.sub(rf"{START}.*?{END}", lambda _: f"{START}\n{build_index(root)}{END}", text, flags=re.S)
    if ASTART in text:
        text = re.sub(rf"{ASTART}.*?{AEND}", lambda _: f"{ASTART}\n{build_abstracts(root)}{AEND}", text, flags=re.S)
    readme.write_text(text)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    if "--write" in sys.argv:
        write_index(root)
    else:
        print(build_index(root))
