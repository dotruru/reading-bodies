"""Check one paper folder against the repo's rules.

Usage: uv run tools/check_paper.py papers/NN-slug [more folders...]
Exit code 1 if any folder has problems.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

PLACEHOLDER = "_soon._"
SECTIONS = ["what they found", "what i reproduced", "their number vs mine",
            "gaps", "how to run", "questions", "aru's layer"]
PLACEHOLDER_ONLY = ["questions", "aru's layer"]
# "questions" may hold text once results.json records the date aru dissected the paper.
# "aru's layer" stays a placeholder until results.json records "layer" (the date aru wrote it).
UNLOCKED_BY = {"questions": "dissected", "aru's layer": "layer"}
FORBIDDEN_EXT = {".wav", ".mp3", ".flac", ".ckpt", ".pt", ".pth", ".safetensors",
                 ".hdf5", ".h5", ".edf", ".zip"}
FORBIDDEN_DIRS = {"data", "local"}


def _files(folder: Path) -> list[Path]:
    """Tracked files plus untracked files git would not ignore, relative to folder."""
    out = subprocess.run(
        ["git", "-C", str(folder), "ls-files", "--cached", "--others", "--exclude-standard", "--", "."],
        capture_output=True, text=True, check=True).stdout
    return [Path(line) for line in out.splitlines() if line]


def _results(folder: Path) -> dict:
    try:
        return json.loads((folder / "results.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _check_readme(folder: Path) -> list[str]:
    readme = folder / "README.md"
    if not readme.exists():
        return ["README.md missing"]
    text = readme.read_text()
    heads = re.findall(r"^## (.+?)\s*$", text, flags=re.M)
    problems = [f"README: section '## {s}' missing" for s in SECTIONS if s not in heads]
    if not problems and [h for h in heads if h in SECTIONS] != SECTIONS:
        problems.append("README: sections out of order")
    unlocked = {s for s, key in UNLOCKED_BY.items() if _results(folder).get(key)}
    for s in PLACEHOLDER_ONLY:
        if s in unlocked:
            continue
        m = re.search(rf"^## {re.escape(s)}\s*$(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
        if m and m.group(1).strip() != PLACEHOLDER:
            problems.append(f"README: '## {s}' must hold only {PLACEHOLDER} until aru writes it")
    return problems


def _check_results(folder: Path) -> list[str]:
    path = folder / "results.json"
    if not path.exists():
        return ["results.json missing"]
    try:
        r = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        return [f"results.json: invalid json ({e})"]
    problems = [f"results.json: key '{k}' missing" for k in
                ("slug", "title", "url", "lab", "signal", "target", "rows", "scoped", "variant", "device", "data")
                if k not in r]
    for i, row in enumerate(r.get("rows") or []):
        for k in ("name", "paper", "ours"):
            if k not in row:
                problems.append(f"results.json: rows[{i}] key '{k}' missing")
        for k in ("paper", "ours"):
            if k in row and not isinstance(row[k], (int, float)):
                problems.append(f"results.json: rows[{i}].{k} must be a number")
        if row.get("subset") and not r.get("scoped"):
            problems.append(f"results.json: rows[{i}] uses a subset but 'scoped' is false")
    if "rows" in r and not r["rows"]:
        problems.append("results.json: rows is empty")
    return problems


def check_paper(folder: Path) -> list[str]:
    folder = Path(folder)
    problems = []
    for f in _files(folder):
        if f.suffix.lower() in FORBIDDEN_EXT:
            problems.append(f"forbidden file type: {f}")
        if f.parts and f.parts[0] in FORBIDDEN_DIRS:
            problems.append(f"file under {f.parts[0]}/ must stay out of git: {f}")
    if not (folder / "layer").is_dir():
        problems.append("layer/ folder missing")
    return problems + _check_readme(folder) + _check_results(folder)


if __name__ == "__main__":
    bad = False
    for arg in sys.argv[1:]:
        found = check_paper(Path(arg))
        print(f"{arg}: {'ok' if not found else ''}")
        for p in found:
            print(f"  - {p}")
        bad |= bool(found)
    sys.exit(1 if bad else 0)
