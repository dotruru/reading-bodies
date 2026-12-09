import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.build_index import build_index
from tools.check_paper import PLACEHOLDER, check_paper

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tools" / "template"


def good_results(slug="02-ecg-age", **over):
    r = {
        "slug": slug, "title": "A paper", "venue": "Nat. Commun.", "year": 2021,
        "url": "https://example.org", "lab": "wow", "signal": "ECG",
        "target": "Fig. 1",
        "rows": [{"name": "MAE", "metric": "mae_years", "paper": 10.04, "ours": 10.1, "subset": None}],
        "scoped": False, "variant": "full", "device": "cpu", "runtime_minutes": 1.0,
        "data": [{"name": "d", "url": "https://example.org", "licence": "CC-BY-4.0"}],
    }
    r.update(over)
    return r


@pytest.fixture
def paper(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    p = tmp_path / "papers" / "02-ecg-age"
    shutil.copytree(TEMPLATE, p)
    (p / "results.json").write_text(json.dumps(good_results()))
    return p


def test_template_passes(paper):
    assert check_paper(paper) == []


def test_missing_section_fails(paper):
    readme = paper / "README.md"
    readme.write_text(readme.read_text().replace("## gaps", "## nope"))
    assert any("gaps" in p for p in check_paper(paper))


@pytest.mark.parametrize("rel", ["x.wav", "model.ckpt", "data/a.edf", "local/out.png"])
def test_forbidden_files_fail(paper, rel):
    f = paper / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("x")
    assert any(rel.split("/")[-1] in p or rel.split("/")[0] in p for p in check_paper(paper))


@pytest.mark.parametrize("section", ["## questions", "## aru's layer"])
def test_layer_must_be_placeholder_only(paper, section):
    readme = paper / "README.md"
    text = readme.read_text().replace(f"{section}\n\n{PLACEHOLDER}", f"{section}\n\ni think this is cool")
    readme.write_text(text)
    assert any(section.strip("# ") in p for p in check_paper(paper))


def test_subset_requires_scoped(paper):
    r = good_results()
    r["rows"][0]["subset"] = "1 subject"
    (paper / "results.json").write_text(json.dumps(r))
    assert any("scoped" in p for p in check_paper(paper))


@pytest.mark.parametrize("breakage", ["no_rows", "no_paper", "no_ours", "str_ours"])
def test_results_schema(paper, breakage):
    r = good_results()
    if breakage == "no_rows":
        del r["rows"]
    elif breakage == "no_paper":
        del r["rows"][0]["paper"]
    elif breakage == "no_ours":
        del r["rows"][0]["ours"]
    else:
        r["rows"][0]["ours"] = "ten"
    (paper / "results.json").write_text(json.dumps(r))
    assert check_paper(paper) != []


def test_build_index_table(tmp_path):
    for slug, scoped in [("03-b", True), ("02-a", False)]:
        p = tmp_path / "papers" / slug
        p.mkdir(parents=True)
        (p / "results.json").write_text(json.dumps(good_results(slug=slug, scoped=scoped)))
    table = build_index(tmp_path)
    lines = table.strip().splitlines()
    assert lines[0] == "| paper | lab | signal | target | theirs | mine | in real life | status |"
    assert "02-a" in lines[2] and "03-b" in lines[3]
    assert lines[2].endswith("| reproduced |")
    assert lines[3].endswith("| reproduced (scoped) |")


def test_dissected_paper_may_fill_questions(paper):
    r = good_results(dissected="2026-12-09")
    (paper / "results.json").write_text(json.dumps(r))
    readme = paper / "README.md"
    readme.write_text(readme.read_text().replace(f"## questions\n\n{PLACEHOLDER}", "## questions\n\n### why?\n\nbecause."))
    assert check_paper(paper) == []


def test_layer_stays_placeholder_even_when_dissected(paper):
    r = good_results(dissected="2026-12-09")
    (paper / "results.json").write_text(json.dumps(r))
    readme = paper / "README.md"
    readme.write_text(readme.read_text().replace(f"## aru's layer\n\n{PLACEHOLDER}", "## aru's layer\n\nsomething"))
    assert any("aru's layer" in p for p in check_paper(paper))


def test_build_index_marks_dissected(tmp_path):
    p = tmp_path / "papers" / "01-a"
    p.mkdir(parents=True)
    (p / "results.json").write_text(json.dumps(good_results(slug="01-a", dissected="2026-12-09")))
    assert build_index(tmp_path).strip().splitlines()[2].endswith("| reproduced · dissected |")


def test_build_abstracts(tmp_path):
    from tools.build_index import build_abstracts
    for slug, abstract in [("02-b", None), ("01-a", "a short abstract.")]:
        p = tmp_path / "papers" / slug
        p.mkdir(parents=True)
        r = good_results(slug=slug, title=f"title {slug}")
        if abstract:
            r["abstract"] = abstract
        (p / "results.json").write_text(json.dumps(r))
    md = build_abstracts(tmp_path)
    assert md.index("01-a") < md.index("02-b")
    assert "### [title 01-a](papers/01-a/)" in md
    assert "a short abstract." in md
    assert "### [title 02-b](papers/02-b/)" in md


def test_build_index_outside_lab_column(tmp_path):
    p = tmp_path / "papers" / "01-a"
    p.mkdir(parents=True)
    r = good_results(slug="01-a")
    r["outside_lab"] = "no watch cleared for it"
    (p / "results.json").write_text(json.dumps(r))
    q = tmp_path / "papers" / "02-b"
    q.mkdir(parents=True)
    (q / "results.json").write_text(json.dumps(good_results(slug="02-b")))
    lines = build_index(tmp_path).strip().splitlines()
    assert "| no watch cleared for it | reproduced |" in lines[2]
    assert "| — | reproduced |" in lines[3]
