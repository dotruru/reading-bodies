"""Download the open data and released weights into data/ (never committed).

Sources (all CC-BY-4.0, Zenodo):
  weights     https://zenodo.org/records/4892365   (Lima et al. 2021, model.zip)
  SaMi-Trop   https://zenodo.org/records/4905618   (1,631 patients, 12-lead ECG, age, death)
  CODE-15%    https://zenodo.org/records/4916206   (exams.csv with the authors' predicted age;
                                                    exams_part17.zip to check our inference)
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).parent / "data"
FILES = [
    ("model.zip", "https://zenodo.org/api/records/4892365/files/model.zip/content", "00aad2c0341942837019086cf5d94cd5"),
    ("samitrop/exams.zip", "https://zenodo.org/api/records/4905618/files/exams.zip/content", "a7b65f115b0222ad2ecbc6a422496fdd"),
    ("samitrop/exams.csv", "https://zenodo.org/api/records/4905618/files/exams.csv/content", "6c9007a0427f7c3d9e1b6fb091231a67"),
    ("code15/exams.csv", "https://zenodo.org/api/records/4916206/files/exams.csv/content", "0107516d3f63864498fb77d15799cc95"),
    ("code15/exams_part17.zip", "https://zenodo.org/api/records/4916206/files/exams_part17.zip/content", "6e9ac2e36197c4d301df91d7dc6877c0"),
]


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    total = 0
    for rel, url, digest in FILES:
        dest = DATA / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and md5(dest) == digest:
            print(f"have {rel}")
            continue
        print(f"get  {rel}")
        urllib.request.urlretrieve(url, dest)
        if md5(dest) != digest:
            sys.exit(f"checksum mismatch for {rel}")
        total += dest.stat().st_size
    for rel in ("model.zip", "samitrop/exams.zip", "code15/exams_part17.zip"):
        z = DATA / rel
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z.parent / z.stem if rel == "model.zip" else z.parent)
    print(f"downloaded {total / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
