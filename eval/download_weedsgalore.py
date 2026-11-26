# Copyright (c) 2026 Navid Abdollahzadeh
#
# SPDX-License-Identifier: MIT
#
# This file is an addition to a derived work of OpenWeedLocator
# (https://github.com/geezacoleman/OpenWeedLocator), which is
# Copyright (c) 2020 Guy Coleman and licensed under the MIT License.
# The original LICENSE file in this repository is unchanged.

"""Download the official WeedsGalore annotated package (not the orthomosaics).

The dataset is CC BY 4.0. This script does not re-license it and does not
place images in git. Official pages:

  https://doidata.gfz.de/weedsgalore_e_celikkan_2024/
  https://github.com/GFZ/weedsgalore

The publisher's index lists ``weedsgalore-dataset.zip`` (about 0.4 GB) and
``weedsgalore-orthomosaic.zip`` (about 12 GB). This script downloads only
the annotated package. It does not invent an official checksum: none was
published on those pages as of 27 November 2026 (Asia/Tehran). After a
download it prints a locally computed SHA-256 for your own records.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

# Official annotated-package URL from the GFZ data index.
OFFICIAL_INDEX_URL = "https://doidata.gfz.de/weedsgalore_e_celikkan_2024/"
OFFICIAL_ZIP_URL = (
    "https://doidata.gfz.de/weedsgalore_e_celikkan_2024/weedsgalore-dataset.zip"
)
GITHUB_URL = "https://github.com/GFZ/weedsgalore"

# Locally computed digest of a download of the official zip on
# 27 November 2026 (Asia/Tehran). THIS IS NOT A PUBLISHER-PROVIDED
# CHECKSUM. A mismatch is a warning, not proof of a bad file: re-check
# the official page if it changes.
RECORDED_ZIP_SHA256 = (
    "5d8395c274d990cd8fbfa728445f65c398be2b5d777bd5145eb9ae5ca4d9b68c"
)
RECORDED_ZIP_SHA256_NOTE = (
    "Locally recorded SHA-256 of the official weedsgalore-dataset.zip "
    "downloaded from the GFZ index on 27 November 2026 (Asia/Tehran). "
    "Not a publisher-provided checksum."
)

CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_zip(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "OpenWeedLocator-eval-harness"})
    with urlopen(request) as response, dest.open("wb") as out:
        total = response.headers.get("Content-Length")
        total_n = int(total) if total and total.isdigit() else None
        done = 0
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total_n:
                pct = 100.0 * done / total_n
                print(f"\rDownloading {dest.name}: {done / 1e6:.1f} / {total_n / 1e6:.1f} MB ({pct:.0f}%)", end="", flush=True)
            else:
                print(f"\rDownloading {dest.name}: {done / 1e6:.1f} MB", end="", flush=True)
    print()


def extract_zip(zip_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        # Refuse paths that would escape output_dir
        for info in zf.infolist():
            name = Path(info.filename)
            if name.is_absolute() or ".." in name.parts:
                raise RuntimeError(f"Refusing unsafe zip path: {info.filename}")
        zf.extractall(output_dir)
    nested = output_dir / "weedsgalore-dataset"
    if (nested / "splits" / "test.txt").is_file():
        return nested
    if (output_dir / "splits" / "test.txt").is_file():
        return output_dir
    raise RuntimeError(
        f"Unzipped {zip_path} into {output_dir}, but the official "
        "splits/test.txt was not found. See "
        f"{OFFICIAL_INDEX_URL} and {GITHUB_URL}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download the official WeedsGalore annotated package (~0.4 GB, "
            "CC BY 4.0). Does not download the 12 GB orthomosaics."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory that will contain weedsgalore-dataset/ (default: data)",
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="Optional path to a zip already downloaded from the official page",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Only verify / extract an existing zip or directory",
    )
    args = parser.parse_args(argv)

    # Import layout checks without making this script depend on package name
    eval_dir = Path(__file__).resolve().parent
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    from datasets.weedsgalore import validate_data_root

    output_dir = args.output_dir
    extracted = output_dir / "weedsgalore-dataset"
    try:
        root = validate_data_root(extracted if extracted.is_dir() else output_dir)
        print(f"WeedsGalore annotated package already present at {root}")
        return 0
    except FileNotFoundError:
        pass

    zip_path = args.zip_path or (output_dir / "weedsgalore-dataset.zip")
    if not zip_path.is_file():
        if args.skip_download:
            print(
                f"No zip at {zip_path} and no extracted package was found.\n"
                f"Download weedsgalore-dataset.zip (not the orthomosaics) from:\n"
                f"  {OFFICIAL_INDEX_URL}\n"
                f"  {GITHUB_URL}",
                file=sys.stderr,
            )
            return 1
        print(f"Downloading official annotated package:\n  {OFFICIAL_ZIP_URL}")
        download_zip(OFFICIAL_ZIP_URL, zip_path)

    digest = sha256_file(zip_path)
    print(f"Locally computed SHA-256: {digest}")
    print(RECORDED_ZIP_SHA256_NOTE)
    if digest == RECORDED_ZIP_SHA256:
        print("This matches the locally recorded digest from 27 November 2026.")
    else:
        print(
            "WARNING: this does not match the locally recorded digest "
            f"{RECORDED_ZIP_SHA256}. That digest is not official. Re-check "
            f"{OFFICIAL_INDEX_URL} before trusting the files.",
            file=sys.stderr,
        )

    root = extract_zip(zip_path, output_dir)
    root = validate_data_root(root)
    print(f"Extracted and verified official layout at {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
