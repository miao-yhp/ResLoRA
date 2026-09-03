#!/usr/bin/env python3
"""Install the version-pinned ResLoRA changes into an installed PEFT package.

The release carries only the three PEFT LoRA files modified by ResLoRA.  This
script creates one backup per target file before copying the patch, allowing a
user to restore the prior PEFT installation by replacing the ``.reslora.bak``
files.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


PATCHED_FILES = ("config.py", "layer.py", "model.py")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the installed PEFT location without modifying it.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import peft

    package_root = Path(peft.__file__).resolve().parent
    target_root = package_root / "tuners" / "lora"
    patch_root = Path(__file__).resolve().parents[1] / "peft_patch" / "lora"
    missing = [name for name in PATCHED_FILES if not (target_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Expected PEFT LoRA files are missing: {missing}")
    print(f"PEFT package: {package_root}")
    print(f"PEFT version: {getattr(peft, '__version__', 'unknown')}")
    if args.check:
        return

    for name in PATCHED_FILES:
        destination = target_root / name
        backup = destination.with_suffix(destination.suffix + ".reslora.bak")
        if not backup.exists():
            shutil.copy2(destination, backup)
        shutil.copy2(patch_root / name, destination)
        print(f"Installed ResLoRA patch: {destination}")


if __name__ == "__main__":
    main()
