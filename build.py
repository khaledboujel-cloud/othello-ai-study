"""Compile the C engine into a shared library (lib/othello.dll or .so).

Usage:
    python build.py            # auto-detect compiler
    python build.py --check    # rebuild only if sources are newer

The library is loaded by othello/engine.py through ctypes; no Python package
needs to be installed apart from numpy.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src" / "engine.c"
LIB_DIR = ROOT / "lib"


def find_compiler() -> str | None:
    env = os.environ.get("CC")
    candidates = [env] if env else []
    candidates += ["gcc", "cc", "clang", "gcc-13", "gcc-12", "gcc-11"]
    for c in candidates:
        if not c:
            continue
        if shutil.which(c):
            return c
    return None


def lib_name() -> str:
    if sys.platform.startswith("win"):
        return "othello.dll"
    if sys.platform == "darwin":
        return "libothello.dylib"
    return "libothello.so"


def build(force: bool = True, verbose: bool = False) -> Path:
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    target = LIB_DIR / lib_name()
    if not force and target.exists() and target.stat().st_mtime > SRC.stat().st_mtime:
        return target

    cc = find_compiler()
    if cc is None:
        raise SystemExit(
            "No C compiler found (tried gcc/cc/clang).\n"
            "Install one, or run scripts with --no-c to use the pure-Python fallback."
        )

    cmd = [cc, "-O3", "-march=native", "-funroll-loops", "-fno-math-errno", "-shared"]
    if not sys.platform.startswith("win"):
        cmd.append("-fPIC")
    cmd += ["-o", str(target), str(SRC), "-lm"]
    if sys.platform.startswith("win"):
        cmd += ["-static-libgcc"]

    if verbose:
        print("building:", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        # -march=native can fail on exotic toolchains: retry portable
        cmd = [c for c in cmd if c != "-march=native"]
        if verbose:
            print("retrying without -march=native")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            sys.stderr.write(res.stdout + res.stderr)
            raise SystemExit(f"compilation failed ({cc})")
    if res.stderr.strip() and verbose:
        sys.stderr.write(res.stderr)
    return target


if __name__ == "__main__":
    force = "--check" not in sys.argv
    p = build(force=force, verbose=True)
    print(f"built {p}")
