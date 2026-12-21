#!/usr/bin/env python3
"""Compare the two ROS Python runtime trees against the pinned LSTE cut50try commit.

Reads Git objects directly from the LSTE repository so uncommitted edits cannot
contaminate verification. Enforces 100% file-set, executable-mode, and lexical
token parity, allowing only the documented sim2real numeric substitution below.
"""
import argparse
import io
from pathlib import Path
import subprocess
import tokenize


ROOT = Path(__file__).resolve().parents[2]
SOURCE = "872d72468a5c680a25fde239e2b3512838f7ac26"
CORE = "src/lste_core/scripts/"
TOPO = "src/lste_topo_access/scripts/"
# Original and sim2real values in source order.
# slim_topo_graph.py: viewpoint clearance floor 0.48 -> 0.38 so planning_clearance=0.45 (0.45*0.88=0.396) takes effect.
TUNING = {
    TOPO + "slim/slim_topo_graph.py": "0.48>0.38",
}


def verify_file(path, source):
    target = (ROOT / path).read_bytes()
    if source == target and path not in TUNING:
        return 0
    original, actual = (
        list(tokenize.tokenize(io.BytesIO(data).readline))
        for data in (source, target)
    )
    if len(original) != len(actual):
        raise ValueError(f"{path} token count changed ({len(original)} -> {len(actual)})")
    changes = []
    for old, new in zip(original, actual):
        if old[:2] == new[:2]:
            continue
        if old.type != tokenize.NUMBER or new.type != tokenize.NUMBER:
            raise ValueError(
                f"{path} line {old.start[0]} changed non-number {old.string!r} to {new.string!r}"
            )
        changes.append(f"{old.string}>{new.string}")
    if changes != TUNING.get(path, "").split():
        raise ValueError(f"{path} unexpected tuning {changes}")
    return len(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lste", type=Path, default=ROOT.parent / "LSTE")
    args = parser.parse_args()
    git = ["git", "--no-optional-locks", "-C", str(args.lste)]
    tree = subprocess.check_output(
        git + ["ls-tree", "-r", SOURCE, "--", CORE, TOPO], text=True
    )
    expected = {}
    for row in tree.splitlines():
        spec, path = row.split("\t")
        if path.endswith(".py"):
            mode, _, sha = spec.split()
            expected[path] = (mode, sha)
    files = {
        str(p.relative_to(ROOT))
        for folder in (CORE, TOPO)
        for p in (ROOT / folder).rglob("*.py")
        if "__pycache__" not in p.parts
    }
    if files != set(expected) or not set(TUNING) <= files:
        raise ValueError(f"Runtime file set changed {sorted(files ^ set(expected))}")
    changes = 0
    with subprocess.Popen(
        git + ["cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        for path, (mode, sha) in expected.items():
            p = ROOT / path
            if p.is_symlink() or bool(p.stat().st_mode & 0o111) != (mode == "100755"):
                raise ValueError(f"{path} link or execution mode mismatch")
            proc.stdin.write((sha + "\n").encode())
            proc.stdin.flush()
            _, kind, size = proc.stdout.readline().split()
            data = proc.stdout.read(int(size))
            if kind != b"blob" or proc.stdout.read(1) != b"\n":
                raise ValueError(f"Cannot read {sha}")
            changes += verify_file(path, data)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("git cat-file failed")
    print(
        f"Verified {len(files)} modules at {SOURCE}. "
        f"{changes} numeric substitution(s) across {len(TUNING)} file(s)."
    )


if __name__ == "__main__":
    main()
