#!/usr/bin/env python3
"""Compare the two ROS Python runtime trees against the pinned LSTE commit.

Read Git objects directly so a local edit in the reference checkout cannot
enter the comparison. Allow only the ordered numeric substitutions below.
"""
import argparse
import io
from pathlib import Path
import subprocess
import tokenize


ROOT = Path(__file__).resolve().parents[2]
SOURCE = "56e4c65b0d1baddd12d3e4f74a7f58ad5f53c58b"
CORE = "src/lste_core/scripts/"
TOPO = "src/lste_topo_access/scripts/"
# Original and lab values in source order. Keep literal spelling to catch
# changes to all other tokens, including ROS topics and branch conditions.
TUNING = {
    CORE + "lste_cmd_vel_mux_node.py": (
        "0.45>0.30 0.58>0.40 0.40>0.30 2.80>2.40 0.42>0.35 "
        "0.8>0.60 0.8>0.60 0.18>0.125"
    ),
    CORE + "lste_cmd_vel_visual_align.py": (
        "1.05>0.80 1.28>0.86 0.52>0.36 2.80>2.40 2.35>1.80 "
        "0.62>0.35 1.05>0.80 0.48>0.33 0.65>0.45"
    ),
    TOPO + "global_frontier_config_exploration.py": "2.5>3.6",
    TOPO + "global_frontier_execution_prefetch.py": "0.65>0.45",
    TOPO + "global_frontier_portal_recovery.py": (
        "90.0>120.0 90.0>120.0 0.50>0.35 0.50>0.35 0.50>0.35 0.50>0.35 1.0>0.75"
    ),
    TOPO + "global_frontier_portal_selection.py": "0.52>0.45",
    TOPO + "gp_branch_frontier.py": "0.20>0.50",
    TOPO + "teb_turn_supervisor_control.py": (
        "0.32>0.22 1.0>0.60 1.0>0.60 0.32>0.22 0.30>0.21"
    ),
}


def verify_file(path, source):
    target = (ROOT / path).read_bytes()
    if source == target and path not in TUNING:
        return 0
    original, actual = (list(tokenize.tokenize(io.BytesIO(data).readline))
                        for data in (source, target))
    if len(original) != len(actual):
        raise ValueError(f"{path} token count changed")
    changes = []
    for old, new in zip(original, actual):
        if old[:2] == new[:2]:
            continue
        if old.type != tokenize.NUMBER or new.type != tokenize.NUMBER:
            raise ValueError(f"{path} line {old.start[0]} changed {old.string!r} to {new.string!r}")
        changes.append(f"{old.string}>{new.string}")
    if changes != TUNING.get(path, "").split():
        raise ValueError(f"{path} unexpected tuning {changes}")
    return len(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lste", type=Path, default=ROOT.parent / "LSTE")
    args = parser.parse_args()
    git = ["git", "--no-optional-locks", "-C", str(args.lste)]
    tree = subprocess.check_output(git + ["ls-tree", "-r", SOURCE, "--", CORE, TOPO],
                                   text=True)
    expected = {}
    for row in tree.splitlines():
        spec, path = row.split("\t")
        if path.endswith(".py"):
            mode, _, sha = spec.split()
            expected[path] = (mode, sha)
    files = {str(p.relative_to(ROOT)) for folder in (CORE, TOPO)
             for p in (ROOT / folder).rglob("*.py")}
    if files != set(expected) or not set(TUNING) <= files:
        raise ValueError(f"Runtime file set changed {sorted(files ^ set(expected))}")
    changes = 0
    with subprocess.Popen(git + ["cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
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
    print(f"Verified {len(files)} modules at {SOURCE}. "
          f"{changes} numeric substitutions across {len(TUNING)} files.")


if __name__ == "__main__":
    main()
