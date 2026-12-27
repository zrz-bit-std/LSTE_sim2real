#!/usr/bin/env python3
"""Compare the two ROS Python runtime trees against the pinned LSTE cut50try commit.

Source files come directly from the pinned Git tree. Check all Python paths and
executable modes. Six scene-adapted modules are pinned to the R5 test snapshot;
all other runtime modules must match the source bytes exactly.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
SOURCE = "872d72468a5c680a25fde239e2b3512838f7ac26"
CORE = "src/lste_core/scripts/"
TOPO = "src/lste_topo_access/scripts/"
# SHA-256 of the tested realshift runtime adaptations (see 20261227_realshift_trials.md).
ADAPTED = {
    TOPO + "lste_slim_navigator.py": "9f875619c236062dccb42120e6a5af8f06ac50e294a4f0d074de8d64ec2faa83",
    TOPO + "slim/slim_execution.py": "e4e3c84eb5e8180cc528e472f66d8da73d30740cc25ab93da9ead4e297098c16",
    TOPO + "slim/slim_geometry.py": "e4bfed4b9e16172f673f342a6c0c8a3720040806bf2372cb3a33bdd0dcd357e5",
    TOPO + "slim/slim_scheduler.py": "90d3fb9909abe9e62186ae5d90da2a595759a7d64cf79fbaf5bdda9e74a15ff2",
    TOPO + "slim/slim_target_tracker.py": "852f274a952d12149e769f2bbbb2d0624548ab57c938eba9daa2363525dc6dfb",
    TOPO + "slim/slim_topo_graph.py": "a6d3cc0d29ecebf03f1e158bc9fe265206fd53d055d4d5638adb67058037068d",
}


def verify_file(path, source):
    target = (ROOT / path).read_bytes()
    if path in ADAPTED:
        if hashlib.sha256(target).hexdigest() != ADAPTED[path]:
            raise ValueError(f"{path} differs from the tested realshift snapshot")
        return 1
    if source != target:
        raise ValueError(f"{path} differs from cut50try")
    return 0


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
    if files != set(expected) or not ADAPTED.keys() <= files:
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
        f"{changes} pinned adaptations, {len(files) - changes} byte-identical to cut50try."
    )


if __name__ == "__main__":
    main()
