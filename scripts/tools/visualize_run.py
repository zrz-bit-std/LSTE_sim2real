#!/usr/bin/env python3
"""Render the saved scene and measured trajectory for one navigation run.

This mirrors the bit1010 campaign runner: plot_world_run.py draws the scene,
trajectory, outcome evidence and timeline; plot_place_dfs.py draws the Place
DFS stack.  All artifacts land in <run>/visualization/, the same layout the
reference machine writes.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
DEFAULT_LOG_DIR = WS / "runtime/navigation/logs"


def metrics_log(run_directory):
    """Return the newest navigation metrics log inside one run directory."""
    logs = sorted(run_directory.glob("*_navigation_metrics.log"),
                  key=lambda path: path.stat().st_mtime)
    return logs[-1] if logs else None


def run_directories(log_dir):
    try:
        children = list(Path(log_dir).iterdir())
    except OSError:
        return []
    return [path for path in children if path.is_dir() and metrics_log(path)]


def newest_run(log_dir):
    runs = run_directories(log_dir)
    return max(runs, key=lambda path: metrics_log(path).stat().st_mtime) if runs else None


def configured_world():
    """Read WORLD from pipeline_defaults.yaml, falling back to $WORLD."""
    config = WS / "scripts/config/pipeline_defaults.yaml"
    try:
        import yaml
        value = (yaml.safe_load(config.read_text()) or {}).get("WORLD")
    except Exception:
        value = None
    if not value:
        value = os.environ.get("WORLD")
    if not value:
        return None
    world = Path(value)
    return world if world.is_absolute() else WS / world


def model_roots(explicit):
    roots = [Path(item).expanduser() for item in explicit]
    for value in os.environ.get("GAZEBO_MODEL_PATH", "").split(":"):
        if value.strip():
            roots.append(Path(value))
    roots.extend([Path.home() / ".gazebo/models", WS.parent / ".gazebo/models"])
    unique = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def render(run_directory, world, roots, place_dfs=True):
    """Write visualization/ for one run.  Returns (exit_code, summary_path)."""
    run_directory = Path(run_directory).resolve()
    log = metrics_log(run_directory)
    if log is None:
        raise SystemExit("no *_navigation_metrics.log under %s" % run_directory)
    output = run_directory / "visualization"
    output.mkdir(parents=True, exist_ok=True)
    logfile = run_directory / (run_directory.name + "_visualization.log")

    command = [sys.executable, str(WS / "scripts/tools/plot_world_run.py"),
               str(log), "--world", str(world), "--output-dir", str(output)]
    for root in roots:
        command.extend(["--model-root", str(root)])

    with logfile.open("a") as stream:
        stream.write("\n[visualize] %s world=%s log=%s\n"
                     % (run_directory.name, world, log))
        stream.flush()
        code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
        if place_dfs and (WS / "scripts/tools/plot_place_dfs.py").is_file():
            subprocess.run(
                [sys.executable, str(WS / "scripts/tools/plot_place_dfs.py"),
                 str(log), "--world", str(world),
                 "--output", str(output / (run_directory.name + "_place_dfs.png"))],
                stdout=stream, stderr=subprocess.STDOUT)
        stream.write("[visualize] plot_world_run exit=%d\n" % code)
    return code, output / "visualization_summary.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", nargs="?", type=Path,
                        help="run directory (default: newest under the log dir)")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--world", type=Path, default=None,
                        help="world file (default: WORLD from pipeline_defaults.yaml)")
    parser.add_argument("--model-root", action="append", default=[],
                        help="Gazebo model root (repeatable)")
    parser.add_argument("--no-place-dfs", action="store_true")
    parser.add_argument("--json", action="store_true", help="print only the result path")
    args = parser.parse_args()

    run = args.run_directory or newest_run(args.log_dir)
    if run is None:
        raise SystemExit("no navigation run found under %s" % args.log_dir)
    world = args.world or configured_world()
    if world is None or not Path(world).is_file():
        raise SystemExit("world file not found; pass --world")
    code, summary = render(run, Path(world), model_roots(args.model_root),
                           place_dfs=not args.no_place_dfs)
    if args.json:
        print(summary)
    else:
        print("[visualize] %s -> %s" % (run, summary.parent))
    return 0 if code == 0 else code


if __name__ == "__main__":
    sys.exit(main())
