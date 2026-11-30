#!/usr/bin/env python3
"""Render the latest run's trajectory once it finishes.

Started next to the lifecycle (see docker/docker-compose.yml).  It follows the
newest *_navigation_metrics.log and renders visualization/ when the run
reaches a terminal state:

* ``event=task_done value=true``  -- the search completed;
* ``event=run_stop``             -- the metrics node shut down cleanly (the
  on_shutdown record written by scripts/lifecycle/stop_all_tmux.sh);
* SIGINT/SIGTERM                -- the container is being stopped by hand.

The run directory is re-bound whenever a newer run starts, so restarting the
lifecycle inside the same container still yields one figure per run.
"""
import argparse
import signal
import sys
import time
from pathlib import Path

from visualize_run import (configured_world, metrics_log, model_roots,
                           newest_run, render)

WS = Path(__file__).resolve().parents[2]
DEFAULT_LOG_DIR = WS / "runtime/navigation/logs"


def read_new_lines(path, offset):
    """Return (new_offset, complete_lines) for one metrics log."""
    try:
        size = path.stat().st_size
    except OSError:
        return offset, []
    if size < offset:  # truncated or replaced
        offset = 0
    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read()
    except OSError:
        return offset, []
    lines = data.split(b"\n")
    remainder = lines.pop()
    return offset + len(data) - len(remainder), lines


def terminal_event(raw):
    """Classify one metrics line as a completion marker, if it is one."""
    if b" event=task_done " in raw:
        try:
            payload = raw.split(b" data=", 1)[1]
            import json
            if json.loads(payload).get("value") is True:
                return "task_done"
        except Exception:
            return None
    if b" event=run_stop " in raw:
        return "run_stop"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--poll", type=float, default=2.0)
    parser.add_argument("--settle", type=float, default=3.0,
                        help="wait before rendering after task_done")
    parser.add_argument("--world", type=Path, default=None)
    parser.add_argument("--model-root", action="append", default=[])
    parser.add_argument("--keep-alive", action="store_true",
                        help="keep watching after the first figure")
    args = parser.parse_args()

    world = args.world or configured_world()
    if world is None or not Path(world).is_file():
        raise SystemExit("world file not found; pass --world")

    requested = {"stop": False}

    def request_stop(_signum, _frame):
        requested["stop"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    run = None
    log = None
    offset = 0
    rendered = set()
    print("[visualize] watching %s" % args.log_dir, flush=True)

    while not requested["stop"]:
        latest = newest_run(args.log_dir)
        if latest != run:
            run = latest
            rendered.clear()
            offset = 0
            if run is not None:
                print("[visualize] run %s" % run.name, flush=True)
        if run is not None:
            current_log = metrics_log(run)
            if current_log != log:
                log = current_log
                offset = 0
            offset, lines = read_new_lines(log, offset)
            for raw in lines:
                event = terminal_event(raw)
                if event is None or event in rendered:
                    continue
                rendered.add(event)
                if event == "task_done":
                    time.sleep(args.settle)
                code, summary = render(run, Path(world), model_roots(args.model_root))
                print("[visualize] %s -> %s (exit=%d)"
                      % (event, summary.parent, code), flush=True)
                if not args.keep_alive and event == "run_stop":
                    return 0
                if not args.keep_alive and event == "task_done":
                    return 0
        time.sleep(max(0.2, args.poll))

    # SIGINT/SIGTERM: render whatever the metrics log recorded so far.
    if run is not None:
        print("[visualize] stopping; rendering %s" % run.name, flush=True)
        code, summary = render(run, Path(world), model_roots(args.model_root))
        print("[visualize] -> %s (exit=%d)" % (summary.parent, code), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
