"""Post-run trajectory rendering: completion markers and log tailing."""

import sys
from pathlib import Path
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parents[3] / "scripts" / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import watch_run_visualization as watcher


class TerminalEventTest(unittest.TestCase):
    def test_task_done_true_is_terminal(self):
        line = (b'2026-11-30T23:30:00.000 level=INFO process=lste_navigation_metrics '
                b'event=task_done data={"ros_time":117.5,"value":true}')
        self.assertEqual(watcher.terminal_event(line), "task_done")

    def test_task_done_false_is_not_terminal(self):
        line = (b'2026-11-30T23:30:00.000 level=INFO process=lste_navigation_metrics '
                b'event=task_done data={"ros_time":5.0,"value":false}')
        self.assertIsNone(watcher.terminal_event(line))

    def test_run_stop_is_terminal(self):
        line = (b'2026-11-30T23:31:00.000 level=INFO process=lste_navigation_metrics '
                b'event=run_stop data={"ros_time":118.0}')
        self.assertEqual(watcher.terminal_event(line), "run_stop")

    def test_unrelated_event_is_ignored(self):
        line = (b'2026-11-30T23:31:00.000 level=INFO process=lste_navigation_metrics '
                b'event=sample data={"ros_time":118.0}')
        self.assertIsNone(watcher.terminal_event(line))


class ReadNewLinesTest(unittest.TestCase):
    def test_partial_trailing_line_is_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run_navigation_metrics.log"
            path.write_bytes(b"first\npart")
            offset, lines = watcher.read_new_lines(path, 0)
            self.assertEqual(lines, [b"first"])
            self.assertEqual(path.read_bytes()[offset:], b"part")

            with path.open("ab") as stream:
                stream.write(b"ial\n")
            offset, lines = watcher.read_new_lines(path, offset)
            self.assertEqual(lines, [b"partial"])
            self.assertEqual(path.read_bytes()[offset:], b"")

    def test_rotated_file_restarts_from_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run_navigation_metrics.log"
            path.write_bytes(b"replacement\n")
            offset, lines = watcher.read_new_lines(path, 999)
            self.assertEqual(lines, [b"replacement"])
            self.assertEqual(offset, len(b"replacement\n"))


if __name__ == "__main__":
    unittest.main()
