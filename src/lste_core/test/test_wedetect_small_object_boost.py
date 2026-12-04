#!/usr/bin/env python3
"""Unit tests for WeDetect small-object crop frequency acceleration."""

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch  # noqa: F401
except ImportError:
    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"

    class _FakeTensor:
        def __init__(self, data):
            self._arr = np.asarray(data, dtype=np.float32)

        def reshape(self, *shape):
            self._arr = self._arr.reshape(*shape)
            return self

        def tolist(self):
            return self._arr.tolist()

    fake_torch.Tensor = _FakeTensor
    fake_torch.tensor = lambda data, dtype=None: _FakeTensor(data)
    fake_nn = types.ModuleType("torch.nn")
    fake_nn_f = types.ModuleType("torch.nn.functional")
    fake_nn.functional = fake_nn_f
    fake_torch.nn = fake_nn
    sys.modules["torch"] = fake_torch
    sys.modules["torch.nn"] = fake_nn
    sys.modules["torch.nn.functional"] = fake_nn_f

try:
    import lste_msgs.msg  # noqa: F401
except ImportError:
    pkg = types.ModuleType("lste_msgs")
    msg_mod = types.ModuleType("lste_msgs.msg")
    for name in ("LsteDetection", "LsteDetections", "LstePrompts", "LsteState", "LsteTask"):
        setattr(msg_mod, name, type(name, (), {}))
    pkg.msg = msg_mod
    sys.modules["lste_msgs"] = pkg
    sys.modules["lste_msgs.msg"] = msg_mod

try:
    import cv_bridge  # noqa: F401
except ImportError:
    cb = types.ModuleType("cv_bridge")
    cb.CvBridge = type("CvBridge", (), {})
    sys.modules["cv_bridge"] = cb

try:
    import torchvision.ops  # noqa: F401
except ImportError:
    tv = types.ModuleType("torchvision")
    tv_ops = types.ModuleType("torchvision.ops")
    tv_ops.box_convert = lambda boxes, in_fmt=None, out_fmt=None: boxes
    tv.ops = tv_ops
    sys.modules["torchvision"] = tv
    sys.modules["torchvision.ops"] = tv_ops

try:
    import groundingdino.util.inference  # noqa: F401
except ImportError:
    gd = types.ModuleType("groundingdino")
    gd_u = types.ModuleType("groundingdino.util")
    gd_ui = types.ModuleType("groundingdino.util.inference")
    for fn in ("load_model", "load_image", "predict", "annotate"):
        setattr(gd_ui, fn, lambda *a, **kw: None)
    gd_u.inference = gd_ui
    gd.util = gd_u
    sys.modules["groundingdino"] = gd
    sys.modules["groundingdino.util"] = gd_u
    sys.modules["groundingdino.util.inference"] = gd_ui

from lste_wedetect_det_node import WeDetectDetNode


class _FakeModel:
    def __init__(self):
        self.tile_calls = 0
        self.next_tile_result = ([], [], [], 4)

    def detect(self, image_source, labels):
        return [], [], []

    def detect_tiles(self, image_source, labels, grid=2, overlap=0.20):
        self.tile_calls += 1
        return self.next_tile_result

    def merge_normalized_detections(self, boxes, scores, labels):
        return boxes, scores, labels


class WeDetectSmallObjectBoostTest(unittest.TestCase):
    def _make_node(self):
        node = WeDetectDetNode.__new__(WeDetectDetNode)
        node.small_object_tile_search_enabled = True
        node.small_object_tile_grid = 2
        node.small_object_tile_layout = "uniform_grid"
        node.small_object_tile_overlap = 0.20
        node.small_object_center_band_height_ratio = 0.72
        node.small_object_center_band_crops = 4
        node.small_object_tile_interval = 2.0
        node.small_object_fast_tile_interval = 0.25
        node.small_object_fast_tile_ttl = 4.0
        node._last_tile_search_monotonic = float("-inf")
        node._tile_fast_until_monotonic = float("-inf")
        node._last_inference_metadata = {}
        node.task_parsed = {"target_ctx": {"left": "table lamp", "right": "plant"}}
        node.current_task = None
        node.model = _FakeModel()
        return node

    def test_crop_target_hit_accelerates_tile_search_then_decays(self):
        node = self._make_node()
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        clock = [10.0]

        def fake_monotonic():
            return clock[0]

        with patch("lste_wedetect_det_node.time.monotonic", side_effect=fake_monotonic), patch("lste_wedetect_det_node.rospy.loginfo_throttle"):
            # 1) First crop search detects one target -> activates fast mode.
            node.model.next_tile_result = ([[0.5, 0.5, 0.1, 0.1]], [0.55], ["yellow cup"], 4)
            node.infer(img, "yellow cup", ["desk", "chair"])
            self.assertEqual(node.model.tile_calls, 1)
            self.assertTrue(node.inference_metadata()["small_object_tile_search_fast_mode"])

            # 2) At +0.15s (< 0.25s fast interval): skipped, still in fast mode.
            clock[0] = 10.15
            node.infer(img, "yellow cup", ["desk", "chair"])
            self.assertEqual(node.model.tile_calls, 1)
            self.assertAlmostEqual(
                node.inference_metadata()["small_object_tile_search_interval_seconds"], 0.25
            )

            # 3) At +0.30s (>= 0.25s fast interval, < 2.0s normal): crop search runs!
            clock[0] = 10.30
            node.model.next_tile_result = ([], [], [], 4)
            node.infer(img, "yellow cup", ["desk", "chair"])
            self.assertEqual(node.model.tile_calls, 2)
            self.assertTrue(node.inference_metadata()["small_object_tile_search_fast_mode"])

            # 4) After fast TTL expires (10.0 + 4.0 = 14.0): reverts to 2.0s normal interval.
            clock[0] = 14.10
            node.infer(img, "yellow cup", ["desk", "chair"])
            self.assertEqual(node.model.tile_calls, 3)
            self.assertFalse(node.inference_metadata()["small_object_tile_search_fast_mode"])

            clock[0] = 14.50
            node.infer(img, "yellow cup", ["desk", "chair"])
            self.assertEqual(node.model.tile_calls, 3)
            self.assertAlmostEqual(
                node.inference_metadata()["small_object_tile_search_interval_seconds"], 2.0
            )


    def test_crop_ctx_hit_also_accelerates_tile_search(self):
        node = self._make_node()
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        clock = [20.0]

        def fake_monotonic():
            return clock[0]

        with patch("lste_wedetect_det_node.time.monotonic", side_effect=fake_monotonic), patch("lste_wedetect_det_node.rospy.loginfo_throttle"):
            # Unrelated env object does not trigger fast mode.
            node.model.next_tile_result = ([[0.2, 0.5, 0.2, 0.2]], [0.60], ["chair"], 4)
            node.infer(img, "yellow cup", ["chair", "table lamp", "plant"])
            self.assertFalse(node.inference_metadata()["small_object_tile_search_fast_mode"])
            self.assertEqual(node.inference_metadata()["small_object_tile_search_ctx_candidates"], 0)

            # Next normal interval (+2.0s): ctx object ("table lamp") triggers fast mode!
            clock[0] = 22.0
            node.model.next_tile_result = ([[0.3, 0.5, 0.1, 0.2]], [0.75], ["table lamp"], 4)
            node.infer(img, "yellow cup", ["chair", "table lamp", "plant"])
            self.assertTrue(node.inference_metadata()["small_object_tile_search_fast_mode"])
            self.assertEqual(node.inference_metadata()["small_object_tile_search_ctx_candidates"], 1)

            # Next call after 0.30s (< 2.0s normal, >= 0.25s fast) runs crop search!
            clock[0] = 22.30
            node.model.next_tile_result = ([], [], [], 4)
            node.infer(img, "yellow cup", ["chair", "table lamp", "plant"])
            self.assertEqual(node.model.tile_calls, 3)


if __name__ == "__main__":
    unittest.main()
