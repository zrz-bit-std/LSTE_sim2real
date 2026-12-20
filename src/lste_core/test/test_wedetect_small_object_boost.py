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
from utils.target_flicker_crop_schedule import TargetFlickerCropSchedule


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
        node.tile_search_schedule = TargetFlickerCropSchedule(node.small_object_tile_interval)
        node._last_inference_metadata = {}
        node.task_parsed = {"target_ctx": {"left": "table lamp", "right": "plant"}}
        node.current_task = None
        node.model = _FakeModel()
        return node

    def _frame(self, node, now, label):
        node.model.next_tile_result = (
            ([[0.5, 0.5, 0.1, 0.1]], [0.55], [label], 4)
            if label else ([], [], [], 4)
        )
        with patch("lste_wedetect_det_node.time.monotonic", return_value=now):
            node.infer(np.zeros((32, 32, 3), dtype=np.uint8), "yellow cup",
                       ["chair", "table lamp", "plant"])
        return node.inference_metadata()

    def test_three_target_dropouts_accelerate_real_lab_crops_then_decay(self):
        node = self._make_node()
        for i, t in enumerate((10.0, 12.0, 14.0), start=1):
            hit = self._frame(node, t, "yellow cup")
            self.assertTrue(hit["small_object_tile_search_ran"])
            self.assertFalse(hit["small_object_tile_search_flicker_boost_active"])
            miss = self._frame(node, t + 0.05, None)
            self.assertEqual(miss["small_object_tile_search_flicker_count"], i)
            self.assertEqual(miss["small_object_tile_search_flicker_boost_active"], i == 3)
        self.assertTrue(self._frame(node, 14.12, None)["small_object_tile_search_ran"])
        self.assertEqual(node.model.tile_calls, 4)
        expired = self._frame(node, 20.1, None)
        self.assertFalse(expired["small_object_tile_search_flicker_boost_active"])
        self.assertEqual(expired["small_object_tile_search_effective_interval_seconds"], 2.0)

    def test_lab_context_alone_never_counts_as_a_target_dropout(self):
        node = self._make_node()
        for t in (10.0, 12.0, 14.0, 16.0):
            self._frame(node, t, "table lamp")
            meta = self._frame(node, t + 0.25, None)
            self.assertFalse(meta["small_object_tile_search_ran"])
            self.assertFalse(meta["small_object_tile_search_flicker_boost_active"])
            self.assertEqual(meta["small_object_tile_search_flicker_count"], 0)
        self.assertEqual(node.model.tile_calls, 4)


if __name__ == "__main__":
    unittest.main()
