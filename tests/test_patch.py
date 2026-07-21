import unittest

import numpy as np
import torch
from pathlib import Path

from trap.patch import CornerPatchApplier, HomographyPatchApplier, TablePlanePatchApplier, quantize
from trap.patch.appliers import _warp_patch


class PatchTests(unittest.TestCase):
    def test_corner_patch_applier_preserves_gradient(self):
        images = torch.zeros(2, 3, 16, 16)
        patch = torch.ones(3, 4, 4, requires_grad=True)
        out = CornerPatchApplier().apply(images, patch)
        loss = out.sum()
        loss.backward()
        self.assertEqual(out.shape, images.shape)
        self.assertIsNotNone(patch.grad)

    def test_quantize_straight_through(self):
        x = torch.rand(3, 4, 4, requires_grad=True)
        y = quantize(x)
        y.sum().backward()
        self.assertIsNotNone(x.grad)

    def test_identity_homography_warps_patch_with_gradient(self):
        image = torch.zeros(3, 8, 8)
        patch = torch.rand(3, 8, 8, requires_grad=True)
        out = _warp_patch(image, patch, np.eye(3, dtype=np.float32))
        self.assertTrue(torch.allclose(out, patch, atol=1e-5))
        out.sum().backward()
        self.assertIsNotNone(patch.grad)

    def test_homography_warp_respects_table_mask(self):
        image = torch.zeros(3, 8, 8)
        patch = torch.ones(3, 8, 8, requires_grad=True)
        table_mask = torch.zeros(1, 8, 8)
        table_mask[:, :4, :] = 1
        out = _warp_patch(image, patch, np.eye(3, dtype=np.float32), table_mask=table_mask)
        self.assertTrue(torch.allclose(out[:, :4, :], torch.ones(3, 4, 8), atol=1e-5))
        self.assertTrue(torch.allclose(out[:, 4:, :], torch.zeros(3, 4, 8), atol=1e-5))
        out.sum().backward()
        self.assertIsNotNone(patch.grad)

    def test_homography_applier_uses_camera_aliases(self):
        image = torch.zeros(3, 8, 8)
        patch = torch.ones(3, 8, 8)
        applier = HomographyPatchApplier()
        applier.homographies = {"front_view": np.eye(3, dtype=np.float32)}
        out = applier.apply(image, patch, camera_names=["front"])
        self.assertTrue(torch.allclose(out, patch, atol=1e-5))

    def test_table_plane_applier_preserves_shape_and_gradient(self):
        camera_path = Path("assets/molmoact/camera_params.npz")
        if not camera_path.exists():
            self.skipTest("camera params asset is not available")
        images = torch.zeros(2, 3, 128, 160)
        patch = torch.rand(3, 32, 32, requires_grad=True)
        out = TablePlanePatchApplier(camera_path).apply(images, patch)
        self.assertEqual(out.shape, images.shape)
        self.assertGreater(float(out.sum().detach()), 0.0)
        out.sum().backward()
        self.assertIsNotNone(patch.grad)


if __name__ == "__main__":
    unittest.main()
