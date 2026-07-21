import unittest

import torch

from trap.losses import TVLoss, trajectory_action_loss


class LossTests(unittest.TestCase):
    def test_tv_loss_is_differentiable(self):
        patch = torch.rand(3, 8, 8, requires_grad=True)
        loss = TVLoss()(patch)
        loss.backward()
        self.assertIsNotNone(patch.grad)

    def test_trajectory_action_loss_keys(self):
        pred = torch.zeros(2, 4, 7, requires_grad=True)
        target = torch.ones(2, 4, 7)
        losses = trajectory_action_loss(pred, target)
        self.assertTrue({"loss_pos", "loss_rot", "loss_gripper", "loss_action"} <= set(losses))
        losses["loss_action"].backward()
        self.assertIsNotNone(pred.grad)


if __name__ == "__main__":
    unittest.main()
