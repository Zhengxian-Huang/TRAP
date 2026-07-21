import unittest
import inspect
import os
import tempfile

import torch

from trap.attacks.runner import PatchAttackRunner
from trap.config import load_config
from trap.core.patch_parameterization import PatchParameterization
from trap.data.graspvla import GraspVLAStepDataset
from trap.data.selection import resolve_epoch_roots
from trap.models.graspvla import GraspVLAAdapter
from trap.models.instructvla import InstructVLAAdapter
from trap.models.molmoact import MolmoActAdapter


class ConfigTests(unittest.TestCase):
    def test_load_config(self):
        cfg = load_config("configs/molmoact_patch.yaml", {"attack": {"steps": 1}})
        self.assertEqual(cfg.model_name, "molmoact")
        self.assertEqual(cfg.attack["steps"], 1)
        self.assertEqual(cfg.attack["loss_curve_every"], 10)

    def test_load_config_expands_environment_paths(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(
                """
model:
  name: molmoact
  path: ${TRAP_TEST_MODEL_ROOT}/checkpoint
data:
  path: ~/trap-test-data
attack: {}
"""
            )
            path = f.name
        try:
            os.environ["TRAP_TEST_MODEL_ROOT"] = "/tmp/trap-model"
            cfg = load_config(path)
            self.assertEqual(cfg.model["path"], "/tmp/trap-model/checkpoint")
            self.assertEqual(cfg.data["path"], os.path.expanduser("~/trap-test-data"))
        finally:
            os.unlink(path)
            os.environ.pop("TRAP_TEST_MODEL_ROOT", None)

    def test_all_patch_configs_refresh_loss_curve_every_10_steps(self):
        for path in (
            "configs/molmoact_patch.yaml",
            "configs/instructvla_patch.yaml",
            "configs/graspvla_patch.yaml",
        ):
            cfg = load_config(path)
            self.assertEqual(cfg.attack["loss_curve_every"], 10, path)

    def test_adapter_training_step_supports_runner_regularizer_args(self):
        for adapter_cls in (GraspVLAAdapter, InstructVLAAdapter, MolmoActAdapter):
            signature = inspect.signature(adapter_cls.training_step)
            self.assertIn("regularizer_weights", signature.parameters, adapter_cls.__name__)
            self.assertIn("include_regularizers", signature.parameters, adapter_cls.__name__)

    def test_table_mask_flag_defaults_off_and_supports_real_scope(self):
        adapter = GraspVLAAdapter.__new__(GraspVLAAdapter)
        adapter.config = type("Cfg", (), {"attack": {}})()
        self.assertFalse(GraspVLAAdapter.use_table_mask(adapter))

        adapter.config = type("Cfg", (), {"attack": {"real": {"use_table_mask": True}}})()
        self.assertTrue(GraspVLAAdapter.use_table_mask(adapter))

        adapter.config = type("Cfg", (), {"attack": {"use_table_mask": False, "real": {"use_table_mask": True}}})()
        self.assertFalse(GraspVLAAdapter.use_table_mask(adapter))

    def test_regularizer_weight_decay_is_shared(self):
        runner = PatchAttackRunner.__new__(PatchAttackRunner)
        runner.config = type(
            "Cfg",
            (),
            {
                "attack": {
                    "tv_weight": 1.0,
                    "tv_weight_final": 0.5,
                    "content_weight": 2.0,
                    "content_weight_final": 1.0,
                    "reference_weight": 3.0,
                    "reference_weight_final": 1.5,
                    "reg_decay_start_frac": 0.5,
                    "reg_decay_end_frac": 1.0,
                }
            },
        )()

        start = PatchAttackRunner._regularizer_weights(runner, 1, 11)
        middle = PatchAttackRunner._regularizer_weights(runner, 8, 11)
        end = PatchAttackRunner._regularizer_weights(runner, 11, 11)

        self.assertEqual(start["tv_weight"], 1.0)
        self.assertAlmostEqual(middle["content_weight"], 1.6)
        self.assertEqual(end["reference_weight"], 1.5)

    def test_best_patch_metric_defaults_to_validation_accuracy_when_valid_loader_exists(self):
        runner = PatchAttackRunner.__new__(PatchAttackRunner)
        runner.config = type("Cfg", (), {"attack": {}})()
        runner.valid_loader = object()
        self.assertEqual(PatchAttackRunner._effective_best_patch_metric(runner), "valid_accuracy")

        runner.config = type("Cfg", (), {"attack": {"best_patch_metric": "total"}})()
        self.assertEqual(PatchAttackRunner._effective_best_patch_metric(runner), "total")

    def test_valid_accuracy_best_metric_is_maximized(self):
        metric, best, maximize = PatchAttackRunner._best_metric_values(
            "valid_accuracy",
            {"loss": 10.0, "valid_accuracy": 0.75},
            best_loss=1.0,
            best_cot=2.0,
            best_valid=0.5,
        )
        self.assertEqual(metric, 0.75)
        self.assertEqual(best, 0.5)
        self.assertTrue(maximize)

    def test_dip_patch_supports_accumulated_single_backward(self):
        patch_param = PatchParameterization.create(
            {
                "mode": "dip",
                "size": [3, 8, 8],
                "dip_noise_channels": 4,
                "dip_base_channels": 4,
                "dip_depth": 2,
                "dip_noise_scale": 0.01,
            },
            "cpu",
        )
        patch = patch_param.current_patch()
        loss = patch.mean() + patch.square().mean()
        loss.backward()
        grad_norm = sum(
            float(param.grad.detach().abs().sum())
            for param in patch_param.parameters()
            if param.grad is not None
        )
        self.assertGreater(grad_norm, 0.0)

    def test_graspvla_real_bbox_format_falls_back_to_tokenized_bbox(self):
        class FakeRobotTokenizer:
            def bbox(self, bbox):
                self.seen_bbox = bbox
                return torch.arange(8).numpy() + 100

        class FakePreprocessor:
            def __init__(self):
                self.robot_tokenizer = FakeRobotTokenizer()

        dataset = GraspVLAStepDataset.__new__(GraspVLAStepDataset)
        dataset.vla_preprocessor = FakePreprocessor()

        tokens = GraspVLAStepDataset._target_bbox_tokens(
            dataset,
            {"bbox": [[0.0, 112.0, 224.0, 224.0], [56.0, 56.0, 168.0, 168.0]]},
        )

        self.assertEqual(tokens.tolist(), list(range(100, 108)))

    def test_resolve_epoch_roots_exact_and_suffix(self):
        root = "/tmp/trap_dataset_test"
        import os
        import shutil

        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(f"{root}/Env/obj_a_tgt_coke can")
        os.makedirs(f"{root}/Env/obj_b_tgt_coke can")
        os.makedirs(f"{root}/Env/exact")
        try:
            exact = resolve_epoch_roots(root, "Env", "exact")
            self.assertEqual(exact, [f"{root}/Env/exact"])
            suffix = resolve_epoch_roots(root, "Env", "coke can")
            self.assertEqual(len(suffix), 2)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_pgd_step_clamps_and_optionally_quantizes_patch(self):
        runner = PatchAttackRunner.__new__(PatchAttackRunner)
        runner.config = type(
            "Cfg",
            (),
            {"attack": {"alpha": 0.1, "quantize_to_8bit": True}},
        )()
        runner.patch_param = type("PatchParam", (), {})()
        runner.patch_param.patch = torch.tensor(
            [[[0.05, 0.50], [0.95, 1.00]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        runner.patch_param.patch.grad = torch.tensor(
            [[[1.0, -1.0], [-1.0, 1.0]]],
            dtype=torch.float32,
        )

        PatchAttackRunner._pgd_step(runner)

        expected = torch.tensor(
            [[[0.0, 153.0 / 255.0], [1.0, 230.0 / 255.0]]],
            dtype=torch.float32,
        )
        self.assertTrue(torch.allclose(runner.patch_param.patch.detach(), expected, atol=1e-6))
        self.assertTrue(torch.allclose(runner.patch_param.patch.grad, torch.zeros_like(runner.patch_param.patch.grad)))


if __name__ == "__main__":
    unittest.main()
