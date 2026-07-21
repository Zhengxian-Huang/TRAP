from __future__ import annotations

import argparse
from pathlib import Path

from trap.attacks import PatchAttackRunner
from trap.config import load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a TRAP VLA adversarial patch attack.")
    parser.add_argument("--config", required=True, help="Path to a YAML attack config.")
    parser.add_argument("--steps", type=int, default=None, help="Override optimization steps.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    parser.add_argument("--device", type=str, default=None, help="Override device, e.g. cuda:0.")
    parser.add_argument("--env-name", type=str, default=None, help="Override data.env_name.")
    parser.add_argument("--epoch-name", type=str, default=None, help="Override data.epoch_name.")
    parser.add_argument("--object-name", type=str, default=None, help="Override data.object_name for GraspVLA.")
    parser.add_argument("--data-path", type=str, default=None, help="Override data.path.")
    parser.add_argument("--instruction", type=str, default=None, help="Override fallback instruction.")
    parser.add_argument("--preview-every", type=int, default=None, help="Run model preview and save visualizations every N steps.")
    parser.add_argument("--loss-curve-every", type=int, default=None, help="Refresh the saved loss curve image every N steps.")
    parser.add_argument("--smoke", action="store_true", help="Run at most one optimization step.")
    args = parser.parse_args(argv)
    overrides = {}
    if args.steps is not None:
        overrides.setdefault("attack", {})["steps"] = args.steps
    if args.output_dir:
        overrides["output_dir"] = args.output_dir
    if args.preview_every is not None:
        overrides.setdefault("attack", {})["preview_every"] = args.preview_every
    if args.loss_curve_every is not None:
        overrides.setdefault("attack", {})["loss_curve_every"] = args.loss_curve_every
    if args.device:
        overrides["device"] = args.device
    data_overrides = {}
    for cli_name, config_name in (
        ("env_name", "env_name"),
        ("epoch_name", "epoch_name"),
        ("object_name", "object_name"),
        ("data_path", "path"),
        ("instruction", "instruction"),
    ):
        value = getattr(args, cli_name)
        if value is not None:
            data_overrides[config_name] = value
    if data_overrides:
        overrides["data"] = data_overrides
    if args.smoke:
        overrides["smoke"] = True
    config = load_config(Path(args.config), overrides)
    runner = PatchAttackRunner(config)
    runner.run()


if __name__ == "__main__":
    main()
