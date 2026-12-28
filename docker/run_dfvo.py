"""Run apis/run.py headless on PyTorch 1.7 with the behaviour of PyTorch 1.1.

F.grid_sample used align_corners=True until PyTorch 1.2; the default is False since 1.3.
The LiteFlowNet warping and the forward-backward flow check rely on the old default, so it
is restored here. Nothing else in the method is changed.
"""
import argparse
import os
import runpy
import sys
import tempfile

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "options/examples")
DEFAULT = os.path.join(EXAMPLES, "default_configuration.yml")


def restore_grid_sample():
    """Make align_corners=True the default again."""
    original = torch.nn.functional.grid_sample

    def grid_sample(input, grid, mode="bilinear", padding_mode="zeros", align_corners=True):
        return original(input, grid, mode, padding_mode, align_corners)

    torch.nn.functional.grid_sample = grid_sample


def use_paper_selection(cfg):
    """Model and match selection as described in the ICRA paper.

    The *_icra.yml files inherit GRIC and local best-N from the extended report (2021). The paper
    (Section III) uses the average flow (> 5 px) with the cheirality count, and the global best N.
    The values come from the authors' two ablation files.
    """
    with open(os.path.join(EXAMPLES, "ablation_model_sel_flow.yml")) as source:
        cfg["e_tracker"] = yaml.safe_load(source)["e_tracker"]
    with open(os.path.join(EXAMPLES, "ablation_correspondences_best_n.yml")) as source:
        cfg["kp_selection"] = yaml.safe_load(source)["kp_selection"]


def main():
    """Write a configuration with paths and seed on top of the authors' one, then run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="one of options/examples/*.yml")
    parser.add_argument("--seq", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=4869)
    parser.add_argument("--ext", choices=["jpg", "png"], default="jpg")
    parser.add_argument("--new-grid-sample", action="store_true", help="keep the default of PyTorch 1.7")
    parser.add_argument("--paper-selection", action="store_true",
                        help="flow-magnitude check and global best-N, as in the ICRA paper")
    parser.add_argument("--max-depth", type=float,
                        help="depth limit; the authors' ablation_depth_mono_sc.yml has 200 for the Mono-SC model, "
                             "kitti_mono_sc_train_icra.yml leaves the 50 of the metric stereo model")
    args = parser.parse_args()

    with open(args.config) as source:
        cfg = yaml.safe_load(source) or {}
    images = "odom_data_jpg" if args.ext == "jpg" else "odom_data"
    cfg["seed"] = args.seed
    cfg.setdefault("image", {})["ext"] = args.ext
    cfg["directory"] = {"result_dir": args.out, "img_seq_dir": os.path.join(args.data, images)}
    cfg.setdefault("visualization", {})["enable"] = False

    if args.max_depth is not None:
        cfg["depth"]["max_depth"] = args.max_depth
    if args.paper_selection:
        use_paper_selection(cfg)
    if not args.new_grid_sample:
        restore_grid_sample()
    os.chdir(ROOT)  # run.py puts the working directory on the module path
    # The weights are given as model_zoo/...; make both paths absolute.
    with open(DEFAULT) as source:
        default = yaml.safe_load(source)
    depth = cfg.setdefault("depth", {}).setdefault("deep_depth", {})
    depth["pretrained_model"] = os.path.join(
        args.data, depth.get("pretrained_model", default["depth"]["deep_depth"]["pretrained_model"]))
    flow = cfg.setdefault("deep_flow", {})
    flow["flow_net_weight"] = os.path.join(
        args.data, flow.get("flow_net_weight", default["deep_flow"]["flow_net_weight"]))
    with tempfile.TemporaryDirectory() as tmp:
        custom = os.path.join(tmp, "custom.yml")
        with open(custom, "w") as out:
            yaml.safe_dump(cfg, out)
        sys.path.insert(0, ROOT)
        sys.argv = ["run.py", "-s", args.seq, "-d", DEFAULT, "-c", custom, "--no_confirm"]
        runpy.run_path(os.path.join(ROOT, "apis/run.py"), run_name="__main__")


if __name__ == "__main__":
    main()
