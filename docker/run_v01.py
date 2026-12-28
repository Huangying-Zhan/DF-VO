"""Run the authors' release v0.1 (2019-10-03, the code of the ICRA paper) headless, for one sequence.

The method and its configuration are those of the release. Changed here: paths, seed, no window,
the two questions on the terminal are answered, and F.grid_sample keeps its PyTorch 1.1 default.
"""
import argparse
import os
import runpy
import sys
import tempfile

import cv2
import yaml

from run_dfvo import ROOT, restore_grid_sample

V01 = os.environ.get("DFVO_V01", "/opt/dfvo_v0.1")


def main():
    """Write a configuration on top of the authors' one, then run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["stereo", "mono_sc"], required=True)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=4869)
    args = parser.parse_args()

    default_file = os.path.join(V01, "options/kitti_default_configuration.yml")
    with open(default_file) as source:
        default = yaml.safe_load(source)
    with open(os.path.join(V01, "options/kitti_{}_0.yml".format(args.model))) as source:
        cfg = yaml.safe_load(source)
    cfg.update(seed=args.seed, result_dir=args.out)
    cfg["directory"] = {"gt_pose_dir": os.path.join(ROOT, "dataset/kitti_odom/gt_poses") + "/",
                        "img_seq_dir": os.path.join(args.data, "odom_data") + "/"}
    depth = cfg.setdefault("depth", {})
    depth["pretrained_model"] = os.path.join(
        args.data, depth.get("pretrained_model", default["depth"]["pretrained_model"]))
    cfg["deep_flow"] = {"flow_net_weight": os.path.join(args.data, default["deep_flow"]["flow_net_weight"])}

    restore_grid_sample()
    cv2.imshow = lambda name, image: None
    cv2.waitKey = lambda delay=0: 0
    os.chdir(V01)
    with tempfile.TemporaryDirectory() as tmp:
        custom, answers = os.path.join(tmp, "custom.yml"), os.path.join(tmp, "answers.txt")
        with open(custom, "w") as out:
            yaml.safe_dump(cfg, out)
        with open(answers, "w") as out:
            out.write("y\n0\n")  # save the result; start with frame 0
        sys.path.insert(0, V01)
        sys.argv = ["run.py", "-s", args.seq, "-d", default_file, "-c", custom]
        with open(answers) as sys.stdin:
            runpy.run_path(os.path.join(V01, "run.py"), run_name="__main__")


if __name__ == "__main__":
    main()
