"""Demo: the two DF-VO models of Table I (ICRA 2020) on KITTI odometry, compared with the paper.

By default sequence 10, with the current code and its *_icra.yml settings, and with release v0.1.
The limits were fixed before the first scored run and are the same for both. In our runs the rotation error of
the current code was above the limit (Mono-SC always, Stereo in some runs), so this part ends with FAIL.
"""
import contextlib
import io
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]

from evaluate import evaluate  # noqa: E402
from tools.evaluation.odometry.kitti_odometry import KittiEvalOdom  # noqa: E402

DATA = os.environ.get("DATA_DIR", "/data")
SEQS = os.environ.get("SEQS", "10").split()
MODELS = os.environ.get("MODELS", "stereo mono_sc").split()
SEEDS = os.environ.get("SEEDS", "4869").split()
EXT = os.environ.get("IMG_EXT", "jpg")
RELEASES = os.environ.get("RELEASE", "master v0.1").split()
EXTRA = os.environ.get("RUN_ARGS", "").split()
GT = os.path.join(ROOT, "dataset/kitti_odom/gt_poses")
KEYS = ["t_err", "r_err", "ate", "rpe_m", "rpe_deg"]
PAPER = {
    ("mono_sc", "09"): [2.47, 0.30, 11.02, 0.055, 0.037],
    ("mono_sc", "10"): [1.96, 0.31, 3.37, 0.047, 0.042],
    ("stereo", "09"): [2.61, 0.29, 10.88, 0.056, 0.037],
    ("stereo", "10"): [2.29, 0.37, 3.72, 0.047, 0.043],
}
ORB_SLAM2 = {"09": 9.30, "10": 2.57}  # t_err without loop closing, Table I
ALIGN = {"stereo": "6dof", "mono_sc": "7dof"}


def repository_metrics(folder, seq, alignment):
    """The same metrics from the repository's evaluation tool, in full precision."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        KittiEvalOdom().eval(GT, folder, alignment=alignment, seqs=[seq])
    values = dict(line.split(": ", 1) for line in text.getvalue().splitlines() if ": " in line)
    return [float(values[k]) for k in ("Translational error (%)", "Rotational error (deg/100m)",
                                       "ATE (m)", "RPE (m)", "RPE (deg)")]


def run_release(release, out_dir):
    """Run the chosen models and sequences with one version of the code; return the table and the three criteria."""
    row = "{:<28}" + "{:>9.3f}" * 5
    lines, checks = [], {"accuracy": True, "claim": True, "evaluators": True}
    for seq in SEQS:
        for model in MODELS:
            for seed in SEEDS:
                if release == "v0.1":
                    name = "v01_{}_{}".format(model, seed)
                    command = ["run_v01.py", "--model", model]
                else:
                    name = "{}_{}_{}{}".format(model, seed, EXT, "".join(EXTRA))
                    command = ["run_dfvo.py", "--ext", EXT, "--config",
                               os.path.join(ROOT, "options/examples/kitti_{}_train_icra.yml".format(model))] + EXTRA
                folder = os.path.join(out_dir, name)
                os.makedirs(folder, exist_ok=True)
                print("[demo] sequence {} {}".format(seq, name), flush=True)
                subprocess.check_call([sys.executable, os.path.join(HERE, command[0])] + command[1:]
                                      + ["--seq", seq, "--data", DATA, "--out", folder, "--seed", seed])
                mine = evaluate(os.path.join(folder, seq + ".txt"), os.path.join(GT, seq + ".txt"), ALIGN[model])
                ours = [mine[k] for k in KEYS]
                repo = repository_metrics(folder, seq, ALIGN[model])
                paper = PAPER[model, seq]
                accurate = (ours[0] <= paper[0] + 0.5 and ours[1] <= paper[1] + 0.1
                            and ours[2] <= 1.3 * paper[2] and ours[3] <= 1.2 * paper[3]
                            and ours[4] <= 1.2 * paper[4])
                claim = ours[0] < ORB_SLAM2[seq]
                agree = all(abs(a - b) <= 0.01 * a for a, b in zip(ours, repo))
                for key, value in zip(("accuracy", "claim", "evaluators"), (accurate, claim, agree)):
                    checks[key] = checks[key] and value
                lines += [row.format("{} {}".format(seq, name), *ours)
                          + "  scale {:.4f}, {} frames".format(mine["scale"], mine["frames"]),
                          row.format("   repository evaluator", *repo),
                          row.format("   paper, Table I", *paper)
                          + "  accuracy {} claim {} evaluators {}".format(accurate, claim, agree)]
                print("\n".join(lines[-3:]), flush=True)
    return lines, checks


def main():
    """Run, evaluate, compare."""
    out_dir = os.environ.get("OUT_DIR") or ("/out" if os.access("/out", os.W_OK) else tempfile.mkdtemp())
    results = [(release,) + run_release(release, out_dir) for release in RELEASES]
    verdict = {True: "PASS", False: "FAIL"}
    names = {"master": "current code, *_icra.yml", "v0.1": "release v0.1"}
    print("\n{:<28}{:>9}{:>9}{:>9}{:>9}{:>9}".format("sequence, run", "t_err %", "r_err", "ATE m", "RPE m", "RPE deg"))
    for _, lines, _ in results:
        print("\n".join(lines))
    print("\nC1 accuracy: translation error <= paper + 0.5, rotation error <= paper + 0.1, ATE <= 1.3 x, RPE <= 1.2 x paper")
    print("C2 claim: translation error below ORB-SLAM2 without loop closing\nC3 evaluators: ours and the repository's within 1 %")
    for release, _, checks in results:
        print("[demo] {:<26} C1 {}  C2 {}  C3 {}  RESULT: {}".format(
            names.get(release, release), *[verdict[checks[k]] for k in ("accuracy", "claim", "evaluators")],
            verdict[all(checks.values())]))
    return 0 if all(all(checks.values()) for _, _, checks in results) else 1


if __name__ == "__main__":
    sys.exit(main())
