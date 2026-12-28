"""Independent KITTI odometry evaluator (does not use the repository's own one).

Metrics of Table I of the ICRA 2020 paper: t_err (%), r_err (deg/100 m), ATE (m),
RPE (m) and RPE (deg). Trajectories are first expressed relative to their first
pose, then aligned to the ground truth with a 6DoF or 7DoF least-squares fit.
"""
import argparse
import json

import numpy as np

LENGTHS = range(100, 900, 100)


def load(path):
    """Read a KITTI pose file, with or without a leading frame index."""
    raw = np.loadtxt(path)
    index = np.arange(len(raw))
    if raw.shape[1] == 13:
        index, raw = raw[:, 0].astype(int), raw[:, 1:]
    poses = np.tile(np.eye(4), (len(raw), 1, 1))
    poses[:, :3] = raw.reshape(-1, 3, 4)
    return index, poses


def inverse(poses):
    """Inverse of rigid transforms, with a true matrix inverse as in the devkit."""
    return np.linalg.inv(poses)


def align(pred, ref, with_scale):
    """Similarity (or rigid) transform that maps pred points on ref points (Horn/Umeyama)."""
    mean_p, mean_r = pred.mean(0), ref.mean(0)
    cross = (ref - mean_r).T @ (pred - mean_p)
    u, sing, vt = np.linalg.svd(cross)
    sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rot = u @ sign @ vt
    scale = np.trace(np.diag(sing) @ sign) / np.sum((pred - mean_p) ** 2) if with_scale else 1.0
    return rot, mean_r - scale * rot @ mean_p, scale


def angle(poses):
    """Rotation angle in degrees; atan2 form, accurate for small angles."""
    rot = poses[..., :3, :3]
    axis = np.stack([rot[..., 2, 1] - rot[..., 1, 2],
                     rot[..., 0, 2] - rot[..., 2, 0],
                     rot[..., 1, 0] - rot[..., 0, 1]], -1)
    return np.degrees(np.arctan2(np.linalg.norm(axis, axis=-1),
                                 np.trace(rot, axis1=-2, axis2=-1) - 1))


def evaluate(pred_file, gt_file, alignment):
    """Return the five metrics and the fitted scale."""
    index, pred = load(pred_file)
    _, ref = load(gt_file)
    ref = ref[index]
    pred, ref = inverse(pred[0]) @ pred, inverse(ref[0]) @ ref
    rot, trans, scale = align(pred[:, :3, 3], ref[:, :3, 3], alignment == "7dof")
    pred[:, :3, 3] = scale * pred[:, :3, 3] @ rot.T + trans
    pred[:, :3, :3] = rot @ pred[:, :3, :3]

    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ref[:, :3, 3], axis=0), axis=1))]
    t_seg, r_seg = [], []
    for first in range(0, len(ref), 10):
        for length in LENGTHS:
            last = np.searchsorted(dist, dist[first] + length, side="right")
            if last >= len(ref):
                continue
            err = inverse(inverse(pred[first]) @ pred[last]) @ inverse(ref[first]) @ ref[last]
            t_seg.append(100 * np.linalg.norm(err[:3, 3]) / length)
            r_seg.append(100 * angle(err) / length)
    step_p = inverse(pred[:-1]) @ pred[1:]
    step_r = inverse(ref[:-1]) @ ref[1:]
    rel = inverse(step_r) @ step_p
    return {
        "frames": int(len(ref)),
        "t_err": float(np.mean(t_seg)),
        "r_err": float(np.mean(r_seg)),
        "ate": float(np.sqrt(np.mean(np.sum((pred[:, :3, 3] - ref[:, :3, 3]) ** 2, axis=1)))),
        "rpe_m": float(np.linalg.norm(rel[:, :3, 3], axis=1).mean()),
        "rpe_deg": float(angle(rel).mean()),
        "scale": float(scale),
    }


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pred")
    parser.add_argument("gt")
    parser.add_argument("--align", choices=["6dof", "7dof"], default="6dof")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.pred, args.gt, args.align)))


if __name__ == "__main__":
    main()
