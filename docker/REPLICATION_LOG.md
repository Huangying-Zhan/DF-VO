---
venue: ICRA
year: 2020
repo: Huangying-Zhan__DF-VO
url: https://github.com/Huangying-Zhan/DF-VO
commit: 50e6ffa
paper: "Visual Odometry Revisited: What Should Be Learnt?"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/fetch_data.py, docker/run_dfvo.py, docker/run_v01.py, docker/run_demo.py, docker/evaluate.py
base_image: nvidia/cuda:11.0.3-runtime-ubuntu18.04
gpu_required: "yes"
data: "downloaded: KITTI odometry 09 and 10 from the raw data server (2.3 GB, left colour images only), authors' weights and trajectories (442 MB)"
demo: runs both models of Table I on KITTI 10 and 09, evaluates with two evaluators and compares with the paper
run_command: "docker build -t dfvo:demo . && docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD/data:/data:ro -v $PWD/out:/out dfvo:demo"
result: partial
result_detail: "Fixed criterion not met with the current ICRA settings: rotation error above the limit in 2 of 4 cells (Mono-SC 10: 0.782, paper 0.31; Stereo 09: 0.422, paper 0.29); translation error 1.91 to 2.49 %, paper 1.96 to 2.61 %. Release v0.1, run afterwards, is within all accuracy limits: translation error 2.19/1.98/2.61/2.44 %, paper 2.29/1.96/2.61/2.47 %"
fixes: "PyTorch 1.7.1 and CUDA 11.0 instead of 1.1 and 9.0; old default of grid_sample restored (align_corners=True); CuPy 7.8 instead of 6.0; fastrlock pinned; no window; sequences 09 and 10 made from the KITTI raw data"
image_size: 5.7 GB
build_minutes: 8
work_minutes: 220
date: "2026-12-28"
---

## Summary

DF-VO estimates the motion of one camera from two pretrained networks (depth and optical flow) and classic geometry.
Both models of Table I were run with the authors' weights on KITTI odometry sequences 10 and 09. Nothing was trained.

- **Current code, ICRA settings (scored).** The criterion fixed in advance is **not met**. The translation error is about as good as
  in the paper, but the rotation error is too high in two of the four cases (0.782 instead of 0.31, and 0.422 instead of 0.29).
- **Release v0.1 (October 2019), the code of the paper (after the scored runs).** It is within the accuracy limits in all four cases
  and close to the paper: translation error 2.19, 1.98, 2.61 and 2.44 % (paper 2.29, 1.96, 2.61 and 2.47 %).
- **Two causes in the current settings.** `kitti_mono_sc_train_icra.yml` lacks `max_depth: 200`, which the authors use elsewhere for this
  model; with it, the rotation error on sequence 10 falls from 0.782 to 0.523. The `*_icra.yml` files also use the selection rules of the 2021 report, not those of the ICRA paper.
- **PyTorch above 1.2.** Without a small fix the trajectory is useless (translation error 81 % instead of 1.9 %).

## Repository

- Python. `apis/run.py` runs a sequence, `tools/evaluation/odometry` evaluates it. No Docker files, no tests, no ROS.
- Weights, the authors' trajectories and the ground truth of 00 to 10 are public. The trajectories are dated 3 October 2019, the day of release v0.1.
- Licences: MIT for the code (some file headers of release v0.1 mention non-commercial use only), CC BY-NC-SA 3.0 for the KITTI data.

## Steps

1. **Evaluator.** An independent evaluator was written (`docker/evaluate.py`) and run on the authors' trajectories of all 11
   sequences and both models. It gives Table I (equal after rounding, except for differences of up to 0.001 degrees in the RPE).
2. **Criterion**, written before the first scored run and not changed. In each of the four cells: translation error at most 0.5 points above the paper,
   rotation error at most 0.1 above, ATE at most 1.3 times, both RPE at most 1.2 times the paper (C1); translation error below ORB-SLAM2 without loop closing (C2);
   both evaluators within 1 % (C3). One run per cell with the authors' seed 4869, because the paper gives no number of runs.
3. **Image.** Python 3.6 with the original OpenCV, NumPy, SciPy and scikit-learn. PyTorch 1.1 with CUDA 9 does not support the RTX 3090, so PyTorch 1.7.1 and CUDA 11.0 are used.
   - `fastrlock` tried to compile and there is no compiler: pinned to 0.8, which has a wheel.
   - `module 'cupy' has no attribute 'util'`: CuPy 8.6 replaced by 7.8.
4. **PyTorch.** `F.grid_sample` changed its default in version 1.3 (`align_corners`). `docker/run_dfvo.py` restores the old one. The effect is shown below.
5. **Data without an account.** The odometry download page needs an account, so it was not used. Sequences 09 and 10 are frames 0 to 1590 of raw drive
   2011_09_30_0033 and 0 to 1200 of 0034. Only the left colour images were read from the zip files (2.3 GB instead of 11.6 GB).
   `calib.txt` was written from the raw calibration and has the same values as the official one (compared with sequence 05, same camera). The models need no right images.
6. **Image format.** The current configuration asks for JPG and does not say how to make them. The conversion documented by monodepth2 was used
   (ImageMagick, quality 92). Release v0.1 reads the original PNG.
7. **Scored runs**, then a search for the cause of the failure, then the runs with v0.1.

## Result

Translation error in %, rotation error in degrees per 100 m. Mono-SC is aligned with scale (7DoF), Stereo without (6DoF), as in the paper.

### Scored runs: current code, ICRA settings, seed 4869, JPG

| Model, sequence | | Translation | Rotation | ATE (m) | RPE (m) | RPE (deg) | C1 |
|---|---|---|---|---|---|---|---|
| Stereo, 10 | ours | 1.91 | 0.448 | 3.33 | 0.041 | 0.043 | pass |
| | paper | 2.29 | 0.37 | 3.72 | 0.047 | 0.043 | |
| Mono-SC, 10 | ours | 2.16 | **0.782** | 3.38 | 0.042 | 0.047 | **fail** |
| | paper | 1.96 | 0.31 | 3.37 | 0.047 | 0.042 | |
| Stereo, 09 | ours | 2.49 | **0.422** | 10.51 | 0.049 | 0.037 | **fail** |
| | paper | 2.61 | 0.29 | 10.88 | 0.056 | 0.037 | |
| Mono-SC, 09 | ours | 2.40 | 0.365 | 9.61 | 0.049 | 0.037 | pass |
| | paper | 2.47 | 0.30 | 11.02 | 0.055 | 0.037 | |

- **C1 accuracy: fail.** Two rotation errors are above the limit (0.41 and 0.39). All other values are within it.
- **C2 less translation error than ORB-SLAM2 without loop closing** (9.30 on 09, 2.57 on 10): **pass** in all four.
- **C3 evaluators: fail, by a detail.** On sequence 09 the RPE in degrees differs by 1.1 and 1.2 %, which is 0.0004 degrees. The repository
  computes the angle with an arccosine, which is imprecise for very small angles; ours uses the arctangent. On sequence 10 the difference is 0.5 %. The other four metrics agree within 0.01 %.
- **`[demo] RESULT: FAIL`**

### Release v0.1 (after the scored runs, own settings of the release, PNG)

| Model, sequence | | Translation | Rotation | ATE (m) | RPE (m) | RPE (deg) |
|---|---|---|---|---|---|---|
| Stereo, 10 | seed 4869 | 2.19 | 0.323 | 3.84 | 0.046 | 0.042 |
| | seed 1 | 2.28 | 0.340 | 3.69 | 0.046 | 0.042 |
| | paper | 2.29 | 0.37 | 3.72 | 0.047 | 0.043 |
| Mono-SC, 10 | seed 4869 | 1.98 | 0.345 | 3.45 | 0.048 | 0.043 |
| | seed 1 | 2.04 | 0.339 | 3.74 | 0.047 | 0.043 |
| | paper | 1.96 | 0.31 | 3.37 | 0.047 | 0.042 |
| Stereo, 09 | seed 4869 | 2.61 | 0.341 | 11.41 | 0.054 | 0.038 |
| | paper | 2.61 | 0.29 | 10.88 | 0.056 | 0.037 |
| Mono-SC, 09 | seed 4869 | 2.44 | 0.296 | 10.81 | 0.054 | 0.037 |
| | paper | 2.47 | 0.30 | 11.02 | 0.055 | 0.037 |

All are within the limits of C1 and C2. C3 fails on sequence 09 for the reason given above, so the demo prints FAIL there and PASS on sequence 10.

### Second seed with the current settings (sequence 10, not scored)

Stereo 2.06 % and 0.480, Mono-SC 2.05 % and 0.733. So the high rotation error of Mono-SC is not a matter of one seed.

### Why the current settings differ (sequence 10)

| Mono-SC, seed 4869 | Rotation error (deg/100 m) | RPE (deg), steps below 0.3 m | RPE (deg), 0.3 to 0.6 m | RPE (deg), above 0.6 m |
|---|---|---|---|---|
| Current code, as shipped (`max_depth` 50) | 0.782 | 0.057 | 0.036 | 0.047 |
| Current code, `max_depth` 200 | 0.523 | 0.030 | 0.036 | 0.047 |
| Release v0.1 (`max_depth` 200) | 0.345 | 0.027 | 0.037 | 0.046 |
| Authors' trajectory | 0.309 | 0.027 | 0.038 | 0.046 |

- **Depth limit.** The depth of the Mono-SC model is about 5 times too large (fitted scale 0.20). A limit of 50 therefore discards everything beyond about 10 m.
  The code multiplies the network output by 5.4, the factor of the stereo-trained model, also for Mono-SC. That is probably where the factor of 5 comes from.
  Release v0.1 and the current `ablation_depth_mono_sc.yml` set 200; `kitti_mono_sc_train_icra.yml` and `kitti_mono_sc_train_extend.yml` do not. Only slow frames suffer.
  These are the frames where the program falls back to PnP, which needs the depth (checked later, see the extra runs below).
- **Selection rules.** The paper (Section III) uses the essential matrix when the mean flow is above 5 pixels, and the best N matches of the
  whole image. The current code uses the GRIC test and the best matches of each image cell, both from the 2021 report.
  With the paper's two rules in the current code (`--paper-selection`), Stereo on sequence 10 has the rotation error of the paper (0.373) but a worse translation error (3.16). So
  the remaining difference to v0.1 lies in more than these two rules. v0.1 also fits the scale differently.

### PyTorch default

| Stereo, sequence 10 | Translation error | Rotation error | ATE (m) |
|---|---|---|---|
| `align_corners=True` (PyTorch 1.1) | 1.91 | 0.448 | 3.33 |
| Default of PyTorch 1.7 | 80.8 | 44.8 | 201 |

This matches issue 13 of the repository, where another user reports the same cure.

### Against the authors' trajectories, frame by frame

| Run | Rotation between frames, median difference (deg) | Step length, median ratio | Whole path after alignment, RMS (m) |
|---|---|---|---|
| v0.1 Stereo, 10 | 0.021 | 1.001 | 0.80 |
| v0.1 Mono-SC, 10 | 0.022 | 1.001 | 2.75 |
| v0.1 Stereo, 09 | 0.023 | 1.000 | 1.28 |
| v0.1 Mono-SC, 09 | 0.023 | 1.000 | 4.58 |
| Current Stereo, 10 | 0.024 | 0.998 | 1.18 |
| Current Mono-SC, 10 | 0.024 | 0.995 | 13.06 |
| Current Stereo, 09 | 0.024 | 1.002 | 1.99 |
| Current Mono-SC, 09 | 0.024 | 0.995 | 15.71 |

The paths are not identical because RANSAC, library versions and the GPU differ. The authors' path is 920 m (10) and 1705 m (09) long.

### Comparison with the 2021 report (found while preparing the pull request)

`kitti_stereo_train_icra.yml` and `ablation_img_res_full.yml` have the same settings. Row "Full" of the ablation study in the 2021 report
(Table 3, arXiv 2103.00933) gives the authors' own numbers for them. They agree with the scored Stereo runs:

| Stereo, current code | Translation error, 09 | Rotation error, 09 | Translation error, 10 | Rotation error, 10 |
|---|---|---|---|---|
| Scored runs | 2.49 | 0.422 | 1.91 | 0.448 |
| 2021 report, Table 3, "Full" | 2.38 | 0.37 | 2.00 | 0.40 |

So the higher rotation error of Stereo belongs mostly to these settings. The report has no such row for Mono-SC. The verdict does not change.

### Extra runs of Mono-SC with `max_depth: 200` (not scored)

| Mono-SC, current code | Translation | Rotation | ATE (m) | RPE (m) |
|---|---|---|---|---|
| Sequence 10, limit 50, three runs | 2.16, 2.05, 2.12 | 0.782, 0.733, 0.766 | 3.38, 3.25, 3.33 | 0.042, 0.042, 0.042 |
| Sequence 10, limit 200, two runs | 2.25, 2.14 | 0.523, 0.542 | 3.54, 3.48 | 0.044, 0.044 |
| Sequence 09, limit 50, one run | 2.40 | 0.365 | 9.61 | 0.049 |
| Sequence 09, limit 200, one run | 2.88 | 0.371 | 11.77 | 0.055 |

- **The limit matters where PnP is used.** In one run with 200 the frames that use PnP were recorded. On sequence 10 these are 100 of 1200, 99 of them among the
  161 slow ones (below 0.3 m per frame). In exactly these frames the mean rotation error per frame is 0.074 to 0.078 degrees with 50, and 0.032 to 0.035 with 200
  (v0.1: 0.026). In all other frames it is 0.044 in every run.
- **Sequence 09 never used PnP.** The rotation error stays the same there, and the translation error was higher with 200 (one run each, so this may be chance).
- **With 200 the rotation error on sequence 10 is still above the limit** of the criterion (0.41).
- **`grid_sample`.** Only two calls are reached in these runs: `lite_flow_net.py` line 28 and `deep_flow.py` line 183 (14 and 1 per frame).

## How to reproduce

These are the commands of the scored runs. For the scripts of this branch see the header of the `Dockerfile`.

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Huangying-Zhan__DF-VO.git
cd Huangying-Zhan__DF-VO
docker build -t dfvo:demo .
mkdir -p data out
# weights, trajectories and images (about 2.8 GB)
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD/data:/data dfvo:demo python3 docker/fetch_data.py
# scored runs, about 50 minutes on an RTX 3090 with 3 CPU cores
docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD/data:/data:ro -v $PWD/out:/out dfvo:demo
# the code of the paper: add
#   -e RELEASE=v0.1
# one sequence, one model, another seed: add
#   -e SEQS=10 -e MODELS=mono_sc -e SEEDS=1
# the other tests: add one of
#   -e "RUN_ARGS=--max-depth 200"   -e RUN_ARGS=--paper-selection   -e RUN_ARGS=--new-grid-sample
```

## Limitations / notes

- **Result.** `partial`, because the criterion fixed in advance failed. The agreement of release v0.1 was found afterwards.
- **Sequences.** Only 09 and 10, the two that were not used for training. 00 to 08 were not run.
- **Software.** PyTorch, CuPy and CUDA are newer than the authors'. OpenCV, NumPy, SciPy and scikit-learn are the original versions.
- **JPG.** How the authors made their JPG images is not known. The current settings were not run with PNG images.
- **Not explained.** Release v0.1 and the current code differ in more than the two causes named above. What makes up the rest of the rotation error was not separated.
- **Few runs.** Runs with the same seed differ (about 0.05 in the rotation error of the current code), and most cells were run once.
- **Not run.** Online fine-tuning (2021 report) and training.
- **GPU.** An NVIDIA GPU is needed: the correlation layer exists only in CUDA. Memory in use was about 4 GB and the speed about 2 frames per second.
  The GPU was shared with other jobs. Containers ran with `--cpus=3 --memory=24g`.
- **Downloads.** The server for the raw data needs no account.

## Test of this branch

Built without cache from a fresh clone of this branch (6 minutes) and run with the default command on an RTX 3090 with 2 CPU cores (52 minutes).
New in this branch: the demo runs sequence 10 with the current code and with release v0.1 and prints each criterion for both; the
download script fetches sequence 10 only, and both sequences with `-e SEQS="10 09"`; `.dockerignore`. The criterion is the same.

| Sequence 10, seed 4869 | Translation | Rotation | ATE (m) | RPE (m) | RPE (deg) | C1 | C2 | C3 |
|---|---|---|---|---|---|---|---|---|
| Current code, Stereo | 2.06 | **0.504** | 3.66 | 0.041 | 0.043 | **fail** | pass | pass |
| Current code, Mono-SC | 2.12 | **0.766** | 3.33 | 0.042 | 0.047 | **fail** | pass | pass |
| v0.1, Stereo | 2.20 | 0.327 | 3.56 | 0.045 | 0.042 | pass | pass | pass |
| v0.1, Mono-SC | 1.97 | 0.318 | 3.59 | 0.047 | 0.042 | pass | pass | pass |

`RESULT: FAIL` for the current code, `RESULT: PASS` for release v0.1.

**Runs with the same seed are not identical.** Package versions, configuration and seed were the same as in the scored runs, but the
trajectories separate from the second frame on. Stereo on sequence 10 had 0.448 in the scored run (pass) and 0.504 here (above the limit of 0.47), with
seed 1 it had 0.480. The pass of this cell was therefore partly luck. Mono-SC had 0.782, 0.733 and 0.766, always far above its limit of 0.41.

## Reviewer note (2026-12-28)

- All five errors of the 15 trajectories were computed again with separate code: equal to the tables to the last digit. The authors' trajectories give Table I for sequences 09 and 10.
- Confirmed in the source: release v0.1 sets `max_depth: 200` for the Mono-SC model, the current `kitti_mono_sc_train_icra.yml` does not set it (default 50). The criterion is older than the first scored run.
- `partial` stays: the preset criterion failed with the current code. The good agreement of release v0.1 was found afterwards.
