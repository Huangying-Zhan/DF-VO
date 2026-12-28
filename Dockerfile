# DF-VO (ICRA 2020, "Visual Odometry Revisited: What Should Be Learnt?") - inference on KITTI odometry 09 and 10.
#
# Build (from the repository root):
#   docker build -t dfvo:demo .
#
# Fetch once: the authors' weights and trajectories (Dropbox) and the colour left images of KITTI raw drive 0034,
# which is odometry sequence 10 (public server, CC BY-NC-SA 3.0). -e SEQS="10 09" also fetches sequence 09:
#   mkdir -p data out
#   docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD/data:/data dfvo:demo python3 docker/fetch_data.py
#
# Demo (NVIDIA GPU needed): both models of Table I on sequence 10, with the current code and with release v0.1:
#   docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD/data:/data:ro -v $PWD/out:/out dfvo:demo
#   options: -e SEQS="10 09" -e MODELS="stereo" -e SEEDS="4869 1" -e IMG_EXT=png
#            -e RELEASE=v0.1 or -e RELEASE=master   (only one of the two versions)
#            -e "RUN_ARGS=--max-depth 200"   (current code: the depth limit of v0.1 for Mono-SC)
#            -e RUN_ARGS=--paper-selection   (current code: selection rules of the ICRA paper)
#
# The image holds the repository's own files (current code, release v0.1, ground-truth poses), no images and no
# weights. Some of these files come from other projects and are for non-commercial use only (see their headers).
#
# The original environment (CUDA 9.0, PyTorch 1.1) does not support recent GPUs. This image keeps Python 3.6 and
# the original OpenCV, NumPy, SciPy and scikit-learn, and moves only PyTorch and CuPy to CUDA 11.0.
FROM nvidia/cuda:11.0.3-runtime-ubuntu18.04

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-setuptools ca-certificates imagemagick curl \
        libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir pip==21.3.1 \
    && python3 -m pip install --no-cache-dir \
        torch==1.7.1+cu110 torchvision==0.8.2+cu110 -f https://download.pytorch.org/whl/torch_stable.html
RUN python3 -m pip install --no-cache-dir \
        cupy-cuda110==7.8.0 fastrlock==0.8 numpy==1.16.2 scipy==1.2.1 scikit-learn==0.20.3 opencv-python==3.4.3.18 \
        matplotlib==3.0.3 pillow==6.0.0 PyYAML==5.1 easydict==1.9 tqdm==4.32.2 \
        colour-demosaicing==0.1.5 colour-science==0.3.15

# The authors' release v0.1 (October 2019), from which the published trajectories come.
RUN mkdir /opt/dfvo_v0.1 \
    && curl -sSL --fail --retry 5 https://github.com/Huangying-Zhan/DF-VO/archive/363a3f7faf3244988a060c8089ce0d1b01c822fd.tar.gz \
    | tar xz -C /opt/dfvo_v0.1 --strip-components=1

WORKDIR /opt/dfvo
COPY apis apis
COPY libs libs
COPY options options
COPY tools tools
COPY dataset dataset
COPY docker docker

RUN useradd -m -u 1000 dfvo && mkdir -p /data /out && chown dfvo /data /out
USER dfvo
CMD ["python3", "docker/run_demo.py"]
