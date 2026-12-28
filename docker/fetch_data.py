"""Fetch the authors' weights and KITTI odometry sequence 10 (-e SEQS="10 09" for both), without an account.

Sequences 09 and 10 are frames 0-1590 of KITTI raw drive 2011_09_30_drive_0033 and
frames 0-1200 of 2011_09_30_drive_0034 (mapping in the odometry devkit). Only image_02
is read from the zip files, with HTTP range requests. Existing files are kept.

Result under DATA_DIR (default /data):
  model_zoo/, result/                  the authors' package
  odom_data/NN/{calib.txt,image_2}     PNG images as distributed
  odom_data_jpg/NN/{calib.txt,image_2} JPG copies (the extension in the default configuration)
"""
import io
import os
import subprocess
import tempfile
import zipfile
import zlib

DATA = os.environ.get("DATA_DIR", "/data")
SEQS = os.environ.get("SEQS", "10").split()
MODELS_URL = "https://www.dropbox.com/sh/9by21564eb0xloh/AABHFMlWd_ja14c5wU4R1KUua?dl=1"
KITTI = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
DATE = "2011_09_30"
DRIVES = {"09": ("0033", 1591), "10": ("0034", 1201)}


def curl(url, target, byte_range=None):
    """Download url to target; resume a partial file."""
    for _ in range(20):
        have = os.path.getsize(target) if os.path.exists(target) else 0
        command = ["curl", "-sSL", "--fail", "--speed-limit", "10000", "--speed-time", "60"]
        if byte_range is not None:
            first, last = byte_range
            if first + have > last:
                return
            command += ["-r", "{}-{}".format(first + have, last)]
        with open(target, "ab" if byte_range is not None else "wb") as out:
            if subprocess.call(command + [url], stdout=out) == 0:
                return
    raise RuntimeError("download failed: " + url)


class RemoteFile(io.RawIOBase):
    """Seekable view of a remote file, enough for zipfile to read the directory."""

    def __init__(self, url):
        super().__init__()
        self.url, self.pos = url, 0
        head = subprocess.check_output(["curl", "-sSI", "--fail", url]).decode().lower()
        self.size = int(head.split("content-length:")[1].split()[0])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + {0: 0, 1: self.pos, 2: self.size}[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size or not buffer:
            return 0
        last = min(self.pos + len(buffer), self.size) - 1
        data = subprocess.check_output(
            ["curl", "-sS", "--fail", "-r", "{}-{}".format(self.pos, last), self.url])
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_images(url, target, count):
    """Extract image_02 frames 0..count-1 as 000000.png ..."""
    archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(url), 1 << 20))
    entries = {os.path.basename(i.filename): i for i in archive.infolist() if "/image_02/data/" in i.filename}
    wanted = [entries["{:010d}.png".format(i)] for i in range(count)]
    offsets = sorted([i.header_offset for i in archive.infolist()] + [archive.start_dir])
    first = min(i.header_offset for i in wanted)
    end = min(o for o in offsets if o > max(i.header_offset for i in wanted))
    part = os.path.join(target, "part.bin")
    print("  {} images, {:.2f} GB".format(count, (end - first) / 1e9), flush=True)
    curl(url, part, (first, end - 1))
    with open(part, "rb") as source:
        for number, info in enumerate(wanted):
            source.seek(info.header_offset - first)
            header = source.read(30)
            source.seek(int.from_bytes(header[26:28], "little") + int.from_bytes(header[28:30], "little"), 1)
            data = source.read(info.compress_size)
            if info.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(data, -15)
            if zlib.crc32(data) != info.CRC:
                raise RuntimeError("bad checksum: " + info.filename)
            with open(os.path.join(target, "{:06d}.png".format(number)), "wb") as out:
                out.write(data)
    os.remove(part)


def write_calibration(raw_text, target):
    """Rectified projection matrices of the raw data, in the format of the odometry benchmark."""
    rows = dict(line.split(":", 1) for line in raw_text.splitlines() if ":" in line)
    with open(target, "w") as out:
        for camera in range(4):
            out.write("P{}:{}\n".format(camera, rows["P_rect_0{}".format(camera)]))


def main():
    """Fetch whatever is missing."""
    if not os.path.isdir(os.path.join(DATA, "model_zoo")):
        print("weights and trajectories of the authors (442 MB)", flush=True)
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            curl(MODELS_URL, os.path.join(tmp, "models.zip"))
            with zipfile.ZipFile(os.path.join(tmp, "models.zip")) as archive:
                for name in archive.namelist():
                    if name.startswith(("model_zoo/", "result/")):
                        archive.extract(name, DATA)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        curl("{}/{}_calib.zip".format(KITTI, DATE), os.path.join(tmp, "calib.zip"))
        with zipfile.ZipFile(os.path.join(tmp, "calib.zip")) as archive:
            calibration = archive.read(DATE + "/calib_cam_to_cam.txt").decode()

    for seq in SEQS:
        drive, count = DRIVES[seq]
        png = os.path.join(DATA, "odom_data", seq, "image_2")
        jpg = os.path.join(DATA, "odom_data_jpg", seq, "image_2")
        os.makedirs(png, exist_ok=True)
        os.makedirs(jpg, exist_ok=True)
        for folder in (png, jpg):
            write_calibration(calibration, os.path.join(os.path.dirname(folder), "calib.txt"))
        if len([f for f in os.listdir(png) if f.endswith(".png")]) != count:
            print("sequence {} (drive {})".format(seq, drive), flush=True)
            name = "{}_drive_{}".format(DATE, drive)
            fetch_images("{}/{}/{}_sync.zip".format(KITTI, name, name), png, count)
        # The conversion that monodepth2 documents for KITTI.
        for i in range(count):
            target = os.path.join(jpg, "{:06d}.jpg".format(i))
            if not os.path.exists(target):
                subprocess.check_call(["convert", "-quality", "92", "-sampling-factor", "2x2,1x1,1x1",
                                       os.path.join(png, "{:06d}.png".format(i)), target])
        print("sequence {} ready: {} frames".format(seq, count), flush=True)


if __name__ == "__main__":
    main()
