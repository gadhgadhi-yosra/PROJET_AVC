"""Kaggle CPU kernel: nnU-Net fingerprint + default plans + 3d_fullres preprocessing of Dataset601_ATLAS3.
Input: the flat raw dataset uploaded by run.py (imagesTr__*.nii.gz, labelsTr__*, imagesTs__*, labelsTs__*,
dataset.json, splits_final.json, split.csv). Output (/kaggle/working/nnUNet_preprocessed) is reused by every
training kernel, so this runs once and uses no GPU quota."""
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# The real kernel embedded labelsTr/r019s006.nii.gz here as base64 (Kaggle lost it when unpacking the
# upload). Removed from the repository: ATLAS data must not be redistributed. run.py re-embeds it at push time.
EXTRA_FILES = {}
DATASET = "Dataset601_ATLAS3"
ROOT = Path("/tmp/nnunet")
RAW = ROOT / "nnUNet_raw" / DATASET
PREP = Path("/kaggle/working/nnUNet_preprocessed")
ENV = dict(os.environ, nnUNet_raw=str(ROOT / "nnUNet_raw"), nnUNet_preprocessed=str(PREP),
           nnUNet_results=str(ROOT / "nnUNet_results"), PYTHONUNBUFFERED="1")


def sh(*cmd, **kw):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def find_raw_dir():
    hits = glob.glob("/kaggle/input/**/split.csv", recursive=True)
    for h in hits:
        if os.path.exists(os.path.join(os.path.dirname(h), "dataset.json")):
            return Path(h).parent
    raise FileNotFoundError(f"raw dataset not found under /kaggle/input: {hits}")


def raw_files(src):
    """The scans were uploaded as raw_NN.zip; Kaggle normally unpacks them (into folders), else unpack here."""
    import zipfile
    dirs = [src]
    zips = sorted(src.rglob("*.zip"))
    if zips:
        out = Path("/tmp/raw_flat")
        out.mkdir(parents=True, exist_ok=True)
        for z in zips:
            zipfile.ZipFile(z).extractall(out)
        dirs.append(out)
    files = [f for d in dirs for f in d.rglob("*__*.nii*")]
    print(f"raw files: {len(files)} ({len(zips)} zips unpacked here)", flush=True)
    return files


def _gz(job):
    import gzip
    with open(job[0], "rb") as a, gzip.open(job[1], "wb", compresslevel=1) as b:
        shutil.copyfileobj(a, b, 1 << 22)


def rebuild_raw(src):
    """Upload -> nnU-Net folder layout. Kaggle unpacks the zips AND gunzips the scans (x.nii.gz -> x.nii):
    .nii.gz files are symlinked (the input mount is read-only), .nii files are gzipped again so that every
    name matches dataset.json's file_ending."""
    n, jobs = 0, []
    for f in raw_files(src):
        sub, name = f.name.split("__", 1)
        d = RAW / sub
        d.mkdir(parents=True, exist_ok=True)
        if name.endswith(".nii"):
            jobs.append((str(f), str(d / (name + ".gz"))))
        else:
            os.symlink(f, d / name)
        n += 1
    if jobs:
        from multiprocessing import Pool
        t = time.time()
        with Pool(4) as p:
            p.map(_gz, jobs, chunksize=8)
        print(f"{len(jobs)} .nii files gzipped in {(time.time() - t) / 60:.1f} min", flush=True)
    import base64
    for flat, b64 in EXTRA_FILES.items():  # files Kaggle lost when unpacking the upload
        sub, name = flat.split("__", 1)
        (RAW / sub / name).write_bytes(base64.b64decode(b64))
        n += 1
        print("restored from the kernel:", flat, flush=True)
    shutil.copy(src / "dataset.json", RAW / "dataset.json")
    print(f"raw dataset rebuilt: {n} files ->", {d.name: len(list(d.iterdir())) for d in RAW.iterdir() if d.is_dir()})


def main():
    t0 = time.time()
    sh(sys.executable, "-m", "pip", "install", "-q", "nnunetv2==2.8.1")
    src = find_raw_dir()
    rebuild_raw(src)
    (PREP / DATASET).mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "splits_final.json", PREP / DATASET / "splits_final.json")
    shutil.copy(src / "split.csv", PREP / "split.csv")
    sh("nnUNetv2_plan_and_preprocess", "-d", "601", "-c", "3d_fullres", "-np", "4", "-npfp", "4",
       "--verify_dataset_integrity", env=ENV)
    n = len(list((PREP / DATASET / "nnUNetPlans_3d_fullres").glob("*.b2nd")))
    size = sum(f.stat().st_size for f in PREP.rglob("*") if f.is_file()) / 2**30
    print(f"DONE: {n} arrays, {size:.1f} GB, {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
