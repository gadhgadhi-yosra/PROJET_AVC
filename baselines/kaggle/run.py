"""Train nnU-Net on Kaggle GPUs from this laptop, fully through the Kaggle API. From nnunet/:

    python kaggle/run.py upload-data              # once: raw dataset as ~25 zips (~4.6 GB) -> Kaggle dataset
    python kaggle/run.py preprocess               # once: CPU kernel, fingerprint + 3d_fullres arrays (no GPU quota)
    python kaggle/run.py train NAME [--epochs N --hours H --lr LR --iters N --tta 0/1 --ood-limit N
                                     --resume-from KERNEL_SLUG --gpu-memory-target GB --batch-size N]
    python kaggle/run.py status [NAME]            # one-line kernel status
    python kaggle/run.py watch NAME [--every MIN] # poll until the kernel finishes, then fetch + report
    python kaggle/run.py fetch NAME               # download outputs to kaggle/runs/NAME/ and print the report
    python kaggle/run.py log NAME                 # print the kernel log so far (finished kernels only)
    python kaggle/run.py mlflow NAME              # (re)log a fetched run to the local MLflow server (fetch does it too)

Planned sequence (2 T4s per session; OOD prediction runs on the 2nd GPU during the ID validation):
    train smoke  --epochs 2 --iters 20 --val-limit 10 --ood-limit 10     # ~15 min, checks the whole chain + timings
    train test   --hours 1.5                                             # 3 h session, standard nnU-Net
    train final-unet --hours 8  /  train final-resenc --model resenc --hours 8   # two parallel 10 h sessions

Run it with Python 3.11 (`py -3.11 kaggle/run.py ...`): the KGAT_ token needs kaggle >= 2, which does not
install on the system Python 3.10. Credentials: C:/Users/<you>/.kaggle/access_token (the token) and
kaggle.json (username, read here). The kaggle.exe launcher is blocked by Windows App Control on this machine,
so the CLI is invoked via python -c.
Kaggle limits: GPU sessions are capped at 12 h, about 30 h of GPU per week; each train run is one kernel
version `atlas3-nnunet-NAME`, so `train NAME` again re-runs it with the new config.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # nnunet/kaggle
ROOT = HERE.parent                              # nnunet
DATASET = "Dataset601_ATLAS3"
RAW = ROOT / "nnUNet_raw" / DATASET
PREP = ROOT / "nnUNet_preprocessed" / DATASET
UPLOAD = HERE / "upload_zip"
CHUNK_BYTES = 200 * 2**20
KERNELS = HERE / "kernels"
RUNS = HERE / "runs"
DATA_SLUG = "atlas3-nnunet-raw"
PREP_SLUG = "atlas3-nnunet-preprocess"
PLANNERS = {"unet": None, "resenc": "nnUNetPlannerResEncM"}
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")  # selfhealing-infra docker stack
MLFLOW_EXPERIMENT = "atlas3-nnunet-kaggle"
KAGGLE = [sys.executable, "-c", "import sys; from kaggle.cli import main; sys.argv[0] = 'kaggle'; main()"]


def kaggle(*args, capture=False):
    print(">> kaggle", " ".join(args), flush=True)
    r = subprocess.run(KAGGLE + list(args), text=True, capture_output=capture)
    if r.returncode:
        sys.exit((r.stderr or "") + f"\nkaggle {args[0]} failed")
    return (r.stdout or "").strip()


def username():
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    f = Path(os.environ.get("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle") / "kaggle.json"
    if not f.exists():
        sys.exit(f"{f} not found: kaggle.com -> Settings -> API -> Create New Token, save it there")
    return json.loads(f.read_text())["username"]


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------------------------- data
def upload_data(_):
    """About 25 uncompressed zips of ~200 MB holding imagesTr__r001s001_0000.nii.gz etc. One file per scan
    (2836 files) uploads fine but Kaggle's CreateDataset call then times out (504), twice on 2026-11-16.
    Existing zips are kept, so a rerun only resumes the upload."""
    import zipfile
    UPLOAD.mkdir(parents=True, exist_ok=True)
    files = [(f"{sub}__{f.name}", f) for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs")
             for f in sorted((RAW / sub).iterdir())]
    n = len(files)
    chunks, cur, size = [], [], 0
    for item in files:
        s = item[1].stat().st_size
        if cur and size + s > CHUNK_BYTES:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(item)
        size += s
    chunks.append(cur)
    for i, chunk in enumerate(chunks):
        z = UPLOAD / f"raw_{i:02d}.zip"
        if z.exists():
            continue
        part = z.with_suffix(".part")
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as zf:  # the scans are already gzipped
            for name, f in chunk:
                zf.write(f, name)
        part.replace(z)
        print(f"  {z.name}: {len(chunk)} files", flush=True)
    shutil.copy(RAW / "dataset.json", UPLOAD / "dataset.json")
    shutil.copy(PREP / "splits_final.json", UPLOAD / "splits_final.json")
    shutil.copy(ROOT / "outputs" / "split.csv", UPLOAD / "split.csv")
    write_json(UPLOAD / "dataset-metadata.json",
               {"title": "ATLAS3 nnU-Net raw T1 + masks (R032 excluded)",  # Kaggle limit: 6-50 characters
                "id": f"{username()}/{DATA_SLUG}", "licenses": [{"name": "other"}]})
    gb = sum(f.stat().st_size for f in UPLOAD.iterdir()) / 2**30
    print(f"{n} files, {gb:.2f} GB staged in {UPLOAD}; uploading (this takes a while)...")
    kaggle("datasets", "create", "-p", str(UPLOAD), "-r", "skip")
    print(f"dataset: https://www.kaggle.com/datasets/{username()}/{DATA_SLUG}  (wait until it is 'ready')")


def extra_files():
    """Kaggle's zip extraction silently dropped one scan (labelsTr r019s006, 2026-11-17). Any local file that
    is absent from the Kaggle dataset is embedded (base64) in the kernels, which write it back in place."""
    import base64
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    remote, tok = set(), None
    while True:
        r = api.dataset_list_files(f"{username()}/{DATA_SLUG}", page_token=tok, page_size=200)
        remote |= {f.name.split("/")[-1] for f in r.files}
        tok = getattr(r, "next_page_token", None) or getattr(r, "nextPageToken", None)
        if not tok:
            break
    local = {f"{sub}__{f.name}": f for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs")
             for f in (RAW / sub).iterdir()}
    miss = {n: f for n, f in local.items() if n not in remote and n[:-3] not in remote}  # Kaggle gunzips .nii.gz
    big = [n for n, f in miss.items() if f.stat().st_size > 2 * 2**20]
    if big or len(miss) > 20:
        sys.exit(f"{len(miss)} files missing from the Kaggle dataset, too many/too big to embed: {sorted(miss)[:10]}")
    print(f"Kaggle dataset: {len(remote)} files; embedded in the kernel because missing there: {sorted(miss) or 'none'}")
    return {n: base64.b64encode(f.read_bytes()).decode() for n, f in miss.items()}


def with_extras(code):
    return code.replace("EXTRA_FILES = {}  # __EXTRA_FILES__", f"EXTRA_FILES = {json.dumps(extra_files())}")


# -------------------------------------------------------------------------------------------- kernels
def push_kernel(slug, code, gpu, dataset_sources, kernel_sources=()):
    title = slug.replace("-", " ")  # the title must slugify back to the id, or Kaggle creates another kernel
    d = KERNELS / slug
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "kernel.py").write_text(code, encoding="utf-8")
    write_json(d / "kernel-metadata.json",
               {"id": f"{username()}/{slug}", "title": title, "code_file": "kernel.py", "language": "python",
                "kernel_type": "script", "is_private": "true", "enable_gpu": "true" if gpu else "false",
                "enable_tpu": "false", "enable_internet": "true",
                "dataset_sources": list(dataset_sources), "competition_sources": [],
                "kernel_sources": list(kernel_sources), "model_sources": []})
    kaggle("kernels", "push", "-p", str(d), *(["--accelerator", "NvidiaTeslaT4"] if gpu else []))
    print(f"kernel: https://www.kaggle.com/code/{username()}/{slug}")


def preprocess(_):
    push_kernel(PREP_SLUG, with_extras((HERE / "kernel_preprocess.py").read_text(encoding="utf-8")),
                gpu=False, dataset_sources=[f"{username()}/{DATA_SLUG}"])
    print(f"follow with: python kaggle/run.py watch preprocess")


def train(a):
    config = {"epochs": a.epochs, "hours": a.hours, "lr": a.lr, "iters": a.iters, "tta": a.tta,
              "ood_limit": a.ood_limit, "val_limit": a.val_limit, "planner": PLANNERS[a.model],
              "resume_from": a.resume_from, "gpu_memory_target": a.gpu_memory_target,
              "batch_size": a.batch_size, "compile": a.compile, "save_every": a.save_every, "keep_latest": True,
              "restart": a.restart or None, "warmup": a.warmup, "oversample": a.oversample, "val_iters": a.val_iters,
              "seed": a.seed}
    config = {k: v for k, v in config.items() if v is not None}
    code = with_extras((HERE / "kernel_train.py").read_text(encoding="utf-8"))
    code = code.replace("CONFIG = {}  # __CONFIG__", f"CONFIG = json.loads({json.dumps(config)!r})")  # JSON, not a literal: true/false/null
    code = code.replace('TRAINER_SRC = ""  # __TRAINER_SRC__',
                        f"TRAINER_SRC = {(HERE / 'nnUNetTrainer_Kaggle.py').read_text(encoding='utf-8')!r}")
    code = code.replace('METRICS_SRC = ""  # __METRICS_SRC__',
                        f"METRICS_SRC = {(ROOT / 'nnunet_full' / 'nnunet_metrics.py').read_text(encoding='utf-8')!r}")
    u = username()
    if a.resume_from and not a.resume_from.startswith("atlas3-"):  # a run name (final-unet) -> its kernel slug
        a.resume_from = config["resume_from"] = slug(a.resume_from)
    sources = [f"{u}/{PREP_SLUG}"] + ([f"{u}/{a.resume_from}"] if a.resume_from else [])
    write_json(RUNS / a.name / "config.json", config)
    push_kernel(slug(a.name), code, gpu=True,
                dataset_sources=[f"{u}/{DATA_SLUG}"], kernel_sources=sources)
    print(f"config: {json.dumps(config)}\nfollow with: python kaggle/run.py watch {a.name}")


def slug(name):
    return PREP_SLUG if name == "preprocess" else f"atlas3-nnunet-{name}"


def status(a):
    out = kaggle("kernels", "status", f"{username()}/{slug(a.name)}", capture=True)
    print(out)
    return out


BIG = (".b2nd", ".pkl", ".npz", ".npy", ".pth", ".nii.gz")  # arrays, checkpoints, predictions: stay on Kaggle


def download(name, dest, everything=False, log_only=False, match=None):
    """`kaggle kernels output` has no filter and reads only the first page of files, so the output is listed
    here page by page; big files are skipped unless everything=True (the preprocess output is ~6 GB)."""
    import requests
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    api = KaggleApi()
    api.authenticate()
    req = ApiListKernelSessionOutputRequest()
    req.user_name, req.kernel_slug = username(), slug(name)
    dest.mkdir(parents=True, exist_ok=True)
    got = skipped = 0
    log_txt = ""
    while True:
        with api.build_kaggle_client() as k:
            resp = k.kernels.kernels_api_client.list_kernel_session_output(req)
        log_txt = log_txt or resp.log or ""
        for it in resp.files or []:
            fn = it.file_name.lower()
            model_file = fn.endswith("checkpoint_final.pth")  # the trained model: always fetched, logged to MLflow
            if match is not None:
                if not any(m.lower() in fn for m in match):
                    skipped += 1
                    continue
            elif log_only or (not everything and fn.endswith(BIG) and not model_file):
                skipped += 1
                continue
            out = dest / it.file_name
            out.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(it.url, stream=True, timeout=120) as r, open(out, "wb") as fh:
                r.raise_for_status()
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
            got += 1
        if log_only or not resp.next_page_token:
            break
        req.page_token = resp.next_page_token
    if log_txt:
        (dest / f"{slug(name)}.log").write_text(log_txt, encoding="utf-8")
    print(f"{got} files downloaded to {dest}, {skipped} skipped (big files; fetch --all gets them)")


def fetch(a):
    download(a.name, RUNS / a.name / "output", everything=a.all)
    report(a.name)
    if a.name != "preprocess":
        try:  # tracking must never break fetching the results
            mlflow_log(a)
        except Exception as e:
            print(f"--- mlflow: logging failed ({type(e).__name__}: {str(e)[:300]}); retry: py -3.11 kaggle/run.py mlflow {a.name}")


# --------------------------------------------------------------------------------------------- mlflow
def epoch_metrics(fold_dir):
    """Per-epoch curves from nnU-Net's training_log_*.txt: {epoch: {metric: value}}."""
    import re
    txt = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in sorted(fold_dir.glob("training_log_*.txt")))
    pats = {"lr": r"Current learning rate: ([\d.e+-]+)", "train_loss": r"train_loss (-?[\d.]+)",
            "val_loss": r"val_loss (-?[\d.]+)", "epoch_time_s": r"Epoch time: ([\d.]+) s",
            "pseudo_dice": r"Pseudo dice \[[^\]]*?(\d+\.\d+)\)?\]", "ema_pseudo_dice_best": r"New best EMA pseudo Dice: ([\d.]+)"}
    out = {}
    parts = re.split(r"^.*?Epoch (\d+)\s*$", txt, flags=re.M)  # [head, "0", block0, "1", block1, ...]
    for ep, block in zip(parts[1::2], parts[2::2]):
        m = {k: float(re.search(p, block).group(1)) for k, p in pats.items() if re.search(p, block)}
        if m:
            out[int(ep)] = m
    return out


def final_metrics(cases_csv):
    """ID / OOD summary from the per-case csv (same definitions as nnunet_metrics.py)."""
    import csv
    import statistics as st
    rows = [r for r in csv.DictReader(open(cases_csv, encoding="utf-8")) if float(r["gt_ml"]) > 0]
    m = {}
    for s in ("ID", "OOD"):
        d = [r for r in rows if r["split"] == s]
        if not d:
            continue
        dice = [float(r["dice"]) for r in d]
        hd = [float(r["hd95_mm"]) for r in d if r["hd95_mm"] not in ("", "nan")]
        m.update({f"{s}_dice_mean": st.mean(dice), f"{s}_dice_median": st.median(dice), f"{s}_n_cases": len(d),
                  f"{s}_avd_ml_mean": st.mean(float(r["abs_vol_diff_ml"]) for r in d),
                  f"{s}_lesion_f1_mean": st.mean(float(r["lesion_f1"]) for r in d)})
        if hd:
            m[f"{s}_hd95_mm_median"] = st.median(hd)
    if "ID_dice_mean" in m and "OOD_dice_mean" in m:
        m["gap_dice_ID_minus_OOD"] = m["ID_dice_mean"] - m["OOD_dice_mean"]
    return m


def mlflow_log(a):
    """Kaggle cannot reach the local MLflow server, so each run is recorded after `fetch`: parameters, per-epoch
    curves, ID/OOD metrics and the report files. Fetching a run again replaces its MLflow run."""
    name = a.name
    d = RUNS / name / "output" / "nnunet"
    if not (d / "run_summary.json").exists():
        return print("--- mlflow: no run_summary.json, nothing logged")
    try:
        import mlflow
        from mlflow.entities import Metric
        import requests
        requests.get(MLFLOW_URI + "/health", timeout=4).raise_for_status()
    except Exception as e:
        return print(f"--- mlflow: skipped ({type(e).__name__}); start the server (selfhealing-infra: docker compose "
                     f"up -d mlflow), then: py -3.11 kaggle/run.py mlflow {name}")
    js = json.loads((d / "run_summary.json").read_text())
    mlflow.set_tracking_uri(MLFLOW_URI)
    exp = mlflow.set_experiment(MLFLOW_EXPERIMENT)
    client = mlflow.MlflowClient()
    for old in client.search_runs([exp.experiment_id], f"tags.kaggle_run = '{name}'"):
        client.delete_run(old.info.run_id)
    with mlflow.start_run(run_name=name) as run:
        cfg = js.get("config", {})
        mlflow.log_params({**cfg, "model": cfg.get("planner") or "nnUNetPlanner (standard)",
                           **{f"plans_{k}": v for k, v in (js.get("plans") or {}).items()}})
        mlflow.set_tags({"kaggle_run": name, "kaggle_kernel": f"https://www.kaggle.com/code/{username()}/{slug(name)}",
                         "gpus": "; ".join(js.get("gpus") or []), "dataset": "ATLAS3 Dataset601 (R032 excluded)",
                         "split": "fold 0: 903 train / 226 ID val / 287 OOD (14 held-out centres)"})
        fold = next(iter(d.glob("nnUNet_results/*/*/fold_0")), None)
        if fold:
            ts = int(time.time() * 1000)
            ms = [Metric(k, v, ts, ep) for ep, m in epoch_metrics(fold).items() for k, v in m.items()]
            for i in range(0, len(ms), 1000):
                client.log_batch(run.info.run_id, metrics=ms[i:i + 1000])
            for f in (fold / "progress.png", fold.parent / "plans.json"):
                if f.exists():
                    mlflow.log_artifact(str(f), "training")
            # the model as an nnU-Net results folder: download it and point nnUNet_predict -m at model/<trainer dir>
            ckpt = fold / "checkpoint_final.pth"
            if ckpt.exists():
                mdir = f"model/{fold.parent.name}"
                for f in ("plans.json", "dataset.json", "dataset_fingerprint.json"):
                    if (fold.parent / f).exists():
                        mlflow.log_artifact(str(fold.parent / f), mdir)
                mlflow.log_artifact(str(ckpt), mdir + "/fold_0")
                mlflow.set_tag("model_checkpoint", f"{mdir}/fold_0/checkpoint_final.pth")
            else:
                print("--- mlflow: no checkpoint_final.pth found locally, model weights not logged")
        final = {k: js[k] for k in ("minutes", "epochs", "train_end_min", "val_end_min", "ood_minutes") if js.get(k) is not None}
        cases = d / "outputs" / "nnunet_validation_metrics_cases.csv"
        if cases.exists():
            final.update(final_metrics(cases))
        mlflow.log_metrics(final)
        for f in (cases, d / "outputs" / "nnunet_validation_metrics.txt", d / "run_summary.json",
                  RUNS / name / "kernel.log", RUNS / name / "config.json"):
            if f.exists():
                mlflow.log_artifact(str(f), "report")
        print(f"--- mlflow: {len(final)} final metrics logged -> {MLFLOW_URI}/#/experiments/{exp.experiment_id}/runs/{run.info.run_id}")


def report(name):
    d = RUNS / name / "output"
    logs = sorted(d.glob("*.log"))
    if logs:
        txt = logs[-1].read_text(encoding="utf-8", errors="ignore")
        try:  # Kaggle logs are JSON lists of {time, stream_name, data}
            txt = "".join(e.get("data", "") for e in json.loads(txt))
        except ValueError:
            pass
        (RUNS / name / "kernel.log").write_text(txt, encoding="utf-8")
        tail = txt.splitlines()
        print(f"--- kernel log: {len(tail)} lines, saved to {RUNS / name / 'kernel.log'}; last 15:")
        print("\n".join(tail[-15:]))
    s = d / "nnunet" / "run_summary.json"
    if s.exists():
        js = json.loads(s.read_text())
        print(f"--- run summary: {js.get('epochs')} epochs in {js.get('minutes')} min, "
              f"epoch time {js.get('epoch_time_s')}, best EMA pseudo Dice {js.get('best_ema_pseudo_dice')}")
        pd_ = js.get("pseudo_dice") or []
        if pd_:
            step = max(1, len(pd_) // 20)
            print("    pseudo Dice (val patches) curve:", " ".join(f"{x:.2f}" for x in pd_[::step]), f"-> {pd_[-1]:.3f}")
    m = d / "nnunet" / "outputs" / "nnunet_validation_metrics.txt"
    if m.exists():
        print("--- metrics (full file: %s)" % m)
        print("\n".join(m.read_text(encoding="utf-8").splitlines()[:30]))
    elif logs:
        print("--- no metrics file: training did not finish; see the log above")


def watch(a):
    every = a.every * 60
    while True:
        out = status(a).lower()  # e.g. 'has status "KernelWorkerStatus.COMPLETE"'
        if "complete" in out or "error" in out or "cancel" in out:
            break
        time.sleep(every)
    fetch(a)


def get(a):
    """Download only the output files whose path contains one of the patterns (e.g. a few prediction masks)."""
    download(a.name, RUNS / a.name / "output", match=a.patterns)


def log(a):
    d = RUNS / a.name / "logonly"
    download(a.name, d, log_only=True)
    for f in sorted(d.glob("*.log")):
        txt = f.read_text(encoding="utf-8", errors="ignore")
        try:
            txt = "".join(e.get("data", "") for e in json.loads(txt))
        except ValueError:
            pass
        print(txt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("upload-data").set_defaults(f=upload_data)
    sp.add_parser("preprocess").set_defaults(f=preprocess)
    t = sp.add_parser("train")
    t.add_argument("name")
    t.add_argument("--epochs", type=int, default=1000)
    t.add_argument("--hours", type=float, default=9.0, help="training time budget; val + OOD prediction come after")
    t.add_argument("--lr", type=float)
    t.add_argument("--iters", type=int, help="iterations per epoch (default 250)")
    t.add_argument("--tta", type=int, default=0, help="mirror TTA at inference (1 = ~5x slower validation)")
    t.add_argument("--ood-limit", type=int, help="predict only the first N OOD cases (smoke tests)")
    t.add_argument("--val-limit", type=int, help="validate only the first N ID cases (smoke tests)")
    t.add_argument("--model", choices=list(PLANNERS), default="unet",
                   help="unet = standard nnU-Net, resenc = nnU-Net ResEnc M (residual encoder preset)")
    t.add_argument("--resume-from", help="name of a previous run whose checkpoint to continue")
    t.add_argument("--gpu-memory-target", type=float)
    t.add_argument("--batch-size", type=int)
    t.add_argument("--save-every", type=int)
    t.add_argument("--compile", action="store_true")
    t.add_argument("--restart", action="store_true", help="with --resume-from: new poly LR from --lr, counted from the resumed epoch")
    t.add_argument("--warmup", type=int, help="linear LR warm-up epochs")
    t.add_argument("--oversample", type=float, help="foreground oversampling fraction (default 0.33)")
    t.add_argument("--val-iters", type=int, help="pseudo-Dice iterations per epoch (default 50)")
    t.add_argument("--seed", type=int, default=2026, help="random seed passed to the trainer as NNK_SEED")
    t.set_defaults(f=train)
    for c, f in (("status", status), ("fetch", fetch), ("watch", watch), ("log", log), ("mlflow", mlflow_log)):
        q = sp.add_parser(c)
        q.add_argument("name", nargs="?", default="preprocess")
        if c == "watch":
            q.add_argument("--every", type=float, default=5, help="minutes between polls")
        if c in ("fetch", "watch"):
            q.add_argument("--all", action="store_true", help="also download checkpoints and predictions")
        q.set_defaults(f=f)
    q = sp.add_parser("get")
    q.add_argument("name")
    q.add_argument("patterns", nargs="+", help="substrings of the output paths to download")
    q.set_defaults(f=get)
    args = p.parse_args()
    if getattr(args, "resume_from", None):
        args.resume_from = slug(args.resume_from)
    args.f(args)
