"""Unattended launcher for the 'opt' round (2026-11-20): run it from a scheduled task, nothing else needed.

1. waits until the weekly Kaggle GPU quota has room (it refreshes 2026-11-21 00:00 UTC)
2. smoke test of the new trainer options on Kaggle (~20 min): resume final-unet + warm restart + TTA
3. if the smoke run produced ID and OOD metrics: pushes opt-unet and opt-resenc in parallel
   (each resumes its final-* checkpoint, warm restart of the poly LR at 5e-3, 5 warm-up epochs,
   foreground oversampling 0.5, 25 pseudo-Dice iterations, mirror TTA at inference)
4. waits for both and fetches them (fetch also logs to MLflow when the docker stack is up)

Every finished step is recorded in launch_opt_state.json, so a restart of the task never pushes twice.
Log: launch_opt.log.  Run with:  py -3.11 kaggle/launch_opt.py  (from nnunet/)"""
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE = HERE / "launch_opt_state.json"
LOG = HERE / "launch_opt.log"
RUNS = HERE / "runs"

COMMON = ["--restart", "--lr", "5e-3", "--warmup", "5", "--tta", "1", "--oversample", "0.5"]
SMOKE = ["train", "opt-smoke", "--resume-from", "final-unet", *COMMON,
         "--epochs", "155", "--iters", "20", "--val-iters", "10", "--val-limit", "10", "--ood-limit", "10"]
FINALS = {
    "opt-unet": ["--resume-from", "final-unet", *COMMON, "--val-iters", "25"],
    "opt-resenc": ["--model", "resenc", "--resume-from", "final-resenc", *COMMON, "--val-iters", "25"],
}
MAX_HOURS, SESSION_H = 9.75, 12.0


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(**kv):
    s = state()
    s.update(kv)
    STATE.write_text(json.dumps(s, indent=1))


def run_py(*args, capture=False):
    log("run.py " + " ".join(args))
    r = subprocess.run([sys.executable, str(HERE / "run.py"), *args], cwd=ROOT, text=True,
                       capture_output=True, encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(out[-6000:] + "\n")
    return r.returncode, out


def quota():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as k:
        q = k.kernels.kernels_api_client.get_accelerator_quota_statistics().to_dict()
    g = q.get("gpuQuota") or q.get("gpu_quota") or {}
    sec = lambda v: float(re.match(r"\d+(?:\.\d+)?", str(v or "0")).group(0))
    return sec(g.get("timeUsed")) / 3600, sec(g.get("totalTimeAllowed")) / 3600, q.get("quotaRefreshTime")


def wait_for_quota(need_h=1.0):
    while True:
        try:
            used, allowed, refresh = quota()
            log(f"GPU quota: {used:.1f} h used of {allowed:.1f} h, refresh {refresh}")
            if used + need_h <= allowed:
                return
        except Exception as e:
            log(f"quota check failed: {type(e).__name__}: {e}")
        time.sleep(600)


def wait_done(name, every_min):
    while True:
        code, out = run_py("status", name)
        low = out.lower()
        for s in ("complete", "error", "cancel"):
            if f"status.{s}" in low or f'"{s}' in low:
                log(f"{name}: {s}")
                return s
        time.sleep(every_min * 60)


def summary(name):
    f = RUNS / name / "output" / "nnunet" / "run_summary.json"
    return json.loads(f.read_text()) if f.exists() else {}


def main():
    log("=== launch_opt start, state: " + json.dumps(state()))
    s = state()
    if not s.get("smoke_pushed"):
        wait_for_quota()
        code, out = run_py(*SMOKE)
        if code:
            log("smoke push FAILED, stopping")
            return
        save(smoke_pushed=time.time())
    if not s.get("smoke_ok"):
        st = wait_done("opt-smoke", 2)
        run_py("fetch", "opt-smoke")
        js = summary("opt-smoke")
        heads = " ".join(js.get("metrics_head") or [])
        ok = st == "complete" and "ID " in heads and "OOD " in heads and (js.get("epochs") or 0) >= 155
        log(f"smoke: status {st}, epochs {js.get('epochs')}, ood_minutes {js.get('ood_minutes')}, "
            f"val_end-train_end {js.get('val_end_min', 0) - js.get('train_end_min', 0):.1f} min, metrics {heads[:200]}")
        if not ok:
            log("smoke test did NOT pass -> finals not pushed. Check kaggle/runs/opt-smoke/kernel.log")
            return
        # TTA inference time: 10 OOD cases on the 2nd GPU in the smoke run (includes ~1 min of start-up)
        per_case = max(0.1, ((js.get("ood_minutes") or 10) - 1) / 10)
        ood_h = per_case * 287 * 1.4 / 60  # 287 OOD cases, ResEnc ~1.4x slower than the plain U-Net
        hours = round(max(7.0, min(MAX_HOURS, SESSION_H - 0.4 - 0.3 - ood_h)), 2)  # setup + metrics/margin
        log(f"TTA estimate {per_case:.2f} min/case -> OOD ~{ood_h:.1f} h -> training budget {hours} h")
        save(smoke_ok=True, hours=hours)
    hours = state()["hours"]
    for name, args in FINALS.items():
        if state().get(f"{name}_pushed"):
            continue
        wait_for_quota(0.5)
        code, out = run_py("train", name, *args, "--hours", str(hours))
        if code:
            log(f"{name} push FAILED")
            continue
        save(**{f"{name}_pushed": time.time()})
        time.sleep(60)
    for name in FINALS:
        if state().get(f"{name}_pushed") and not state().get(f"{name}_fetched"):
            st = wait_done(name, 15)
            run_py("fetch", name)
            save(**{f"{name}_fetched": st})
    log("=== launch_opt finished: " + json.dumps(state()))


if __name__ == "__main__":
    main()
