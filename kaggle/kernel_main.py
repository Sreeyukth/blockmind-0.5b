"""Kaggle kernel entry point: find the BlockMind bundle and run kaggle/run_sft.sh MODES...

Kaggle auto-extracts the uploaded .tar.gz, so the bundle is usually a directory under /kaggle/input.
"""
import glob
import os
import subprocess
import tarfile

MODES = ["main_v2"]  # set by the push step before each submission

# One GPU only: Kaggle "T4 x2" + HF Trainer -> DataParallel crash (decisions.md D-014, D-015).
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

scripts = glob.glob("/kaggle/input/**/kaggle/run_sft.sh", recursive=True)
if scripts:
    bundle = os.path.dirname(os.path.dirname(scripts[0]))
else:
    tars = glob.glob("/kaggle/input/**/blockmind_bundle.tar.gz", recursive=True)
    assert tars, f"bundle not found: {glob.glob('/kaggle/input/**', recursive=True)[:50]}"
    bundle = "/kaggle/tmp/bundle"
    os.makedirs(bundle, exist_ok=True)
    with tarfile.open(tars[0]) as t:
        t.extractall(bundle, filter="data")
print("bundle:", bundle, "modes:", MODES, flush=True)
subprocess.run(["bash", f"{bundle}/kaggle/run_sft.sh", *MODES], env={**os.environ, "BUNDLE": bundle}, check=True)
