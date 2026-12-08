"""Isolate the cause of OSError [WinError 1114] on torch/lib/c10.dll.

Standalone: imports nothing from this project. Each hypothesis is tested in its own
subprocess, because import order cannot be undone inside a single interpreter.

    python scripts/wo_torch_doctor.py

Writes TORCH_DOCTOR.md to the repository root.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STRATEGIES = {
    "A_bare": "import torch; print(torch.__version__)",
    "B_kmp_flag": (
        "import os; os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'\n"
        "import torch; print(torch.__version__)"),
    "C_torch_before_numpy": (
        "import torch; import numpy; print(torch.__version__)"),
    "D_kmp_and_torch_first": (
        "import os; os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'\n"
        "import torch; import numpy; import pandas; print(torch.__version__)"),
    "E_numpy_first_then_torch": (
        "import numpy; import pandas; import torch; print(torch.__version__)"),
    "F_kmp_and_single_thread": (
        "import os\n"
        "os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'\n"
        "os.environ['OMP_NUM_THREADS']='1'\n"
        "os.environ['MKL_NUM_THREADS']='1'\n"
        "import torch; import numpy; print(torch.__version__)"),
}

PROBE = textwrap.dedent("""
    import json, sys, os, glob, importlib.util
    out = {"python": sys.version.split()[0], "executable": sys.executable}
    spec = importlib.util.find_spec("torch")
    out["torch_location"] = getattr(spec, "origin", None)
    paths = []
    for p in sys.path:
        for cand in glob.glob(os.path.join(p, "torch", "__init__.py")):
            paths.append(cand)
    out["torch_install_count"] = len(set(paths))
    out["torch_installs"] = sorted(set(paths))
    try:
        import numpy
        out["numpy"] = numpy.__version__
        out["numpy_location"] = numpy.__file__
    except Exception as e:
        out["numpy_error"] = repr(e)
    libdir = os.path.join(os.path.dirname(spec.origin), "lib") if spec and spec.origin else None
    if libdir and os.path.isdir(libdir):
        dlls = sorted(os.path.basename(f) for f in glob.glob(os.path.join(libdir, "*.dll")))
        out["n_dlls"] = len(dlls)
        out["has_c10"] = "c10.dll" in dlls
        out["has_cuda_dlls"] = any(d.startswith(("cudart", "cublas", "cudnn")) for d in dlls)
        out["sample_dlls"] = dlls[:12]
    print(json.dumps(out))
""")


def run(code, timeout=180):
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, timeout=timeout, cwd=str(ROOT))
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", "TIMEOUT"


def main():
    L = ["# torch doctor", "", f"- interpreter: `{sys.executable}`",
         f"- python: {sys.version.split()[0]}", f"- cwd: `{ROOT}`", ""]

    print("Probing installation...", flush=True)
    rc, out, err = run(PROBE)
    info = {}
    if rc == 0 and out:
        try:
            info = json.loads(out.splitlines()[-1])
        except Exception:
            pass
    L.append("## Installation probe")
    L.append("")
    if info:
        for k, v in info.items():
            L.append(f"- `{k}`: {v}")
    else:
        L.append("Probe failed.")
        L.append("```")
        L.append((err or out)[-2000:])
        L.append("```")
    L.append("")

    L.append("## Import strategies")
    L.append("")
    L.append("| strategy | result | detail |")
    L.append("|---|---|---|")
    results = {}
    for name, code in STRATEGIES.items():
        print(f"  trying {name} ...", flush=True)
        rc, out, err = run(code)
        ok = rc == 0
        results[name] = ok
        detail = (out if ok else (err.splitlines()[-1] if err else f"exit {rc}"))
        L.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} | {detail[:160]} |")
        print(f"    {'PASS' if ok else 'FAIL'}  {detail[:120]}", flush=True)
    L.append("")

    L.append("## Verdict")
    L.append("")
    working = [k for k, v in results.items() if v]
    if not working:
        L.append("**No import strategy succeeded. This is an installation problem, not an "
                 "import-order problem.** Ranked repair options:")
        L.append("")
        L.append("1. **Reinstall a CPU-only build matching this interpreter.** The most common "
                 "cause of WinError 1114 is a CUDA-enabled wheel on a machine whose driver or "
                 "CUDA runtime does not match. From the interpreter above:")
        L.append("   ```")
        L.append("   pip uninstall -y torch")
        L.append("   pip install torch --index-url https://download.pytorch.org/whl/cpu")
        L.append("   ```")
        L.append("2. **Install the Microsoft Visual C++ 2015-2022 Redistributable (x64).** "
                 "torch's DLLs link against it and it is absent on clean Windows images.")
        L.append("3. **Check for two torch installations** — the probe reports "
                 "`torch_install_count`. A user-site copy in `AppData\\Roaming\\Python` "
                 "shadowing a base install produces exactly this error. Remove one.")
        L.append("4. **Antivirus / controlled folder access** blocking DLL load from "
                 "`AppData\\Roaming`. Test by installing into a venv on a local drive.")
    else:
        best = working[0]
        L.append(f"**Working strategy: `{best}`.**")
        L.append("")
        if results.get("E_numpy_first_then_torch") is False and (
                results.get("D_kmp_and_torch_first") or results.get("C_torch_before_numpy")):
            L.append("The failure is **import order**, exactly as this repository's ~25 existing "
                     "entry points already document. Every torch entry point must set "
                     "`KMP_DUPLICATE_LIB_OK=TRUE` and import torch **before** numpy and pandas. "
                     "The Round C scripts have been corrected to do this.")
        else:
            L.append("Adopt the working strategy in every torch entry point.")
    L.append("")

    Path(ROOT / "TORCH_DOCTOR.md").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L[-14:]), flush=True)
    print(f"\nWrote {ROOT / 'TORCH_DOCTOR.md'}", flush=True)


if __name__ == "__main__":
    main()
