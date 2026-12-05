"""One-shot Kaggle runner: clone the repo, install the non-torch requirements, build
the CUDA extension, run the tests, run the benchmark.

In a Kaggle notebook (GPU enabled), one cell:

    !git clone https://github.com/Mamzy23/gpt-cuda.git /kaggle/working/gpt-cuda
    !python /kaggle/working/gpt-cuda/kaggle/run_tests.py

Re-running: the script pulls the latest commit instead of cloning again.
Kaggle already ships a CUDA build of torch, so torch is NOT installed from requirements.txt
(that would replace it with the CPU wheel). numpy is skipped too (Kaggle's own is used).
"""

import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/Mamzy23/gpt-cuda.git"
REPO_DIR = Path(os.environ.get("REPO_DIR", "/kaggle/working/gpt-cuda"))

# Every file matching this is run. Name new kernel test files tests/test_<name>_kernel.py.
KERNEL_TEST_GLOB = "test_*_kernel.py"
# bench script -> CSV it writes (in bench/results/). Every bench/bench_*.py must be listed.
BENCHES = {
    "bench_layernorm.py": "layernorm_bench_t4_v0_v1.csv",
    "bench_attention.py": "attention_bench_t4_v0.csv",
}


def run(cmd, **kw):
    print("\n$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def main() -> None:
    # 1. Get the code (when started from inside the repo, REPO_DIR is its parent).
    here_repo = Path(__file__).resolve().parents[1]
    repo = here_repo if (here_repo / "kernels").is_dir() else REPO_DIR
    if not repo.exists():
        run(["git", "clone", REPO_URL, str(repo)])
    elif (repo / ".git").exists():
        run(["git", "-C", str(repo), "pull", "--ff-only"])

    # 2. Environment report: the first thing to look at if the build fails.
    import torch

    print(f"\ntorch {torch.__version__}, torch.version.cuda {torch.version.cuda}, "
          f"cuda available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        sys.exit("No GPU: enable one in the notebook's Settings > Accelerator, then re-run.")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}, capability {torch.cuda.get_device_capability(i)}")
    subprocess.run(["nvcc", "--version"])

    # 3. Install requirements except torch and numpy. Kaggle ships both: torch must stay the
    # CUDA build, and our numpy pin conflicts with Kaggle's preinstalled packages.
    # ninja is the build tool cpp_extension uses.
    skip = ("torch", "numpy")
    reqs = [ln.strip() for ln in (repo / "requirements.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#") and not ln.lower().startswith(skip)]
    run([sys.executable, "-m", "pip", "install", "-q", "ninja", *reqs])

    # 4. Build for the T4 only and use one GPU, so timings are not mixed between the two.
    env = {**os.environ, "TORCH_CUDA_ARCH_LIST": "7.5", "CUDA_VISIBLE_DEVICES": "0",
           "PYTHONPATH": str(repo)}
    run([sys.executable, "kernels/build.py"], cwd=repo, env=env)  # compile + smoke check

    # 5. Tests: EVERY kernel test file found on disk, so a new kernel cannot be forgotten.
    test_files = sorted(p.relative_to(repo).as_posix() for p in (repo / "tests").glob(KERNEL_TEST_GLOB))
    if not test_files:
        sys.exit(f"FAIL: no files match tests/{KERNEL_TEST_GLOB}")
    print("\nKernel test files:", *test_files, sep="\n  ")
    junit = repo / "kernel_tests.xml"
    run([sys.executable, "-m", "pytest", *test_files, "-v", f"--junitxml={junit}"], cwd=repo, env=env)
    check_every_file_ran(junit, test_files)  # pytest exit code 0 is not enough: skips also exit 0

    # 6. Benchmarks: every bench/bench_*.py must be registered in BENCHES (and so run).
    found = sorted(p.name for p in (repo / "bench").glob("bench_*.py"))
    if found != sorted(BENCHES):
        sys.exit(f"FAIL: bench scripts on disk {found} != registered in run_tests.py {sorted(BENCHES)}")
    for script, csv_name in BENCHES.items():
        out_csv = repo / "bench/results" / csv_name
        run([sys.executable, f"bench/{script}", "--out", str(out_csv)], cwd=repo, env=env)
        print("\nResults CSV:", out_csv)
        print(out_csv.read_text())
        meta = out_csv.with_suffix(".meta.json")  # attention bench: which SDPA backend ran
        if meta.exists():
            print("Meta file:", meta)
            print(meta.read_text())
    print("\nALL KERNEL TESTS PASSED AND ALL BENCHMARKS RAN.")


def check_every_file_ran(junit: Path, test_files: list) -> None:
    """Fail loudly if any kernel test file ran no tests, or if any test was skipped."""
    import xml.etree.ElementTree as ET

    passed = {f: 0 for f in test_files}
    skipped = []
    for case in ET.parse(junit).getroot().iter("testcase"):
        # classname looks like "tests.test_layernorm_kernel"
        file = case.get("classname", "").split(".")[1] + ".py" if "." in case.get("classname", "") else ""
        file = f"tests/{file}"
        if case.find("skipped") is not None:
            skipped.append(f"{file}::{case.get('name')}")
        elif case.find("failure") is None and case.find("error") is None and file in passed:
            passed[file] += 1
    for f, n in passed.items():
        print(f"  {f}: {n} passed")
    missing = [f for f, n in passed.items() if n == 0]
    if missing or skipped:
        sys.exit(f"FAIL: files with no passing tests: {missing}; skipped tests: {skipped[:5]}")


if __name__ == "__main__":
    main()