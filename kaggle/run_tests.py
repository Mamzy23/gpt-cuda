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
    run([sys.executable, "-m", "pytest", "tests/test_layernorm_kernel.py",
         "tests/test_layernorm_v1_kernel.py", "-v"], cwd=repo, env=env)
    out_csv = repo / "bench/results/layernorm_bench_t4_v0_v1.csv"
    run([sys.executable, "bench/bench_layernorm.py", "--out", str(out_csv)], cwd=repo, env=env)

    print("\nResults CSV:", out_csv)
    print(out_csv.read_text())


if __name__ == "__main__":
    main()
