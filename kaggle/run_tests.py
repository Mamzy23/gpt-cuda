"""One-shot Kaggle runner: update the repo, build the CUDA extensions, run EVERY kernel
test file, run EVERY registered benchmark, print every CSV it wrote.

In a Kaggle notebook (GPU enabled, Internet on), one cell. First time:

    !git clone https://github.com/Mamzy23/gpt-cuda.git /kaggle/working/gpt-cuda
    !python /kaggle/working/gpt-cuda/kaggle/run_tests.py

Later runs: the same second line. The runner pulls the latest commit and, if the pull
changed anything, RESTARTS ITSELF so that the new version of this very script is the one
that runs (Python has already loaded the old file into memory by then; before this
restart existed, an old runner would finish its old list of steps and exit normally
without ever running tests added later).

OUTPUT FORMAT. Every step prints "===== START: <step> =====" and "===== END: <step>:
PASSED|FAILED =====". The first failing step stops the run. The LAST line printed is always
exactly one of:   ALL STEPS PASSED     or     FAILED: <step>
The process exit code is 0 only for ALL STEPS PASSED. If you do not see one of those two
lines, the run was cut off (e.g. the notebook output was truncated or the kernel died).

Results (CSVs, meta files, junit XML) are written OUTSIDE the repository, to
RESULTS_DIR (default: <repo>/../gpt-cuda-results), so that a later `git pull` can never
collide with a generated file of the same name that has since been committed.

Kaggle already ships a CUDA build of torch and a numpy, so neither is installed from
requirements.txt (that would replace the CUDA torch with the CPU wheel).
"""

import contextlib
import os
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_URL = "https://github.com/Mamzy23/gpt-cuda.git"
REPO_DIR = Path(os.environ.get("REPO_DIR", "/kaggle/working/gpt-cuda"))
REEXEC_FLAG = "GPT_CUDA_RUNNER_RESTARTED"

# Every file matching this is run. Name new kernel test files tests/test_<name>_kernel.py.
KERNEL_TEST_GLOB = "test_*_kernel.py"
# script -> CSV it writes (into RESULTS_DIR). Every bench/bench_*.py and bench/profile_gpu.py
# must be listed. (bench/profile_cpu.py is the CPU profile and does not run here.)
BENCHES = {
    "bench_layernorm.py": "layernorm_bench_t4_v0_v1_rerun3.csv",
    "bench_attention.py": "attention_bench_t4_v0_v1_v2_rerun.csv",
    "bench_model.py": "model_bench_t4.csv",
    "profile_gpu.py": "profile_gpu_t4.csv",
}


# --------------------------------------------------------------------------- step framework


class StepFailed(Exception):
    def __init__(self, step: str, why: str = "") -> None:
        super().__init__(f"{step}: {why}")
        self.step, self.why = step, why


@contextlib.contextmanager
def step(name: str):
    """Print START/END lines around a block; any failure becomes StepFailed(name)."""
    print(f"\n===== START: {name} =====", flush=True)
    t0 = time.time()
    try:
        yield
    except StepFailed as e:
        print(f"{e.why}\n===== END: {name}: FAILED ({time.time() - t0:.0f}s) =====", flush=True)
        raise StepFailed(name, e.why) from None
    except subprocess.CalledProcessError as e:
        print(f"command exited with code {e.returncode}\n===== END: {name}: FAILED ({time.time() - t0:.0f}s) =====",
              flush=True)
        raise StepFailed(name, f"exit code {e.returncode}") from e
    except Exception as e:  # noqa: BLE001 - report any bug in the runner itself as a failed step
        traceback.print_exc()
        print(f"===== END: {name}: FAILED ({time.time() - t0:.0f}s) =====", flush=True)
        raise StepFailed(name, repr(e)) from e
    print(f"===== END: {name}: PASSED ({time.time() - t0:.0f}s) =====", flush=True)


def run(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def git_head(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


def restart_runner() -> None:
    """Replace this process by a fresh run of the (just updated) script file."""
    print("Code changed by the pull: restarting the runner so the new version runs.", flush=True)
    os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
              {**os.environ, REEXEC_FLAG: "1"})


def update_code(repo: Path, restart=restart_runner) -> None:
    """git pull; if HEAD moved and we have not restarted yet, restart (never returns)."""
    # Generated results from OLD runs may sit in bench/results (untracked, or tracked but
    # modified) and would make the pull refuse. On Kaggle the clone is scratch space, so drop
    # exactly those and nothing else. Never do this in a real working copy (opt-in elsewhere).
    if repo.resolve().as_posix().startswith("/kaggle/") or os.environ.get("RUNNER_SCRATCH_CLONE") == "1":
        subprocess.run(["git", "-C", str(repo), "checkout", "--", "bench/results"], capture_output=True)
        subprocess.run(["git", "-C", str(repo), "clean", "-fdq", "--", "bench/results"], capture_output=True)
    before = git_head(repo)
    run(["git", "-C", str(repo), "pull", "--ff-only"])
    after = git_head(repo)
    print(f"repo at {after[:10]} (was {before[:10]})", flush=True)
    if before != after and os.environ.get(REEXEC_FLAG) != "1":
        restart()


# --------------------------------------------------------------------------- checks


def check_test_file_ran(junit: Path, test_file: str) -> None:
    """pytest's exit code 0 is not enough: skipped tests also exit 0. Require >= 1 passed
    test in this file and no skipped tests."""
    passed = skipped = 0
    for case in ET.parse(junit).getroot().iter("testcase"):
        if case.find("skipped") is not None:
            skipped += 1
        elif case.find("failure") is None and case.find("error") is None:
            passed += 1
    print(f"{test_file}: {passed} passed, {skipped} skipped", flush=True)
    if passed == 0 or skipped:
        raise StepFailed("check", f"{test_file}: {passed} passed, {skipped} skipped (need >= 1 passed, 0 skipped)")


def check_registry(repo: Path) -> list:
    found = sorted(p.name for p in [*(repo / "bench").glob("bench_*.py"), *(repo / "bench").glob("profile_gpu*.py")])
    if found != sorted(BENCHES):
        raise StepFailed("check", f"bench/profile scripts on disk {found} != registered in run_tests.py {sorted(BENCHES)}")
    tests = sorted(p.name for p in (repo / "tests").glob(KERNEL_TEST_GLOB))
    if not tests:
        raise StepFailed("check", f"no files match tests/{KERNEL_TEST_GLOB}")
    print("kernel test files:", *tests, sep="\n  ")
    print("benchmarks:", *sorted(BENCHES), sep="\n  ", flush=True)
    return tests


# --------------------------------------------------------------------------- main


def run_all(repo: Path, results: Path, written: list) -> None:
    results.mkdir(parents=True, exist_ok=True)

    with step("update code"):
        update_code(repo)

    with step("check test and benchmark registry"):
        tests = check_registry(repo)

    with step("environment (GPU, versions)"):
        import torch

        print(f"torch {torch.__version__}, torch.version.cuda {torch.version.cuda}, "
              f"cuda available: {torch.cuda.is_available()}")
        if not torch.cuda.is_available():
            raise StepFailed("env", "No GPU: enable one in the notebook's Settings > Accelerator, then re-run.")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}, capability {torch.cuda.get_device_capability(i)}")
        subprocess.run(["nvcc", "--version"])

    with step("install requirements (not torch, not numpy)"):
        skip = ("torch", "numpy")
        reqs = [ln.strip() for ln in (repo / "requirements.txt").read_text().splitlines()
                if ln.strip() and not ln.startswith("#") and not ln.lower().startswith(skip)]
        run([sys.executable, "-m", "pip", "install", "-q", "ninja", *reqs])

    # Build for the T4 only and use one GPU, so timings are not mixed between the two.
    env = {**os.environ, "TORCH_CUDA_ARCH_LIST": "7.5", "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": str(repo)}

    with step("build all kernels + smoke check (kernels/build.py)"):
        run([sys.executable, "kernels/build.py"], cwd=repo, env=env)

    with step("download GPT-2 weights (pinned commit, SHA-256 verified)"):
        # tests/test_model_fast_kernel.py compares generation with the REAL weights. A failure
        # here stops the run with FAILED; it never turns into a skipped test.
        run([sys.executable, "-c",
             "from model.load_weights import download_gpt2, sha256_of, GPT2_SHA256; "
             "p = download_gpt2(); assert sha256_of(p) == GPT2_SHA256, 'checksum mismatch'; "
             "print('weights verified:', p, p.stat().st_size, 'bytes')"], cwd=repo, env=env)

    for name in tests:  # EVERY kernel test file found on disk, one step each
        with step(f"tests/{name}"):
            junit = results / f"{name}.junit.xml"
            run([sys.executable, "-m", "pytest", f"tests/{name}", "-v", f"--junitxml={junit}"], cwd=repo, env=env)
            check_test_file_ran(junit, f"tests/{name}")

    for script, csv_name in BENCHES.items():
        with step(f"benchmark bench/{script}"):
            out_csv = results / csv_name
            run([sys.executable, f"bench/{script}", "--out", str(out_csv)], cwd=repo, env=env)
            if not out_csv.exists():
                raise StepFailed("check", f"{out_csv} was not written")
            written.append(out_csv)
            meta = out_csv.with_suffix(".meta.json")  # attention bench: which SDPA backend ran
            if meta.exists():
                written.append(meta)


def print_written(written: list) -> None:
    print("\n===== OUTPUT FILES (copy these into bench/results/) =====", flush=True)
    for p in written:
        try:
            print(f"\n--- {p} ---\n{p.read_text()}", flush=True)
        except Exception as e:  # noqa: BLE001 - never let printing hide the final status line
            print(f"(could not print {p}: {e!r})", flush=True)


def main() -> None:
    here_repo = Path(__file__).resolve().parents[1]
    if not (here_repo / "kernels").is_dir():  # script copied elsewhere: use the default clone location
        here_repo = REPO_DIR
    if not here_repo.exists():
        run(["git", "clone", REPO_URL, str(here_repo)])
    results = Path(os.environ.get("RESULTS_DIR", str(here_repo.parent / "gpt-cuda-results")))

    written, failed = [], None
    try:
        run_all(here_repo, results, written)
    except StepFailed as e:
        failed = e.step
    except BaseException as e:  # noqa: BLE001 - includes KeyboardInterrupt: still print a final status
        traceback.print_exc()
        failed = f"runner crashed ({e!r})"
    print_written(written)
    # The last line, always:
    print("ALL STEPS PASSED" if failed is None else f"FAILED: {failed}", flush=True)
    sys.exit(0 if failed is None else 1)


if __name__ == "__main__":
    main()
