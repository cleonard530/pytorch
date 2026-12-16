"""Build and run CPU vector benchmarks and save the measurements."""

import csv
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


REPO_ROOT = Path(__file__).resolve().parents[2]
BINARY_DIR = REPO_ROOT / "agent_space/cpu-vec-bench"
OUTPUT_DIR = REPO_ROOT / "benchmarks/cpu_vec/comparison"
CAPABILITIES = ("DEFAULT", "AVX2", "AVX512")
CPU = min(os.sched_getaffinity(0))

BASELINE_REF = "main"
MIGRATION_REF = "vec_to_headeronly_all"
BUILD_DIR = REPO_ROOT / "build"
COMPILER = "c++"

ISA_FLAGS = {
    "DEFAULT": (),
    "AVX2": ("-mavx2", "-mfma", "-mf16c"),
    "AVX512": ("-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mfma"),
}


def compile_benchmarks():
    commits = {}
    installed_includes = sorted(BUILD_DIR.glob("install/*/torch/include"))
    source = Path(__file__).with_name("vectorized.cpp").resolve()
    for variant, ref in (("before", BASELINE_REF), ("after", MIGRATION_REF)):
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
        commits[variant] = commit
        print(f"Preparing {variant} headers from {ref} ({commit[:12]})", flush=True)
        with TemporaryDirectory(dir=BINARY_DIR) as directory:
            root = Path(directory)
            archive = root / "headers.tar"
            subprocess.run(
                [
                    "git",
                    "archive",
                    "--output",
                    str(archive),
                    commit,
                    "aten/src/ATen",
                    "c10",
                    "torch/headeronly",
                ],
                cwd=REPO_ROOT,
                check=True,
            )
            subprocess.run(["tar", "-xf", str(archive), "-C", directory], check=True)

            for capability in CAPABILITIES:
                print(f"Compiling {variant} {capability}", flush=True)
                binary = root / f"{variant}-{capability}"
                flags = ["-DBENCHMARK_ATEN_VEC"] if variant == "before" else []
                subprocess.run(
                    [
                        COMPILER,
                        "-std=c++20",
                        "-O3",
                        "-DNDEBUG",
                        f"-DCPU_CAPABILITY={capability}",
                        f"-DCPU_CAPABILITY_{capability}",
                        *ISA_FLAGS[capability],
                        *flags,
                        f"-I{root / 'aten/src'}",
                        f"-I{root}",
                        f"-I{BUILD_DIR}",
                        f"-I{BUILD_DIR / 'aten/src'}",
                        f"-I{BUILD_DIR / 'include'}",
                        *(f"-I{path}" for path in installed_includes),
                        str(source),
                        "-o",
                        str(binary),
                    ],
                    check=True,
                )
                binary.replace(BINARY_DIR / binary.name)
    return commits


def main():
    BINARY_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    commits = compile_benchmarks()

    samples = defaultdict(list)
    csv_paths = []
    for capability in CAPABILITIES:
        for run, variant in enumerate(("before", "after", "after", "before") * 2, 1):
            print(f"Running {capability} {variant} ({run}/8)", flush=True)
            binary = BINARY_DIR / f"{variant}-{capability}"
            path = OUTPUT_DIR / f"{capability}-{run:02d}-{variant}.csv"
            with path.open("w") as output:
                subprocess.run(
                    ["taskset", "-c", str(CPU), str(binary.resolve())],
                    stdout=output,
                    check=True,
                )
            csv_paths.append(path)
            with path.open(newline="") as source:
                for row in csv.DictReader(source):
                    key = (capability, row["operation"], row["elements"])
                    samples[key, variant].append(float(row["median_ns_per_element"]))

    report = OUTPUT_DIR / "results2.md"
    with report.open("w") as output:
        output.write(
            "# CPU Vectorized benchmark results\n\n"
            f"Before commit: `{commits['before']}`\n\n"
            f"After commit: `{commits['after']}`\n\n"
            f"Pinned to logical CPU {CPU}. Times are in ns per element. "
            "Each value is the median of four process medians. "
            "Ranges show the lowest and highest process medians. "
            "Positive change means the after binary took longer.\n\n"
            "| Capability | Operation | Elements | Before | After | Change | "
            "Main range | Migration range |\n"
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        )
        for (capability, operation, count), variant in samples:
            if variant != "before":
                continue
            key = (capability, operation, count)
            before_runs = samples[key, "before"]
            after_runs = samples[key, "after"]
            if len(before_runs) != 4 or len(after_runs) != 4:
                raise ValueError(f"Expected four runs per variant for {key}")
            before = median(before_runs)
            after = median(after_runs)
            output.write(
                f"| {capability} | {operation} | {count} | {before:.4f} | "
                f"{after:.4f} | {(after / before - 1) * 100:+.1f}% | "
                f"{min(before_runs):.4f}–{max(before_runs):.4f} | "
                f"{min(after_runs):.4f}–{max(after_runs):.4f} |\n"
            )
    for path in csv_paths:
        path.unlink()
    print(f"Saved report to {report}", flush=True)


if __name__ == "__main__":
    main()
