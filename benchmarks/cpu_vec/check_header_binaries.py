#!/usr/bin/env python3
"""Compare representative executables for the migrated PR #209821 headers."""

import argparse
import filecmp
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from run_comparison import (
    BASELINE_REF,
    BUILD_DIR,
    COMPILER,
    ISA_FLAGS,
    MIGRATION_REF,
    REPO_ROOT,
)


# PR #209821 changed ATen vector headers with header-only counterparts.
# Each probe names the API exercised or the scalar used in a vector operation.
HEADERS = {
    "DEFAULT": {
        "functional_base.h": "reduce",
        "functional_bfloat16.h": "reduce_bf16",
        "vec.h": "float",
        "vec_base.h": "float",
        "vec_convert.h": "convert",
        "vec_mask.h": "mask",
        "vec_n.h": "array",
    },
    "SVE256": {
        "sve/sve_helper.h": "sve",
        "sve/vec_bfloat16.h": "c10::BFloat16,c10::Half",
        "sve/vec_common_sve.h": "c10::BFloat16,c10::Half",
        "sve/vec_double.h": "double",
        "sve/vec_float.h": "float",
        "sve/vec_int.h": "int8_t,int16_t,int32_t,int64_t",
    },
    "NEON": {
        "vec128/vec128.h": "float",
        "vec128/vec128_bfloat16_neon.h": "c10::BFloat16",
        "vec128/vec128_cast_neon.h": "cast",
        "vec128/vec128_convert.h": "convert",
        "vec128/vec128_double_neon.h": "double",
        "vec128/vec128_float_neon.h": "float",
        "vec128/vec128_half_neon.h": "c10::Half",
        "vec128/vec128_int_aarch64.h": "int8_t,int16_t,int32_t,int64_t",
        "vec128/vec128_reduced_precision_common_neon.h": "c10::Half",
        "vec128/vec128_uint_aarch64.h": "uint8_t",
    },
    "ZVECTOR": {
        "vec128/zarch/vec128_zarch.h": "float,double,int8_t,int16_t,int32_t,int64_t,c10::complex<float>,c10::complex<double>",
    },
    "AVX2": {
        "vec256/vec256.h": "float",
        "vec256/vec256_16bit_float.h": "c10::Half,c10::BFloat16",
        "vec256/vec256_bfloat16.h": "c10::BFloat16",
        "vec256/vec256_complex_double.h": "c10::complex<double>",
        "vec256/vec256_complex_float.h": "c10::complex<float>",
        "vec256/vec256_convert.h": "convert_bytes",
        "vec256/vec256_double.h": "double",
        "vec256/vec256_float.h": "float",
        "vec256/vec256_half.h": "c10::Half",
        "vec256/vec256_int.h": "int8_t,uint8_t,int16_t,int32_t,int64_t",
        "vec256/vec256_mask.h": "mask",
    },
    "VSX": {
        "vec256/vsx/vec256_bfloat16_vsx.h": "c10::BFloat16",
        "vec256/vsx/vec256_common_vsx.h": "float",
        "vec256/vsx/vec256_complex_double_vsx.h": "c10::complex<double>",
        "vec256/vsx/vec256_complex_float_vsx.h": "c10::complex<float>",
        "vec256/vsx/vec256_double_vsx.h": "double",
        "vec256/vsx/vec256_float_vsx.h": "float",
        "vec256/vsx/vec256_int16_vsx.h": "int16_t",
        "vec256/vsx/vec256_int32_vsx.h": "int32_t",
        "vec256/vsx/vec256_int64_vsx.h": "int64_t",
        "vec256/vsx/vec256_mask_vsx.h": "mask",
        "vec256/vsx/vec256_qint32_vsx.h": "c10::qint32",
        "vec256/vsx/vec256_qint8_vsx.h": "c10::qint8",
        "vec256/vsx/vec256_quint8_vsx.h": "c10::quint8",
        "vec256/vsx/vsx_helpers.h": "vsx",
    },
    "AVX512": {
        "vec512/vec512.h": "float",
        "vec512/vec512_bfloat16.h": "c10::BFloat16,c10::Half",
        "vec512/vec512_complex_double.h": "c10::complex<double>",
        "vec512/vec512_complex_float.h": "c10::complex<float>",
        "vec512/vec512_convert.h": "convert_bytes",
        "vec512/vec512_double.h": "double",
        "vec512/vec512_float.h": "float",
        "vec512/vec512_float8.h": "fp8",
        "vec512/vec512_int.h": "int8_t,uint8_t,int16_t,int32_t,int64_t",
        "vec512/vec512_mask.h": "mask",
    },
}

PROBES = {
    "reduce": """
extern "C" float probe(const float* input, int64_t count) {
  return at::vec::reduce_all<float>(
      [](auto a, auto b) { return a + b; }, input, count);
}
""",
    "reduce_bf16": """
extern "C" float probe(const c10::BFloat16* input, int64_t count) {
  return at::vec::reduce_all<c10::BFloat16>(
      [](auto a, auto b) { return a + b; }, input, count);
}
""",
    "convert_bytes": """
extern "C" void narrow(const float* src, int8_t* out) {
  using Vec = at::vec::VectorizedN<float, 1>;
  at::vec::convert<int8_t, 1, float, 1>(Vec::loadu(src)).store(out, Vec::size());
}
extern "C" void round_narrow(const float* src, uint8_t* out) {
  using Vec = at::vec::VectorizedN<float, 1>;
  at::vec::round_convert<uint8_t, 1, float, 1>(Vec::loadu(src))
      .store(out, Vec::size());
}
extern "C" void widen(const int8_t* src, float* out) {
  using Vec = at::vec::VectorizedN<int8_t, 1>;
  at::vec::convert<float, 1, int8_t, 1>(Vec::loadu(src)).store(out);
}
""",
    "array": """
extern "C" void probe(const float* a, const float* b, float* out) {
  using Vec = at::vec::VectorizedN<float, 2>;
  (Vec::loadu(a) + Vec::loadu(b)).store(out);
}
""",
    "convert": """
extern "C" void probe(const float* a, int32_t* out) {
  auto src = at::vec::VectorizedN<float, 1>::loadu(a);
  at::vec::convert<int32_t, 1, float, 1>(src).store(out);
}
""",
    "cast": """
extern "C" void probe(const float* a, int32_t* out) {
  at::vec::cast<int32_t>(at::vec::Vectorized<float>::loadu(a)).store(out);
}
""",
    "mask": """
extern "C" void probe(float* input, int32_t* mask, float* out) {
  at::vec::VecMask<int32_t, 1>::from(mask).loadu<float, 1>(input).store(out);
}
""",
    "fp8": """
extern "C" void probe(const __m128i* a, __m512* out) {
  at::vec::cvtfp8e4m3_fp32(*a, *out);
}
""",
    "sve": """
extern "C" void probe(const float* input, float* out) {
  svst1_f32(ptrue, out, svadd_f32_x(ptrue, svld1_f32(ptrue, input), ONE_F32));
}
""",
    "vsx": """
extern "C" void probe(const vint32* a, vuint32* out) {
  *out = make_vuint(*a);
}
""",
}

FLAGS = {
    **ISA_FLAGS,
    "NEON": (),
    "SVE256": (
        "-march=armv8-a+sve+bf16",
        "-msve-vector-bits=256",
        "-D__ARM_FEATURE_BF16",
    ),
    "VSX": ("-mvsx", "-mcpu=power8"),
    "ZVECTOR": ("-mvx", "-mzvector"),
}

HOST_CAPABILITIES = {
    "x86_64": ("DEFAULT", "AVX2", "AVX512"),
    "aarch64": ("DEFAULT", "NEON", "SVE256"),
    "ppc64le": ("DEFAULT", "VSX"),
    "s390x": ("DEFAULT", "ZVECTOR"),
}


def probe_source(header, probe):
    if probe in PROBES:
        body = PROBES[probe]
    else:
        bodies = []
        for index, scalar in enumerate(probe.split(",")):
            quantized = scalar in {"c10::qint32", "c10::qint8", "c10::quint8"}
            value = "x" if quantized else "x + Vec::loadu(b)"
            bodies.append(f"""
extern "C" void probe_{index}(const {scalar}* a, const {scalar}* b, {scalar}* out) {{
  using Vec = at::vec::Vectorized<{scalar}>;
  auto x = Vec::loadu(a);
  ({value}).store(out);
}}
""")
        body = "\n".join(bodies)
    return (
        "#include <ATen/cpu/vec/functional.h>\n"
        "#include <ATen/cpu/vec/vec_convert.h>\n"
        "#include <ATen/cpu/vec/vec_mask.h>\n"
        f"#include <ATen/cpu/vec/{header}>\n"
        f"{body}\nint main() {{ return 0; }}\n"
    )


def extract_headers(ref, directory):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()
    archive = directory / "headers.tar"
    subprocess.run(
        [
            "git", "archive", "--output", str(archive), commit,
            "aten/src/ATen", "c10", "torch/headeronly",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(["tar", "-xf", str(archive), "-C", str(directory)], check=True)
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", default=BASELINE_REF)
    parser.add_argument("--after", default=MIGRATION_REF)
    parser.add_argument("--capability", choices=HEADERS, action="append")
    parser.add_argument(
        "--report", type=Path, default=Path(__file__).parent / "comparison/header_binaries.md"
    )
    parser.add_argument("headers", nargs="*", help="Optional ATen vector header paths")
    args = parser.parse_args()
    capabilities = args.capability or HOST_CAPABILITIES.get(
        platform.machine(), ("DEFAULT",)
    )
    requested = {
        name.removeprefix("aten/src/ATen/cpu/vec/").removeprefix("ATen/cpu/vec/")
        for name in args.headers
    }
    known = {header for group in HEADERS.values() for header in group}
    if requested - known:
        parser.error(f"No probe for {', '.join(sorted(requested - known))}")
    cases = [
        (capability, header, probe)
        for capability, group in HEADERS.items()
        for header, probe in group.items()
        if not requested or header in requested
    ]
    output = REPO_ROOT / "agent_space/cpu-vec-header-binaries"
    output.mkdir(parents=True, exist_ok=True)
    installed = sorted(BUILD_DIR.glob("install/*/torch/include"))
    counts = {"IDENTICAL": 0, "DIFFERENT": 0, "BUILD FAILED": 0, "SKIPPED": 0}
    commits = {}
    rows = []
    with TemporaryDirectory(dir=output) as scratch:
        root = Path(scratch)
        trees = {label: root / label for label in ("before", "after")}
        for label, ref in (("before", args.before), ("after", args.after)):
            trees[label].mkdir()
            commits[label] = extract_headers(ref, trees[label])
            print(f"{label}: {commits[label]}", flush=True)
        source = root / "probe.cpp"
        for capability, header, probe in cases:
            if capability not in capabilities:
                status = "SKIPPED"
            else:
                source.write_text(probe_source(header, probe))
                base = output / capability / Path(header).with_suffix("")
                base.mkdir(parents=True, exist_ok=True)
                cpu = "DEFAULT" if capability == "NEON" else capability
                try:
                    for label, tree in trees.items():
                        binary = root / label / "probe"
                        subprocess.run(
                            [
                                COMPILER, "-std=c++20", "-O3", "-DNDEBUG",
                                f"-DCPU_CAPABILITY={cpu}", f"-DCPU_CAPABILITY_{cpu}",
                                *FLAGS[capability], "-Wl,--no-gc-sections",
                                f"-I{tree / 'aten/src'}", f"-I{tree}",
                                f"-I{BUILD_DIR}", f"-I{BUILD_DIR / 'aten/src'}",
                                f"-I{BUILD_DIR / 'include'}",
                                *(f"-I{path}" for path in installed),
                                str(source), "-o", str(binary),
                            ],
                            check=True,
                        )
                        binary.replace(base / label)
                    same = filecmp.cmp(base / "before", base / "after", shallow=False)
                    status = "IDENTICAL" if same else "DIFFERENT"
                except subprocess.CalledProcessError:
                    status = "BUILD FAILED"
            counts[status] += 1
            rows.append(f"| `{capability}` | `{header}` | {status} |")
            print(f"{capability:8} {status:12} {header}", flush=True)
    summary = ", ".join(f"{count} {status.lower()}" for status, count in counts.items())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        "# CPU vector header binary comparison\n\n"
        f"Before: `{args.before}` at `{commits['before']}`.\n\n"
        f"After: `{args.after}` at `{commits['after']}`.\n\n"
        f"Selected CPU capabilities: {', '.join(capabilities)}.\n\n"
        f"Results: {summary}.\n\n"
        "Each match covers the code emitted by the representative probe.\n\n"
        "| CPU capability | Header relative to `aten/src/ATen/cpu/vec` | Result |\n"
        "| --- | --- | --- |\n"
        + "\n".join(rows)
        + "\n",
        encoding="utf-8",
    )
    print(summary)
    print(f"Saved report to {args.report}")
    return int(bool(counts["DIFFERENT"] or counts["BUILD FAILED"]))


if __name__ == "__main__":
    raise SystemExit(main())
