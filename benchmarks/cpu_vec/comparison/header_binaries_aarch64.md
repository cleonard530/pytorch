# CPU vector header binary comparison

Before: `4a9f4e989b2a06a4d308c8478e33379444c25974` at `4a9f4e989b2a06a4d308c8478e33379444c25974`.

After: `0b6eec5a87cb97fd861b92466479d9e2680cecca` at `0b6eec5a87cb97fd861b92466479d9e2680cecca`.

Selected CPU capabilities: DEFAULT, NEON, SVE256.

Results: 23 identical, 0 different, 0 build failed, 36 skipped.

Each match covers the code emitted by the representative probe.

| CPU capability | Header relative to `aten/src/ATen/cpu/vec` | Result |
| --- | --- | --- |
| `DEFAULT` | `functional_base.h` | IDENTICAL |
| `DEFAULT` | `functional_bfloat16.h` | IDENTICAL |
| `DEFAULT` | `vec.h` | IDENTICAL |
| `DEFAULT` | `vec_base.h` | IDENTICAL |
| `DEFAULT` | `vec_convert.h` | IDENTICAL |
| `DEFAULT` | `vec_mask.h` | IDENTICAL |
| `DEFAULT` | `vec_n.h` | IDENTICAL |
| `SVE256` | `sve/sve_helper.h` | IDENTICAL |
| `SVE256` | `sve/vec_bfloat16.h` | IDENTICAL |
| `SVE256` | `sve/vec_common_sve.h` | IDENTICAL |
| `SVE256` | `sve/vec_double.h` | IDENTICAL |
| `SVE256` | `sve/vec_float.h` | IDENTICAL |
| `SVE256` | `sve/vec_int.h` | IDENTICAL |
| `NEON` | `vec128/vec128.h` | IDENTICAL |
| `NEON` | `vec128/vec128_bfloat16_neon.h` | IDENTICAL |
| `NEON` | `vec128/vec128_cast_neon.h` | IDENTICAL |
| `NEON` | `vec128/vec128_convert.h` | IDENTICAL |
| `NEON` | `vec128/vec128_double_neon.h` | IDENTICAL |
| `NEON` | `vec128/vec128_float_neon.h` | IDENTICAL |
| `NEON` | `vec128/vec128_half_neon.h` | IDENTICAL |
| `NEON` | `vec128/vec128_int_aarch64.h` | IDENTICAL |
| `NEON` | `vec128/vec128_reduced_precision_common_neon.h` | IDENTICAL |
| `NEON` | `vec128/vec128_uint_aarch64.h` | IDENTICAL |
| `ZVECTOR` | `vec128/zarch/vec128_zarch.h` | SKIPPED |
| `AVX2` | `vec256/vec256.h` | SKIPPED |
| `AVX2` | `vec256/vec256_16bit_float.h` | SKIPPED |
| `AVX2` | `vec256/vec256_bfloat16.h` | SKIPPED |
| `AVX2` | `vec256/vec256_complex_double.h` | SKIPPED |
| `AVX2` | `vec256/vec256_complex_float.h` | SKIPPED |
| `AVX2` | `vec256/vec256_convert.h` | SKIPPED |
| `AVX2` | `vec256/vec256_double.h` | SKIPPED |
| `AVX2` | `vec256/vec256_float.h` | SKIPPED |
| `AVX2` | `vec256/vec256_half.h` | SKIPPED |
| `AVX2` | `vec256/vec256_int.h` | SKIPPED |
| `AVX2` | `vec256/vec256_mask.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_bfloat16_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_common_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_complex_double_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_complex_float_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_double_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_float_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_int16_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_int32_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_int64_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_mask_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_qint32_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_qint8_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vec256_quint8_vsx.h` | SKIPPED |
| `VSX` | `vec256/vsx/vsx_helpers.h` | SKIPPED |
| `AVX512` | `vec512/vec512.h` | SKIPPED |
| `AVX512` | `vec512/vec512_bfloat16.h` | SKIPPED |
| `AVX512` | `vec512/vec512_complex_double.h` | SKIPPED |
| `AVX512` | `vec512/vec512_complex_float.h` | SKIPPED |
| `AVX512` | `vec512/vec512_convert.h` | SKIPPED |
| `AVX512` | `vec512/vec512_double.h` | SKIPPED |
| `AVX512` | `vec512/vec512_float.h` | SKIPPED |
| `AVX512` | `vec512/vec512_float8.h` | SKIPPED |
| `AVX512` | `vec512/vec512_int.h` | SKIPPED |
| `AVX512` | `vec512/vec512_mask.h` | SKIPPED |
