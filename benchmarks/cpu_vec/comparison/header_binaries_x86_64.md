# CPU vector header binary comparison

Before: `main` at `4a9f4e989b2a06a4d308c8478e33379444c25974`.

After: `vec_to_headeronly_all` at `0b6eec5a87cb97fd861b92466479d9e2680cecca`.

Selected CPU capabilities: DEFAULT, AVX2, AVX512.

Results: 28 identical, 0 different, 0 build failed, 31 skipped.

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
| `SVE256` | `sve/sve_helper.h` | SKIPPED |
| `SVE256` | `sve/vec_bfloat16.h` | SKIPPED |
| `SVE256` | `sve/vec_common_sve.h` | SKIPPED |
| `SVE256` | `sve/vec_double.h` | SKIPPED |
| `SVE256` | `sve/vec_float.h` | SKIPPED |
| `SVE256` | `sve/vec_int.h` | SKIPPED |
| `NEON` | `vec128/vec128.h` | SKIPPED |
| `NEON` | `vec128/vec128_bfloat16_neon.h` | SKIPPED |
| `NEON` | `vec128/vec128_cast_neon.h` | SKIPPED |
| `NEON` | `vec128/vec128_convert.h` | SKIPPED |
| `NEON` | `vec128/vec128_double_neon.h` | SKIPPED |
| `NEON` | `vec128/vec128_float_neon.h` | SKIPPED |
| `NEON` | `vec128/vec128_half_neon.h` | SKIPPED |
| `NEON` | `vec128/vec128_int_aarch64.h` | SKIPPED |
| `NEON` | `vec128/vec128_reduced_precision_common_neon.h` | SKIPPED |
| `NEON` | `vec128/vec128_uint_aarch64.h` | SKIPPED |
| `ZVECTOR` | `vec128/zarch/vec128_zarch.h` | SKIPPED |
| `AVX2` | `vec256/vec256.h` | IDENTICAL |
| `AVX2` | `vec256/vec256_16bit_float.h` | IDENTICAL |
| `AVX2` | `vec256/vec256_bfloat16.h` | IDENTICAL |
| `AVX2` | `vec256/vec256_complex_double.h` | IDENTICAL |
| `AVX2` | `vec256/vec256_complex_float.h` | IDENTICAL |
| `AVX2` | `vec256/vec256_convert.h` | IDENTICAL |
| `AVX2` | `vec256/vec256_double.h` | IDENTICAL |
| `AVX2` | `vec256/vec256_float.h` | IDENTICAL |
| `AVX2` | `vec256/vec256_half.h` | IDENTICAL |
| `AVX2` | `vec256/vec256_int.h` | IDENTICAL |
| `AVX2` | `vec256/vec256_mask.h` | IDENTICAL |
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
| `AVX512` | `vec512/vec512.h` | IDENTICAL |
| `AVX512` | `vec512/vec512_bfloat16.h` | IDENTICAL |
| `AVX512` | `vec512/vec512_complex_double.h` | IDENTICAL |
| `AVX512` | `vec512/vec512_complex_float.h` | IDENTICAL |
| `AVX512` | `vec512/vec512_convert.h` | IDENTICAL |
| `AVX512` | `vec512/vec512_double.h` | IDENTICAL |
| `AVX512` | `vec512/vec512_float.h` | IDENTICAL |
| `AVX512` | `vec512/vec512_float8.h` | IDENTICAL |
| `AVX512` | `vec512/vec512_int.h` | IDENTICAL |
| `AVX512` | `vec512/vec512_mask.h` | IDENTICAL |
