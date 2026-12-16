# CPU vector header binary comparison

Before commit `4a9f4e989b2a06a4d308c8478e33379444c25974`.

After commit `0b6eec5a87cb97fd861b92466479d9e2680cecca`.

Of 59 capability/header pairs, 44 produced bit-for-bit identical
executables on at least one host, 0 differed, 0 failed to build, and
15 were skipped on both hosts. Each match covers the code emitted by
the representative probe. DEFAULT was tested separately on both architectures.

| CPU capability | Header relative to `aten/src/ATen/cpu/vec` | AArch64 | x86-64 |
| --- | --- | --- | --- |
| `DEFAULT` | `functional_base.h` | IDENTICAL | IDENTICAL |
| `DEFAULT` | `functional_bfloat16.h` | IDENTICAL | IDENTICAL |
| `DEFAULT` | `vec.h` | IDENTICAL | IDENTICAL |
| `DEFAULT` | `vec_base.h` | IDENTICAL | IDENTICAL |
| `DEFAULT` | `vec_convert.h` | IDENTICAL | IDENTICAL |
| `DEFAULT` | `vec_mask.h` | IDENTICAL | IDENTICAL |
| `DEFAULT` | `vec_n.h` | IDENTICAL | IDENTICAL |
| `SVE256` | `sve/sve_helper.h` | IDENTICAL | SKIPPED |
| `SVE256` | `sve/vec_bfloat16.h` | IDENTICAL | SKIPPED |
| `SVE256` | `sve/vec_common_sve.h` | IDENTICAL | SKIPPED |
| `SVE256` | `sve/vec_double.h` | IDENTICAL | SKIPPED |
| `SVE256` | `sve/vec_float.h` | IDENTICAL | SKIPPED |
| `SVE256` | `sve/vec_int.h` | IDENTICAL | SKIPPED |
| `NEON` | `vec128/vec128.h` | IDENTICAL | SKIPPED |
| `NEON` | `vec128/vec128_bfloat16_neon.h` | IDENTICAL | SKIPPED |
| `NEON` | `vec128/vec128_cast_neon.h` | IDENTICAL | SKIPPED |
| `NEON` | `vec128/vec128_convert.h` | IDENTICAL | SKIPPED |
| `NEON` | `vec128/vec128_double_neon.h` | IDENTICAL | SKIPPED |
| `NEON` | `vec128/vec128_float_neon.h` | IDENTICAL | SKIPPED |
| `NEON` | `vec128/vec128_half_neon.h` | IDENTICAL | SKIPPED |
| `NEON` | `vec128/vec128_int_aarch64.h` | IDENTICAL | SKIPPED |
| `NEON` | `vec128/vec128_reduced_precision_common_neon.h` | IDENTICAL | SKIPPED |
| `NEON` | `vec128/vec128_uint_aarch64.h` | IDENTICAL | SKIPPED |
| `ZVECTOR` | `vec128/zarch/vec128_zarch.h` | SKIPPED | SKIPPED |
| `AVX2` | `vec256/vec256.h` | SKIPPED | IDENTICAL |
| `AVX2` | `vec256/vec256_16bit_float.h` | SKIPPED | IDENTICAL |
| `AVX2` | `vec256/vec256_bfloat16.h` | SKIPPED | IDENTICAL |
| `AVX2` | `vec256/vec256_complex_double.h` | SKIPPED | IDENTICAL |
| `AVX2` | `vec256/vec256_complex_float.h` | SKIPPED | IDENTICAL |
| `AVX2` | `vec256/vec256_convert.h` | SKIPPED | IDENTICAL |
| `AVX2` | `vec256/vec256_double.h` | SKIPPED | IDENTICAL |
| `AVX2` | `vec256/vec256_float.h` | SKIPPED | IDENTICAL |
| `AVX2` | `vec256/vec256_half.h` | SKIPPED | IDENTICAL |
| `AVX2` | `vec256/vec256_int.h` | SKIPPED | IDENTICAL |
| `AVX2` | `vec256/vec256_mask.h` | SKIPPED | IDENTICAL |
| `VSX` | `vec256/vsx/vec256_bfloat16_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_common_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_complex_double_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_complex_float_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_double_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_float_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_int16_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_int32_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_int64_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_mask_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_qint32_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_qint8_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vec256_quint8_vsx.h` | SKIPPED | SKIPPED |
| `VSX` | `vec256/vsx/vsx_helpers.h` | SKIPPED | SKIPPED |
| `AVX512` | `vec512/vec512.h` | SKIPPED | IDENTICAL |
| `AVX512` | `vec512/vec512_bfloat16.h` | SKIPPED | IDENTICAL |
| `AVX512` | `vec512/vec512_complex_double.h` | SKIPPED | IDENTICAL |
| `AVX512` | `vec512/vec512_complex_float.h` | SKIPPED | IDENTICAL |
| `AVX512` | `vec512/vec512_convert.h` | SKIPPED | IDENTICAL |
| `AVX512` | `vec512/vec512_double.h` | SKIPPED | IDENTICAL |
| `AVX512` | `vec512/vec512_float.h` | SKIPPED | IDENTICAL |
| `AVX512` | `vec512/vec512_float8.h` | SKIPPED | IDENTICAL |
| `AVX512` | `vec512/vec512_int.h` | SKIPPED | IDENTICAL |
| `AVX512` | `vec512/vec512_mask.h` | SKIPPED | IDENTICAL |
