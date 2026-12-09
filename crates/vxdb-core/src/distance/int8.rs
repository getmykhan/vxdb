//! 1-byte copies of float vectors, a quarter of the memory to read per compare.
//!
//! A copy holds `round(x * 127 / max|x|)` per dimension, plus one factor that
//! turns an integer dot product back into a cosine:
//! `cos(a, b) ~= dot(a, b) * scale_a * scale_b`.

/// Longest vector whose dot product fits an `i32` (128 * 128 * 65,536 = 2^30).
pub(crate) const MAX_DIM: usize = 1 << 16;

/// This CPU has an instruction that makes `dot` faster than the float kernels.
// ponytail: ARM only. AVX2 and AVX-VNNI kernels need timing on a real x86 machine.
pub(crate) fn fast() -> bool {
    #[cfg(target_arch = "aarch64")]
    return std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(target_arch = "aarch64"))]
    false
}

/// Write the copy of `v` to `out` and return its scale. `norm` is the vector's
/// cosine `norm_factor`. A NaN in `v` gives a NaN scale, so distances stay NaN.
pub(crate) fn encode(v: &[f32], norm: f32, out: &mut [i8]) -> f32 {
    assert_eq!(v.len(), out.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of every aarch64 target, and the lengths match.
    let (max, done) = unsafe { neon::max_abs(v) };
    #[cfg(not(target_arch = "aarch64"))]
    let (max, done) = (0f32, 0);
    let max = v[done..].iter().fold(max, |m, x| m.max(x.abs()));
    if max == 0.0 {
        out.fill(0);
        return norm * 0.0;
    }
    let k = 127.0 / max;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: as above.
    let done = unsafe { neon::quantize(v, k, out) };
    for (o, x) in out[done..].iter_mut().zip(&v[done..]) {
        *o = (x * k).round() as i8;
    }
    norm / k
}

/// Integer dot product, exact up to `MAX_DIM` dimensions.
#[inline]
pub(crate) fn dot(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    if fast() {
        // SAFETY: the CPU has the instruction.
        return unsafe { neon::dot(a, b) };
    }
    dot_portable(a, b)
}

fn dot_portable(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// Largest `|x|` over the whole 16-float steps, and where they end.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn max_abs(v: &[f32]) -> (f32, usize) {
        let mut max = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 16 <= v.len() {
            for (j, m) in max.iter_mut().enumerate() {
                // maxnm skips a NaN, like f32::max.
                *m = vmaxnmq_f32(*m, vabsq_f32(vld1q_f32(v.as_ptr().add(i + 4 * j))));
            }
            i += 16;
        }
        let m = vmaxnmq_f32(vmaxnmq_f32(max[0], max[1]), vmaxnmq_f32(max[2], max[3]));
        (vmaxnmvq_f32(m), i)
    }

    /// `round(x * k)` for the whole 16-float steps; returns where they end.
    /// `out` must be as long as `v`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn quantize(v: &[f32], k: f32, out: &mut [i8]) -> usize {
        let mut i = 0;
        while i + 16 <= v.len() {
            let mut w = [vdupq_n_s32(0); 4];
            for (j, w) in w.iter_mut().enumerate() {
                // vcvta rounds halves away from zero, like f32::round.
                *w = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(v.as_ptr().add(i + 4 * j)), k));
            }
            let lo = vcombine_s16(vqmovn_s32(w[0]), vqmovn_s32(w[1]));
            let hi = vcombine_s16(vqmovn_s32(w[2]), vqmovn_s32(w[3]));
            vst1q_s8(
                out.as_mut_ptr().add(i),
                vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi)),
            );
            i += 16;
        }
        i
    }

    /// `vdotq_s32`, which is not stable at our minimum Rust version.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn sdot(mut acc: int32x4_t, x: int8x16_t, y: int8x16_t) -> int32x4_t {
        std::arch::asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
            inout(vreg) acc, in(vreg) x, in(vreg) y,
            options(pure, nomem, nostack, preserves_flags));
        acc
    }

    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [vdupq_n_s32(0); 4];
        let mut i = 0;
        while i + 64 <= n {
            for (j, s) in acc.iter_mut().enumerate() {
                let at = i + 16 * j;
                *s = sdot(*s, vld1q_s8(pa.add(at)), vld1q_s8(pb.add(at)));
            }
            i += 64;
        }
        while i + 16 <= n {
            acc[0] = sdot(acc[0], vld1q_s8(pa.add(i)), vld1q_s8(pb.add(i)));
            i += 16;
        }
        let sum = vaddvq_s32(vaddq_s32(
            vaddq_s32(acc[0], acc[1]),
            vaddq_s32(acc[2], acc[3]),
        ));
        sum + super::dot_portable(&a[i..n], &b[i..n])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::Metric;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    // Lengths around the 16- and 64-byte steps of the SIMD loops.
    const DIMS: [usize; 12] = [1, 2, 3, 15, 16, 17, 63, 64, 65, 100, 768, 771];

    fn random(rng: &mut StdRng, d: usize, scale: f32) -> Vec<f32> {
        (0..d)
            .map(|_| rng.gen_range(-1.0f32..1.0) * scale)
            .collect()
    }

    fn copy_of(v: &[f32], norm: f32) -> (Vec<i8>, f32) {
        let mut out = vec![99; v.len()];
        let scale = encode(v, norm, &mut out);
        (out, scale)
    }

    #[test]
    fn encode_maps_the_largest_value_to_127() {
        let mut rng = StdRng::seed_from_u64(1);
        for d in DIMS {
            for size in [1e-30f32, 1.0, 1e30] {
                let v = random(&mut rng, d, size);
                let max = v.iter().fold(0f32, |m, x| m.max(x.abs()));
                let want: Vec<i8> = v
                    .iter()
                    .map(|x| (x * (127.0 / max)).round() as i8)
                    .collect();
                let (got, scale) = copy_of(&v, 2.0);
                assert_eq!(got, want, "d={d} size={size}");
                assert_eq!(scale, 2.0 / (127.0 / max));
                assert!(got.iter().any(|c| c.unsigned_abs() == 127));
            }
        }
    }

    #[test]
    fn encode_takes_any_float() {
        for d in [3, 16, 40] {
            assert_eq!(
                copy_of(&vec![0.0; d], 0.0),
                (vec![0; d], 0.0),
                "zero vector"
            );
            assert!(
                copy_of(&vec![f32::NAN; d], f32::NAN).1.is_nan(),
                "NaN stays NaN"
            );
            // Too small for 127 / max to stay finite: the norm factor is 0 here.
            let (_, scale) = copy_of(&vec![1e-40; d], 0.0);
            assert_eq!(scale, 0.0);
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut v = vec![1.0; d];
                v[d - 1] = bad;
                copy_of(&v, Metric::Cosine.norm_factor(&v)); // must not panic
            }
        }
    }

    #[test]
    fn dot_is_exact() {
        let mut rng = StdRng::seed_from_u64(2);
        for d in DIMS {
            let mut pairs = vec![
                (vec![127i8; d], vec![-127i8; d]),
                (vec![-128; d], vec![-128; d]),
            ];
            pairs.push((
                (0..d).map(|_| rng.gen()).collect(),
                (0..d).map(|_| rng.gen()).collect(),
            ));
            for (a, b) in pairs {
                let want: i32 = a.iter().zip(&b).map(|(&x, &y)| x as i32 * y as i32).sum();
                assert_eq!(dot(&a, &b), want, "d={d}");
                assert_eq!(dot_portable(&a, &b), want, "d={d}");
            }
        }
        assert_eq!(
            dot(&[127; MAX_DIM], &[127; MAX_DIM]),
            127 * 127 * MAX_DIM as i32
        );
        assert_eq!(dot(&[1; 20], &[1; 7]), 7, "stops at the shorter slice");
    }

    #[test]
    fn copies_give_close_cosine_distances() {
        let mut rng = StdRng::seed_from_u64(3);
        let m = Metric::Cosine;
        for d in [16, 100, 768] {
            for _ in 0..50 {
                let (a, b) = (random(&mut rng, d, 3.0), random(&mut rng, d, 0.01));
                let ((ca, sa), (cb, sb)) = (
                    copy_of(&a, m.norm_factor(&a)),
                    copy_of(&b, m.norm_factor(&b)),
                );
                let got = 1.0 - dot(&ca, &cb) as f32 * sa * sb;
                let want = m.distance(&a, &b);
                assert!((got - want).abs() < 0.01, "d={d}: {got} vs {want}");
            }
        }
    }
}
