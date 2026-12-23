mod cosine;
mod dot;
mod euclidean;
pub(crate) mod int8;
mod simd;

pub use cosine::CosineDistance;
pub use dot::DotProductDistance;
pub use euclidean::EuclideanDistance;

use crate::types::DistanceMetricKind;

/// All distance functions return a *distance* (lower = more similar).
/// For cosine: distance = 1 - cosine_similarity
/// For dot product: distance = -dot_product (negate so lower = higher similarity)
/// For euclidean: distance = L2 distance
pub trait DistanceMetric: Send + Sync {
    fn distance(&self, a: &[f32], b: &[f32]) -> f32;
}

/// Monomorphized distance dispatch for the hot path.
///
/// Unlike `Box<dyn DistanceMetric>`, this `Copy` enum lets the compiler inline
/// `distance` into the index inner loops (a vtable call cannot be inlined),
/// which in turn lets LLVM auto-vectorize the per-dimension reduction. Same
/// math as the trait impls — both share the `#[inline]` free functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Cosine,
    Euclidean,
    DotProduct,
}

impl Metric {
    #[inline]
    pub fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Metric::Cosine => cosine::cosine(a, b),
            Metric::Euclidean => euclidean::euclidean(a, b),
            Metric::DotProduct => dot::dot(a, b),
        }
    }

    /// Per-vector factor that indexes cache next to each vector, so a cosine
    /// comparison costs one dot product instead of a dot plus two norms:
    /// `1/|v|` for cosine (0 for a zero vector), 1 for the other metrics.
    #[inline]
    pub fn norm_factor(&self, v: &[f32]) -> f32 {
        match self {
            Metric::Cosine => {
                let norm = (-dot::dot(v, v)).sqrt();
                if norm == 0.0 {
                    0.0
                } else {
                    1.0 / norm
                }
            }
            Metric::Euclidean | Metric::DotProduct => 1.0,
        }
    }

    /// `distance(a, b)` from each side's cached `norm_factor`. Equal to
    /// `distance` up to float rounding; a zero vector still scores 1.0 under
    /// cosine, because its factor is 0.
    #[inline]
    pub fn distance_cached(&self, a: &[f32], a_factor: f32, b: &[f32], b_factor: f32) -> f32 {
        match self {
            // dot() returns -(a . b), so this is 1 - cos(a, b). Rounding can
            // push parallel vectors a ulp below 0; clamp them back (NaN passes).
            Metric::Cosine => {
                let d = 1.0 + dot::dot(a, b) * a_factor * b_factor;
                if d < 0.0 {
                    0.0
                } else {
                    d
                }
            }
            Metric::Euclidean => euclidean::euclidean(a, b),
            Metric::DotProduct => dot::dot(a, b),
        }
    }
}

pub fn metric_for_kind(kind: DistanceMetricKind) -> Metric {
    match kind {
        DistanceMetricKind::Cosine => Metric::Cosine,
        DistanceMetricKind::Euclidean => Metric::Euclidean,
        DistanceMetricKind::DotProduct => Metric::DotProduct,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_cached_matches_distance() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(7);
        for m in [Metric::Cosine, Metric::Euclidean, Metric::DotProduct] {
            for dim in [1usize, 3, 8, 17, 384, 768, 769] {
                let a: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let b: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let want = m.distance(&a, &b);
                let got = m.distance_cached(&a, m.norm_factor(&a), &b, m.norm_factor(&b));
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "{m:?} dim={dim}: {got} vs {want}"
                );
            }
        }
        // A zero vector keeps cosine's 1.0, from either side.
        let z = [0.0f32; 4];
        let v = [1.0f32, 2.0, 3.0, 4.0];
        let c = Metric::Cosine;
        assert_eq!(
            c.distance_cached(&z, c.norm_factor(&z), &v, c.norm_factor(&v)),
            1.0
        );
        assert_eq!(
            c.distance_cached(&v, c.norm_factor(&v), &z, c.norm_factor(&z)),
            1.0
        );
        assert_eq!(c.distance(&z, &v), 1.0);
    }

    /// Not a correctness test. Run manually:
    /// `cargo test -p vxdb-core --release -- --ignored bench_distance --nocapture`
    #[test]
    #[ignore = "micro-benchmark, run explicitly in release mode"]
    fn bench_distance_throughput() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        use std::time::Instant;
        const DIM: usize = 768;
        const ROWS: usize = 20_000;
        const REPS: usize = 10;
        let mut rng = StdRng::seed_from_u64(42);
        let data: Vec<f32> = (0..DIM * ROWS)
            .map(|_| rng.gen_range(-1.0f32..1.0))
            .collect();
        let q: Vec<f32> = (0..DIM).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

        let mut acc = 0.0f32;
        let t = Instant::now();
        for _ in 0..REPS {
            for row in data.chunks_exact(DIM) {
                acc += cosine::cosine_scalar(row, &q);
            }
        }
        let scalar = t.elapsed();

        let mut acc2 = 0.0f32;
        let t = Instant::now();
        for _ in 0..REPS {
            for row in data.chunks_exact(DIM) {
                acc2 += Metric::Cosine.distance(row, &q);
            }
        }
        let dispatch = t.elapsed();

        let per = |d: std::time::Duration| d.as_nanos() as f64 / (ROWS * REPS) as f64;
        eprintln!(
            "cosine 768d  scalar:   {:>8.1} ns/vec  (acc={acc})",
            per(scalar)
        );
        eprintln!(
            "cosine 768d  dispatch: {:>8.1} ns/vec  (acc={acc2})",
            per(dispatch)
        );
        eprintln!("speedup: {:.2}x", per(scalar) / per(dispatch));
    }
}
