use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::distance::Metric;
use crate::error::{VexError, VexResult};
use crate::types::{Metadata, SearchResult, VectorData};

use super::VectorIndex;

/// A distance with a total order, for the top-k heap. `-0.0` is folded into
/// `0.0` so the two tie like they did under `partial_cmp`, and NaN of either
/// sign ranks last (`total_cmp` alone puts a negative NaN first).
#[derive(Clone, Copy)]
struct OrdDist(f32);

impl OrdDist {
    fn new(d: f32) -> Self {
        Self(if d.is_nan() { f32::INFINITY } else { d + 0.0 })
    }
}

impl PartialEq for OrdDist {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for OrdDist {}

impl PartialOrd for OrdDist {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdDist {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

pub struct FlatIndex {
    dimension: usize,
    metric: Metric,
    /// Every vector back to back: slot `i` is `data[i * dimension..][..dimension]`.
    /// One allocation streams through the cache faster than one per vector.
    data: Vec<f32>,
    /// `metric.norm_factor` of each vector, one per slot.
    norms: Vec<f32>,
    ids: Vec<String>,
    metadata: Vec<Metadata>,
    id_to_idx: HashMap<String, usize>,
}

impl FlatIndex {
    pub fn new(dimension: usize, metric: Metric) -> Self {
        Self {
            dimension,
            metric,
            data: Vec::new(),
            norms: Vec::new(),
            ids: Vec::new(),
            metadata: Vec::new(),
            id_to_idx: HashMap::new(),
        }
    }
}

impl VectorIndex for FlatIndex {
    fn insert(&mut self, id: String, vector: VectorData, metadata: Metadata) -> VexResult<()> {
        if vector.len() != self.dimension {
            return Err(VexError::DimensionMismatch {
                expected: self.dimension,
                got: vector.len(),
            });
        }
        if vector.is_empty() {
            return Err(VexError::EmptyVector);
        }

        let norm = self.metric.norm_factor(&vector);
        if let Some(&idx) = self.id_to_idx.get(&id) {
            self.norms[idx] = norm;
            self.data[idx * self.dimension..][..self.dimension].copy_from_slice(&vector);
            self.metadata[idx] = metadata;
            return Ok(());
        }

        let idx = self.ids.len();
        self.id_to_idx.insert(id.clone(), idx);
        self.ids.push(id);
        self.data.extend_from_slice(&vector);
        self.norms.push(norm);
        self.metadata.push(metadata);
        Ok(())
    }

    // Exact brute-force search: the ef_search hint is irrelevant and ignored.
    fn search_ef(
        &self,
        query: &[f32],
        top_k: usize,
        _ef_search: Option<usize>,
    ) -> VexResult<Vec<SearchResult>> {
        if query.len() != self.dimension {
            return Err(VexError::DimensionMismatch {
                expected: self.dimension,
                got: query.len(),
            });
        }

        // An empty index also covers dimension 0, where chunks_exact(0) would panic.
        if top_k == 0 || self.ids.is_empty() {
            return Ok(Vec::new());
        }

        // Keys order by (distance, slot), the order the old stable sort gave,
        // so tied distances come back in the same order as before.
        let qn = self.metric.norm_factor(query);
        let keys = self
            .data
            .chunks_exact(self.dimension)
            .zip(&self.norms)
            .enumerate()
            .map(|(i, (v, &vn))| (OrdDist::new(self.metric.distance_cached(query, qn, v, vn)), i));
        let best = if top_k.saturating_mul(2) >= self.ids.len() {
            // Half the rows or more come back (a filtered query over 100 rows
            // fetches all 100): one sort beats pushing each through the heap.
            let mut all: Vec<(OrdDist, usize)> = keys.collect();
            all.sort_unstable();
            all.truncate(top_k);
            all
        } else {
            // Keep the k best in a bounded max-heap instead of sorting all N.
            let mut heap: BinaryHeap<(OrdDist, usize)> = BinaryHeap::with_capacity(top_k + 1);
            for key in keys {
                if heap.len() < top_k {
                    heap.push(key);
                } else if let Some(mut worst) = heap.peek_mut() {
                    if key < *worst {
                        *worst = key;
                    }
                }
            }
            heap.into_sorted_vec()
        };

        let results = best
            .into_iter()
            .map(|(OrdDist(dist), idx)| SearchResult {
                id: self.ids[idx].clone(),
                score: dist,
                metadata: self.metadata[idx].clone(),
                document: None,
            })
            .collect();

        Ok(results)
    }

    fn delete(&mut self, id: &str) -> VexResult<bool> {
        let idx = match self.id_to_idx.remove(id) {
            Some(idx) => idx,
            None => return Ok(false),
        };

        let last = self.ids.len() - 1;
        if idx != last {
            let d = self.dimension;
            self.data.copy_within(last * d..(last + 1) * d, idx * d);
            self.norms.swap(idx, last);
            self.ids.swap(idx, last);
            self.metadata.swap(idx, last);
            self.id_to_idx.insert(self.ids[idx].clone(), idx);
        }

        self.data.truncate(last * self.dimension);
        self.norms.pop();
        self.ids.pop();
        self.metadata.pop();
        Ok(true)
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn contains(&self, id: &str) -> bool {
        self.id_to_idx.contains_key(id)
    }

    fn metadata(&self, id: &str) -> Option<&Metadata> {
        self.id_to_idx.get(id).map(|&i| &self.metadata[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn make_index() -> FlatIndex {
        FlatIndex::new(3, Metric::Cosine)
    }

    #[test]
    fn test_metadata_by_id() {
        let mut idx = make_index();
        idx.insert(
            "a".into(),
            vec![1.0, 0.0, 0.0],
            HashMap::from([("k".into(), serde_json::json!("v"))]),
        )
        .unwrap();
        assert_eq!(idx.metadata("a").expect("present")["k"], "v");
        assert!(idx.metadata("missing").is_none());
        idx.delete("a").unwrap();
        assert!(idx.metadata("a").is_none());
    }

    #[test]
    fn test_insert_and_len() {
        let mut idx = make_index();
        assert_eq!(idx.len(), 0);
        assert!(idx.is_empty());

        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()).unwrap();
        assert_eq!(idx.len(), 1);
        assert!(!idx.is_empty());
        assert!(idx.contains("a"));
    }

    #[test]
    fn test_dimension_mismatch() {
        let mut idx = make_index();
        let result = idx.insert("a".into(), vec![1.0, 0.0], HashMap::new());
        assert!(matches!(result, Err(VexError::DimensionMismatch { expected: 3, got: 2 })));
    }

    #[test]
    fn test_upsert_overwrites() {
        let mut idx = make_index();
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()).unwrap();
        idx.insert("a".into(), vec![0.0, 1.0, 0.0], HashMap::new()).unwrap();
        assert_eq!(idx.len(), 1);
    }

    #[test]
    fn test_search_exact_match() {
        let mut idx = make_index();
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()).unwrap();
        idx.insert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new()).unwrap();
        idx.insert("c".into(), vec![1.0, 0.1, 0.0], HashMap::new()).unwrap();

        let results = idx.search(&[1.0, 0.0, 0.0], 2).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, "a");
        assert!(results[0].score < 0.01); // near-zero distance for exact match
    }

    #[test]
    fn test_search_top_k_bounds() {
        let mut idx = make_index();
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()).unwrap();

        let results = idx.search(&[1.0, 0.0, 0.0], 10).unwrap();
        assert_eq!(results.len(), 1); // only 1 vector, even though top_k=10
    }

    #[test]
    fn test_delete() {
        let mut idx = make_index();
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()).unwrap();
        idx.insert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new()).unwrap();

        assert!(idx.delete("a").unwrap());
        assert_eq!(idx.len(), 1);
        assert!(!idx.contains("a"));
        assert!(idx.contains("b"));

        assert!(!idx.delete("nonexistent").unwrap());
    }

    #[test]
    fn test_scores_match_metric_after_overwrites_and_deletes() {
        // Each vector's cached norm must follow it through overwrite and the
        // swap-remove in delete, or cosine scores drift from the true distance.
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let dim = 24;
        for metric in [Metric::Cosine, Metric::Euclidean, Metric::DotProduct] {
            let mut idx = FlatIndex::new(dim, metric);
            let mut truth: HashMap<String, Vec<f32>> = HashMap::new();
            for i in 0..300 {
                let scale = rng.gen_range(0.1f32..50.0);
                let v: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0f32..1.0) * scale).collect();
                let id = format!("v{}", i % 200); // v0..v99 are overwritten once
                idx.insert(id.clone(), v.clone(), HashMap::new()).unwrap();
                truth.insert(id, v);
            }
            for i in (0..200).step_by(3) {
                let id = format!("v{i}");
                assert!(idx.delete(&id).unwrap());
                truth.remove(&id);
            }
            idx.insert("zero".into(), vec![0.0; dim], HashMap::new()).unwrap();
            truth.insert("zero".into(), vec![0.0; dim]);

            let q: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let got = idx.search(&q, truth.len()).unwrap();
            assert_eq!(got.len(), truth.len());
            for r in &got {
                let want = metric.distance(&q, &truth[&r.id]);
                assert!(
                    (r.score - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "{metric:?} {}: {} vs {}",
                    r.id,
                    r.score,
                    want
                );
            }
            assert!(got.windows(2).all(|w| w[0].score <= w[1].score));
        }
    }

    #[test]
    fn test_top_k_matches_a_full_stable_sort() {
        // The heap must return exactly what 0.6.4's full stable sort returned:
        // same ids, same order, ties included. Vectors are quantized so many
        // distances tie exactly, and deletes reshuffle slots first.
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(17);
        let dim = 4;
        for metric in [Metric::Cosine, Metric::Euclidean, Metric::DotProduct] {
            let mut idx = FlatIndex::new(dim, metric);
            for i in 0..120 {
                let v: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2i32..=2) as f32).collect();
                idx.insert(format!("v{i}"), v, HashMap::new()).unwrap();
            }
            for i in (0..120).step_by(7) {
                idx.delete(&format!("v{i}")).unwrap();
            }
            for _ in 0..20 {
                let q: Vec<f32> = (0..dim).map(|_| rng.gen_range(-2i32..=2) as f32).collect();
                let qn = metric.norm_factor(&q);
                let mut want: Vec<(usize, f32)> = idx
                    .data
                    .chunks_exact(dim)
                    .zip(&idx.norms)
                    .map(|(v, &n)| metric.distance_cached(&q, qn, v, n))
                    .enumerate()
                    .collect();
                want.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
                for k in [0, 1, 5, 37, idx.len(), idx.len() + 5] {
                    let hits = idx.search(&q, k).unwrap();
                    let got: Vec<&str> = hits.iter().map(|r| r.id.as_str()).collect();
                    let exp: Vec<&str> = want.iter().take(k).map(|&(i, _)| idx.ids[i].as_str()).collect();
                    assert_eq!(got, exp, "{metric:?} k={k}");
                }
            }
        }
    }

    #[test]
    fn test_delete_and_search() {
        let mut idx = make_index();
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()).unwrap();
        idx.insert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new()).unwrap();
        idx.insert("c".into(), vec![0.0, 0.0, 1.0], HashMap::new()).unwrap();

        idx.delete("a").unwrap();

        let results = idx.search(&[1.0, 0.0, 0.0], 3).unwrap();
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|r| r.id != "a"));
    }
}
