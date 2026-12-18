use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::distance::Metric;
use crate::error::{VexError, VexResult};
use crate::storage::snapshot::{f32s, le_bytes_f32, le_bytes_u32, u32s, SectionKind, Snapshot};
use crate::types::{Metadata, SearchResult, VectorData};

use super::hnsw::{HnswIndex, Source};
use super::ids::{IdMap, Ids};
use super::rows::Rows;
use super::{FetchMeta, LazyMeta, Sections, SnapshotMeta, VectorIndex};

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
    /// Row `i` is entry `i`'s vector: owned, or in a mapping of `vectors.vex`.
    data: Rows<f32>,
    /// `metric.norm_factor` of each vector.
    norms: Vec<f32>,
    ids: Ids,
    /// `vectors.vex` slot of each entry; `u32::MAX` in memory.
    slots: Vec<u32>,
    metadata: LazyMeta,
    id_to_idx: IdMap,
}

impl FlatIndex {
    pub fn new(dimension: usize, metric: Metric) -> Self {
        Self {
            dimension,
            metric,
            data: Rows::new(dimension),
            norms: Vec::new(),
            ids: Ids::new(),
            slots: Vec::new(),
            metadata: LazyMeta::default(),
            id_to_idx: IdMap::new(),
        }
    }

    /// An index loaded from `snap`, entries in saved order, each vector from
    /// `src` (whose copies a flat index doesn't use). `None` if anything is
    /// out of range. Metadata starts unloaded (see `search_with`).
    pub fn from_snapshot(
        dimension: usize,
        metric: Metric,
        snap: Snapshot,
        src: Source<'_>,
    ) -> Option<FlatIndex> {
        let n = usize::try_from(snap.header.node_count).ok()?;
        if dimension == 0 || snap.header.dimension as usize != dimension || n >= u32::MAX as usize {
            return None;
        }
        let slots = u32s(snap.section(SectionKind::Slots as u32)?)?;
        let norms = match snap.section(SectionKind::Norms as u32) {
            Some(b) => Some(f32s(b).filter(|v| v.len() == n)?),
            None => None,
        };
        let (bytes, r) = snap.section_at(SectionKind::Ids as u32)?;
        let ids = Ids::from_section(bytes, r, n)?;
        let id_to_idx = match snap.section_at(SectionKind::IdTable as u32) {
            Some((bytes, r)) => IdMap::from_table(bytes, r)?,
            None => {
                let mut map = IdMap::new();
                for i in 0..n as u32 {
                    map.insert(ids.get(i).to_string(), i);
                }
                map
            }
        };
        if slots.len() != n {
            return None;
        }
        drop(snap);
        let (data, norms) = match src {
            Source::Read(read) => {
                let (data, norms, _, _) =
                    HnswIndex::read_vectors(dimension, metric, false, &slots, norms, read)?;
                (data, norms)
            }
            Source::Map { vectors, .. } => {
                HnswIndex::map_vectors(dimension, metric, &slots, norms, vectors)?
            }
        };
        Some(FlatIndex {
            dimension,
            metric,
            data,
            norms,
            ids,
            slots,
            metadata: LazyMeta::unloaded(n, |_| false),
            id_to_idx,
        })
    }

    /// Whether entry `i` exists and holds `id`.
    fn holds(&self, i: u32, id: &str) -> bool {
        (i as usize) < self.ids.len() && self.ids.get(i) == id
    }

    fn entry(&self, id: &str) -> Option<u32> {
        self.id_to_idx.get(id, |i| self.holds(i, id))
    }

    /// Entry and `vectors.vex` slot of an id.
    fn entry_of(&self, id: &str) -> Option<(u32, u32)> {
        self.entry(id).map(|i| (i, self.slots[i as usize]))
    }
}

impl VectorIndex for FlatIndex {
    fn insert(&mut self, id: String, vector: VectorData, metadata: Metadata) -> VexResult<()> {
        self.insert_slot(id, vector, metadata, u32::MAX)
    }

    fn insert_slot(
        &mut self,
        id: String,
        vector: VectorData,
        metadata: Metadata,
        slot: u32,
    ) -> VexResult<()> {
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
        if let Some(i) = self.entry(&id) {
            self.norms[i as usize] = norm;
            self.slots[i as usize] = slot;
            self.data.get_mut(i).copy_from_slice(&vector);
            self.metadata.set(i, metadata);
            return Ok(());
        }

        let i = u32::try_from(self.ids.len())
            .ok()
            .filter(|&i| i < u32::MAX)
            .ok_or_else(|| {
                VexError::Internal("a flat index holds at most 4,294,967,294 vectors".into())
            })?;
        self.id_to_idx.insert(id.clone(), i);
        self.ids.push(id);
        self.data.push(&vector);
        self.norms.push(norm);
        self.slots.push(slot);
        self.metadata.push(metadata);
        Ok(())
    }

    // Exact brute-force search: the ef_search hint is irrelevant and ignored.
    fn search_with(
        &self,
        query: &[f32],
        top_k: usize,
        _ef_search: Option<usize>,
        fetch: Option<&FetchMeta>,
    ) -> VexResult<Vec<SearchResult>> {
        if query.len() != self.dimension {
            return Err(VexError::DimensionMismatch {
                expected: self.dimension,
                got: query.len(),
            });
        }

        if top_k == 0 || self.ids.is_empty() {
            return Ok(Vec::new());
        }

        // Keys order by (distance, entry), the order the old stable sort gave,
        // so tied distances come back in the same order as before.
        let qn = self.metric.norm_factor(query);
        let keys = (0..self.ids.len() as u32).zip(&self.norms).map(|(i, &vn)| {
            let d = self.metric.distance_cached(query, qn, self.data.get(i), vn);
            (OrdDist::new(d), i)
        });
        let best = if top_k.saturating_mul(2) >= self.ids.len() {
            // Half the rows or more come back (a filtered query over 100 rows
            // fetches all 100): one sort beats pushing each through the heap.
            let mut all: Vec<(OrdDist, u32)> = keys.collect();
            all.sort_unstable();
            all.truncate(top_k);
            all
        } else {
            // Keep the k best in a bounded max-heap instead of sorting all N.
            let mut heap: BinaryHeap<(OrdDist, u32)> = BinaryHeap::with_capacity(top_k + 1);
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

        let mut results = Vec::with_capacity(best.len());
        let mut pending = Vec::new();
        for (OrdDist(dist), i) in best {
            let metadata = match self.metadata.get(i) {
                Some(m) => m.clone(),
                None => {
                    pending.push((results.len(), i, self.slots[i as usize]));
                    Metadata::new()
                }
            };
            results.push(SearchResult {
                id: self.ids.get(i).to_string(),
                score: dist,
                metadata,
                document: None,
            });
        }
        if let (false, Some(fetch)) = (pending.is_empty(), fetch) {
            self.metadata.resolve(&mut results, &pending, fetch)?;
        }
        Ok(results)
    }

    fn delete(&mut self, id: &str) -> VexResult<bool> {
        let Some(i) = self.entry(id) else {
            return Ok(false);
        };
        self.id_to_idx.remove(id);
        let (i, last) = (i as usize, self.ids.len() - 1);
        self.data.swap_remove(i);
        self.norms.swap_remove(i);
        self.slots.swap_remove(i);
        self.metadata.swap_remove(i);
        self.ids.swap_remove(i);
        if i != last {
            // The last entry moved here; a saved table still names its old place.
            self.id_to_idx
                .insert(self.ids.get(i as u32).to_string(), i as u32);
        }
        Ok(true)
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn contains(&self, id: &str) -> bool {
        self.entry(id).is_some()
    }

    fn metadata(&self, id: &str) -> Option<&Metadata> {
        self.entry(id).and_then(|i| self.metadata.get(i))
    }

    fn metadata_with(
        &self,
        ids: &[&str],
        fetch: Option<&FetchMeta>,
    ) -> VexResult<Vec<Option<Metadata>>> {
        let found: Vec<_> = ids.iter().map(|id| self.entry_of(id)).collect();
        self.metadata.lookup(ids, &found, fetch)
    }

    fn offer_metadata(&self, id: &str, slot: u32, json: &str) -> VexResult<()> {
        match self.entry_of(id) {
            Some((i, s)) if s == slot => self.metadata.offer(i, json),
            _ => Ok(()),
        }
    }

    fn unloaded_metadata(&self) -> usize {
        self.metadata.unloaded_count()
    }

    fn slot_of(&self, id: &str) -> Option<u32> {
        self.entry_of(id).map(|(_, s)| s)
    }

    fn snapshot_sections(&self) -> Option<(SnapshotMeta, Sections)> {
        let meta = SnapshotMeta {
            node_count: self.ids.len() as u64,
            levels_drawn: 0,
            moved_since_build: 0,
            diverse: false,
        };
        Some((
            meta,
            vec![
                (SectionKind::Slots as u32, le_bytes_u32(&self.slots)),
                (SectionKind::Ids as u32, self.ids.to_section()),
                (SectionKind::Norms as u32, le_bytes_f32(&self.norms)),
                (
                    SectionKind::IdTable as u32,
                    IdMap::table(&self.ids, |_| true),
                ),
            ],
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::hnsw::Source;
    use crate::index::testing::{counting_fetch, meta_for};
    use crate::storage::mmap::MmapVectorStorage;
    use crate::storage::persistent::ReadInto;
    use crate::storage::snapshot;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use tempfile::TempDir;

    /// `n` random entries, entry `i` at slot `i` of the returned store.
    fn slotted(n: usize, dim: usize, seed: u64) -> (FlatIndex, Vec<Vec<f32>>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut f = FlatIndex::new(dim, Metric::Cosine);
        let mut store = Vec::new();
        for i in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            store.push(v.clone());
            let id = format!("v{i}");
            f.insert_slot(id.clone(), v, meta_for(&id), i as u32)
                .unwrap();
        }
        (f, store)
    }

    /// `f` saved and loaded back, through a reader over `store` or through a
    /// mapping of `store` written as a real `vectors.vex`.
    fn reload(f: &FlatIndex, store: &[Vec<f32>], mapped: bool) -> FlatIndex {
        let tmp = TempDir::new().unwrap();
        let (meta, sections) = f.snapshot_sections().unwrap();
        let header = snapshot::Header {
            dimension: f.dimension as u32,
            node_count: meta.node_count,
            ..Default::default()
        };
        let refs: Vec<(u32, &[u8])> = sections.iter().map(|(k, b)| (*k, &b[..])).collect();
        snapshot::write(tmp.path(), snapshot::GRAPH, &header, &refs).unwrap();
        let snap = snapshot::Snapshot::read(tmp.path(), snapshot::GRAPH).unwrap();
        let read: &ReadInto = &|s, out| {
            out.extend_from_slice(store.get(s as usize)?);
            Some(())
        };
        let src = match mapped {
            false => Source::Read(read),
            true => {
                let path = tmp.path().join("vectors.vex");
                let mut vex = MmapVectorStorage::create(&path, f.dimension).unwrap();
                vex.append_batch(store).unwrap();
                Source::Map {
                    vectors: vex.map_private().unwrap(),
                    codes: None,
                }
            }
        };
        FlatIndex::from_snapshot(f.dimension, f.metric, snap, src).unwrap()
    }

    fn ids_and_scores(hits: VexResult<Vec<SearchResult>>) -> Vec<(String, f32)> {
        hits.unwrap().into_iter().map(|r| (r.id, r.score)).collect()
    }

    #[test]
    fn flat_snapshot_round_trip() {
        let (f, store) = slotted(300, 12, 1);
        let (_, queries) = slotted(20, 12, 2);
        for mapped in [false, true] {
            let l = reload(&f, &store, mapped);
            assert_eq!(l.len(), 300);
            for q in &queries {
                assert_eq!(
                    ids_and_scores(f.search(q, 10)),
                    ids_and_scores(l.search(q, 10))
                );
            }
            assert_eq!(l.slot_of("v7"), Some(7));
            assert!(l.contains("v299") && !l.contains("v300"));
        }
    }

    #[test]
    fn flat_delete_moves_last_and_keeps_lookup() {
        let (f, store) = slotted(50, 6, 3);
        for mapped in [false, true] {
            let mut l = reload(&f, &store, mapped);
            assert!(l.delete("v0").unwrap());
            assert!(!l.contains("v0") && l.contains("v49"));
            assert_eq!(l.slot_of("v49"), Some(49));
            l.offer_metadata("v49", 49, r#"{"id":"v49"}"#).unwrap();
            assert_eq!(l.metadata("v49"), Some(&meta_for("v49")));
            assert_eq!(l.search(&store[49], 1).unwrap()[0].id, "v49");
            // The moved id deletes, and the first one comes back.
            assert!(l.delete("v49").unwrap());
            assert!(!l.contains("v49"));
            l.insert_slot("v0".into(), store[0].clone(), meta_for("v0"), 50)
                .unwrap();
            assert_eq!(l.search(&store[0], 1).unwrap()[0].id, "v0");
            assert_eq!((l.len(), l.unloaded_metadata()), (49, 48));
        }
    }

    #[test]
    fn flat_upsert_after_load_replaces_in_place() {
        let (f, store) = slotted(40, 6, 4);
        for mapped in [false, true] {
            let mut l = reload(&f, &store, mapped);
            l.insert_slot("v5".into(), vec![0.5; 6], meta_for("x"), 40)
                .unwrap();
            assert_eq!(l.len(), 40);
            let hit = &l.search(&[0.5; 6], 1).unwrap()[0];
            assert_eq!((hit.id.as_str(), &hit.metadata), ("v5", &meta_for("x")));
            assert!(hit.score.abs() < 1e-6);
            assert_eq!(l.slot_of("v5"), Some(40));
        }
    }

    #[test]
    fn flat_unloaded_metadata_is_fetched_once() {
        let (f, store) = slotted(200, 8, 5);
        let l = reload(&f, &store, true);
        assert_eq!(l.unloaded_metadata(), 200);
        let calls = AtomicUsize::new(0);
        let fetch = counting_fetch(&calls, "");
        let hits = l.search_with(&store[17], 10, None, Some(&fetch)).unwrap();
        assert_eq!((hits.len(), hits[0].id.as_str()), (10, "v17"));
        assert!(hits.iter().all(|r| r.metadata == meta_for(&r.id)));
        assert_eq!((calls.load(Relaxed), l.unloaded_metadata()), (1, 190));
        let again = l.search_with(&store[17], 10, None, Some(&fetch)).unwrap();
        assert_eq!(calls.load(Relaxed), 1, "loaded cells need no fetch");
        assert!(again.iter().all(|r| r.metadata == meta_for(&r.id)));
    }

    #[test]
    fn flat_gone_rows_drop_from_results() {
        let (f, store) = slotted(200, 8, 6);
        let l = reload(&f, &store, false);
        let calls = AtomicUsize::new(0);
        let fetch = counting_fetch(&calls, "v17");
        let hits = l.search_with(&store[17], 10, None, Some(&fetch)).unwrap();
        assert_eq!(hits.len(), 9);
        assert!(hits.iter().all(|r| r.id != "v17"));
        let got = l
            .metadata_with(&["v1", "nope", "v17"], Some(&fetch))
            .unwrap();
        assert_eq!(got, vec![Some(meta_for("v1")), None, None]);
    }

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

        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            .unwrap();
        assert_eq!(idx.len(), 1);
        assert!(!idx.is_empty());
        assert!(idx.contains("a"));
    }

    #[test]
    fn test_dimension_mismatch() {
        let mut idx = make_index();
        let result = idx.insert("a".into(), vec![1.0, 0.0], HashMap::new());
        assert!(matches!(
            result,
            Err(VexError::DimensionMismatch {
                expected: 3,
                got: 2
            })
        ));
    }

    #[test]
    fn test_upsert_overwrites() {
        let mut idx = make_index();
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            .unwrap();
        idx.insert("a".into(), vec![0.0, 1.0, 0.0], HashMap::new())
            .unwrap();
        assert_eq!(idx.len(), 1);
    }

    #[test]
    fn test_search_exact_match() {
        let mut idx = make_index();
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            .unwrap();
        idx.insert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new())
            .unwrap();
        idx.insert("c".into(), vec![1.0, 0.1, 0.0], HashMap::new())
            .unwrap();

        let results = idx.search(&[1.0, 0.0, 0.0], 2).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, "a");
        assert!(results[0].score < 0.01); // near-zero distance for exact match
    }

    #[test]
    fn test_search_top_k_bounds() {
        let mut idx = make_index();
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            .unwrap();

        let results = idx.search(&[1.0, 0.0, 0.0], 10).unwrap();
        assert_eq!(results.len(), 1); // only 1 vector, even though top_k=10
    }

    #[test]
    fn test_delete() {
        let mut idx = make_index();
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            .unwrap();
        idx.insert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new())
            .unwrap();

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
                let v: Vec<f32> = (0..dim)
                    .map(|_| rng.gen_range(-1.0f32..1.0) * scale)
                    .collect();
                let id = format!("v{}", i % 200); // v0..v99 are overwritten once
                idx.insert(id.clone(), v.clone(), HashMap::new()).unwrap();
                truth.insert(id, v);
            }
            for i in (0..200).step_by(3) {
                let id = format!("v{i}");
                assert!(idx.delete(&id).unwrap());
                truth.remove(&id);
            }
            idx.insert("zero".into(), vec![0.0; dim], HashMap::new())
                .unwrap();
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
                let mut want: Vec<(usize, f32)> = (0..idx.len())
                    .map(|i| (i, idx.data.get(i as u32)))
                    .map(|(i, v)| (i, metric.distance_cached(&q, qn, v, idx.norms[i])))
                    .collect();
                want.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
                for k in [0, 1, 5, 37, idx.len(), idx.len() + 5] {
                    let hits = idx.search(&q, k).unwrap();
                    let got: Vec<&str> = hits.iter().map(|r| r.id.as_str()).collect();
                    let exp: Vec<&str> = want
                        .iter()
                        .take(k)
                        .map(|&(i, _)| idx.ids.get(i as u32))
                        .collect();
                    assert_eq!(got, exp, "{metric:?} k={k}");
                }
            }
        }
    }

    #[test]
    fn test_delete_and_search() {
        let mut idx = make_index();
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            .unwrap();
        idx.insert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new())
            .unwrap();
        idx.insert("c".into(), vec![0.0, 0.0, 1.0], HashMap::new())
            .unwrap();

        idx.delete("a").unwrap();

        let results = idx.search(&[1.0, 0.0, 0.0], 3).unwrap();
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|r| r.id != "a"));
    }
}
