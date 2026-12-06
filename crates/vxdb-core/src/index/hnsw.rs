use std::collections::{BinaryHeap, HashMap};
use std::cmp::Ordering;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::distance::Metric;
use crate::error::{VexError, VexResult};
use crate::types::{Metadata, SearchResult, VectorData};

use super::VectorIndex;

#[derive(Clone, Copy)]
struct Candidate {
    idx: usize,
    distance: f32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Min-heap ordering (closest first when popped from BinaryHeap used as max-heap of negated,
/// or used with Reverse). We use a wrapper instead.
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .partial_cmp(&self.distance)
            .unwrap_or(Ordering::Equal)
    }
}

/// Max-distance-first candidate for the "worst" tracking heap.
struct FarthestCandidate(Candidate);

impl PartialEq for FarthestCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.0.distance == other.0.distance
    }
}
impl Eq for FarthestCandidate {}
impl PartialOrd for FarthestCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for FarthestCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .distance
            .partial_cmp(&other.0.distance)
            .unwrap_or(Ordering::Equal)
    }
}

/// Reused "visited" set using version stamps instead of a `HashSet`.
///
/// `search_layer` is called millions of times during a build; allocating and
/// hashing into a fresh `HashSet` each time dominates the non-distance cost.
/// Here marking visited is an array write and "clearing" between searches is a
/// single counter bump (`start`), with a rare full clear only on u32 wraparound.
#[derive(Default)]
struct VisitedList {
    marks: Vec<u32>,
    cur: u32,
}

impl VisitedList {
    /// Begin a fresh logical visited-set covering `n` nodes (O(1) amortized).
    fn start(&mut self, n: usize) {
        if self.marks.len() < n {
            self.marks.resize(n, 0);
        }
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.marks.iter_mut().for_each(|m| *m = 0);
            self.cur = 1;
        }
    }

    /// Mark `idx` visited; returns true if it was not already visited.
    #[inline]
    fn visit(&mut self, idx: usize) -> bool {
        if self.marks[idx] == self.cur {
            false
        } else {
            self.marks[idx] = self.cur;
            true
        }
    }
}

pub struct HnswConfig {
    pub m: usize,
    pub m_max0: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub ml: f64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        let m = 16;
        Self {
            m,
            m_max0: m * 2,
            ef_construction: 200,
            ef_search: 150,
            ml: 1.0 / (m as f64).ln(),
        }
    }
}

impl HnswConfig {
    pub fn new(m: usize, ef_construction: usize, ef_search: usize) -> Self {
        Self {
            m,
            m_max0: m * 2,
            ef_construction,
            ef_search,
            ml: 1.0 / (m as f64).ln(),
        }
    }
}

struct Node {
    id: String,
    vector: VectorData,
    /// `metric.norm_factor(&vector)`, so a comparison is one dot product.
    norm: f32,
    metadata: Metadata,
    /// neighbors[layer] = list of neighbor indices
    neighbors: Vec<Vec<usize>>,
    /// Soft-deleted by `delete`: stays in the graph for routing until an insert
    /// reuses the slot, never returned.
    deleted: bool,
}

/// Ask the CPU to start loading every cache line of `v` (64 B = 16 floats). A hint only:
/// no effect on results, and a no-op on targets without a prefetch instruction.
#[inline(always)]
fn prefetch(v: &[f32]) {
    for line in v.chunks(16) {
        let p = line.as_ptr();
        #[cfg(target_arch = "aarch64")]
        // SAFETY: PRFM is a hint; it never faults, even on a bad address.
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: PREFETCHT0 is a hint; it never faults.
        unsafe {
            std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let _ = p;
    }
}

const LEVEL_SEED: u64 = 0x7678_6462; // "vxdb"

pub struct HnswIndex {
    dimension: usize,
    metric: Metric,
    config: HnswConfig,
    nodes: Vec<Node>,
    id_to_idx: HashMap<String, usize>,
    entry_point: Option<usize>,
    max_layer: usize,
    /// Nodes marked deleted. While 0, search never reads the flag.
    deleted_count: usize,
    /// Deleted nodes for inserts to reuse, last deleted first.
    free: Vec<usize>,
    /// Reused across inserts on the (single-threaded) build path.
    scratch_visited: VisitedList,
    /// Seeded so the same inserts in the same order build the same graph in
    /// every process. The graph is rebuilt on open, and an unseeded RNG gave
    /// each process different neighbors for the same query.
    level_rng: StdRng,
}

impl HnswIndex {
    pub fn new(dimension: usize, metric: Metric, config: HnswConfig) -> Self {
        Self {
            dimension,
            metric,
            config,
            nodes: Vec::new(),
            id_to_idx: HashMap::new(),
            entry_point: None,
            max_layer: 0,
            deleted_count: 0,
            free: Vec::new(),
            scratch_visited: VisitedList::default(),
            level_rng: StdRng::seed_from_u64(LEVEL_SEED),
        }
    }

    fn random_level(&mut self) -> usize {
        let r: f64 = self.level_rng.gen();
        (-r.ln() * self.config.ml).floor() as usize
    }

    /// Distance from `query` (with its `norm_factor` `qn`) to node `idx`.
    #[inline]
    fn dist(&self, query: &[f32], qn: f32, idx: usize) -> f32 {
        let n = &self.nodes[idx];
        self.metric.distance_cached(query, qn, &n.vector, n.norm)
    }

    /// The `ef` nearest nodes the search met, deleted ones included: they
    /// route the walk and hold result slots, as in 0.6.4. With `live`, every
    /// live node that entered the results is also appended there.
    #[allow(clippy::too_many_arguments)]
    fn search_layer(
        &self,
        query: &[f32],
        qn: f32,
        entry_points: Vec<usize>,
        ef: usize,
        layer: usize,
        visited: &mut VisitedList,
        mut live: Option<&mut Vec<Candidate>>,
    ) -> Vec<Candidate> {
        visited.start(self.nodes.len());
        let mut fresh: Vec<usize> = Vec::new();
        let mut candidates: BinaryHeap<Candidate> = BinaryHeap::new();
        let mut results: BinaryHeap<FarthestCandidate> = BinaryHeap::new();
        let mut keep_live = |c: Candidate| {
            if let Some(live) = live.as_deref_mut() {
                if !self.nodes[c.idx].deleted {
                    live.push(c);
                }
            }
        };

        for &ep in &entry_points {
            visited.visit(ep);
            let d = self.dist(query, qn, ep);
            let c = Candidate { idx: ep, distance: d };
            candidates.push(c);
            results.push(FarthestCandidate(c));
            keep_live(c);
        }

        while let Some(closest) = candidates.pop() {
            let farthest_dist = results.peek().map(|f| f.0.distance).unwrap_or(f32::MAX);

            if closest.distance > farthest_dist {
                break;
            }

            let neighbors = &self.nodes[closest.idx].neighbors;
            if layer < neighbors.len() {
                // Mark the unvisited neighbors and start loading their vectors
                // before scoring any, so the cache misses overlap instead of
                // queueing one after another.
                fresh.clear();
                for &nb in &neighbors[layer] {
                    if visited.visit(nb) {
                        prefetch(&self.nodes[nb].vector);
                        fresh.push(nb);
                    }
                }
                for &neighbor_idx in &fresh {
                    let d = self.dist(query, qn, neighbor_idx);
                    let farthest_dist = results.peek().map(|f| f.0.distance).unwrap_or(f32::MAX);

                    if results.len() < ef || d < farthest_dist {
                        let c = Candidate {
                            idx: neighbor_idx,
                            distance: d,
                        };
                        candidates.push(c);
                        results.push(FarthestCandidate(c));
                        if results.len() > ef {
                            results.pop();
                        }
                        keep_live(c);
                    }
                }
            }
        }

        results
            .into_sorted_vec()
            .into_iter()
            .map(|fc| fc.0)
            .collect()
    }

    /// The `m` nearest of `sorted` (ascending distance to the base), as in 0.6.4.
    // ponytail: the diversity heuristic (Malkov & Yashunin, Algorithm 4) lifted
    // recall@100 at 100k from 0.914 to 0.942, but on hub and dot-product data it
    // left nodes unreachable, and refilling the pruned slots cost 18% of build
    // speed at 10k. Revisit with an ef_search sweep at equal recall.
    fn select_neighbors(&self, sorted: &[Candidate], m: usize) -> Vec<usize> {
        sorted.iter().take(m).map(|c| c.idx).collect()
    }

    /// Neighbors for `vector` at layers `0..=min(level, max_layer)`, found by
    /// the usual descent from the entry point. `moving` is a node about to take
    /// this vector: it still sits at its old position, so it can route the
    /// search but never becomes its own neighbor.
    fn find_links(&mut self, vector: &[f32], norm: f32, level: usize, moving: Option<usize>) -> Vec<Vec<usize>> {
        let Some(mut ep) = self.entry_point else {
            return Vec::new();
        };
        // Reuse the visited buffer across this insert's layer searches (and
        // across inserts, since we move it back). `mem::take` sidesteps the
        // borrow conflict between `&self` search_layer and `&mut self`.
        let mut visited = std::mem::take(&mut self.scratch_visited);

        // Greedy descent from the top layer down to level + 1.
        let mut layer = self.max_layer;
        while layer > level {
            if let Some(nearest) = self.search_layer(vector, norm, vec![ep], 1, layer, &mut visited, None).first() {
                ep = nearest.idx;
            }
            layer -= 1;
        }

        let top = level.min(self.max_layer);
        let mut links = vec![Vec::new(); top + 1];
        for layer in (0..=top).rev() {
            // Deleted nodes count here, as in hnswlib: linking through them
            // keeps a new node reachable even when its whole neighborhood was
            // deleted.
            let mut candidates =
                self.search_layer(vector, norm, vec![ep], self.config.ef_construction, layer, &mut visited, None);
            candidates.retain(|c| Some(c.idx) != moving);
            links[layer] = self.select_neighbors(&candidates, self.config.m);
            if let Some(nearest) = candidates.first() {
                ep = nearest.idx;
            }
        }

        self.scratch_visited = visited;
        links
    }

    fn connect_neighbors(&mut self, node_idx: usize, neighbors: &[usize], layer: usize) {
        let m_max = if layer == 0 {
            self.config.m_max0
        } else {
            self.config.m
        };

        // Set forward links
        if layer < self.nodes[node_idx].neighbors.len() {
            self.nodes[node_idx].neighbors[layer] = neighbors.to_vec();
        }

        // Set reverse links and prune if needed
        for &neighbor_idx in neighbors {
            if layer < self.nodes[neighbor_idx].neighbors.len() {
                let has_link = self.nodes[neighbor_idx].neighbors[layer].contains(&node_idx);
                if !has_link {
                    self.nodes[neighbor_idx].neighbors[layer].push(node_idx);

                    if self.nodes[neighbor_idx].neighbors[layer].len() > m_max {
                        // Prune back to m_max with the same heuristic
                        let base = &self.nodes[neighbor_idx];
                        let mut scored: Vec<Candidate> = base.neighbors[layer]
                            .iter()
                            .map(|&idx| Candidate {
                                idx,
                                distance: self.dist(&base.vector, base.norm, idx),
                            })
                            .collect();
                        scored.sort_by(|a, b| {
                            a.distance.partial_cmp(&b.distance).unwrap_or(Ordering::Equal)
                        });
                        let kept = self.select_neighbors(&scored, m_max);
                        self.nodes[neighbor_idx].neighbors[layer] = kept;
                    }
                }
            }
        }
    }
}

impl VectorIndex for HnswIndex {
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

        // Upsert: an unchanged vector keeps its node and links.
        let existing = self.id_to_idx.get(&id).copied();
        if let Some(idx) = existing {
            if self.nodes[idx].vector == vector {
                self.nodes[idx].metadata = metadata;
                return Ok(());
            }
        }
        let norm = self.metric.norm_factor(&vector);

        // A changed vector moves its own node, and a new id takes a deleted
        // node's slot when one is free. Adding a node per change stacked
        // copies at one point until they filled every neighbor list there and
        // the newest copy had no incoming link.
        // ponytail: links into a moved node stay; neighbor pruning drops them
        // as closer nodes arrive. hnswlib also repairs them (updatePoint), add
        // that if recall after heavy churn falls.
        if let Some(idx) = existing.or_else(|| self.free.pop()) {
            let level = self.nodes[idx].neighbors.len() - 1;
            let links = self.find_links(&vector, norm, level, Some(idx));
            let node = &mut self.nodes[idx];
            node.vector = vector;
            node.norm = norm;
            node.metadata = metadata;
            if node.deleted {
                node.deleted = false;
                node.id = id.clone();
                self.deleted_count -= 1;
                self.id_to_idx.insert(id, idx);
            }
            for (layer, list) in links.iter().enumerate() {
                self.connect_neighbors(idx, list, layer);
            }
            return Ok(());
        }

        let level = self.random_level();
        let links = self.find_links(&vector, norm, level, None);
        let idx = self.nodes.len();
        self.nodes.push(Node {
            id: id.clone(),
            vector,
            norm,
            metadata,
            neighbors: vec![Vec::new(); level + 1],
            deleted: false,
        });
        self.id_to_idx.insert(id, idx);
        for (layer, list) in links.iter().enumerate() {
            self.connect_neighbors(idx, list, layer);
        }
        if self.entry_point.is_none() || level > self.max_layer {
            self.max_layer = level;
            self.entry_point = Some(idx);
        }
        Ok(())
    }

    fn search_ef(
        &self,
        query: &[f32],
        top_k: usize,
        ef_search: Option<usize>,
    ) -> VexResult<Vec<SearchResult>> {
        if query.len() != self.dimension {
            return Err(VexError::DimensionMismatch {
                expected: self.dimension,
                got: query.len(),
            });
        }
        // No live node: nothing to return, so skip walking a graph of deleted ones.
        if self.id_to_idx.is_empty() {
            return Ok(Vec::new());
        }

        let mut ep = self.entry_point.unwrap();

        // Queries can run concurrently under a read lock, so the buffer is local
        // (one allocation per query) rather than the shared build-path scratch.
        let mut visited = VisitedList::default();
        let qn = self.metric.norm_factor(query);

        // Greedy descent from top layer to layer 1
        let mut current_layer = self.max_layer;
        while current_layer > 0 {
            let results = self.search_layer(query, qn, vec![ep], 1, current_layer, &mut visited, None);
            if let Some(nearest) = results.first() {
                ep = nearest.idx;
            }
            current_layer -= 1;
        }

        // Search layer 0 with the per-query ef_search override, or the default.
        let ef = ef_search.unwrap_or(self.config.ef_search).max(top_k);
        let tracking = self.deleted_count > 0;
        let mut seen = Vec::new();
        let mut hits = self.search_layer(query, qn, vec![ep], ef, 0, &mut visited, tracking.then_some(&mut seen));
        if tracking {
            // The walk and the hits match 0.6.4's. Only when deleted nodes hold
            // so many slots that fewer than top_k live ones remain (past ~90%
            // deleted) do the nearest live nodes the walk met fill the list.
            // ponytail: heavy deletes still cut recall, as in 0.6.4. Walking on
            // until ef live nodes turn up (hnswlib) cost 3-28x per query there;
            // compaction would fix both.
            hits.retain(|c| !self.nodes[c.idx].deleted);
            if hits.len() < top_k {
                seen.sort_by(|a, b| a.distance.total_cmp(&b.distance));
                hits = seen;
            }
        }

        let results: Vec<SearchResult> = hits
            .into_iter()
            .take(top_k)
            .map(|c| SearchResult {
                id: self.nodes[c.idx].id.clone(),
                score: c.distance,
                metadata: self.nodes[c.idx].metadata.clone(),
                document: None,
            })
            .collect();

        Ok(results)
    }

    fn delete(&mut self, id: &str) -> VexResult<bool> {
        // Soft delete: the node routes searches but is never returned, until
        // an insert reuses its slot.
        match self.id_to_idx.remove(id) {
            Some(idx) => {
                self.nodes[idx].deleted = true;
                self.deleted_count += 1;
                self.free.push(idx);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn len(&self) -> usize {
        self.id_to_idx.len()
    }

    fn contains(&self, id: &str) -> bool {
        self.id_to_idx.contains_key(id)
    }

    fn metadata(&self, id: &str) -> Option<&Metadata> {
        self.id_to_idx.get(id).map(|&i| &self.nodes[i].metadata)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::flat::FlatIndex;
    use std::collections::{HashMap, HashSet};

    fn make_hnsw(dim: usize) -> HnswIndex {
        HnswIndex::new(
            dim,
            Metric::Cosine,
            HnswConfig::new(16, 200, 50),
        )
    }

    #[test]
    fn test_insert_and_search_basic() {
        let mut idx = make_hnsw(3);
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()).unwrap();
        idx.insert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new()).unwrap();
        idx.insert("c".into(), vec![1.0, 0.1, 0.0], HashMap::new()).unwrap();

        let results = idx.search(&[1.0, 0.0, 0.0], 2).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, "a");
    }

    #[test]
    fn test_metadata_by_id() {
        let mut idx = make_hnsw(3);
        idx.insert(
            "a".into(),
            vec![1.0, 0.0, 0.0],
            HashMap::from([("k".into(), serde_json::json!("v"))]),
        )
        .unwrap();
        assert_eq!(idx.metadata("a").expect("present")["k"], "v");
        assert!(idx.metadata("missing").is_none());
        idx.delete("a").unwrap();
        assert!(
            idx.metadata("a").is_none(),
            "soft-deleted ids are invisible"
        );
    }

    #[test]
    fn test_empty_search() {
        let idx = make_hnsw(3);
        let results = idx.search(&[1.0, 0.0, 0.0], 5).unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn test_dimension_mismatch() {
        let mut idx = make_hnsw(3);
        let result = idx.insert("a".into(), vec![1.0, 0.0], HashMap::new());
        assert!(matches!(result, Err(VexError::DimensionMismatch { .. })));
    }

    #[test]
    fn test_delete() {
        let mut idx = make_hnsw(3);
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()).unwrap();
        idx.insert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new()).unwrap();

        assert!(idx.delete("a").unwrap());
        assert_eq!(idx.len(), 1);
        assert!(!idx.contains("a"));

        let results = idx.search(&[1.0, 0.0, 0.0], 5).unwrap();
        assert!(results.iter().all(|r| r.id != "a"));
    }

    #[test]
    fn test_same_inserts_build_same_graph() {
        // The graph is rebuilt on every open, so two builds from the same
        // inserts must agree on levels and on every search result.
        let mut rng = StdRng::seed_from_u64(9);
        let data: Vec<Vec<f32>> = (0..2000).map(|_| (0..32).map(|_| rng.gen::<f32>()).collect()).collect();
        let build = || {
            let mut h = HnswIndex::new(32, Metric::Euclidean, HnswConfig::default());
            for (i, v) in data.iter().enumerate() {
                h.insert(format!("v{i}"), v.clone(), HashMap::new()).unwrap();
            }
            h
        };
        let (a, b) = (build(), build());
        let levels = |h: &HnswIndex| h.nodes.iter().map(|n| n.neighbors.len()).collect::<Vec<_>>();
        assert_eq!(levels(&a), levels(&b));
        for _ in 0..50 {
            let q: Vec<f32> = (0..32).map(|_| rng.gen::<f32>()).collect();
            let hits = |h: &HnswIndex| h.search(&q, 10).unwrap().into_iter().map(|r| (r.id, r.score)).collect::<Vec<_>>();
            assert_eq!(hits(&a), hits(&b));
        }
    }

    #[test]
    fn test_recall_against_flat() {
        let dim = 32;
        let n = 1000;
        let n_queries = 50;
        let top_k = 10;

        let mut rng = rand::thread_rng();
        let mut hnsw = HnswIndex::new(
            dim,
            Metric::Euclidean,
            HnswConfig::new(16, 200, 100),
        );
        let mut flat = FlatIndex::new(dim, Metric::Euclidean);

        // Insert same vectors into both
        let mut vectors: Vec<Vec<f32>> = Vec::new();
        for i in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| rng.gen::<f32>()).collect();
            let id = format!("v{}", i);
            hnsw.insert(id.clone(), v.clone(), HashMap::new()).unwrap();
            flat.insert(id, v.clone(), HashMap::new()).unwrap();
            vectors.push(v);
        }

        // Test recall
        let mut total_recall = 0.0f64;
        for _ in 0..n_queries {
            let query: Vec<f32> = (0..dim).map(|_| rng.gen::<f32>()).collect();

            let hnsw_results = hnsw.search(&query, top_k).unwrap();
            let flat_results = flat.search(&query, top_k).unwrap();

            let hnsw_ids: HashSet<String> = hnsw_results.iter().map(|r| r.id.clone()).collect();
            let flat_ids: HashSet<String> = flat_results.iter().map(|r| r.id.clone()).collect();

            let overlap = hnsw_ids.intersection(&flat_ids).count();
            total_recall += overlap as f64 / top_k as f64;
        }

        let avg_recall = total_recall / n_queries as f64;
        eprintln!("HNSW recall@{}: {:.3}", top_k, avg_recall);
        assert!(
            avg_recall > 0.90,
            "HNSW recall@{} = {:.3}, expected > 0.90",
            top_k,
            avg_recall
        );
    }

    #[test]
    fn test_default_ef_search_lifts_recall() {
        // Motivates the default ef_search = 150 (raised from 50). On a harder,
        // higher-dimensional regime than `test_recall_against_flat`, the old
        // default left a lot of recall on the table; raising ef_search trades
        // some of vxdb's large query-latency headroom for materially better
        // recall. This guards against regressing the default back down.
        use rand::rngs::StdRng;
        use rand::SeedableRng;

        let dim = 128;
        let n = 3000;
        let n_queries = 100;
        let top_k = 10;

        let mut rng = StdRng::seed_from_u64(0xC0FFEE);
        let mut hnsw = HnswIndex::new(
            dim,
            Metric::Euclidean,
            HnswConfig::new(16, 200, 50),
        );
        let mut flat = FlatIndex::new(dim, Metric::Euclidean);

        let mut queries: Vec<Vec<f32>> = Vec::new();
        for i in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| rng.gen::<f32>()).collect();
            let id = format!("v{}", i);
            hnsw.insert(id.clone(), v.clone(), HashMap::new()).unwrap();
            flat.insert(id, v.clone(), HashMap::new()).unwrap();
        }
        for _ in 0..n_queries {
            queries.push((0..dim).map(|_| rng.gen::<f32>()).collect());
        }

        let recall_at = |hnsw: &HnswIndex| -> f64 {
            let mut total = 0.0f64;
            for q in &queries {
                let h: HashSet<String> =
                    hnsw.search(q, top_k).unwrap().into_iter().map(|r| r.id).collect();
                let f: HashSet<String> =
                    flat.search(q, top_k).unwrap().into_iter().map(|r| r.id).collect();
                total += h.intersection(&f).count() as f64 / top_k as f64;
            }
            total / n_queries as f64
        };

        hnsw.config.ef_search = 50;
        let recall_old = recall_at(&hnsw);
        hnsw.config.ef_search = HnswConfig::default().ef_search; // 150
        let recall_new = recall_at(&hnsw);
        eprintln!(
            "recall@{} dim={}: ef=50 -> {:.3}, ef={} -> {:.3}",
            top_k, dim, recall_old, HnswConfig::default().ef_search, recall_new
        );

        // The new default must be a clear improvement and a high-quality result.
        assert!(
            recall_new > recall_old + 0.05,
            "raising ef_search should lift recall materially: {:.3} -> {:.3}",
            recall_old,
            recall_new
        );
        assert!(
            recall_new > 0.85,
            "recall at default ef_search = {:.3}, expected > 0.85",
            recall_new
        );
    }

    #[test]
    fn test_per_query_ef_search_override() {
        // A per-query ef_search overrides the index's configured default without
        // rebuilding the graph. Higher ef explores more candidates, so recall
        // rises; passing None falls back to the configured ef_search.
        use rand::rngs::StdRng;
        use rand::SeedableRng;

        let dim = 128;
        let n = 3000;
        let n_queries = 100;
        let top_k = 10;

        let mut rng = StdRng::seed_from_u64(0xBEEF);
        // Configured default ef_search is deliberately low so the override is visible.
        let mut hnsw = HnswIndex::new(dim, Metric::Euclidean, HnswConfig::new(16, 200, 16));
        let mut flat = FlatIndex::new(dim, Metric::Euclidean);
        for i in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| rng.gen::<f32>()).collect();
            let id = format!("v{}", i);
            hnsw.insert(id.clone(), v.clone(), HashMap::new()).unwrap();
            flat.insert(id, v, HashMap::new()).unwrap();
        }
        let queries: Vec<Vec<f32>> = (0..n_queries)
            .map(|_| (0..dim).map(|_| rng.gen::<f32>()).collect())
            .collect();

        let recall = |ef: Option<usize>| -> f64 {
            let mut total = 0.0f64;
            for q in &queries {
                let h: HashSet<String> =
                    hnsw.search_ef(q, top_k, ef).unwrap().into_iter().map(|r| r.id).collect();
                let f: HashSet<String> =
                    flat.search(q, top_k).unwrap().into_iter().map(|r| r.id).collect();
                total += h.intersection(&f).count() as f64 / top_k as f64;
            }
            total / n_queries as f64
        };

        let recall_low = recall(Some(16));
        let recall_high = recall(Some(400));
        let recall_default = recall(None);

        eprintln!("per-query ef: 16 -> {recall_low:.3}, 400 -> {recall_high:.3}");
        assert!(
            recall_high > recall_low + 0.05,
            "raising per-query ef_search should lift recall: {recall_low:.3} -> {recall_high:.3}"
        );
        assert!(
            (recall_default - recall_low).abs() < 1e-9,
            "search_ef(None) must reuse the configured ef_search (=16)"
        );
    }

    #[test]
    fn test_cosine_scores_use_each_vectors_own_norm() {
        // Norms are cached per node: scaled copies of one direction still
        // score ~0 under cosine, and a zero vector still scores 1.0.
        let mut idx = make_hnsw(4);
        idx.insert("a".into(), vec![1.0, 2.0, 3.0, 4.0], HashMap::new()).unwrap();
        idx.insert("b".into(), vec![10.0, 20.0, 30.0, 40.0], HashMap::new()).unwrap();
        idx.insert("c".into(), vec![-1.0, 0.5, 0.0, 2.0], HashMap::new()).unwrap();
        idx.insert("z".into(), vec![0.0; 4], HashMap::new()).unwrap();
        let q = [0.5, 1.0, 1.5, 2.0];
        let hits: HashMap<String, f32> =
            idx.search(&q, 4).unwrap().into_iter().map(|r| (r.id, r.score)).collect();
        assert!(hits["a"].abs() < 1e-5 && hits["b"].abs() < 1e-5, "{hits:?}");
        assert_eq!(hits["z"], 1.0);
        let want = Metric::Cosine.distance(&q, &[-1.0, 0.5, 0.0, 2.0]);
        assert!((hits["c"] - want).abs() < 1e-5, "{} vs {want}", hits["c"]);
    }

    #[test]
    fn test_neighbor_lists_respect_degree_bounds() {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        let mut rng = StdRng::seed_from_u64(3);
        let cfg = HnswConfig::new(6, 40, 20);
        let (m, m0) = (cfg.m, cfg.m_max0);
        let mut h = HnswIndex::new(8, Metric::Cosine, cfg);
        for i in 0..1500 {
            let v: Vec<f32> = (0..8).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            h.insert(format!("v{i}"), v, HashMap::new()).unwrap();
        }
        for (i, n) in h.nodes.iter().enumerate() {
            for (layer, list) in n.neighbors.iter().enumerate() {
                assert!(list.len() <= if layer == 0 { m0 } else { m }, "node {i} layer {layer}: {}", list.len());
                assert!(!list.contains(&i), "node {i} links to itself");
                let uniq: HashSet<&usize> = list.iter().collect();
                assert_eq!(uniq.len(), list.len(), "node {i} layer {layer} has duplicate links");
            }
        }
    }

    #[test]
    fn test_single_element() {
        let mut idx = make_hnsw(2);
        idx.insert("only".into(), vec![1.0, 0.0], HashMap::new()).unwrap();

        let results = idx.search(&[1.0, 0.0], 5).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "only");
    }

    #[test]
    fn test_upsert() {
        let mut idx = make_hnsw(3);
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()).unwrap();
        idx.insert("a".into(), vec![0.0, 1.0, 0.0], HashMap::new()).unwrap();

        // After upsert, there should only be one logical entry
        assert_eq!(idx.len(), 1);
    }

    #[test]
    fn test_upsert_returns_one_hit_scored_on_the_new_vector() {
        // 0.6.4 kept the replaced node searchable: it filtered hits by id, and
        // the upsert re-registers that id, so "a" came back twice, once scored
        // on its old vector.
        let mut idx = make_hnsw(3);
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()).unwrap();
        idx.insert("b".into(), vec![0.0, 0.0, 1.0], HashMap::new()).unwrap();
        idx.insert("a".into(), vec![0.0, 1.0, 0.0], HashMap::new()).unwrap();
        let hits = idx.search(&[1.0, 0.0, 0.0], 10).unwrap();
        let a: Vec<f32> = hits.iter().filter(|r| r.id == "a").map(|r| r.score).collect();
        assert_eq!(a.len(), 1, "{:?}", hits.iter().map(|r| (&r.id, r.score)).collect::<Vec<_>>());
        assert!((a[0] - 1.0).abs() < 1e-6, "scored on the stale vector: {}", a[0]);

        idx.delete("a").unwrap();
        assert!(idx.search(&[1.0, 0.0, 0.0], 10).unwrap().iter().all(|r| r.id != "a"));
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()).unwrap();
        let hits = idx.search(&[1.0, 0.0, 0.0], 10).unwrap();
        assert_eq!(hits.iter().filter(|r| r.id == "a").count(), 1);
        assert_eq!(hits[0].id, "a");
        assert_eq!(idx.len(), 2);
    }

    #[test]
    fn test_churn_reuses_nodes_and_keeps_recall() {
        // Upserts move their own node and new ids take deleted slots, so
        // churn never grows the graph, and search still finds what flat finds.
        let dim = 16;
        let mut rng = StdRng::seed_from_u64(21);
        let vec_of = |rng: &mut StdRng| (0..dim).map(|_| rng.gen_range(-1.0f32..1.0)).collect::<Vec<f32>>();
        let mut h = HnswIndex::new(dim, Metric::Euclidean, HnswConfig::default());
        let mut f = FlatIndex::new(dim, Metric::Euclidean);
        let mut live: Vec<String> = (0..1000).map(|i| format!("v{i}")).collect();
        let put = |h: &mut HnswIndex, f: &mut FlatIndex, id: &str, v: Vec<f32>| {
            h.insert(id.into(), v.clone(), HashMap::new()).unwrap();
            f.insert(id.into(), v, HashMap::new()).unwrap();
        };
        for id in &live {
            put(&mut h, &mut f, id, vec_of(&mut rng));
        }
        for round in 0..3 {
            for id in &live {
                put(&mut h, &mut f, id, vec_of(&mut rng));
            }
            let (gone, kept): (Vec<_>, Vec<_>) = live.into_iter().enumerate().partition(|(i, _)| i % 2 == 0);
            live = kept.into_iter().map(|(_, id)| id).collect();
            for (i, id) in gone {
                assert!(h.delete(&id).unwrap() && f.delete(&id).unwrap());
                let fresh = format!("r{round}-{i}");
                put(&mut h, &mut f, &fresh, vec_of(&mut rng));
                live.push(fresh);
            }
        }
        assert_eq!((h.nodes.len(), h.deleted_count, h.len()), (1000, 0, 1000));

        let mut hit = 0;
        for _ in 0..50 {
            let q = vec_of(&mut rng);
            let truth: HashSet<String> = f.search(&q, 10).unwrap().into_iter().map(|r| r.id).collect();
            hit += h.search(&q, 10).unwrap().iter().filter(|r| truth.contains(&r.id)).count();
        }
        assert!(hit as f64 / 500.0 >= 0.95, "recall@10 after churn: {}", hit as f64 / 500.0);

        for id in &live {
            h.delete(id).unwrap();
        }
        assert!(h.search(&vec_of(&mut rng), 10).unwrap().is_empty());
    }

    #[test]
    fn test_metadata_preserved() {
        let mut idx = make_hnsw(3);
        let meta = HashMap::from([("tag".into(), serde_json::json!("test"))]);
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], meta).unwrap();

        let results = idx.search(&[1.0, 0.0, 0.0], 1).unwrap();
        assert_eq!(results[0].metadata["tag"], "test");
    }
}
