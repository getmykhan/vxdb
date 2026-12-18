use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;

use memmap2::MmapMut;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::distance::{int8, Metric};
use crate::error::{VexError, VexResult};
use crate::storage::codes::HEADER as CODES_HEADER;
use crate::storage::mmap::HEADER_SIZE;
use crate::storage::persistent::ReadInto;
use crate::storage::snapshot::{f32s, le_bytes_f32, le_bytes_u32, u32s, SectionKind, Snapshot};
use crate::types::{Metadata, SearchResult, VectorData};

use super::ids::{IdMap, Ids};
use super::rows::Rows;
use super::{FetchMeta, LazyMeta, Sections, SnapshotMeta, VectorIndex};

#[derive(Clone, Copy)]
struct Candidate {
    idx: u32,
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
    fn visit(&mut self, idx: u32) -> bool {
        let m = &mut self.marks[idx as usize];
        if *m == self.cur {
            false
        } else {
            *m = self.cur;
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
    /// Compare 1-byte copies of the vectors while building and walking the
    /// graph. The index keeps this only for cosine (see `keep_copies`).
    pub copies: bool,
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
            copies: int8::fast(),
        }
    }
}

impl HnswConfig {
    // ponytail: l2 and dot product stay on the full vectors until measured.
    /// Whether an index under this config keeps 1-byte copies.
    pub(crate) fn copies_for(&self, dimension: usize, metric: Metric) -> bool {
        self.keep_copies(dimension, metric)
    }

    fn keep_copies(&self, dimension: usize, metric: Metric) -> bool {
        self.copies && metric == Metric::Cosine && dimension <= int8::MAX_DIM
    }

    pub fn new(m: usize, ef_construction: usize, ef_search: usize) -> Self {
        Self {
            m,
            m_max0: m * 2,
            ef_construction,
            ef_search,
            ml: 1.0 / (m as f64).ln(),
            copies: int8::fast(),
        }
    }
}

/// Ask the CPU to start loading every cache line (64 B) `v` touches, the
/// last one too when `v` doesn't start on a line. A hint only: no effect on
/// results, and a no-op on targets without a prefetch instruction.
#[inline(always)]
fn prefetch<T>(v: &[T]) {
    let start = v.as_ptr() as usize;
    for at in (start & !63..start + size_of_val(v)).step_by(64) {
        let p = at as *const u8;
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

/// Nodes a copying load reads per task, so blocks spread over threads. Tests
/// use small blocks to cross block edges cheaply.
const VEC_BLOCK: usize = if cfg!(test) { 64 } else { 1 << 14 };

/// A vector to compare with the stored ones: its floats and, when the index
/// keeps copies, its own 1-byte copy (empty otherwise).
#[derive(Clone, Copy)]
struct Probe<'a> {
    vector: &'a [f32],
    norm: f32,
    code: &'a [i8],
    scale: f32,
}

pub struct HnswIndex {
    dimension: usize,
    metric: Metric,
    config: HnswConfig,
    // One entry per node, indexed by node number. Flat arrays instead of a
    // struct per node, so a graph saves and loads as a few large copies.
    /// Node `i`'s vector: row `i`, which never moves once placed.
    vectors: Rows<f32>,
    /// `metric.norm_factor` of each vector, so a comparison is one dot product.
    norms: Vec<f32>,
    /// 1-byte copy of each vector, in rows like `vectors`, and its scale
    /// (see `int8`). Both stay empty unless `config.copies`. Never saved: open
    /// derives them from the vectors.
    codes: Rows<i8>,
    scales: Vec<f32>,
    ids: Ids,
    /// Set at insert; after a snapshot load, on first use (see `search_with`).
    metadata: LazyMeta,
    /// Top layer of each node.
    levels: Vec<u8>,
    /// Soft-deleted by `delete`: stays in the graph for routing until an insert
    /// reuses the slot, never returned.
    deleted: Vec<bool>,
    /// `vectors.vex` slot each node's vector came from; `u32::MAX` in memory.
    /// A deleted node keeps its last one.
    slots: Vec<u32>,
    /// Layer-0 links, `1 + m_max0` per node: the count, then the neighbors.
    links0: Vec<u32>,
    /// Layer 1+ links in blocks of `1 + m`, shaped like `links0`.
    upper: Vec<u32>,
    /// Block in `upper` holding each node's layer 1 (its higher layers
    /// follow); `u32::MAX` when the node has no layer above 0.
    upper_at: Vec<u32>,
    /// Live ids to nodes; deleted ids drop out.
    id_to_idx: IdMap,
    entry_point: Option<u32>,
    max_layer: usize,
    /// Nodes marked deleted. While 0, search never reads the flag.
    deleted_count: usize,
    /// Deleted nodes for inserts to reuse, last deleted first.
    free: Vec<u32>,
    /// Reused across inserts on the (single-threaded) build path.
    scratch_visited: VisitedList,
    /// Seeded so the same inserts in the same order build the same graph in
    /// every process. The graph is rebuilt on open, and an unseeded RNG gave
    /// each process different neighbors for the same query.
    level_rng: StdRng,
    /// Draws taken from `level_rng`, so a loaded index can continue its sequence.
    levels_drawn: u64,
    /// Nodes an upsert moved to a new vector since the graph was built fresh.
    /// Their stale in-links wear the graph down.
    moved_since_build: u64,
    /// Choose links by the diversity heuristic (see `select_neighbors`). A
    /// loaded graph keeps the rule it was built with.
    diverse: bool,
}

/// Where a snapshot load finds each node's vector.
pub enum Source<'a> {
    /// Copied out through a reader (Windows, and big-endian machines).
    Read(&'a ReadInto<'a>),
    /// Private (copy-on-write) mappings of `vectors.vex` and `codes.vxc`,
    /// with the rows the latter held when mapped.
    Map {
        vectors: MmapMut,
        codes: Option<(MmapMut, usize)>,
    },
}

/// A loaded index's vectors, norms, copies and scales.
type Loaded = (Rows<f32>, Vec<f32>, Rows<i8>, Vec<f32>);

/// What open derives for the nodes of one block.
struct LoadedBlock {
    vectors: Vec<f32>,
    norms: Vec<f32>,
    codes: Vec<i8>,
    scales: Vec<f32>,
}

/// Threads that read vectors on open, at most one per block.
const LOAD_THREADS: usize = 4;

/// `f(0)..f(n - 1)`, in order, on up to `LOAD_THREADS` threads.
fn load_blocks<T: Send + Sync>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    // Counting the CPUs reads cgroup files, which shows up in a small open.
    let threads = match n.min(LOAD_THREADS) {
        t @ (0 | 1) => t,
        t => std::thread::available_parallelism().map_or(1, |c| c.get().min(t)),
    };
    let done: Vec<OnceLock<T>> = (0..n).map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    let work = || loop {
        let i = next.fetch_add(1, Relaxed);
        let Some(cell) = done.get(i) else { return };
        let _ = cell.set(f(i));
    };
    std::thread::scope(|s| {
        for _ in 1..threads {
            // At the process's thread limit, load on the threads there are.
            if std::thread::Builder::new().spawn_scoped(s, work).is_err() {
                break;
            }
        }
        work();
    });
    done.into_iter().filter_map(OnceLock::into_inner).collect()
}

fn share(part: usize, n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        part as f64 / n as f64
    }
}

impl HnswIndex {
    pub fn new(dimension: usize, metric: Metric, mut config: HnswConfig) -> Self {
        config.copies = config.keep_copies(dimension, metric);
        Self {
            dimension,
            metric,
            config,
            vectors: Rows::new(dimension),
            norms: Vec::new(),
            codes: Rows::new(dimension),
            scales: Vec::new(),
            ids: Ids::new(),
            metadata: LazyMeta::default(),
            levels: Vec::new(),
            deleted: Vec::new(),
            slots: Vec::new(),
            links0: Vec::new(),
            upper: Vec::new(),
            upper_at: Vec::new(),
            id_to_idx: IdMap::new(),
            entry_point: None,
            max_layer: 0,
            deleted_count: 0,
            free: Vec::new(),
            scratch_visited: VisitedList::default(),
            level_rng: StdRng::seed_from_u64(LEVEL_SEED),
            levels_drawn: 0,
            moved_since_build: 0,
            diverse: metric != Metric::DotProduct,
        }
    }

    /// Read each node's vector into owned rows, deriving its norm (unless
    /// saved) and its copy while it is in cache. Threads take a block each.
    pub(crate) fn read_vectors(
        dimension: usize,
        metric: Metric,
        copies: bool,
        slots: &[u32],
        saved_norms: Option<Vec<f32>>,
        read: &ReadInto,
    ) -> Option<Loaded> {
        let n = slots.len();
        let loaded = load_blocks(n.div_ceil(VEC_BLOCK), |b| {
            let at = b * VEC_BLOCK..n.min((b + 1) * VEC_BLOCK);
            let coded = if copies { at.len() } else { 0 };
            let mut block = LoadedBlock {
                vectors: Vec::with_capacity(at.len() * dimension),
                norms: Vec::with_capacity(at.len()),
                codes: vec![0; coded * dimension],
                scales: Vec::with_capacity(coded),
            };
            for (i, node) in at.enumerate() {
                let start = i * dimension;
                read(slots[node], &mut block.vectors)?;
                if block.vectors.len() != start + dimension {
                    return None;
                }
                let v = &block.vectors[start..];
                let norm = match &saved_norms {
                    Some(norms) => norms[node],
                    None => metric.norm_factor(v),
                };
                block.norms.push(norm);
                if copies {
                    let code = &mut block.codes[start..start + dimension];
                    block.scales.push(int8::encode(v, norm, code));
                }
            }
            Some(block)
        });
        let (mut vectors, mut norms) = (Rows::new(dimension), Vec::with_capacity(n));
        let (mut codes, mut scales) = (Rows::new(dimension), Vec::new());
        for block in loaded {
            let block = block?;
            vectors.push_chunk(block.vectors);
            norms.extend(block.norms);
            if copies {
                codes.push_chunk(block.codes);
                scales.extend(block.scales);
            }
        }
        Some((vectors, norms, codes, scales))
    }

    /// Point each node's row at its slot in a private mapping of
    /// `vectors.vex`. `None` if a slot is past the file's count.
    pub(crate) fn map_vectors(
        dimension: usize,
        metric: Metric,
        slots: &[u32],
        saved_norms: Option<Vec<f32>>,
        map: MmapMut,
    ) -> Option<(Rows<f32>, Vec<f32>)> {
        let count = u32::from_le_bytes(map.get(8..12)?.try_into().ok()?) as usize;
        let row = dimension.checked_mul(4)?;
        let mut vectors = Rows::with_map(dimension, map);
        for &slot in slots {
            let at = (slot as usize).checked_mul(row)?.checked_add(HEADER_SIZE)?;
            if slot as usize >= count || !vectors.push_mapped(at) {
                return None;
            }
        }
        // ponytail: one thread; only snapshots from before 0.6.8 lack norms.
        let norms = saved_norms.unwrap_or_else(|| {
            (0..slots.len() as u32)
                .map(|i| metric.norm_factor(vectors.get(i)))
                .collect()
        });
        Some((vectors, norms))
    }

    /// Point each node's copy at its slot's row in a private mapping of
    /// `codes.vxc` (with the rows it holds), and take the scales the snapshot
    /// saved. Nodes past the mapped rows, or all of them without a mapping or
    /// saved scales, get copies encoded here.
    fn map_codes(
        dimension: usize,
        vectors: &Rows<f32>,
        norms: &[f32],
        slots: &[u32],
        saved_scales: Option<Vec<f32>>,
        map: Option<(MmapMut, usize)>,
    ) -> (Rows<i8>, Vec<f32>) {
        let (mut codes, rows, saved_scales) = match (map, saved_scales) {
            (Some((map, rows)), Some(scales)) => (Rows::with_map(dimension, map), rows, scales),
            _ => (Rows::new(dimension), 0, Vec::new()),
        };
        let mut scales = Vec::with_capacity(slots.len());
        let mut code = vec![0i8; dimension];
        // ponytail: one thread; many encodes here happen once, on the first
        // open after an upgrade, until close saves the copies.
        for (node, &slot) in slots.iter().enumerate() {
            let slot = slot as usize;
            if slot < rows && codes.push_mapped(CODES_HEADER + slot * dimension) {
                scales.push(saved_scales[node]);
            } else {
                scales.push(int8::encode(
                    vectors.get(node as u32),
                    norms[node],
                    &mut code,
                ));
                codes.push(&code);
            }
        }
        (codes, scales)
    }

    /// An index loaded from `snap`, each node's vector from `src`. `None` if
    /// anything is out of range or doesn't match these parameters. Metadata
    /// starts unloaded (see `search_with`).
    pub fn from_snapshot(
        dimension: usize,
        metric: Metric,
        mut config: HnswConfig,
        snap: Snapshot,
        src: Source<'_>,
    ) -> Option<HnswIndex> {
        let h = &snap.header;
        let (m, m0) = (config.m, config.m_max0);
        if dimension == 0
            || h.dimension as usize != dimension
            || (h.m as usize, h.m_max0 as usize, h.ef_construction as usize)
                != (m, m0, config.ef_construction)
            || h.node_count >= u32::MAX as u64
            || h.levels_drawn > h.node_count
        {
            return None;
        }
        let n = h.node_count as usize;
        let sec = |k: SectionKind| snap.section(k as u32);
        let slots = u32s(sec(SectionKind::Slots)?)?;
        let levels = sec(SectionKind::Levels)?.to_vec();
        let deleted: Vec<bool> = sec(SectionKind::Deleted)?
            .iter()
            .map(|&b| (b <= 1).then_some(b == 1))
            .collect::<Option<_>>()?;
        let free = u32s(sec(SectionKind::Free)?)?;
        let graph = u32s(sec(SectionKind::Graph)?)?;
        let links0 = u32s(sec(SectionKind::Links0)?)?;
        let mut upper = u32s(sec(SectionKind::LinksUp)?)?;
        let w = 1 + m;
        if slots.len() != n
            || levels.len() != n
            || deleted.len() != n
            || graph.len() != 2
            || links0.len() != n * (1 + m0)
            || upper.len() < n
            || !(upper.len() - n).is_multiple_of(w)
        {
            return None;
        }
        let upper_at: Vec<u32> = upper.drain(..n).collect();
        let blocks = upper.len() / w;

        let max_layer = graph[1] as usize;
        let entry_point = match graph[0] {
            u32::MAX if n == 0 => None,
            ep if (ep as usize) < n && levels[ep as usize] as usize == max_layer => Some(ep),
            _ => return None,
        };
        let block_ok = |b: &[u32], cap: usize| {
            b[0] as usize <= cap && b[1..=b[0] as usize].iter().all(|&x| (x as usize) < n)
        };
        if !links0.chunks_exact(1 + m0).all(|b| block_ok(b, m0))
            || !upper.chunks_exact(w).all(|b| block_ok(b, m))
        {
            return None;
        }
        for (&level, &at) in levels.iter().zip(&upper_at) {
            let level = level as usize;
            let ok = match at {
                u32::MAX => level == 0,
                at => level > 0 && at as usize + level <= blocks,
            };
            if !ok || level > max_layer {
                return None;
            }
        }

        // Each deleted node sits on the free list exactly once.
        let mut listed = vec![false; n];
        for &f in &free {
            let f = f as usize;
            if f >= n || !deleted[f] || std::mem::replace(&mut listed[f], true) {
                return None;
            }
        }
        let deleted_count = deleted.iter().filter(|&&d| d).count();
        if free.len() != deleted_count {
            return None;
        }

        // Ids and the table stay in the file's bytes: no String or hash entry
        // per id. A snapshot from before the table gets a map built here.
        let (bytes, r) = snap.section_at(SectionKind::Ids as u32)?;
        let ids = Ids::from_section(bytes, r, n)?;
        let id_to_idx = match snap.section_at(SectionKind::IdTable as u32) {
            Some((bytes, r)) => IdMap::from_table(bytes, r)?,
            None => {
                let mut map = IdMap::new();
                for i in (0..n as u32).filter(|&i| !deleted[i as usize]) {
                    map.insert(ids.get(i).to_string(), i);
                }
                map
            }
        };

        let saved = |k: SectionKind| match sec(k) {
            Some(b) => f32s(b).filter(|v| v.len() == n).map(Some),
            None => Some(None),
        };
        let saved_norms = saved(SectionKind::Norms)?;
        let saved_scales = saved(SectionKind::Scales)?;
        let (levels_drawn, moved_since_build) = (h.levels_drawn, h.moved_since_build);
        let diverse = h.diverse && metric != Metric::DotProduct;
        drop(snap);
        config.copies = config.keep_copies(dimension, metric);
        let (vectors, norms, codes, scales) = match src {
            Source::Read(read) => {
                Self::read_vectors(dimension, metric, config.copies, &slots, saved_norms, read)?
            }
            Source::Map { vectors, codes } => {
                let (vectors, norms) =
                    Self::map_vectors(dimension, metric, &slots, saved_norms, vectors)?;
                let (codes, scales) = match config.copies {
                    true => {
                        Self::map_codes(dimension, &vectors, &norms, &slots, saved_scales, codes)
                    }
                    false => (Rows::new(dimension), Vec::new()),
                };
                (vectors, norms, codes, scales)
            }
        };
        // Continue the level sequence where the saved index left it, so a
        // loaded index draws the levels the original would have.
        let mut level_rng = StdRng::seed_from_u64(LEVEL_SEED);
        for _ in 0..levels_drawn {
            let _: f64 = level_rng.gen();
        }

        Some(HnswIndex {
            dimension,
            metric,
            config,
            vectors,
            norms,
            codes,
            scales,
            ids,
            // Deleted nodes never come back from a search: nothing to load.
            metadata: LazyMeta::unloaded(n, |i| deleted[i]),
            levels,
            deleted,
            slots,
            links0,
            upper,
            upper_at,
            id_to_idx,
            entry_point,
            max_layer,
            deleted_count,
            free,
            scratch_visited: VisitedList::default(),
            level_rng,
            levels_drawn,
            moved_since_build,
            diverse,
        })
    }

    /// Node `idx` and its slot, if that node is live and holds `id`.
    pub fn node_if(&self, idx: u32, id: &str) -> Option<(u32, u32)> {
        self.holds(idx, id).then(|| (idx, self.slots[idx as usize]))
    }

    /// Whether node `idx` exists, is live and holds `id`.
    fn holds(&self, idx: u32, id: &str) -> bool {
        (idx as usize) < self.ids.len() && !self.deleted[idx as usize] && self.ids.get(idx) == id
    }

    /// The live node holding `id`.
    fn node(&self, id: &str) -> Option<u32> {
        self.id_to_idx.get(id, |n| self.holds(n, id))
    }

    /// Node and `vectors.vex` slot of a live id.
    pub fn node_of(&self, id: &str) -> Option<(u32, u32)> {
        self.node(id).map(|i| (i, self.slots[i as usize]))
    }

    pub fn set_metadata(&mut self, idx: u32, metadata: Metadata) {
        self.metadata.set(idx, metadata);
    }

    /// Live ids in node order.
    pub fn live_ids(&self) -> impl Iterator<Item = &str> {
        self.ids
            .iter()
            .zip(&self.deleted)
            .filter(|(_, &d)| !d)
            .map(|(id, _)| id)
    }

    pub fn deleted_share(&self) -> f64 {
        share(self.deleted_count, self.ids.len())
    }

    pub fn moved_share(&self) -> f64 {
        share(self.moved_since_build as usize, self.ids.len())
    }

    fn random_level(&mut self) -> usize {
        self.levels_drawn += 1;
        let r: f64 = self.level_rng.gen();
        ((-r.ln() * self.config.ml).floor() as usize).min(u8::MAX as usize)
    }

    #[inline]
    fn vector(&self, idx: u32) -> &[f32] {
        self.vectors.get(idx)
    }

    /// The 1-byte copy of `v` and its scale, or nothing without copies.
    fn encode(&self, v: &[f32], norm: f32) -> (Vec<i8>, f32) {
        if !self.config.copies {
            return (Vec::new(), 0.0);
        }
        let mut code = vec![0; v.len()];
        let scale = int8::encode(v, norm, &mut code);
        (code, scale)
    }

    /// Stored node `idx` as the vector to compare others with.
    fn probe_of(&self, idx: u32) -> Probe<'_> {
        let i = idx as usize;
        let (code, scale) = if self.config.copies {
            (self.codes.get(idx), self.scales[i])
        } else {
            (&[][..], 0.0)
        };
        Probe {
            vector: self.vector(idx),
            norm: self.norms[i],
            code,
            scale,
        }
    }

    /// Start and width of node `idx`'s link block at `layer`.
    #[inline]
    fn block_at(&self, idx: u32, layer: usize) -> (usize, usize) {
        if layer == 0 {
            let w = 1 + self.config.m_max0;
            (idx as usize * w, w)
        } else {
            let w = 1 + self.config.m;
            ((self.upper_at[idx as usize] as usize + layer - 1) * w, w)
        }
    }

    /// Neighbors of node `idx` at `layer`, which must be at most its level.
    #[inline]
    fn links(&self, idx: u32, layer: usize) -> &[u32] {
        let (s, _) = self.block_at(idx, layer);
        let arr = if layer == 0 {
            &self.links0
        } else {
            &self.upper
        };
        &arr[s + 1..=s + arr[s] as usize]
    }

    fn set_links(&mut self, idx: u32, layer: usize, ids: &[u32]) {
        let (s, w) = self.block_at(idx, layer);
        assert!(
            ids.len() < w,
            "{} links for a block of {}",
            ids.len(),
            w - 1
        );
        let arr = if layer == 0 {
            &mut self.links0
        } else {
            &mut self.upper
        };
        arr[s] = ids.len() as u32;
        arr[s + 1..s + 1 + ids.len()].copy_from_slice(ids);
    }

    /// Distance from `q` to node `idx`, on the full vectors.
    #[inline]
    fn exact(&self, q: &Probe, idx: u32) -> f32 {
        self.metric
            .distance_cached(q.vector, q.norm, self.vector(idx), self.norms[idx as usize])
    }

    /// Distance from `q` to node `idx` for building and walking the graph:
    /// from the 1-byte copies when there are any, so not a score to return.
    #[inline]
    fn dist(&self, q: &Probe, idx: u32) -> f32 {
        if self.config.copies {
            let dot = int8::dot(q.code, self.codes.get(idx));
            1.0 - dot as f32 * q.scale * self.scales[idx as usize]
        } else {
            self.exact(q, idx)
        }
    }

    /// Start loading what `dist` will read for node `idx`.
    #[inline]
    fn prefetch_node(&self, idx: u32) {
        if self.config.copies {
            prefetch(self.codes.get(idx));
        } else {
            prefetch(self.vector(idx));
        }
    }

    /// Replace the walk's approximate distances with exact ones and sort by
    /// them, NaN last. No-op without copies, where the walk's are exact.
    fn rescore(&self, q: &Probe, hits: &mut [Candidate]) {
        if !self.config.copies {
            return;
        }
        for i in 0..hits.len() {
            if let Some(ahead) = hits.get(i + 4) {
                prefetch(self.vector(ahead.idx));
            }
            hits[i].distance = self.exact(q, hits[i].idx);
        }
        let key = |c: &Candidate| {
            if c.distance.is_nan() {
                f32::INFINITY
            } else {
                c.distance
            }
        };
        hits.sort_by(|a, b| key(a).total_cmp(&key(b)));
    }

    /// The `ef` nearest nodes the search met, deleted ones included: they
    /// route the walk and hold result slots, as in 0.6.4. With `live`, every
    /// live node that entered the results is also appended there.
    fn search_layer(
        &self,
        q: &Probe,
        entry_points: Vec<u32>,
        ef: usize,
        layer: usize,
        visited: &mut VisitedList,
        mut live: Option<&mut Vec<Candidate>>,
    ) -> Vec<Candidate> {
        visited.start(self.ids.len());
        let mut fresh: Vec<u32> = Vec::new();
        let mut candidates: BinaryHeap<Candidate> = BinaryHeap::new();
        let mut results: BinaryHeap<FarthestCandidate> = BinaryHeap::new();
        let mut keep_live = |c: Candidate| {
            if let Some(live) = live.as_deref_mut() {
                if !self.deleted[c.idx as usize] {
                    live.push(c);
                }
            }
        };

        for &ep in &entry_points {
            visited.visit(ep);
            let d = self.dist(q, ep);
            let c = Candidate {
                idx: ep,
                distance: d,
            };
            candidates.push(c);
            results.push(FarthestCandidate(c));
            keep_live(c);
        }

        while let Some(closest) = candidates.pop() {
            let farthest_dist = results.peek().map(|f| f.0.distance).unwrap_or(f32::MAX);

            if closest.distance > farthest_dist {
                break;
            }

            if layer <= self.levels[closest.idx as usize] as usize {
                // Mark the unvisited neighbors and start loading their vectors
                // before scoring any, so the cache misses overlap instead of
                // queueing one after another.
                fresh.clear();
                for &nb in self.links(closest.idx, layer) {
                    if visited.visit(nb) {
                        self.prefetch_node(nb);
                        fresh.push(nb);
                    }
                }
                for &neighbor_idx in &fresh {
                    let d = self.dist(q, neighbor_idx);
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

    /// Up to `m` links from `sorted` (ascending distance to the base), by the
    /// diversity heuristic (Malkov & Yashunin, Algorithm 4; hnswlib's
    /// getNeighborsByHeuristic2): a candidate joins only if no kept link is
    /// closer to it than the base is. The dropped ones then refill, nearest
    /// first, up to m / 2, which keeps hub-like data reachable. Dot product
    /// keeps the plain m nearest: it breaks the triangle reasoning the rule
    /// relies on.
    fn select_neighbors(&self, sorted: &[Candidate], m: usize) -> Vec<u32> {
        if !self.diverse || sorted.len() <= m {
            return sorted.iter().take(m).map(|c| c.idx).collect();
        }
        let mut kept: Vec<u32> = Vec::with_capacity(m);
        let mut dropped: Vec<u32> = Vec::new();
        for c in sorted {
            if kept.len() >= m {
                break;
            }
            let p = self.probe_of(c.idx);
            if kept.iter().all(|&k| self.dist(&p, k) >= c.distance) {
                kept.push(c.idx);
            } else {
                dropped.push(c.idx);
            }
        }
        for d in dropped {
            if kept.len() >= m / 2 {
                break;
            }
            kept.push(d);
        }
        kept
    }

    /// Neighbors for `q` at layers `0..=min(level, max_layer)`, found by
    /// the usual descent from the entry point. `moving` is a node about to take
    /// this vector: it still sits at its old position, so it can route the
    /// search but never becomes its own neighbor.
    fn find_links(&mut self, q: &Probe, level: usize, moving: Option<u32>) -> Vec<Vec<u32>> {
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
            if let Some(nearest) = self
                .search_layer(q, vec![ep], 1, layer, &mut visited, None)
                .first()
            {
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
            let mut candidates = self.search_layer(
                q,
                vec![ep],
                self.config.ef_construction,
                layer,
                &mut visited,
                None,
            );
            candidates.retain(|c| Some(c.idx) != moving);
            links[layer] = self.select_neighbors(&candidates, self.config.m);
            if let Some(nearest) = candidates.first() {
                ep = nearest.idx;
            }
        }

        self.scratch_visited = visited;
        links
    }

    fn connect_neighbors(&mut self, node_idx: u32, neighbors: &[u32], layer: usize) {
        let m_max = if layer == 0 {
            self.config.m_max0
        } else {
            self.config.m
        };

        // Set forward links
        if layer <= self.levels[node_idx as usize] as usize {
            self.set_links(node_idx, layer, neighbors);
        }

        // Set reverse links and prune if needed
        for &neighbor_idx in neighbors {
            if layer > self.levels[neighbor_idx as usize] as usize {
                continue;
            }
            let list = self.links(neighbor_idx, layer);
            if list.contains(&node_idx) {
                continue;
            }
            if list.len() < m_max {
                let (s, _) = self.block_at(neighbor_idx, layer);
                let arr = if layer == 0 {
                    &mut self.links0
                } else {
                    &mut self.upper
                };
                arr[s] += 1;
                let c = arr[s] as usize;
                arr[s + c] = node_idx;
            } else {
                // Prune back to m_max with the same heuristic
                let base = self.probe_of(neighbor_idx);
                let mut scored: Vec<Candidate> = list
                    .iter()
                    .chain([&node_idx])
                    .map(|&idx| Candidate {
                        idx,
                        distance: self.dist(&base, idx),
                    })
                    .collect();
                scored.sort_by(|a, b| {
                    a.distance
                        .partial_cmp(&b.distance)
                        .unwrap_or(Ordering::Equal)
                });
                let kept = self.select_neighbors(&scored, m_max);
                self.set_links(neighbor_idx, layer, &kept);
            }
        }
    }
}

impl HnswIndex {
    /// `insert`, returning the node that now holds `id`.
    fn insert_at(&mut self, id: String, vector: VectorData, metadata: Metadata) -> VexResult<u32> {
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
        let existing = self.node(&id);
        if let Some(idx) = existing {
            if self.vector(idx) == vector.as_slice() {
                self.set_metadata(idx, metadata);
                return Ok(idx);
            }
        }
        let norm = self.metric.norm_factor(&vector);
        let (code, scale) = self.encode(&vector, norm);
        let probe = Probe {
            vector: &vector,
            norm,
            code: &code,
            scale,
        };

        // A changed vector moves its own node, and a new id takes a deleted
        // node's slot when one is free. Adding a node per change stacked
        // copies at one point until they filled every neighbor list there and
        // the newest copy had no incoming link.
        // ponytail: links into a moved node stay; neighbor pruning drops them
        // as closer nodes arrive. hnswlib also repairs them (updatePoint), add
        // that if recall after heavy churn falls.
        if let Some(idx) = existing.or_else(|| self.free.pop()) {
            let i = idx as usize;
            let level = self.levels[i] as usize;
            let links = self.find_links(&probe, level, Some(idx));
            if existing.is_some() {
                self.moved_since_build += 1;
            }
            self.vectors.get_mut(idx).copy_from_slice(&vector);
            self.norms[i] = norm;
            if self.config.copies {
                self.codes.get_mut(idx).copy_from_slice(&code);
                self.scales[i] = scale;
            }
            self.set_metadata(idx, metadata);
            if self.deleted[i] {
                self.deleted[i] = false;
                self.ids.set(idx, id.clone());
                self.deleted_count -= 1;
                self.id_to_idx.insert(id, idx);
            }
            for (layer, list) in links.iter().enumerate() {
                self.connect_neighbors(idx, list, layer);
            }
            return Ok(idx);
        }

        // u32::MAX marks "no block" in upper_at.
        let idx = u32::try_from(self.ids.len())
            .ok()
            .filter(|&i| i < u32::MAX)
            .ok_or_else(|| {
                VexError::Internal("an HNSW index holds at most 4,294,967,294 vectors".into())
            })?;
        let level = self.random_level();
        let links = self.find_links(&probe, level, None);
        self.vectors.push(&vector);
        self.norms.push(norm);
        if self.config.copies {
            self.codes.push(&code);
            self.scales.push(scale);
        }
        self.ids.push(id.clone());
        self.metadata.push(metadata);
        self.levels.push(level as u8);
        self.deleted.push(false);
        self.slots.push(u32::MAX);
        self.links0
            .resize(self.links0.len() + 1 + self.config.m_max0, 0);
        if level == 0 {
            self.upper_at.push(u32::MAX);
        } else {
            let w = 1 + self.config.m;
            self.upper_at.push((self.upper.len() / w) as u32);
            self.upper.resize(self.upper.len() + level * w, 0);
        }
        self.id_to_idx.insert(id, idx);
        for (layer, list) in links.iter().enumerate() {
            self.connect_neighbors(idx, list, layer);
        }
        if self.entry_point.is_none() || level > self.max_layer {
            self.max_layer = level;
            self.entry_point = Some(idx);
        }
        Ok(idx)
    }
}

impl VectorIndex for HnswIndex {
    fn insert(&mut self, id: String, vector: VectorData, metadata: Metadata) -> VexResult<()> {
        self.insert_at(id, vector, metadata).map(|_| ())
    }

    fn insert_slot(
        &mut self,
        id: String,
        vector: VectorData,
        metadata: Metadata,
        slot: u32,
    ) -> VexResult<()> {
        let idx = self.insert_at(id, vector, metadata)?;
        self.slots[idx as usize] = slot;
        Ok(())
    }

    fn search_with(
        &self,
        query: &[f32],
        top_k: usize,
        ef_search: Option<usize>,
        fetch: Option<&FetchMeta>,
    ) -> VexResult<Vec<SearchResult>> {
        if query.len() != self.dimension {
            return Err(VexError::DimensionMismatch {
                expected: self.dimension,
                got: query.len(),
            });
        }
        // No live node: nothing to return, so skip walking a graph of deleted ones.
        if self.len() == 0 {
            return Ok(Vec::new());
        }

        let mut ep = self.entry_point.unwrap();

        // Queries can run concurrently under a read lock, so the buffer is local
        // (one allocation per query) rather than the shared build-path scratch.
        let mut visited = VisitedList::default();
        let norm = self.metric.norm_factor(query);
        let (code, scale) = self.encode(query, norm);
        let q = Probe {
            vector: query,
            norm,
            code: &code,
            scale,
        };

        // Greedy descent from top layer to layer 1
        let mut current_layer = self.max_layer;
        while current_layer > 0 {
            let results = self.search_layer(&q, vec![ep], 1, current_layer, &mut visited, None);
            if let Some(nearest) = results.first() {
                ep = nearest.idx;
            }
            current_layer -= 1;
        }

        // Search layer 0 with the per-query ef_search override, or the default.
        let ef = ef_search.unwrap_or(self.config.ef_search).max(top_k);
        let tracking = self.deleted_count > 0;
        let mut seen = Vec::new();
        let mut hits = self.search_layer(
            &q,
            vec![ep],
            ef,
            0,
            &mut visited,
            tracking.then_some(&mut seen),
        );
        if tracking {
            // The walk and the hits match 0.6.4's. Only when deleted nodes hold
            // so many slots that fewer than top_k live ones remain (past ~90%
            // deleted) do the nearest live nodes the walk met fill the list.
            // ponytail: heavy deletes still cut recall, as in 0.6.4. Walking on
            // until ef live nodes turn up (hnswlib) cost 3-28x per query there;
            // compaction would fix both.
            hits.retain(|c| !self.deleted[c.idx as usize]);
            if hits.len() < top_k {
                seen.sort_by(|a, b| a.distance.total_cmp(&b.distance));
                // Enough for exact scores to settle the order, not all of `seen`.
                seen.truncate(ef);
                hits = seen;
            }
        }
        self.rescore(&q, &mut hits);

        let mut results = Vec::with_capacity(top_k.min(hits.len()));
        let mut pending = Vec::new();
        for c in hits.into_iter().take(top_k) {
            let metadata = match self.metadata.get(c.idx) {
                Some(m) => m.clone(),
                None => {
                    pending.push((results.len(), c.idx, self.slots[c.idx as usize]));
                    Metadata::new()
                }
            };
            results.push(SearchResult {
                id: self.ids.get(c.idx).to_string(),
                score: c.distance,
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
        // Soft delete: the node routes searches but is never returned, until
        // an insert reuses its slot.
        match self.node(id) {
            Some(idx) => {
                self.id_to_idx.remove(id);
                // A deleted node never comes back from a search.
                if self.metadata.get(idx).is_none() {
                    self.metadata.set(idx, Metadata::new());
                }
                self.deleted[idx as usize] = true;
                self.deleted_count += 1;
                self.free.push(idx);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn len(&self) -> usize {
        self.ids.len() - self.deleted_count
    }

    fn contains(&self, id: &str) -> bool {
        self.node(id).is_some()
    }

    fn metadata(&self, id: &str) -> Option<&Metadata> {
        self.node(id).and_then(|i| self.metadata.get(i))
    }

    fn metadata_with(
        &self,
        ids: &[&str],
        fetch: Option<&FetchMeta>,
    ) -> VexResult<Vec<Option<Metadata>>> {
        let found: Vec<_> = ids.iter().map(|id| self.node_of(id)).collect();
        self.metadata.lookup(ids, &found, fetch)
    }

    fn offer_metadata(&self, id: &str, slot: u32, json: &str) -> VexResult<()> {
        match self.node_of(id) {
            Some((i, s)) if s == slot => self.metadata.offer(i, json),
            _ => Ok(()),
        }
    }

    fn unloaded_metadata(&self) -> usize {
        self.metadata.unloaded_count()
    }

    fn wear(&self) -> (f64, f64) {
        (self.deleted_share(), self.moved_share())
    }

    fn slot_of(&self, id: &str) -> Option<u32> {
        self.node_of(id).map(|(_, s)| s)
    }

    fn snapshot_sections(&self) -> Option<(SnapshotMeta, Sections)> {
        let n = self.ids.len();
        let offsets = self.ids.to_section();
        let table = IdMap::table(&self.ids, |i| !self.deleted[i as usize]);
        let mut links_up = le_bytes_u32(&self.upper_at);
        links_up.extend_from_slice(&le_bytes_u32(&self.upper));
        let meta = SnapshotMeta {
            node_count: n as u64,
            levels_drawn: self.levels_drawn,
            moved_since_build: self.moved_since_build,
            diverse: self.diverse,
        };
        let mut sections = vec![
            (SectionKind::Slots as u32, le_bytes_u32(&self.slots)),
            (SectionKind::Ids as u32, offsets),
            (SectionKind::Levels as u32, self.levels.clone()),
            (
                SectionKind::Deleted as u32,
                self.deleted.iter().map(|&d| d as u8).collect(),
            ),
            (SectionKind::Free as u32, le_bytes_u32(&self.free)),
            (
                SectionKind::Graph as u32,
                le_bytes_u32(&[self.entry_point.unwrap_or(u32::MAX), self.max_layer as u32]),
            ),
            (SectionKind::Links0 as u32, le_bytes_u32(&self.links0)),
            (SectionKind::LinksUp as u32, links_up),
            (SectionKind::Norms as u32, le_bytes_f32(&self.norms)),
            (SectionKind::IdTable as u32, table),
        ];
        // The copies' bytes go to codes.vxc by slot; only their scales here.
        if self.config.copies {
            sections.push((SectionKind::Scales as u32, le_bytes_f32(&self.scales)));
        }
        Some((meta, sections))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::flat::FlatIndex;
    use crate::index::testing::{counting_fetch, meta_for};
    use crate::storage::codes::{CodesFile, CODES};
    use crate::storage::mmap::MmapVectorStorage;
    use crate::storage::snapshot;
    use std::collections::{HashMap, HashSet};
    use std::path::Path;

    fn make_hnsw(dim: usize) -> HnswIndex {
        HnswIndex::new(dim, Metric::Cosine, HnswConfig::new(16, 200, 50))
    }

    #[test]
    fn test_insert_and_search_basic() {
        let mut idx = make_hnsw(3);
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            .unwrap();
        idx.insert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new())
            .unwrap();
        idx.insert("c".into(), vec![1.0, 0.1, 0.0], HashMap::new())
            .unwrap();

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
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            .unwrap();
        idx.insert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new())
            .unwrap();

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
        let data: Vec<Vec<f32>> = (0..2000)
            .map(|_| (0..32).map(|_| rng.gen::<f32>()).collect())
            .collect();
        let build = || {
            let mut h = HnswIndex::new(32, Metric::Euclidean, HnswConfig::default());
            for (i, v) in data.iter().enumerate() {
                h.insert(format!("v{i}"), v.clone(), HashMap::new())
                    .unwrap();
            }
            h
        };
        let (a, b) = (build(), build());
        let levels = |h: &HnswIndex| h.levels.clone();
        assert_eq!(levels(&a), levels(&b));
        for _ in 0..50 {
            let q: Vec<f32> = (0..32).map(|_| rng.gen::<f32>()).collect();
            let hits = |h: &HnswIndex| {
                h.search(&q, 10)
                    .unwrap()
                    .into_iter()
                    .map(|r| (r.id, r.score))
                    .collect::<Vec<_>>()
            };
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
        let mut hnsw = HnswIndex::new(dim, Metric::Euclidean, HnswConfig::new(16, 200, 100));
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
        let mut hnsw = HnswIndex::new(dim, Metric::Euclidean, HnswConfig::new(16, 200, 50));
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
                let h: HashSet<String> = hnsw
                    .search(q, top_k)
                    .unwrap()
                    .into_iter()
                    .map(|r| r.id)
                    .collect();
                let f: HashSet<String> = flat
                    .search(q, top_k)
                    .unwrap()
                    .into_iter()
                    .map(|r| r.id)
                    .collect();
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
            top_k,
            dim,
            recall_old,
            HnswConfig::default().ef_search,
            recall_new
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
                let h: HashSet<String> = hnsw
                    .search_ef(q, top_k, ef)
                    .unwrap()
                    .into_iter()
                    .map(|r| r.id)
                    .collect();
                let f: HashSet<String> = flat
                    .search(q, top_k)
                    .unwrap()
                    .into_iter()
                    .map(|r| r.id)
                    .collect();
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
        idx.insert("a".into(), vec![1.0, 2.0, 3.0, 4.0], HashMap::new())
            .unwrap();
        idx.insert("b".into(), vec![10.0, 20.0, 30.0, 40.0], HashMap::new())
            .unwrap();
        idx.insert("c".into(), vec![-1.0, 0.5, 0.0, 2.0], HashMap::new())
            .unwrap();
        idx.insert("z".into(), vec![0.0; 4], HashMap::new())
            .unwrap();
        let q = [0.5, 1.0, 1.5, 2.0];
        let hits: HashMap<String, f32> = idx
            .search(&q, 4)
            .unwrap()
            .into_iter()
            .map(|r| (r.id, r.score))
            .collect();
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
        for i in 0..h.ids.len() as u32 {
            for layer in 0..=h.levels[i as usize] as usize {
                let list = h.links(i, layer);
                assert!(
                    list.len() <= if layer == 0 { m0 } else { m },
                    "node {i} layer {layer}: {}",
                    list.len()
                );
                assert!(!list.contains(&i), "node {i} links to itself");
                let uniq: HashSet<&u32> = list.iter().collect();
                assert_eq!(
                    uniq.len(),
                    list.len(),
                    "node {i} layer {layer} has duplicate links"
                );
            }
        }
    }

    #[test]
    fn test_single_element() {
        let mut idx = make_hnsw(2);
        idx.insert("only".into(), vec![1.0, 0.0], HashMap::new())
            .unwrap();

        let results = idx.search(&[1.0, 0.0], 5).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "only");
    }

    #[test]
    fn test_upsert() {
        let mut idx = make_hnsw(3);
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            .unwrap();
        idx.insert("a".into(), vec![0.0, 1.0, 0.0], HashMap::new())
            .unwrap();

        // After upsert, there should only be one logical entry
        assert_eq!(idx.len(), 1);
    }

    #[test]
    fn test_upsert_returns_one_hit_scored_on_the_new_vector() {
        // 0.6.4 kept the replaced node searchable: it filtered hits by id, and
        // the upsert re-registers that id, so "a" came back twice, once scored
        // on its old vector.
        let mut idx = make_hnsw(3);
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            .unwrap();
        idx.insert("b".into(), vec![0.0, 0.0, 1.0], HashMap::new())
            .unwrap();
        idx.insert("a".into(), vec![0.0, 1.0, 0.0], HashMap::new())
            .unwrap();
        let hits = idx.search(&[1.0, 0.0, 0.0], 10).unwrap();
        let a: Vec<f32> = hits
            .iter()
            .filter(|r| r.id == "a")
            .map(|r| r.score)
            .collect();
        assert_eq!(
            a.len(),
            1,
            "{:?}",
            hits.iter().map(|r| (&r.id, r.score)).collect::<Vec<_>>()
        );
        assert!(
            (a[0] - 1.0).abs() < 1e-6,
            "scored on the stale vector: {}",
            a[0]
        );

        idx.delete("a").unwrap();
        assert!(idx
            .search(&[1.0, 0.0, 0.0], 10)
            .unwrap()
            .iter()
            .all(|r| r.id != "a"));
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            .unwrap();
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
        let vec_of = |rng: &mut StdRng| {
            (0..dim)
                .map(|_| rng.gen_range(-1.0f32..1.0))
                .collect::<Vec<f32>>()
        };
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
            let (gone, kept): (Vec<_>, Vec<_>) =
                live.into_iter().enumerate().partition(|(i, _)| i % 2 == 0);
            live = kept.into_iter().map(|(_, id)| id).collect();
            for (i, id) in gone {
                assert!(h.delete(&id).unwrap() && f.delete(&id).unwrap());
                let fresh = format!("r{round}-{i}");
                put(&mut h, &mut f, &fresh, vec_of(&mut rng));
                live.push(fresh);
            }
        }
        assert_eq!((h.ids.len(), h.deleted_count, h.len()), (1000, 0, 1000));

        let mut hit = 0;
        for _ in 0..50 {
            let q = vec_of(&mut rng);
            let truth: HashSet<String> = f
                .search(&q, 10)
                .unwrap()
                .into_iter()
                .map(|r| r.id)
                .collect();
            hit += h
                .search(&q, 10)
                .unwrap()
                .iter()
                .filter(|r| truth.contains(&r.id))
                .count();
        }
        assert!(
            hit as f64 / 500.0 >= 0.95,
            "recall@10 after churn: {}",
            hit as f64 / 500.0
        );

        for id in &live {
            h.delete(id).unwrap();
        }
        assert!(h.search(&vec_of(&mut rng), 10).unwrap().is_empty());
    }

    #[test]
    fn test_graph_invariants_hold_after_churn() {
        // The flat link arrays must stay well formed through deletes, moves
        // and slot reuse: a bad count or index here corrupts a saved graph.
        let dim = 32;
        let mut rng = StdRng::seed_from_u64(9);
        let vec_of = |rng: &mut StdRng| (0..dim).map(|_| rng.gen::<f32>()).collect::<Vec<f32>>();
        let mut h = HnswIndex::new(dim, Metric::Euclidean, HnswConfig::default());
        let mut f = FlatIndex::new(dim, Metric::Euclidean);
        let put = |h: &mut HnswIndex, f: &mut FlatIndex, id: String, v: Vec<f32>| {
            h.insert(id.clone(), v.clone(), HashMap::new()).unwrap();
            f.insert(id, v, HashMap::new()).unwrap();
        };
        for i in 0..2000 {
            put(&mut h, &mut f, format!("v{i}"), vec_of(&mut rng));
        }
        for i in (0..2000).step_by(4) {
            assert!(h.delete(&format!("v{i}")).unwrap() && f.delete(&format!("v{i}")).unwrap());
        }
        for i in (1..2000).step_by(4).take(300) {
            put(&mut h, &mut f, format!("v{i}"), vec_of(&mut rng));
        }
        for i in 0..200 {
            put(&mut h, &mut f, format!("n{i}"), vec_of(&mut rng));
        }

        let (m, m0) = (h.config.m, h.config.m_max0);
        let n = h.ids.len();
        assert_eq!(n, 2000);
        assert_eq!((h.vectors.len(), h.norms.len(), h.levels.len()), (n, n, n));
        assert_eq!(
            (h.links0.len(), h.upper_at.len(), h.deleted.len()),
            (n * (1 + m0), n, n)
        );
        for i in 0..n {
            let level = h.levels[i] as usize;
            assert_eq!(
                h.upper_at[i] == u32::MAX,
                level == 0,
                "node {i} level {level}"
            );
            for layer in 0..=level {
                let (stride, block) = if layer == 0 {
                    (1 + m0, &h.links0[i * (1 + m0)..(i + 1) * (1 + m0)])
                } else {
                    let s = (h.upper_at[i] as usize + layer - 1) * (1 + m);
                    (1 + m, &h.upper[s..s + 1 + m])
                };
                let count = block[0] as usize;
                assert!(count < stride, "node {i} layer {layer}: count {count}");
                for &nb in &block[1..1 + count] {
                    assert!((nb as usize) < n, "node {i} layer {layer} links to {nb}");
                    assert_ne!(nb as usize, i, "node {i} layer {layer} links to itself");
                }
            }
        }

        let mut hit = 0;
        for _ in 0..100 {
            let q = vec_of(&mut rng);
            let truth: HashSet<String> = f
                .search(&q, 10)
                .unwrap()
                .into_iter()
                .map(|r| r.id)
                .collect();
            hit += h
                .search(&q, 10)
                .unwrap()
                .iter()
                .filter(|r| truth.contains(&r.id))
                .count();
        }
        assert!(
            hit as f64 / 1000.0 >= 0.95,
            "recall@10 after churn: {}",
            hit as f64 / 1000.0
        );
    }

    #[test]
    fn test_insert_slot_tracks_the_latest_slot() {
        // slots[node] is the vectors.vex slot its current vector came from.
        let mut h = make_hnsw(2);
        let slot_of = |h: &HnswIndex, id: &str| h.slots[h.node(id).unwrap() as usize];
        h.insert_slot("a".into(), vec![1.0, 0.0], HashMap::new(), 0)
            .unwrap();
        h.insert_slot("b".into(), vec![0.0, 1.0], HashMap::new(), 1)
            .unwrap();
        h.insert_slot("a".into(), vec![1.0, 0.0], HashMap::new(), 2)
            .unwrap();
        assert_eq!(slot_of(&h, "a"), 2, "unchanged vector, new row");
        h.insert_slot("a".into(), vec![1.0, 1.0], HashMap::new(), 3)
            .unwrap();
        assert_eq!(slot_of(&h, "a"), 3, "moved node");
        let b = h.node("b").unwrap() as usize;
        h.delete("b").unwrap();
        assert_eq!(h.slots[b], 1, "a deleted node keeps its last slot");
        h.insert_slot("c".into(), vec![0.5, 0.5], HashMap::new(), 4)
            .unwrap();
        assert_eq!(
            (h.node("c").unwrap() as usize, slot_of(&h, "c")),
            (b, 4),
            "c reuses b's node"
        );
        h.insert("d".into(), vec![0.2, 0.9], HashMap::new())
            .unwrap();
        assert_eq!(slot_of(&h, "d"), u32::MAX, "in-memory insert has no slot");
    }

    /// Save `h` through a real `index.vxs` and load it back over `store`
    /// (a vectors.vex stand-in); `patch` edits the sections first.
    fn reload(
        h: &HnswIndex,
        store: &[Vec<f32>],
        patch: impl Fn(&mut [(u32, Vec<u8>)]),
    ) -> Option<HnswIndex> {
        reload_as(h, store, h.config.copies, patch)
    }

    fn reload_as(
        h: &HnswIndex,
        store: &[Vec<f32>],
        copies: bool,
        patch: impl Fn(&mut [(u32, Vec<u8>)]),
    ) -> Option<HnswIndex> {
        let tmp = tempfile::TempDir::new().unwrap();
        let snap = snap_of(h, tmp.path(), patch);
        let config = HnswConfig {
            copies,
            ..Default::default()
        };
        let read: &ReadInto = &|s, out| {
            out.extend_from_slice(store.get(s as usize)?);
            Some(())
        };
        HnswIndex::from_snapshot(h.dimension, h.metric, config, snap, Source::Read(read))
    }

    /// `store` as a real `vectors.vex` in `dir`, and the copies of its first
    /// `coded` slots as `codes.vxc`.
    fn write_store(dir: &Path, dim: usize, store: &[Vec<f32>], coded: usize) {
        let mut vex = MmapVectorStorage::create(&dir.join("vectors.vex"), dim).unwrap();
        vex.append_batch(store).unwrap();
        let codes = CodesFile::open_or_create(dir, dim, [0; 16]).unwrap();
        codes.catch_up(&vex.map().unwrap(), coded).unwrap();
    }

    /// `h` saved to `dir`, loaded through mappings of the files `write_store`
    /// left there.
    fn reload_mapped(
        h: &HnswIndex,
        dir: &Path,
        copies: bool,
        patch: impl Fn(&mut [(u32, Vec<u8>)]),
    ) -> Option<HnswIndex> {
        let snap = snap_of(h, dir, patch);
        let vex = MmapVectorStorage::open(&dir.join("vectors.vex")).unwrap();
        let codes = CodesFile::open_or_create(dir, h.dimension, [0; 16]).unwrap();
        let config = HnswConfig {
            copies,
            ..Default::default()
        };
        let src = Source::Map {
            vectors: vex.map_private().unwrap(),
            codes: Some((codes.map_private().unwrap(), codes.count().unwrap())),
        };
        HnswIndex::from_snapshot(h.dimension, h.metric, config, snap, src)
    }

    /// `h`'s snapshot, written to `dir` and read back; `patch` edits the
    /// sections first.
    fn snap_of(
        h: &HnswIndex,
        dir: &Path,
        patch: impl Fn(&mut [(u32, Vec<u8>)]),
    ) -> snapshot::Snapshot {
        let (meta, mut sections) = h.snapshot_sections().unwrap();
        patch(&mut sections);
        let header = snapshot::Header {
            dimension: h.dimension as u32,
            node_count: meta.node_count,
            m: h.config.m as u32,
            m_max0: h.config.m_max0 as u32,
            ef_construction: h.config.ef_construction as u32,
            levels_drawn: meta.levels_drawn,
            moved_since_build: meta.moved_since_build,
            diverse: meta.diverse,
            ..Default::default()
        };
        let refs: Vec<(u32, &[u8])> = sections.iter().map(|(k, b)| (*k, &b[..])).collect();
        snapshot::write(dir, snapshot::GRAPH, &header, &refs).unwrap();
        snapshot::Snapshot::read(dir, snapshot::GRAPH).unwrap()
    }

    /// Insert into each of `hs` at one new `store` slot.
    fn put_all(hs: &mut [&mut HnswIndex], store: &mut Vec<Vec<f32>>, id: &str, v: Vec<f32>) {
        store.push(v.clone());
        for h in hs.iter_mut() {
            h.insert_slot(id.into(), v.clone(), meta_for(id), store.len() as u32 - 1)
                .unwrap();
        }
    }

    /// An index of `n` nodes with metadata, and its reload, which has none yet.
    fn lazy_pair(n: usize) -> (HnswIndex, HnswIndex, Vec<Vec<f32>>) {
        let dim = 8;
        let mut rng = StdRng::seed_from_u64(9);
        let mut store = Vec::new();
        let mut h = HnswIndex::new(dim, Metric::Cosine, HnswConfig::default());
        for i in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            put_all(&mut [&mut h], &mut store, &format!("v{i}"), v);
        }
        let l = reload(&h, &store, |_| {}).unwrap();
        (h, l, store)
    }

    #[test]
    fn unloaded_metadata_is_fetched_once() {
        let (_, l, store) = lazy_pair(200);
        assert_eq!(l.unloaded_metadata(), 200);
        let calls = AtomicUsize::new(0);
        let fetch = counting_fetch(&calls, "");
        let q = &store[17];
        let hits = l.search_with(q, 10, None, Some(&fetch)).unwrap();
        assert_eq!(hits.len(), 10);
        assert_eq!(hits[0].id, "v17");
        assert!(hits.iter().all(|r| r.metadata == meta_for(&r.id)));
        assert_eq!((calls.load(Relaxed), l.unloaded_metadata()), (1, 190));
        let again = l.search_with(q, 10, None, Some(&fetch)).unwrap();
        assert_eq!(calls.load(Relaxed), 1, "loaded cells need no fetch");
        assert!(again.iter().all(|r| r.metadata == meta_for(&r.id)));
        assert_eq!(l.metadata("v17"), Some(&meta_for("v17")));
        let far = (0..200)
            .map(|i| format!("v{i}"))
            .find(|id| hits.iter().all(|r| &r.id != id))
            .unwrap();
        assert_eq!(l.metadata(&far), None, "not loaded yet");
    }

    #[test]
    fn gone_rows_drop_from_results() {
        let (_, l, store) = lazy_pair(200);
        let calls = AtomicUsize::new(0);
        let fetch = counting_fetch(&calls, "v17");
        let hits = l.search_with(&store[17], 10, None, Some(&fetch)).unwrap();
        assert_eq!(hits.len(), 9);
        assert!(hits.iter().all(|r| r.id != "v17"));
        let got = l
            .metadata_with(&["v1", "nope", "v17", "v2"], Some(&fetch))
            .unwrap();
        assert_eq!(
            got,
            vec![Some(meta_for("v1")), None, None, Some(meta_for("v2"))]
        );
    }

    #[test]
    fn concurrent_resolve_sets_each_cell_once() {
        let (_, l, store) = lazy_pair(200);
        let calls = AtomicUsize::new(0);
        let fetch = counting_fetch(&calls, "");
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let hits = l.search_with(&store[3], 10, None, Some(&fetch)).unwrap();
                    assert!(hits.iter().all(|r| r.metadata == meta_for(&r.id)));
                });
            }
        });
        assert_eq!(l.unloaded_metadata(), 190);
    }

    #[test]
    fn offer_metadata_respects_slot() {
        let (_, l, _) = lazy_pair(50);
        let (_, slot) = l.node_of("v4").unwrap();
        assert_eq!(l.slot_of("v4"), Some(slot));
        l.offer_metadata("v4", slot + 1, r#"{"x":1}"#).unwrap();
        assert_eq!((l.metadata("v4"), l.unloaded_metadata()), (None, 50));
        l.offer_metadata("v4", slot, r#"{"x":1}"#).unwrap();
        l.offer_metadata("v4", slot, r#"{"x":2}"#).unwrap();
        let want = HashMap::from([("x".to_string(), serde_json::json!(1))]);
        assert_eq!((l.metadata("v4"), l.unloaded_metadata()), (Some(&want), 49));
        l.offer_metadata("absent", 0, "{}").unwrap();
    }

    #[test]
    fn writes_after_load_count_as_loaded() {
        let (_, mut l, mut store) = lazy_pair(50);
        put_all(&mut [&mut l], &mut store, "v4", vec![0.5; 8]);
        l.delete("v5").unwrap();
        put_all(&mut [&mut l], &mut store, "new", vec![0.25; 8]);
        assert_eq!(l.unloaded_metadata(), 48);
        assert_eq!(l.metadata("v4"), Some(&meta_for("v4")));
    }

    #[test]
    fn loaded_index_inserts_deletes_and_finds() {
        let dim = 8;
        let mut rng = StdRng::seed_from_u64(5);
        let mut vec_of = || {
            (0..dim)
                .map(|_| rng.gen_range(-1.0f32..1.0))
                .collect::<Vec<f32>>()
        };
        let mut store = Vec::new();
        let mut h = HnswIndex::new(dim, Metric::Cosine, HnswConfig::default());
        for i in 0..300 {
            let v = vec_of();
            put_all(&mut [&mut h], &mut store, &format!("v{i}"), v);
        }
        let mut l = reload(&h, &store, |_| {}).unwrap();
        assert!(
            l.id_to_idx.has_table(),
            "ids resolve through the saved table"
        );
        let v3 = l.node_of("v3").unwrap().0;
        assert!(l.delete("v3").unwrap());
        let (fresh, v7) = (vec_of(), vec_of());
        put_all(&mut [&mut l], &mut store, "fresh", fresh.clone());
        put_all(&mut [&mut l], &mut store, "v7", v7.clone());
        assert_eq!(l.node_of("fresh").map(|n| n.0), Some(v3));
        assert!(!l.contains("v3") && l.contains("fresh") && l.contains("v7"));
        assert_eq!(l.len(), 300);
        assert!((0..300)
            .filter(|&i| i != 3)
            .all(|i| l.contains(&format!("v{i}"))));
        assert_eq!(l.search(&fresh, 1).unwrap()[0].id, "fresh");
        assert_eq!(l.search(&v7, 1).unwrap()[0].id, "v7");
        let again = reload(&l, &store, |_| {}).unwrap();
        assert!(!again.contains("v3") && again.contains("fresh"));
        assert_eq!(again.node_of("v7"), l.node_of("v7"));
        assert_eq!(again.node_of("v0"), h.node_of("v0"));
    }

    #[test]
    fn test_vector_growth_never_moves_stored_blocks() {
        let dim = 4;
        let mut rng = StdRng::seed_from_u64(11);
        let mut vec_of = || {
            (0..dim)
                .map(|_| rng.gen_range(-1.0f32..1.0))
                .collect::<Vec<f32>>()
        };
        let mut store = Vec::new();
        let mut h = HnswIndex::new(dim, Metric::Euclidean, HnswConfig::default());
        for i in 0..VEC_BLOCK {
            put_all(&mut [&mut h], &mut store, &format!("v{i}"), vec_of());
        }
        let first = h.vector(0).as_ptr();
        for i in VEC_BLOCK..2 * VEC_BLOCK + 7 {
            put_all(&mut [&mut h], &mut store, &format!("v{i}"), vec_of());
        }
        assert_eq!(h.vectors.len(), 2 * VEC_BLOCK + 7);
        assert_eq!(h.vector(0).as_ptr(), first);
        let mut loaded = reload(&h, &store, |_| {}).unwrap();
        let firsts: Vec<_> = (0..store.len() as u32)
            .map(|i| loaded.vector(i).as_ptr())
            .collect();
        put_all(&mut [&mut loaded], &mut store, "new", vec_of());
        for (i, &p) in firsts.iter().enumerate() {
            assert_eq!(loaded.vector(i as u32).as_ptr(), p);
        }
        for (i, v) in store.iter().enumerate() {
            assert_eq!(loaded.vector(i as u32), &v[..]);
        }
    }

    #[test]
    fn test_snapshot_round_trip_identical() {
        for metric in [Metric::Euclidean, Metric::Cosine, Metric::DotProduct] {
            let dim = 16;
            let mut rng = StdRng::seed_from_u64(5);
            let vec_of = |rng: &mut StdRng| {
                (0..dim)
                    .map(|_| rng.gen_range(-1.0f32..1.0))
                    .collect::<Vec<f32>>()
            };
            let mut store = Vec::new();
            let mut h = HnswIndex::new(dim, metric, HnswConfig::default());
            for i in 0..3000 {
                put_all(
                    &mut [&mut h],
                    &mut store,
                    &format!("v{i}"),
                    vec_of(&mut rng),
                );
            }
            for i in 0..500 {
                assert!(h.delete(&format!("v{}", i * 6)).unwrap());
            }
            for i in 0..300 {
                put_all(
                    &mut [&mut h],
                    &mut store,
                    &format!("v{}", i * 6 + 1),
                    vec_of(&mut rng),
                );
            }
            for i in 0..100 {
                put_all(
                    &mut [&mut h],
                    &mut store,
                    &format!("r{i}"),
                    vec_of(&mut rng),
                );
            }
            assert_eq!(
                (h.moved_since_build, h.deleted_count, h.levels_drawn),
                (300, 400, 3000)
            );

            let mut l = reload(&h, &store, |_| {}).unwrap();
            for id in l.live_ids().map(String::from).collect::<Vec<_>>() {
                let (idx, slot) = l.node_of(&id).unwrap();
                assert_eq!(Some((idx, slot)), h.node_of(&id));
                l.set_metadata(idx, meta_for(&id));
            }
            assert_eq!(
                (l.levels_drawn, l.moved_since_build),
                (h.levels_drawn, h.moved_since_build)
            );
            let same = |a: &HnswIndex, b: &HnswIndex, rng: &mut StdRng| {
                for _ in 0..200 {
                    let q = vec_of(rng);
                    let hits = |x: &HnswIndex| {
                        x.search(&q, 10)
                            .unwrap()
                            .into_iter()
                            .map(|r| (r.id, r.score.to_bits(), r.metadata))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(hits(a), hits(b), "{metric:?}");
                }
            };
            same(&h, &l, &mut rng);

            // 400 free nodes, so the last 50 of these are new nodes that draw levels.
            for i in 0..450 {
                put_all(
                    &mut [&mut h, &mut l],
                    &mut store,
                    &format!("x{i}"),
                    vec_of(&mut rng),
                );
            }
            assert_eq!((h.levels_drawn, l.levels_drawn), (3050, 3050));
            assert_eq!(
                h.levels, l.levels,
                "{metric:?}: the loaded index drew different levels"
            );
            same(&h, &l, &mut rng);
        }
    }

    #[test]
    fn test_snapshot_rejects_out_of_range() {
        let mut rng = StdRng::seed_from_u64(6);
        let mut store = Vec::new();
        let mut h = HnswIndex::new(8, Metric::Cosine, HnswConfig::default());
        for i in 0..300 {
            put_all(
                &mut [&mut h],
                &mut store,
                &format!("v{i}"),
                (0..8).map(|_| rng.gen::<f32>()).collect(),
            );
        }
        let set = |kind: SectionKind, at: usize, v: u32| {
            move |s: &mut [(u32, Vec<u8>)]| {
                let b = &mut s.iter_mut().find(|(k, _)| *k == kind as u32).unwrap().1;
                b[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        };
        assert!(reload(&h, &store, |_| {}).is_some());
        assert!(
            reload(&h, &store, set(SectionKind::Links0, 4, 300)).is_none(),
            "neighbor at node_count"
        );
        assert!(
            reload(&h, &store, set(SectionKind::Links0, 0, 33)).is_none(),
            "count above the stride"
        );
        assert!(
            reload(&h, &store, set(SectionKind::Graph, 0, 300)).is_none(),
            "entry point at node_count"
        );
        assert!(
            reload(&h, &store, set(SectionKind::Slots, 0, 300)).is_none(),
            "slot past vectors.vex"
        );
        h.delete("v5").unwrap();
        assert!(reload(&h, &store, |_| {}).is_some());
        assert!(
            reload(&h, &store, set(SectionKind::Free, 0, 0)).is_none(),
            "free list names a live node"
        );
    }

    #[test]
    fn test_snapshot_ids_round_trip() {
        let ids = [String::new(), "é漢字🙂".to_string(), "k".repeat(10_240)];
        let mut store = Vec::new();
        let mut h = make_hnsw(2);
        for (i, id) in ids.iter().enumerate() {
            put_all(&mut [&mut h], &mut store, id, vec![1.0, i as f32]);
        }
        let l = reload(&h, &store, |_| {}).unwrap();
        for id in &ids {
            assert_eq!(
                l.node_of(id),
                h.node_of(id),
                "{:?}",
                &id[..id.len().min(12)]
            );
        }
        let got: HashSet<String> = l
            .search(&[1.0, 1.0], 3)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(got, ids.iter().cloned().collect());
    }

    fn with_copies(dim: usize, metric: Metric, ef_search: usize, on: bool) -> HnswIndex {
        let mut config = HnswConfig::new(16, 200, ef_search);
        config.copies = on;
        HnswIndex::new(dim, metric, config)
    }

    /// Points around 20 centers, so neighbors are worth finding.
    fn clustered(rng: &mut StdRng, dim: usize, n: usize) -> Vec<Vec<f32>> {
        let mut point = |c: Option<&Vec<f32>>| -> Vec<f32> {
            (0..dim)
                .map(|i| rng.gen_range(-1.0f32..1.0) * 0.5 + c.map_or(0.0, |c| 2.0 * c[i]))
                .collect()
        };
        let centers: Vec<_> = (0..20).map(|_| point(None)).collect();
        (0..n).map(|i| point(Some(&centers[i % 20]))).collect()
    }

    /// Each node's copy is the one its current vector would get.
    fn assert_copies_current(h: &HnswIndex) {
        assert_eq!(h.scales.len(), h.ids.len());
        for i in 0..h.ids.len() as u32 {
            let (code, scale) = h.encode(h.vector(i), h.norms[i as usize]);
            assert_eq!(h.codes.get(i), &code[..], "node {i}");
            assert_eq!(h.scales[i as usize], scale, "node {i}");
        }
    }

    /// Hits come nearest first, scored on the full vectors.
    fn assert_exact(h: &HnswIndex, q: &[f32], hits: &[SearchResult]) {
        let m = h.metric;
        for r in hits {
            let i = h.node(&r.id).unwrap();
            let want = m.distance_cached(q, m.norm_factor(q), h.vector(i), h.norms[i as usize]);
            assert_eq!(r.score, want, "{}", r.id);
        }
        assert!(hits.is_sorted_by(|a, b| a.score <= b.score));
    }

    #[test]
    fn test_copies_keep_recall_and_exact_scores() {
        // 37 dimensions: not a multiple of any SIMD step. Uniform data, because
        // on clusters one small graph's recall moves 0.03 by luck either way.
        let (dim, mut rng) = (37, StdRng::seed_from_u64(31));
        let data: Vec<Vec<f32>> = (0..2100)
            .map(|_| (0..dim).map(|_| rng.gen_range(-1.0f32..1.0)).collect())
            .collect();
        let (data, queries) = data.split_at(2000);
        let mut flat = FlatIndex::new(dim, Metric::Cosine);
        let mut hs = [false, true].map(|on| with_copies(dim, Metric::Cosine, 100, on));
        for (i, v) in data.iter().enumerate() {
            flat.insert(format!("v{i}"), v.clone(), HashMap::new())
                .unwrap();
            for h in &mut hs {
                h.insert(format!("v{i}"), v.clone(), HashMap::new())
                    .unwrap();
            }
        }
        assert!(hs[0].codes.is_empty() && hs[0].scales.is_empty());
        assert_copies_current(&hs[1]);
        let recall = hs.each_ref().map(|h| {
            let mut hit = 0;
            for q in queries {
                let truth: HashSet<_> = flat
                    .search(q, 10)
                    .unwrap()
                    .into_iter()
                    .map(|r| r.id)
                    .collect();
                let hits = h.search(q, 10).unwrap();
                assert_eq!(hits.len(), 10);
                assert_exact(h, q, &hits);
                hit += hits.iter().filter(|r| truth.contains(&r.id)).count();
            }
            hit as f64 / (10 * queries.len()) as f64
        });
        assert!(
            recall[0] > 0.98 && recall[1] > recall[0] - 0.01,
            "{recall:?}"
        );
    }

    #[test]
    fn test_copies_follow_replaced_and_reused_nodes() {
        let (dim, mut rng) = (19, StdRng::seed_from_u64(32));
        let mut h = with_copies(dim, Metric::Cosine, 100, true);
        let data = clustered(&mut rng, dim, 3 * VEC_BLOCK);
        let n = 2 * VEC_BLOCK; // crosses a block edge
        for (i, v) in data[..n].iter().enumerate() {
            h.insert(format!("v{i}"), v.clone(), HashMap::new())
                .unwrap();
        }
        for i in (0..n).step_by(3) {
            h.insert(format!("v{i}"), data[n + i / 3].clone(), HashMap::new())
                .unwrap();
        }
        for i in (1..n).step_by(3) {
            h.delete(&format!("v{i}")).unwrap();
            h.insert(
                format!("new{i}"),
                data[n + i / 3].iter().map(|x| -x).collect(),
                HashMap::new(),
            )
            .unwrap();
        }
        assert_eq!(h.ids.len(), n);
        assert_copies_current(&h);
        for i in (1..n).step_by(3) {
            let q: Vec<f32> = data[n + i / 3].iter().map(|x| -x).collect();
            let hits = h.search(&q, 1).unwrap();
            assert_eq!(hits[0].id, format!("new{i}"));
        }
    }

    #[test]
    fn test_copies_score_exactly_when_most_nodes_are_deleted() {
        // Deleted nodes fill ef, so search falls back to the live nodes the
        // walk met. Those need exact scores too.
        let (dim, mut rng) = (24, StdRng::seed_from_u64(33));
        let mut h = with_copies(dim, Metric::Cosine, 50, true);
        let data = clustered(&mut rng, dim, 1000);
        for (i, v) in data.iter().enumerate() {
            h.insert(format!("v{i}"), v.clone(), HashMap::new())
                .unwrap();
        }
        for i in (0..1000).filter(|i| i % 19 != 7) {
            h.delete(&format!("v{i}")).unwrap();
        }
        let mut filled = 0;
        for q in &data[..40] {
            let hits = h.search(q, 20).unwrap();
            assert_exact(&h, q, &hits);
            filled += hits.len();
        }
        assert!(filled > 40 * 3, "the fallback found live nodes: {filled}");
    }

    #[test]
    fn test_copies_with_zero_and_non_finite_vectors() {
        for on in [false, true] {
            let mut h = with_copies(3, Metric::Cosine, 50, on);
            for (id, v) in [
                ("zero", [0.0, 0.0, 0.0]),
                ("x", [2.0, 0.0, 0.0]),
                ("tiny", [0.0, 1e-30, 0.0]),
                ("nan", [f32::NAN, 1.0, 0.0]),
                ("inf", [0.0, f32::INFINITY, 1.0]),
                ("xy", [1.0, 1.0, 0.0]),
            ] {
                h.insert(id.into(), v.to_vec(), HashMap::new()).unwrap();
            }
            let hits = h.search(&[1.0, 0.0, 0.0], 3).unwrap();
            assert_eq!(
                (hits[0].id.as_str(), hits[1].id.as_str()),
                ("x", "xy"),
                "copies={on}"
            );
            assert_eq!(hits[0].score, 0.0);
            let zero = h.search(&[0.0; 3], 2).unwrap();
            assert!(zero.iter().all(|r| r.score == 1.0), "copies={on}");
        }
    }

    #[test]
    fn test_load_derives_copies_and_saves_none() {
        // An index saved without copies (0.6.7, x86) loads with them, and the
        // other way round. Five blocks and a bit, so several threads load.
        let (dim, mut rng) = (21, StdRng::seed_from_u64(34));
        let data = clustered(&mut rng, dim, 5 * VEC_BLOCK + 7);
        for saved in [false, true] {
            let mut h = with_copies(dim, Metric::Cosine, 150, saved);
            let mut store = Vec::new();
            for (i, v) in data.iter().enumerate() {
                put_all(&mut [&mut h], &mut store, &format!("v{i}"), v.clone());
            }
            let kinds: Vec<u32> = h
                .snapshot_sections()
                .unwrap()
                .1
                .iter()
                .map(|(k, _)| *k)
                .collect();
            // The copies save only their scales; codes.vxc holds the bytes.
            let scales = kinds.contains(&(SectionKind::Scales as u32));
            assert_eq!((kinds.len(), scales), (10 + saved as usize, saved));
            // Without saved norms, load derives them too.
            for drop_norms in [false, true] {
                for loads in [false, true] {
                    let mut l = reload_as(&h, &store, loads, |s| {
                        if drop_norms {
                            let norms = SectionKind::Norms as u32;
                            s.iter_mut().find(|(k, _)| *k == norms).unwrap().0 = 999;
                        }
                    })
                    .unwrap();
                    assert_eq!((&l.vectors, &l.norms), (&h.vectors, &h.norms));
                    assert_eq!(l.links0, h.links0);
                    if loads {
                        assert_copies_current(&l);
                    } else {
                        assert!(l.codes.is_empty() && l.scales.is_empty());
                    }
                    put_all(&mut [&mut l], &mut store.clone(), "new", vec![0.5; dim]);
                    let hits = l.search(&[0.5; 21], 5).unwrap();
                    assert_eq!(hits[0].id, "new");
                    assert_exact(&l, &[0.5; 21], &hits);
                }
            }
        }
    }

    /// `n` clustered nodes, then 10 replaced in place and one deleted, so node
    /// and slot numbers differ. Returns the index and its slot store.
    fn churned(dim: usize, n: usize, copies: bool, seed: u64) -> (HnswIndex, Vec<Vec<f32>>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let data = clustered(&mut rng, dim, n);
        let mut h = with_copies(dim, Metric::Cosine, 100, copies);
        let mut store = Vec::new();
        for (i, v) in data.iter().enumerate() {
            put_all(&mut [&mut h], &mut store, &format!("v{i}"), v.clone());
        }
        for i in (0..30).step_by(3) {
            let v = data[i + 1].iter().map(|x| -x).collect();
            put_all(&mut [&mut h], &mut store, &format!("v{i}"), v);
        }
        h.delete("v1").unwrap();
        (h, store)
    }

    fn ids_and_scores(hits: &[SearchResult]) -> Vec<(String, f32)> {
        hits.iter().map(|r| (r.id.clone(), r.score)).collect()
    }

    #[test]
    fn mapped_load_matches_read_load() {
        let dim = 21;
        let queries = clustered(&mut StdRng::seed_from_u64(36), dim, 50);
        for on in [false, true] {
            let (h, store) = churned(dim, 3 * VEC_BLOCK + 5, on, 35);
            let tmp = tempfile::TempDir::new().unwrap();
            write_store(tmp.path(), dim, &store, store.len());
            let read = reload_as(&h, &store, on, |_| {}).unwrap();
            let mapped = reload_mapped(&h, tmp.path(), on, |_| {}).unwrap();
            assert_eq!(
                (&mapped.vectors, &mapped.norms),
                (&read.vectors, &read.norms)
            );
            assert_eq!((&mapped.codes, &mapped.scales), (&read.codes, &read.scales));
            assert_eq!(mapped.codes.len(), if on { h.ids.len() } else { 0 });
            for q in &queries {
                let (a, b) = (read.search(q, 10).unwrap(), mapped.search(q, 10).unwrap());
                assert_eq!(ids_and_scores(&a), ids_and_scores(&b), "copies={on}");
            }
        }
    }

    #[test]
    fn mapped_load_never_writes_files() {
        let dim = 16;
        let (h, store) = churned(dim, 300, true, 37);
        let tmp = tempfile::TempDir::new().unwrap();
        write_store(tmp.path(), dim, &store, store.len());
        let read = |f: &str| std::fs::read(tmp.path().join(f)).unwrap();
        let before = [read("vectors.vex"), read(CODES)];
        let mut l = reload_mapped(&h, tmp.path(), true, |_| {}).unwrap();
        let next = store.len() as u32;
        // Replace in place, delete, and reuse the deleted node.
        l.insert_slot("v3".into(), vec![0.25; dim], meta_for("v3"), next)
            .unwrap();
        l.delete("v4").unwrap();
        l.insert_slot("new".into(), vec![-0.5; dim], meta_for("new"), next + 1)
            .unwrap();
        assert_eq!(l.search(&[0.25; 16], 1).unwrap()[0].id, "v3");
        assert_eq!(l.search(&[-0.5; 16], 1).unwrap()[0].id, "new");
        assert_copies_current(&l);
        drop(l);
        assert!(
            before == [read("vectors.vex"), read(CODES)],
            "a file changed"
        );
    }

    #[test]
    fn missing_codes_are_encoded() {
        let dim = 12;
        let (h, store) = churned(dim, 200, true, 38);
        let n = store.len();
        let tmp = tempfile::TempDir::new().unwrap();
        write_store(tmp.path(), dim, &store, n);
        // The last 3 rows sit past the count, zeroed, as a crash mid-append
        // could leave them.
        let path = tmp.path().join(CODES);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[8..12].copy_from_slice(&(n as u32 - 3).to_le_bytes());
        bytes[CODES_HEADER + (n - 3) * dim..].fill(0);
        std::fs::write(&path, bytes).unwrap();
        let l = reload_mapped(&h, tmp.path(), true, |_| {}).unwrap();
        assert_copies_current(&l);
        // A snapshot without scales (0.6.9, or saved on x86) encodes them all.
        let scales = SectionKind::Scales as u32;
        let old = reload_mapped(&h, tmp.path(), true, |s| {
            s.iter_mut().find(|(k, _)| *k == scales).unwrap().0 = 999;
        })
        .unwrap();
        assert_copies_current(&old);
    }

    #[test]
    fn test_load_fails_on_a_bad_vector_in_any_block() {
        let dim = 4;
        let mut h = with_copies(dim, Metric::Cosine, 150, true);
        let mut store = Vec::new();
        for i in 0..4 * VEC_BLOCK {
            put_all(
                &mut [&mut h],
                &mut store,
                &format!("v{i}"),
                vec![i as f32, 1.0, 2.0, 3.0],
            );
        }
        assert!(reload(&h, &store, |_| {}).is_some());
        assert!(
            reload(&h, &store[..store.len() - 1], |_| {}).is_none(),
            "missing slot"
        );
        for at in [0, VEC_BLOCK + 3, store.len() - 1] {
            for len in [dim - 1, dim + 1] {
                let mut bad = store.clone();
                bad[at].resize(len, 0.0);
                assert!(reload(&h, &bad, |_| {}).is_none(), "{len} floats at {at}");
            }
        }
    }

    #[test]
    fn test_copies_are_for_cosine_up_to_the_dot_limit() {
        use crate::distance::int8;
        let on = |dim, metric| with_copies(dim, metric, 50, true).config.copies;
        assert!(on(8, Metric::Cosine) && on(int8::MAX_DIM, Metric::Cosine));
        assert!(!on(int8::MAX_DIM + 1, Metric::Cosine));
        assert!(!on(8, Metric::Euclidean) && !on(8, Metric::DotProduct));
        assert!(!with_copies(8, Metric::Cosine, 50, false).config.copies);
        assert_eq!(HnswConfig::default().copies, int8::fast());
    }

    #[test]
    fn test_metadata_preserved() {
        let mut idx = make_hnsw(3);
        let meta = HashMap::from([("tag".into(), serde_json::json!("test"))]);
        idx.insert("a".into(), vec![1.0, 0.0, 0.0], meta).unwrap();

        let results = idx.search(&[1.0, 0.0, 0.0], 1).unwrap();
        assert_eq!(results[0].metadata["tag"], "test");
    }

    /// Candidates `ids` with their distance to node `base`, nearest first.
    fn candidates(h: &HnswIndex, base: &str, ids: &[&str]) -> Vec<Candidate> {
        let p = h.probe_of(h.node(base).unwrap());
        let mut c: Vec<Candidate> = ids
            .iter()
            .map(|id| {
                let idx = h.node(id).unwrap();
                Candidate {
                    idx,
                    distance: h.dist(&p, idx),
                }
            })
            .collect();
        c.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
        c
    }

    fn index_of(points: &[(&str, [f32; 2])]) -> HnswIndex {
        let mut h = HnswIndex::new(2, Metric::Euclidean, HnswConfig::default());
        for (id, v) in points {
            h.insert(id.to_string(), v.to_vec(), HashMap::new())
                .unwrap();
        }
        h
    }

    #[test]
    fn test_diverse_selection_drops_shadowed_candidates() {
        // b sits next to a, so a link to a already covers it; c lies the
        // other way from the base.
        let mut h = index_of(&[
            ("base", [0.0, 0.0]),
            ("a", [1.0, 0.0]),
            ("b", [1.1, 0.1]),
            ("c", [0.0, 1.2]),
        ]);
        let ids = |v: &[&str]| v.iter().map(|id| h.node(id).unwrap()).collect::<Vec<_>>();
        let (ac, ab) = (ids(&["a", "c"]), ids(&["a", "b"]));
        let sorted = candidates(&h, "base", &["a", "b", "c"]);
        assert_eq!(h.select_neighbors(&sorted, 2), ac);
        h.diverse = false;
        assert_eq!(h.select_neighbors(&sorted, 2), ab, "the nearest rule");
    }

    #[test]
    fn test_diverse_selection_refills_to_half_m() {
        // Every point past a hides behind a. The rule alone keeps one link;
        // the nearest dropped ones top it up to m / 2 = 3.
        let near: Vec<(String, [f32; 2])> = (1..=6)
            .map(|k| (format!("n{k}"), [1.0 + 0.01 * k as f32, 0.01 * k as f32]))
            .collect();
        let mut pts = vec![("base", [0.0, 0.0]), ("a", [1.0, 0.0])];
        pts.extend(near.iter().map(|(id, v)| (id.as_str(), *v)));
        let h = index_of(&pts);
        let all: Vec<&str> = pts[1..].iter().map(|(id, _)| *id).collect();
        let want: Vec<u32> = ["a", "n1", "n2"]
            .iter()
            .map(|id| h.node(id).unwrap())
            .collect();
        assert_eq!(h.select_neighbors(&candidates(&h, "base", &all), 6), want);
    }

    #[test]
    fn test_dot_product_keeps_the_nearest_rule() {
        let rule = |m| HnswIndex::new(2, m, HnswConfig::default()).diverse;
        assert!(rule(Metric::Euclidean) && rule(Metric::Cosine));
        assert!(!rule(Metric::DotProduct));
    }

    #[test]
    fn test_saved_graph_keeps_its_rule() {
        let store: Vec<Vec<f32>> = (0..50)
            .map(|i| vec![i as f32, (i * 7 % 11) as f32])
            .collect();
        let mut h = HnswIndex::new(2, Metric::Euclidean, HnswConfig::default());
        for (i, v) in store.iter().enumerate() {
            h.insert_slot(i.to_string(), v.clone(), HashMap::new(), i as u32)
                .unwrap();
        }
        assert!(reload(&h, &store, |_| {}).unwrap().diverse, "a new graph");
        // As 0.6.6 to 0.6.11 built it: it keeps growing by the nearest rule.
        h.diverse = false;
        assert!(!reload(&h, &store, |_| {}).unwrap().diverse, "an old graph");
    }
}
