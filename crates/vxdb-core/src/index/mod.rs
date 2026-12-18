pub mod flat;
pub mod hnsw;
pub mod ids;
pub mod rows;

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;

use crate::error::VexResult;
use crate::types::{Metadata, SearchResult, VectorData};

/// Loads metadata an index hasn't loaded: for each (id, slot), the row's
/// metadata while the row still points at that slot, else `None` (the row was
/// deleted or replaced since the index loaded).
pub type FetchMeta<'a> = dyn Fn(&[(&str, u32)]) -> VexResult<Vec<Option<Metadata>>> + Sync + 'a;

/// `index.vxs` sections as (kind, bytes).
pub type Sections = Vec<(u32, Vec<u8>)>;

/// What a snapshot header records about an index beside its sections.
pub struct SnapshotMeta {
    pub node_count: u64,
    pub levels_drawn: u64,
    pub moved_since_build: u64,
    /// Links chosen by the diversity heuristic (see `snapshot::Header`).
    pub diverse: bool,
}

pub trait VectorIndex: Send + Sync {
    fn insert(&mut self, id: String, vector: VectorData, metadata: Metadata) -> VexResult<()>;

    /// `insert` for a vector stored at `slot` in `vectors.vex`. Indexes that
    /// save a snapshot record the slot to match nodes to rows at open.
    fn insert_slot(
        &mut self,
        id: String,
        vector: VectorData,
        metadata: Metadata,
        slot: u32,
    ) -> VexResult<()> {
        let _ = slot;
        self.insert(id, vector, metadata)
    }

    /// Search with an optional per-query `ef_search` override.
    ///
    /// Higher `ef_search` explores more of the graph, trading latency for recall.
    /// `None` uses the index's configured default. Exact indexes (flat) ignore
    /// the hint and always return exact results. Hits whose metadata the
    /// index hasn't loaded go to `fetch` in one call; a hit `fetch` reports
    /// gone is dropped. Without `fetch` they come back with empty metadata.
    fn search_with(
        &self,
        query: &[f32],
        top_k: usize,
        ef_search: Option<usize>,
        fetch: Option<&FetchMeta>,
    ) -> VexResult<Vec<SearchResult>>;

    /// `search_with`, without loading metadata.
    fn search_ef(
        &self,
        query: &[f32],
        top_k: usize,
        ef_search: Option<usize>,
    ) -> VexResult<Vec<SearchResult>> {
        self.search_with(query, top_k, ef_search, None)
    }

    /// Search with the index's configured default `ef_search`.
    fn search(&self, query: &[f32], top_k: usize) -> VexResult<Vec<SearchResult>> {
        self.search_ef(query, top_k, None)
    }

    fn delete(&mut self, id: &str) -> VexResult<bool>;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn contains(&self, id: &str) -> bool;

    /// A record's metadata by id, without copying its vector. `None` for ids
    /// that are absent or deleted, and while it isn't loaded.
    fn metadata(&self, id: &str) -> Option<&Metadata>;

    /// Each id's metadata, loading through `fetch` what isn't loaded. `None`
    /// for an absent id and for one `fetch` reports gone.
    fn metadata_with(
        &self,
        ids: &[&str],
        fetch: Option<&FetchMeta>,
    ) -> VexResult<Vec<Option<Metadata>>> {
        let _ = fetch;
        Ok(ids.iter().map(|id| self.metadata(id).cloned()).collect())
    }

    /// Load `id`'s metadata from its row's JSON, if the index holds `id` at
    /// `slot` and hasn't loaded it.
    fn offer_metadata(&self, id: &str, slot: u32, json: &str) -> VexResult<()> {
        let _ = (id, slot, json);
        Ok(())
    }

    /// Live records whose metadata isn't loaded.
    fn unloaded_metadata(&self) -> usize {
        0
    }

    /// The `vectors.vex` slot a live id's vector came from.
    fn slot_of(&self, id: &str) -> Option<u32> {
        let _ = id;
        None
    }

    /// The index as `index.vxs` sections, or `None` if it saves none (flat
    /// rebuilds fast enough).
    fn snapshot_sections(&self) -> Option<(SnapshotMeta, Sections)> {
        None
    }

    /// Shares of nodes deleted and moved since the index was built fresh,
    /// which wear a graph down; nothing for an exact index.
    fn wear(&self) -> (f64, f64) {
        (0.0, 0.0)
    }
}

/// Each entry's metadata: set at insert, or after a snapshot load on first
/// use, through a `FetchMeta` pinned to the entry's slot.
#[derive(Default)]
pub(crate) struct LazyMeta {
    cells: Vec<OnceLock<Metadata>>,
    /// Cells not yet set.
    unloaded: AtomicUsize,
}

impl LazyMeta {
    /// `n` unset cells, except those `empty(i)` names, which hold no metadata.
    pub fn unloaded(n: usize, empty: impl Fn(usize) -> bool) -> Self {
        let cells: Vec<OnceLock<Metadata>> = (0..n)
            .map(|i| match empty(i) {
                true => OnceLock::from(Metadata::new()),
                false => OnceLock::new(),
            })
            .collect();
        let unset = cells.iter().filter(|c| c.get().is_none()).count();
        Self {
            cells,
            unloaded: AtomicUsize::new(unset),
        }
    }

    #[inline]
    pub fn get(&self, i: u32) -> Option<&Metadata> {
        self.cells[i as usize].get()
    }

    pub fn set(&mut self, i: u32, metadata: Metadata) {
        let cell = &mut self.cells[i as usize];
        if cell.get().is_none() {
            *self.unloaded.get_mut() -= 1;
        }
        *cell = OnceLock::from(metadata);
    }

    pub fn push(&mut self, metadata: Metadata) {
        self.cells.push(OnceLock::from(metadata));
    }

    /// Remove cell `i`, moving the last one into its place.
    pub fn swap_remove(&mut self, i: usize) {
        if self.cells.swap_remove(i).get().is_none() {
            *self.unloaded.get_mut() -= 1;
        }
    }

    /// Set cell `i` if it is empty. Readers may race; one wins.
    pub fn fill(&self, i: u32, metadata: Metadata) {
        if self.cells[i as usize].set(metadata).is_ok() {
            self.unloaded.fetch_sub(1, Relaxed);
        }
    }

    pub fn unloaded_count(&self) -> usize {
        self.unloaded.load(Relaxed)
    }

    /// Load through `fetch` the metadata of results that lack it: `pending`
    /// holds each one's position in `out`, entry and slot. Results whose rows
    /// are gone drop out.
    pub fn resolve(
        &self,
        out: &mut Vec<SearchResult>,
        pending: &[(usize, u32, u32)],
        fetch: &FetchMeta,
    ) -> VexResult<()> {
        let keys: Vec<(&str, u32)> = pending
            .iter()
            .map(|&(at, _, slot)| (out[at].id.as_str(), slot))
            .collect();
        let got = fetch(&keys)?;
        let mut gone = vec![false; out.len()];
        for (&(at, i, _), m) in pending.iter().zip(got) {
            match m {
                Some(m) => {
                    out[at].metadata = m.clone();
                    self.fill(i, m);
                }
                None => gone[at] = true,
            }
        }
        let mut at = 0;
        out.retain(|_| {
            at += 1;
            !gone[at - 1]
        });
        Ok(())
    }

    /// The metadata of each of `ids`, live at `found` (entry, slot) or
    /// absent. Unset cells load through `fetch`, or come back `None` without.
    pub fn lookup(
        &self,
        ids: &[&str],
        found: &[Option<(u32, u32)>],
        fetch: Option<&FetchMeta>,
    ) -> VexResult<Vec<Option<Metadata>>> {
        let mut out: Vec<Option<Metadata>> = found
            .iter()
            .map(|f| f.and_then(|(i, _)| self.get(i).cloned()))
            .collect();
        let Some(fetch) = fetch else {
            return Ok(out);
        };
        let mut at = Vec::new();
        let mut keys = Vec::new();
        for (k, f) in found.iter().enumerate() {
            if let Some((i, slot)) = *f {
                if self.get(i).is_none() {
                    at.push((k, i));
                    keys.push((ids[k], slot));
                }
            }
        }
        if keys.is_empty() {
            return Ok(out);
        }
        for (&(at, i), m) in at.iter().zip(fetch(&keys)?) {
            if let Some(m) = &m {
                self.fill(i, m.clone());
            }
            out[at] = m;
        }
        Ok(out)
    }

    /// Set entry `i`'s cell from its row's metadata JSON, if still empty.
    pub fn offer(&self, i: u32, json: &str) -> VexResult<()> {
        if self.get(i).is_none() {
            let m = match json {
                "{}" => Metadata::new(),
                json => serde_json::from_str(json)?,
            };
            self.fill(i, m);
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use crate::error::VexResult;
    use crate::types::Metadata;

    pub fn meta_for(id: &str) -> Metadata {
        HashMap::from([("id".to_string(), serde_json::json!(id))])
    }

    /// A fetch that answers from `meta_for`, counting calls, and reporting
    /// `gone` as deleted.
    pub fn counting_fetch<'a>(
        calls: &'a AtomicUsize,
        gone: &'a str,
    ) -> impl Fn(&[(&str, u32)]) -> VexResult<Vec<Option<Metadata>>> + Sync + 'a {
        move |keys: &[(&str, u32)]| {
            calls.fetch_add(1, Relaxed);
            Ok(keys
                .iter()
                .map(|&(id, _)| (id != gone).then(|| meta_for(id)))
                .collect())
        }
    }
}
