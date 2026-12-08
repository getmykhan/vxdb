pub mod flat;
pub mod hnsw;

use crate::error::VexResult;
use crate::types::{Metadata, SearchResult, VectorData};

/// `index.vxs` sections as (kind, bytes).
pub type Sections = Vec<(u32, Vec<u8>)>;

/// What a snapshot header records about an index beside its sections.
pub struct SnapshotMeta {
    pub node_count: u64,
    pub levels_drawn: u64,
    pub moved_since_build: u64,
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
    /// the hint and always return exact results.
    fn search_ef(
        &self,
        query: &[f32],
        top_k: usize,
        ef_search: Option<usize>,
    ) -> VexResult<Vec<SearchResult>>;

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
    /// that are absent or deleted.
    fn metadata(&self, id: &str) -> Option<&Metadata>;

    /// The index as `index.vxs` sections, or `None` if it saves none (flat
    /// rebuilds fast enough).
    fn snapshot_sections(&self) -> Option<(SnapshotMeta, Sections)> {
        None
    }
}
