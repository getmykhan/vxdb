use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::RwLock;

use crate::distance::metric_for_kind;
use crate::error::{VexError, VexResult};
use crate::filter::Filter;
use crate::hybrid::{self, Bm25Index};
use crate::index::flat::FlatIndex;
use crate::index::hnsw::{HnswConfig, HnswIndex};
use crate::index::VectorIndex;
use crate::storage::mmap::open_lock;
use crate::storage::persistent::PersistentStorage;
use crate::storage::snapshot::{self, Header, Snapshot};
use crate::storage::wal::{WalEntry, WriteAheadLog};
use crate::types::{
    CollectionConfig, DistanceMetricKind, IndexKind, Metadata, SearchResult, VectorData,
};

// Snapshot rules, measured on 0.6.5 in Docker, 2026-12-06 (fast-reopen.md):
/// Unsaved rows close may leave for the next open to repair: about 1 ms of
/// inserts at 100k (644 us each).
const CLOSE_BUDGET_ROWS: usize = 2;
/// Rows repaired at open past which open writes a fresh snapshot: a write at
/// 100k costs about as much as 13 inserts.
const OPEN_WRITE_ROWS: usize = 13;
/// Deleted share at which open rebuilds: recall@10 of the worn graph fell
/// below a fresh build's at 20% deleted.
const MAX_DELETED_SHARE: f64 = 0.2;
/// Moved share (and repaired share at open) at which open rebuilds: recall
/// fell below a fresh build's at 10% moved.
const MAX_MOVED_SHARE: f64 = 0.1;

pub struct Collection {
    pub config: CollectionConfig,
    index: Box<dyn VectorIndex>,
    text_index: Bm25Index,
    storage: Option<PersistentStorage>,
    /// Original document text, kept in memory ONLY in ephemeral mode (storage = None).
    /// In persistent mode, documents are fetched lazily from SQLite for the top-k.
    mem_documents: HashMap<String, String>,
    /// Rows written since the last snapshot; the next open repairs them.
    unsaved_inserts: usize,
    /// False once a delete, or an upsert of an id the index holds, leaves an
    /// unsaved history a repair at open can't replay exactly.
    replayable: bool,
    /// Open loaded the graph from `index.vxs` instead of rebuilding it.
    loaded_from_snapshot: bool,
}

fn new_uid() -> String {
    format!("{:032x}", rand::random::<u128>())
}

fn uid_bytes(uid: &str) -> Option<[u8; 16]> {
    (uid.len() == 32)
        .then(|| u128::from_str_radix(uid, 16).ok())
        .flatten()
        .map(u128::to_le_bytes)
}

/// `index_kind` and `metric` as a snapshot header stores them.
fn kind_codes(config: &CollectionConfig) -> (u8, u8) {
    let kind = match config.index_kind {
        IndexKind::Flat => 0,
        IndexKind::Hnsw => 1,
    };
    let metric = match config.metric {
        DistanceMetricKind::Cosine => 0,
        DistanceMetricKind::Euclidean => 1,
        DistanceMetricKind::DotProduct => 2,
    };
    (kind, metric)
}

fn read_config(path: &Path) -> VexResult<CollectionConfig> {
    Ok(serde_json::from_slice(&fs::read(
        path.join("config.json"),
    )?)?)
}

/// Write then rename, so Database::open never reads half a config.
fn write_config(config: &CollectionConfig, path: &Path) -> VexResult<()> {
    let tmp = path.join("config.json.tmp");
    fs::write(&tmp, serde_json::to_string_pretty(config)?)?;
    fs::rename(&tmp, path.join("config.json"))?;
    Ok(())
}

impl Collection {
    pub fn new(config: CollectionConfig) -> Self {
        let index = Self::make_index(&config);
        Self {
            config,
            index,
            text_index: Bm25Index::new(),
            storage: None,
            mem_documents: HashMap::new(),
            unsaved_inserts: 0,
            replayable: true,
            loaded_from_snapshot: false,
        }
    }

    /// Create a new persistent collection, writing config to disk.
    ///
    /// Another process may create the same collection at the same moment. The
    /// creator holds the append lock, and config.json lands last, so a second
    /// creator finds it and stops instead of truncating live vectors.
    pub fn create_persistent(mut config: CollectionConfig, path: &Path) -> VexResult<Self> {
        config.uid = new_uid();
        fs::create_dir_all(path)?;
        let lock = open_lock(&path.join("vectors.vex"))?;
        lock.lock()?;
        let storage = Self::create_files(&config, path);
        lock.unlock()?;
        let storage = storage?;

        let index = Self::make_index(&config);
        Ok(Self {
            config,
            index,
            text_index: Bm25Index::new(),
            storage: Some(storage),
            mem_documents: HashMap::new(),
            unsaved_inserts: 0,
            replayable: true,
            loaded_from_snapshot: false,
        })
    }

    /// Call with the append lock held. A missing config.json means no process
    /// has opened this collection, so recreating the other files is safe.
    fn create_files(config: &CollectionConfig, path: &Path) -> VexResult<PersistentStorage> {
        let config_path = path.join("config.json");
        if config_path.exists() {
            return Err(VexError::CollectionAlreadyExists(config.name.clone()));
        }
        let storage = PersistentStorage::create(path, config.dimension)?;
        snapshot::remove(path);
        write_config(config, path)?;
        Ok(storage)
    }

    /// Open an existing persistent collection from disk. An HNSW collection
    /// loads its graph from `index.vxs` and repairs the rows written since;
    /// otherwise, or when the snapshot is unusable, open rebuilds from the rows.
    pub fn open(path: &Path) -> VexResult<Self> {
        let mut config = read_config(path)?;
        if config.uid.is_empty() {
            // Stores from before 0.6.6 have no uid. Best effort: a read-only
            // store stays without one and rebuilds on every open, as before.
            let with_uid = CollectionConfig {
                uid: new_uid(),
                ..config.clone()
            };
            if write_config(&with_uid, path).is_ok() {
                config = with_uid;
            }
        }
        let storage = PersistentStorage::open(path)?;
        snapshot::remove_stale_tmp(path);
        let hnsw = config.index_kind == IndexKind::Hnsw;

        let loaded = if hnsw {
            Self::load_snapshot(&config, &storage, path)?
        } else {
            None
        };
        let loaded_from_snapshot = loaded.is_some();
        let (index, text_index, unsaved_inserts, write): (Box<dyn VectorIndex>, _, _, _) =
            match loaded {
                Some((index, text_index, repaired, inserts)) => (
                    Box::new(index),
                    text_index,
                    inserts,
                    repaired > OPEN_WRITE_ROWS,
                ),
                None => {
                    let mut index = Self::make_index(&config);
                    let mut text_index = Bm25Index::new();
                    // One vector in memory at a time: the flat index copies each into its
                    // own buffer, so collecting them all first would double peak memory.
                    storage.for_each_entry(|(id, slot, vector, metadata, document)| {
                        index.insert_slot(id.clone(), vector, metadata, slot)?;
                        if let Some(doc) = &document {
                            text_index.insert(&id, doc);
                        }
                        Ok(())
                    })?;
                    (index, text_index, 0, hnsw)
                }
            };

        let mut c = Self {
            config,
            index,
            text_index,
            storage: Some(storage),
            mem_documents: HashMap::new(),
            unsaved_inserts,
            replayable: true,
            loaded_from_snapshot,
        };
        if write {
            c.save_snapshot();
        }
        Ok(c)
    }

    /// The HNSW graph from `index.vxs`, repaired to match the rows, with its
    /// BM25 index, the rows repaired (tombstones included) and the rows
    /// re-inserted. `None` when the file is missing, foreign or damaged, or
    /// the graph is worn enough that a rebuild serves recall better.
    fn load_snapshot(
        config: &CollectionConfig,
        storage: &PersistentStorage,
        path: &Path,
    ) -> VexResult<Option<(HnswIndex, Bm25Index, usize, usize)>> {
        let Some(snap) = Snapshot::read(path) else {
            return Ok(None);
        };
        let h = &snap.header;
        if (h.index_kind, h.metric) != kind_codes(config)
            || Some(h.store_uid) != uid_bytes(&config.uid)
        {
            return Ok(None);
        }
        let nodes = h.node_count as usize;
        let worn = |i: &HnswIndex| {
            i.deleted_share() >= MAX_DELETED_SHARE || i.moved_share() >= MAX_MOVED_SHARE
        };
        let metric = metric_for_kind(config.metric);
        // The graph first, then the rows one at a time: neither the file's
        // bytes nor every row's text sits in memory beside the whole graph.
        let loaded = storage.with_vector_reader(|read| {
            HnswIndex::from_snapshot(config.dimension, metric, HnswConfig::default(), snap, read)
        })?;
        let Some(mut index) = loaded.filter(|i| !worn(i)) else {
            return Ok(None);
        };
        // A row matches its node when the id is live there at the same
        // slot: same vector, same document version. Others get repaired.
        let mut seen = vec![false; nodes];
        let mut repairs = Vec::new();
        let mut text_index = Bm25Index::new();
        let mut rows = 0usize;
        let mut next = 0;
        storage.for_each_row(|id, slot, meta_json, document| {
            rows += 1;
            let metadata: Metadata = match meta_json {
                "{}" => Metadata::new(),
                json => serde_json::from_str(json)?,
            };
            if let Some(doc) = document {
                text_index.insert(id, doc);
            }
            // Rows come back in write order, which is node order until a
            // delete or a replace: try the next node before hashing the id.
            match index.node_if(next, id).or_else(|| index.node_of(id)) {
                Some((idx, s)) => {
                    next = idx + 1;
                    seen[idx as usize] = true;
                    if s == slot {
                        index.set_metadata(idx, metadata);
                    } else {
                        repairs.push((slot, id.to_string(), metadata));
                    }
                }
                None => repairs.push((slot, id.to_string(), metadata)),
            }
            Ok(())
        })?;
        // Live nodes without a row were deleted by another process.
        let gone: Vec<String> = index
            .live_ids()
            .filter(|id| {
                index
                    .node_of(id)
                    .is_some_and(|(idx, _)| !seen[idx as usize])
            })
            .map(String::from)
            .collect();
        let repaired = gone.len() + repairs.len();
        if repaired as f64 > MAX_MOVED_SHARE * rows as f64 {
            return Ok(None);
        }
        for id in &gone {
            index.delete(id)?;
        }
        // In write order, through the live insert path. A fresh mapping:
        // rows read after the first one was made may sit past its end.
        repairs.sort_by_key(|r| r.0);
        let inserts = repairs.len();
        storage.with_vector_reader(|read| {
            for (slot, id, metadata) in repairs {
                let mut vector = Vec::with_capacity(config.dimension);
                read(slot, &mut vector).ok_or_else(|| {
                    VexError::Internal(format!("row {id}: no vector at slot {slot}"))
                })?;
                index.insert_slot(id, vector, metadata, slot)?;
            }
            Ok::<_, VexError>(())
        })??;
        if worn(&index) {
            return Ok(None);
        }
        Ok(Some((index, text_index, repaired, inserts)))
    }

    /// Open loaded the graph from `index.vxs` instead of rebuilding it.
    pub fn loaded_from_snapshot(&self) -> bool {
        self.loaded_from_snapshot
    }

    /// Whether close should write a snapshot: the unsaved rows would cost the
    /// next open more than `CLOSE_BUDGET_ROWS` inserts, or can't be replayed.
    pub fn needs_snapshot(&self) -> bool {
        self.storage.is_some()
            && self.config.index_kind == IndexKind::Hnsw
            && (self.unsaved_inserts > CLOSE_BUDGET_ROWS || !self.replayable)
    }

    /// Write `index.vxs` so the next open loads this graph. False when there is
    /// nothing to save or anything fails; the old snapshot, or none, stays.
    pub fn save_snapshot(&mut self) -> bool {
        let Some(storage) = &self.storage else {
            return false;
        };
        let Some((meta, sections)) = self.index.snapshot_sections() else {
            return false;
        };
        let Some(store_uid) = uid_bytes(&self.config.uid) else {
            return false;
        };
        let dir = storage.path();
        // Another process may have deleted and re-created this collection
        // since this handle opened it; its graph isn't this one.
        if read_config(dir).ok().map(|c| c.uid) != Some(self.config.uid.clone()) {
            return false;
        }
        let (index_kind, metric) = kind_codes(&self.config);
        let hc = HnswConfig::default();
        let header = Header {
            index_kind,
            metric,
            dimension: self.config.dimension as u32,
            node_count: meta.node_count,
            store_uid,
            stamp: [0; 3],
            m: hc.m as u32,
            m_max0: hc.m_max0 as u32,
            ef_construction: hc.ef_construction as u32,
            levels_drawn: meta.levels_drawn,
            moved_since_build: meta.moved_since_build,
        };
        let refs: Vec<(u32, &[u8])> = sections.iter().map(|(k, b)| (*k, b.as_slice())).collect();
        if snapshot::write(dir, &header, &refs).is_err() {
            return false;
        }
        self.unsaved_inserts = 0;
        self.replayable = true;
        true
    }

    /// Record a persistent upsert of an id the index did or didn't hold.
    /// Persistent collections only: the in-memory (agent) path pays nothing.
    fn note_upsert(&mut self, id: &str) {
        if self.storage.is_some() {
            self.unsaved_inserts += 1;
            self.replayable &= !self.index.contains(id);
        }
    }

    fn make_index(config: &CollectionConfig) -> Box<dyn VectorIndex> {
        let metric = metric_for_kind(config.metric);
        match config.index_kind {
            IndexKind::Flat => Box::new(FlatIndex::new(config.dimension, metric)),
            IndexKind::Hnsw => Box::new(HnswIndex::new(
                config.dimension,
                metric,
                HnswConfig::default(),
            )),
        }
    }

    pub fn upsert(&mut self, id: String, vector: VectorData, metadata: Metadata) -> VexResult<()> {
        let slot = match &mut self.storage {
            Some(storage) => storage.save_entry(&id, &vector, &metadata, None)?,
            None => u32::MAX,
        };
        self.note_upsert(&id);
        self.index.insert_slot(id, vector, metadata, slot)
    }

    pub fn upsert_with_doc(
        &mut self,
        id: String,
        vector: VectorData,
        metadata: Metadata,
        document: &str,
    ) -> VexResult<()> {
        let slot = match &mut self.storage {
            Some(storage) => storage.save_entry(&id, &vector, &metadata, Some(document))?,
            None => u32::MAX,
        };
        self.note_upsert(&id);
        self.index.insert_slot(id.clone(), vector, metadata, slot)?;
        self.text_index.insert(&id, document);
        if self.storage.is_none() {
            self.mem_documents.insert(id, document.to_string());
        }
        Ok(())
    }

    pub fn upsert_batch(
        &mut self,
        ids: Vec<String>,
        vectors: Vec<VectorData>,
        metadata: Vec<Metadata>,
    ) -> VexResult<()> {
        if ids.len() != vectors.len() || ids.len() != metadata.len() {
            return Err(VexError::Internal(
                "ids, vectors, and metadata must have the same length".into(),
            ));
        }
        let slots = match &mut self.storage {
            Some(storage) => {
                let batch: Vec<_> = ids
                    .iter()
                    .zip(vectors.iter())
                    .zip(metadata.iter())
                    .map(|((id, v), m)| (id.clone(), v.clone(), m.clone(), None))
                    .collect();
                storage.save_batch(&batch)?
            }
            None => Vec::new(),
        };
        let slots = slots.into_iter().chain(std::iter::repeat(u32::MAX));
        for (((id, vec), meta), slot) in ids.into_iter().zip(vectors).zip(metadata).zip(slots) {
            self.note_upsert(&id);
            self.index.insert_slot(id, vec, meta, slot)?;
        }
        Ok(())
    }

    pub fn upsert_batch_with_docs(
        &mut self,
        ids: Vec<String>,
        vectors: Vec<VectorData>,
        metadata: Vec<Metadata>,
        documents: Vec<String>,
    ) -> VexResult<()> {
        if ids.len() != vectors.len() || ids.len() != metadata.len() || ids.len() != documents.len()
        {
            return Err(VexError::Internal(
                "ids, vectors, metadata, and documents must have the same length".into(),
            ));
        }
        let slots = match &mut self.storage {
            Some(storage) => {
                let batch: Vec<_> = ids
                    .iter()
                    .zip(vectors.iter())
                    .zip(metadata.iter())
                    .zip(documents.iter())
                    .map(|(((id, v), m), d)| (id.clone(), v.clone(), m.clone(), Some(d.clone())))
                    .collect();
                storage.save_batch(&batch)?
            }
            None => Vec::new(),
        };
        let slots = slots.into_iter().chain(std::iter::repeat(u32::MAX));
        for ((((id, vec), meta), doc), slot) in ids
            .into_iter()
            .zip(vectors)
            .zip(metadata)
            .zip(documents)
            .zip(slots)
        {
            self.note_upsert(&id);
            self.index.insert_slot(id.clone(), vec, meta, slot)?;
            self.text_index.insert(&id, &doc);
            if self.storage.is_none() {
                self.mem_documents.insert(id, doc);
            }
        }
        Ok(())
    }

    pub fn query(&self, vector: &[f32], top_k: usize) -> VexResult<Vec<SearchResult>> {
        self.query_ef(vector, top_k, None)
    }

    /// Vector search with an optional per-query `ef_search` override (HNSW only).
    pub fn query_ef(
        &self,
        vector: &[f32],
        top_k: usize,
        ef_search: Option<usize>,
    ) -> VexResult<Vec<SearchResult>> {
        let mut results = self.index.search_ef(vector, top_k, ef_search)?;
        self.attach_documents(&mut results)?;
        Ok(results)
    }

    pub fn query_with_filter(
        &self,
        vector: &[f32],
        top_k: usize,
        filter: &Filter,
    ) -> VexResult<Vec<SearchResult>> {
        self.query_with_filter_ef(vector, top_k, filter, None)
    }

    /// Filtered vector search with an optional per-query `ef_search` override.
    pub fn query_with_filter_ef(
        &self,
        vector: &[f32],
        top_k: usize,
        filter: &Filter,
        ef_search: Option<usize>,
    ) -> VexResult<Vec<SearchResult>> {
        let fetch_k = (top_k * 10).max(100);
        let candidates = self.index.search_ef(vector, fetch_k, ef_search)?;
        let mut filtered: Vec<SearchResult> = candidates
            .into_iter()
            .filter(|r| filter.matches(&r.metadata))
            .take(top_k)
            .collect();
        self.attach_documents(&mut filtered)?;
        Ok(filtered)
    }

    pub fn hybrid_query(
        &self,
        vector: &[f32],
        query_text: &str,
        top_k: usize,
        alpha: f32,
    ) -> VexResult<Vec<SearchResult>> {
        let fetch_k = (top_k * 10).max(100);

        let vector_results = self.index.search(vector, fetch_k)?;
        let keyword_results = self.text_index.search(query_text, fetch_k);

        let fused =
            hybrid::reciprocal_rank_fusion(&vector_results, &keyword_results, top_k, 60, alpha);

        let mut results: Vec<SearchResult> = fused
            .into_iter()
            .map(|(id, score)| self.hit(id, score))
            .collect();
        self.attach_documents(&mut results)?;
        Ok(results)
    }

    pub fn keyword_search(&self, query: &str, top_k: usize) -> VexResult<Vec<SearchResult>> {
        let mut out: Vec<SearchResult> = self
            .text_index
            .search(query, top_k)
            .into_iter()
            .map(|(id, score)| self.hit(id, score as f32))
            .collect();
        self.attach_documents(&mut out)?;
        Ok(out)
    }

    /// A result for `id` with its metadata looked up by id, so keyword and
    /// hybrid hits cost one lookup each instead of a scan of every vector.
    fn hit(&self, id: String, score: f32) -> SearchResult {
        SearchResult {
            metadata: self.index.metadata(&id).cloned().unwrap_or_default(),
            id,
            score,
            document: None,
        }
    }

    /// Fetch document text for the given ids: from SQLite in persistent mode,
    /// from the in-memory map in ephemeral mode. Missing ids are simply absent.
    fn fetch_documents(&self, ids: &[String]) -> VexResult<HashMap<String, String>> {
        match &self.storage {
            Some(storage) => storage.get_documents(ids),
            None => Ok(ids
                .iter()
                .filter_map(|id| self.mem_documents.get(id).map(|d| (id.clone(), d.clone())))
                .collect()),
        }
    }

    /// Attach document text to the (already top-k) results in place.
    fn attach_documents(&self, results: &mut [SearchResult]) -> VexResult<()> {
        // The keyword index holds every document this handle read or wrote.
        // Another handle or process sharing the store may have written one it
        // never saw, so skip the lookup only while nobody else has committed.
        if let Some(storage) = &self.storage {
            if self.text_index.is_empty() && storage.unchanged_since_open()? {
                return Ok(());
            }
        }
        let ids: Vec<String> = results.iter().map(|r| r.id.clone()).collect();
        let docs = self.fetch_documents(&ids)?;
        for r in results.iter_mut() {
            r.document = docs.get(&r.id).cloned();
        }
        Ok(())
    }

    pub fn delete(&mut self, id: &str) -> VexResult<bool> {
        if let Some(storage) = &self.storage {
            storage.delete_entry(id)?;
        }
        self.text_index.remove(id);
        self.mem_documents.remove(id);
        let removed = self.index.delete(id)?;
        if removed && self.storage.is_some() {
            self.replayable = false;
        }
        Ok(removed)
    }

    pub fn count(&self) -> usize {
        self.index.len()
    }

    pub fn contains(&self, id: &str) -> bool {
        self.index.contains(id)
    }
}

pub struct Database {
    collections: RwLock<HashMap<String, RwLock<Collection>>>,
    base_path: Option<PathBuf>,
    wal: RwLock<Option<WriteAheadLog>>,
    closed: AtomicBool,
}

impl Database {
    fn check_open(&self) -> VexResult<()> {
        if self.closed.load(Ordering::Acquire) {
            return Err(VexError::Internal("database is closed".into()));
        }
        Ok(())
    }

    /// Save each HNSW collection's graph where the next open would otherwise
    /// repair more than a millisecond of rows or a history it can't replay,
    /// then release every collection and the WAL and refuse further calls.
    /// Idempotent and infallible: a collection whose save fails gets repaired
    /// or rebuilt at the next open.
    pub fn close(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut collections = self.collections.write();
        for coll in collections.values() {
            let mut coll = coll.write();
            if coll.needs_snapshot() {
                coll.save_snapshot();
            }
        }
        // Memory, SQLite connections, mappings and file handles go now, not
        // with the last Python reference (Windows can't delete open files).
        collections.clear();
        *self.wal.write() = None;
    }

    /// Create an in-memory database (no persistence).
    pub fn new() -> Self {
        Self {
            collections: RwLock::new(HashMap::new()),
            base_path: None,
            wal: RwLock::new(None),
            closed: AtomicBool::new(false),
        }
    }

    /// Open or create a persistent database at the given path.
    pub fn open(path: &Path) -> VexResult<Self> {
        fs::create_dir_all(path)?;
        let collections_dir = path.join("collections");
        fs::create_dir_all(&collections_dir)?;

        let mut collections = HashMap::new();

        // Load existing collections from disk
        if collections_dir.exists() {
            for entry in fs::read_dir(&collections_dir)? {
                let entry = entry?;
                if entry.file_type()?.is_dir() {
                    let coll_path = entry.path();
                    if coll_path.join("config.json").exists() {
                        let coll = Collection::open(&coll_path)?;
                        let name = coll.config.name.clone();
                        collections.insert(name, RwLock::new(coll));
                    }
                }
            }
        }

        // Open WAL and replay un-checkpointed entries
        let wal_path = path.join("vxdb.wal");
        let wal = if wal_path.exists() {
            WriteAheadLog::open(&wal_path)?
        } else {
            WriteAheadLog::create(&wal_path)?
        };

        let entries = wal.replay()?;

        // Creates and deletes stay in the WAL until the next open, after they
        // already ran. Only the last one per collection decides its state:
        // replaying an older delete would remove a collection created after it.
        let last_ddl: HashMap<&str, usize> = entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| match e {
                WalEntry::CreateCollection { name, .. } | WalEntry::DeleteCollection { name } => {
                    Some((name.as_str(), i))
                }
                _ => None,
            })
            .collect();

        // Replay WAL entries into in-memory state + disk storage
        for (i, entry) in entries.iter().enumerate() {
            if let WalEntry::CreateCollection { name, .. } | WalEntry::DeleteCollection { name } =
                entry
            {
                if last_ddl[name.as_str()] != i {
                    continue;
                }
            }
            match entry {
                WalEntry::CreateCollection {
                    name,
                    dimension,
                    metric,
                    index_kind,
                } => {
                    if !collections.contains_key(name) {
                        let config = CollectionConfig::new(name, *dimension)
                            .with_metric(parse_metric_str(metric))
                            .with_index(parse_index_str(index_kind));
                        let coll_path = collections_dir.join(name);
                        // Another process may finish creating it while we scan.
                        let coll = match Collection::create_persistent(config, &coll_path) {
                            Err(VexError::CollectionAlreadyExists(_)) => {
                                Collection::open(&coll_path)?
                            }
                            other => other?,
                        };
                        collections.insert(name.clone(), RwLock::new(coll));
                    }
                }
                WalEntry::DeleteCollection { name } => {
                    collections.remove(name);
                    let coll_path = collections_dir.join(name);
                    if coll_path.exists() {
                        let _ = fs::remove_dir_all(&coll_path);
                    }
                }
                WalEntry::Upsert {
                    collection,
                    id,
                    vector,
                    metadata,
                    document,
                } => {
                    if let Some(coll_lock) = collections.get(collection) {
                        let mut coll = coll_lock.write();
                        if let Some(doc) = document {
                            coll.upsert_with_doc(
                                id.clone(),
                                vector.clone(),
                                metadata.clone(),
                                doc,
                            )?;
                        } else {
                            coll.upsert(id.clone(), vector.clone(), metadata.clone())?;
                        }
                    }
                }
                WalEntry::Delete { collection, id } => {
                    if let Some(coll_lock) = collections.get(collection) {
                        let mut coll = coll_lock.write();
                        coll.delete(id)?;
                    }
                }
                WalEntry::Checkpoint => {}
            }
        }

        // Checkpoint to clear replayed entries
        let mut wal = wal;
        if !entries.is_empty() {
            wal.checkpoint()?;
        }

        Ok(Self {
            collections: RwLock::new(collections),
            base_path: Some(path.to_path_buf()),
            wal: RwLock::new(Some(wal)),
            closed: AtomicBool::new(false),
        })
    }

    pub fn create_collection(&self, config: CollectionConfig) -> VexResult<()> {
        self.check_open()?;
        let mut collections = self.collections.write();
        if collections.contains_key(&config.name) {
            return Err(VexError::CollectionAlreadyExists(config.name.clone()));
        }

        if let Some(wal) = self.wal.write().as_mut() {
            wal.append(&WalEntry::CreateCollection {
                name: config.name.clone(),
                dimension: config.dimension,
                metric: format!("{:?}", config.metric),
                index_kind: format!("{:?}", config.index_kind),
            })?;
        }

        let name = config.name.clone();
        let coll = if let Some(base) = &self.base_path {
            let coll_path = base.join("collections").join(&name);
            Collection::create_persistent(config, &coll_path)?
        } else {
            Collection::new(config)
        };

        collections.insert(name, RwLock::new(coll));
        Ok(())
    }

    pub fn list_collections(&self) -> VexResult<Vec<String>> {
        self.check_open()?;
        let collections = self.collections.read();
        Ok(collections.keys().cloned().collect())
    }

    pub fn delete_collection(&self, name: &str) -> VexResult<()> {
        self.check_open()?;
        let mut collections = self.collections.write();
        if collections.remove(name).is_none() {
            return Err(VexError::CollectionNotFound(name.into()));
        }

        if let Some(wal) = self.wal.write().as_mut() {
            wal.append(&WalEntry::DeleteCollection { name: name.into() })?;
        }

        if let Some(base) = &self.base_path {
            let coll_path = base.join("collections").join(name);
            if coll_path.exists() {
                fs::remove_dir_all(&coll_path)?;
            }
        }

        Ok(())
    }

    pub fn with_collection<F, R>(&self, name: &str, f: F) -> VexResult<R>
    where
        F: FnOnce(&Collection) -> VexResult<R>,
    {
        self.check_open()?;
        let collections = self.collections.read();
        let coll = collections
            .get(name)
            .ok_or_else(|| VexError::CollectionNotFound(name.into()))?;
        let coll = coll.read();
        f(&coll)
    }

    pub fn with_collection_mut<F, R>(&self, name: &str, f: F) -> VexResult<R>
    where
        F: FnOnce(&mut Collection) -> VexResult<R>,
    {
        self.check_open()?;
        let collections = self.collections.read();
        let coll = collections
            .get(name)
            .ok_or_else(|| VexError::CollectionNotFound(name.into()))?;
        let mut coll = coll.write();
        f(&mut coll)
    }
}

impl Drop for Database {
    fn drop(&mut self) {
        self.close();
    }
}

impl Default for Database {
    fn default() -> Self {
        Self::new()
    }
}

fn parse_metric_str(s: &str) -> DistanceMetricKind {
    match s {
        "Cosine" => DistanceMetricKind::Cosine,
        "Euclidean" => DistanceMetricKind::Euclidean,
        "DotProduct" => DistanceMetricKind::DotProduct,
        _ => DistanceMetricKind::Cosine,
    }
}

fn parse_index_str(s: &str) -> IndexKind {
    match s {
        "Flat" => IndexKind::Flat,
        "Hnsw" => IndexKind::Hnsw,
        _ => IndexKind::Flat,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CollectionConfig, DistanceMetricKind};
    use std::collections::HashMap;

    fn make_db() -> Database {
        Database::new()
    }

    fn sample_config(name: &str) -> CollectionConfig {
        CollectionConfig::new(name, 3).with_metric(DistanceMetricKind::Cosine)
    }

    #[test]
    fn test_create_and_list_collections() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();
        db.create_collection(sample_config("images")).unwrap();

        let mut names = db.list_collections().unwrap();
        names.sort();
        assert_eq!(names, vec!["docs", "images"]);
    }

    #[test]
    fn test_create_duplicate_collection_fails() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();
        let result = db.create_collection(sample_config("docs"));
        assert!(matches!(result, Err(VexError::CollectionAlreadyExists(_))));
    }

    #[test]
    fn test_delete_collection() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();
        db.delete_collection("docs").unwrap();
        assert!(db.list_collections().unwrap().is_empty());
    }

    #[test]
    fn test_delete_nonexistent_collection() {
        let db = make_db();
        let result = db.delete_collection("nope");
        assert!(matches!(result, Err(VexError::CollectionNotFound(_))));
    }

    #[test]
    fn test_upsert_and_query() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();

        db.with_collection_mut("docs", |c| {
            c.upsert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())?;
            c.upsert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new())?;
            c.upsert("c".into(), vec![1.0, 0.1, 0.0], HashMap::new())?;
            Ok(())
        })
        .unwrap();

        let results = db
            .with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 2))
            .unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, "a");
    }

    #[test]
    fn test_batch_upsert() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();

        db.with_collection_mut("docs", |c| {
            c.upsert_batch(
                vec!["a".into(), "b".into(), "c".into()],
                vec![
                    vec![1.0, 0.0, 0.0],
                    vec![0.0, 1.0, 0.0],
                    vec![0.0, 0.0, 1.0],
                ],
                vec![HashMap::new(), HashMap::new(), HashMap::new()],
            )
        })
        .unwrap();

        let count = db.with_collection("docs", |c| Ok(c.count())).unwrap();
        assert_eq!(count, 3);
    }

    #[test]
    fn test_delete_vector() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();

        db.with_collection_mut("docs", |c| {
            c.upsert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())?;
            c.upsert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new())?;
            Ok(())
        })
        .unwrap();

        let deleted = db.with_collection_mut("docs", |c| c.delete("a")).unwrap();
        assert!(deleted);

        let count = db.with_collection("docs", |c| Ok(c.count())).unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn test_query_nonexistent_collection() {
        let db = make_db();
        let result = db.with_collection("nope", |c| c.query(&[1.0], 1));
        assert!(matches!(result, Err(VexError::CollectionNotFound(_))));
    }

    #[test]
    fn test_metadata_preserved() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();

        let meta = HashMap::from([("color".into(), serde_json::json!("red"))]);
        db.with_collection_mut("docs", |c| c.upsert("a".into(), vec![1.0, 0.0, 0.0], meta))
            .unwrap();

        let results = db
            .with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 1))
            .unwrap();
        assert_eq!(results[0].metadata["color"], "red");
    }

    #[test]
    fn test_upsert_overwrites() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();

        db.with_collection_mut("docs", |c| {
            c.upsert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())?;
            c.upsert("a".into(), vec![0.0, 1.0, 0.0], HashMap::new())?;
            Ok(())
        })
        .unwrap();

        let count = db.with_collection("docs", |c| Ok(c.count())).unwrap();
        assert_eq!(count, 1);

        // Query toward [0,1,0] -- should find "a" now pointing there
        let results = db
            .with_collection("docs", |c| c.query(&[0.0, 1.0, 0.0], 1))
            .unwrap();
        assert_eq!(results[0].id, "a");
        assert!(results[0].score < 0.01);
    }

    #[test]
    fn test_filtered_query() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();

        db.with_collection_mut("docs", |c| {
            c.upsert(
                "a".into(),
                vec![1.0, 0.0, 0.0],
                HashMap::from([("color".into(), serde_json::json!("red"))]),
            )?;
            c.upsert(
                "b".into(),
                vec![0.9, 0.1, 0.0],
                HashMap::from([("color".into(), serde_json::json!("blue"))]),
            )?;
            c.upsert(
                "c".into(),
                vec![0.8, 0.2, 0.0],
                HashMap::from([("color".into(), serde_json::json!("red"))]),
            )?;
            Ok(())
        })
        .unwrap();

        let filter =
            crate::filter::Filter::parse(&serde_json::json!({"color": {"$eq": "red"}})).unwrap();

        let results = db
            .with_collection("docs", |c| {
                c.query_with_filter(&[1.0, 0.0, 0.0], 10, &filter)
            })
            .unwrap();

        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|r| r.metadata["color"] == "red"));
        assert_eq!(results[0].id, "a");
        assert_eq!(results[1].id, "c");
    }

    #[test]
    fn test_filtered_query_with_numeric_range() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();

        db.with_collection_mut("docs", |c| {
            c.upsert(
                "cheap".into(),
                vec![1.0, 0.0, 0.0],
                HashMap::from([("price".into(), serde_json::json!(10))]),
            )?;
            c.upsert(
                "mid".into(),
                vec![0.9, 0.1, 0.0],
                HashMap::from([("price".into(), serde_json::json!(50))]),
            )?;
            c.upsert(
                "expensive".into(),
                vec![0.8, 0.2, 0.0],
                HashMap::from([("price".into(), serde_json::json!(200))]),
            )?;
            Ok(())
        })
        .unwrap();

        let filter =
            crate::filter::Filter::parse(&serde_json::json!({"price": {"$lte": 50}})).unwrap();

        let results = db
            .with_collection("docs", |c| {
                c.query_with_filter(&[1.0, 0.0, 0.0], 10, &filter)
            })
            .unwrap();

        assert_eq!(results.len(), 2);
        assert!(results
            .iter()
            .all(|r| { r.metadata["price"].as_i64().unwrap() <= 50 }));
    }

    #[test]
    fn test_euclidean_collection() {
        let db = make_db();
        let config = CollectionConfig::new("euc", 2).with_metric(DistanceMetricKind::Euclidean);
        db.create_collection(config).unwrap();

        db.with_collection_mut("euc", |c| {
            c.upsert("origin".into(), vec![0.0, 0.0], HashMap::new())?;
            c.upsert("near".into(), vec![1.0, 0.0], HashMap::new())?;
            c.upsert("far".into(), vec![10.0, 10.0], HashMap::new())?;
            Ok(())
        })
        .unwrap();

        let results = db
            .with_collection("euc", |c| c.query(&[0.0, 0.0], 3))
            .unwrap();
        assert_eq!(results[0].id, "origin");
        assert_eq!(results[1].id, "near");
        assert_eq!(results[2].id, "far");
    }

    #[test]
    fn test_upsert_with_documents() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();

        db.with_collection_mut("docs", |c| {
            c.upsert_batch_with_docs(
                vec!["a".into(), "b".into(), "c".into()],
                vec![
                    vec![1.0, 0.0, 0.0],
                    vec![0.0, 1.0, 0.0],
                    vec![0.5, 0.5, 0.0],
                ],
                vec![HashMap::new(), HashMap::new(), HashMap::new()],
                vec![
                    "machine learning for image recognition".into(),
                    "cooking recipes for pasta and pizza".into(),
                    "deep learning neural networks".into(),
                ],
            )
        })
        .unwrap();

        let count = db.with_collection("docs", |c| Ok(c.count())).unwrap();
        assert_eq!(count, 3);
    }

    #[test]
    fn test_keyword_search() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();

        db.with_collection_mut("docs", |c| {
            c.upsert_batch_with_docs(
                vec!["ml".into(), "cook".into(), "dl".into()],
                vec![
                    vec![1.0, 0.0, 0.0],
                    vec![0.0, 1.0, 0.0],
                    vec![0.5, 0.5, 0.0],
                ],
                vec![HashMap::new(), HashMap::new(), HashMap::new()],
                vec![
                    "machine learning for image recognition".into(),
                    "cooking recipes for pasta and pizza".into(),
                    "deep learning neural networks".into(),
                ],
            )
        })
        .unwrap();

        let results = db
            .with_collection("docs", |c| c.keyword_search("machine learning", 10))
            .unwrap();

        assert!(!results.is_empty());
        // "ml" should rank highest for "machine learning"
        assert_eq!(results[0].id, "ml");
    }

    #[test]
    fn test_hybrid_query() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();

        db.with_collection_mut("docs", |c| {
            c.upsert_batch_with_docs(
                vec!["vec_close".into(), "text_match".into(), "both".into()],
                vec![
                    vec![1.0, 0.0, 0.0], // closest to query vector
                    vec![0.0, 1.0, 0.0], // far from query vector
                    vec![0.8, 0.2, 0.0], // somewhat close to query vector
                ],
                vec![HashMap::new(), HashMap::new(), HashMap::new()],
                vec![
                    "unrelated content about cooking".into(),
                    "machine learning and artificial intelligence".into(),
                    "machine learning for image processing".into(),
                ],
            )
        })
        .unwrap();

        // Pure vector search: vec_close should win
        let vec_results = db
            .with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 3))
            .unwrap();
        assert_eq!(vec_results[0].id, "vec_close");

        // Pure keyword search: text_match should win
        let kw_results = db
            .with_collection("docs", |c| c.keyword_search("machine learning", 3))
            .unwrap();
        assert!(kw_results.iter().any(|r| r.id == "text_match"));

        // Hybrid (alpha=0.5): "both" has decent vector AND keyword match
        let hybrid = db
            .with_collection("docs", |c| {
                c.hybrid_query(&[1.0, 0.0, 0.0], "machine learning", 3, 0.5)
            })
            .unwrap();
        assert_eq!(hybrid.len(), 3);
        // "both" should rank well because it appears in both result sets
        let both_rank = hybrid.iter().position(|r| r.id == "both").unwrap();
        assert!(
            both_rank <= 1,
            "expected 'both' in top 2, got rank {}",
            both_rank
        );
    }

    #[test]
    fn test_hybrid_alpha_extremes() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();

        db.with_collection_mut("docs", |c| {
            c.upsert_batch_with_docs(
                vec!["vec_only".into(), "text_only".into()],
                vec![vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0]],
                vec![HashMap::new(), HashMap::new()],
                vec![
                    "unrelated document".into(),
                    "quantum computing research".into(),
                ],
            )
        })
        .unwrap();

        // alpha=1.0 (pure vector): vec_only should win
        let results = db
            .with_collection("docs", |c| {
                c.hybrid_query(&[1.0, 0.0, 0.0], "quantum computing", 2, 1.0)
            })
            .unwrap();
        assert_eq!(results[0].id, "vec_only");

        // alpha=0.0 (pure keyword): text_only should win
        let results = db
            .with_collection("docs", |c| {
                c.hybrid_query(&[1.0, 0.0, 0.0], "quantum computing", 2, 0.0)
            })
            .unwrap();
        assert_eq!(results[0].id, "text_only");
    }

    // ---- Persistence tests ----

    #[test]
    fn test_persistent_round_trip() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("testdb");

        // Create, insert, drop
        {
            let db = Database::open(&db_path).unwrap();
            db.create_collection(sample_config("docs")).unwrap();

            db.with_collection_mut("docs", |c| {
                c.upsert(
                    "a".into(),
                    vec![1.0, 0.0, 0.0],
                    HashMap::from([("color".into(), serde_json::json!("red"))]),
                )?;
                c.upsert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new())?;
                Ok(())
            })
            .unwrap();

            let count = db.with_collection("docs", |c| Ok(c.count())).unwrap();
            assert_eq!(count, 2);
        }

        // Reopen and verify data survived
        {
            let db = Database::open(&db_path).unwrap();
            let names = db.list_collections().unwrap();
            assert_eq!(names, vec!["docs"]);

            let count = db.with_collection("docs", |c| Ok(c.count())).unwrap();
            assert_eq!(count, 2);

            let results = db
                .with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 2))
                .unwrap();
            assert_eq!(results[0].id, "a");
            assert_eq!(results[0].metadata["color"], "red");
        }
    }

    #[test]
    fn test_second_handle_cannot_recreate_a_live_collection() {
        // Two handles = two processes. `late` opened before `early` created
        // "docs", so its own map has no "docs" and it tries to create it again.
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("testdb");
        let early = Database::open(&db_path).unwrap();
        let late = Database::open(&db_path).unwrap();

        early.create_collection(sample_config("docs")).unwrap();
        early
            .with_collection_mut("docs", |c| {
                c.upsert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            })
            .unwrap();

        let again = late.create_collection(sample_config("docs"));
        assert!(matches!(again, Err(VexError::CollectionAlreadyExists(_))));

        let db = Database::open(&db_path).unwrap();
        let hits = db
            .with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 1))
            .unwrap();
        assert_eq!(hits[0].id, "a");
    }

    #[test]
    fn test_persistent_delete_survives_restart() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("testdb");

        {
            let db = Database::open(&db_path).unwrap();
            db.create_collection(sample_config("docs")).unwrap();
            db.with_collection_mut("docs", |c| {
                c.upsert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())?;
                c.upsert("b".into(), vec![0.0, 1.0, 0.0], HashMap::new())?;
                Ok(())
            })
            .unwrap();
            db.with_collection_mut("docs", |c| {
                c.delete("a")?;
                Ok(())
            })
            .unwrap();
        }

        {
            let db = Database::open(&db_path).unwrap();
            let count = db.with_collection("docs", |c| Ok(c.count())).unwrap();
            assert_eq!(count, 1);
            let has_a = db.with_collection("docs", |c| Ok(c.contains("a"))).unwrap();
            assert!(!has_a);
            let has_b = db.with_collection("docs", |c| Ok(c.contains("b"))).unwrap();
            assert!(has_b);
        }
    }

    #[test]
    fn test_persistent_documents_and_bm25() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("testdb");

        {
            let db = Database::open(&db_path).unwrap();
            db.create_collection(sample_config("docs")).unwrap();
            db.with_collection_mut("docs", |c| {
                c.upsert_batch_with_docs(
                    vec!["ml".into(), "cook".into()],
                    vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
                    vec![HashMap::new(), HashMap::new()],
                    vec![
                        "machine learning for image recognition".into(),
                        "cooking recipes for pasta".into(),
                    ],
                )
            })
            .unwrap();
        }

        // Reopen: BM25 index should be rebuilt from stored documents
        {
            let db = Database::open(&db_path).unwrap();
            let results = db
                .with_collection("docs", |c| c.keyword_search("machine learning", 10))
                .unwrap();
            assert!(!results.is_empty());
            assert_eq!(results[0].id, "ml");
        }
    }

    #[test]
    fn test_persistent_multiple_collections() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("testdb");

        {
            let db = Database::open(&db_path).unwrap();
            db.create_collection(sample_config("docs")).unwrap();
            db.create_collection(
                CollectionConfig::new("images", 3).with_metric(DistanceMetricKind::Euclidean),
            )
            .unwrap();

            db.with_collection_mut("docs", |c| {
                c.upsert("d1".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            })
            .unwrap();
            db.with_collection_mut("images", |c| {
                c.upsert("i1".into(), vec![0.0, 1.0, 0.0], HashMap::new())
            })
            .unwrap();
        }

        {
            let db = Database::open(&db_path).unwrap();
            let mut names = db.list_collections().unwrap();
            names.sort();
            assert_eq!(names, vec!["docs", "images"]);

            let d = db.with_collection("docs", |c| Ok(c.count())).unwrap();
            assert_eq!(d, 1);
            let i = db.with_collection("images", |c| Ok(c.count())).unwrap();
            assert_eq!(i, 1);
        }
    }

    #[test]
    fn test_persistent_delete_collection() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("testdb");

        {
            let db = Database::open(&db_path).unwrap();
            db.create_collection(sample_config("docs")).unwrap();
            db.create_collection(sample_config("temp")).unwrap();
            db.with_collection_mut("temp", |c| {
                c.upsert("t1".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            })
            .unwrap();
            db.delete_collection("temp").unwrap();
        }

        {
            let db = Database::open(&db_path).unwrap();
            let names = db.list_collections().unwrap();
            assert_eq!(names, vec!["docs"]);
        }
    }

    #[test]
    fn test_recreated_collection_survives_reopen() {
        // The WAL keeps [create, delete, create] until the next open. Replaying
        // the stale delete used to remove the live collection's directory.
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("testdb");
        {
            let db = Database::open(&db_path).unwrap();
            db.create_collection(sample_config("docs")).unwrap();
            db.delete_collection("docs").unwrap();
            db.create_collection(sample_config("docs")).unwrap();
            db.with_collection_mut("docs", |c| {
                c.upsert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            })
            .unwrap();
        }
        let db = Database::open(&db_path).unwrap();
        let hits = db
            .with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 1))
            .unwrap();
        assert_eq!(hits[0].id, "a");
    }

    #[test]
    fn test_persistent_upsert_overwrites() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("testdb");

        {
            let db = Database::open(&db_path).unwrap();
            db.create_collection(sample_config("docs")).unwrap();
            db.with_collection_mut("docs", |c| {
                c.upsert(
                    "a".into(),
                    vec![1.0, 0.0, 0.0],
                    HashMap::from([("v".into(), serde_json::json!(1))]),
                )?;
                c.upsert(
                    "a".into(),
                    vec![0.0, 1.0, 0.0],
                    HashMap::from([("v".into(), serde_json::json!(2))]),
                )?;
                Ok(())
            })
            .unwrap();
        }

        {
            let db = Database::open(&db_path).unwrap();
            let count = db.with_collection("docs", |c| Ok(c.count())).unwrap();
            assert_eq!(count, 1);

            let results = db
                .with_collection("docs", |c| c.query(&[0.0, 1.0, 0.0], 1))
                .unwrap();
            assert_eq!(results[0].id, "a");
            assert_eq!(results[0].metadata["v"], 2);
        }
    }

    // ---- Documents-in-results tests ----

    #[test]
    fn test_query_returns_document_in_memory() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();
        db.with_collection_mut("docs", |c| {
            c.upsert_batch_with_docs(
                vec!["a".into(), "b".into()],
                vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
                vec![HashMap::new(), HashMap::new()],
                vec!["the quick brown fox".into(), "lazy dog".into()],
            )
        })
        .unwrap();

        let results = db
            .with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 1))
            .unwrap();
        assert_eq!(results[0].id, "a");
        assert_eq!(results[0].document.as_deref(), Some("the quick brown fox"));
    }

    #[test]
    fn test_query_document_none_when_absent() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();
        db.with_collection_mut("docs", |c| {
            c.upsert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new())
        })
        .unwrap();
        let results = db
            .with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 1))
            .unwrap();
        assert!(results[0].document.is_none());
    }

    #[test]
    fn test_hybrid_and_keyword_return_documents() {
        let db = make_db();
        db.create_collection(sample_config("docs")).unwrap();
        db.with_collection_mut("docs", |c| {
            c.upsert_batch_with_docs(
                vec!["ml".into(), "cook".into()],
                vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
                vec![HashMap::new(), HashMap::new()],
                vec!["machine learning basics".into(), "cooking pasta".into()],
            )
        })
        .unwrap();

        let kw = db
            .with_collection("docs", |c| c.keyword_search("machine learning", 5))
            .unwrap();
        assert_eq!(kw[0].id, "ml");
        assert_eq!(kw[0].document.as_deref(), Some("machine learning basics"));

        let hy = db
            .with_collection("docs", |c| {
                c.hybrid_query(&[1.0, 0.0, 0.0], "machine learning", 5, 0.5)
            })
            .unwrap();
        let ml = hy.iter().find(|r| r.id == "ml").unwrap();
        assert_eq!(ml.document.as_deref(), Some("machine learning basics"));
    }

    #[test]
    fn test_persistent_query_returns_document_after_restart() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("testdb");
        {
            let db = Database::open(&db_path).unwrap();
            db.create_collection(sample_config("docs")).unwrap();
            db.with_collection_mut("docs", |c| {
                c.upsert_batch_with_docs(
                    vec!["a".into()],
                    vec![vec![1.0, 0.0, 0.0]],
                    vec![HashMap::new()],
                    vec!["persisted document text".into()],
                )
            })
            .unwrap();
        }
        {
            let db = Database::open(&db_path).unwrap();
            let results = db
                .with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 1))
                .unwrap();
            assert_eq!(
                results[0].document.as_deref(),
                Some("persisted document text")
            );
        }
    }

    #[test]
    fn test_query_documents_match_the_store() {
        // The first document, an empty one, a reopen and deleting the last one
        // must each return exactly what SQLite holds.
        let tmp = tempfile::TempDir::new().unwrap();
        let db_path = tmp.path().join("testdb");
        let docs = |db: &Database| -> HashMap<String, Option<String>> {
            db.with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 10))
                .unwrap()
                .into_iter()
                .map(|r| (r.id, r.document))
                .collect()
        };
        {
            let db = Database::open(&db_path).unwrap();
            db.create_collection(sample_config("docs")).unwrap();
            db.with_collection_mut("docs", |c| {
                c.upsert("plain".into(), vec![1.0, 0.0, 0.0], HashMap::new())
            })
            .unwrap();
            assert_eq!(docs(&db)["plain"], None);
            db.with_collection_mut("docs", |c| {
                c.upsert_with_doc("a".into(), vec![0.9, 0.1, 0.0], HashMap::new(), "alpha")?;
                c.upsert_with_doc("e".into(), vec![0.8, 0.2, 0.0], HashMap::new(), "")
            })
            .unwrap();
            let d = docs(&db);
            assert_eq!(d["plain"], None);
            assert_eq!(d["a"].as_deref(), Some("alpha"));
            assert_eq!(d["e"].as_deref(), Some(""));
        }
        {
            let db = Database::open(&db_path).unwrap();
            let d = docs(&db);
            assert_eq!(d["a"].as_deref(), Some("alpha"));
            assert_eq!(d["e"].as_deref(), Some(""));
            db.with_collection_mut("docs", |c| {
                c.delete("a")?;
                c.delete("e")
            })
            .unwrap();
            assert!(docs(&db).values().all(Option::is_none));
        }
    }

    /// Whether a query for "x" asks SQLite. Writes a document through the
    /// handle's own connection, behind the keyword index's back: the hit
    /// carries it only when the query looked it up.
    fn asks_sqlite(c: &mut Collection) -> bool {
        let v = [1.0, 0.0, 0.0];
        let mut save = |doc| {
            let storage = c.storage.as_mut().unwrap();
            storage.save_entry("x", &v, &HashMap::new(), doc).unwrap();
            c.query(&v, 1).unwrap().remove(0)
        };
        let hit = save(Some("probe"));
        assert_eq!(hit.id, "x");
        save(None);
        hit.document.is_some()
    }

    #[test]
    fn test_collection_without_documents_skips_the_lookup() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        {
            let mut c = Collection::create_persistent(sample_config("c"), &path).unwrap();
            c.upsert("x".into(), vec![1.0, 0.0, 0.0], HashMap::new())
                .unwrap();
            assert!(!asks_sqlite(&mut c), "after create");
        }
        let mut c = Collection::open(&path).unwrap();
        assert!(!asks_sqlite(&mut c), "after reopen");

        // The first document brings the lookup back; deleting it ends it.
        c.upsert_with_doc("d".into(), vec![0.0, 1.0, 0.0], HashMap::new(), "")
            .unwrap();
        assert!(asks_sqlite(&mut c), "with a document");
        drop(c);
        let mut c = Collection::open(&path).unwrap();
        assert!(asks_sqlite(&mut c), "with a document, after reopen");
        c.delete("d").unwrap();
        assert!(!asks_sqlite(&mut c), "after the last document is gone");
    }

    #[test]
    fn test_document_from_another_handle_ends_the_skip() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        let v = vec![1.0, 0.0, 0.0];
        let mut first = Collection::create_persistent(sample_config("c"), &path).unwrap();
        first.upsert("x".into(), v.clone(), HashMap::new()).unwrap();
        let mut second = Collection::open(&path).unwrap();
        assert!(!asks_sqlite(&mut first));
        assert_eq!(first.query(&v, 1).unwrap()[0].document, None);

        second
            .upsert_with_doc("x".into(), v.clone(), HashMap::new(), "hello")
            .unwrap();
        let hits = [
            first.query(&v, 1).unwrap(),
            first
                .query_with_filter(&v, 1, &Filter::And(vec![]))
                .unwrap(),
            first.hybrid_query(&v, "hello", 1, 0.5).unwrap(),
        ];
        for hit in hits {
            assert_eq!(hit[0].document.as_deref(), Some("hello"));
        }
    }

    #[test]
    fn test_keyword_and_hybrid_hits_carry_their_metadata() {
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let db = make_db();
            db.create_collection(CollectionConfig::new("docs", 8).with_index(kind))
                .unwrap();
            let n = 600;
            db.with_collection_mut("docs", |c| {
                c.upsert_batch_with_docs(
                    (0..n).map(|i| format!("d{i}")).collect(),
                    (0..n)
                        .map(|i| {
                            (0..8)
                                .map(|j| ((i * 7 + j * 13) % 17) as f32 - 8.0)
                                .collect()
                        })
                        .collect(),
                    (0..n)
                        .map(|i| HashMap::from([("n".to_string(), serde_json::json!(i))]))
                        .collect(),
                    (0..n).map(|i| format!("note {i} topic{}", i % 9)).collect(),
                )
            })
            .unwrap();
            db.with_collection_mut("docs", |c| c.delete("d3")).unwrap();

            let check = |hits: &[SearchResult]| {
                assert!(!hits.is_empty());
                for h in hits {
                    assert_ne!(h.id, "d3", "{kind:?}: deleted id came back");
                    let n: usize = h.id[1..].parse().unwrap();
                    assert_eq!(
                        h.metadata.get("n"),
                        Some(&serde_json::json!(n)),
                        "{kind:?}: {}",
                        h.id
                    );
                }
            };
            check(
                &db.with_collection("docs", |c| c.keyword_search("topic3", 60))
                    .unwrap(),
            );
            let q: Vec<f32> = (0..8).map(|j| j as f32).collect();
            check(
                &db.with_collection("docs", |c| c.hybrid_query(&q, "topic3", 60, 0.5))
                    .unwrap(),
            );
        }
    }

    // index.vxs: open loads, repairs or rebuilds the HNSW graph.

    const SNAP_DIM: usize = 16;

    /// Open files and mappings under `dir` this process holds.
    #[cfg(target_os = "linux")]
    fn held_under(dir: &Path) -> usize {
        let dir = std::fs::canonicalize(dir).unwrap();
        let fds = std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(|e| std::fs::read_link(e.ok()?.path()).ok())
            .filter(|p| p.starts_with(&dir))
            .count();
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        fds + maps
            .lines()
            .filter(|l| l.contains(dir.to_str().unwrap()))
            .count()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_close_releases_files_and_mappings() {
        let tmp = tempfile::TempDir::new().unwrap();
        let db = Database::open(tmp.path()).unwrap();
        db.create_collection(snap_config()).unwrap();
        let ids = (0..50).map(|i| format!("v{i}")).collect();
        let meta = (0..50).map(|_| HashMap::new()).collect();
        db.with_collection_mut("c", |c| c.upsert_batch(ids, snap_vecs(1, 50), meta))
            .unwrap();
        assert!(held_under(tmp.path()) > 0);
        db.close();
        assert_eq!(held_under(tmp.path()), 0);
    }

    fn snap_vecs(seed: u64, n: usize) -> Vec<Vec<f32>> {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..n)
            .map(|_| (0..SNAP_DIM).map(|_| rng.gen_range(-1.0f32..1.0)).collect())
            .collect()
    }

    fn snap_config() -> CollectionConfig {
        CollectionConfig::new("c", SNAP_DIM)
            .with_metric(DistanceMetricKind::Euclidean)
            .with_index(IndexKind::Hnsw)
    }

    /// A persistent HNSW collection at `dir/c` holding v0..v{n} with metadata {"i": i}.
    fn snap_store(dir: &Path, n: usize) -> Collection {
        let mut c = Collection::create_persistent(snap_config(), &dir.join("c")).unwrap();
        if n > 0 {
            let ids = (0..n).map(|i| format!("v{i}")).collect();
            let meta = (0..n)
                .map(|i| HashMap::from([("i".to_string(), serde_json::json!(i))]))
                .collect();
            c.upsert_batch(ids, snap_vecs(1, n), meta).unwrap();
        }
        c
    }

    /// Top-10 ids and score bits for 100 fixed queries.
    fn snap_top10(c: &Collection) -> Vec<Vec<(String, u32)>> {
        snap_vecs(99, 100)
            .iter()
            .map(|q| {
                c.query(q, 10)
                    .unwrap()
                    .into_iter()
                    .map(|r| (r.id, r.score.to_bits()))
                    .collect()
            })
            .collect()
    }

    /// recall@10 of `c` against exact search over `live`, 100 fixed queries.
    fn snap_recall(c: &Collection, live: &HashMap<String, Vec<f32>>) -> f64 {
        let mut flat = FlatIndex::new(SNAP_DIM, crate::distance::Metric::Euclidean);
        for (id, v) in live {
            flat.insert(id.clone(), v.clone(), HashMap::new()).unwrap();
        }
        let hit: usize = snap_vecs(99, 100)
            .iter()
            .map(|q| {
                let truth: std::collections::HashSet<String> = flat
                    .search(q, 10)
                    .unwrap()
                    .into_iter()
                    .map(|r| r.id)
                    .collect();
                c.query(q, 10)
                    .unwrap()
                    .iter()
                    .filter(|r| truth.contains(&r.id))
                    .count()
            })
            .sum();
        hit as f64 / 1000.0
    }

    fn copy_dir(from: &Path, to: &Path) {
        fs::create_dir_all(to).unwrap();
        for e in fs::read_dir(from).unwrap() {
            let e = e.unwrap();
            fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    }

    /// Byte offset of a section in an index.vxs file (header 128 B, then 24 B
    /// table entries: kind u32, flags u32, offset u64, length u64).
    fn snap_section_at(file: &[u8], kind: u32) -> usize {
        let le32 = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
        let count = le32(&file[96..100]) as usize;
        let e = (0..count)
            .map(|i| &file[128 + 24 * i..152 + 24 * i])
            .find(|e| le32(&e[..4]) == kind)
            .unwrap();
        u64::from_le_bytes(e[8..16].try_into().unwrap()) as usize
    }

    #[test]
    fn test_reopen_identical_after_save() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut c = snap_store(tmp.path(), 2000);
        assert!(c.needs_snapshot());
        assert!(c.save_snapshot());
        assert!(!c.needs_snapshot());
        let before = snap_top10(&c);
        drop(c);

        let c = Collection::open(&tmp.path().join("c")).unwrap();
        assert!(c.loaded_from_snapshot);
        assert_eq!(c.count(), 2000);
        assert_eq!(snap_top10(&c), before);
        let hit = &c.query(&snap_vecs(1, 1)[0], 1).unwrap()[0];
        assert_eq!(
            (hit.id.as_str(), &hit.metadata["i"]),
            ("v0", &serde_json::json!(0))
        );
    }

    #[test]
    fn test_reopen_matches_rows_to_nodes_in_any_order() {
        // Deletes, replaces and reused nodes take SQLite's row order away from
        // the graph's. Each id still gets its own metadata and document.
        let tmp = tempfile::TempDir::new().unwrap();
        let config = CollectionConfig::new("c", SNAP_DIM).with_index(IndexKind::Hnsw);
        let mut c = Collection::create_persistent(config, &tmp.path().join("c")).unwrap();
        let vecs = snap_vecs(5, 900);
        let mut want = HashMap::new();
        let mut put = |c: &mut Collection, id: String, at: usize| {
            // Every third row has no metadata, every fourth no document.
            let meta = match at % 3 {
                0 => HashMap::new(),
                _ => HashMap::from([("at".to_string(), serde_json::json!(at))]),
            };
            let doc = (!at.is_multiple_of(4)).then(|| format!("doc {at}"));
            let v = vecs[at].clone();
            match &doc {
                Some(d) => c.upsert_with_doc(id.clone(), v, meta.clone(), d),
                None => c.upsert(id.clone(), v, meta.clone()),
            }
            .unwrap();
            want.insert(id, (at, meta, doc));
        };
        for i in 0..600 {
            put(&mut c, format!("v{i}"), i);
        }
        for i in (0..600).step_by(29) {
            put(&mut c, format!("v{i}"), 600 + i / 29);
        }
        for i in (1..600).step_by(11) {
            c.delete(&format!("v{i}")).unwrap();
        }
        for i in 0..40 {
            put(&mut c, format!("n{i}"), 800 + i);
        }
        want.retain(|id, _| c.contains(id));
        assert!(c.save_snapshot());
        let before = snap_top10(&c);
        drop(c);

        let c = Collection::open(&tmp.path().join("c")).unwrap();
        assert!(c.loaded_from_snapshot);
        assert_eq!(snap_top10(&c), before);
        assert_eq!(c.count(), want.len());
        for (id, (at, meta, doc)) in want {
            let hit = &c.query_ef(&vecs[at], 1, Some(400)).unwrap()[0];
            assert_eq!((&hit.id, &hit.metadata, &hit.document), (&id, &meta, &doc));
        }
    }

    #[test]
    fn test_replayable_repair_matches_live() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (dir, copy) = (tmp.path().join("c"), tmp.path().join("copy"));
        assert!(snap_store(tmp.path(), 2000).save_snapshot());
        copy_dir(&dir, &copy);
        let writes = |c: &mut Collection| {
            let new = snap_vecs(2, 100);
            for (i, v) in new[..50].iter().enumerate() {
                c.upsert(format!("n{i}"), v.clone(), HashMap::new())
                    .unwrap();
            }
            for (i, v) in new[50..].iter().enumerate() {
                c.upsert(format!("v{}", i * 7), v.clone(), HashMap::new())
                    .unwrap();
            }
        };
        let mut other = Collection::open(&dir).unwrap();
        writes(&mut other);
        drop(other);

        let mut live = Collection::open(&copy).unwrap();
        assert!(live.loaded_from_snapshot);
        writes(&mut live);
        let repaired = Collection::open(&dir).unwrap();
        assert!(repaired.loaded_from_snapshot);
        assert_eq!(snap_top10(&repaired), snap_top10(&live));
    }

    #[test]
    fn test_non_replayable_repair_is_deterministic() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("c");
        assert!(snap_store(tmp.path(), 2000).save_snapshot());
        let mut live: HashMap<String, Vec<f32>> = (0..2000)
            .map(|i| format!("v{i}"))
            .zip(snap_vecs(1, 2000))
            .collect();
        let new = snap_vecs(3, 12);
        let mut other = Collection::open(&dir).unwrap();
        for i in 0..50 {
            let id = format!("v{}", i * 3);
            assert!(other.delete(&id).unwrap());
            live.remove(&id);
        }
        for (i, v) in new[..10].iter().enumerate() {
            let id = format!("v{}", i * 3);
            other.upsert(id.clone(), v.clone(), HashMap::new()).unwrap();
            live.insert(id, v.clone());
        }
        for v in &new[10..] {
            other
                .upsert("v1".into(), v.clone(), HashMap::new())
                .unwrap();
            live.insert("v1".into(), v.clone());
        }
        assert!(other.needs_snapshot());
        let live_recall = snap_recall(&other, &live);
        drop(other);

        let (a, b) = (tmp.path().join("a"), tmp.path().join("b"));
        copy_dir(&dir, &a);
        copy_dir(&dir, &b);
        let (ra, rb) = (Collection::open(&a).unwrap(), Collection::open(&b).unwrap());
        assert!(ra.loaded_from_snapshot && rb.loaded_from_snapshot);
        assert_eq!(snap_top10(&ra), snap_top10(&rb));
        let r = snap_recall(&ra, &live);
        assert!(
            (r - live_recall).abs() <= 0.01,
            "repaired recall {r} vs live {live_recall}"
        );
    }

    #[test]
    fn test_bad_snapshot_rebuilds() {
        let tmp = tempfile::TempDir::new().unwrap();
        let saved = tmp.path().join("c");
        assert!(snap_store(tmp.path(), 2000).save_snapshot());
        let never = tmp.path().join("never");
        copy_dir(&saved, &never);
        fs::remove_file(never.join("index.vxs")).unwrap();
        let want = {
            let c = Collection::open(&never).unwrap();
            assert!(!c.loaded_from_snapshot);
            snap_top10(&c)
        };

        let patch = |d: &Path, at: &dyn Fn(&[u8]) -> usize, v: u32| {
            let f = d.join("index.vxs");
            let mut b = fs::read(&f).unwrap();
            let at = at(&b);
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
            fs::write(&f, b).unwrap();
        };
        let damage: [(&str, &dyn Fn(&Path)); 4] = [
            ("truncated", &|d: &Path| {
                let f = d.join("index.vxs");
                let b = fs::read(&f).unwrap();
                fs::write(&f, &b[..b.len() - 1]).unwrap();
            }),
            ("uid", &|d: &Path| {
                let f = d.join("config.json");
                let mut cfg: CollectionConfig =
                    serde_json::from_slice(&fs::read(&f).unwrap()).unwrap();
                cfg.uid = "0".repeat(32);
                fs::write(&f, serde_json::to_vec(&cfg).unwrap()).unwrap();
            }),
            ("dimension", &|d: &Path| patch(d, &|_: &[u8]| 16, 8)),
            ("neighbor", &|d: &Path| {
                patch(d, &|b: &[u8]| snap_section_at(b, 7) + 4, 2000)
            }),
        ];
        for (what, damage) in damage {
            let d = tmp.path().join(what);
            copy_dir(&saved, &d);
            damage(&d);
            let c = Collection::open(&d).unwrap();
            assert!(!c.loaded_from_snapshot, "{what}");
            assert_eq!(snap_top10(&c), want, "{what}");
        }
    }

    #[test]
    fn test_recreated_collection_ignores_old_graph() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().join("c");
        let mut a = snap_store(tmp.path(), 200);
        fs::remove_dir_all(&dir).unwrap();
        let b_vecs = snap_vecs(7, 200);
        let mut b = Collection::create_persistent(snap_config(), &dir).unwrap();
        b.upsert_batch(
            (0..200).map(|i| format!("v{i}")).collect(),
            b_vecs.clone(),
            vec![HashMap::new(); 200],
        )
        .unwrap();
        drop(b);

        assert!(
            !a.save_snapshot(),
            "A's graph belongs to the deleted collection"
        );
        let c = Collection::open(&dir).unwrap();
        assert!(!c.loaded_from_snapshot);
        let hit = &c.query(&b_vecs[5], 1).unwrap()[0];
        assert_eq!((hit.id.as_str(), hit.score), ("v5", 0.0));
    }

    #[test]
    fn test_old_config_gains_uid() {
        let tmp = tempfile::TempDir::new().unwrap();
        drop(snap_store(tmp.path(), 10));
        let f = tmp.path().join("c/config.json");
        let mut v: serde_json::Value = serde_json::from_slice(&fs::read(&f).unwrap()).unwrap();
        v.as_object_mut().unwrap().remove("uid");
        fs::write(&f, v.to_string()).unwrap();

        let c = Collection::open(&tmp.path().join("c")).unwrap();
        let on_disk: CollectionConfig = serde_json::from_slice(&fs::read(&f).unwrap()).unwrap();
        assert_eq!(on_disk.uid.len(), 32);
        assert!(on_disk.uid.chars().all(|ch| ch.is_ascii_hexdigit()));
        assert_eq!(c.config.uid, on_disk.uid);

        // 0.6.5's CollectionConfig, which has no uid, still reads the file.
        #[derive(serde::Deserialize)]
        #[allow(dead_code)]
        struct Config065 {
            name: String,
            dimension: usize,
            metric: DistanceMetricKind,
            index_kind: IndexKind,
        }
        serde_json::from_slice::<Config065>(&fs::read(&f).unwrap()).unwrap();
    }

    #[test]
    fn test_heavy_deletes_rebuild() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut c = snap_store(tmp.path(), 2000);
        for i in 0..500 {
            c.delete(&format!("v{}", i * 4)).unwrap();
        }
        assert!(500.0 / 2000.0 >= MAX_DELETED_SHARE);
        assert!(c.save_snapshot());
        drop(c);
        let never = tmp.path().join("never");
        copy_dir(&tmp.path().join("c"), &never);
        fs::remove_file(never.join("index.vxs")).unwrap();

        let c = Collection::open(&tmp.path().join("c")).unwrap();
        assert!(!c.loaded_from_snapshot);
        assert_eq!(
            snap_top10(&c),
            snap_top10(&Collection::open(&never).unwrap())
        );
    }

    #[test]
    fn test_snapshot_edge_sizes() {
        let tmp = tempfile::TempDir::new().unwrap();
        let q = snap_vecs(1, 1)[0].clone();
        for (what, n, deleted, want) in [
            ("empty", 0, 0, vec![]),
            ("one", 1, 0, vec!["v0"]),
            ("gone", 3, 3, vec![]),
        ] {
            let base = tmp.path().join(what);
            let mut c = snap_store(&base, n);
            for i in 0..deleted {
                c.delete(&format!("v{i}")).unwrap();
            }
            assert!(c.save_snapshot(), "{what}");
            drop(c);
            let c = Collection::open(&base.join("c")).unwrap();
            let got: Vec<String> = c.query(&q, 5).unwrap().into_iter().map(|r| r.id).collect();
            assert_eq!(got, want, "{what}");
        }
    }
}
