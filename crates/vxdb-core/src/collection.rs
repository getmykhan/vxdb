use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;

use parking_lot::RwLock;

use crate::distance::metric_for_kind;
use crate::error::{VexError, VexResult};
use crate::filter::Filter;
use crate::hybrid::{self, Bm25Index, TextSync};
use crate::index::flat::FlatIndex;
use crate::index::hnsw::{HnswConfig, HnswIndex, Source};
use crate::index::{FetchMeta, VectorIndex};
use crate::storage::codes::{CodesFile, CODES};
use crate::storage::mmap::open_lock;
use crate::storage::persistent::{Change, PersistentStorage};
use crate::storage::snapshot::{self, Header, SectionKind, Snapshot};
use crate::storage::wal::{WalEntry, WriteAheadLog};
use crate::types::{
    CollectionConfig, DistanceMetricKind, IndexKind, Metadata, SearchResult, VectorData,
};

// Snapshot rules, measured on 0.6.5 in Docker, 2026-12-06 (fast-reopen.md):
/// Unsaved changes close may leave for the next open to replay: about 1 ms
/// of inserts at 100k (644 us each).
const CLOSE_BUDGET_ROWS: usize = 2;
/// Rows repaired at open past which open writes a fresh snapshot: a write at
/// 100k costs about as much as 13 inserts.
const OPEN_WRITE_ROWS: usize = 13;
/// Deleted share at which open rebuilds: recall@10 of the worn graph fell
/// below a fresh build's at 20% deleted.
const MAX_DELETED_SHARE: f64 = 0.2;
/// Moved share (and changed share at open) at which open rebuilds: recall
/// fell below a fresh build's at 10% moved.
const MAX_MOVED_SHARE: f64 = 0.1;
// Measured on the fast-reopen patch 2 A/B, M4 Mac mini, Docker, 2026-12-09:
// re-tokenizing costs up to 1.44 us per document, writing text.vxs at 100k
// documents 24 to 41 ms.
/// Unsaved document changes close may leave for the next keyword-index load
/// to re-tokenize: about 1 ms.
const CLOSE_BUDGET_DOCS: usize = 700;
// Fast reopen patch 3 (starting values; the patch 3 A/B sets them):
/// Metadata rows queries may fetch one batch at a time, as a share of the
/// index, before the next query loads the rest in one scan.
const META_FULL_LOAD_SHARE: f64 = 0.1;
/// 1-byte copies open may encode in memory before it brings `codes.vxc` up
/// to date.
const CODES_WRITE_ROWS: usize = 1000;

/// A loaded keyword index and the log position it was read at.
struct Text {
    index: Bm25Index,
    /// Log head read with the rows or changes it came from; `None` without
    /// a log.
    seq: Option<u64>,
    /// `storage.writes()` at that read.
    writes: u64,
    /// Documents re-tokenized or dropped while loading.
    repaired: usize,
}

impl Text {
    fn empty(seq: Option<u64>, writes: u64) -> Self {
        Self {
            index: Bm25Index::new(),
            seq,
            writes,
            repaired: 0,
        }
    }
}

/// What open built the index from.
struct Opened {
    index: Box<dyn VectorIndex>,
    /// Log head read with the rows or changes.
    head: Option<u64>,
    rows_read: usize,
    /// Changes the next open would replay again.
    unsaved: usize,
    from_snapshot: bool,
    /// Write the graph now: rebuilt, or repaired or encoded past its budget.
    write: bool,
    /// Open saw that no row has a document.
    no_documents: bool,
}

pub struct Collection {
    pub config: CollectionConfig,
    index: Box<dyn VectorIndex>,
    /// The keyword index. A persistent collection loads it on first keyword
    /// or hybrid use; writes skip it until then, since the change log keeps
    /// them.
    text: OnceLock<Text>,
    storage: Option<PersistentStorage>,
    /// Original document text, kept in memory ONLY in ephemeral mode (storage = None).
    /// In persistent mode, documents are fetched lazily from SQLite for the top-k.
    mem_documents: HashMap<String, String>,
    /// Changes since the graph snapshot that the next open replays.
    unsaved_inserts: usize,
    /// False once a delete, or an upsert of an id the index holds, leaves an
    /// unsaved history a repair at open can't replay exactly. Only a store
    /// without a change log gets there.
    replayable: bool,
    /// Open loaded the index from `index.vxs` instead of rebuilding it.
    loaded_from_snapshot: bool,
    /// Documents written since the keyword index loaded.
    unsaved_docs: usize,
    /// Log head read with the rows or changes open built the index from;
    /// `None` without a log.
    seq_at_open: Option<u64>,
    /// `storage.writes()` at that read.
    writes_at_open: u64,
    /// Stamps of `index.vxs` and `text.vxs` as this handle read or wrote them.
    graph_seq: Option<u64>,
    text_seq: Option<u64>,
    /// SQLite rows open read: the changed ones, or all of them.
    rows_read: usize,
    /// Metadata rows queries fetched since the last full load.
    meta_fetched: AtomicUsize,
    /// Fetched rows past which a query loads all metadata in one scan.
    meta_budget: usize,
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

/// Whether a snapshot this header heads belongs to `config`'s collection.
fn fits(config: &CollectionConfig, h: &Header) -> bool {
    (h.index_kind, h.metric) == kind_codes(config)
        && Some(h.store_uid) == uid_bytes(&config.uid)
        && h.dimension as usize == config.dimension
}

/// The log `seq` a snapshot covers, if its header records one.
fn stamp(h: &Header) -> Option<u64> {
    (h.stamp[1] == 1).then_some(h.stamp[0])
}

fn parse_metadata(json: &str) -> VexResult<Metadata> {
    Ok(match json {
        "{}" => Metadata::new(),
        json => serde_json::from_str(json)?,
    })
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
    fn with_index(
        config: CollectionConfig,
        index: Box<dyn VectorIndex>,
        storage: Option<PersistentStorage>,
    ) -> Self {
        Self {
            config,
            index,
            text: OnceLock::new(),
            storage,
            mem_documents: HashMap::new(),
            unsaved_inserts: 0,
            replayable: true,
            loaded_from_snapshot: false,
            unsaved_docs: 0,
            seq_at_open: None,
            writes_at_open: 0,
            graph_seq: None,
            text_seq: None,
            rows_read: 0,
            meta_fetched: AtomicUsize::new(0),
            meta_budget: 0,
        }
    }

    pub fn new(config: CollectionConfig) -> Self {
        let index = Self::make_index(&config);
        let c = Self::with_index(config, index, None);
        let _ = c.text.set(Text::empty(None, 0));
        c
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

        let head = storage.log_head()?;
        let index = Self::make_index(&config);
        let mut c = Self::with_index(config, index, Some(storage));
        c.seq_at_open = head;
        let _ = c.text.set(Text::empty(head, 0));
        Ok(c)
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
        let _ = fs::remove_file(path.join(CODES));
        write_config(config, path)?;
        Ok(storage)
    }

    /// Open an existing persistent collection from disk. The index loads from
    /// `index.vxs` and replays the changes the store's log holds since it was
    /// saved; without a usable snapshot or log, open reads every row as patch
    /// 2 did. Vectors and saved 1-byte copies stay in the files, mapped;
    /// metadata loads on first use; the keyword index on the first keyword
    /// or hybrid query.
    pub fn open(path: &Path) -> VexResult<Self> {
        Self::open_with(path, snapshot::MAP_FILES)
    }

    /// `open`, mapping the files or (Windows, big-endian, and tests) copying
    /// them into memory.
    pub(crate) fn open_with(path: &Path, map: bool) -> VexResult<Self> {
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

        // A snapshot another collection or config wrote serves nothing.
        let mut graph =
            Snapshot::read_with(path, snapshot::GRAPH, map).filter(|s| fits(&config, &s.header));
        let text_header = Snapshot::header_only(path, snapshot::TEXT).filter(|h| fits(&config, h));
        let mut graph_seq = graph.as_ref().and_then(|s| stamp(&s.header));
        let mut text_seq = text_header.as_ref().and_then(stamp);
        // A stamp past the head (read after the stamps, so a peer's newer
        // save can't fake one) covers commits the store no longer has: a
        // backup came back, or a crash lost them. The next writes reuse those
        // seqs, so neither file may stay on disk claiming them.
        let head = storage.log_head()?;
        let stale = |s: Option<u64>| matches!((s, head), (Some(s), Some(h)) if s > h);
        let graph_stale = stale(graph_seq);
        if graph_stale {
            let _ = std::fs::remove_file(path.join(snapshot::GRAPH));
            graph_seq = None;
        }
        let text_header = match stale(text_seq) {
            true => {
                let _ = std::fs::remove_file(path.join(snapshot::TEXT));
                text_seq = None;
                None
            }
            false => text_header,
        };
        // A keyword index saved without documents stays empty unless a change
        // since added one: open checks those changes too.
        let doc_less = text_seq.filter(|_| text_header.is_some_and(|h| h.node_count == 0));
        let changes = match (&graph, graph_seq) {
            (Some(snap), Some(g)) => {
                let limit = MAX_MOVED_SHARE * snap.header.node_count as f64;
                storage.changes_since(doc_less.map_or(g, |t| t.min(g)), limit as usize)?
            }
            _ => None,
        };
        let mut opened = None;
        if let (Some(g), Some((head, changes))) = (graph_seq, changes) {
            let snap = graph.take().expect("a stamp comes from a snapshot");
            opened = Self::load_logged(&config, &storage, snap, map, (g, doc_less), head, changes)?;
        }
        let mut opened = match opened {
            Some(o) => o,
            None => Self::load_full(&config, &storage, graph, map)?,
        };
        opened.write |= graph_stale;

        let nodes = opened.index.len();
        let mut c = Self::with_index(config, opened.index, Some(storage));
        c.unsaved_inserts = opened.unsaved;
        c.loaded_from_snapshot = opened.from_snapshot;
        c.seq_at_open = opened.head;
        c.graph_seq = graph_seq;
        c.text_seq = text_seq;
        c.rows_read = opened.rows_read;
        c.meta_budget = (META_FULL_LOAD_SHARE * nodes as f64) as usize;
        if opened.no_documents {
            let _ = c.text.set(Text::empty(opened.head, 0));
        }
        c.save(opened.write, false);
        Ok(c)
    }

    /// The index `snap` holds, its vectors (and copies) mapped or read in,
    /// and the copies it encoded in memory. `None` if the snapshot is damaged.
    fn load_index(
        config: &CollectionConfig,
        storage: &PersistentStorage,
        snap: Snapshot,
        map: bool,
    ) -> VexResult<Option<(Box<dyn VectorIndex>, usize)>> {
        let (dim, metric) = (config.dimension, metric_for_kind(config.metric));
        if config.index_kind == IndexKind::Flat {
            let flat = match map {
                true => {
                    let vectors = storage.vectors().map_private()?;
                    let src = Source::Map {
                        vectors,
                        codes: None,
                    };
                    FlatIndex::from_snapshot(dim, metric, snap, src)
                }
                false => storage.with_vector_reader(|read| {
                    FlatIndex::from_snapshot(dim, metric, snap, Source::Read(read))
                })?,
            };
            return Ok(flat.map(|f| (Box::new(f) as Box<dyn VectorIndex>, 0)));
        }
        let hnsw = Self::load_hnsw(config, storage, snap, map)?;
        Ok(hnsw.map(|(h, encoded)| (Box::new(h) as Box<dyn VectorIndex>, encoded)))
    }

    /// `load_index` for an HNSW collection.
    fn load_hnsw(
        config: &CollectionConfig,
        storage: &PersistentStorage,
        snap: Snapshot,
        map: bool,
    ) -> VexResult<Option<(HnswIndex, usize)>> {
        let (dim, metric) = (config.dimension, metric_for_kind(config.metric));
        let nodes = snap.header.node_count as usize;
        let hc = HnswConfig::default();
        let copies = hc.copies_for(dim, metric);
        let scales = snap.section(SectionKind::Scales as u32).is_some();
        if !map {
            // The copy path never reads codes.vxc, so it never writes it.
            let hnsw = storage.with_vector_reader(|read| {
                HnswIndex::from_snapshot(dim, metric, hc, snap, Source::Read(read))
            })?;
            return Ok(hnsw.map(|h| (h, 0)));
        }
        let codes = match copies {
            true => uid_bytes(&config.uid)
                .and_then(|uid| CodesFile::open_or_create(storage.path(), dim, uid).ok()),
            false => None,
        };
        let codes = codes.and_then(|c| {
            let rows = c.count().ok()?;
            Some((c.map_private().ok()?, rows))
        });
        let encoded = match (copies, scales, &codes) {
            (false, _, _) => 0,
            (true, true, Some((_, rows))) => storage.vectors().count().saturating_sub(*rows),
            _ => nodes,
        };
        let vectors = storage.vectors().map_private()?;
        let src = Source::Map { vectors, codes };
        let hnsw = HnswIndex::from_snapshot(dim, metric, hc, snap, src);
        Ok(hnsw.map(|h| (h, encoded)))
    }

    fn worn(index: &dyn VectorIndex) -> bool {
        let (deleted, moved) = index.wear();
        deleted >= MAX_DELETED_SHARE || moved >= MAX_MOVED_SHARE
    }

    /// The index from `snap` (stamped `g`), brought up to the log: each id
    /// `changes` names since `g` gets its row now, in commit order. `changes`
    /// may start earlier, at a document-less keyword index's stamp `t`, to
    /// tell whether a document arrived since. `None` when the snapshot is
    /// damaged or the result worn.
    fn load_logged(
        config: &CollectionConfig,
        storage: &PersistentStorage,
        snap: Snapshot,
        map: bool,
        (g, doc_less): (u64, Option<u64>),
        head: u64,
        mut changes: Vec<Change>,
    ) -> VexResult<Option<Opened>> {
        let rows_read = changes.len();
        let no_documents = doc_less.is_some_and(|t| {
            !changes
                .iter()
                .any(|(_, seq, row)| *seq > t && row.as_ref().is_some_and(|r| r.2.is_some()))
        });
        let Some((mut index, encoded)) = Self::load_index(config, storage, snap, map)? else {
            return Ok(None);
        };
        if Self::worn(index.as_ref()) {
            return Ok(None);
        }
        changes.retain(|c| c.1 > g);
        changes.sort_unstable_by_key(|c| c.1);
        let mut unsaved = 0;
        // A mapping made after the log read covers every slot it named.
        storage.with_vector_reader(|read| {
            for (id, _, row) in changes {
                match row {
                    None => {
                        index.delete(&id)?;
                    }
                    Some((slot, _, _)) if index.slot_of(&id) == Some(slot) => continue,
                    Some((slot, json, _)) => {
                        let mut vector = Vec::with_capacity(config.dimension);
                        read(slot, &mut vector).ok_or_else(|| {
                            VexError::Internal(format!("row {id}: no vector at slot {slot}"))
                        })?;
                        index.insert_slot(id, vector, parse_metadata(&json)?, slot)?;
                    }
                }
                unsaved += 1;
            }
            Ok::<_, VexError>(())
        })??;
        if Self::worn(index.as_ref()) {
            return Ok(None);
        }
        Ok(Some(Opened {
            index,
            head: Some(head),
            rows_read,
            unsaved,
            from_snapshot: true,
            write: unsaved > OPEN_WRITE_ROWS || encoded > CODES_WRITE_ROWS,
            no_documents,
        }))
    }

    /// Patch 2's open: an HNSW graph from `snap` repaired against every row,
    /// else a rebuild from the rows. Sets every node's metadata.
    fn load_full(
        config: &CollectionConfig,
        storage: &PersistentStorage,
        snap: Option<Snapshot>,
        map: bool,
    ) -> VexResult<Opened> {
        if let Some(snap) = snap.filter(|_| config.index_kind == IndexKind::Hnsw) {
            if let Some(opened) = Self::load_snapshot(config, storage, snap, map)? {
                return Ok(opened);
            }
        }
        let mut rows_read = 0;
        let mut index = Self::make_index(config);
        let mut no_documents = true;
        // One vector in memory at a time: the flat index copies each into its
        // own buffer, so collecting them all first would double peak memory.
        let head = storage.for_each_entry(|(id, slot, vector, metadata, document)| {
            rows_read += 1;
            no_documents &= document.is_none();
            index.insert_slot(id, vector, metadata, slot)
        })?;
        Ok(Opened {
            index,
            head,
            rows_read,
            unsaved: 0,
            from_snapshot: false,
            write: true,
            no_documents,
        })
    }

    /// The HNSW graph from `snap`, repaired to match every row (tombstones
    /// included). `None` when the graph is damaged, or worn enough that a
    /// rebuild serves recall better.
    fn load_snapshot(
        config: &CollectionConfig,
        storage: &PersistentStorage,
        snap: Snapshot,
        map: bool,
    ) -> VexResult<Option<Opened>> {
        let nodes = snap.header.node_count as usize;
        let Some((mut index, encoded)) = Self::load_hnsw(config, storage, snap, map)? else {
            return Ok(None);
        };
        if Self::worn(&index) {
            return Ok(None);
        }
        // A row matches its node when the id is live there at the same
        // slot: same vector, same document version. Others get repaired.
        let mut seen = vec![false; nodes];
        let mut repairs = Vec::new();
        let mut rows = 0usize;
        let mut no_documents = true;
        let mut next = 0;
        let head = storage.for_each_row(|id, slot, meta_json, document| {
            rows += 1;
            no_documents &= document.is_none();
            let metadata = parse_metadata(meta_json)?;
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
        if Self::worn(&index) {
            return Ok(None);
        }
        Ok(Some(Opened {
            index: Box::new(index),
            head,
            rows_read: rows,
            unsaved: inserts,
            from_snapshot: true,
            write: repaired > OPEN_WRITE_ROWS || encoded > CODES_WRITE_ROWS,
            no_documents,
        }))
    }

    /// Open loaded the index from `index.vxs` instead of rebuilding it.
    pub fn loaded_from_snapshot(&self) -> bool {
        self.loaded_from_snapshot
    }

    /// SQLite rows open read: none after a clean close.
    pub fn rows_read_at_open(&self) -> usize {
        self.rows_read
    }

    /// Whether the keyword index has loaded.
    pub fn text_loaded(&self) -> bool {
        self.text.get().is_some()
    }

    /// Documents the keyword index re-tokenized or dropped when it loaded.
    pub fn text_repaired(&self) -> usize {
        self.text.get().map_or(0, |t| t.repaired)
    }

    /// The keyword index, loaded on first use.
    fn text(&self) -> VexResult<&Bm25Index> {
        if self.text.get().is_none() {
            let loaded = self.load_text()?;
            let _ = self.text.set(loaded);
        }
        Ok(&self.text.get().expect("set above").index)
    }

    /// `text.vxs` brought up to the log's changes since its stamp, or, without
    /// a usable stamp or log, patch 2's scan: keep text saved from the same
    /// row, re-tokenize the rest.
    fn load_text(&self) -> VexResult<Text> {
        let storage = self
            .storage
            .as_ref()
            .expect("only a persistent collection defers its keyword index");
        let snap = Snapshot::read(storage.path(), snapshot::TEXT)
            .filter(|s| fits(&self.config, &s.header));
        let seq = snap.as_ref().and_then(|s| stamp(&s.header));
        let mut saved = snap.and_then(|s| match (seq, s.header.node_count) {
            (Some(_), 0) => Some(Bm25Index::new()),
            _ => Bm25Index::from_snapshot(&s),
        });
        if let (Some(t), Some(index)) = (seq, &saved) {
            let limit = index.len().max(CLOSE_BUDGET_DOCS);
            if let Some((head, changes)) = storage.changes_since(t, limit)? {
                let mut index = saved.take().expect("checked above");
                let mut repaired = 0;
                for (id, _, row) in changes {
                    let row = row.as_ref().map(|(slot, _, doc)| (*slot, doc.as_deref()));
                    repaired += usize::from(index.apply(&id, row));
                }
                return Ok(Text {
                    index,
                    seq: Some(head),
                    writes: storage.writes(),
                    repaired,
                });
            }
        }
        let mut sync = TextSync::new(saved);
        let head = storage.for_each_row(|id, slot, _, document| {
            sync.row(id, slot, document);
            Ok(())
        })?;
        let (index, retokenized, dropped) = sync.finish();
        Ok(Text {
            index,
            seq: head,
            writes: storage.writes(),
            repaired: retokenized + dropped,
        })
    }

    /// Which snapshots close should write: the graph when its unsaved changes
    /// would cost the next open more than `CLOSE_BUDGET_ROWS` or can't be
    /// replayed (an id changed twice), the keyword index past `CLOSE_BUDGET_DOCS` documents; each
    /// once, too, if the log can't vouch for the copy on disk.
    fn unsaved(&self) -> (bool, bool) {
        let Some(storage) = &self.storage else {
            return (false, false);
        };
        let log = storage.has_log();
        let graph = self.unsaved_inserts > CLOSE_BUDGET_ROWS
            || !self.replayable
            || (log
                && match self.graph_seq {
                    None => true,
                    Some(g) => {
                        self.unsaved_inserts > 0 && storage.rewrites_since(g).unwrap_or(true)
                    }
                });
        let text = match self.text.get() {
            Some(t) => {
                t.repaired + self.unsaved_docs > CLOSE_BUDGET_DOCS
                    || (log && self.text_seq.is_none())
            }
            // Unloaded: the log says how many changes the next load replays.
            None => {
                let head = storage.log_head().ok().flatten();
                log && head.unwrap_or(0).saturating_sub(self.text_seq.unwrap_or(0))
                    > CLOSE_BUDGET_DOCS as u64
            }
        };
        (graph, text)
    }

    /// Whether close would write a snapshot.
    pub fn needs_snapshot(&self) -> bool {
        self.unsaved() != (false, false)
    }

    /// Close's save: each snapshot past its budget.
    fn save_unsaved(&mut self) -> bool {
        let (graph, text) = self.unsaved();
        self.save(graph, text)
    }

    /// Write `index.vxs` and `text.vxs` so the next open loads both indexes.
    /// False when there is nothing to save or anything fails; the old
    /// snapshots, or none, stay.
    pub fn save_snapshot(&mut self) -> bool {
        self.save(true, true)
    }

    /// The log `seq` a snapshot of state read at `seq` (when this handle had
    /// made `writes` log rows) covers now: the head, when every change since
    /// is this handle's own and so already applied; else `seq`, and the next
    /// open replays the rest. `None` without a log.
    fn stamp_now(&self, seq: Option<u64>, writes: u64) -> Option<u64> {
        let storage = self.storage.as_ref()?;
        let seq = seq?;
        let head = storage.log_head().ok()??;
        let own = storage.writes() - writes;
        Some(match head.checked_sub(seq) == Some(own) {
            true => head,
            false => seq,
        })
    }

    /// Write the graph snapshot, the keyword one, or both. True if any was.
    fn save(&mut self, graph: bool, text: bool) -> bool {
        let Some(store_uid) = uid_bytes(&self.config.uid) else {
            return false;
        };
        let Some(dir) = self.storage.as_ref().map(|s| s.path().to_path_buf()) else {
            return false;
        };
        if !graph && !text {
            return false;
        }
        // Another process may have deleted and re-created this collection
        // since this handle opened it; its indexes aren't these.
        if read_config(&dir).ok().map(|c| c.uid) != Some(self.config.uid.clone()) {
            return false;
        }
        let (index_kind, metric) = kind_codes(&self.config);
        let base = Header {
            index_kind,
            metric,
            dimension: self.config.dimension as u32,
            store_uid,
            ..Header::default()
        };
        let write = |file: &str, header: &Header, sections: &[(u32, Vec<u8>)]| {
            let refs: Vec<(u32, &[u8])> = sections.iter().map(|(k, b)| (*k, &b[..])).collect();
            snapshot::write(&dir, file, header, &refs).is_ok()
        };
        let stamp_of = |s: Option<u64>| s.map_or([0; 3], |s| [s, 1, 0]);
        // Commits sit in SQLite's WAL unsynced until a checkpoint: make them
        // durable before a stamp claims them.
        if let Some(storage) = &self.storage {
            storage.sync_log();
        }
        let mut saved = false;
        if graph {
            let stamp = self.stamp_now(self.seq_at_open, self.writes_at_open);
            if let Some((meta, sections)) = self.index.snapshot_sections() {
                let hc = HnswConfig::default();
                let header = Header {
                    node_count: meta.node_count,
                    stamp: stamp_of(stamp),
                    m: hc.m as u32,
                    m_max0: hc.m_max0 as u32,
                    ef_construction: hc.ef_construction as u32,
                    levels_drawn: meta.levels_drawn,
                    moved_since_build: meta.moved_since_build,
                    diverse: meta.diverse,
                    ..base.clone()
                };
                if write(snapshot::GRAPH, &header, &sections) {
                    self.unsaved_inserts = 0;
                    self.replayable = true;
                    self.graph_seq = stamp;
                    saved = true;
                    self.catch_up_codes();
                }
            }
        }
        // An empty keyword index costs a header to save, so it keeps pace
        // with the graph and the next open needn't look further back.
        let text = text || (saved && self.text.get().is_some_and(|t| t.index.is_empty()));
        if text && self.text().is_ok() {
            let t = self.text.get().expect("loaded above");
            let stamp = self.stamp_now(t.seq, t.writes);
            let header = Header {
                node_count: t.index.len() as u64,
                stamp: stamp_of(stamp),
                ..base
            };
            if write(snapshot::TEXT, &header, &t.index.snapshot_sections()) {
                self.unsaved_docs = 0;
                self.text.get_mut().expect("loaded above").repaired = 0;
                self.text_seq = stamp;
                saved = true;
            }
        }
        if saved {
            self.truncate_log(&dir);
        }
        saved
    }

    /// Bring `codes.vxc` up to `vectors.vex`, when this index keeps copies.
    fn catch_up_codes(&self) {
        let Some(storage) = &self.storage else {
            return;
        };
        let (dim, metric) = (self.config.dimension, metric_for_kind(self.config.metric));
        let copies = self.config.index_kind == IndexKind::Hnsw
            && HnswConfig::default().copies_for(dim, metric);
        if let (true, Some(uid)) = (copies, uid_bytes(&self.config.uid)) {
            if let (Ok(codes), Ok(vectors)) = (
                CodesFile::open_or_create(storage.path(), dim, uid),
                storage.vectors().map(),
            ) {
                let _ = codes.catch_up(&vectors, usize::MAX);
            }
        }
    }

    /// Drop the log rows both snapshots on disk cover.
    fn truncate_log(&self, dir: &Path) {
        let Some(storage) = &self.storage else {
            return;
        };
        let covered = [snapshot::GRAPH, snapshot::TEXT]
            .iter()
            .filter_map(|f| Snapshot::header_only(dir, f))
            .filter(|h| fits(&self.config, h))
            .filter_map(|h| stamp(&h))
            .min();
        if let Some(seq) = covered {
            let _ = storage.truncate_log(seq);
        }
    }

    /// Record a persistent upsert of an id the index did or didn't hold.
    /// Persistent collections only: the in-memory (agent) path pays nothing.
    /// A row without a document still moves the text the store keeps for it.
    fn note_upsert(&mut self, id: &str, slot: u32, document: bool) {
        if let Some(storage) = &self.storage {
            self.unsaved_inserts += 1;
            if !storage.has_log() {
                self.replayable &= !self.index.contains(id);
            }
            if let Some(t) = self.text.get_mut() {
                if document || t.index.set_row(id, slot) {
                    self.unsaved_docs += 1;
                }
            }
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
        self.note_upsert(&id, slot, false);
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
        self.note_upsert(&id, slot, true);
        self.index.insert_slot(id.clone(), vector, metadata, slot)?;
        if let Some(t) = self.text.get_mut() {
            t.index.insert_at(&id, document, slot);
        }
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
            self.note_upsert(&id, slot, false);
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
            self.note_upsert(&id, slot, true);
            self.index.insert_slot(id.clone(), vec, meta, slot)?;
            if let Some(t) = self.text.get_mut() {
                t.index.insert_at(&id, &doc, slot);
            }
            if self.storage.is_none() {
                self.mem_documents.insert(id, doc);
            }
        }
        Ok(())
    }

    /// Run `f` with a fetch for the metadata a snapshot load left unset,
    /// pinned to each node's slot. Once fetches pass the budget, load the
    /// rest in one scan.
    fn with_meta<R>(&self, f: impl FnOnce(Option<&FetchMeta>) -> VexResult<R>) -> VexResult<R> {
        let storage = match &self.storage {
            Some(s) if self.index.unloaded_metadata() > 0 => s,
            _ => return f(None),
        };
        let fetch = |keys: &[(&str, u32)]| {
            self.meta_fetched.fetch_add(keys.len(), Ordering::Relaxed);
            storage.metadata_at(keys)
        };
        let out = f(Some(&fetch))?;
        if self.index.unloaded_metadata() > 0
            && self.meta_fetched.load(Ordering::Relaxed) > self.meta_budget
        {
            self.meta_fetched.store(0, Ordering::Relaxed);
            storage.for_each_row(|id, slot, json, _| self.index.offer_metadata(id, slot, json))?;
        }
        Ok(out)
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
        let mut results =
            self.with_meta(|fetch| self.index.search_with(vector, top_k, ef_search, fetch))?;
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
        let candidates =
            self.with_meta(|fetch| self.index.search_with(vector, fetch_k, ef_search, fetch))?;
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

        let vector_results =
            self.with_meta(|fetch| self.index.search_with(vector, fetch_k, None, fetch))?;
        let keyword_results = self.text()?.search(query_text, fetch_k);

        let fused =
            hybrid::reciprocal_rank_fusion(&vector_results, &keyword_results, top_k, 60, alpha);
        let mut results = self.hits(fused)?;
        self.attach_documents(&mut results)?;
        Ok(results)
    }

    pub fn keyword_search(&self, query: &str, top_k: usize) -> VexResult<Vec<SearchResult>> {
        let scored = self.text()?.search(query, top_k);
        let scored = scored.into_iter().map(|(id, s)| (id, s as f32)).collect();
        let mut out = self.hits(scored)?;
        self.attach_documents(&mut out)?;
        Ok(out)
    }

    /// Results for `(id, score)` pairs, with metadata looked up by id, so
    /// keyword and hybrid hits cost one lookup each instead of a scan of
    /// every vector.
    fn hits(&self, scored: Vec<(String, f32)>) -> VexResult<Vec<SearchResult>> {
        let ids: Vec<&str> = scored.iter().map(|(id, _)| id.as_str()).collect();
        let mut metadata = self.with_meta(|fetch| self.index.metadata_with(&ids, fetch))?;
        // The keyword index loads after the vector index, so it can hold rows
        // a peer wrote since: those read their metadata as stored now. Rows
        // gone from the store drop out, as vector search drops them.
        if let Some(storage) = &self.storage {
            let missing: Vec<&str> = ids
                .iter()
                .zip(&metadata)
                .filter_map(|(id, m)| m.is_none().then_some(*id))
                .collect();
            if !missing.is_empty() {
                let mut now = storage.metadata_of(&missing)?.into_iter();
                for m in metadata.iter_mut().filter(|m| m.is_none()) {
                    *m = now.next().flatten();
                }
            }
        }
        Ok(scored
            .into_iter()
            .zip(metadata)
            .filter_map(|((id, score), m)| {
                Some(SearchResult {
                    id,
                    score,
                    metadata: m?,
                    document: None,
                })
            })
            .collect())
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
        // A loaded keyword index holds every document this handle read or
        // wrote. Another handle or process sharing the store may have written
        // one it never saw, so skip the lookup only while nobody else has
        // committed. An unloaded one says nothing.
        if let Some(storage) = &self.storage {
            if let Some(t) = self.text.get().filter(|t| t.index.is_empty()) {
                // The log head moves only for row changes; a peer's save
                // (which trims the log) leaves it.
                let quiet = match (t.seq, storage.log_head()?) {
                    (Some(seq), Some(head)) => {
                        head.checked_sub(seq) == Some(storage.writes() - t.writes)
                    }
                    _ => storage.unchanged_since_open()?,
                };
                if quiet {
                    return Ok(());
                }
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
        if let Some(t) = self.text.get_mut() {
            if self.storage.is_some() && t.index.contains(id) {
                self.unsaved_docs += 1;
            }
            t.index.remove(id);
        }
        self.mem_documents.remove(id);
        let removed = self.index.delete(id)?;
        if let (true, Some(storage)) = (removed, &self.storage) {
            match storage.has_log() {
                true => self.unsaved_inserts += 1,
                false => self.replayable = false,
            }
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

    /// Save each collection's graph and keyword index where the next open
    /// would otherwise repair past its budget or a history it can't replay,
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
            coll.save_unsaved();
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
    fn upsert_without_document_keeps_the_stored_one() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        let mut c = Collection::create_persistent(sample_config("c"), &path).unwrap();
        c.upsert_with_doc("a".into(), vec![1.0, 0.0, 0.0], HashMap::new(), "red fox")
            .unwrap();
        c.upsert("a".into(), vec![0.0, 1.0, 0.0], HashMap::new())
            .unwrap();
        let doc = |c: &Collection| c.query(&[0.0, 1.0, 0.0], 1).unwrap()[0].document.clone();
        assert_eq!(doc(&c).as_deref(), Some("red fox"));
        drop(c);

        let c = Collection::open(&path).unwrap();
        assert_eq!(doc(&c).as_deref(), Some("red fox"));
        let hits = c.keyword_search("fox", 5).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            ["a"]
        );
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
        let storage = c.storage.as_mut().unwrap();
        storage
            .save_entry("x", &v, &HashMap::new(), Some("probe"))
            .unwrap();
        let hit = c.query(&v, 1).unwrap().remove(0);
        assert_eq!(hit.id, "x");
        // A write without a document keeps the stored one: drop the row first.
        let storage = c.storage.as_mut().unwrap();
        storage.delete_entry("x").unwrap();
        storage.save_entry("x", &v, &HashMap::new(), None).unwrap();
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
        // The keyword index loads on its first use; until then nothing says
        // the last document went.
        assert!(asks_sqlite(&mut c), "text not loaded yet");
        c.keyword_search("probe", 1).unwrap();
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

    // Keyword index in text.vxs (fast-reopen patch 2).

    fn doc_text(i: usize) -> String {
        format!("u{i} w{} w{} w{}", i % 7, i % 11, i % 13)
    }

    /// A persistent collection at `dir/c` holding d0..d{n} with documents and metadata.
    fn doc_store(dir: &Path, kind: IndexKind, n: usize) -> Collection {
        let config = CollectionConfig::new("c", SNAP_DIM).with_index(kind);
        let mut c = Collection::create_persistent(config, &dir.join("c")).unwrap();
        c.upsert_batch_with_docs(
            (0..n).map(|i| format!("d{i}")).collect(),
            snap_vecs(3, n),
            (0..n)
                .map(|i| HashMap::from([("i".to_string(), serde_json::json!(i))]))
                .collect(),
            (0..n).map(doc_text).collect(),
        )
        .unwrap();
        c
    }

    const KW_QUERIES: [&str; 6] = ["w1", "w2 w3", "w0 w5 w12", "u3", "u7 w6", "nothing"];

    /// Keyword hits (ids, score bits) for fixed queries.
    fn kw(c: &Collection) -> Vec<Vec<(String, u32)>> {
        KW_QUERIES
            .iter()
            .map(|q| {
                let hits = c.keyword_search(q, 20).unwrap();
                hits.into_iter()
                    .map(|r| (r.id, r.score.to_bits()))
                    .collect()
            })
            .collect()
    }

    /// Hybrid hits (ids, score bits, document) for fixed queries.
    fn hybrid_hits(c: &Collection) -> Vec<Vec<(String, u32, Option<String>)>> {
        let qs = snap_vecs(8, KW_QUERIES.len());
        KW_QUERIES
            .iter()
            .zip(&qs)
            .map(|(t, v)| {
                let hits = c.hybrid_query(v, t, 10, 0.5).unwrap();
                hits.into_iter()
                    .map(|r| (r.id, r.score.to_bits(), r.document))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn keyword_results_survive_reopen() {
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let tmp = tempfile::TempDir::new().unwrap();
            let mut c = doc_store(tmp.path(), kind, 500);
            assert!(c.save_snapshot(), "{kind:?}");
            let (before, hybrid) = (kw(&c), hybrid_hits(&c));
            assert!(before[0].len() > 5);
            drop(c);
            let c = Collection::open(&tmp.path().join("c")).unwrap();
            assert_eq!(kw(&c), before, "{kind:?}");
            assert_eq!(c.text_repaired(), 0, "{kind:?}");
            assert_eq!(hybrid_hits(&c), hybrid, "{kind:?}");
        }
    }

    #[test]
    fn other_handle_writes_are_repaired() {
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let tmp = tempfile::TempDir::new().unwrap();
            let path = tmp.path().join("c");
            let mut a = doc_store(tmp.path(), kind, 300);
            assert!(a.save_snapshot());
            drop(a);
            let mut b = Collection::open(&path).unwrap();
            let v = snap_vecs(4, 4);
            let none = HashMap::new;
            b.upsert_with_doc("x1".into(), v[0].clone(), none(), "w1 fresh")
                .unwrap();
            b.upsert_with_doc("x2".into(), v[1].clone(), none(), "w2 fresh")
                .unwrap();
            b.upsert_with_doc("d5".into(), v[2].clone(), none(), "w3 changed")
                .unwrap();
            b.delete("d7").unwrap();
            b.upsert("d9".into(), v[3].clone(), none()).unwrap();
            let live = kw(&b);
            drop(b);
            let c = Collection::open(&path).unwrap();
            assert_eq!(kw(&c), live, "{kind:?}");
            // x1, x2, d5 changed text, d7 lost it, and d9 moved to a new row
            // with its kept text.
            assert_eq!(c.text_repaired(), 5, "{kind:?}");
            assert!(c.keyword_search("u7", 5).unwrap().is_empty());
            assert_eq!(c.keyword_search("u9", 5).unwrap()[0].id, "d9");
        }
    }

    #[test]
    fn old_snapshot_without_bm25_gets_one() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        let n = CLOSE_BUDGET_DOCS + 10;
        let mut c = doc_store(tmp.path(), IndexKind::Hnsw, n);
        assert!(c.save_snapshot());
        let before = kw(&c);
        drop(c);
        fs::remove_file(path.join("text.vxs")).unwrap(); // as 0.6.6 to 0.6.9 left it
        let mut c = Collection::open(&path).unwrap();
        assert!(c.loaded_from_snapshot());
        assert_eq!(kw(&c), before);
        assert_eq!(c.text_repaired(), n);
        assert!(c.save_unsaved(), "close writes the keyword index");
        drop(c);
        assert!(Snapshot::read(&path, snapshot::TEXT)
            .unwrap()
            .section(16)
            .is_some());
        let c = Collection::open(&path).unwrap();
        assert_eq!(kw(&c), before);
        assert_eq!(c.text_repaired(), 0);
    }

    #[test]
    fn damaged_bm25_sections_retokenize() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        let mut c = doc_store(tmp.path(), IndexKind::Hnsw, 200);
        assert!(c.save_snapshot());
        let before = kw(&c);
        drop(c);
        let file_path = path.join("text.vxs");
        let mut file = fs::read(&file_path).unwrap();
        // The first posting's slot (after 1 + terms u64 offsets) points past the docs.
        let at = snap_section_at(&file, 11);
        let terms = Snapshot::read(&path, snapshot::TEXT)
            .unwrap()
            .section(16)
            .unwrap()[8..16]
            .to_vec();
        let terms = u64::from_le_bytes(terms.try_into().unwrap()) as usize;
        let slot = at + (terms + 1) * 8;
        file[slot..slot + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        fs::write(&file_path, &file).unwrap();
        let c = Collection::open(&path).unwrap();
        assert!(c.loaded_from_snapshot());
        assert_eq!(kw(&c), before);
        assert_eq!(c.text_repaired(), 200);
    }

    #[test]
    fn all_documents_deleted_leave_no_hits() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        let mut c = doc_store(tmp.path(), IndexKind::Flat, 50);
        assert!(c.save_snapshot());
        drop(c);
        let mut b = Collection::open(&path).unwrap();
        for i in 0..50 {
            b.delete(&format!("d{i}")).unwrap();
        }
        drop(b);
        let mut c = Collection::open(&path).unwrap();
        assert!(kw(&c).iter().all(Vec::is_empty));
        assert!(c.save_snapshot());
        drop(c);
        let c = Collection::open(&path).unwrap();
        assert!(kw(&c).iter().all(Vec::is_empty));
    }

    #[test]
    fn recreated_flat_collection_ignores_old_snapshot() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        let mut c = doc_store(tmp.path(), IndexKind::Flat, 50);
        assert!(c.save_snapshot());
        drop(c);
        let old = fs::read(path.join("text.vxs")).unwrap();
        fs::remove_dir_all(&path).unwrap();
        let config = CollectionConfig::new("c", SNAP_DIM);
        let mut c = Collection::create_persistent(config, &path).unwrap();
        c.upsert_with_doc(
            "new".into(),
            snap_vecs(5, 1)[0].clone(),
            HashMap::new(),
            "w1",
        )
        .unwrap();
        drop(c);
        fs::write(path.join("text.vxs"), old).unwrap();
        let c = Collection::open(&path).unwrap();
        let ids: Vec<String> = c
            .keyword_search("w1", 20)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(ids, ["new"]);
        assert!(c.keyword_search("u3", 5).unwrap().is_empty());
    }

    #[test]
    fn pre_fix_writer_null_document_drops_id() {
        // A 0.6.9 process upserts d3 without a document: new row, NULL text.
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        let mut c = doc_store(tmp.path(), IndexKind::Flat, 20);
        assert!(c.save_snapshot());
        drop(c);
        let db = rusqlite::Connection::open(path.join("store.db")).unwrap();
        db.execute(
            "UPDATE entries SET document = NULL, vector_idx = 19 WHERE id = 'd3'",
            [],
        )
        .unwrap();
        drop(db);
        let c = Collection::open(&path).unwrap();
        assert!(c.keyword_search("u3", 5).unwrap().is_empty());
        assert_eq!(c.keyword_search("u4", 5).unwrap()[0].id, "d4");
    }

    #[test]
    fn reembed_without_documents_keeps_saved_text() {
        // Re-embedding every row without documents moves each row; the saved
        // keyword index follows, so the next open re-tokenizes nothing.
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let tmp = tempfile::TempDir::new().unwrap();
            let path = tmp.path().join("c");
            let n = 300;
            let mut c = doc_store(tmp.path(), kind, n);
            let before = kw(&c);
            c.upsert_batch(
                (0..n).map(|i| format!("d{i}")).collect(),
                snap_vecs(4, n),
                vec![HashMap::new(); n],
            )
            .unwrap();
            assert!(c.save_snapshot());
            drop(c);
            let c = Collection::open(&path).unwrap();
            assert_eq!(kw(&c), before, "{kind:?}");
            assert_eq!(c.text_repaired(), 0, "{kind:?}");
        }
    }

    #[test]
    fn peer_text_changes_past_budget_need_a_save() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        let n = CLOSE_BUDGET_DOCS + 100;
        assert!(doc_store(tmp.path(), IndexKind::Flat, n).save_snapshot());
        // Another process deletes documents and never saves.
        let mut db = rusqlite::Connection::open(path.join("store.db")).unwrap();
        let tx = db.transaction().unwrap();
        for i in 0..CLOSE_BUDGET_DOCS + 1 {
            tx.execute("DELETE FROM entries WHERE id = ?1", [format!("d{i}")])
                .unwrap();
        }
        tx.commit().unwrap();
        drop(db);
        let saved = fs::read(path.join("text.vxs")).unwrap();
        let mut c = Collection::open(&path).unwrap();
        assert!(!c.text_loaded());
        assert!(c.needs_snapshot(), "close saves the keyword index");
        assert!(c.save_unsaved());
        assert_ne!(fs::read(path.join("text.vxs")).unwrap(), saved);
        drop(c);
        let c = Collection::open(&path).unwrap();
        assert!(c.keyword_search("u3", 5).unwrap().is_empty());
        assert_eq!(c.text_repaired(), 0, "the saved index has the deletes");
    }

    #[test]
    fn graph_save_leaves_text_file_alone() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        let mut c = doc_store(tmp.path(), IndexKind::Hnsw, 200);
        assert!(c.save_snapshot());
        // Rows without text: the graph needs a save, the keyword index doesn't.
        let n = CLOSE_BUDGET_ROWS + 1;
        c.upsert_batch(
            (0..n).map(|i| format!("x{i}")).collect(),
            snap_vecs(5, n),
            vec![HashMap::new(); n],
        )
        .unwrap();
        fs::write(path.join("text.vxs"), b"marker").unwrap();
        c.save_unsaved();
        assert_eq!(fs::read(path.join("text.vxs")).unwrap(), b"marker");
        let graph = Snapshot::read(&path, snapshot::GRAPH).unwrap();
        assert_eq!(graph.header.node_count, 200 + n as u64);
        assert!(
            graph.section(16).is_none(),
            "keyword sections live in text.vxs"
        );
    }

    // Fast reopen patch 3: open through the change log.

    /// Vector, filtered, keyword and hybrid hits (id, score bits, metadata,
    /// document) for 30 fixed queries of each kind.
    fn all_results(c: &Collection) -> Vec<Vec<(String, u32, Metadata, Option<String>)>> {
        let filter = Filter::parse(&serde_json::json!({"i": {"$lt": 150}})).unwrap();
        let key = |hits: Vec<SearchResult>| -> Vec<_> {
            hits.into_iter()
                .map(|r| (r.id, r.score.to_bits(), r.metadata, r.document))
                .collect()
        };
        let mut out = Vec::new();
        for (q, t) in snap_vecs(8, 30).iter().zip(KW_QUERIES.iter().cycle()) {
            out.push(key(c.query(q, 10).unwrap()));
            out.push(key(c.query_with_filter(q, 10, &filter).unwrap()));
            out.push(key(c.keyword_search(t, 10).unwrap()));
            out.push(key(c.hybrid_query(q, t, 10, 0.5).unwrap()));
        }
        out
    }

    fn meta_i(i: i64) -> Metadata {
        HashMap::from([("i".to_string(), serde_json::json!(i))])
    }

    #[test]
    fn clean_reopen_reads_no_rows() {
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let tmp = tempfile::TempDir::new().unwrap();
            let mut c = doc_store(tmp.path(), kind, 300);
            assert!(c.save_snapshot(), "{kind:?}");
            let before = all_results(&c);
            drop(c);
            let c = Collection::open(&tmp.path().join("c")).unwrap();
            assert_eq!(c.rows_read_at_open(), 0, "{kind:?}");
            assert!(c.loaded_from_snapshot(), "{kind:?}");
            assert_eq!(all_results(&c), before, "{kind:?}");
        }
    }

    #[test]
    fn peer_upsert_and_delete_are_replayed() {
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let tmp = tempfile::TempDir::new().unwrap();
            let path = tmp.path().join("c");
            let mut a = doc_store(tmp.path(), kind, 300);
            assert!(a.save_snapshot());
            let mut b = Collection::open(&path).unwrap();
            let v = snap_vecs(6, 2);
            b.upsert_with_doc("new".into(), v[0].clone(), meta_i(-1), "w1 fresh")
                .unwrap();
            b.upsert("d4".into(), v[1].clone(), HashMap::new()).unwrap();
            b.delete("d7").unwrap();
            drop((a, b));
            let c = Collection::open(&path).unwrap();
            assert_eq!(c.rows_read_at_open(), 3, "{kind:?}");
            assert!(c.loaded_from_snapshot(), "{kind:?}");
            assert!(!c.contains("d7") && c.contains("new"), "{kind:?}");
            let hit = &c.query(&v[0], 1).unwrap()[0];
            assert_eq!(
                (hit.id.as_str(), &hit.metadata, hit.document.as_deref()),
                ("new", &meta_i(-1), Some("w1 fresh"))
            );
            let hit = &c.query(&v[1], 1).unwrap()[0];
            assert_eq!((hit.id.as_str(), hit.metadata.len()), ("d4", 0));
            assert!(c.keyword_search("u7", 5).unwrap().is_empty());
            assert_eq!(c.keyword_search("fresh", 5).unwrap()[0].id, "new");
            assert_eq!(c.keyword_search("u4", 5).unwrap()[0].id, "d4");
        }
    }

    #[test]
    fn raw_sqlite_delete_is_replayed() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        let mut c = doc_store(tmp.path(), IndexKind::Hnsw, 200);
        assert!(c.save_snapshot());
        drop(c);
        let db = rusqlite::Connection::open(path.join("store.db")).unwrap();
        db.execute("DELETE FROM entries WHERE id = 'd3'", [])
            .unwrap();
        drop(db);
        let c = Collection::open(&path).unwrap();
        assert_eq!(c.rows_read_at_open(), 1);
        assert!(!c.contains("d3"));
        let q = &snap_vecs(3, 4)[3];
        assert!(c.query(q, 5).unwrap().iter().all(|r| r.id != "d3"));
    }

    #[test]
    fn peer_commit_between_open_and_save_is_replayed() {
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let tmp = tempfile::TempDir::new().unwrap();
            let path = tmp.path().join("c");
            assert!(doc_store(tmp.path(), kind, 100).save_snapshot());
            let mut a = Collection::open(&path).unwrap();
            let mut b = Collection::open(&path).unwrap();
            let v = snap_vecs(9, 2);
            b.upsert("x".into(), v[0].clone(), HashMap::new()).unwrap();
            a.upsert("y".into(), v[1].clone(), HashMap::new()).unwrap();
            assert!(a.save_snapshot(), "{kind:?}");
            drop((a, b));
            let c = Collection::open(&path).unwrap();
            assert!(c.contains("x") && c.contains("y"), "{kind:?}");
            assert_eq!(c.query(&v[0], 1).unwrap()[0].id, "x", "{kind:?}");
        }
    }

    #[test]
    fn truncated_log_forces_full_open() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        assert!(doc_store(tmp.path(), IndexKind::Hnsw, 200).save_snapshot());
        // A write, then a log truncated past the snapshot's stamp.
        let db = rusqlite::Connection::open(path.join("store.db")).unwrap();
        db.execute("DELETE FROM entries WHERE id = 'd5'", [])
            .unwrap();
        db.execute("DELETE FROM changes", []).unwrap();
        drop(db);
        let c = Collection::open(&path).unwrap();
        assert_eq!(c.rows_read_at_open(), 199);
        assert!(!c.contains("d5") && c.contains("d6"));
        assert_eq!(
            c.query(&snap_vecs(3, 7)[6], 1).unwrap()[0].metadata,
            meta_i(6)
        );
    }

    #[test]
    fn hook_loop_stays_on_the_log() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        let mut c = doc_store(tmp.path(), IndexKind::Hnsw, 300);
        c.save_unsaved();
        drop(c);
        let any = Filter::parse(&serde_json::json!({"i": {"$gte": 0}})).unwrap();
        let vs = snap_vecs(10, 20);
        for (k, v) in vs.iter().enumerate() {
            let mut c = Collection::open(&path).unwrap();
            let read = c.rows_read_at_open();
            assert!(read <= CLOSE_BUDGET_ROWS + 1, "cycle {k} read {read}");
            assert!(!c.query_with_filter(v, 5, &any).unwrap().is_empty());
            c.upsert_with_doc(
                format!("h{k}"),
                v.clone(),
                meta_i(1000 + k as i64),
                "hook note",
            )
            .unwrap();
            c.save_unsaved();
            assert!(!c.text_loaded(), "cycle {k}");
        }
        let c = Collection::open(&path).unwrap();
        assert_eq!(c.keyword_search("hook", 30).unwrap().len(), 20);
        let h3 = Filter::parse(&serde_json::json!({"i": 1003})).unwrap();
        assert_eq!(c.query_with_filter(&vs[3], 1, &h3).unwrap()[0].id, "h3");
    }

    #[test]
    fn text_loads_on_first_keyword_query() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        assert!(doc_store(tmp.path(), IndexKind::Hnsw, 200).save_snapshot());
        let mut c = Collection::open(&path).unwrap();
        assert!(!c.text_loaded());
        c.query(&snap_vecs(3, 1)[0], 5).unwrap();
        let v = snap_vecs(11, 1).remove(0);
        c.upsert_with_doc("late".into(), v, HashMap::new(), "zebra crossing")
            .unwrap();
        assert!(!c.text_loaded());
        let hits = c.keyword_search("zebra", 5).unwrap();
        assert!(c.text_loaded());
        assert_eq!(hits[0].id, "late");
        assert_eq!(c.keyword_search("u5", 1).unwrap()[0].id, "d5");
    }

    #[test]
    fn doc_less_store_skips_document_lookups_after_reopen() {
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let tmp = tempfile::TempDir::new().unwrap();
            let path = tmp.path().join("c");
            let config = CollectionConfig::new("c", 3).with_index(kind);
            let mut c = Collection::create_persistent(config, &path).unwrap();
            c.upsert("x".into(), vec![1.0, 0.0, 0.0], HashMap::new())
                .unwrap();
            c.upsert("y".into(), vec![0.0, 1.0, 0.0], HashMap::new())
                .unwrap();
            c.save_unsaved();
            drop(c);
            let mut c = Collection::open(&path).unwrap();
            assert_eq!(c.rows_read_at_open(), 0, "{kind:?}");
            // Load x's metadata before the probe moves its row.
            c.query(&[1.0, 0.0, 0.0], 1).unwrap();
            assert!(!asks_sqlite(&mut c), "{kind:?}");
        }
    }

    #[test]
    fn metadata_full_load_after_budget() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("c");
        assert!(doc_store(tmp.path(), IndexKind::Hnsw, 300).save_snapshot());
        let c = Collection::open(&path).unwrap();
        assert_eq!(c.index.unloaded_metadata(), 300);
        let q = &snap_vecs(3, 1)[0];
        c.query(q, 5).unwrap();
        assert_eq!(c.index.unloaded_metadata(), 295);
        // A filtered query fetches 100 candidates, past 10% of 300.
        let any = Filter::parse(&serde_json::json!({"i": {"$gte": 0}})).unwrap();
        c.query_with_filter(q, 5, &any).unwrap();
        assert_eq!(c.index.unloaded_metadata(), 0);
    }

    #[test]
    fn recreated_collection_under_a_live_mapping() {
        let tmp = tempfile::TempDir::new().unwrap();
        let ids: Vec<String> = (0..200).map(|i| format!("v{i}")).collect();
        let meta = || (0..200).map(|i| meta_i(i)).collect::<Vec<_>>();
        let db = Database::open(tmp.path()).unwrap();
        db.create_collection(snap_config()).unwrap();
        db.with_collection_mut("c", |c| {
            c.upsert_batch(ids.clone(), snap_vecs(1, 200), meta())
        })
        .unwrap();
        db.close();
        let mut a = Collection::open(&tmp.path().join("collections/c")).unwrap();
        let before = snap_top10(&a);

        let b = Database::open(tmp.path()).unwrap();
        b.delete_collection("c").unwrap();
        b.create_collection(snap_config()).unwrap();
        b.with_collection_mut("c", |c| {
            c.upsert_batch(ids.clone(), snap_vecs(7, 200), meta())
        })
        .unwrap();
        b.close();

        assert_eq!(snap_top10(&a), before, "A keeps its own vectors");
        assert!(
            !a.save_snapshot(),
            "A's index belongs to the deleted collection"
        );
    }

    #[test]
    fn copy_path_matches_mapped_path() {
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let tmp = tempfile::TempDir::new().unwrap();
            let path = tmp.path().join("c");
            assert!(doc_store(tmp.path(), kind, 300).save_snapshot());
            // One unsaved write, so both paths replay the log.
            let mut b = Collection::open(&path).unwrap();
            let v = snap_vecs(12, 1).remove(0);
            b.upsert_with_doc("p".into(), v, meta_i(5), "w2 peer")
                .unwrap();
            drop(b);
            let mapped = Collection::open_with(&path, true).unwrap();
            let copied = Collection::open_with(&path, false).unwrap();
            assert_eq!(mapped.rows_read_at_open(), 1);
            assert_eq!(all_results(&mapped), all_results(&copied), "{kind:?}");
        }
    }

    /// `store.db` as it is now, to put back later (a backup, or what SQLite
    /// keeps after a crash loses commits).
    fn store_backup(path: &Path) -> Vec<u8> {
        let to = path.join("backup.db");
        rusqlite::Connection::open(path.join("store.db"))
            .unwrap()
            .execute("VACUUM INTO ?1", [to.to_str().unwrap()])
            .unwrap();
        let bytes = std::fs::read(&to).unwrap();
        std::fs::remove_file(&to).unwrap();
        bytes
    }

    fn store_restore(path: &Path, bytes: &[u8]) {
        for f in ["store.db-wal", "store.db-shm"] {
            let _ = std::fs::remove_file(path.join(f));
        }
        std::fs::write(path.join("store.db"), bytes).unwrap();
    }

    #[test]
    fn stamp_above_the_log_head_is_distrusted() {
        // Snapshots stamped past the head (a crash lost commits they cover, or
        // store.db came back from a backup): the next writes reuse those seqs,
        // so a later open must not read them as covered.
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let tmp = tempfile::TempDir::new().unwrap();
            let path = tmp.path().join("c");
            assert!(doc_store(tmp.path(), kind, 200).save_snapshot());
            let backup = store_backup(&path);
            let mut c = Collection::open(&path).unwrap();
            let v = snap_vecs(20, 2);
            c.upsert_with_doc("w".into(), v[0].clone(), meta_i(-1), "lost note")
                .unwrap();
            assert!(c.save_snapshot(), "{kind:?}");
            drop(c);
            store_restore(&path, &backup);
            let mut c = Collection::open(&path).unwrap();
            assert!(!c.contains("w"), "{kind:?}");
            c.upsert_with_doc("w2".into(), v[1].clone(), meta_i(-2), "kept note")
                .unwrap();
            c.save_unsaved();
            drop(c);
            let c = Collection::open(&path).unwrap();
            assert!(c.contains("w2") && !c.contains("w"), "{kind:?}");
            assert_eq!(c.query(&v[1], 1).unwrap()[0].id, "w2", "{kind:?}");
            assert_eq!(c.keyword_search("kept", 5).unwrap().len(), 1, "{kind:?}");
            assert!(c.keyword_search("lost", 5).unwrap().is_empty(), "{kind:?}");
        }
    }

    #[test]
    fn keyword_hits_from_a_peer_carry_their_metadata() {
        // The keyword index loads after the vector index, so it can hold rows
        // a peer wrote in between: those hits read their stored metadata.
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let tmp = tempfile::TempDir::new().unwrap();
            let path = tmp.path().join("c");
            assert!(doc_store(tmp.path(), kind, 50).save_snapshot());
            let a = Collection::open(&path).unwrap();
            let mut b = Collection::open(&path).unwrap();
            let v = snap_vecs(30, 2);
            b.upsert_with_doc("peer".into(), v[0].clone(), meta_i(-5), "peerword")
                .unwrap();
            b.upsert_with_doc("d3".into(), v[1].clone(), meta_i(-3), "otherword")
                .unwrap();
            for (word, id, meta) in [("peerword", "peer", -5), ("otherword", "d3", -3)] {
                let hits = a.keyword_search(word, 5).unwrap();
                assert_eq!(hits.len(), 1, "{kind:?} {word}");
                assert_eq!(
                    (
                        hits[0].id.as_str(),
                        &hits[0].metadata,
                        hits[0].document.as_deref()
                    ),
                    (id, &meta_i(meta), Some(word)),
                    "{kind:?}"
                );
            }
        }
    }

    #[test]
    fn rewriting_an_id_before_close_saves_the_graph() {
        // The log keeps each id's last row, not its history: an id written
        // twice since the save replays as one write, so close must save.
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let tmp = tempfile::TempDir::new().unwrap();
            let mut c = doc_store(tmp.path(), kind, 50);
            assert!(c.save_snapshot());
            let v = snap_vecs(40, 3);
            c.upsert("x".into(), v[0].clone(), HashMap::new()).unwrap();
            assert!(!c.needs_snapshot(), "{kind:?}: one new id replays exactly");
            c.upsert("x".into(), v[1].clone(), HashMap::new()).unwrap();
            assert!(c.needs_snapshot(), "{kind:?}: x written twice");
            assert!(c.save_snapshot());
            c.upsert("y".into(), v[2].clone(), HashMap::new()).unwrap();
            c.delete("y").unwrap();
            assert!(c.needs_snapshot(), "{kind:?}: y inserted, then deleted");
        }
    }

    #[test]
    fn test_saved_graph_keeps_its_neighbor_rule() {
        let tmp = tempfile::TempDir::new().unwrap();
        let f = tmp.path().join("c").join("index.vxs");
        let rule = || fs::read(&f).unwrap()[14];
        assert!(snap_store(tmp.path(), 2000).save_snapshot());
        assert_eq!(rule(), 1, "a new graph saves the diverse rule");
        // A graph from 0.6.6 to 0.6.11 has 0 there. It grows and saves by the
        // nearest rule, so its links never mix the two.
        let mut b = fs::read(&f).unwrap();
        b[14] = 0;
        fs::write(&f, b).unwrap();
        let mut c = Collection::open(&tmp.path().join("c")).unwrap();
        assert!(c.loaded_from_snapshot);
        c.upsert_batch(vec!["new".into()], snap_vecs(7, 1), vec![HashMap::new()])
            .unwrap();
        assert!(c.save_snapshot());
        assert_eq!(rule(), 0);
    }
}
