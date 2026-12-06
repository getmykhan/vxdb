use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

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
use crate::storage::wal::{WalEntry, WriteAheadLog};
use crate::types::{CollectionConfig, DistanceMetricKind, IndexKind, Metadata, SearchResult, VectorData};

pub struct Collection {
    pub config: CollectionConfig,
    index: Box<dyn VectorIndex>,
    text_index: Bm25Index,
    storage: Option<PersistentStorage>,
    /// Original document text, kept in memory ONLY in ephemeral mode (storage = None).
    /// In persistent mode, documents are fetched lazily from SQLite for the top-k.
    mem_documents: HashMap<String, String>,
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
        }
    }

    /// Create a new persistent collection, writing config to disk.
    ///
    /// Another process may create the same collection at the same moment. The
    /// creator holds the append lock, and config.json lands last, so a second
    /// creator finds it and stops instead of truncating live vectors.
    pub fn create_persistent(config: CollectionConfig, path: &Path) -> VexResult<Self> {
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
        // Write then rename, so Database::open never reads half a config.
        let tmp = path.join("config.json.tmp");
        fs::write(&tmp, serde_json::to_string_pretty(config)?)?;
        fs::rename(&tmp, &config_path)?;
        Ok(storage)
    }

    /// Open an existing persistent collection from disk, reloading all data.
    pub fn open(path: &Path) -> VexResult<Self> {
        let config_bytes = fs::read(path.join("config.json"))?;
        let config: CollectionConfig = serde_json::from_slice(&config_bytes)?;

        let storage = PersistentStorage::open(path)?;
        let mut index = Self::make_index(&config);
        let mut text_index = Bm25Index::new();

        // One vector in memory at a time: the flat index copies each into its
        // own buffer, so collecting them all first would double peak memory.
        storage.for_each_entry(|(id, vector, metadata, document)| {
            index.insert(id.clone(), vector, metadata)?;
            if let Some(doc) = &document {
                text_index.insert(&id, doc);
            }
            Ok(())
        })?;

        Ok(Self {
            config,
            index,
            text_index,
            storage: Some(storage),
            mem_documents: HashMap::new(),
        })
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
        if let Some(storage) = &mut self.storage {
            storage.save_entry(&id, &vector, &metadata, None)?;
        }
        self.index.insert(id, vector, metadata)
    }

    pub fn upsert_with_doc(
        &mut self,
        id: String,
        vector: VectorData,
        metadata: Metadata,
        document: &str,
    ) -> VexResult<()> {
        if let Some(storage) = &mut self.storage {
            storage.save_entry(&id, &vector, &metadata, Some(document))?;
        }
        self.index.insert(id.clone(), vector, metadata)?;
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
        if let Some(storage) = &mut self.storage {
            let batch: Vec<_> = ids
                .iter()
                .zip(vectors.iter())
                .zip(metadata.iter())
                .map(|((id, v), m)| (id.clone(), v.clone(), m.clone(), None))
                .collect();
            storage.save_batch(&batch)?;
        }
        for ((id, vec), meta) in ids.into_iter().zip(vectors).zip(metadata) {
            self.index.insert(id, vec, meta)?;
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
        if ids.len() != vectors.len() || ids.len() != metadata.len() || ids.len() != documents.len() {
            return Err(VexError::Internal(
                "ids, vectors, metadata, and documents must have the same length".into(),
            ));
        }
        if let Some(storage) = &mut self.storage {
            let batch: Vec<_> = ids
                .iter()
                .zip(vectors.iter())
                .zip(metadata.iter())
                .zip(documents.iter())
                .map(|(((id, v), m), d)| (id.clone(), v.clone(), m.clone(), Some(d.clone())))
                .collect();
            storage.save_batch(&batch)?;
        }
        for (((id, vec), meta), doc) in ids.into_iter().zip(vectors).zip(metadata).zip(documents) {
            self.index.insert(id.clone(), vec, meta)?;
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

        let fused = hybrid::reciprocal_rank_fusion(&vector_results, &keyword_results, top_k, 60, alpha);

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
        // Always ask the store: another handle or process sharing it may have
        // written a document this handle never saw.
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
        self.index.delete(id)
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
    wal: Option<RwLock<WriteAheadLog>>,
}

impl Database {
    /// Create an in-memory database (no persistence).
    pub fn new() -> Self {
        Self {
            collections: RwLock::new(HashMap::new()),
            base_path: None,
            wal: None,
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
            if let WalEntry::CreateCollection { name, .. } | WalEntry::DeleteCollection { name } = entry {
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
                            Err(VexError::CollectionAlreadyExists(_)) => Collection::open(&coll_path)?,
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
                            coll.upsert_with_doc(id.clone(), vector.clone(), metadata.clone(), doc)?;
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
            wal: Some(RwLock::new(wal)),
        })
    }

    pub fn create_collection(&self, config: CollectionConfig) -> VexResult<()> {
        let mut collections = self.collections.write();
        if collections.contains_key(&config.name) {
            return Err(VexError::CollectionAlreadyExists(config.name.clone()));
        }

        if let Some(wal) = &self.wal {
            let mut wal = wal.write();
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

    pub fn list_collections(&self) -> Vec<String> {
        let collections = self.collections.read();
        collections.keys().cloned().collect()
    }

    pub fn delete_collection(&self, name: &str) -> VexResult<()> {
        let mut collections = self.collections.write();
        if collections.remove(name).is_none() {
            return Err(VexError::CollectionNotFound(name.into()));
        }

        if let Some(wal) = &self.wal {
            let mut wal = wal.write();
            wal.append(&WalEntry::DeleteCollection {
                name: name.into(),
            })?;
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
        let collections = self.collections.read();
        let coll = collections
            .get(name)
            .ok_or_else(|| VexError::CollectionNotFound(name.into()))?;
        let mut coll = coll.write();
        f(&mut coll)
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

        let mut names = db.list_collections();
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
        assert!(db.list_collections().is_empty());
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

        let deleted = db
            .with_collection_mut("docs", |c| c.delete("a"))
            .unwrap();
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
        db.with_collection_mut("docs", |c| {
            c.upsert("a".into(), vec![1.0, 0.0, 0.0], meta)
        })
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
            .with_collection("docs", |c| c.query_with_filter(&[1.0, 0.0, 0.0], 10, &filter))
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
            .with_collection("docs", |c| c.query_with_filter(&[1.0, 0.0, 0.0], 10, &filter))
            .unwrap();

        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|r| {
            r.metadata["price"].as_i64().unwrap() <= 50
        }));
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
                vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0], vec![0.5, 0.5, 0.0]],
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
                vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0], vec![0.5, 0.5, 0.0]],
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
                    vec![1.0, 0.0, 0.0],  // closest to query vector
                    vec![0.0, 1.0, 0.0],  // far from query vector
                    vec![0.8, 0.2, 0.0],  // somewhat close to query vector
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
        assert!(both_rank <= 1, "expected 'both' in top 2, got rank {}", both_rank);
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
                vec!["unrelated document".into(), "quantum computing research".into()],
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
                c.upsert("a".into(), vec![1.0, 0.0, 0.0], HashMap::from([("color".into(), serde_json::json!("red"))]))?;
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
            let names = db.list_collections();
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
            .with_collection_mut("docs", |c| c.upsert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()))
            .unwrap();

        let again = late.create_collection(sample_config("docs"));
        assert!(matches!(again, Err(VexError::CollectionAlreadyExists(_))));

        let db = Database::open(&db_path).unwrap();
        let hits = db.with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 1)).unwrap();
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
            db.with_collection_mut("docs", |c| { c.delete("a")?; Ok(()) }).unwrap();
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
            let mut names = db.list_collections();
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
            let names = db.list_collections();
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
            db.with_collection_mut("docs", |c| c.upsert("a".into(), vec![1.0, 0.0, 0.0], HashMap::new()))
                .unwrap();
        }
        let db = Database::open(&db_path).unwrap();
        let hits = db.with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 1)).unwrap();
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
                c.upsert("a".into(), vec![1.0, 0.0, 0.0], HashMap::from([("v".into(), serde_json::json!(1))]))?;
                c.upsert("a".into(), vec![0.0, 1.0, 0.0], HashMap::from([("v".into(), serde_json::json!(2))]))?;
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

        let results = db.with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 1)).unwrap();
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
        let results = db.with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 1)).unwrap();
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

        let kw = db.with_collection("docs", |c| c.keyword_search("machine learning", 5)).unwrap();
        assert_eq!(kw[0].id, "ml");
        assert_eq!(kw[0].document.as_deref(), Some("machine learning basics"));

        let hy = db
            .with_collection("docs", |c| c.hybrid_query(&[1.0, 0.0, 0.0], "machine learning", 5, 0.5))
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
            let results = db.with_collection("docs", |c| c.query(&[1.0, 0.0, 0.0], 1)).unwrap();
            assert_eq!(results[0].document.as_deref(), Some("persisted document text"));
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
            db.with_collection_mut("docs", |c| c.upsert("plain".into(), vec![1.0, 0.0, 0.0], HashMap::new()))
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

    #[test]
    fn test_keyword_and_hybrid_hits_carry_their_metadata() {
        for kind in [IndexKind::Flat, IndexKind::Hnsw] {
            let db = make_db();
            db.create_collection(CollectionConfig::new("docs", 8).with_index(kind)).unwrap();
            let n = 600;
            db.with_collection_mut("docs", |c| {
                c.upsert_batch_with_docs(
                    (0..n).map(|i| format!("d{i}")).collect(),
                    (0..n).map(|i| (0..8).map(|j| ((i * 7 + j * 13) % 17) as f32 - 8.0).collect()).collect(),
                    (0..n).map(|i| HashMap::from([("n".to_string(), serde_json::json!(i))])).collect(),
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
                    assert_eq!(h.metadata.get("n"), Some(&serde_json::json!(n)), "{kind:?}: {}", h.id);
                }
            };
            check(&db.with_collection("docs", |c| c.keyword_search("topic3", 60)).unwrap());
            let q: Vec<f32> = (0..8).map(|j| j as f32).collect();
            check(&db.with_collection("docs", |c| c.hybrid_query(&q, "topic3", 60, 0.5)).unwrap());
        }
    }
}
