use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{params, Connection};

use crate::error::{VexError, VexResult};
use crate::storage::mmap::MmapVectorStorage;
use crate::types::{Metadata, VectorData};

/// id, slot, metadata JSON, document.
pub type StoredRow = (String, u32, String, Option<String>);

/// Appends the vector at a slot to a buffer; `None` past the end. Open calls it
/// from several threads.
pub type ReadInto<'a> = dyn Fn(u32, &mut Vec<f32>) -> Option<()> + Sync + 'a;

/// id, slot, vector, metadata, document.
type StoredEntry = (String, u32, VectorData, Metadata, Option<String>);

/// A `vectors.vex` index as the u32 slot a saved graph records.
fn slot(i: usize) -> VexResult<u32> {
    u32::try_from(i).map_err(|_| VexError::Internal(format!("vector slot {i} is past u32")))
}

/// Per-collection persistent storage combining mmap vectors + SQLite metadata.
/// The SQLite Connection is wrapped in a Mutex for thread safety (Send + Sync).
pub struct PersistentStorage {
    vectors: MmapVectorStorage,
    conn: Mutex<Connection>,
    base_path: PathBuf,
    /// SQLite's `data_version` at open, read before any row.
    opened_at: i64,
}

/// A number SQLite changes when another connection commits to this store.
fn data_version(conn: &Connection) -> VexResult<i64> {
    conn.prepare_cached("PRAGMA data_version")
        .and_then(|mut s| s.query_row([], |r| r.get(0)))
        .map_err(|e| VexError::Internal(e.to_string()))
}

impl PersistentStorage {
    pub fn create(path: &Path, dimension: usize) -> VexResult<Self> {
        fs::create_dir_all(path)?;

        let vectors = MmapVectorStorage::create(&path.join("vectors.vex"), dimension)?;

        let conn = Connection::open(path.join("store.db"))
            .map_err(|e| VexError::Internal(e.to_string()))?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS entries (
                id TEXT PRIMARY KEY,
                vector_idx INTEGER NOT NULL,
                metadata TEXT NOT NULL,
                document TEXT
            );
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;",
        )
        .map_err(|e| VexError::Internal(e.to_string()))?;

        Ok(Self {
            opened_at: data_version(&conn)?,
            vectors,
            conn: Mutex::new(conn),
            base_path: path.to_path_buf(),
        })
    }

    pub fn open(path: &Path) -> VexResult<Self> {
        let vectors = MmapVectorStorage::open(&path.join("vectors.vex"))?;

        let conn = Connection::open(path.join("store.db"))
            .map_err(|e| VexError::Internal(e.to_string()))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;",
        )
        .map_err(|e| VexError::Internal(e.to_string()))?;

        Ok(Self {
            opened_at: data_version(&conn)?,
            vectors,
            conn: Mutex::new(conn),
            base_path: path.to_path_buf(),
        })
    }

    pub fn save_entry(
        &mut self,
        id: &str,
        vector: &[f32],
        metadata: &Metadata,
        document: Option<&str>,
    ) -> VexResult<u32> {
        let vector_idx = self.vectors.append(vector)?;
        let meta_json = serde_json::to_string(metadata)?;

        let conn = self
            .conn
            .lock()
            .map_err(|e| VexError::Internal(e.to_string()))?;
        conn.execute(
            "INSERT OR REPLACE INTO entries (id, vector_idx, metadata, document) VALUES (?1, ?2, ?3, ?4)",
            params![id, vector_idx as i64, meta_json, document],
        )
        .map_err(|e| VexError::Internal(e.to_string()))?;

        slot(vector_idx)
    }

    pub fn save_batch(
        &mut self,
        entries: &[(String, VectorData, Metadata, Option<String>)],
    ) -> VexResult<Vec<u32>> {
        let vectors: Vec<Vec<f32>> = entries.iter().map(|(_, v, _, _)| v.clone()).collect();
        let indices = self.vectors.append_batch(&vectors)?;

        let conn = self
            .conn
            .lock()
            .map_err(|e| VexError::Internal(e.to_string()))?;
        let tx = conn
            .unchecked_transaction()
            .map_err(|e| VexError::Internal(e.to_string()))?;

        for (i, (id, _, metadata, document)) in entries.iter().enumerate() {
            let meta_json = serde_json::to_string(metadata)?;
            tx.execute(
                "INSERT OR REPLACE INTO entries (id, vector_idx, metadata, document) VALUES (?1, ?2, ?3, ?4)",
                params![id, indices[i] as i64, meta_json, document.as_deref()],
            )
            .map_err(|e| VexError::Internal(e.to_string()))?;
        }

        tx.commit().map_err(|e| VexError::Internal(e.to_string()))?;
        indices.into_iter().map(slot).collect()
    }

    pub fn delete_entry(&self, id: &str) -> VexResult<bool> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| VexError::Internal(e.to_string()))?;
        let affected = conn
            .execute("DELETE FROM entries WHERE id = ?1", params![id])
            .map_err(|e| VexError::Internal(e.to_string()))?;
        Ok(affected > 0)
    }

    /// Every row as (id, slot, metadata JSON, document), without its vector.
    pub fn rows(&self) -> VexResult<Vec<StoredRow>> {
        let mut rows = Vec::new();
        self.for_each_row(|id, slot, metadata, document| {
            rows.push((id.into(), slot, metadata.into(), document.map(Into::into)));
            Ok(())
        })?;
        Ok(rows)
    }

    /// Pass each row (id, slot, metadata JSON, document) to `f` as the query
    /// returns it, borrowed from SQLite, so open copies only the text it keeps.
    /// The connection stays locked: `f` must not call back into this storage.
    pub fn for_each_row(
        &self,
        mut f: impl FnMut(&str, u32, &str, Option<&str>) -> VexResult<()>,
    ) -> VexResult<()> {
        let err = |e: rusqlite::Error| VexError::Internal(e.to_string());
        let not_text = |e: rusqlite::types::FromSqlError| VexError::Internal(e.to_string());
        let conn = self
            .conn
            .lock()
            .map_err(|e| VexError::Internal(e.to_string()))?;
        let mut stmt = conn
            .prepare("SELECT id, vector_idx, metadata, document FROM entries")
            .map_err(err)?;
        let mut rows = stmt.query([]).map_err(err)?;
        while let Some(row) = rows.next().map_err(err)? {
            let vector_idx: i64 = row.get(1).map_err(err)?;
            let at = usize::try_from(vector_idx)
                .map_err(|_| VexError::Internal(format!("bad vector_idx {vector_idx}")))?;
            let column = |i: usize| row.get_ref(i).map_err(err);
            f(
                column(0)?.as_str().map_err(not_text)?,
                slot(at)?,
                column(2)?.as_str().map_err(not_text)?,
                column(3)?.as_str_or_null().map_err(not_text)?,
            )?;
        }
        Ok(())
    }

    /// Pass every stored (id, slot, vector, metadata, document) to `f`, reading
    /// one vector at a time.
    pub fn for_each_entry(&self, mut f: impl FnMut(StoredEntry) -> VexResult<()>) -> VexResult<()> {
        let rows = self.rows()?;
        // Map once, after the SELECT: a writer appends each vector before it
        // inserts the row, so this mapping covers every row just read.
        let mmap = self.vectors.map()?;
        for (id, slot, meta_json, document) in rows {
            let vector = self.vectors.read(&mmap, slot as usize)?;
            let metadata: Metadata = serde_json::from_str(&meta_json)?;
            f((id, slot, vector, metadata, document))?;
        }
        Ok(())
    }

    /// Run `f` with a reader from slot to vector (`None` past the end). Call
    /// it after reading rows, so the mapping covers every row read.
    pub fn with_vector_reader<R>(&self, f: impl FnOnce(&ReadInto) -> R) -> VexResult<R> {
        let (mmap, vectors) = (self.vectors.map()?, &self.vectors);
        Ok(f(&|slot, out| {
            vectors.read_into(&mmap, slot as usize, out).ok()
        }))
    }

    #[cfg(test)]
    fn load_all(&self) -> VexResult<Vec<StoredEntry>> {
        let mut entries = Vec::new();
        self.for_each_entry(|e| {
            entries.push(e);
            Ok(())
        })?;
        Ok(entries)
    }

    /// Fetch document text for the given ids. Rows with a NULL document, and
    /// ids that are absent, are omitted from the returned map.
    pub fn get_documents(&self, ids: &[String]) -> VexResult<HashMap<String, String>> {
        let err = |e: rusqlite::Error| VexError::Internal(e.to_string());
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let conn = self
            .conn
            .lock()
            .map_err(|e| VexError::Internal(e.to_string()))?;
        // One read transaction, so every id comes from the same snapshot.
        let tx = conn.unchecked_transaction().map_err(err)?;
        let mut stmt = tx
            .prepare_cached("SELECT document FROM entries WHERE id = ?1 AND document IS NOT NULL")
            .map_err(err)?;
        let mut map = HashMap::with_capacity(ids.len());
        for id in ids {
            let mut rows = stmt.query([id]).map_err(err)?;
            if let Some(row) = rows.next().map_err(err)? {
                map.insert(id.clone(), row.get(0).map_err(err)?);
            }
        }
        Ok(map)
    }

    /// Whether this handle made every commit since it opened, so the rows it
    /// read at open plus its own writes are all there is.
    pub fn unchanged_since_open(&self) -> VexResult<bool> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| VexError::Internal(e.to_string()))?;
        Ok(data_version(&conn)? == self.opened_at)
    }

    pub fn path(&self) -> &Path {
        &self.base_path
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tempfile::TempDir;

    #[test]
    fn test_create_save_and_load() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("coll");

        {
            let mut store = PersistentStorage::create(&path, 3).unwrap();
            let meta = HashMap::from([("color".into(), serde_json::json!("red"))]);
            store
                .save_entry("a", &[1.0, 2.0, 3.0], &meta, Some("hello world"))
                .unwrap();
            store
                .save_entry("b", &[4.0, 5.0, 6.0], &HashMap::new(), None)
                .unwrap();
        }

        {
            let store = PersistentStorage::open(&path).unwrap();
            let entries = store.load_all().unwrap();
            assert_eq!(entries.len(), 2);

            let a = entries.iter().find(|(id, _, _, _, _)| id == "a").unwrap();
            assert_eq!(a.2, vec![1.0, 2.0, 3.0]);
            assert_eq!(a.3["color"], "red");
            assert_eq!(a.4.as_deref(), Some("hello world"));

            let b = entries.iter().find(|(id, _, _, _, _)| id == "b").unwrap();
            assert_eq!(b.2, vec![4.0, 5.0, 6.0]);
            assert!(b.4.is_none());
        }
    }

    #[test]
    fn test_upsert_overwrites_sqlite_row() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("coll");

        let mut store = PersistentStorage::create(&path, 2).unwrap();
        store
            .save_entry("a", &[1.0, 2.0], &HashMap::new(), None)
            .unwrap();
        store
            .save_entry("a", &[3.0, 4.0], &HashMap::new(), None)
            .unwrap();

        let entries = store.load_all().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].2, vec![3.0, 4.0]);
    }

    #[test]
    fn test_delete_entry() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("coll");

        let mut store = PersistentStorage::create(&path, 2).unwrap();
        store
            .save_entry("a", &[1.0, 2.0], &HashMap::new(), None)
            .unwrap();
        store
            .save_entry("b", &[3.0, 4.0], &HashMap::new(), None)
            .unwrap();

        assert!(store.delete_entry("a").unwrap());
        assert!(!store.delete_entry("a").unwrap());

        let entries = store.load_all().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].0, "b");
    }

    #[test]
    fn test_batch_save() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("coll");

        let mut store = PersistentStorage::create(&path, 2).unwrap();
        let batch = vec![
            ("a".into(), vec![1.0, 2.0], HashMap::new(), None),
            (
                "b".into(),
                vec![3.0, 4.0],
                HashMap::from([("k".into(), serde_json::json!("v"))]),
                Some("doc text".into()),
            ),
        ];
        store.save_batch(&batch).unwrap();

        let entries = store.load_all().unwrap();
        assert_eq!(entries.len(), 2);
    }

    #[test]
    fn test_save_returns_slots() {
        // The slot names the exact vector a row points at, so a saved graph
        // can tell which rows changed since it was written.
        let tmp = TempDir::new().unwrap();
        let mut store = PersistentStorage::create(&tmp.path().join("coll"), 2).unwrap();
        let e = HashMap::new();
        assert_eq!(store.save_entry("a", &[1.0, 0.0], &e, None).unwrap(), 0);
        assert_eq!(store.save_entry("b", &[2.0, 0.0], &e, None).unwrap(), 1);
        assert_eq!(store.save_entry("c", &[3.0, 0.0], &e, None).unwrap(), 2);
        let batch = vec![
            ("d".into(), vec![4.0, 0.0], HashMap::new(), None),
            ("e".into(), vec![5.0, 0.0], HashMap::new(), None),
        ];
        assert_eq!(store.save_batch(&batch).unwrap(), vec![3, 4]);
        assert_eq!(store.save_entry("a", &[6.0, 0.0], &e, None).unwrap(), 5);
        let mut a = None;
        store
            .for_each_entry(|(id, slot, v, _, _)| {
                if id == "a" {
                    a = Some((slot, v));
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(a, Some((5, vec![6.0, 0.0])));
    }

    #[test]
    fn test_unchanged_since_open_tracks_other_connections() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("coll");
        let none = HashMap::new();
        let mut a = PersistentStorage::create(&path, 2).unwrap();
        // Own commits, enough to pass SQLite's 1,000-page checkpoint 4 times.
        let big = HashMap::from([("k".into(), serde_json::json!("x".repeat(4000)))]);
        for i in 0..4 {
            let batch: Vec<_> = (0..1000)
                .map(|j| (format!("{i}-{j}"), vec![1.0, 0.0], big.clone(), None))
                .collect();
            a.save_batch(&batch).unwrap();
        }
        a.delete_entry("0-0").unwrap();
        assert!(a.unchanged_since_open().unwrap());

        // Another connection that reads and closes changes nothing.
        let mut b = PersistentStorage::open(&path).unwrap();
        assert_eq!(b.rows().unwrap().len(), 3999);
        drop(PersistentStorage::open(&path).unwrap());
        assert!(a.unchanged_since_open().unwrap());
        assert!(b.unchanged_since_open().unwrap());

        // A commit counts from open, even when it lands before the first check.
        let c = PersistentStorage::open(&path).unwrap();
        b.save_entry("x", &[1.0, 0.0], &none, None).unwrap();
        assert!(!a.unchanged_since_open().unwrap());
        assert!(!c.unchanged_since_open().unwrap());
        assert!(b.unchanged_since_open().unwrap());
        // It stays changed: this handle never learns what the commit held.
        assert!(!a.unchanged_since_open().unwrap());
    }

    #[test]
    fn test_get_documents_batch() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("coll");

        let mut store = PersistentStorage::create(&path, 2).unwrap();
        store
            .save_entry("a", &[1.0, 2.0], &HashMap::new(), Some("doc a"))
            .unwrap();
        store
            .save_entry("b", &[3.0, 4.0], &HashMap::new(), None)
            .unwrap();
        store
            .save_entry("c", &[5.0, 6.0], &HashMap::new(), Some("doc c"))
            .unwrap();

        let docs = store
            .get_documents(&["a".to_string(), "b".to_string(), "missing".to_string()])
            .unwrap();

        assert_eq!(docs.get("a").map(String::as_str), Some("doc a"));
        assert!(!docs.contains_key("b")); // NULL document omitted
        assert!(!docs.contains_key("missing")); // absent id omitted
        assert_eq!(docs.len(), 1);
    }

    #[test]
    fn test_get_documents_beyond_sqlite_variable_limit() {
        // 40,000 ids is past SQLite's 32,766 bound parameters per statement.
        let tmp = TempDir::new().unwrap();
        let mut store = PersistentStorage::create(&tmp.path().join("coll"), 2).unwrap();
        let ids: Vec<String> = (0..40_000).map(|i| i.to_string()).collect();
        let batch: Vec<_> = ids
            .iter()
            .map(|id| {
                (
                    id.clone(),
                    vec![0.0, 0.0],
                    HashMap::new(),
                    Some(format!("doc {id}")),
                )
            })
            .collect();
        store.save_batch(&batch).unwrap();

        let docs = store.get_documents(&ids).unwrap();

        assert_eq!(docs.len(), 40_000);
        assert_eq!(docs["0"], "doc 0");
        assert_eq!(docs["39999"], "doc 39999");
    }
}
