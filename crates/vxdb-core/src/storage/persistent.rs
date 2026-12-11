use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use rusqlite::{params, Connection};

use crate::error::{VexError, VexResult};
use crate::storage::mmap::MmapVectorStorage;
use crate::types::{Metadata, VectorData};

/// id, slot, metadata JSON, document.
pub type StoredRow = (String, u32, String, Option<String>);

/// Appends the vector at a slot to a buffer; `None` past the end. Open calls it
/// from several threads.
pub type ReadInto<'a> = dyn Fn(u32, &mut Vec<f32>) -> Option<()> + Sync + 'a;

/// An id the change log names, the `seq` of its latest change, and its row now
/// (slot, metadata JSON, document), or `None` once deleted.
pub type Change = (String, u64, Option<(u32, String, Option<String>)>);

/// id, slot, vector, metadata, document.
type StoredEntry = (String, u32, VectorData, Metadata, Option<String>);

/// A `vectors.vex` index as the u32 slot a saved graph records.
fn slot(i: usize) -> VexResult<u32> {
    u32::try_from(i).map_err(|_| VexError::Internal(format!("vector slot {i} is past u32")))
}

/// Per-collection persistent storage combining mmap vectors + SQLite metadata.
/// The SQLite Connection is wrapped in a Mutex for thread safety (Send + Sync).
/// Write a row. An upsert without a document keeps the stored one, as the
/// live keyword index does, so SQLite and the index always agree. Writes reuse
/// it through `prepare_cached`: compiling it and the log triggers once per row
/// cost 2.6 of the 5.1 us of CPU a bulk flat insert took (0.6.10, M4 mini,
/// Docker, 2026-12-09). SQLite recompiles a cached statement when another
/// connection changes the schema, so triggers a peer adds later still fire.
const UPSERT_ENTRY: &str =
    "INSERT INTO entries (id, vector_idx, metadata, document) VALUES (?1, ?2, ?3, ?4)
     ON CONFLICT(id) DO UPDATE SET vector_idx = excluded.vector_idx, metadata = excluded.metadata,
     document = COALESCE(excluded.document, entries.document)";

pub struct PersistentStorage {
    vectors: MmapVectorStorage,
    conn: Mutex<Connection>,
    base_path: PathBuf,
    /// SQLite's `data_version` at open, read before any row.
    opened_at: i64,
    /// `store.db` has the change log (table `changes` and its triggers).
    has_log: bool,
    /// Log rows this handle's own statements produced.
    writes: AtomicU64,
}

const LOG_TRIGGERS: &str = "SELECT count(*) FROM sqlite_master WHERE type = 'trigger'
     AND name IN ('vx_log_ins', 'vx_log_upd', 'vx_log_del')";

/// Every write to `entries`, by any process and any vxdb version, appends the
/// row's id to `changes`. SQLite serializes writers, so `seq` follows commit
/// order; truncation keeps the newest row, so a `seq` never comes twice (no
/// AUTOINCREMENT: its `sqlite_sequence` update cost each write a page). Open
/// reads only the ids changed since a snapshot's `seq`.
const LOG_SCHEMA: &str = "BEGIN IMMEDIATE;
     CREATE TABLE IF NOT EXISTS changes (seq INTEGER PRIMARY KEY, id TEXT NOT NULL);
     CREATE TRIGGER IF NOT EXISTS vx_log_ins AFTER INSERT ON entries
       BEGIN INSERT INTO changes (id) VALUES (new.id); END;
     CREATE TRIGGER IF NOT EXISTS vx_log_upd AFTER UPDATE ON entries
       BEGIN INSERT INTO changes (id) VALUES (new.id); END;
     CREATE TRIGGER IF NOT EXISTS vx_log_del AFTER DELETE ON entries
       BEGIN INSERT INTO changes (id) VALUES (old.id); END;
     COMMIT;";

/// Make sure `store.db` has the change log. A store another writer holds
/// opens without one (the next open tries again), as does a read-only store.
fn ensure_log(conn: &Connection) -> bool {
    let present = |c: &Connection| c.query_row(LOG_TRIGGERS, [], |r| r.get::<_, i64>(0));
    if present(conn).is_ok_and(|n| n == 3) {
        return true;
    }
    let _ = conn.busy_timeout(Duration::from_millis(50));
    let made = conn.execute_batch(LOG_SCHEMA).is_ok();
    if !made {
        let _ = conn.execute_batch("ROLLBACK");
    }
    let _ = conn.busy_timeout(Duration::from_secs(5));
    made && present(conn).is_ok_and(|n| n == 3)
}

/// The highest `seq` the log ever handed out, 0 before the first.
fn head(conn: &Connection) -> rusqlite::Result<u64> {
    let seq: Option<i64> = conn
        .prepare_cached("SELECT max(seq) FROM changes")?
        .query_row([], |r| r.get(0))?;
    Ok(seq.unwrap_or(0) as u64)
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
            has_log: ensure_log(&conn),
            vectors,
            conn: Mutex::new(conn),
            base_path: path.to_path_buf(),
            writes: AtomicU64::new(0),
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
            has_log: ensure_log(&conn),
            vectors,
            conn: Mutex::new(conn),
            base_path: path.to_path_buf(),
            writes: AtomicU64::new(0),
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
        conn.prepare_cached(UPSERT_ENTRY)
            .and_then(|mut s| s.execute(params![id, vector_idx as i64, meta_json, document]))
            .map_err(|e| VexError::Internal(e.to_string()))?;
        self.writes.fetch_add(1, Ordering::Relaxed);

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

        {
            let mut stmt = tx
                .prepare_cached(UPSERT_ENTRY)
                .map_err(|e| VexError::Internal(e.to_string()))?;
            for (i, (id, _, metadata, document)) in entries.iter().enumerate() {
                let meta_json = serde_json::to_string(metadata)?;
                stmt.execute(params![
                    id,
                    indices[i] as i64,
                    meta_json,
                    document.as_deref()
                ])
                .map_err(|e| VexError::Internal(e.to_string()))?;
            }
        }

        tx.commit().map_err(|e| VexError::Internal(e.to_string()))?;
        self.writes
            .fetch_add(entries.len() as u64, Ordering::Relaxed);
        indices.into_iter().map(slot).collect()
    }

    pub fn delete_entry(&self, id: &str) -> VexResult<bool> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| VexError::Internal(e.to_string()))?;
        let affected = conn
            .prepare_cached("DELETE FROM entries WHERE id = ?1")
            .and_then(|mut s| s.execute(params![id]))
            .map_err(|e| VexError::Internal(e.to_string()))?;
        self.writes.fetch_add(affected as u64, Ordering::Relaxed);
        Ok(affected > 0)
    }

    /// Every row as (id, slot, metadata JSON, document), without its vector.
    pub fn rows(&self) -> VexResult<Vec<StoredRow>> {
        Ok(self.rows_and_head()?.0)
    }

    /// `rows`, and the log's head as of the same read.
    pub fn rows_and_head(&self) -> VexResult<(Vec<StoredRow>, Option<u64>)> {
        let mut rows = Vec::new();
        let head = self.for_each_row(|id, slot, metadata, document| {
            rows.push((id.into(), slot, metadata.into(), document.map(Into::into)));
            Ok(())
        })?;
        Ok((rows, head))
    }

    /// Pass each row (id, slot, metadata JSON, document) to `f` as the query
    /// returns it, borrowed from SQLite, so open copies only the text it keeps.
    /// The connection stays locked: `f` must not call back into this storage.
    /// Returns the log's head as of the same read, `None` without a log.
    pub fn for_each_row(
        &self,
        mut f: impl FnMut(&str, u32, &str, Option<&str>) -> VexResult<()>,
    ) -> VexResult<Option<u64>> {
        let err = |e: rusqlite::Error| VexError::Internal(e.to_string());
        let not_text = |e: rusqlite::types::FromSqlError| VexError::Internal(e.to_string());
        let conn = self
            .conn
            .lock()
            .map_err(|e| VexError::Internal(e.to_string()))?;
        // One read transaction: the head and the rows come from one snapshot.
        let tx = conn.unchecked_transaction().map_err(err)?;
        let head = match self.has_log {
            true => Some(head(&tx).map_err(err)?),
            false => None,
        };
        let mut stmt = tx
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
        Ok(head)
    }

    /// Pass every stored (id, slot, vector, metadata, document) to `f`, reading
    /// one vector at a time. Returns the log's head as of the row read.
    pub fn for_each_entry(
        &self,
        mut f: impl FnMut(StoredEntry) -> VexResult<()>,
    ) -> VexResult<Option<u64>> {
        let (rows, head) = self.rows_and_head()?;
        // Map once, after the SELECT: a writer appends each vector before it
        // inserts the row, so this mapping covers every row just read.
        let mmap = self.vectors.map()?;
        for (id, slot, meta_json, document) in rows {
            let vector = self.vectors.read(&mmap, slot as usize)?;
            let metadata: Metadata = serde_json::from_str(&meta_json)?;
            f((id, slot, vector, metadata, document))?;
        }
        Ok(head)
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

    pub fn vectors(&self) -> &MmapVectorStorage {
        &self.vectors
    }

    /// Whether this handle can read the change log.
    pub fn has_log(&self) -> bool {
        self.has_log
    }

    /// Log rows this handle's own statements produced since it opened.
    pub fn writes(&self) -> u64 {
        self.writes.load(Ordering::Relaxed)
    }

    fn locked(&self) -> VexResult<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|e| VexError::Internal(e.to_string()))
    }

    /// The highest `seq` the log handed out, `None` without a log.
    pub fn log_head(&self) -> VexResult<Option<u64>> {
        if !self.has_log {
            return Ok(None);
        }
        let conn = self.locked()?;
        Ok(Some(
            head(&conn).map_err(|e| VexError::Internal(e.to_string()))?,
        ))
    }

    /// Whether some id changed more than once after `seq`. The log keeps each
    /// id's last row, not its history, so such changes don't replay exactly.
    pub fn rewrites_since(&self, seq: u64) -> VexResult<bool> {
        let conn = self.locked()?;
        conn.prepare_cached("SELECT count(*) > count(DISTINCT id) FROM changes WHERE seq > ?1")
            .and_then(|mut s| s.query_row(params![seq as i64], |r| r.get(0)))
            .map_err(|e| VexError::Internal(e.to_string()))
    }

    /// Make every commit so far durable. With `synchronous=NORMAL`, SQLite
    /// syncs its WAL only at checkpoints, so a crash can lose commits a
    /// snapshot stamped after them claims. Best effort: a store without a WAL
    /// file has nothing unsynced.
    pub fn sync_log(&self) {
        let wal = self.base_path.join("store.db-wal");
        if let Ok(f) = fs::OpenOptions::new().write(true).open(wal) {
            let _ = f.sync_data();
        }
    }

    /// The log's head and each id changed after `seq` with its row now, from
    /// one read. `None` when the log can't say: no log, `seq` truncated away or
    /// past the head, or more than `limit` ids changed.
    pub fn changes_since(&self, seq: u64, limit: usize) -> VexResult<Option<(u64, Vec<Change>)>> {
        if !self.has_log {
            return Ok(None);
        }
        let err = |e: rusqlite::Error| VexError::Internal(e.to_string());
        let conn = self.locked()?;
        let tx = conn.unchecked_transaction().map_err(err)?;
        let head = head(&tx).map_err(err)?;
        let oldest: Option<i64> = tx
            .query_row("SELECT min(seq) FROM changes", [], |r| r.get(0))
            .map_err(err)?;
        // Every seq above the floor is still in the log.
        let floor = oldest.map_or(head, |m| m as u64 - 1);
        if seq < floor || seq > head {
            return Ok(None);
        }
        let mut stmt = tx
            .prepare_cached(
                "SELECT c.id, c.s, e.vector_idx, e.metadata, e.document
                 FROM (SELECT id, max(seq) s FROM changes WHERE seq > ?1 GROUP BY id LIMIT ?2) c
                 LEFT JOIN entries e ON e.id = c.id",
            )
            .map_err(err)?;
        let lim = i64::try_from(limit.saturating_add(1)).unwrap_or(i64::MAX);
        let mut rows = stmt.query(params![seq as i64, lim]).map_err(err)?;
        let mut changes = Vec::new();
        while let Some(r) = rows.next().map_err(err)? {
            let at: Option<i64> = r.get(2).map_err(err)?;
            let row = match at {
                None => None,
                Some(at) => {
                    let at = usize::try_from(at)
                        .map_err(|_| VexError::Internal(format!("bad vector_idx {at}")))?;
                    Some((slot(at)?, r.get(3).map_err(err)?, r.get(4).map_err(err)?))
                }
            };
            changes.push((
                r.get(0).map_err(err)?,
                r.get::<_, i64>(1).map_err(err)? as u64,
                row,
            ));
        }
        if changes.len() > limit {
            return Ok(None);
        }
        Ok(Some((head, changes)))
    }

    /// Drop log rows at or below `upto`; snapshots older than that stop
    /// matching the log and open rebuilds from the rows.
    pub fn truncate_log(&self, upto: u64) -> VexResult<()> {
        if !self.has_log {
            return Ok(());
        }
        let conn = self.locked()?;
        // The newest row stays: `seq` is one past the largest left, so it
        // never hands out a number twice.
        conn.execute(
            "DELETE FROM changes WHERE seq <= ?1 AND seq < (SELECT max(seq) FROM changes)",
            params![upto as i64],
        )
        .map_err(|e| VexError::Internal(e.to_string()))?;
        Ok(())
    }

    /// Each (id, slot)'s metadata, only where the row still points at that
    /// slot, so it belongs to the vector a query scored; `None` otherwise.
    pub fn metadata_at(&self, keys: &[(&str, u32)]) -> VexResult<Vec<Option<Metadata>>> {
        self.metadata_where(keys.iter().map(|&(id, at)| (id, Some(at))))
    }

    /// Each id's metadata as stored now; `None` for an id with no row.
    pub fn metadata_of(&self, ids: &[&str]) -> VexResult<Vec<Option<Metadata>>> {
        self.metadata_where(ids.iter().map(|&id| (id, None)))
    }

    fn metadata_where<'a>(
        &self,
        keys: impl ExactSizeIterator<Item = (&'a str, Option<u32>)>,
    ) -> VexResult<Vec<Option<Metadata>>> {
        let err = |e: rusqlite::Error| VexError::Internal(e.to_string());
        let conn = self.locked()?;
        let tx = conn.unchecked_transaction().map_err(err)?;
        let mut stmt = tx
            .prepare_cached(
                "SELECT metadata FROM entries WHERE id = ?1 AND (?2 IS NULL OR vector_idx = ?2)",
            )
            .map_err(err)?;
        let mut out = Vec::with_capacity(keys.len());
        for (id, at) in keys {
            let mut rows = stmt.query(params![id, at.map(i64::from)]).map_err(err)?;
            out.push(match rows.next().map_err(err)? {
                None => None,
                Some(r) => Some(match r.get_ref(0).map_err(err)?.as_str() {
                    Ok("{}") => Metadata::new(),
                    Ok(json) => serde_json::from_str(json)?,
                    Err(e) => return Err(VexError::Internal(e.to_string())),
                }),
            });
        }
        Ok(out)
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
    fn none() -> Metadata {
        HashMap::new()
    }

    fn raw(path: &Path) -> Connection {
        Connection::open(path.join("store.db")).unwrap()
    }

    #[test]
    fn log_records_insert_update_delete() {
        let tmp = TempDir::new().unwrap();
        let mut store = PersistentStorage::create(&tmp.path().join("coll"), 2).unwrap();
        assert!(store.has_log());
        assert_eq!(store.log_head().unwrap(), Some(0));
        store.save_entry("a", &[1.0, 0.0], &none(), None).unwrap();
        store.save_entry("a", &[2.0, 0.0], &none(), None).unwrap();
        assert!(store.delete_entry("a").unwrap());
        let (head, changes) = store.changes_since(0, 10).unwrap().unwrap();
        assert_eq!(head, 3);
        assert_eq!(changes, vec![("a".to_string(), 3, None)]);
    }

    #[test]
    fn raw_sql_writes_are_logged() {
        // A 0.6.9 process writes through the same triggers.
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("coll");
        let mut store = PersistentStorage::create(&path, 2).unwrap();
        store.save_entry("a", &[1.0, 0.0], &none(), None).unwrap();
        let conn = raw(&path);
        conn.execute(
            "INSERT INTO entries (id, vector_idx, metadata, document) VALUES ('b', 0, '{}', NULL)",
            [],
        )
        .unwrap();
        conn.execute("DELETE FROM entries WHERE id = 'a'", [])
            .unwrap();
        let (head, mut changes) = store.changes_since(1, 10).unwrap().unwrap();
        changes.sort();
        assert_eq!(head, 3);
        assert_eq!(
            changes,
            vec![
                ("a".to_string(), 3, None),
                ("b".to_string(), 2, Some((0, "{}".to_string(), None))),
            ]
        );
    }

    #[test]
    fn changes_since_joins_current_rows() {
        let tmp = TempDir::new().unwrap();
        let mut store = PersistentStorage::create(&tmp.path().join("coll"), 2).unwrap();
        let red = HashMap::from([("c".into(), serde_json::json!("red"))]);
        store
            .save_entry("a", &[1.0, 0.0], &none(), Some("one"))
            .unwrap();
        store.save_entry("b", &[2.0, 0.0], &none(), None).unwrap();
        store.save_entry("a", &[3.0, 0.0], &red, None).unwrap();
        let (_, mut changes) = store.changes_since(0, 10).unwrap().unwrap();
        changes.sort();
        assert_eq!(
            changes,
            vec![
                (
                    "a".to_string(),
                    3,
                    Some((2, r#"{"c":"red"}"#.to_string(), Some("one".to_string())))
                ),
                ("b".to_string(), 2, Some((1, "{}".to_string(), None))),
            ]
        );
        // Only ids changed after the given seq.
        let (_, changes) = store.changes_since(2, 10).unwrap().unwrap();
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].0, "a");
    }

    #[test]
    fn truncated_seq_is_refused() {
        let tmp = TempDir::new().unwrap();
        let mut store = PersistentStorage::create(&tmp.path().join("coll"), 2).unwrap();
        for id in ["a", "b", "c"] {
            store.save_entry(id, &[1.0, 0.0], &none(), None).unwrap();
        }
        store.truncate_log(2).unwrap();
        assert!(store.changes_since(1, 10).unwrap().is_none());
        assert_eq!(store.changes_since(2, 10).unwrap().unwrap().1.len(), 1);
        assert!(store.changes_since(4, 10).unwrap().is_none());
        store.truncate_log(3).unwrap();
        assert_eq!(store.log_head().unwrap(), Some(3));
        assert_eq!(store.changes_since(3, 10).unwrap().unwrap(), (3, vec![]));
        // The head's own row stays, so seq 2 can still say what came after.
        assert_eq!(store.changes_since(2, 10).unwrap().unwrap().1.len(), 1);
        assert!(store.changes_since(1, 10).unwrap().is_none());
        store.save_entry("d", &[1.0, 0.0], &none(), None).unwrap();
        assert_eq!(store.changes_since(3, 10).unwrap().unwrap().0, 4);
    }

    #[test]
    fn limit_refuses_large_tails() {
        let tmp = TempDir::new().unwrap();
        let mut store = PersistentStorage::create(&tmp.path().join("coll"), 2).unwrap();
        for i in 0..5 {
            store
                .save_entry(&i.to_string(), &[1.0, 0.0], &none(), None)
                .unwrap();
        }
        assert!(store.changes_since(0, 4).unwrap().is_none());
        assert_eq!(store.changes_since(0, 5).unwrap().unwrap().1.len(), 5);
    }

    #[test]
    fn log_comes_back_after_removal_and_waits_out_a_busy_writer() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("coll");
        drop(PersistentStorage::create(&path, 2).unwrap());
        raw(&path)
            .execute_batch(
                "DROP TRIGGER vx_log_ins; DROP TRIGGER vx_log_upd; DROP TRIGGER vx_log_del;
                 DROP TABLE changes;",
            )
            .unwrap();
        assert!(PersistentStorage::open(&path).unwrap().has_log());

        // A store whose log can't be created right now opens without one.
        raw(&path)
            .execute_batch("DROP TRIGGER vx_log_ins; DROP TRIGGER vx_log_upd;")
            .unwrap();
        let writer = raw(&path);
        writer.execute_batch("BEGIN IMMEDIATE").unwrap();
        let store = PersistentStorage::open(&path).unwrap();
        assert!(!store.has_log());
        assert!(store.changes_since(0, 10).unwrap().is_none());
        assert_eq!(store.log_head().unwrap(), None);
        writer.execute_batch("ROLLBACK").unwrap();
    }

    #[test]
    fn writes_after_a_peer_adds_the_log_are_logged() {
        // A handle that wrote before the triggers existed reuses its prepared
        // statements; SQLite recompiles them once the schema changes.
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("coll");
        drop(PersistentStorage::create(&path, 2).unwrap());
        raw(&path)
            .execute_batch(
                "DROP TRIGGER vx_log_ins; DROP TRIGGER vx_log_upd; DROP TRIGGER vx_log_del;",
            )
            .unwrap();
        let writer = raw(&path);
        writer.execute_batch("BEGIN IMMEDIATE").unwrap();
        let mut old = PersistentStorage::open(&path).unwrap();
        writer.execute_batch("ROLLBACK").unwrap();
        assert!(!old.has_log());
        old.save_entry("a", &[1.0, 0.0], &none(), None).unwrap();
        old.save_batch(&[("b".into(), vec![1.0, 0.0], none(), None)])
            .unwrap();
        assert!(!old.delete_entry("missing").unwrap());

        let peer = PersistentStorage::open(&path).unwrap();
        assert!(peer.has_log());
        let head = peer.log_head().unwrap().unwrap();
        old.save_entry("c", &[1.0, 0.0], &none(), None).unwrap();
        old.save_batch(&[("d".into(), vec![1.0, 0.0], none(), None)])
            .unwrap();
        assert!(old.delete_entry("a").unwrap());
        let (_, changes) = peer.changes_since(head, 10).unwrap().unwrap();
        let mut ids: Vec<&str> = changes.iter().map(|c| c.0.as_str()).collect();
        ids.sort();
        assert_eq!(ids, ["a", "c", "d"]);
    }

    #[test]
    fn metadata_at_is_pinned_to_slot() {
        let tmp = TempDir::new().unwrap();
        let mut store = PersistentStorage::create(&tmp.path().join("coll"), 2).unwrap();
        let red = HashMap::from([("c".into(), serde_json::json!("red"))]);
        store.save_entry("a", &[1.0, 0.0], &none(), None).unwrap();
        store.save_entry("a", &[2.0, 0.0], &red, None).unwrap();
        let got = store.metadata_at(&[("a", 0), ("a", 1), ("b", 0)]).unwrap();
        assert_eq!(got, vec![None, Some(red), None]);
    }

    #[test]
    fn writes_count_own_rows() {
        let tmp = TempDir::new().unwrap();
        let mut store = PersistentStorage::create(&tmp.path().join("coll"), 2).unwrap();
        store.save_entry("a", &[1.0, 0.0], &none(), None).unwrap();
        let batch = vec![
            ("b".into(), vec![1.0, 0.0], none(), None),
            ("c".into(), vec![1.0, 0.0], none(), None),
        ];
        store.save_batch(&batch).unwrap();
        store.delete_entry("missing").unwrap();
        store.delete_entry("a").unwrap();
        assert_eq!(store.writes(), 4);
        assert_eq!(store.log_head().unwrap(), Some(4));
    }

    #[test]
    fn row_scan_reads_the_head_with_the_rows() {
        let tmp = TempDir::new().unwrap();
        let mut store = PersistentStorage::create(&tmp.path().join("coll"), 2).unwrap();
        store.save_entry("a", &[1.0, 0.0], &none(), None).unwrap();
        store.save_entry("b", &[1.0, 0.0], &none(), None).unwrap();
        let mut n = 0;
        let head = store
            .for_each_row(|_, _, _, _| {
                n += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!((n, head), (2, Some(2)));
    }

    #[test]
    fn private_map_reads_vectors_and_keeps_writes_private() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("coll");
        let mut store = PersistentStorage::create(&path, 2).unwrap();
        store.save_entry("a", &[1.0, 2.0], &none(), None).unwrap();
        let mut map = store.vectors().map_private().unwrap();
        let at = crate::storage::mmap::HEADER_SIZE;
        assert_eq!(&map[at..at + 4], &1.0f32.to_le_bytes());
        map[at..at + 4].copy_from_slice(&9.0f32.to_le_bytes());
        assert_eq!(store.vectors().get(0).unwrap(), vec![1.0, 2.0]);
    }
}
