//! `index.vxs`: a saved index, so open can load a graph instead of rebuilding
//! it. A cache only: SQLite and `vectors.vex` stay the source of truth, and any
//! doubt about this file means rebuild. Little-endian layout:
//!
//! header (128 B), section table (count x 24 B: kind u32, flags u32, offset u64,
//! length u64), sections (each starting on a 64-byte boundary), trailer
//! (`TRAILER` + the file length u64, the last 16 bytes).

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use memmap2::Mmap;

pub const MAGIC: [u8; 8] = *b"VXSNAP\0\0";
pub const VERSION: u32 = 1;
pub const TRAILER: [u8; 8] = *b"VXSNEND\0";
/// The HNSW graph.
pub const GRAPH: &str = "index.vxs";
/// The keyword index, saved on its own budget so a graph save doesn't
/// rewrite it.
pub const TEXT: &str = "text.vxs";
/// Map store files instead of copying them: where a save can rename a new
/// file over one another process maps, and the bytes on disk are the values in
/// memory. Elsewhere (Windows, big-endian) open copies, as up to 0.6.9.
pub const MAP_FILES: bool = cfg!(all(unix, target_endian = "little"));
const HEADER_LEN: usize = 128;
const ENTRY_LEN: usize = 24;
const ALIGN: usize = 64;

/// Section kinds. Readers skip kinds they don't know.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectionKind {
    Slots = 1,
    Ids = 2,
    Levels = 3,
    Deleted = 4,
    Free = 5,
    Graph = 6,
    Links0 = 7,
    LinksUp = 8,
    Norms = 9,
    // The keyword index (`hybrid::Bm25Index`), flat and HNSW collections.
    Bm25Terms = 10,
    Bm25Postings = 11,
    Bm25DocTerms = 12,
    Bm25Docs = 13,
    Bm25Ids = 14,
    Bm25Free = 15,
    Bm25Counts = 16,
    /// Open-addressing table from id hash to node (`index::ids::IdMap`).
    IdTable = 17,
    /// Each node's 1-byte copy scale, beside `codes.vxc`.
    Scales = 18,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Header {
    pub index_kind: u8,
    pub metric: u8,
    pub dimension: u32,
    pub node_count: u64,
    pub store_uid: [u8; 16],
    /// Store state this snapshot covers; zeros = unknown.
    pub stamp: [u64; 3],
    pub m: u32,
    pub m_max0: u32,
    pub ef_construction: u32,
    pub levels_drawn: u64,
    /// Nodes moved by upserts since the graph was last built fresh.
    pub moved_since_build: u64,
    /// The graph chose its links by the diversity heuristic (byte 14). 0.6.6
    /// to 0.6.11 left the byte 0, so their graphs keep the nearest rule until
    /// a rebuild and never mix the two.
    pub diverse: bool,
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

impl Header {
    fn to_bytes(&self, sections: u32) -> [u8; HEADER_LEN] {
        let mut b = [0u8; HEADER_LEN];
        b[0..8].copy_from_slice(&MAGIC);
        b[8..12].copy_from_slice(&VERSION.to_le_bytes());
        b[12] = self.index_kind;
        b[13] = self.metric;
        b[14] = self.diverse as u8;
        b[16..20].copy_from_slice(&self.dimension.to_le_bytes());
        b[20..24].copy_from_slice(&self.m.to_le_bytes());
        b[24..32].copy_from_slice(&self.node_count.to_le_bytes());
        b[32..48].copy_from_slice(&self.store_uid);
        for (i, s) in self.stamp.iter().enumerate() {
            b[48 + 8 * i..56 + 8 * i].copy_from_slice(&s.to_le_bytes());
        }
        b[72..76].copy_from_slice(&self.m_max0.to_le_bytes());
        b[76..80].copy_from_slice(&self.ef_construction.to_le_bytes());
        b[80..88].copy_from_slice(&self.levels_drawn.to_le_bytes());
        b[88..96].copy_from_slice(&self.moved_since_build.to_le_bytes());
        b[96..100].copy_from_slice(&sections.to_le_bytes());
        b
    }

    /// The header and the section count, if `b` starts with a version-1 header.
    fn from_bytes(b: &[u8]) -> Option<(Header, u32)> {
        if b.len() < HEADER_LEN || b[0..8] != MAGIC || u32_at(b, 8) != VERSION {
            return None;
        }
        let h = Header {
            index_kind: b[12],
            metric: b[13],
            dimension: u32_at(b, 16),
            m: u32_at(b, 20),
            node_count: u64_at(b, 24),
            store_uid: b[32..48].try_into().unwrap(),
            stamp: [u64_at(b, 48), u64_at(b, 56), u64_at(b, 64)],
            m_max0: u32_at(b, 72),
            ef_construction: u32_at(b, 76),
            levels_drawn: u64_at(b, 80),
            moved_since_build: u64_at(b, 88),
            diverse: b[14] == 1,
        };
        Some((h, u32_at(b, 96)))
    }
}

/// Write `dir/file` through a tmp file, fsync and rename, so a crash leaves
/// the old file or the new one, never half of one.
pub fn write(dir: &Path, file: &str, header: &Header, sections: &[(u32, &[u8])]) -> io::Result<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!("{file}.tmp-{}-{n}", std::process::id()));
    let written =
        write_file(&tmp, header, sections).and_then(|()| fs::rename(&tmp, dir.join(file)));
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written?;
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    Ok(())
}

fn write_file(path: &Path, header: &Header, sections: &[(u32, &[u8])]) -> io::Result<()> {
    let mut table = Vec::with_capacity(sections.len() * ENTRY_LEN);
    let mut pos = HEADER_LEN + sections.len() * ENTRY_LEN;
    for (kind, bytes) in sections {
        let start = pos.next_multiple_of(ALIGN);
        table.extend_from_slice(&kind.to_le_bytes());
        table.extend_from_slice(&0u32.to_le_bytes());
        table.extend_from_slice(&(start as u64).to_le_bytes());
        table.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        pos = start + bytes.len();
    }
    let total = pos + 16;

    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(&header.to_bytes(sections.len() as u32))?;
    w.write_all(&table)?;
    let mut pos = HEADER_LEN + table.len();
    for (_, bytes) in sections {
        let start = pos.next_multiple_of(ALIGN);
        w.write_all(&[0; ALIGN][..start - pos])?;
        w.write_all(bytes)?;
        pos = start + bytes.len();
    }
    w.write_all(&TRAILER)?;
    w.write_all(&(total as u64).to_le_bytes())?;
    w.into_inner().map_err(|e| e.into_error())?.sync_all()
}

/// A snapshot's bytes: mapped, or read into memory where mapping isn't used.
pub enum Bytes {
    Owned(Vec<u8>),
    Mapped(Mmap),
}

impl Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Owned(v) => v,
            Bytes::Mapped(m) => m,
        }
    }
}

pub struct Snapshot {
    pub header: Header,
    buf: Arc<Bytes>,
    sections: Vec<(u32, Range<usize>)>,
}

impl Snapshot {
    /// The snapshot `dir/file`, or `None` if it's missing or structurally bad.
    pub fn read(dir: &Path, file: &str) -> Option<Snapshot> {
        Self::read_with(dir, file, MAP_FILES)
    }

    /// `read`, mapping the file or copying it into memory.
    pub fn read_with(dir: &Path, file: &str, map: bool) -> Option<Snapshot> {
        let path = dir.join(file);
        let buf = if map {
            let f = File::open(path).ok()?;
            // SAFETY: a save writes a whole new file under a tmp name and
            // renames it in; nothing writes into a snapshot in place, so the
            // mapped bytes never change. Indexes still bounds-check every read.
            Bytes::Mapped(unsafe { Mmap::map(&f) }.ok()?)
        } else {
            Bytes::Owned(fs::read(path).ok()?)
        };
        let n = buf.len();
        if n < HEADER_LEN + 16 || buf[n - 16..n - 8] != TRAILER || u64_at(&buf, n - 8) != n as u64 {
            return None;
        }
        let (header, count) = Header::from_bytes(&buf)?;
        let body_end = n - 16;
        let table_end = HEADER_LEN.checked_add((count as usize).checked_mul(ENTRY_LEN)?)?;
        if table_end > body_end {
            return None;
        }
        let mut sections = Vec::with_capacity(count as usize);
        for e in buf[HEADER_LEN..table_end].as_chunks::<ENTRY_LEN>().0 {
            let start = usize::try_from(u64_at(e, 8)).ok()?;
            let end = start.checked_add(usize::try_from(u64_at(e, 16)).ok()?)?;
            if start < table_end || end > body_end {
                return None;
            }
            sections.push((u32_at(e, 0), start..end));
        }
        Some(Snapshot {
            header,
            buf: Arc::new(buf),
            sections,
        })
    }

    pub fn section(&self, kind: u32) -> Option<&[u8]> {
        self.section_range(kind).map(|r| &self.buf[r])
    }

    fn section_range(&self, kind: u32) -> Option<Range<usize>> {
        self.sections
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, r)| r.clone())
    }

    /// A section as a range of bytes an index can keep using after load.
    pub fn section_at(&self, kind: u32) -> Option<(Arc<Bytes>, Range<usize>)> {
        self.section_range(kind).map(|r| (self.buf.clone(), r))
    }

    /// The header of `dir/file`, reading only its first and last bytes.
    pub fn header_only(dir: &Path, file: &str) -> Option<Header> {
        let mut f = File::open(dir.join(file)).ok()?;
        let n = f.metadata().ok()?.len();
        if n < (HEADER_LEN + 16) as u64 {
            return None;
        }
        let mut head = [0u8; HEADER_LEN];
        f.read_exact(&mut head).ok()?;
        let mut tail = [0u8; 16];
        f.seek(SeekFrom::Start(n - 16)).ok()?;
        f.read_exact(&mut tail).ok()?;
        if tail[..8] != TRAILER || u64_at(&tail, 8) != n {
            return None;
        }
        Header::from_bytes(&head).map(|(h, _)| h)
    }
}

/// Little-endian u32s, or `None` if the length isn't a multiple of 4.
pub fn u32s(b: &[u8]) -> Option<Vec<u32>> {
    let (words, rest) = b.as_chunks::<4>();
    rest.is_empty()
        .then(|| words.iter().map(|w| u32::from_le_bytes(*w)).collect())
}

/// Little-endian f32s, or `None` if the length isn't a multiple of 4.
pub fn f32s(b: &[u8]) -> Option<Vec<f32>> {
    let (words, rest) = b.as_chunks::<4>();
    rest.is_empty()
        .then(|| words.iter().map(|w| f32::from_le_bytes(*w)).collect())
}

pub fn le_bytes_u32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn le_bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Delete tmp files a crashed writer left, once they're a minute old.
pub fn remove_stale_tmp(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let cutoff = SystemTime::now() - Duration::from_secs(60);
    for e in entries.flatten() {
        let stale = e
            .metadata()
            .and_then(|m| m.modified())
            .is_ok_and(|t| t < cutoff);
        let name = e.file_name();
        let name = name.to_string_lossy();
        let tmp = [GRAPH, TEXT]
            .iter()
            .any(|f| name.strip_prefix(f).is_some_and(|r| r.starts_with(".tmp-")));
        if stale && tmp {
            let _ = fs::remove_file(e.path());
        }
    }
}

/// Delete both snapshots.
pub fn remove(dir: &Path) {
    for file in [GRAPH, TEXT] {
        let _ = fs::remove_file(dir.join(file));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};
    use tempfile::TempDir;

    fn header() -> Header {
        Header {
            index_kind: 1,
            metric: 2,
            dimension: 768,
            node_count: 3,
            store_uid: [7; 16],
            stamp: [0; 3],
            m: 16,
            m_max0: 32,
            ef_construction: 200,
            levels_drawn: 3,
            moved_since_build: 1,
            diverse: true,
        }
    }

    #[test]
    fn mapped_and_copied_reads_agree() {
        let tmp = TempDir::new().unwrap();
        let slots = le_bytes_u32(&[5, 6, u32::MAX]);
        write(
            tmp.path(),
            GRAPH,
            &header(),
            &[(SectionKind::Slots as u32, &slots[..])],
        )
        .unwrap();
        let (a, b) = (
            Snapshot::read_with(tmp.path(), GRAPH, true).unwrap(),
            Snapshot::read_with(tmp.path(), GRAPH, false).unwrap(),
        );
        assert_eq!(a.header, b.header);
        assert_eq!(a.section(1), b.section(1));
        let (bytes, r) = a.section_at(1).unwrap();
        assert_eq!(&bytes[r], &slots[..]);
        assert_eq!(Snapshot::header_only(tmp.path(), GRAPH), Some(header()));
        let path = tmp.path().join(GRAPH);
        let mut raw = fs::read(&path).unwrap();
        let n = raw.len();
        raw[n - 1] ^= 1;
        fs::write(&path, raw).unwrap();
        assert_eq!(Snapshot::header_only(tmp.path(), GRAPH), None);
        assert!(Snapshot::read_with(tmp.path(), GRAPH, true).is_none());
        assert_eq!(Snapshot::header_only(tmp.path(), TEXT), None);
    }

    #[test]
    fn round_trip() {
        let tmp = TempDir::new().unwrap();
        let slots = le_bytes_u32(&[5, 6, u32::MAX]);
        let norms = le_bytes_f32(&[1.5, -0.0, f32::MAX]);
        let sections = [
            (SectionKind::Slots as u32, &slots[..]),
            (SectionKind::Levels as u32, &[0u8, 1, 0][..]),
            (SectionKind::Norms as u32, &norms[..]),
        ];
        write(tmp.path(), GRAPH, &header(), &sections).unwrap();

        let s = Snapshot::read(tmp.path(), GRAPH).unwrap();
        assert_eq!(s.header, header());
        assert_eq!(
            u32s(s.section(SectionKind::Slots as u32).unwrap()),
            Some(vec![5, 6, u32::MAX])
        );
        assert_eq!(
            s.section(SectionKind::Levels as u32),
            Some(&[0u8, 1, 0][..])
        );
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(
            bits(f32s(s.section(SectionKind::Norms as u32).unwrap()).unwrap()),
            bits(vec![1.5, -0.0, f32::MAX])
        );
        assert_eq!(s.section(SectionKind::Graph as u32), None);
        assert!(
            s.sections.iter().all(|(_, r)| r.start % 64 == 0),
            "{:?}",
            s.sections
        );
        let file = std::fs::read(tmp.path().join("index.vxs")).unwrap();
        assert_eq!(file[file.len() - 16..file.len() - 8], TRAILER);
        assert_eq!((u32s(&[1, 2, 3]), f32s(&[1])), (None, None));
    }

    #[test]
    fn unknown_section_ignored() {
        let tmp = TempDir::new().unwrap();
        let free = le_bytes_u32(&[2]);
        write(
            tmp.path(),
            GRAPH,
            &header(),
            &[(99, &b"future"[..]), (SectionKind::Free as u32, &free[..])],
        )
        .unwrap();
        let s = Snapshot::read(tmp.path(), GRAPH).unwrap();
        assert_eq!(s.section(99), Some(&b"future"[..]));
        assert_eq!(
            u32s(s.section(SectionKind::Free as u32).unwrap()),
            Some(vec![2])
        );
    }

    #[test]
    fn rejects_damage() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("index.vxs");
        write(
            tmp.path(),
            GRAPH,
            &header(),
            &[(SectionKind::Levels as u32, &[0u8, 1, 0][..])],
        )
        .unwrap();
        let good = std::fs::read(&path).unwrap();
        let n = good.len();
        let damaged = |f: &dyn Fn(&mut Vec<u8>)| {
            let mut b = good.clone();
            f(&mut b);
            std::fs::write(&path, &b).unwrap();
            Snapshot::read(tmp.path(), GRAPH)
        };
        assert!(damaged(&|_| {}).is_some(), "the undamaged file reads");
        assert!(
            damaged(&|b| b.truncate(n - 1)).is_none(),
            "truncated by a byte"
        );
        assert!(damaged(&|b| b[0] ^= 1).is_none(), "wrong magic");
        assert!(
            damaged(&|b| b[8..12].copy_from_slice(&2u32.to_le_bytes())).is_none(),
            "version 2"
        );
        assert!(
            damaged(&|b| b[n - 16..].fill(0)).is_none(),
            "trailer zeroed"
        );
        let len_field = HEADER_LEN + 16;
        assert!(
            damaged(&|b| b[len_field..len_field + 8].copy_from_slice(&(n as u64).to_le_bytes()))
                .is_none(),
            "section past the end"
        );
    }

    #[test]
    fn stale_tmp_removed() {
        let tmp = TempDir::new().unwrap();
        let (old, new) = (
            tmp.path().join("index.vxs.tmp-1-0"),
            tmp.path().join("index.vxs.tmp-1-1"),
        );
        std::fs::write(&old, b"x").unwrap();
        std::fs::write(&new, b"y").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&old)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(120))
            .unwrap();
        remove_stale_tmp(tmp.path());
        assert!(!old.exists() && new.exists());
    }

    #[test]
    fn atomic_replace() {
        let tmp = TempDir::new().unwrap();
        write(tmp.path(), GRAPH, &header(), &[]).unwrap();
        let h2 = Header {
            node_count: 9,
            ..header()
        };
        write(tmp.path(), GRAPH, &h2, &[]).unwrap();
        let names: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["index.vxs"]);
        assert_eq!(Snapshot::read(tmp.path(), GRAPH).unwrap().header, h2);
        remove(tmp.path());
        assert!(Snapshot::read(tmp.path(), GRAPH).is_none());
    }

    #[test]
    fn rule_byte_reads_zero_as_nearest() {
        // 0.6.6 to 0.6.11 left byte 14 zero: their graphs read as the nearest rule.
        let mut b = header().to_bytes(0);
        assert_eq!(b[14], 1);
        b[14] = 0;
        assert!(!Header::from_bytes(&b).unwrap().0.diverse);
    }
}
