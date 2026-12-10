//! `codes.vxc`: the 1-byte copy (see `int8`) of each `vectors.vex` slot, so
//! open maps the copies instead of encoding every vector. A slot's vector never
//! changes, so neither does its copy: the file only grows, like the vectors.
//!
//! Layout: 64-byte header (`VEXC`, dimension u32, count u32, the store's uid
//! in 16 bytes, then zeros), then `dimension` bytes per slot. The header fills
//! one cache line, so mapped rows of a dimension that's a multiple of 64 start
//! on one. The scales live in the graph snapshot.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use memmap2::{Mmap, MmapMut, MmapOptions};

use crate::distance::int8;
use crate::error::{VexError, VexResult};
use crate::storage::mmap::{open_lock, HEADER_SIZE};

pub const CODES: &str = "codes.vxc";
const MAGIC: [u8; 4] = *b"VEXC";
pub(crate) const HEADER: usize = 64;
/// Rows encoded per write, so a catch-up holds one block in memory.
const WRITE_ROWS: usize = 4096;

pub struct CodesFile {
    dim: usize,
    uid: [u8; 16],
    file: File,
    /// Sidecar `codes.vxc.lock`: a catch-up holds it, so two processes never
    /// append the same rows.
    lock: File,
}

impl CodesFile {
    /// Open `dir`'s `codes.vxc` for the store `uid`. A file another store
    /// wrote (a collection deleted and made again), one for another dimension
    /// or one this version can't read gives way to an empty one: a new inode,
    /// so mappings of the old file stay whole.
    pub fn open_or_create(dir: &Path, dim: usize, uid: [u8; 16]) -> VexResult<CodesFile> {
        let path = dir.join(CODES);
        let lock = open_lock(&path)?;
        lock.lock()?;
        let file = Self::open_mine(&path, dim, &uid);
        lock.unlock()?;
        Ok(CodesFile {
            dim,
            uid,
            file: file?,
            lock,
        })
    }

    fn open_mine(path: &Path, dim: usize, uid: &[u8; 16]) -> VexResult<File> {
        let open = || {
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
        };
        let mut file = open()?;
        match header(&file) {
            Ok(Some((d, _, u))) if d == dim && u == *uid => return Ok(file),
            Ok(None) => {}
            _ => {
                drop(file);
                std::fs::remove_file(path)?;
                file = open()?;
            }
        }
        write_header(&file, dim, uid, 0)?;
        Ok(file)
    }

    /// Rows on disk.
    pub fn count(&self) -> VexResult<usize> {
        Ok(header(&self.file)?.map_or(0, |(_, rows, _)| rows))
    }

    /// Encode and append the copies of slots from the file's count up to `to`
    /// (at most the vectors' own count), read from a mapping of `vectors.vex`.
    /// Returns the rows written.
    pub fn catch_up(&self, vectors: &Mmap, to: usize) -> VexResult<usize> {
        self.lock.lock()?;
        let written = self.catch_up_locked(vectors, to);
        self.lock.unlock()?;
        written
    }

    fn catch_up_locked(&self, vectors: &Mmap, to: usize) -> VexResult<usize> {
        let from = self.count()?;
        let row = self.dim * 4;
        let have = vectors
            .get(8..12)
            .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
        let to = to
            .min(have)
            .min(vectors.len().saturating_sub(HEADER_SIZE) / row.max(1));
        if to <= from {
            return Ok(0);
        }
        let mut f = &self.file;
        f.seek(SeekFrom::Start((HEADER + from * self.dim) as u64))?;
        let mut floats = vec![0f32; self.dim];
        let mut out = Vec::with_capacity(WRITE_ROWS.min(to - from) * self.dim);
        for start in (from..to).step_by(WRITE_ROWS) {
            out.clear();
            for slot in start..to.min(start + WRITE_ROWS) {
                let bytes = &vectors[HEADER_SIZE + slot * row..][..row];
                for (x, b) in floats.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *x = f32::from_le_bytes(*b);
                }
                let at = out.len();
                out.resize(at + self.dim, 0i8);
                // The bytes don't depend on the norm; only the scale does.
                int8::encode(&floats, 1.0, &mut out[at..]);
            }
            // SAFETY: i8 and u8 share size and alignment.
            let raw = unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), out.len()) };
            f.write_all(raw)?;
        }
        // The rows first, durable, then the count that admits them: a count
        // that outlives its rows after a crash would map zeros as copies.
        self.file.sync_data()?;
        write_header(&self.file, self.dim, &self.uid, to)?;
        Ok(to - from)
    }

    /// A private (copy-on-write) mapping of the whole file; pair it with a
    /// [`Self::count`] read before mapping.
    pub fn map_private(&self) -> VexResult<MmapMut> {
        Ok(unsafe { MmapOptions::new().map_copy(&self.file)? })
    }
}

/// `(dimension, rows, store uid)` from `file`'s header; `None` for an empty
/// file. Rows stop at the file's end, should the count run past it.
fn header(file: &File) -> VexResult<Option<(usize, usize, [u8; 16])>> {
    let len = file.metadata()?.len() as usize;
    if len == 0 {
        return Ok(None);
    }
    let mut h = [0u8; HEADER];
    let mut f = file;
    f.seek(SeekFrom::Start(0))?;
    f.read_exact(&mut h)?;
    if h[..4] != MAGIC {
        return Err(VexError::Internal(format!("{CODES}: bad magic")));
    }
    let field = |at: usize| u32::from_le_bytes(h[at..at + 4].try_into().unwrap()) as usize;
    let dim = field(4);
    let rows = field(8).min((len - HEADER) / dim.max(1));
    Ok(Some((dim, rows, h[12..28].try_into().unwrap())))
}

fn write_header(file: &File, dim: usize, uid: &[u8; 16], rows: usize) -> VexResult<()> {
    let mut h = [0u8; HEADER];
    h[..4].copy_from_slice(&MAGIC);
    h[4..8].copy_from_slice(&(dim as u32).to_le_bytes());
    h[8..12].copy_from_slice(&(rows as u32).to_le_bytes());
    h[12..28].copy_from_slice(uid);
    let mut f = file;
    f.seek(SeekFrom::Start(0))?;
    f.write_all(&h)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::{int8, Metric};
    use crate::storage::mmap::MmapVectorStorage;
    use tempfile::TempDir;

    const UID: [u8; 16] = [9; 16];

    fn store(dir: &Path, n: usize, dim: usize) -> MmapVectorStorage {
        let mut s = MmapVectorStorage::create(&dir.join("vectors.vex"), dim).unwrap();
        let vs: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                (0..dim)
                    .map(|j| ((i * 7 + j * 3) % 11) as f32 - 5.0)
                    .collect()
            })
            .collect();
        s.append_batch(&vs).unwrap();
        s
    }

    /// Every row of `codes.vxc` is the copy of its `vectors.vex` slot.
    fn assert_rows(dir: &Path, s: &MmapVectorStorage, n: usize) {
        let dim = s.dimension();
        let bytes = std::fs::read(dir.join(CODES)).unwrap();
        assert_eq!(bytes.len(), HEADER + n * dim);
        for slot in 0..n {
            let v = s.get(slot).unwrap();
            let mut want = vec![0i8; dim];
            int8::encode(&v, Metric::Cosine.norm_factor(&v), &mut want);
            let row = &bytes[HEADER + slot * dim..][..dim];
            let got: Vec<i8> = row.iter().map(|&b| b as i8).collect();
            assert_eq!(got, want, "slot {slot}");
        }
    }

    #[test]
    fn catch_up_encodes_each_slot_once() {
        let tmp = TempDir::new().unwrap();
        let s = store(tmp.path(), 7, 5);
        let codes = CodesFile::open_or_create(tmp.path(), 5, UID).unwrap();
        assert_eq!(codes.count().unwrap(), 0);
        let map = s.map().unwrap();
        assert_eq!(codes.catch_up(&map, 7).unwrap(), 7);
        // Past the vectors' count: nothing left to encode.
        assert_eq!(codes.catch_up(&map, 100).unwrap(), 0);
        assert_eq!(codes.count().unwrap(), 7);
        assert_rows(tmp.path(), &s, 7);
    }

    #[test]
    fn mapped_rows_start_on_cache_lines() {
        // A walk reads whole rows: a row that starts mid-line spans one line
        // more than it needs, and prefetching misses it.
        let tmp = TempDir::new().unwrap();
        let s = store(tmp.path(), 3, 768);
        let codes = CodesFile::open_or_create(tmp.path(), 768, UID).unwrap();
        codes.catch_up(&s.map().unwrap(), 3).unwrap();
        let map = codes.map_private().unwrap();
        for slot in 0..3 {
            assert_eq!(
                (map.as_ptr() as usize + HEADER + slot * 768) % 64,
                0,
                "slot {slot}"
            );
        }
    }

    #[test]
    fn two_handles_catch_up_without_overlap() {
        let tmp = TempDir::new().unwrap();
        let s = store(tmp.path(), 9, 4);
        let a = CodesFile::open_or_create(tmp.path(), 4, UID).unwrap();
        let b = CodesFile::open_or_create(tmp.path(), 4, UID).unwrap();
        let map = s.map().unwrap();
        assert_eq!(a.catch_up(&map, 5).unwrap(), 5);
        assert_eq!(b.catch_up(&map, 9).unwrap(), 4);
        assert_eq!(a.count().unwrap(), 9);
        assert_rows(tmp.path(), &s, 9);
    }

    #[test]
    fn another_stores_file_gives_way() {
        // A collection deleted and made again keeps its path but not its uid:
        // copies the old store wrote, or a stale handle appends, aren't its.
        let tmp = TempDir::new().unwrap();
        let s = store(tmp.path(), 6, 4);
        let map = s.map().unwrap();
        let old = CodesFile::open_or_create(tmp.path(), 4, [1; 16]).unwrap();
        assert_eq!(old.catch_up(&map, 3).unwrap(), 3);
        let new = CodesFile::open_or_create(tmp.path(), 4, [2; 16]).unwrap();
        assert_eq!(new.count().unwrap(), 0);
        assert_eq!(old.catch_up(&map, 6).unwrap(), 3);
        let again = CodesFile::open_or_create(tmp.path(), 4, [2; 16]).unwrap();
        assert_eq!(again.count().unwrap(), 0);
        // A torn header, or another dimension, gives way the same.
        std::fs::write(tmp.path().join(CODES), b"VEX").unwrap();
        for dim in [4, 5] {
            let codes = CodesFile::open_or_create(tmp.path(), dim, [2; 16]).unwrap();
            assert_eq!(codes.count().unwrap(), 0, "dimension {dim}");
        }
    }
}
