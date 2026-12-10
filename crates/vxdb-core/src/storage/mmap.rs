use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use memmap2::{Mmap, MmapMut, MmapOptions};

use crate::error::{VexError, VexResult};

pub(crate) const HEADER_SIZE: usize = 16; // 4 bytes magic + 4 bytes dimension + 4 bytes count + 4 bytes reserved
const MAGIC: [u8; 4] = *b"VEXV";

/// Memory-mapped vector storage.
/// File layout: [HEADER (16 bytes)] [vector_0: dim*f32] [vector_1: dim*f32] ...
pub struct MmapVectorStorage {
    path: PathBuf,
    dimension: usize,
    count: usize,
    file: File,
    /// Sidecar `vectors.vex.lock`. Appends hold it so processes sharing a
    /// store never write into the same slot.
    lock: File,
}

impl MmapVectorStorage {
    pub fn create(path: &Path, dimension: usize) -> VexResult<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;

        let mut header = [0u8; HEADER_SIZE];
        header[0..4].copy_from_slice(&MAGIC);
        header[4..8].copy_from_slice(&(dimension as u32).to_le_bytes());
        header[8..12].copy_from_slice(&0u32.to_le_bytes());
        file.write_all(&header)?;
        file.flush()?;

        Ok(Self {
            path: path.to_path_buf(),
            dimension,
            count: 0,
            file,
            lock: open_lock(path)?,
        })
    }

    pub fn open(path: &Path) -> VexResult<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let lock = open_lock(path)?;

        // Map and read the header under the append lock. The mapping shares the
        // header with the file, so an append between the two would show a count
        // past the end of this mapping and fail a healthy file as truncated.
        lock.lock_shared()?;
        let header = Self::read_header(&file);
        lock.unlock()?;
        let (dimension, count) = header?;

        Ok(Self {
            path: path.to_path_buf(),
            dimension,
            count,
            file,
            lock,
        })
    }

    fn read_header(file: &File) -> VexResult<(usize, usize)> {
        let mmap = unsafe { Mmap::map(file)? };
        if mmap.len() < HEADER_SIZE {
            return Err(VexError::Internal("file too small for header".into()));
        }
        if mmap[0..4] != MAGIC {
            return Err(VexError::Internal("invalid magic bytes".into()));
        }

        let dimension = u32::from_le_bytes(mmap[4..8].try_into().unwrap()) as usize;
        let count = u32::from_le_bytes(mmap[8..12].try_into().unwrap()) as usize;

        let expected_size = HEADER_SIZE + count * dimension * 4;
        if mmap.len() < expected_size {
            return Err(VexError::Internal("file truncated".into()));
        }
        Ok((dimension, count))
    }

    fn vector_byte_size(&self) -> usize {
        self.dimension * std::mem::size_of::<f32>()
    }

    fn vector_offset(&self, index: usize) -> usize {
        HEADER_SIZE + index * self.vector_byte_size()
    }

    pub fn append(&mut self, vector: &[f32]) -> VexResult<usize> {
        Ok(self.append_batch(&[vector.to_vec()])?[0])
    }

    pub fn append_batch(&mut self, vectors: &[Vec<f32>]) -> VexResult<Vec<usize>> {
        if vectors.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(v) = vectors.iter().find(|v| v.len() != self.dimension) {
            return Err(VexError::DimensionMismatch {
                expected: self.dimension,
                got: v.len(),
            });
        }

        // Another process may have appended since this handle opened: start from
        // the on-disk count, under the lock, so slots are never reused and the
        // file only grows (shrinking it under a reader's mapping is SIGBUS).
        self.lock.lock()?;
        let result = self.disk_count().and_then(|count| {
            self.count = count;
            self.append_locked(vectors)
        });
        self.lock.unlock()?;
        result
    }

    fn append_locked(&mut self, vectors: &[Vec<f32>]) -> VexResult<Vec<usize>> {
        let vbs = self.vector_byte_size();
        let start_offset = self.vector_offset(self.count);

        self.file
            .set_len((start_offset + vectors.len() * vbs) as u64)?;
        let mut mmap = unsafe { MmapMut::map_mut(&self.file)? };

        for (i, v) in vectors.iter().enumerate() {
            let byte_data: &[u8] =
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, vbs) };
            let off = start_offset + i * vbs;
            mmap[off..off + vbs].copy_from_slice(byte_data);
        }

        let indices = (self.count..self.count + vectors.len()).collect();
        self.count += vectors.len();
        mmap[8..12].copy_from_slice(&(self.count as u32).to_le_bytes());
        mmap.flush()?;

        Ok(indices)
    }

    fn disk_count(&self) -> VexResult<usize> {
        let mut header = [0u8; HEADER_SIZE];
        let mut f = &self.file;
        f.seek(SeekFrom::Start(0))?;
        f.read_exact(&mut header)?;
        Ok(u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize)
    }

    /// Map the whole file once; pair with [`Self::read`] to load many vectors.
    pub fn map(&self) -> VexResult<Mmap> {
        Ok(unsafe { Mmap::map(&self.file)? })
    }

    /// A private (copy-on-write) mapping of the whole file: reads share the
    /// page cache with every process, writes stay in this one. The file only
    /// grows, so the mapped bytes never change under it.
    pub fn map_private(&self) -> VexResult<MmapMut> {
        Ok(unsafe { MmapOptions::new().map_copy(&self.file)? })
    }

    /// Read one vector from a mapping. Bounds come from the mapped header, not
    /// the count cached at open, so rows another process appended later load too.
    pub fn read(&self, mmap: &Mmap, index: usize) -> VexResult<Vec<f32>> {
        let mut v = Vec::with_capacity(self.dimension);
        self.read_into(mmap, index, &mut v)?;
        Ok(v)
    }

    /// `read`, appending the floats to `out`.
    pub fn read_into(&self, mmap: &Mmap, index: usize, out: &mut Vec<f32>) -> VexResult<()> {
        let count = u32::from_le_bytes(mmap[8..12].try_into().unwrap()) as usize;
        let offset = self.vector_offset(index);
        let byte_len = self.vector_byte_size();
        if index >= count || offset + byte_len > mmap.len() {
            return Err(VexError::Internal(format!(
                "vector index {} out of bounds (count={})",
                index, count
            )));
        }

        let floats = mmap[offset..offset + byte_len].as_chunks::<4>().0;
        out.extend(floats.iter().map(|c| f32::from_le_bytes(*c)));
        Ok(())
    }

    pub fn get(&self, index: usize) -> VexResult<Vec<f32>> {
        self.read(&self.map()?, index)
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Open (creating if needed) the lock file that sits next to `path`.
pub(crate) fn open_lock(path: &Path) -> VexResult<File> {
    let mut name = path.as_os_str().to_owned();
    name.push(".lock");
    Ok(OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(PathBuf::from(name))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_create_and_append() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("vectors.vex");

        let mut store = MmapVectorStorage::create(&path, 3).unwrap();
        assert_eq!(store.count(), 0);

        let idx = store.append(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(idx, 0);
        assert_eq!(store.count(), 1);

        let idx = store.append(&[4.0, 5.0, 6.0]).unwrap();
        assert_eq!(idx, 1);
        assert_eq!(store.count(), 2);
    }

    #[test]
    fn test_get() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("vectors.vex");

        let mut store = MmapVectorStorage::create(&path, 3).unwrap();
        store.append(&[1.0, 2.0, 3.0]).unwrap();
        store.append(&[4.0, 5.0, 6.0]).unwrap();

        let v0 = store.get(0).unwrap();
        assert_eq!(v0, vec![1.0, 2.0, 3.0]);

        let v1 = store.get(1).unwrap();
        assert_eq!(v1, vec![4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_dimension_mismatch() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("vectors.vex");

        let mut store = MmapVectorStorage::create(&path, 3).unwrap();
        let result = store.append(&[1.0, 2.0]);
        assert!(matches!(result, Err(VexError::DimensionMismatch { .. })));
    }

    #[test]
    fn test_persistence_across_reopen() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("vectors.vex");

        // Write
        {
            let mut store = MmapVectorStorage::create(&path, 4).unwrap();
            store.append(&[1.0, 2.0, 3.0, 4.0]).unwrap();
            store.append(&[5.0, 6.0, 7.0, 8.0]).unwrap();
            store.append(&[9.0, 10.0, 11.0, 12.0]).unwrap();
        }

        // Reopen and verify
        {
            let store = MmapVectorStorage::open(&path).unwrap();
            assert_eq!(store.count(), 3);
            assert_eq!(store.dimension(), 4);
            assert_eq!(store.get(0).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
            assert_eq!(store.get(1).unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
            assert_eq!(store.get(2).unwrap(), vec![9.0, 10.0, 11.0, 12.0]);
        }
    }

    #[test]
    fn test_batch_append() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("vectors.vex");

        let mut store = MmapVectorStorage::create(&path, 2).unwrap();
        let indices = store
            .append_batch(&[vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]])
            .unwrap();
        assert_eq!(indices, vec![0, 1, 2]);
        assert_eq!(store.count(), 3);

        assert_eq!(store.get(0).unwrap(), vec![1.0, 2.0]);
        assert_eq!(store.get(2).unwrap(), vec![5.0, 6.0]);
    }

    #[test]
    fn test_out_of_bounds() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("vectors.vex");

        let mut store = MmapVectorStorage::create(&path, 2).unwrap();
        store.append(&[1.0, 2.0]).unwrap();

        let result = store.get(1);
        assert!(result.is_err());
    }

    #[test]
    fn test_large_batch_persistence() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("vectors.vex");

        let dim = 128;
        let n = 1000;

        {
            let mut store = MmapVectorStorage::create(&path, dim).unwrap();
            let vectors: Vec<Vec<f32>> = (0..n)
                .map(|i| (0..dim).map(|d| (i * dim + d) as f32).collect())
                .collect();
            store.append_batch(&vectors).unwrap();
        }

        {
            let store = MmapVectorStorage::open(&path).unwrap();
            assert_eq!(store.count(), n);
            // Spot-check first and last
            let first = store.get(0).unwrap();
            assert_eq!(first[0], 0.0);
            let last = store.get(n - 1).unwrap();
            assert_eq!(last[0], ((n - 1) * dim) as f32);
        }
    }

    #[test]
    fn test_two_handles_never_share_a_slot() {
        // Two handles = two processes: both open at count 0, then interleave.
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("vectors.vex");
        let mut a = MmapVectorStorage::create(&path, 2).unwrap();
        let mut b = MmapVectorStorage::open(&path).unwrap();

        let ia = a.append(&[1.0, 1.0]).unwrap();
        let ib = b.append(&[2.0, 2.0]).unwrap();
        let ia2 = a.append_batch(&[vec![3.0, 3.0], vec![4.0, 4.0]]).unwrap();

        assert_eq!((ia, ib, ia2), (0, 1, vec![2, 3]));
        // `a` reads `b`'s row even though it lies past a's count at open.
        assert_eq!(a.get(ib).unwrap(), vec![2.0, 2.0]);
        assert_eq!(b.get(3).unwrap(), vec![4.0, 4.0]);
        assert_eq!(MmapVectorStorage::open(&path).unwrap().count(), 4);
    }
}
