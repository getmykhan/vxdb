//! Fixed-width rows reached through one pointer each, so a row can sit in a
//! mapped file or in owned memory, and never moves once placed.

use std::ptr::NonNull;

use memmap2::MmapMut;

/// Rows in the first owned chunk; each later chunk doubles, up to `MAX_CHUNK`.
const FIRST_CHUNK: usize = 16;
const MAX_CHUNK: usize = 1 << 14;

pub struct Rows<T> {
    width: usize,
    ptrs: Vec<*mut T>,
    /// Rows `0..run` sit back to back from `base`, so `get` finds them
    /// without reading `ptrs` (one less dependent load per row on a walk).
    base: *mut T,
    run: usize,
    /// Owned storage. A chunk never grows past the length it was made with,
    /// so its rows never move.
    chunks: Vec<Vec<T>>,
    /// Unused rows at the end of the last chunk.
    room: usize,
    /// Rows `swap_remove` let go of, reused by `push` first.
    spare: Vec<*mut T>,
    /// A private (copy-on-write) mapping some rows point into, and its start.
    map: Option<(MmapMut, *mut u8)>,
}

// SAFETY: every pointer targets an owned chunk or the owned mapping, both of
// which move with `self` and live as long as it. Shared access hands out `&[T]`
// only through `&self`, exclusive access `&mut [T]` only through `&mut self`.
unsafe impl<T: Send> Send for Rows<T> {}
unsafe impl<T: Sync> Sync for Rows<T> {}

impl<T: Copy + Default> Rows<T> {
    pub fn new(width: usize) -> Self {
        Self {
            width,
            ptrs: Vec::new(),
            base: NonNull::dangling().as_ptr(),
            run: 0,
            chunks: Vec::new(),
            room: 0,
            spare: Vec::new(),
            map: None,
        }
    }

    /// Rows that may point into `map` (see [`Self::push_mapped`]).
    pub fn with_map(width: usize, mut map: MmapMut) -> Self {
        let start = map.as_mut_ptr();
        Self {
            map: Some((map, start)),
            ..Self::new(width)
        }
    }

    pub fn len(&self) -> usize {
        self.ptrs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ptrs.is_empty()
    }

    #[inline]
    pub fn get(&self, i: u32) -> &[T] {
        // SAFETY: `ptrs` holds only pointers to `width` initialized values that
        // `self` owns (see the Send/Sync note); no `&mut` to them can be live
        // while `&self` is borrowed.
        let i = i as usize;
        let p = if i < self.run {
            // SAFETY: rows `0..run` are `ptrs[0..run]`, which start at `base`
            // and lie back to back (see `note_push`).
            unsafe { self.base.add(i * self.width) }
        } else {
            self.ptrs[i]
        };
        unsafe { std::slice::from_raw_parts(p, self.width) }
    }

    /// A mapped row's first write copies its page into this process only.
    pub fn get_mut(&mut self, i: u32) -> &mut [T] {
        // SAFETY: as `get`, and `&mut self` makes this the only reference.
        unsafe { std::slice::from_raw_parts_mut(self.ptrs[i as usize], self.width) }
    }

    pub fn push(&mut self, row: &[T]) {
        assert_eq!(row.len(), self.width, "row width");
        let p = match self.spare.pop() {
            Some(p) => p,
            None => self.next_owned(),
        };
        // SAFETY: `p` points at `width` writable values `self` owns and no row
        // uses: a spare row or an unused one of the last chunk.
        unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), p, self.width) };
        self.ptrs.push(p);
        self.note_push();
    }

    /// Extend the back-to-back run if the row just pushed continues it.
    fn note_push(&mut self) {
        let i = self.ptrs.len() - 1;
        let p = self.ptrs[i];
        if i == 0 {
            self.base = p;
        }
        // `wrapping_add`: only compared, never read through.
        if self.run == i && p == self.base.wrapping_add(i * self.width) {
            self.run += 1;
        }
    }

    fn next_owned(&mut self) -> *mut T {
        if self.width == 0 {
            return NonNull::dangling().as_ptr();
        }
        if self.room == 0 {
            let rows = self.len().clamp(FIRST_CHUNK, MAX_CHUNK).next_power_of_two();
            self.chunks.push(vec![T::default(); rows * self.width]);
            self.room = rows;
        }
        let chunk = self.chunks.last_mut().expect("a chunk with room");
        let at = chunk.len() / self.width - self.room;
        self.room -= 1;
        // SAFETY: `at < rows`, so the row lies inside the chunk.
        unsafe { chunk.as_mut_ptr().add(at * self.width) }
    }

    /// Add a row that sits `byte_offset` bytes into the mapping. False, and no
    /// row, when there is no mapping or the row would be misaligned or run
    /// past its end.
    pub fn push_mapped(&mut self, byte_offset: usize) -> bool {
        let Some((map, start)) = &self.map else {
            return false;
        };
        let end = (self.width * size_of::<T>()).checked_add(byte_offset);
        if !byte_offset.is_multiple_of(align_of::<T>()) || end.is_none_or(|e| e > map.len()) {
            return false;
        }
        // SAFETY: the row lies inside the mapping (checked above), which
        // starts page-aligned, so the offset's alignment is the address's.
        self.ptrs
            .push(unsafe { start.add(byte_offset) }.cast::<T>());
        self.note_push();
        true
    }

    /// Adopt whole rows from an owned buffer, as they are.
    pub fn push_chunk(&mut self, mut chunk: Vec<T>) {
        if self.width == 0 || chunk.is_empty() {
            return;
        }
        assert!(chunk.len().is_multiple_of(self.width), "whole rows");
        let base = chunk.as_mut_ptr();
        for r in 0..chunk.len() / self.width {
            // SAFETY: row `r` lies inside the chunk; moving the Vec into
            // `chunks` below doesn't move its heap buffer.
            self.ptrs.push(unsafe { base.add(r * self.width) });
            self.note_push();
        }
        // Keep the last chunk the one with room.
        let at = self.chunks.len().saturating_sub(usize::from(self.room > 0));
        self.chunks.insert(at, chunk);
    }

    /// Remove row `i`, moving the last row into its place. Its storage goes
    /// to the next `push`.
    pub fn swap_remove(&mut self, i: usize) {
        let p = self.ptrs.swap_remove(i);
        self.spare.push(p);
        self.run = self.run.min(i);
    }
}

impl<T: Copy + Default + PartialEq> PartialEq for Rows<T> {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.len() == other.len()
            && (0..self.len() as u32).all(|i| self.get(i) == other.get(i))
    }
}

impl<T: Copy + Default + std::fmt::Debug> std::fmt::Debug for Rows<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries((0..self.len() as u32).map(|i| self.get(i)))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;

    fn file_rows(dir: &std::path::Path, rows: &[[f32; 4]]) -> (std::path::PathBuf, MmapMut) {
        let path = dir.join("v.bin");
        let mut f = fs::File::create(&path).unwrap();
        f.write_all(&[7u8; 16]).unwrap();
        for r in rows {
            for x in r {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        drop(f);
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let map = unsafe { memmap2::MmapOptions::new().map_copy(&file).unwrap() };
        (path, map)
    }

    #[test]
    fn rows_never_move_when_growing() {
        let mut rows = Rows::<f32>::new(3);
        rows.push(&[1.0, 2.0, 3.0]);
        let first = rows.get(0).as_ptr();
        for i in 1..40_000u32 {
            rows.push(&[i as f32, 0.0, -(i as f32)]);
        }
        assert_eq!(rows.len(), 40_000);
        assert_eq!(rows.get(0).as_ptr(), first);
        assert_eq!(rows.get(0), &[1.0, 2.0, 3.0]);
        for i in 1..40_000u32 {
            assert_eq!(rows.get(i), &[i as f32, 0.0, -(i as f32)]);
        }
    }

    #[test]
    fn mapped_rows_read_the_file() {
        let tmp = tempfile::TempDir::new().unwrap();
        let data = [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0; 4],
            [0.5; 4],
        ];
        let (_, map) = file_rows(tmp.path(), &data);
        let mut rows = Rows::<f32>::with_map(4, map);
        for i in [2usize, 0, 3, 1] {
            assert!(rows.push_mapped(16 + i * 16));
        }
        rows.push(&[-1.0; 4]);
        assert_eq!(rows.get(0), &data[2]);
        assert_eq!(rows.get(1), &data[0]);
        assert_eq!(rows.get(3), &data[1]);
        assert_eq!(rows.get(4), &[-1.0; 4]);
    }

    #[test]
    fn writes_to_mapped_rows_stay_private() {
        let tmp = tempfile::TempDir::new().unwrap();
        let data = [[1.0; 4], [2.0; 4]];
        let (path, map) = file_rows(tmp.path(), &data);
        let before = fs::read(&path).unwrap();
        let mut rows = Rows::<f32>::with_map(4, map);
        assert!(rows.push_mapped(16) && rows.push_mapped(32));
        rows.get_mut(1).copy_from_slice(&[99.0; 4]);
        assert_eq!(rows.get(1), &[99.0; 4]);
        assert_eq!(rows.get(0), &[1.0; 4]);
        assert_eq!(fs::read(&path).unwrap(), before);
    }

    #[test]
    fn push_mapped_refuses_out_of_range() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (_, map) = file_rows(tmp.path(), &[[1.0; 4], [2.0; 4]]);
        let mut rows = Rows::<f32>::with_map(4, map);
        assert!(rows.push_mapped(32));
        assert!(!rows.push_mapped(33), "misaligned for f32");
        assert!(!rows.push_mapped(48), "past the end");
        assert!(!rows.push_mapped(usize::MAX - 3), "overflow");
        assert_eq!(rows.len(), 1);
        assert!(!Rows::<f32>::new(4).push_mapped(0), "no map");
    }

    #[test]
    fn rows_read_right_after_swap_remove_inside_the_run() {
        let mut rows = Rows::<f32>::new(2);
        rows.push_chunk((0..20).map(|x| x as f32).collect());
        rows.swap_remove(3);
        rows.push(&[100.0, 101.0]);
        assert_eq!(rows.len(), 10);
        assert_eq!(rows.get(3), &[18.0, 19.0]);
        assert_eq!(rows.get(9), &[100.0, 101.0]);
        for i in [0u32, 1, 2, 4, 8] {
            assert_eq!(rows.get(i), &[2.0 * i as f32, 2.0 * i as f32 + 1.0]);
        }
    }

    #[test]
    fn swap_remove_reuses_storage() {
        let mut rows = Rows::<i8>::new(2);
        for i in 0..3 {
            rows.push(&[i, i]);
        }
        let freed = rows.get(1).as_ptr();
        rows.swap_remove(1);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows.get(1), &[2, 2]);
        rows.push(&[7, 7]);
        assert_eq!(rows.get(2).as_ptr(), freed);
        assert_eq!(rows.get(2), &[7, 7]);
        assert_eq!(rows.get(0), &[0, 0]);
    }

    #[test]
    fn adopted_chunks_keep_their_rows() {
        let mut rows = Rows::<f32>::new(2);
        rows.push(&[0.0, 0.0]);
        rows.push_chunk(vec![1.0, 1.0, 2.0, 2.0]);
        rows.push(&[3.0, 3.0]);
        let got: Vec<&[f32]> = (0..4).map(|i| rows.get(i)).collect();
        assert_eq!(got, [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]);
        let mut same = Rows::<f32>::new(2);
        for r in got {
            same.push(r);
        }
        assert!(rows == same);
    }
}
