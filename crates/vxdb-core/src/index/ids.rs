//! Node ids and the lookup from id to node, readable straight from a saved
//! snapshot: open neither copies each id into its own `String` nor builds a
//! hash map. Ids written after open sit beside the saved ones.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use crate::storage::snapshot::Bytes;

/// FNV-1a, 64 bit. Saved id tables depend on it: never change it.
pub fn hash(id: &str) -> u64 {
    id.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// The ids section of a snapshot: `n + 1` u64 offsets, then the text.
struct Saved {
    bytes: Arc<Bytes>,
    at: usize,
    text: usize,
    n: usize,
}

impl Saved {
    fn get(&self, i: usize) -> &str {
        let b = &self.bytes[..];
        let off = self.at + 8 * i;
        let (from, to) = (u64_at(b, off) as usize, u64_at(b, off + 8) as usize);
        std::str::from_utf8(&b[self.text + from..self.text + to]).expect("ids checked at load")
    }
}

/// Node ids, in node order.
#[derive(Default)]
pub struct Ids {
    saved: Option<Saved>,
    /// Ids set over saved ones, by node; empty until the first such set.
    changed: Vec<Option<Box<str>>>,
    /// Ids past the saved ones.
    tail: Vec<String>,
    len: usize,
}

impl Ids {
    pub fn new() -> Self {
        Self::default()
    }

    /// `n` ids from a snapshot section written by [`Ids::to_section`], or
    /// `None` if its offsets or text are bad.
    pub fn from_section(bytes: Arc<Bytes>, r: Range<usize>, n: usize) -> Option<Self> {
        let sec = bytes.get(r.clone())?;
        let head = n.checked_add(1)?.checked_mul(8)?;
        let text = sec.get(head..)?;
        let mut prev = 0usize;
        for i in 0..n {
            let (a, b) = (u64_at(sec, 8 * i) as usize, u64_at(sec, 8 * i + 8) as usize);
            if a != prev || b < a || b > text.len() {
                return None;
            }
            std::str::from_utf8(&text[a..b]).ok()?;
            prev = b;
        }
        Some(Self {
            saved: Some(Saved {
                at: r.start,
                text: r.start + head,
                n,
                bytes,
            }),
            len: n,
            ..Self::default()
        })
    }

    /// The section [`Ids::from_section`] reads.
    pub fn to_section(&self) -> Vec<u8> {
        let mut offsets = Vec::with_capacity((self.len + 1) * 8);
        let mut text = Vec::new();
        offsets.extend_from_slice(&0u64.to_le_bytes());
        for id in self.iter() {
            text.extend_from_slice(id.as_bytes());
            offsets.extend_from_slice(&(text.len() as u64).to_le_bytes());
        }
        offsets.extend_from_slice(&text);
        offsets
    }

    fn saved_len(&self) -> usize {
        self.saved.as_ref().map_or(0, |s| s.n)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn get(&self, i: u32) -> &str {
        let i = i as usize;
        assert!(i < self.len, "id {i} of {}", self.len);
        let n = self.saved_len();
        if i >= n {
            return &self.tail[i - n];
        }
        match self.changed.get(i) {
            Some(Some(id)) => id,
            _ => self.saved.as_ref().expect("saved ids").get(i),
        }
    }

    pub fn set(&mut self, i: u32, id: String) {
        let i = i as usize;
        assert!(i < self.len, "id {i} of {}", self.len);
        let n = self.saved_len();
        if i >= n {
            self.tail[i - n] = id;
        } else {
            if self.changed.is_empty() {
                self.changed.resize(n, None);
            }
            self.changed[i] = Some(id.into());
        }
    }

    pub fn push(&mut self, id: String) {
        let n = self.saved_len();
        if self.len < n {
            // Saved ids past `len` were removed; this one takes the next.
            self.len += 1;
            self.set(self.len as u32 - 1, id);
        } else {
            self.tail.push(id);
            self.len += 1;
        }
    }

    /// Remove id `i`, moving the last id into its place.
    pub fn swap_remove(&mut self, i: usize) {
        let last = self.len - 1;
        if i != last {
            let moved = self.get(last as u32).to_string();
            self.set(i as u32, moved);
        }
        if last >= self.saved_len() {
            self.tail.pop();
        } else if let Some(c) = self.changed.get_mut(last) {
            *c = None;
        }
        self.len = last;
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        (0..self.len as u32).map(|i| self.get(i))
    }
}

/// From id to node: a saved open-addressing table, read in place, under a
/// map of ids placed since it was saved.
#[derive(Default)]
pub struct IdMap {
    /// u32 nodes, `u32::MAX` empty; a power of two long.
    table: Option<(Arc<Bytes>, Range<usize>)>,
    extra: HashMap<String, u32>,
}

impl IdMap {
    pub fn new() -> Self {
        Self::default()
    }

    /// A table written by [`IdMap::table`], or `None` if its shape is wrong.
    pub fn from_table(bytes: Arc<Bytes>, r: Range<usize>) -> Option<Self> {
        let len = bytes.get(r.clone())?.len();
        let cap = len / 4;
        if !len.is_multiple_of(4) || (cap != 0 && !cap.is_power_of_two()) {
            return None;
        }
        Some(Self {
            table: Some((bytes, r)),
            extra: HashMap::new(),
        })
    }

    /// The table [`IdMap::from_table`] reads, holding each live node's id.
    pub fn table(ids: &Ids, live: impl Fn(u32) -> bool) -> Vec<u8> {
        let nodes: Vec<u32> = (0..ids.len() as u32).filter(|&n| live(n)).collect();
        if nodes.is_empty() {
            return Vec::new();
        }
        let cap = (nodes.len() * 2).next_power_of_two();
        let mut t = vec![u32::MAX; cap];
        for n in nodes {
            let mut i = hash(ids.get(n)) as usize & (cap - 1);
            while t[i] != u32::MAX {
                i = (i + 1) & (cap - 1);
            }
            t[i] = n;
        }
        t.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// The node holding `id`. `holds(node)` says whether a node the table
    /// names is live and holds `id` now: the table is as of the save.
    pub fn get(&self, id: &str, holds: impl Fn(u32) -> bool) -> Option<u32> {
        if let Some(&n) = self.extra.get(id) {
            return Some(n);
        }
        let (bytes, r) = self.table.as_ref()?;
        let t = &bytes[r.clone()];
        let cap = t.len() / 4;
        if cap == 0 {
            return None;
        }
        let mut i = hash(id) as usize & (cap - 1);
        for _ in 0..cap {
            let n = u32::from_le_bytes(t[4 * i..4 * i + 4].try_into().unwrap());
            if n == u32::MAX {
                return None;
            }
            if holds(n) {
                return Some(n);
            }
            i = (i + 1) & (cap - 1);
        }
        None
    }

    /// Whether lookups go through a saved table.
    pub fn has_table(&self) -> bool {
        self.table.is_some()
    }

    pub fn insert(&mut self, id: String, node: u32) {
        self.extra.insert(id, node);
    }

    /// Forget an id placed since the save; a saved entry stops matching once
    /// its node no longer holds the id.
    pub fn remove(&mut self, id: &str) {
        self.extra.remove(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::snapshot::Bytes;
    use std::sync::Arc;

    fn ids_of(n: usize) -> Ids {
        let mut ids = Ids::new();
        for i in 0..n {
            ids.push(format!("id-{i}"));
        }
        ids
    }

    fn saved(ids: &Ids) -> Ids {
        let b = ids.to_section();
        let len = b.len();
        Ids::from_section(Arc::new(Bytes::Owned(b)), 0..len, ids.len()).unwrap()
    }

    fn map_of(ids: &Ids, live: impl Fn(u32) -> bool) -> IdMap {
        let t = IdMap::table(ids, live);
        let len = t.len();
        IdMap::from_table(Arc::new(Bytes::Owned(t)), 0..len).unwrap()
    }

    #[test]
    fn hash_never_changes() {
        // Saved id tables depend on it: changing it breaks every saved file.
        assert_eq!(hash(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(hash("vxdb"), 0x925e_9201_1ad6_ce05);
    }

    #[test]
    fn table_finds_every_live_id() {
        let ids = saved(&ids_of(1000));
        let live = |n: u32| n % 7 != 0;
        let map = map_of(&ids, live);
        for i in 0..1000u32 {
            let id = format!("id-{i}");
            let holds = |n: u32| ids.get(n) == id && live(n);
            assert_eq!(map.get(&id, holds), live(i).then_some(i), "{id}");
        }
        assert_eq!(map.get("absent", |n| ids.get(n) == "absent"), None);
    }

    #[test]
    fn deleted_and_reused_nodes_miss() {
        let mut ids = saved(&ids_of(10));
        let mut map = map_of(&ids, |_| true);
        ids.set(5, "new".into());
        fn holds<'a>(ids: &'a Ids, id: &'a str) -> impl Fn(u32) -> bool + 'a {
            move |n| ids.get(n) == id
        }
        assert_eq!(map.get("id-5", holds(&ids, "id-5")), None);
        assert_eq!(map.get("new", holds(&ids, "new")), None);
        map.insert("new".into(), 5);
        assert_eq!(map.get("new", holds(&ids, "new")), Some(5));
        map.remove("new");
        assert_eq!(map.get("new", |_| false), None);
    }

    #[test]
    fn overlay_wins_over_table() {
        let mut ids = saved(&ids_of(3));
        let mut map = map_of(&ids, |_| true);
        ids.push("id-0".into());
        map.insert("id-0".into(), 3);
        assert_eq!(map.get("id-0", |n| ids.get(n) == "id-0"), Some(3));
    }

    #[test]
    fn empty_table_and_no_table_find_nothing() {
        let ids = Ids::new();
        assert_eq!(map_of(&ids, |_| true).get("a", |_| true), None);
        assert_eq!(IdMap::new().get("a", |_| true), None);
        let mut m = IdMap::new();
        m.insert("a".into(), 4);
        assert_eq!(m.get("a", |_| false), Some(4));
    }

    #[test]
    fn ids_from_section_round_trip() {
        let mut ids = saved(&ids_of(50));
        assert_eq!(ids.len(), 50);
        assert!((0..50).all(|i| ids.get(i) == format!("id-{i}")));
        ids.push("tail".into());
        ids.set(3, "three".into());
        ids.set(50, "tail2".into());
        assert_eq!(
            (ids.get(3), ids.get(50), ids.get(4)),
            ("three", "tail2", "id-4")
        );
        ids.swap_remove(0);
        assert_eq!((ids.len(), ids.get(0)), (50, "tail2"));
        ids.swap_remove(49);
        assert_eq!(ids.len(), 49);
        ids.swap_remove(2);
        assert_eq!((ids.len(), ids.get(2)), (48, "id-48"));
        let all: Vec<&str> = ids.iter().collect();
        assert_eq!(all.len(), 48);
        assert_eq!(saved(&ids).iter().collect::<Vec<_>>(), all);
    }

    #[test]
    fn bad_offsets_or_utf8_refuse() {
        let good = ids_of(3).to_section();
        let load = |b: Vec<u8>, n| {
            let len = b.len();
            Ids::from_section(Arc::new(Bytes::Owned(b)), 0..len, n)
        };
        assert!(load(good.clone(), 3).is_some());
        assert!(load(good.clone(), 4).is_none(), "short");
        let mut back = good.clone();
        back[8..16].copy_from_slice(&100u64.to_le_bytes());
        assert!(load(back, 3).is_none(), "offset past the text");
        let mut down = good.clone();
        down[16..24].copy_from_slice(&1u64.to_le_bytes());
        assert!(load(down, 3).is_none(), "offsets go backwards");
        let mut bad = good;
        let at = bad.len() - 1;
        bad[at] = 0xff;
        assert!(load(bad, 3).is_none(), "not UTF-8");
    }
}
