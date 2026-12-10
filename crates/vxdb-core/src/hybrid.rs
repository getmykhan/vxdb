use std::collections::HashMap;

use crate::index::Sections;
use crate::storage::snapshot::{le_bytes_u32, u32s, SectionKind, Snapshot};
use crate::types::SearchResult;

/// BM25 parameters
const K1: f64 = 1.2;
const B: f64 = 0.75;

/// In-memory BM25 index for keyword search.
///
/// Documents live in integer slots, so postings hold `(slot, tf)` pairs
/// instead of id strings. The total token count is kept as a running sum,
/// which makes insert and remove independent of collection size.
#[cfg_attr(test, derive(Debug, PartialEq))]
pub struct Bm25Index {
    /// external id -> slot
    slots: HashMap<String, u32>,
    /// slot -> external id, `None` for a free slot
    ids: Vec<Option<String>>,
    /// slot -> document length in tokens
    lens: Vec<u32>,
    /// slot -> distinct term ids, so remove knows which postings to touch
    doc_terms: Vec<Box<[u32]>>,
    /// freed slots, reused before growing the vectors
    free: Vec<u32>,
    /// term -> term id
    term_ids: HashMap<String, u32>,
    /// term id -> postings `(slot, term frequency)`, unordered
    // ponytail: a term that loses its last posting keeps its id; the vocabulary
    // only grows. Bounded by distinct tokens ever seen.
    postings: Vec<Vec<(u32, u32)>>,
    /// sum of `lens` over live slots
    total_len: u64,
    /// slot -> `vectors.vex` slot of the row the text came from (`u32::MAX` in
    /// memory), so open re-tokenizes only rows written since the last save
    rows: Vec<u32>,
}

impl Bm25Index {
    pub fn new() -> Self {
        Self {
            slots: HashMap::new(),
            ids: Vec::new(),
            lens: Vec::new(),
            doc_terms: Vec::new(),
            free: Vec::new(),
            term_ids: HashMap::new(),
            postings: Vec::new(),
            total_len: 0,
            rows: Vec::new(),
        }
    }

    pub fn insert(&mut self, id: &str, text: &str) {
        self.insert_at(id, text, u32::MAX);
    }

    /// `insert` for text stored with the row at `vectors.vex` slot `row`.
    pub fn insert_at(&mut self, id: &str, text: &str, row: u32) {
        self.remove(id); // upsert

        let tokens = tokenize(text);
        let len = tokens.len();
        let mut tf: HashMap<u32, u32> = HashMap::new();
        for token in tokens {
            let term = match self.term_ids.get(&token) {
                Some(&t) => t,
                None => {
                    let t = self.postings.len() as u32;
                    self.term_ids.insert(token, t);
                    self.postings.push(Vec::new());
                    t
                }
            };
            *tf.entry(term).or_insert(0) += 1;
        }

        let slot = match self.free.pop() {
            Some(s) => s,
            None => {
                self.ids.push(None);
                self.lens.push(0);
                self.doc_terms.push(Box::default());
                self.rows.push(u32::MAX);
                (self.ids.len() - 1) as u32
            }
        };
        for (&term, &count) in &tf {
            self.postings[term as usize].push((slot, count));
        }
        let s = slot as usize;
        self.ids[s] = Some(id.to_string());
        self.lens[s] = len as u32;
        self.rows[s] = row;
        self.doc_terms[s] = tf.into_keys().collect();
        self.total_len += len as u64;
        self.slots.insert(id.to_string(), slot);
    }

    pub fn remove(&mut self, id: &str) {
        let Some(slot) = self.slots.remove(id) else {
            return;
        };
        let s = slot as usize;
        // ponytail: linear scan of each term's postings, so deleting a doc full of
        // common words costs ~0.3 ms at 100k docs (0.6.0: ~0.13 ms). Keep a slot ->
        // position map per posting list if deletes get hot.
        for &term in self.doc_terms[s].iter() {
            let posting = &mut self.postings[term as usize];
            if let Some(i) = posting.iter().position(|&(p, _)| p == slot) {
                posting.swap_remove(i);
            }
        }
        self.total_len -= self.lens[s] as u64;
        self.ids[s] = None;
        self.lens[s] = 0;
        self.doc_terms[s] = Box::default();
        self.free.push(slot);
    }

    /// Search with BM25 scoring. Returns (doc_id, bm25_score) sorted by score
    /// desc, ties broken by id asc so equal scores come back in a stable order.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<(String, f64)> {
        let query_tokens = tokenize(query);
        if query_tokens.is_empty() || self.slots.is_empty() || top_k == 0 {
            return Vec::new();
        }

        let n = self.slots.len() as f64;
        let avg_doc_len = self.total_len as f64 / n;
        let mut scores: HashMap<u32, f64> = HashMap::new();

        for token in &query_tokens {
            let posting = match self.term_ids.get(token) {
                Some(&t) => &self.postings[t as usize],
                None => continue,
            };
            if posting.is_empty() {
                continue;
            }

            let df = posting.len() as f64;
            // IDF: log((N - df + 0.5) / (df + 0.5) + 1)
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();

            for &(slot, tf) in posting {
                let doc_len = self.lens[slot as usize] as f64;
                let tf = tf as f64;

                // BM25 term score
                let tf_norm = (tf * (K1 + 1.0)) / (tf + K1 * (1.0 - B + B * doc_len / avg_doc_len));
                let term_score = idf * tf_norm;

                *scores.entry(slot).or_insert(0.0) += term_score;
            }
        }

        let id = |slot: u32| self.ids[slot as usize].as_deref().unwrap_or_default();
        let rank =
            |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| id(a.0).cmp(id(b.0)));
        let mut hits: Vec<(u32, f64)> = scores.into_iter().collect();
        if hits.len() > top_k {
            hits.select_nth_unstable_by(top_k - 1, rank);
            hits.truncate(top_k);
        }
        hits.sort_unstable_by(rank);

        hits.into_iter()
            .map(|(slot, s)| (id(slot).to_string(), s))
            .collect()
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn contains(&self, id: &str) -> bool {
        self.slots.contains_key(id)
    }

    /// The `vectors.vex` slot recorded with `id`'s text.
    pub fn row_of(&self, id: &str) -> Option<u32> {
        self.slots.get(id).map(|&s| self.rows[s as usize])
    }

    /// Record that `id`'s text now sits with the row at `vectors.vex` slot
    /// `row`: an upsert without a document keeps the stored text. False when
    /// `id` has no text.
    pub fn set_row(&mut self, id: &str, row: u32) -> bool {
        let Some(&s) = self.slots.get(id) else {
            return false;
        };
        self.rows[s as usize] = row;
        true
    }

    /// Bring `id`'s text up to its row now: `None` once deleted, else the
    /// row's `vectors.vex` slot and document. True if it re-tokenized or
    /// dropped text.
    pub fn apply(&mut self, id: &str, row: Option<(u32, Option<&str>)>) -> bool {
        match row {
            Some((slot, _)) if self.row_of(id) == Some(slot) => false,
            Some((slot, Some(doc))) => {
                self.insert_at(id, doc, slot);
                true
            }
            _ => {
                let had = self.contains(id);
                self.remove(id);
                had
            }
        }
    }

    /// Free `dead` slots, which no id maps to any more, in one pass over the
    /// posting lists their terms touch: `remove` per slot would scan a common
    /// term's whole list once per slot.
    fn free_slots(&mut self, dead: &[u32]) {
        if dead.is_empty() {
            return;
        }
        let mut is_dead = vec![false; self.ids.len()];
        let mut touched = vec![false; self.postings.len()];
        for &s in dead {
            is_dead[s as usize] = true;
            for &t in self.doc_terms[s as usize].iter() {
                touched[t as usize] = true;
            }
        }
        for (posting, &t) in self.postings.iter_mut().zip(&touched) {
            if t {
                posting.retain(|&(s, _)| !is_dead[s as usize]);
            }
        }
        for &s in dead {
            let s = s as usize;
            self.total_len -= self.lens[s] as u64;
            self.ids[s] = None;
            self.lens[s] = 0;
            self.doc_terms[s] = Box::default();
        }
        self.free.extend_from_slice(dead);
    }

    /// The index as `index.vxs` sections; none if it never held a document.
    /// Postings and term lists keep their order, so a loaded index matches
    /// this one field for field.
    pub fn snapshot_sections(&self) -> Sections {
        if self.ids.is_empty() {
            return Vec::new();
        }
        let mut terms = vec![""; self.postings.len()];
        for (term, &t) in &self.term_ids {
            terms[t as usize] = term;
        }
        let text = |v: Vec<&str>| table(v.iter().map(|s| s.len()), v.concat().into_bytes());
        let ids = self
            .ids
            .iter()
            .map(|i| i.as_deref().unwrap_or(""))
            .collect();
        let pairs: Vec<u32> = self
            .postings
            .iter()
            .flatten()
            .flat_map(|&(s, tf)| [s, tf])
            .collect();
        let words: Vec<u32> = self
            .doc_terms
            .iter()
            .flat_map(|d| d.iter().copied())
            .collect();
        let docs: Vec<u32> = self
            .lens
            .iter()
            .zip(&self.rows)
            .flat_map(|(&l, &r)| [l, r])
            .collect();
        let counts = [
            self.total_len,
            self.postings.len() as u64,
            self.ids.len() as u64,
        ];
        vec![
            (
                SectionKind::Bm25Counts as u32,
                counts.iter().flat_map(|c| c.to_le_bytes()).collect(),
            ),
            (SectionKind::Bm25Terms as u32, text(terms)),
            (
                SectionKind::Bm25Postings as u32,
                table(self.postings.iter().map(Vec::len), le_bytes_u32(&pairs)),
            ),
            (
                SectionKind::Bm25DocTerms as u32,
                table(self.doc_terms.iter().map(|d| d.len()), le_bytes_u32(&words)),
            ),
            (SectionKind::Bm25Docs as u32, le_bytes_u32(&docs)),
            (SectionKind::Bm25Ids as u32, text(ids)),
            (SectionKind::Bm25Free as u32, le_bytes_u32(&self.free)),
        ]
    }

    /// The index saved in `snap`, or `None` if its sections are missing or
    /// don't hold together.
    pub fn from_snapshot(snap: &Snapshot) -> Option<Self> {
        Self::from_sections(|k| snap.section(k as u32))
    }

    fn from_sections<'a>(sec: impl Fn(SectionKind) -> Option<&'a [u8]>) -> Option<Self> {
        let counts = sec(SectionKind::Bm25Counts)?;
        if counts.len() != 24 {
            return None;
        }
        let count = |i: usize| u64::from_le_bytes(counts[i * 8..i * 8 + 8].try_into().unwrap());
        let total_len = count(0);
        let (t, d) = (
            usize::try_from(count(1)).ok()?,
            usize::try_from(count(2)).ok()?,
        );
        if t >= u32::MAX as usize || d >= u32::MAX as usize {
            return None;
        }
        let docs = u32s(sec(SectionKind::Bm25Docs)?)?;
        let free = u32s(sec(SectionKind::Bm25Free)?)?;
        if docs.len() != d * 2 {
            return None;
        }
        let mut live = vec![true; d];
        for &f in &free {
            if !std::mem::replace(live.get_mut(f as usize)?, false) {
                return None;
            }
        }

        let (at, text) = split_table(sec(SectionKind::Bm25Ids)?, d, 1)?;
        let mut ids = Vec::with_capacity(d);
        let mut slots = HashMap::with_capacity(d - free.len());
        for s in 0..d {
            let bytes = &text[at[s]..at[s + 1]];
            if !live[s] {
                if !bytes.is_empty() {
                    return None;
                }
                ids.push(None);
                continue;
            }
            let id = std::str::from_utf8(bytes).ok()?;
            if slots.insert(id.to_owned(), s as u32).is_some() {
                return None;
            }
            ids.push(Some(id.to_owned()));
        }

        let (at, text) = split_table(sec(SectionKind::Bm25Terms)?, t, 1)?;
        let mut term_ids = HashMap::with_capacity(t);
        for i in 0..t {
            let term = std::str::from_utf8(&text[at[i]..at[i + 1]]).ok()?;
            if term_ids.insert(term.to_owned(), i as u32).is_some() {
                return None;
            }
        }

        let (at, pairs) = split_table(sec(SectionKind::Bm25Postings)?, t, 8)?;
        let pairs = u32s(pairs)?;
        let mut postings = Vec::with_capacity(t);
        for i in 0..t {
            let list: Vec<(u32, u32)> = pairs[2 * at[i]..2 * at[i + 1]]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[s, tf]| (s, tf))
                .collect();
            if !list
                .iter()
                .all(|&(s, _)| live.get(s as usize) == Some(&true))
            {
                return None;
            }
            postings.push(list);
        }

        let (at, words) = split_table(sec(SectionKind::Bm25DocTerms)?, d, 4)?;
        // One posting per (doc, term): the two lists hold the same pairs.
        if at[d] * 2 != pairs.len() {
            return None;
        }
        let words = u32s(words)?;
        let (mut doc_terms, mut lens, mut rows) = (
            Vec::with_capacity(d),
            Vec::with_capacity(d),
            Vec::with_capacity(d),
        );
        let mut sum = 0u64;
        for s in 0..d {
            let terms = &words[at[s]..at[s + 1]];
            let (len, row) = (docs[2 * s], docs[2 * s + 1]);
            if terms.iter().any(|&w| w as usize >= t)
                || (!live[s] && (len != 0 || !terms.is_empty()))
            {
                return None;
            }
            doc_terms.push(terms.into());
            lens.push(len);
            rows.push(row);
            sum += len as u64;
        }
        if sum != total_len {
            return None;
        }
        Some(Self {
            slots,
            ids,
            lens,
            doc_terms,
            free,
            term_ids,
            postings,
            total_len,
            rows,
        })
    }
}

/// Brings a saved keyword index up to the stored rows at open: keeps text
/// saved from the same row, re-indexes changed text, and drops text whose row
/// lost it or is gone. With no saved index it indexes every document.
pub struct TextSync {
    index: Bm25Index,
    /// Slots that met their row.
    seen: Vec<bool>,
    /// Slots whose text changed or went, freed together in `finish`.
    dead: Vec<u32>,
    retokenized: usize,
    dropped: usize,
}

impl TextSync {
    pub fn new(saved: Option<Bm25Index>) -> Self {
        let index = saved.unwrap_or_default();
        let seen = vec![false; index.ids.len()];
        Self {
            index,
            seen,
            dead: Vec::new(),
            retokenized: 0,
            dropped: 0,
        }
    }

    /// One stored row: `id` at `vectors.vex` slot `row`, with its document.
    pub fn row(&mut self, id: &str, row: u32, document: Option<&str>) {
        let index = &mut self.index;
        // Stores without text skip hashing every id.
        if document.is_none() && index.slots.is_empty() {
            return;
        }
        let s = match index.slots.get(id).copied() {
            Some(s) if index.rows[s as usize] == row => s,
            old => {
                if let Some(old) = old {
                    index.slots.remove(id);
                    self.dead.push(old);
                }
                let Some(doc) = document else {
                    self.dropped += usize::from(old.is_some());
                    return;
                };
                index.insert_at(id, doc, row);
                self.retokenized += 1;
                index.slots[id]
            }
        };
        let s = s as usize;
        if s >= self.seen.len() {
            self.seen.resize(s + 1, false);
        }
        self.seen[s] = true;
    }

    /// Forget the rows met so far. Open scans the rows a second time when it
    /// gives up on a loaded graph; a row deleted in between must lose its text.
    pub fn restart(&mut self) {
        self.seen.fill(false);
    }

    /// The index without text whose row is gone, the rows re-tokenized, and
    /// the rows whose text was dropped.
    pub fn finish(mut self) -> (Bm25Index, usize, usize) {
        let before = self.dead.len();
        let (seen, dead) = (&self.seen, &mut self.dead);
        self.index.slots.retain(|_, &mut s| {
            let met = seen.get(s as usize).is_some_and(|&b| b);
            if !met {
                dead.push(s);
            }
            met
        });
        self.dropped += self.dead.len() - before;
        // Slot order, so the free list doesn't follow hash order.
        self.dead.sort_unstable();
        self.index.free_slots(&self.dead);
        (self.index, self.retokenized, self.dropped)
    }
}

/// An `index.vxs` table: `n + 1` little-endian u64 offsets (prefix sums of
/// `lens`), then `payload`.
fn table(lens: impl Iterator<Item = usize>, payload: Vec<u8>) -> Vec<u8> {
    let mut out = 0u64.to_le_bytes().to_vec();
    let mut at = 0u64;
    for len in lens {
        at += len as u64;
        out.extend_from_slice(&at.to_le_bytes());
    }
    out.extend(payload);
    out
}

/// `table`'s offsets and payload, if there are `n + 1` offsets that start at
/// 0, never decrease, and end at the payload's length in `unit`-byte items.
fn split_table(b: &[u8], n: usize, unit: usize) -> Option<(Vec<usize>, &[u8])> {
    let head = n.checked_add(1)?.checked_mul(8)?;
    if b.len() < head {
        return None;
    }
    let (offsets, payload) = b.split_at(head);
    let at: Vec<usize> = offsets
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| usize::try_from(u64::from_le_bytes(*c)).ok())
        .collect::<Option<_>>()?;
    let ok = at[0] == 0
        && at.windows(2).all(|w| w[0] <= w[1])
        && at[n].checked_mul(unit) == Some(payload.len());
    ok.then_some((at, payload))
}

impl Default for Bm25Index {
    fn default() -> Self {
        Self::new()
    }
}

/// Reciprocal Rank Fusion: merges two ranked result lists.
/// RRF score = sum over lists of 1 / (k + rank), where k is a constant (default 60).
pub fn reciprocal_rank_fusion(
    vector_results: &[SearchResult],
    keyword_results: &[(String, f64)],
    top_k: usize,
    rrf_k: usize,
    alpha: f32,
) -> Vec<(String, f32)> {
    let mut scores: HashMap<String, f32> = HashMap::new();

    // Vector results: rank-based scoring weighted by alpha
    for (rank, result) in vector_results.iter().enumerate() {
        let rrf_score = 1.0 / (rrf_k + rank + 1) as f32;
        *scores.entry(result.id.clone()).or_insert(0.0) += alpha * rrf_score;
    }

    // Keyword results: rank-based scoring weighted by (1 - alpha)
    for (rank, (id, _bm25_score)) in keyword_results.iter().enumerate() {
        let rrf_score = 1.0 / (rrf_k + rank + 1) as f32;
        *scores.entry(id.clone()).or_insert(0.0) += (1.0 - alpha) * rrf_score;
    }

    // Equal fused scores are common (rank i in one list scores the same as
    // rank i in the other at alpha 0.5), so ties break by id, not hash order.
    let mut fused: Vec<(String, f32)> = scores.into_iter().collect();
    fused.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    fused.truncate(top_k);
    fused
}

fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty() && s.len() > 1)
        .map(|s| s.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::snapshot::{SectionKind as K, Snapshot};

    /// 300 docs over a 50-word vocabulary, 40 removed, 20 more reusing slots.
    fn sample_index() -> Bm25Index {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let doc = |rng: &mut rand::rngs::StdRng| {
            let n = rng.gen_range(1..20);
            (0..n)
                .map(|_| format!("w{}", rng.gen_range(0..50)))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut idx = Bm25Index::new();
        for i in 0..300 {
            let d = doc(&mut rng);
            idx.insert_at(&format!("d{i}"), &d, i);
        }
        for i in (0..280).step_by(7) {
            idx.remove(&format!("d{i}"));
        }
        for i in 0..20 {
            let d = doc(&mut rng);
            idx.insert_at(&format!("n{i}"), &d, 300 + i);
        }
        idx
    }

    fn sections(idx: &Bm25Index) -> HashMap<u32, Vec<u8>> {
        idx.snapshot_sections().into_iter().collect()
    }

    fn load(s: &HashMap<u32, Vec<u8>>) -> Option<Bm25Index> {
        Bm25Index::from_sections(|k| s.get(&(k as u32)).map(Vec::as_slice))
    }

    fn hits(idx: &Bm25Index, q: &str) -> Vec<(String, u64)> {
        idx.search(q, 50)
            .into_iter()
            .map(|(id, s)| (id, s.to_bits()))
            .collect()
    }

    #[test]
    fn bm25_round_trip_is_exact() {
        let mut idx = sample_index();
        let tmp = tempfile::TempDir::new().unwrap();
        let secs = idx.snapshot_sections();
        let refs: Vec<(u32, &[u8])> = secs.iter().map(|(k, b)| (*k, b.as_slice())).collect();
        let text = crate::storage::snapshot::TEXT;
        crate::storage::snapshot::write(tmp.path(), text, &Default::default(), &refs).unwrap();
        let mut back =
            Bm25Index::from_snapshot(&Snapshot::read(tmp.path(), text).unwrap()).unwrap();
        assert_eq!(back, idx);
        for q in ["w1 w2", "w3", "w10 w11 w12 w49", "nothing here"] {
            assert!(!hits(&idx, q).is_empty() || q == "nothing here");
            assert_eq!(hits(&back, q), hits(&idx, q), "{q}");
        }
        assert_eq!(back.row_of("n19"), Some(319));
        assert_eq!(back.row_of("d1"), Some(1));
        assert_eq!(back.row_of("d0"), None);
        assert_eq!(back.len(), 280);
        // The free list comes back in order: new docs land in the same slots.
        // A new doc lists its terms in hash order, so compare those sorted.
        for i in 0..30 {
            let d = format!("w{} w{}", i % 50, (i * 7) % 50);
            idx.insert_at(&format!("z{i}"), &d, 400 + i);
            back.insert_at(&format!("z{i}"), &d, 400 + i);
        }
        for x in [&mut idx, &mut back] {
            x.doc_terms.iter_mut().for_each(|t| t.sort_unstable());
        }
        assert_eq!(back, idx);
    }

    #[test]
    fn bm25_empty_index_saves_nothing() {
        assert!(Bm25Index::new().snapshot_sections().is_empty());
        let mut idx = Bm25Index::new();
        idx.insert("a", "red fox");
        idx.remove("a");
        let back = load(&sections(&idx)).unwrap();
        assert_eq!(back, idx);
        assert!(back.search("fox", 5).is_empty());
    }

    #[test]
    fn bm25_rejects_damaged_sections() {
        let good = sections(&sample_index());
        assert!(load(&good).is_some());
        let k = |kind: K| kind as u32;
        let set32 = |b: &mut Vec<u8>, at: usize, v: u32| {
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        };
        let terms = u64::from_le_bytes(good[&k(K::Bm25Counts)][8..16].try_into().unwrap()) as usize;
        let free0 = u32::from_le_bytes(good[&k(K::Bm25Free)][..4].try_into().unwrap());
        type Edit = Box<dyn Fn(&mut HashMap<u32, Vec<u8>>)>;
        let at = |kind: K, f: Box<dyn Fn(&mut Vec<u8>)>| -> Edit {
            Box::new(move |s| f(s.get_mut(&(kind as u32)).unwrap()))
        };
        let cases: Vec<(&str, Edit)> = vec![
            (
                "missing postings",
                Box::new(|s| drop(s.remove(&(K::Bm25Postings as u32)))),
            ),
            (
                "truncated docs",
                at(K::Bm25Docs, Box::new(|b| b.truncate(b.len() - 1))),
            ),
            (
                "posting slot past the docs",
                at(
                    K::Bm25Postings,
                    Box::new(move |b| {
                        let end = b.len() - 8;
                        set32(b, end, 10_000)
                    }),
                ),
            ),
            (
                "posting on a free slot",
                at(
                    K::Bm25Postings,
                    Box::new(move |b| set32(b, (terms + 1) * 8, free0)),
                ),
            ),
            (
                "term id past the dictionary",
                at(
                    K::Bm25DocTerms,
                    Box::new(move |b| {
                        let end = b.len() - 4;
                        set32(b, end, 10_000)
                    }),
                ),
            ),
            (
                "free slot twice",
                at(K::Bm25Free, Box::new(move |b| set32(b, 4, free0))),
            ),
            (
                "free slot past the docs",
                at(K::Bm25Free, Box::new(move |b| set32(b, 0, 10_000))),
            ),
            (
                "non-UTF-8 term",
                at(K::Bm25Terms, Box::new(|b| *b.last_mut().unwrap() = 0xFF)),
            ),
            (
                "non-UTF-8 id",
                at(K::Bm25Ids, Box::new(|b| *b.last_mut().unwrap() = 0xFF)),
            ),
            (
                "offsets decrease",
                at(
                    K::Bm25Terms,
                    Box::new(|b| b[8..16].copy_from_slice(&u64::MAX.to_le_bytes())),
                ),
            ),
            (
                "total length off by one",
                at(K::Bm25Counts, Box::new(|b| b[0] ^= 1)),
            ),
            (
                "doc count too high",
                at(K::Bm25Counts, Box::new(|b| b[16] += 1)),
            ),
        ];
        for (name, edit) in cases {
            let mut s = good.clone();
            edit(&mut s);
            assert!(load(&s).is_none(), "{name}");
        }
    }

    #[test]
    fn test_bm25_basic_search() {
        let mut idx = Bm25Index::new();
        idx.insert("a", "the quick brown fox jumps over the lazy dog");
        idx.insert("b", "a fast brown car races down the highway");
        idx.insert("c", "the dog sat on the mat");

        let results = idx.search("brown fox", 10);
        assert!(!results.is_empty());
        assert_eq!(results[0].0, "a");
    }

    #[test]
    fn test_bm25_relevance_ordering() {
        let mut idx = Bm25Index::new();
        idx.insert("exact", "machine learning is great");
        idx.insert("partial", "machine tools are useful");
        idx.insert("none", "the cat sat on the mat");

        let results = idx.search("machine learning", 10);
        assert_eq!(results[0].0, "exact");
        assert!(results.len() >= 2);
        // "none" should not appear or be ranked last
        assert!(results.iter().all(|r| r.0 != "none"));
    }

    #[test]
    fn test_bm25_df_counts_documents_not_occurrences() {
        // "common" occurs 5x in 2 of 3 docs. df must be 2 (documents), not 10
        // (occurrences) — an inflated df flips the IDF negative and penalizes
        // exactly the docs that match the query.
        let mut idx = Bm25Index::new();
        idx.insert("doc1", "rare word appears here today");
        idx.insert("doc2", "rare common common common common common filler");
        idx.insert("doc3", "common common common common common other filler");

        let results = idx.search("rare common", 10);
        assert_eq!(
            results[0].0, "doc2",
            "doc matching both query terms must rank first, got {results:?}"
        );
        assert!(
            results.iter().all(|(_, s)| *s >= 0.0),
            "BM25 scores must be non-negative, got {results:?}"
        );
    }

    #[test]
    fn test_bm25_term_repetition_saturates() {
        // A doc matching all three query terms once must beat a doc that
        // repeats a single query term eight times (K1 saturation).
        let mut idx = Bm25Index::new();
        idx.insert(
            "needle",
            "the quick brown fox jumps over lazy dogs in autumn weather today",
        );
        idx.insert(
            "spam",
            "fox fox fox fox fox fox fox fox with some other filler words here",
        );

        let results = idx.search("quick brown fox", 10);
        assert_eq!(
            results[0].0, "needle",
            "doc matching all query terms must outrank single-term repetition, got {results:?}"
        );
        assert!(
            results.iter().all(|(_, s)| *s >= 0.0),
            "BM25 scores must be non-negative, got {results:?}"
        );
    }

    #[test]
    fn test_bm25_empty_query() {
        let mut idx = Bm25Index::new();
        idx.insert("a", "hello world");
        let results = idx.search("", 10);
        assert!(results.is_empty());
    }

    #[test]
    fn test_bm25_no_match() {
        let mut idx = Bm25Index::new();
        idx.insert("a", "hello world");
        let results = idx.search("quantum computing", 10);
        assert!(results.is_empty());
    }

    #[test]
    fn test_bm25_upsert() {
        let mut idx = Bm25Index::new();
        idx.insert("a", "old content");
        idx.insert("a", "new content about machine learning");
        assert_eq!(idx.len(), 1);

        let results = idx.search("machine learning", 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "a");

        // old content should not match
        let results = idx.search("old content", 10);
        assert!(results.is_empty() || results[0].0 == "a");
    }

    #[test]
    fn test_bm25_delete() {
        let mut idx = Bm25Index::new();
        idx.insert("a", "hello world");
        idx.insert("b", "hello there");
        idx.remove("a");

        assert_eq!(idx.len(), 1);
        let results = idx.search("hello", 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "b");
    }

    #[test]
    fn test_bm25_ties_break_by_id() {
        let mut idx = Bm25Index::new();
        for id in ["d", "b", "e", "a", "c"] {
            idx.insert(id, "same words here");
        }
        let ids = |r: Vec<(String, f64)>| r.into_iter().map(|(id, _)| id).collect::<Vec<_>>();
        assert_eq!(ids(idx.search("words", 10)), ["a", "b", "c", "d", "e"]);
        // top_k cut keeps the smallest ids among equal scores
        assert_eq!(ids(idx.search("words", 2)), ["a", "b"]);
    }

    #[test]
    fn test_bm25_reused_slot_drops_old_terms() {
        let mut idx = Bm25Index::new();
        idx.insert("a", "alpha beta");
        idx.insert("b", "gamma delta");
        idx.remove("a");
        idx.insert("c", "epsilon zeta"); // takes a's freed slot
        assert!(idx.search("alpha", 10).is_empty());
        assert_eq!(idx.search("epsilon", 10)[0].0, "c");
        assert!(idx.contains("c") && !idx.contains("a"));
        assert_eq!(idx.len(), 2);
    }

    /// Scores must equal textbook BM25 over the live documents after any mix
    /// of inserts, upserts and removes.
    #[test]
    fn test_bm25_matches_reference_under_churn() {
        let words = [
            "red", "green", "blue", "cat", "dog", "port", "8080", "uv", "sqlite", "postgres",
        ];
        let mut seed = 7u64;
        let mut next = |m: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as usize) % m
        };
        let mut idx = Bm25Index::new();
        let mut live: HashMap<String, Vec<String>> = HashMap::new();
        for step in 0..3000 {
            let id = format!("d{}", next(200));
            if next(5) == 0 {
                idx.remove(&id);
                live.remove(&id);
            } else {
                let text: Vec<&str> = (0..next(12)).map(|_| words[next(words.len())]).collect();
                let text = text.join(" ");
                idx.insert(&id, &text);
                live.insert(id, tokenize(&text));
            }
            if step % 100 != 99 {
                continue;
            }
            assert_eq!(idx.len(), live.len());
            let query = format!(
                "{} {} {}",
                words[next(10)],
                words[next(10)],
                words[next(10)]
            );
            let n = live.len() as f64;
            let avg = live.values().map(|t| t.len()).sum::<usize>() as f64 / n;
            let mut want: Vec<(String, f64)> = live
                .iter()
                .filter_map(|(id, toks)| {
                    let mut score = 0.0;
                    let mut hit = false;
                    for q in tokenize(&query) {
                        let df = live.values().filter(|t| t.contains(&q)).count() as f64;
                        let tf = toks.iter().filter(|t| **t == q).count() as f64;
                        if tf == 0.0 {
                            continue;
                        }
                        hit = true;
                        let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                        score += idf * (tf * (K1 + 1.0))
                            / (tf + K1 * (1.0 - B + B * toks.len() as f64 / avg));
                    }
                    hit.then(|| (id.clone(), score))
                })
                .collect();
            want.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            want.truncate(15);
            let got = idx.search(&query, 15);
            assert_eq!(got.len(), want.len(), "query {query:?}");
            for ((gi, gs), (wi, ws)) in got.iter().zip(&want) {
                assert!(
                    (gs - ws).abs() < 1e-9,
                    "query {query:?}: {gi}={gs} vs {wi}={ws}"
                );
            }
        }
    }

    #[test]
    fn test_rrf_basic() {
        let vector_results = vec![
            SearchResult {
                id: "a".into(),
                score: 0.1,
                metadata: HashMap::new(),
                document: None,
            },
            SearchResult {
                id: "b".into(),
                score: 0.2,
                metadata: HashMap::new(),
                document: None,
            },
            SearchResult {
                id: "c".into(),
                score: 0.3,
                metadata: HashMap::new(),
                document: None,
            },
        ];
        let keyword_results = vec![
            ("b".to_string(), 5.0),
            ("d".to_string(), 3.0),
            ("a".to_string(), 1.0),
        ];

        let fused = reciprocal_rank_fusion(&vector_results, &keyword_results, 10, 60, 0.5);

        // "b" appears in both lists at good ranks, should be near top
        assert!(!fused.is_empty());
        let top_ids: Vec<&str> = fused.iter().map(|(id, _)| id.as_str()).collect();
        assert!(top_ids.contains(&"b"));
        assert!(top_ids.contains(&"a"));
    }

    #[test]
    fn test_rrf_alpha_weighting() {
        let vector_results = vec![SearchResult {
            id: "vec_winner".into(),
            score: 0.01,
            metadata: HashMap::new(),
            document: None,
        }];
        let keyword_results = vec![("kw_winner".to_string(), 10.0)];

        // alpha=1.0: only vector results matter
        let fused = reciprocal_rank_fusion(&vector_results, &keyword_results, 10, 60, 1.0);
        assert_eq!(fused[0].0, "vec_winner");

        // alpha=0.0: only keyword results matter
        let fused = reciprocal_rank_fusion(&vector_results, &keyword_results, 10, 60, 0.0);
        assert_eq!(fused[0].0, "kw_winner");
    }

    #[test]
    fn test_rrf_ties_break_by_id() {
        // v_i and k_i sit at the same rank in different lists, so each pair ties at alpha 0.5
        let hit = |id: String| SearchResult {
            id,
            score: 0.0,
            metadata: HashMap::new(),
            document: None,
        };
        let vector_results: Vec<SearchResult> = (0..20).map(|i| hit(format!("v{i:02}"))).collect();
        let keyword_results: Vec<(String, f64)> =
            (0..20).map(|i| (format!("k{i:02}"), 1.0)).collect();
        let fused = reciprocal_rank_fusion(&vector_results, &keyword_results, 10, 60, 0.5);
        let ids: Vec<&str> = fused.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(
            ids,
            ["k00", "v00", "k01", "v01", "k02", "v02", "k03", "v03", "k04", "v04"]
        );
    }

    #[test]
    fn test_tokenize() {
        let tokens = tokenize("Hello, World! This is a test.");
        assert!(tokens.contains(&"hello".to_string()));
        assert!(tokens.contains(&"world".to_string()));
        assert!(tokens.contains(&"test".to_string()));
        // Single-char tokens filtered out
        assert!(!tokens.contains(&"a".to_string()));
    }

    #[test]
    fn sync_of_every_changed_row_stays_linear() {
        // A re-embed moves every row, and every document shares a word: a
        // per-row remove would scan that word's whole posting list each time.
        let n = 100_000;
        let doc = |i: usize| format!("common w{i}");
        let mut saved = Bm25Index::new();
        for i in 0..n {
            saved.insert_at(&format!("d{i}"), &doc(i), i as u32);
        }
        let start = std::time::Instant::now();
        let mut sync = TextSync::new(Some(saved));
        for i in 0..n {
            sync.row(&format!("d{i}"), (n + i) as u32, Some(&doc(i)));
        }
        let (index, retokenized, dropped) = sync.finish();
        let took = start.elapsed();
        assert_eq!((retokenized, dropped), (n, 0));
        assert_eq!(index.len(), n);
        assert_eq!(index.search("w7", 5)[0].0, "d7");
        assert_eq!(index.row_of("d7"), Some(n as u32 + 7));
        assert!(took < std::time::Duration::from_secs(3), "{took:?}");
    }

    #[test]
    fn restart_forgets_rows_met_before() {
        // Open scans the rows twice when it gives up on a loaded graph; a row
        // deleted between the scans must not keep its text.
        let mut saved = Bm25Index::new();
        saved.insert_at("a", "alpha", 0);
        saved.insert_at("b", "beta", 1);
        let mut sync = TextSync::new(Some(saved));
        sync.row("a", 0, Some("alpha"));
        sync.row("b", 1, Some("beta"));
        sync.restart();
        sync.row("a", 0, Some("alpha"));
        let (index, retokenized, dropped) = sync.finish();
        assert!(index.search("beta", 5).is_empty());
        assert_eq!((index.len(), retokenized, dropped), (1, 0, 1));
    }
}
