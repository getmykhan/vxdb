use std::collections::HashMap;

use crate::types::SearchResult;

/// BM25 parameters
const K1: f64 = 1.2;
const B: f64 = 0.75;

/// In-memory BM25 index for keyword search.
///
/// Documents live in integer slots, so postings hold `(slot, tf)` pairs
/// instead of id strings. The total token count is kept as a running sum,
/// which makes insert and remove independent of collection size.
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
        }
    }

    pub fn insert(&mut self, id: &str, text: &str) {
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
                (self.ids.len() - 1) as u32
            }
        };
        for (&term, &count) in &tf {
            self.postings[term as usize].push((slot, count));
        }
        let s = slot as usize;
        self.ids[s] = Some(id.to_string());
        self.lens[s] = len as u32;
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
        let rank = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| id(a.0).cmp(id(b.0)));
        let mut hits: Vec<(u32, f64)> = scores.into_iter().collect();
        if hits.len() > top_k {
            hits.select_nth_unstable_by(top_k - 1, rank);
            hits.truncate(top_k);
        }
        hits.sort_unstable_by(rank);

        hits.into_iter().map(|(slot, s)| (id(slot).to_string(), s)).collect()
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
        let words = ["red", "green", "blue", "cat", "dog", "port", "8080", "uv", "sqlite", "postgres"];
        let mut seed = 7u64;
        let mut next = |m: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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
            let query = format!("{} {} {}", words[next(10)], words[next(10)], words[next(10)]);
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
                        score += idf * (tf * (K1 + 1.0)) / (tf + K1 * (1.0 - B + B * toks.len() as f64 / avg));
                    }
                    hit.then(|| (id.clone(), score))
                })
                .collect();
            want.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            want.truncate(15);
            let got = idx.search(&query, 15);
            assert_eq!(got.len(), want.len(), "query {query:?}");
            for ((gi, gs), (wi, ws)) in got.iter().zip(&want) {
                assert!((gs - ws).abs() < 1e-9, "query {query:?}: {gi}={gs} vs {wi}={ws}");
            }
        }
    }

    #[test]
    fn test_rrf_basic() {
        let vector_results = vec![
            SearchResult { id: "a".into(), score: 0.1, metadata: HashMap::new(), document: None },
            SearchResult { id: "b".into(), score: 0.2, metadata: HashMap::new(), document: None },
            SearchResult { id: "c".into(), score: 0.3, metadata: HashMap::new(), document: None },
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
        let vector_results = vec![
            SearchResult { id: "vec_winner".into(), score: 0.01, metadata: HashMap::new(), document: None },
        ];
        let keyword_results = vec![
            ("kw_winner".to_string(), 10.0),
        ];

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
        let hit = |id: String| SearchResult { id, score: 0.0, metadata: HashMap::new(), document: None };
        let vector_results: Vec<SearchResult> = (0..20).map(|i| hit(format!("v{i:02}"))).collect();
        let keyword_results: Vec<(String, f64)> = (0..20).map(|i| (format!("k{i:02}"), 1.0)).collect();
        let fused = reciprocal_rank_fusion(&vector_results, &keyword_results, 10, 60, 0.5);
        let ids: Vec<&str> = fused.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["k00", "v00", "k01", "v01", "k02", "v02", "k03", "v03", "k04", "v04"]);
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
}
