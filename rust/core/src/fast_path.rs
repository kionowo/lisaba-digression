//! Fast-path digression detection using keyword matching.
//!
//! # How a keyword matches
//!
//! Text and keywords are cut into tokens the same way: runs of letters and
//! digits, lowercased, then stemmed (English). A keyword matches whole tokens,
//! in order, and nothing else — `car` does not match inside `cart`, and
//! `machine learning` does not match `learning machine`. Where keywords
//! overlap, the longest one starting at the earliest token wins, so
//! `machine learning` is one match and not also a match for `learning`. A
//! keyword listed by several domains scores each of them, and a tie between
//! domains goes to the one loaded first.

use crate::error::{DigressionError, DigressionResult};
use crate::limits::InputLimits;
use crate::types::{DetectionMethod, DetectionResult, DigressionLevel, DomainCategory};
use aho_corasick::{AhoCorasick, MatchKind};
use rust_stemmers::{Algorithm, Stemmer};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::debug;

/// Framing characters around every token of the text the automaton scans.
///
/// A token holds only letters and digits, so neither character occurs inside
/// one. Framing each token makes a pattern match whole tokens or nothing. The
/// automaton used to run over plain text, where `car` matched inside `cart`.
const TOKEN_START: char = '\u{1}';
const TOKEN_END: char = '\u{2}';

/// A SHA-256 digest of a detection's inputs: 32 bytes, whatever their size.
pub(crate) type CacheKey = [u8; 32];

/// The keyword configuration, as ONE thing.
///
/// The domain list, the pattern-to-domain map and the automaton built from
/// them are parts of one answer. A reload used to write them under separate
/// locks, one after the other, so a reader arriving in between saw the new map
/// with the old matcher and scored against keywords the map no longer
/// described. Behind a single lock there is no in-between.
#[derive(Default)]
struct KeywordConfig {
    /// Which configuration this is: 0 before any load, then 1, 2, … one per
    /// successful `load_keywords`.
    ///
    /// It is a field of the configuration and not a counter beside it so that
    /// reading the generation and reading the keywords is ONE acquisition of
    /// one lock. A counter read separately can be read either side of a swap,
    /// which is the whole bug this exists to close.
    generation: u64,
    /// Domain names and weights, in load order. A tie goes to the earlier one.
    domains: Vec<(String, f32)>,
    /// For each automaton pattern, every domain that lists it.
    pattern_domains: Vec<Vec<usize>>,
    /// Aho-Corasick automaton over the framed, stemmed keywords
    matcher: Option<AhoCorasick>,
}

/// Fast-path detector using keyword matching.
pub struct FastPathDetector {
    /// The keyword configuration, replaced whole.
    config: Arc<RwLock<KeywordConfig>>,
    /// Stemmer for keyword normalization
    stemmer: Stemmer,
    /// Cache for detection results.
    ///
    /// An entry has the same size whatever the caller sends: the key is a
    /// digest, and the value holds a level, a confidence and a domain name
    /// from the loaded configuration. The caller's previous domain is put back
    /// on the way out, not stored. The raw message used to be the key, so
    /// every distinct message was kept whole until its TTL ran out.
    cache: Arc<moka::future::Cache<CacheKey, DetectionResult>>,
    /// How much of a message this detector will read. See [`InputLimits`].
    limits: InputLimits,
}

impl FastPathDetector {
    /// Create a new fast-path detector, on the default input limits.
    pub fn new(cache_size: usize, cache_ttl_seconds: u64) -> Self {
        Self::with_limits(cache_size, cache_ttl_seconds, InputLimits::default())
            .expect("InputLimits::default() is valid")
    }

    /// The same, saying how much of a message to read.
    ///
    /// Returns `ConfigurationError` when the limits allow no message at all.
    pub fn with_limits(
        cache_size: usize,
        cache_ttl_seconds: u64,
        limits: InputLimits,
    ) -> DigressionResult<Self> {
        limits.validate()?;
        let cache = moka::future::Cache::builder()
            .max_capacity(cache_size as u64)
            .time_to_live(std::time::Duration::from_secs(cache_ttl_seconds))
            .build();

        Ok(Self {
            config: Arc::new(RwLock::new(KeywordConfig::default())),
            stemmer: Stemmer::create(Algorithm::English),
            cache: Arc::new(cache),
            limits,
        })
    }

    /// The input limits this detector was built with.
    pub fn limits(&self) -> InputLimits {
        self.limits
    }

    /// Returns true once keywords have been loaded (matcher is built).
    ///
    /// Callers wrapping a fast-path strategy should consult this before
    /// invoking `detect()` so an empty matcher does not silently return a
    /// `Continuation` verdict for every message.
    pub async fn has_keywords(&self) -> bool {
        self.config.read().await.matcher.is_some()
    }

    /// Load keywords from domain categories, replacing whatever was there.
    ///
    /// Returns `ConfigurationError`, and leaves the detector as it was, when a
    /// weight is not a finite number of 0 or more, a domain name appears
    /// twice, or a keyword has no letter or digit and so could never match.
    ///
    /// **Three things had to change about how this lands.**
    ///
    /// *The cache outlived the configuration.* A verdict computed under the old
    /// keywords stayed in the result cache until its TTL ran out — an hour by
    /// default. So an operator who fixed a domain mapping and re-sent the same
    /// message got the old answer back, with nothing to say why, and the fix
    /// appeared not to have worked.
    ///
    /// *The parts were installed separately.* They are now installed under one
    /// guard, so a reader sees the whole of one configuration or the whole of
    /// the other.
    ///
    /// *The cache is cleared AFTER, and only on success.* Clearing first would
    /// throw away good answers on a load that then fails on a bad pattern,
    /// leaving the detector with its old keywords and an empty cache — slower,
    /// for nothing.
    pub async fn load_keywords(&self, categories: Vec<DomainCategory>) -> DigressionResult<()> {
        let mut domains: Vec<(String, f32)> = Vec::with_capacity(categories.len());
        let mut names: HashSet<String> = HashSet::with_capacity(categories.len());
        let mut patterns: Vec<String> = Vec::new();
        let mut pattern_ids: HashMap<String, usize> = HashMap::new();
        let mut pattern_domains: Vec<Vec<usize>> = Vec::new();

        for category in categories {
            category.validate()?;
            if !names.insert(category.name.clone()) {
                return Err(DigressionError::ConfigurationError(format!(
                    "domain {:?} is listed twice",
                    category.name
                )));
            }

            let domain = domains.len();
            for keyword in &category.keywords {
                // Normalised once, here. Detection never normalises a keyword.
                let pattern = self.frame_tokens(keyword);
                if pattern.is_empty() {
                    return Err(DigressionError::ConfigurationError(format!(
                        "keyword {keyword:?} in domain {:?} has no letter or digit, \
                         so it can never match",
                        category.name
                    )));
                }
                let next_id = patterns.len();
                let id = *pattern_ids.entry(pattern).or_insert_with_key(|pattern| {
                    patterns.push(pattern.clone());
                    pattern_domains.push(Vec::new());
                    next_id
                });
                // A domain's keywords are read together, so a keyword it lists
                // twice is always the last entry here: it counts once.
                if pattern_domains[id].last() != Some(&domain) {
                    pattern_domains[id].push(domain);
                }
            }
            domains.push((category.name, category.weight));
        }

        // Built before anything is replaced: a matcher that cannot be built
        // leaves the detector exactly as it was.
        let matcher = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(&patterns)
            .map_err(|e| {
                DigressionError::ConfigurationError(format!(
                    "Failed to build keyword matcher: {}",
                    e
                ))
            })?;

        let count = domains.len();
        {
            // One guard over every part, so the configuration is never half-replaced.
            let mut installed = self.config.write().await;
            *installed = KeywordConfig {
                generation: installed.generation + 1,
                domains,
                pattern_domains,
                matcher: Some(matcher),
            };
        }

        // Now, and not before: every cached verdict was computed under the
        // configuration that has just been replaced.
        //
        // Correctness no longer rests on this line — the generation is in the
        // key, so nothing looks those entries up again. It stays because they
        // would otherwise occupy the cache until their TTL ran out, evicting
        // answers that are still wanted.
        self.cache.invalidate_all();

        debug!("Loaded {} domain categories for fast-path detection", count);
        Ok(())
    }

    /// Detect digression using keyword matching
    pub async fn detect(
        &self,
        message: &str,
        previous_domain: Option<&str>,
    ) -> DigressionResult<DetectionResult> {
        // Looked up under the generation loaded NOW; stored under the one that
        // actually did the scoring. Between those two lines the keywords can be
        // replaced, and when they are the two numbers differ — the answer is
        // returned, because it was computed against the keywords in force, and
        // it is filed under those keywords and not under the ones this lookup
        // asked about.
        // Cut BEFORE the key is computed. Framing and scanning grow with the
        // message, so an unbounded one is unbounded work on the request path;
        // and two messages differing only past the cut are read identically,
        // so they are one cache entry and not two.
        let message = self.limits.message(message);
        let lookup_key = Self::cache_key(self.generation().await, message, previous_domain);
        let result = match self.cache.get(&lookup_key).await {
            Some(cached) => {
                debug!("Cache hit for fast-path detection");
                cached
            }
            None => {
                let text = self.frame_tokens(message);
                let (generation, detected_domain, domain_scores) =
                    self.score_domains(&text).await?;
                let (level, confidence) = self.calculate_digression(
                    previous_domain,
                    detected_domain.as_deref(),
                    &domain_scores,
                );

                let mut result = DetectionResult::new(level, confidence, DetectionMethod::FastPath);
                // No keyword matched: no domain. This used to be `Some("")`,
                // which a hybrid detector took for an answer.
                result.detected_domain = detected_domain;
                let store_key = Self::cache_key(generation, message, previous_domain);
                self.cache.insert(store_key, result.clone()).await;
                result
            }
        };

        Ok(DetectionResult {
            previous_domain: previous_domain.map(str::to_string),
            ..result
        })
    }

    /// The cache key for one detection: a digest of the keyword generation,
    /// the previous domain and the message, each unambiguous about where it
    /// ends.
    ///
    /// The generation is in the key because a verdict is only an answer about
    /// the keywords that produced it. `load_keywords` empties the cache, and
    /// that is not enough on its own: a detection already past its cache miss
    /// scores against the old keywords and inserts AFTER the emptying, so a
    /// verdict from the replaced configuration sits in the cache and is served
    /// for the whole TTL. With the generation in the key that entry is filed
    /// under a number nothing looks up again.
    pub(crate) fn cache_key(
        generation: u64,
        message: &str,
        previous_domain: Option<&str>,
    ) -> CacheKey {
        let mut hasher = Sha256::new();
        hasher.update(generation.to_le_bytes());
        match previous_domain {
            None => hasher.update([0u8]),
            Some(domain) => {
                hasher.update([1u8]);
                hasher.update((domain.len() as u64).to_le_bytes());
                hasher.update(domain.as_bytes());
            }
        }
        hasher.update(message.as_bytes());
        hasher.finalize().into()
    }

    /// The generation of the keywords currently loaded: 0 before any load,
    /// then one more per successful `load_keywords`.
    pub(crate) async fn generation(&self) -> u64 {
        self.config.read().await.generation
    }

    /// Put a verdict in the cache under a chosen generation.
    ///
    /// This is how a test reproduces the losing interleaving with no threads
    /// and no timing: a detection that scored under generation N and inserts
    /// after N+1 was installed lands exactly here.
    #[cfg(test)]
    pub(crate) async fn insert_for_generation(
        &self,
        generation: u64,
        message: &str,
        previous_domain: Option<&str>,
        result: DetectionResult,
    ) {
        let key = Self::cache_key(generation, message, previous_domain);
        self.cache.insert(key, result).await;
        self.cache.run_pending_tasks().await;
    }

    #[cfg(test)]
    pub(crate) async fn cached_entries(&self) -> u64 {
        self.cache.run_pending_tasks().await;
        self.cache.entry_count()
    }

    /// The best domain, and every matched domain's score normalised to the best.
    async fn score_domains(
        &self,
        text: &str,
    ) -> DigressionResult<(u64, Option<String>, HashMap<String, f32>)> {
        // One guard, held across the whole scoring pass: the matcher and the map
        // it was built from must be the same generation from first match to
        // last. The generation is read from under the same guard and returned,
        // so the caller files the answer under the keywords that gave it.
        let installed = self.config.read().await;
        let matcher = installed.matcher.as_ref().ok_or_else(|| {
            DigressionError::ConfigurationError("Keyword matcher not initialized".to_string())
        })?;

        // A match scores the domains that list its pattern, and no others. It
        // used to be tested by substring against every keyword of every domain,
        // so `gram` scored on `programming`, and the work grew with matches
        // times the whole catalogue.
        //
        // Summed in f64: finite f32 weights cannot add up to infinity there.
        let mut totals: HashMap<usize, f64> = HashMap::new();
        for mat in matcher.find_iter(text) {
            for &domain in &installed.pattern_domains[mat.pattern().as_usize()] {
                *totals.entry(domain).or_insert(0.0) += f64::from(installed.domains[domain].1);
            }
        }

        // The highest total; on a tie, the domain loaded first.
        let best = totals
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0)))
            .map(|(&domain, &total)| (domain, total));
        let max = best.map_or(0.0, |(_, total)| total);

        let scores = totals
            .iter()
            .map(|(&domain, &total)| {
                let score = if max > 0.0 { total / max } else { total };
                (installed.domains[domain].0.clone(), score as f32)
            })
            .collect();

        Ok((
            installed.generation,
            best.map(|(domain, _)| installed.domains[domain].0.clone()),
            scores,
        ))
    }

    fn calculate_digression(
        &self,
        previous_domain: Option<&str>,
        detected_domain: Option<&str>,
        scores: &HashMap<String, f32>,
    ) -> (DigressionLevel, f32) {
        match (previous_domain, detected_domain) {
            (None, None) => (DigressionLevel::Continuation, 0.5),
            (None, Some(_)) => (DigressionLevel::MinorShift, 0.6),
            (Some(prev), Some(detected)) if prev == detected => {
                let confidence = scores.get(detected).copied().unwrap_or(0.7);
                (DigressionLevel::Continuation, confidence)
            }
            (Some(prev), Some(detected)) => {
                let prev_score = scores.get(prev).copied().unwrap_or(0.0);
                let detected_score = scores.get(detected).copied().unwrap_or(0.0);

                let score_diff = (detected_score - prev_score).abs();
                let level = if score_diff < 0.3 {
                    DigressionLevel::MinorShift
                } else if score_diff < 0.6 {
                    DigressionLevel::MajorShift
                } else {
                    DigressionLevel::CompleteChange
                };

                (level, detected_score.max(0.5))
            }
            (Some(_), None) => (DigressionLevel::MajorShift, 0.4),
        }
    }

    /// Cut `text` into lowercased, stemmed tokens of letters and digits, each
    /// framed by `TOKEN_START` and `TOKEN_END`.
    fn frame_tokens(&self, text: &str) -> String {
        let mut framed = String::with_capacity(text.len() + 2);
        for token in text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|token| !token.is_empty())
        {
            framed.push(TOKEN_START);
            framed.push_str(&self.stemmer.stem(&token.to_lowercase()));
            framed.push(TOKEN_END);
        }
        framed
    }
}
