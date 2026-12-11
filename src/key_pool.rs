use crate::config::KeyConfig;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// Window within which consecutive generic 429s escalate backoff.
const CONSECUTIVE_429_WINDOW_SECS: u64 = 120;
const SOFT_FALLBACK_MAX_REMAINING_SECS: u64 = 15;
const DAILY_CONSECUTIVE_THRESHOLD: u32 = 8;

#[derive(Debug, Clone, Copy)]
pub struct CooldownPolicy {
    pub cooldown_429_secs: u64,
    pub cooldown_daily_secs: u64,
    pub cooldown_5xx_secs: u64,
}

#[derive(Debug, Clone, Default)]
pub struct ModelCooldown {
    pub until: u64,
    pub is_daily: bool,
    pub consecutive_429: u32,
    pub last_429_at: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct KeyEntry {
    pub id: String,
    pub key: String,
    pub label: String,
    pub enabled: bool,
    pub success_count: u64,
    pub fail_count: u64,
    pub consecutive_429: u32,
    pub last_429_at: Option<u64>,
    pub last_error: Option<String>,
    /// Key-wide cooldown (used for 401/403/5xx/transport errors).
    pub cooldown_until: Option<u64>,
    /// Key-wide severe lockout flag (401/403 invalid key — never soft-fallback).
    pub is_hard_locked: bool,
    /// Per-model 429 cooldowns so rate limits on e.g. gemini-2.5-pro do not block flash or countTokens.
    pub model_cooldowns: HashMap<String, ModelCooldown>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedKey {
    pub id: String,
    pub key: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolExhausted {
    pub enabled_count: usize,
    pub min_retry_after_secs: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct KeySnapshot {
    pub id: String,
    pub masked_key: String,
    pub label: String,
    pub enabled: bool,
    pub success_count: u64,
    pub fail_count: u64,
    pub consecutive_429: u32,
    pub last_error: Option<String>,
    pub cooldown_until: Option<u64>,
    pub cooldown_remaining_secs: u64,
}

#[derive(Clone)]
pub struct KeyPool {
    entries: Arc<RwLock<Vec<KeyEntry>>>,
    cursor: Arc<AtomicUsize>,
    next_id: Arc<AtomicU64>,
    policy: Arc<RwLock<CooldownPolicy>>,
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Mask an API key for safe display (e.g. `AIzaSy****1234`).
pub fn mask_key(key: &str) -> String {
    let chars: Vec<char> = key.chars().collect();
    if chars.len() <= 8 {
        return "****".to_string();
    }
    let prefix: String = chars.iter().take(6).collect();
    let suffix: String = chars.iter().skip(chars.len() - 4).collect();
    format!("{prefix}****{suffix}")
}

/// Strip raw key occurrences from error strings before storing or returning.
pub fn redact_key(text: &str, key: &str) -> String {
    if key.is_empty() {
        return text.to_string();
    }
    text.replace(key, &mask_key(key))
}

#[derive(Debug, PartialEq, Eq)]
enum RateLimitClass {
    DailyExhausted,
    RetryAfterSecs(u64),
    GenericRpm,
}

fn parse_leading_seconds(s: &str) -> Option<u64> {
    let trimmed = s.trim_start_matches(|c: char| !c.is_ascii_digit());
    let num_end = trimmed
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(trimmed.len());
    if num_end == 0 {
        return None;
    }
    let val: f64 = trimmed[..num_end].parse().ok()?;
    if !val.is_finite() || val <= 0.0 {
        return None;
    }
    Some(val.ceil() as u64)
}

/// Inspect Google Gemini 429 error text to distinguish daily quota exhaustion (PerDay/RPD)
/// from short-lived RPM/TPM limits and extract `retryDelay` hints when present.
fn classify_429_reason(reason: &str) -> RateLimitClass {
    let lower = reason.to_ascii_lowercase();
    if lower.contains("perday")
        || lower.contains("per_day")
        || lower.contains("requestsperday")
        || lower.contains("limit: 0")
    {
        return RateLimitClass::DailyExhausted;
    }

    if let Some(idx) = lower.find("retrydelay") {
        if let Some(secs) = parse_leading_seconds(&reason[idx..]) {
            return RateLimitClass::RetryAfterSecs(secs.clamp(2, 120));
        }
    }
    if let Some(idx) = lower.find("retry in ") {
        if let Some(secs) = parse_leading_seconds(&reason[idx..]) {
            return RateLimitClass::RetryAfterSecs(secs.clamp(2, 120));
        }
    }

    RateLimitClass::GenericRpm
}

impl KeyPool {
    pub fn from_configs(configs: &[KeyConfig], policy: CooldownPolicy) -> Self {
        let mut entries = Vec::with_capacity(configs.len());
        let mut seq: u64 = 1;
        for kc in configs {
            let trimmed = kc.key.trim();
            if trimmed.is_empty() {
                continue;
            }
            let label = if kc.label.trim().is_empty() {
                format!("key-{seq}")
            } else {
                kc.label.trim().to_string()
            };
            entries.push(KeyEntry {
                id: format!("k{seq}"),
                key: trimmed.to_string(),
                label,
                enabled: kc.enabled,
                success_count: 0,
                fail_count: 0,
                consecutive_429: 0,
                last_429_at: None,
                last_error: None,
                cooldown_until: None,
                is_hard_locked: false,
                model_cooldowns: HashMap::new(),
            });
            seq += 1;
        }
        Self {
            entries: Arc::new(RwLock::new(entries)),
            cursor: Arc::new(AtomicUsize::new(0)),
            next_id: Arc::new(AtomicU64::new(seq)),
            policy: Arc::new(RwLock::new(policy)),
        }
    }

    pub fn update_policy(&self, policy: CooldownPolicy) {
        if let Ok(mut guard) = self.policy.write() {
            *guard = policy;
        }
    }

    fn current_policy(&self) -> CooldownPolicy {
        self.policy
            .read()
            .map(|p| *p)
            .unwrap_or(CooldownPolicy {
                cooldown_429_secs: 15,
                cooldown_daily_secs: 3600,
                cooldown_5xx_secs: 30,
            })
    }

    pub fn enabled_count(&self) -> usize {
        match self.entries.read() {
            Ok(guard) => guard.iter().filter(|e| e.enabled).count(),
            Err(_) => 0,
        }
    }

    pub fn pick_next_key(&self, exclude_ids: &[String]) -> Result<SelectedKey, PoolExhausted> {
        self.pick_next_key_for_model_at(None, exclude_ids, now_unix_secs())
    }

    pub fn pick_next_key_for_model(
        &self,
        model: Option<&str>,
        exclude_ids: &[String],
    ) -> Result<SelectedKey, PoolExhausted> {
        self.pick_next_key_for_model_at(model, exclude_ids, now_unix_secs())
    }

    pub fn pick_next_key_at(
        &self,
        exclude_ids: &[String],
        now: u64,
    ) -> Result<SelectedKey, PoolExhausted> {
        self.pick_next_key_for_model_at(None, exclude_ids, now)
    }

    pub fn pick_next_key_for_model_at(
        &self,
        model: Option<&str>,
        exclude_ids: &[String],
        now: u64,
    ) -> Result<SelectedKey, PoolExhausted> {
        let guard = match self.entries.read() {
            Ok(g) => g,
            Err(_) => {
                return Err(PoolExhausted {
                    enabled_count: 0,
                    min_retry_after_secs: 0,
                });
            }
        };

        let len = guard.len();
        if len == 0 {
            return Err(PoolExhausted {
                enabled_count: 0,
                min_retry_after_secs: 0,
            });
        }

        let start = self.cursor.fetch_add(1, Ordering::Relaxed) % len;
        let mut enabled_count = 0usize;
        let mut min_remaining: Option<u64> = None;
        let mut best_soft_fallback: Option<(u64, SelectedKey)> = None;

        for offset in 0..len {
            let entry = &guard[(start + offset) % len];
            if !entry.enabled {
                continue;
            }
            enabled_count += 1;

            if exclude_ids.iter().any(|id| id == &entry.id) {
                continue;
            }

            // 1. Check key-wide cooldown (5xx / transport / 401-403).
            let key_rem = entry
                .cooldown_until
                .filter(|&u| u > now)
                .map(|u| u - now)
                .unwrap_or(0);

            // 2. Check per-model 429 cooldown when a model is specified.
            let (model_rem, model_daily) = if let Some(m) = model {
                entry
                    .model_cooldowns
                    .get(m)
                    .filter(|mc| mc.until > now)
                    .map(|mc| (mc.until - now, mc.is_daily))
                    .unwrap_or((0, false))
            } else {
                (0, false)
            };

            let effective_rem = key_rem.max(model_rem);
            if effective_rem > 0 {
                min_remaining = Some(match min_remaining {
                    Some(cur) => cur.min(effective_rem),
                    None => effective_rem,
                });

                // Soft-cooldown fallback (inspired by gemini-balance):
                // If this key is only in a short non-daily RPM cooldown (<= 15s) and not hard-locked,
                // keep the earliest-recovering key as fallback when all keys are cooling down.
                if !entry.is_hard_locked
                    && !model_daily
                    && key_rem == 0
                    && effective_rem <= SOFT_FALLBACK_MAX_REMAINING_SECS
                {
                    let replace = best_soft_fallback
                        .as_ref()
                        .map(|(best_rem, _)| effective_rem < *best_rem)
                        .unwrap_or(true);
                    if replace {
                        best_soft_fallback = Some((
                            effective_rem,
                            SelectedKey {
                                id: entry.id.clone(),
                                key: entry.key.clone(),
                                label: entry.label.clone(),
                            },
                        ));
                    }
                }
                continue;
            }

            return Ok(SelectedKey {
                id: entry.id.clone(),
                key: entry.key.clone(),
                label: entry.label.clone(),
            });
        }

        // Only allow soft fallback on initial selection (exclude_ids empty) so a single request
        // never hammers the same cooling key after already trying keys in this request.
        if exclude_ids.is_empty() {
            if let Some((_, fallback_key)) = best_soft_fallback {
                return Ok(fallback_key);
            }
        }

        if min_remaining.is_none() {
            for entry in guard.iter().filter(|e| e.enabled) {
                let key_rem = entry
                    .cooldown_until
                    .filter(|&u| u > now)
                    .map(|u| u - now)
                    .unwrap_or(0);
                let model_rem = model
                    .and_then(|m| entry.model_cooldowns.get(m))
                    .filter(|mc| mc.until > now)
                    .map(|mc| mc.until - now)
                    .unwrap_or(0);
                let rem = key_rem.max(model_rem);
                if rem > 0 {
                    min_remaining = Some(match min_remaining {
                        Some(cur) => cur.min(rem),
                        None => rem,
                    });
                }
            }
        }

        Err(PoolExhausted {
            enabled_count,
            min_retry_after_secs: min_remaining.unwrap_or(0),
        })
    }

    pub fn record_success(&self, id: &str) {
        self.record_success_for_model(id, None);
    }

    pub fn record_success_for_model(&self, id: &str, model: Option<&str>) {
        if let Ok(mut guard) = self.entries.write() {
            if let Some(entry) = guard.iter_mut().find(|e| e.id == id) {
                entry.success_count = entry.success_count.saturating_add(1);
                entry.consecutive_429 = 0;
                entry.last_429_at = None;
                entry.cooldown_until = None;
                entry.is_hard_locked = false;
                entry.last_error = None;
                if let Some(m) = model {
                    entry.model_cooldowns.remove(m);
                }
            }
        }
    }

    pub fn record_failure(&self, id: &str, status: Option<u16>, reason: &str) {
        self.record_failure_for_model_at(id, None, status, reason, now_unix_secs());
    }

    pub fn record_failure_for_model(
        &self,
        id: &str,
        model: Option<&str>,
        status: Option<u16>,
        reason: &str,
    ) {
        self.record_failure_for_model_at(id, model, status, reason, now_unix_secs());
    }

    pub fn record_failure_at(&self, id: &str, status: Option<u16>, reason: &str, now: u64) {
        self.record_failure_for_model_at(id, None, status, reason, now);
    }

    pub fn record_failure_for_model_at(
        &self,
        id: &str,
        model: Option<&str>,
        status: Option<u16>,
        reason: &str,
        now: u64,
    ) {
        let policy = self.current_policy();
        if let Ok(mut guard) = self.entries.write() {
            if let Some(entry) = guard.iter_mut().find(|e| e.id == id) {
                entry.fail_count = entry.fail_count.saturating_add(1);
                let safe_reason = redact_key(reason, &entry.key);
                let truncated: String = safe_reason.chars().take(240).collect();
                entry.last_error = Some(truncated);

                match status {
                    Some(429) => {
                        let class = classify_429_reason(reason);
                        let target_model = model.unwrap_or("_global").to_string();
                        let mc = entry.model_cooldowns.entry(target_model).or_default();

                        let within_window = mc
                            .last_429_at
                            .map(|prev| now.saturating_sub(prev) <= CONSECUTIVE_429_WINDOW_SECS)
                            .unwrap_or(false);
                        if within_window {
                            mc.consecutive_429 = mc.consecutive_429.saturating_add(1);
                        } else {
                            mc.consecutive_429 = 1;
                        }
                        mc.last_429_at = Some(now);
                        entry.consecutive_429 = mc.consecutive_429;
                        entry.last_429_at = Some(now);

                        let (duration, is_daily) = match class {
                            RateLimitClass::DailyExhausted => (policy.cooldown_daily_secs, true),
                            RateLimitClass::RetryAfterSecs(s) => (s, false),
                            RateLimitClass::GenericRpm => {
                                if mc.consecutive_429 >= DAILY_CONSECUTIVE_THRESHOLD {
                                    (policy.cooldown_daily_secs, true)
                                } else {
                                    // Gentle stepped RPM backoff: 1st -> <=10s, 2nd -> <=25s, 3rd+ -> configured cooldown_429_secs.
                                    let dur = match mc.consecutive_429 {
                                        1 => policy.cooldown_429_secs.min(10),
                                        2 => policy.cooldown_429_secs.min(25),
                                        _ => policy.cooldown_429_secs,
                                    };
                                    (dur.max(2), false)
                                }
                            }
                        };

                        mc.is_daily = is_daily;
                        mc.until = now.saturating_add(duration);

                        // Also prune expired entries to keep HashMap tiny.
                        entry.model_cooldowns.retain(|_, v| v.until > now);
                    }
                    Some(401 | 403) => {
                        entry.is_hard_locked = true;
                        entry.cooldown_until =
                            Some(now.saturating_add(policy.cooldown_daily_secs));
                    }
                    Some(500 | 502 | 503 | 504) | None => {
                        entry.cooldown_until =
                            Some(now.saturating_add(policy.cooldown_5xx_secs));
                    }
                    _ => {}
                }
            }
        }
    }

    pub fn get_key_by_id(&self, id: &str) -> Option<SelectedKey> {
        self.entries.read().ok().and_then(|guard| {
            guard.iter().find(|e| e.id == id).map(|e| SelectedKey {
                id: e.id.clone(),
                key: e.key.clone(),
                label: e.label.clone(),
            })
        })
    }

    fn snapshot_entry(e: &KeyEntry, now: u64) -> KeySnapshot {
        let key_rem = e
            .cooldown_until
            .map(|u| u.saturating_sub(now))
            .unwrap_or(0);
        let max_model_until = e
            .model_cooldowns
            .values()
            .map(|mc| mc.until)
            .filter(|&u| u > now)
            .max();
        let model_rem = max_model_until.map(|u| u.saturating_sub(now)).unwrap_or(0);
        let rem = key_rem.max(model_rem);
        let effective_until = if rem > 0 {
            match (e.cooldown_until, max_model_until) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        } else {
            None
        };

        KeySnapshot {
            id: e.id.clone(),
            masked_key: mask_key(&e.key),
            label: e.label.clone(),
            enabled: e.enabled,
            success_count: e.success_count,
            fail_count: e.fail_count,
            consecutive_429: e.consecutive_429,
            last_error: e.last_error.clone(),
            cooldown_until: effective_until,
            cooldown_remaining_secs: rem,
        }
    }

    pub fn get_snapshot_by_id(&self, id: &str) -> Option<KeySnapshot> {
        let now = now_unix_secs();
        self.entries
            .read()
            .ok()
            .and_then(|guard| guard.iter().find(|e| e.id == id).map(|e| Self::snapshot_entry(e, now)))
    }

    pub fn snapshot(&self) -> Vec<KeySnapshot> {
        let now = now_unix_secs();
        match self.entries.read() {
            Ok(guard) => guard.iter().map(|e| Self::snapshot_entry(e, now)).collect(),
            Err(_) => Vec::new(),
        }
    }

    pub fn add_key(&self, raw_key: &str, label: Option<&str>) -> Result<KeySnapshot, String> {
        let trimmed = raw_key.trim();
        if trimmed.is_empty() {
            return Err("API key must not be empty".to_string());
        }
        let mut guard = self
            .entries
            .write()
            .map_err(|_| "key pool lock poisoned".to_string())?;

        if guard.iter().any(|e| e.key == trimmed) {
            return Err("API key already exists in pool".to_string());
        }

        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let id = format!("k{seq}");
        let lbl = label
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("key-{seq}"));

        let entry = KeyEntry {
            id: id.clone(),
            key: trimmed.to_string(),
            label: lbl.clone(),
            enabled: true,
            success_count: 0,
            fail_count: 0,
            consecutive_429: 0,
            last_429_at: None,
            last_error: None,
            cooldown_until: None,
            is_hard_locked: false,
            model_cooldowns: HashMap::new(),
        };
        guard.push(entry);

        Ok(KeySnapshot {
            id,
            masked_key: mask_key(trimmed),
            label: lbl,
            enabled: true,
            success_count: 0,
            fail_count: 0,
            consecutive_429: 0,
            last_error: None,
            cooldown_until: None,
            cooldown_remaining_secs: 0,
        })
    }

    pub fn remove_key(&self, id: &str) -> Result<bool, String> {
        let mut guard = self
            .entries
            .write()
            .map_err(|_| "key pool lock poisoned".to_string())?;
        let before = guard.len();
        guard.retain(|e| e.id != id);
        Ok(guard.len() < before)
    }

    pub fn set_enabled(&self, id: &str, enabled: bool) -> Result<bool, String> {
        let mut guard = self
            .entries
            .write()
            .map_err(|_| "key pool lock poisoned".to_string())?;
        if let Some(entry) = guard.iter_mut().find(|e| e.id == id) {
            entry.enabled = enabled;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn clear_cooldown(&self, id: &str) -> Result<bool, String> {
        let mut guard = self
            .entries
            .write()
            .map_err(|_| "key pool lock poisoned".to_string())?;
        if let Some(entry) = guard.iter_mut().find(|e| e.id == id) {
            entry.cooldown_until = None;
            entry.is_hard_locked = false;
            entry.consecutive_429 = 0;
            entry.last_429_at = None;
            entry.model_cooldowns.clear();
            return Ok(true);
        }
        Ok(false)
    }

    pub fn reset_counts(&self, id: &str) -> Result<bool, String> {
        let mut guard = self
            .entries
            .write()
            .map_err(|_| "key pool lock poisoned".to_string())?;
        if let Some(entry) = guard.iter_mut().find(|e| e.id == id) {
            entry.success_count = 0;
            entry.fail_count = 0;
            entry.consecutive_429 = 0;
            entry.last_429_at = None;
            entry.last_error = None;
            entry.cooldown_until = None;
            entry.is_hard_locked = false;
            entry.model_cooldowns.clear();
            return Ok(true);
        }
        Ok(false)
    }

    pub fn clear_all_cooldowns(&self) -> Result<usize, String> {
        let mut guard = self
            .entries
            .write()
            .map_err(|_| "key pool lock poisoned".to_string())?;
        let mut cleared = 0usize;
        for entry in guard.iter_mut() {
            if entry.cooldown_until.is_some()
                || entry.consecutive_429 > 0
                || !entry.model_cooldowns.is_empty()
            {
                entry.cooldown_until = None;
                entry.is_hard_locked = false;
                entry.consecutive_429 = 0;
                entry.last_429_at = None;
                entry.model_cooldowns.clear();
                cleared += 1;
            }
        }
        Ok(cleared)
    }

    pub fn to_key_configs(&self) -> Vec<KeyConfig> {
        match self.entries.read() {
            Ok(guard) => guard
                .iter()
                .map(|e| KeyConfig {
                    key: e.key.clone(),
                    label: e.label.clone(),
                    enabled: e.enabled,
                })
                .collect(),
            Err(_) => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_policy() -> CooldownPolicy {
        CooldownPolicy {
            cooldown_429_secs: 60,
            cooldown_daily_secs: 3600,
            cooldown_5xx_secs: 30,
        }
    }

    fn make_pool(n: usize) -> KeyPool {
        let configs: Vec<KeyConfig> = (1..=n)
            .map(|i| KeyConfig {
                key: format!("AIzaSyKeyNumber0000000{i}"),
                label: format!("k-{i}"),
                enabled: true,
            })
            .collect();
        KeyPool::from_configs(&configs, test_policy())
    }

    #[test]
    fn round_robin_and_per_model_cooldown() {
        let pool = make_pool(3);
        let k1 = pool.pick_next_key_for_model_at(Some("gemini-2.5-pro"), &[], 1000).ok();
        let k2 = pool.pick_next_key_for_model_at(Some("gemini-2.5-pro"), &[], 1000).ok();
        let k3 = pool.pick_next_key_for_model_at(Some("gemini-2.5-pro"), &[], 1000).ok();
        assert_eq!(k1.as_ref().map(|k| k.id.as_str()), Some("k1"));
        assert_eq!(k2.as_ref().map(|k| k.id.as_str()), Some("k2"));
        assert_eq!(k3.as_ref().map(|k| k.id.as_str()), Some("k3"));

        // Put k1 in 429 cooldown for gemini-2.5-pro -> skips k1 for pro, but still usable for flash!
        pool.record_failure_for_model_at("k1", Some("gemini-2.5-pro"), Some(429), "rate limited", 1000);
        let next_pro = pool.pick_next_key_for_model_at(Some("gemini-2.5-pro"), &[], 1005).ok();
        assert_eq!(next_pro.as_ref().map(|k| k.id.as_str()), Some("k2"));

        let exclude_others = vec!["k2".to_string(), "k3".to_string()];
        let flash_k1 = pool
            .pick_next_key_for_model_at(Some("gemini-2.5-flash"), &exclude_others, 1005)
            .ok();
        assert_eq!(flash_k1.as_ref().map(|k| k.id.as_str()), Some("k1"));

        // Generic 1st 429 is 10s, so by 1011 k1 is ready again for pro.
        let recovered = pool
            .pick_next_key_for_model_at(Some("gemini-2.5-pro"), &exclude_others, 1011)
            .ok();
        assert_eq!(recovered.as_ref().map(|k| k.id.as_str()), Some("k1"));
    }

    #[test]
    fn parses_per_day_and_retry_delay_and_soft_fallback() {
        assert_eq!(
            classify_429_reason(r#"{"error":{"message":"Quota exceeded for quota_metric: GenerateRequestsPerDayPerProjectPerModel"}}"#),
            RateLimitClass::DailyExhausted
        );
        assert_eq!(
            classify_429_reason(r#"{"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"7.2s"}]}"#),
            RateLimitClass::RetryAfterSecs(8)
        );

        let pool = make_pool(1);
        // Short RPM 429 (10s): soft fallback still returns k1 on a fresh request (exclude_ids=[]),
        // while excluding k1 in the same request returns PoolExhausted.
        pool.record_failure_for_model_at("k1", Some("gemini-2.5-pro"), Some(429), "RPM limit", 1000);
        assert!(pool
            .pick_next_key_for_model_at(Some("gemini-2.5-pro"), &[], 1002)
            .is_ok());
        assert!(pool
            .pick_next_key_for_model_at(Some("gemini-2.5-pro"), &["k1".to_string()], 1002)
            .is_err());

        // Daily quota exhaustion -> 3600s hard cooldown, NO soft fallback.
        pool.record_failure_for_model_at(
            "k1",
            Some("gemini-2.5-pro"),
            Some(429),
            "GenerateRequestsPerDayPerProjectPerModel",
            1003,
        );
        assert_eq!(
            pool.pick_next_key_for_model_at(Some("gemini-2.5-pro"), &[], 1010),
            Err(PoolExhausted {
                enabled_count: 1,
                min_retry_after_secs: 3593
            })
        );
    }

    #[test]
    fn mask_and_redact_key() {
        let key = "AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz1234";
        assert_eq!(mask_key(key), "AIzaSy****1234");
        assert_eq!(
            redact_key(&format!("failed for {key}"), key),
            "failed for AIzaSy****1234"
        );
    }
}
