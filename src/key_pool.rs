use crate::config::KeyConfig;
use serde::Serialize;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// Window within which consecutive 429s escalate to daily-quota cooldown (10 minutes).
const CONSECUTIVE_429_WINDOW_SECS: u64 = 600;
const DAILY_ESCALATION_THRESHOLD: u32 = 3;

#[derive(Debug, Clone, Copy)]
pub struct CooldownPolicy {
    pub cooldown_429_secs: u64,
    pub cooldown_daily_secs: u64,
    pub cooldown_5xx_secs: u64,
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
    pub cooldown_until: Option<u64>,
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
    policy: CooldownPolicy,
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
            });
            seq += 1;
        }
        Self {
            entries: Arc::new(RwLock::new(entries)),
            cursor: Arc::new(AtomicUsize::new(0)),
            next_id: Arc::new(AtomicU64::new(seq)),
            policy,
        }
    }

    pub fn enabled_count(&self) -> usize {
        match self.entries.read() {
            Ok(guard) => guard.iter().filter(|e| e.enabled).count(),
            Err(_) => 0,
        }
    }

    pub fn pick_next_key(&self, exclude_ids: &[String]) -> Result<SelectedKey, PoolExhausted> {
        self.pick_next_key_at(exclude_ids, now_unix_secs())
    }

    pub fn pick_next_key_at(
        &self,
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

        for offset in 0..len {
            let entry = &guard[(start + offset) % len];
            if !entry.enabled {
                continue;
            }
            enabled_count += 1;

            if exclude_ids.iter().any(|id| id == &entry.id) {
                continue;
            }

            if let Some(until) = entry.cooldown_until {
                if until > now {
                    let rem = until - now;
                    min_remaining = Some(match min_remaining {
                        Some(cur) => cur.min(rem),
                        None => rem,
                    });
                    continue;
                }
            }

            return Ok(SelectedKey {
                id: entry.id.clone(),
                key: entry.key.clone(),
                label: entry.label.clone(),
            });
        }

        // If all non-excluded keys are exhausted, compute min cooldown across all enabled keys.
        if min_remaining.is_none() {
            for entry in guard.iter().filter(|e| e.enabled) {
                if let Some(until) = entry.cooldown_until {
                    if until > now {
                        let rem = until - now;
                        min_remaining = Some(match min_remaining {
                            Some(cur) => cur.min(rem),
                            None => rem,
                        });
                    }
                }
            }
        }

        Err(PoolExhausted {
            enabled_count,
            min_retry_after_secs: min_remaining.unwrap_or(0),
        })
    }

    pub fn record_success(&self, id: &str) {
        if let Ok(mut guard) = self.entries.write() {
            if let Some(entry) = guard.iter_mut().find(|e| e.id == id) {
                entry.success_count = entry.success_count.saturating_add(1);
                entry.consecutive_429 = 0;
                entry.last_429_at = None;
                entry.cooldown_until = None;
                entry.last_error = None;
            }
        }
    }

    pub fn record_failure(&self, id: &str, status: Option<u16>, reason: &str) {
        self.record_failure_at(id, status, reason, now_unix_secs());
    }

    pub fn record_failure_at(&self, id: &str, status: Option<u16>, reason: &str, now: u64) {
        if let Ok(mut guard) = self.entries.write() {
            if let Some(entry) = guard.iter_mut().find(|e| e.id == id) {
                entry.fail_count = entry.fail_count.saturating_add(1);
                let safe_reason = redact_key(reason, &entry.key);
                let truncated: String = safe_reason.chars().take(240).collect();
                entry.last_error = Some(truncated);

                match status {
                    Some(429) => {
                        let within_window = entry
                            .last_429_at
                            .map(|prev| now.saturating_sub(prev) <= CONSECUTIVE_429_WINDOW_SECS)
                            .unwrap_or(false);
                        if within_window {
                            entry.consecutive_429 = entry.consecutive_429.saturating_add(1);
                        } else {
                            entry.consecutive_429 = 1;
                        }
                        entry.last_429_at = Some(now);

                        let duration = if entry.consecutive_429 >= DAILY_ESCALATION_THRESHOLD {
                            self.policy.cooldown_daily_secs
                        } else {
                            self.policy.cooldown_429_secs
                        };
                        entry.cooldown_until = Some(now.saturating_add(duration));
                    }
                    Some(401 | 403) => {
                        entry.cooldown_until =
                            Some(now.saturating_add(self.policy.cooldown_daily_secs));
                    }
                    Some(500 | 502 | 503 | 504) | None => {
                        entry.cooldown_until =
                            Some(now.saturating_add(self.policy.cooldown_5xx_secs));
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

    pub fn snapshot(&self) -> Vec<KeySnapshot> {
        let now = now_unix_secs();
        match self.entries.read() {
            Ok(guard) => guard
                .iter()
                .map(|e| {
                    let rem = e
                        .cooldown_until
                        .map(|u| u.saturating_sub(now))
                        .unwrap_or(0);
                    KeySnapshot {
                        id: e.id.clone(),
                        masked_key: mask_key(&e.key),
                        label: e.label.clone(),
                        enabled: e.enabled,
                        success_count: e.success_count,
                        fail_count: e.fail_count,
                        consecutive_429: e.consecutive_429,
                        last_error: e.last_error.clone(),
                        cooldown_until: if rem > 0 { e.cooldown_until } else { None },
                        cooldown_remaining_secs: rem,
                    }
                })
                .collect(),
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
            entry.consecutive_429 = 0;
            entry.last_429_at = None;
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
            if entry.cooldown_until.is_some() || entry.consecutive_429 > 0 {
                entry.cooldown_until = None;
                entry.consecutive_429 = 0;
                entry.last_429_at = None;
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
    fn round_robin_and_skip_cooldown() {
        let pool = make_pool(3);
        let k1 = pool.pick_next_key_at(&[], 1000).ok();
        let k2 = pool.pick_next_key_at(&[], 1000).ok();
        let k3 = pool.pick_next_key_at(&[], 1000).ok();
        assert_eq!(k1.as_ref().map(|k| k.id.as_str()), Some("k1"));
        assert_eq!(k2.as_ref().map(|k| k.id.as_str()), Some("k2"));
        assert_eq!(k3.as_ref().map(|k| k.id.as_str()), Some("k3"));

        // Put k1 in 60s cooldown
        pool.record_failure_at("k1", Some(429), "rate limited", 1000);
        let next = pool.pick_next_key_at(&[], 1010).ok();
        assert_eq!(next.as_ref().map(|k| k.id.as_str()), Some("k2"));

        // After cooldown expires at 1060, k1 is selectable again
        let exclude = vec!["k2".to_string(), "k3".to_string()];
        let recovered = pool.pick_next_key_at(&exclude, 1061).ok();
        assert_eq!(recovered.as_ref().map(|k| k.id.as_str()), Some("k1"));
    }

    #[test]
    fn consecutive_429_escalates_to_one_hour() {
        let pool = make_pool(1);
        pool.record_failure_at("k1", Some(429), "429 #1", 1000);
        assert_eq!(
            pool.pick_next_key_at(&[], 1010),
            Err(PoolExhausted {
                enabled_count: 1,
                min_retry_after_secs: 50
            })
        );

        pool.record_failure_at("k1", Some(429), "429 #2", 1070);
        assert_eq!(
            pool.pick_next_key_at(&[], 1080),
            Err(PoolExhausted {
                enabled_count: 1,
                min_retry_after_secs: 50
            })
        );

        // 3rd consecutive 429 within window -> 3600s daily cooldown
        pool.record_failure_at("k1", Some(429), "429 #3", 1140);
        assert_eq!(
            pool.pick_next_key_at(&[], 1150),
            Err(PoolExhausted {
                enabled_count: 1,
                min_retry_after_secs: 3590
            })
        );

        // Success resets consecutive_429
        pool.record_success("k1");
        assert!(pool.pick_next_key_at(&[], 1150).is_ok());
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
