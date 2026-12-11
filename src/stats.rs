use crate::key_pool::{mask_key, now_unix_secs, redact_key};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

const MAX_LOG_ENTRIES: usize = 500;
const WINDOW_24H_MINS: u64 = 1440;
const MAX_ERROR_DETAIL_CHARS: usize = 2048;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestLogEntry {
    pub id: u64,
    pub ts: u64,
    pub protocol: String,
    pub model: String,
    pub key_id: String,
    pub key_label: String,
    pub masked_key: String,
    pub status: u16,
    pub ok: bool,
    pub latency_ms: u64,
    pub error: Option<String>,
    pub error_detail: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelCounter {
    pub success: u64,
    pub fail: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MinuteBucket {
    pub minute: u64,
    pub success: u64,
    pub fail: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedStats {
    next_log_id: u64,
    total_success: u64,
    total_fail: u64,
    minute_buckets: Vec<MinuteBucket>,
    model_counts: HashMap<String, ModelCounter>,
    key_model_counts: HashMap<String, HashMap<String, ModelCounter>>,
    logs: VecDeque<RequestLogEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WindowStats {
    pub total: u64,
    pub success: u64,
    pub fail: u64,
    pub success_rate: f64,
    pub rpm: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelDistribution {
    pub model: String,
    pub total: u64,
    pub success: u64,
    pub fail: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatsSummary {
    pub windows: WindowsSummary,
    pub models: Vec<ModelDistribution>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WindowsSummary {
    #[serde(rename = "1m")]
    pub one_min: WindowStats,
    #[serde(rename = "1h")]
    pub one_hour: WindowStats,
    #[serde(rename = "24h")]
    pub twenty_four_hours: WindowStats,
    pub total: WindowStats,
}

#[derive(Clone)]
pub struct StatsStore {
    inner: Arc<RwLock<PersistedStats>>,
    next_id: Arc<AtomicU64>,
    dirty: Arc<AtomicBool>,
    stats_path: PathBuf,
}

pub fn stats_path_for_config(config_path: &Path) -> PathBuf {
    match config_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join("stats.json"),
        _ => PathBuf::from("stats.json"),
    }
}

fn calc_window(success: u64, fail: u64, minutes: f64) -> WindowStats {
    let total = success.saturating_add(fail);
    let success_rate = if total == 0 {
        100.0
    } else {
        ((success as f64 / total as f64) * 1000.0).round() / 10.0
    };
    let rpm = if minutes <= 0.0 {
        0.0
    } else {
        ((total as f64 / minutes) * 100.0).round() / 100.0
    };
    WindowStats {
        total,
        success,
        fail,
        success_rate,
        rpm,
    }
}

impl StatsStore {
    pub fn load_or_new(stats_path: PathBuf) -> Self {
        let loaded = match fs::read_to_string(&stats_path) {
            Ok(raw) => serde_json::from_str::<PersistedStats>(&raw).ok(),
            Err(_) => None,
        };

        let mut data = loaded.unwrap_or_default();
        if data.next_log_id == 0 {
            data.next_log_id = data.logs.back().map(|l| l.id + 1).unwrap_or(1);
        }
        let next_id = data.next_log_id;
        Self {
            inner: Arc::new(RwLock::new(data)),
            next_id: Arc::new(AtomicU64::new(next_id)),
            dirty: Arc::new(AtomicBool::new(false)),
            stats_path,
        }
    }

    pub fn record(
        &self,
        protocol: &str,
        model: &str,
        key_id: &str,
        key_label: &str,
        raw_key: &str,
        status: u16,
        ok: bool,
        latency_ms: u64,
        raw_error: Option<&str>,
    ) {
        self.record_at(
            now_unix_secs(),
            protocol,
            model,
            key_id,
            key_label,
            raw_key,
            status,
            ok,
            latency_ms,
            raw_error,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_at(
        &self,
        ts: u64,
        protocol: &str,
        model: &str,
        key_id: &str,
        key_label: &str,
        raw_key: &str,
        status: u16,
        ok: bool,
        latency_ms: u64,
        raw_error: Option<&str>,
    ) {
        let log_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let masked = mask_key(raw_key);
        let sanitized_detail = raw_error.map(|e| redact_key(e, raw_key));
        let short_err = sanitized_detail
            .as_ref()
            .map(|e| e.chars().take(180).collect::<String>());
        let detail_err = sanitized_detail.map(|e| e.chars().take(MAX_ERROR_DETAIL_CHARS).collect());

        let entry = RequestLogEntry {
            id: log_id,
            ts,
            protocol: protocol.to_string(),
            model: model.to_string(),
            key_id: key_id.to_string(),
            key_label: key_label.to_string(),
            masked_key: masked,
            status,
            ok,
            latency_ms,
            error: short_err,
            error_detail: detail_err,
        };

        let cur_min = ts / 60;
        let min_keep = cur_min.saturating_sub(WINDOW_24H_MINS);

        if let Ok(mut guard) = self.inner.write() {
            guard.next_log_id = log_id + 1;
            if ok {
                guard.total_success = guard.total_success.saturating_add(1);
            } else {
                guard.total_fail = guard.total_fail.saturating_add(1);
            }

            // Update minute bucket
            if let Some(last) = guard.minute_buckets.last_mut() {
                if last.minute == cur_min {
                    if ok {
                        last.success = last.success.saturating_add(1);
                    } else {
                        last.fail = last.fail.saturating_add(1);
                    }
                } else if last.minute < cur_min {
                    guard.minute_buckets.push(MinuteBucket {
                        minute: cur_min,
                        success: u64::from(ok),
                        fail: u64::from(!ok),
                    });
                } else if let Some(b) = guard
                    .minute_buckets
                    .iter_mut()
                    .find(|b| b.minute == cur_min)
                {
                    if ok {
                        b.success = b.success.saturating_add(1);
                    } else {
                        b.fail = b.fail.saturating_add(1);
                    }
                } else {
                    guard.minute_buckets.push(MinuteBucket {
                        minute: cur_min,
                        success: u64::from(ok),
                        fail: u64::from(!ok),
                    });
                    guard.minute_buckets.sort_by_key(|b| b.minute);
                }
            } else {
                guard.minute_buckets.push(MinuteBucket {
                    minute: cur_min,
                    success: u64::from(ok),
                    fail: u64::from(!ok),
                });
            }
            guard.minute_buckets.retain(|b| b.minute >= min_keep);

            // Update global per-model counts
            let mc = guard.model_counts.entry(model.to_string()).or_default();
            if ok {
                mc.success = mc.success.saturating_add(1);
            } else {
                mc.fail = mc.fail.saturating_add(1);
            }

            // Update per-key per-model counts
            if !key_id.is_empty() {
                let km = guard
                    .key_model_counts
                    .entry(key_id.to_string())
                    .or_default()
                    .entry(model.to_string())
                    .or_default();
                if ok {
                    km.success = km.success.saturating_add(1);
                } else {
                    km.fail = km.fail.saturating_add(1);
                }
            }

            // Push into ring buffer
            if guard.logs.len() >= MAX_LOG_ENTRIES {
                guard.logs.pop_front();
            }
            guard.logs.push_back(entry);
            self.dirty.store(true, Ordering::Release);
        }
    }

    pub fn summary(&self) -> StatsSummary {
        self.summary_at(now_unix_secs())
    }

    pub fn summary_at(&self, now: u64) -> StatsSummary {
        let cur_min = now / 60;
        let min_1h = cur_min.saturating_sub(59);
        let min_24h = cur_min.saturating_sub(WINDOW_24H_MINS - 1);

        let Ok(guard) = self.inner.read() else {
            return StatsSummary {
                windows: WindowsSummary {
                    one_min: calc_window(0, 0, 1.0),
                    one_hour: calc_window(0, 0, 60.0),
                    twenty_four_hours: calc_window(0, 0, 1440.0),
                    total: calc_window(0, 0, 1440.0),
                },
                models: Vec::new(),
            };
        };

        let (mut s1m, mut f1m) = (0u64, 0u64);
        let (mut s1h, mut f1h) = (0u64, 0u64);
        let (mut s24, mut f24) = (0u64, 0u64);

        for b in &guard.minute_buckets {
            if b.minute == cur_min {
                s1m = s1m.saturating_add(b.success);
                f1m = f1m.saturating_add(b.fail);
            }
            if b.minute >= min_1h && b.minute <= cur_min {
                s1h = s1h.saturating_add(b.success);
                f1h = f1h.saturating_add(b.fail);
            }
            if b.minute >= min_24h && b.minute <= cur_min {
                s24 = s24.saturating_add(b.success);
                f24 = f24.saturating_add(b.fail);
            }
        }

        let mut models: Vec<ModelDistribution> = guard
            .model_counts
            .iter()
            .map(|(m, c)| ModelDistribution {
                model: m.clone(),
                total: c.success.saturating_add(c.fail),
                success: c.success,
                fail: c.fail,
            })
            .collect();
        models.sort_by(|a, b| b.total.cmp(&a.total));

        StatsSummary {
            windows: WindowsSummary {
                one_min: calc_window(s1m, f1m, 1.0),
                one_hour: calc_window(s1h, f1h, 60.0),
                twenty_four_hours: calc_window(s24, f24, 1440.0),
                total: calc_window(guard.total_success, guard.total_fail, 1440.0),
            },
            models,
        }
    }

    pub fn recent_logs(
        &self,
        limit: usize,
        status_filter: Option<&str>,
        key_id: Option<&str>,
        search: Option<&str>,
    ) -> Vec<RequestLogEntry> {
        let Ok(guard) = self.inner.read() else {
            return Vec::new();
        };
        let search_lower = search.map(str::trim).filter(|s| !s.is_empty()).map(str::to_ascii_lowercase);
        let mut out = Vec::with_capacity(limit.min(guard.logs.len()));

        for entry in guard.logs.iter().rev() {
            if let Some(kid) = key_id {
                if !kid.is_empty() && entry.key_id != kid {
                    continue;
                }
            }
            match status_filter {
                Some("ok") if !entry.ok => continue,
                Some("err") if entry.ok => continue,
                Some("429") if entry.status != 429 => continue,
                _ => {}
            }
            if let Some(q) = &search_lower {
                let matches_model = entry.model.to_ascii_lowercase().contains(q);
                let matches_label = entry.key_label.to_ascii_lowercase().contains(q);
                let matches_err = entry
                    .error
                    .as_ref()
                    .map(|e| e.to_ascii_lowercase().contains(q))
                    .unwrap_or(false);
                if !matches_model && !matches_label && !matches_err {
                    continue;
                }
            }
            out.push(entry.clone());
            if out.len() >= limit {
                break;
            }
        }
        out
    }

    pub fn key_details(&self, key_id: &str) -> (Vec<ModelDistribution>, Vec<RequestLogEntry>) {
        let Ok(guard) = self.inner.read() else {
            return (Vec::new(), Vec::new());
        };
        let mut models: Vec<ModelDistribution> = guard
            .key_model_counts
            .get(key_id)
            .map(|map| {
                map.iter()
                    .map(|(m, c)| ModelDistribution {
                        model: m.clone(),
                        total: c.success.saturating_add(c.fail),
                        success: c.success,
                        fail: c.fail,
                    })
                    .collect()
            })
            .unwrap_or_default();
        models.sort_by(|a, b| b.total.cmp(&a.total));

        let logs: Vec<RequestLogEntry> = guard
            .logs
            .iter()
            .rev()
            .filter(|e| e.key_id == key_id)
            .take(30)
            .cloned()
            .collect();
        (models, logs)
    }

    pub fn remove_key_stats(&self, key_id: &str) {
        if let Ok(mut guard) = self.inner.write() {
            guard.key_model_counts.remove(key_id);
            self.dirty.store(true, Ordering::Release);
        }
    }

    pub fn clear_all(&self) -> Result<(), String> {
        {
            let mut guard = self
                .inner
                .write()
                .map_err(|_| "stats lock poisoned".to_string())?;
            guard.total_success = 0;
            guard.total_fail = 0;
            guard.minute_buckets.clear();
            guard.model_counts.clear();
            guard.key_model_counts.clear();
            guard.logs.clear();
        }
        self.dirty.store(true, Ordering::Release);
        self.flush_if_dirty()
    }

    pub fn flush_if_dirty(&self) -> Result<(), String> {
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        let serialized = {
            let guard = self
                .inner
                .read()
                .map_err(|_| "stats lock poisoned".to_string())?;
            serde_json::to_string(&*guard).map_err(|e| format!("failed to serialize stats: {e}"))?
        };

        let mut tmp_os = self.stats_path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);

        {
            let mut f = File::create(&tmp_path)
                .map_err(|e| format!("failed to create '{}': {e}", tmp_path.display()))?;
            f.write_all(serialized.as_bytes())
                .map_err(|e| format!("failed to write '{}': {e}", tmp_path.display()))?;
            f.sync_all()
                .map_err(|e| format!("failed to sync '{}': {e}", tmp_path.display()))?;
        }

        if let Err(e) = fs::rename(&tmp_path, &self.stats_path) {
            let _ = fs::remove_file(&tmp_path);
            self.dirty.store(true, Ordering::Release);
            return Err(format!("failed to rename stats: {e}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_windows_logs_and_persistence_work() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!("gemini_gate_stats_{nanos}.json"));

        let store = StatsStore::load_or_new(path.clone());
        let now = 1_700_000_040u64;
        store.record_at(
            now,
            "gemini",
            "gemini-2.5-flash",
            "k1",
            "acc1",
            "AIzaSySecretKey123456",
            200,
            true,
            120,
            None,
        );
        store.record_at(
            now - 120,
            "openai",
            "gemini-2.5-pro",
            "k2",
            "acc2",
            "AIzaSySecretKey999999",
            429,
            false,
            50,
            Some("Quota hit for AIzaSySecretKey999999"),
        );

        let sum = store.summary_at(now);
        assert_eq!(sum.windows.one_min.total, 1);
        assert_eq!(sum.windows.one_hour.total, 2);
        assert_eq!(sum.windows.total.success, 1);
        assert_eq!(sum.windows.total.fail, 1);
        assert_eq!(sum.models.len(), 2);

        let logs = store.recent_logs(10, Some("429"), None, None);
        assert_eq!(logs.len(), 1);
        assert!(!logs[0]
            .error
            .as_deref()
            .unwrap_or("")
            .contains("AIzaSySecretKey999999"));

        assert!(store.flush_if_dirty().is_ok());
        let reloaded = StatsStore::load_or_new(path.clone());
        let _ = fs::remove_file(&path);
        assert_eq!(reloaded.summary_at(now).windows.total.total, 2);
    }
}
