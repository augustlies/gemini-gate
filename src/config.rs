use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const DEFAULT_LISTEN: &str = "0.0.0.0:8000";
pub const DEFAULT_UPSTREAM_BASE_URL: &str = "https://generativelanguage.googleapis.com";
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 600;
pub const DEFAULT_COOLDOWN_429_SECS: u64 = 60;
pub const DEFAULT_COOLDOWN_DAILY_SECS: u64 = 3600;
pub const DEFAULT_COOLDOWN_5XX_SECS: u64 = 30;

fn default_listen() -> String {
    DEFAULT_LISTEN.to_string()
}

fn default_upstream_base_url() -> String {
    DEFAULT_UPSTREAM_BASE_URL.to_string()
}

fn default_request_timeout_secs() -> u64 {
    DEFAULT_REQUEST_TIMEOUT_SECS
}

fn default_cooldown_429_secs() -> u64 {
    DEFAULT_COOLDOWN_429_SECS
}

fn default_cooldown_daily_secs() -> u64 {
    DEFAULT_COOLDOWN_DAILY_SECS
}

fn default_cooldown_5xx_secs() -> u64 {
    DEFAULT_COOLDOWN_5XX_SECS
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KeyConfig {
    pub key: String,
    #[serde(default)]
    pub label: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default = "default_listen")]
    pub listen: String,
    pub proxy_token: String,
    pub admin_password: String,
    #[serde(default = "default_upstream_base_url")]
    pub upstream_base_url: String,
    #[serde(default = "default_request_timeout_secs")]
    pub request_timeout_secs: u64,
    #[serde(default = "default_cooldown_429_secs")]
    pub cooldown_429_secs: u64,
    #[serde(default = "default_cooldown_daily_secs")]
    pub cooldown_daily_secs: u64,
    #[serde(default = "default_cooldown_5xx_secs")]
    pub cooldown_5xx_secs: u64,
    #[serde(default)]
    pub keys: Vec<KeyConfig>,
}

impl AppConfig {
    pub fn upstream_base_trimmed(&self) -> &str {
        self.upstream_base_url.trim_end_matches('/')
    }
}

pub fn load_config(path: &Path) -> Result<AppConfig, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read config '{}': {e}", path.display()))?;
    let cfg: AppConfig = serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse config '{}': {e}", path.display()))?;
    if cfg.proxy_token.trim().is_empty() {
        return Err("config.proxy_token must not be empty".to_string());
    }
    if cfg.admin_password.trim().is_empty() {
        return Err("config.admin_password must not be empty".to_string());
    }
    Ok(cfg)
}

/// Atomically persist config by writing to a sibling `.tmp` file, syncing to disk,
/// and renaming over the target path.
pub fn save_config_atomic(path: &Path, cfg: &AppConfig) -> Result<(), String> {
    let serialized = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("failed to serialize config: {e}"))?;

    let tmp_path = temp_path_for(path);
    {
        let mut file = File::create(&tmp_path)
            .map_err(|e| format!("failed to create temp config '{}': {e}", tmp_path.display()))?;
        file.write_all(serialized.as_bytes())
            .map_err(|e| format!("failed to write temp config '{}': {e}", tmp_path.display()))?;
        file.write_all(b"\n")
            .map_err(|e| format!("failed to write newline '{}': {e}", tmp_path.display()))?;
        file.sync_all()
            .map_err(|e| format!("failed to fsync temp config '{}': {e}", tmp_path.display()))?;
    }

    fs::rename(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "failed to atomically rename '{}' -> '{}': {e}",
            tmp_path.display(),
            path.display()
        )
    })
}

fn temp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn atomic_save_and_reload_roundtrip() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir();
        let path = dir.join(format!("gemini_gate_test_{nanos}.json"));

        let cfg = AppConfig {
            listen: "127.0.0.1:9000".to_string(),
            proxy_token: "sk-test-token".to_string(),
            admin_password: "admin-secret".to_string(),
            upstream_base_url: DEFAULT_UPSTREAM_BASE_URL.to_string(),
            request_timeout_secs: 300,
            cooldown_429_secs: 60,
            cooldown_daily_secs: 3600,
            cooldown_5xx_secs: 30,
            keys: vec![KeyConfig {
                key: "AIzaSyTestKey1234567890".to_string(),
                label: "key-1".to_string(),
                enabled: true,
            }],
        };

        assert!(save_config_atomic(&path, &cfg).is_ok());
        assert!(!temp_path_for(&path).exists());

        let loaded = load_config(&path);
        let _ = fs::remove_file(&path);
        assert!(loaded.is_ok());
        if let Ok(loaded) = loaded {
            assert_eq!(loaded.listen, "127.0.0.1:9000");
            assert_eq!(loaded.proxy_token, "sk-test-token");
            assert_eq!(loaded.keys.len(), 1);
            assert_eq!(loaded.keys[0].label, "key-1");
        }
    }
}
