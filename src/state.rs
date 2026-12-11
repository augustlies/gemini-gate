use crate::config::{save_config_atomic, AppConfig, DEFAULT_REQUEST_TIMEOUT_SECS};
use crate::key_pool::{CooldownPolicy, KeyPool, PoolExhausted};
use crate::stats::StatsStore;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct AppState {
    pub http: reqwest::Client,
    pub pool: KeyPool,
    pub stats: StatsStore,
    pub config_path: PathBuf,
    pub config: Arc<RwLock<AppConfig>>,
    pub started_at: Instant,
}

#[derive(Debug, Serialize)]
pub struct EditableConfigView {
    pub listen: String,
    pub proxy_token: String,
    pub upstream_base_url: String,
    pub request_timeout_secs: u64,
    pub cooldown_429_secs: u64,
    pub cooldown_daily_secs: u64,
    pub cooldown_5xx_secs: u64,
}

#[derive(Debug, Deserialize)]
pub struct UpdateConfigPayload {
    pub proxy_token: Option<String>,
    pub admin_password: Option<String>,
    pub upstream_base_url: Option<String>,
    pub request_timeout_secs: Option<u64>,
    pub cooldown_429_secs: Option<u64>,
    pub cooldown_daily_secs: Option<u64>,
    pub cooldown_5xx_secs: Option<u64>,
}

impl AppState {
    pub fn proxy_token(&self) -> String {
        self.config
            .read()
            .map(|c| c.proxy_token.clone())
            .unwrap_or_default()
    }

    pub fn admin_password(&self) -> String {
        self.config
            .read()
            .map(|c| c.admin_password.clone())
            .unwrap_or_default()
    }

    pub fn upstream_base(&self) -> String {
        self.config
            .read()
            .map(|c| c.upstream_base_trimmed().to_string())
            .unwrap_or_else(|_| crate::config::DEFAULT_UPSTREAM_BASE_URL.to_string())
    }

    pub fn request_timeout(&self) -> Duration {
        let secs = self
            .config
            .read()
            .map(|c| c.request_timeout_secs.max(5))
            .unwrap_or(DEFAULT_REQUEST_TIMEOUT_SECS);
        Duration::from_secs(secs)
    }

    pub fn editable_config_view(&self) -> Result<EditableConfigView, String> {
        let cfg = self
            .config
            .read()
            .map_err(|_| "config lock poisoned".to_string())?;
        Ok(EditableConfigView {
            listen: cfg.listen.clone(),
            proxy_token: cfg.proxy_token.clone(),
            upstream_base_url: cfg.upstream_base_url.clone(),
            request_timeout_secs: cfg.request_timeout_secs,
            cooldown_429_secs: cfg.cooldown_429_secs,
            cooldown_daily_secs: cfg.cooldown_daily_secs,
            cooldown_5xx_secs: cfg.cooldown_5xx_secs,
        })
    }

    pub fn update_config(&self, patch: UpdateConfigPayload) -> Result<EditableConfigView, String> {
        let mut cfg = self
            .config
            .write()
            .map_err(|_| "config lock poisoned".to_string())?;

        if let Some(tok) = patch.proxy_token {
            let trimmed = tok.trim();
            if trimmed.is_empty() {
                return Err("proxy_token must not be empty".to_string());
            }
            cfg.proxy_token = trimmed.to_string();
        }
        if let Some(pw) = patch.admin_password {
            let trimmed = pw.trim();
            if !trimmed.is_empty() {
                cfg.admin_password = trimmed.to_string();
            }
        }
        if let Some(url) = patch.upstream_base_url {
            let trimmed = url.trim().trim_end_matches('/');
            if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
                return Err("upstream_base_url must start with http:// or https://".to_string());
            }
            cfg.upstream_base_url = trimmed.to_string();
        }
        if let Some(t) = patch.request_timeout_secs {
            if t < 5 {
                return Err("request_timeout_secs must be >= 5".to_string());
            }
            cfg.request_timeout_secs = t;
        }
        if let Some(c429) = patch.cooldown_429_secs {
            cfg.cooldown_429_secs = c429;
        }
        if let Some(cdaily) = patch.cooldown_daily_secs {
            cfg.cooldown_daily_secs = cdaily;
        }
        if let Some(c5xx) = patch.cooldown_5xx_secs {
            cfg.cooldown_5xx_secs = c5xx;
        }

        cfg.keys = self.pool.to_key_configs();
        save_config_atomic(&self.config_path, &cfg)?;

        self.pool.update_policy(CooldownPolicy {
            cooldown_429_secs: cfg.cooldown_429_secs,
            cooldown_daily_secs: cfg.cooldown_daily_secs,
            cooldown_5xx_secs: cfg.cooldown_5xx_secs,
        });

        Ok(EditableConfigView {
            listen: cfg.listen.clone(),
            proxy_token: cfg.proxy_token.clone(),
            upstream_base_url: cfg.upstream_base_url.clone(),
            request_timeout_secs: cfg.request_timeout_secs,
            cooldown_429_secs: cfg.cooldown_429_secs,
            cooldown_daily_secs: cfg.cooldown_daily_secs,
            cooldown_5xx_secs: cfg.cooldown_5xx_secs,
        })
    }

    /// Synchronize current pool keys back into AppConfig and atomically persist to disk.
    pub fn persist_keys(&self) -> Result<(), String> {
        let mut cfg_guard = self
            .config
            .write()
            .map_err(|_| "config lock poisoned".to_string())?;
        cfg_guard.keys = self.pool.to_key_configs();
        save_config_atomic(&self.config_path, &cfg_guard)
    }
}

pub fn exhausted_response(ex: PoolExhausted) -> Response {
    let msg = if ex.enabled_count == 0 {
        "No enabled Gemini API keys available in pool. Add or enable keys in /admin.".to_string()
    } else if ex.min_retry_after_secs > 0 {
        format!(
            "All {} Gemini API keys are currently cooling down. Earliest recovery in {}s.",
            ex.enabled_count, ex.min_retry_after_secs
        )
    } else {
        format!(
            "All {} Gemini API keys failed for this request. Please try again shortly.",
            ex.enabled_count
        )
    };

    let mut resp = (
        StatusCode::TOO_MANY_REQUESTS,
        Json(json!({
            "error": {
                "code": 429,
                "message": msg,
                "status": "RESOURCE_EXHAUSTED",
                "retry_after_seconds": ex.min_retry_after_secs
            }
        })),
    )
        .into_response();

    if ex.min_retry_after_secs > 0 {
        if let Ok(val) = HeaderValue::from_str(&ex.min_retry_after_secs.to_string()) {
            resp.headers_mut().insert("retry-after", val);
        }
    }

    resp
}

pub fn should_retry_status(status: u16) -> bool {
    matches!(status, 401 | 403 | 429 | 500 | 502 | 503 | 504)
}
