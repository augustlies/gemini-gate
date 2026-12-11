use crate::config::{save_config_atomic, AppConfig};
use crate::key_pool::{KeyPool, PoolExhausted};
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Instant;

#[derive(Clone)]
pub struct AppState {
    pub http: reqwest::Client,
    pub pool: KeyPool,
    pub config_path: PathBuf,
    pub config: Arc<RwLock<AppConfig>>,
    pub started_at: Instant,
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
