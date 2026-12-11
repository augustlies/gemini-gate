use crate::auth::verify_admin_password;
use crate::state::AppState;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::json;
use std::fs;
use std::time::Instant;

const ADMIN_HTML: &str = include_str!("admin.html");

/// Read current process resident physical memory (VmRSS in KiB) from `/proc/self/status`.
pub fn read_process_rss_kb() -> Option<u64> {
    let content = fs::read_to_string("/proc/self/status").ok()?;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let num_str = rest.split_whitespace().next()?;
            return num_str.parse::<u64>().ok();
        }
    }
    None
}

pub async fn admin_page() -> Html<&'static str> {
    Html(ADMIN_HTML)
}

pub async fn admin_status(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }

    let rss_kb = read_process_rss_kb().unwrap_or(0);
    let uptime_secs = state.started_at.elapsed().as_secs();
    let keys = state.pool.snapshot();
    let total_keys = keys.len();
    let enabled_keys = keys.iter().filter(|k| k.enabled).count();
    let cooling_keys = keys
        .iter()
        .filter(|k| k.enabled && k.cooldown_remaining_secs > 0)
        .count();
    let total_success: u64 = keys.iter().map(|k| k.success_count).sum();
    let total_fail: u64 = keys.iter().map(|k| k.fail_count).sum();

    (
        StatusCode::OK,
        Json(json!({
            "version": env!("CARGO_PKG_VERSION"),
            "uptime_secs": uptime_secs,
            "rss_kb": rss_kb,
            "rss_mb": ((rss_kb as f64 / 1024.0) * 100.0).round() / 100.0,
            "total_keys": total_keys,
            "enabled_keys": enabled_keys,
            "cooling_keys": cooling_keys,
            "total_success": total_success,
            "total_fail": total_fail,
            "keys": keys
        })),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
pub struct AddKeyPayload {
    pub key: String,
    #[serde(default)]
    pub label: Option<String>,
}

pub async fn admin_add_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<AddKeyPayload>,
) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }

    let lines: Vec<&str> = payload
        .key
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    if lines.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "At least one non-empty API key is required" })),
        )
            .into_response();
    }

    let mut added = Vec::new();
    let mut errors = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let lbl = match &payload.label {
            Some(base) if !base.trim().is_empty() && lines.len() > 1 => {
                Some(format!("{}-{}", base.trim(), idx + 1))
            }
            Some(base) if !base.trim().is_empty() => Some(base.trim().to_string()),
            _ => None,
        };
        match state.pool.add_key(line, lbl.as_deref()) {
            Ok(snap) => added.push(snap),
            Err(e) => errors.push(e),
        }
    }

    if added.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": errors.join("; ") })),
        )
            .into_response();
    }

    if let Err(e) = state.persist_keys() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("Added in memory but failed to save config: {e}") })),
        )
            .into_response();
    }

    (
        StatusCode::CREATED,
        Json(json!({ "added": added, "skipped": errors })),
    )
        .into_response()
}

pub async fn admin_delete_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }

    match state.pool.remove_key(&id) {
        Ok(true) => {
            if let Err(e) = state.persist_keys() {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("Deleted in memory but failed to save config: {e}") })),
                )
                    .into_response();
            }
            (StatusCode::OK, Json(json!({ "deleted": id }))).into_response()
        }
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Key not found" })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct TogglePayload {
    pub enabled: bool,
}

pub async fn admin_toggle_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(payload): Json<TogglePayload>,
) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }

    match state.pool.set_enabled(&id, payload.enabled) {
        Ok(true) => {
            if let Err(e) = state.persist_keys() {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("Updated in memory but failed to save config: {e}") })),
                )
                    .into_response();
            }
            (
                StatusCode::OK,
                Json(json!({ "id": id, "enabled": payload.enabled })),
            )
                .into_response()
        }
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Key not found" })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response(),
    }
}

pub async fn admin_uncooldown_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }

    match state.pool.clear_cooldown(&id) {
        Ok(true) => (StatusCode::OK, Json(json!({ "cleared": id }))).into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Key not found" })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response(),
    }
}

pub async fn admin_uncooldown_all(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }

    match state.pool.clear_all_cooldowns() {
        Ok(count) => (StatusCode::OK, Json(json!({ "cleared_count": count }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response(),
    }
}

/// Probe a specific key against upstream `GET /v1beta/models?pageSize=1` and report status & latency.
pub async fn admin_test_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }

    let Some(selected) = state.pool.get_key_by_id(&id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Key not found" })),
        )
            .into_response();
    };

    let url = format!("{}/v1beta/models?pageSize=1", state.upstream_base());
    let start = Instant::now();
    match state
        .http
        .get(&url)
        .header("x-goog-api-key", &selected.key)
        .header("accept-encoding", "identity")
        .send()
        .await
    {
        Ok(resp) => {
            let latency_ms = start.elapsed().as_millis() as u64;
            let status = resp.status().as_u16();
            let ok = resp.status().is_success();
            if ok {
                let _ = state.pool.clear_cooldown(&selected.id);
                (
                    StatusCode::OK,
                    Json(json!({
                        "ok": true,
                        "status": status,
                        "latency_ms": latency_ms
                    })),
                )
                    .into_response()
            } else {
                let body = resp.text().await.unwrap_or_default();
                let short: String = body.chars().take(200).collect();
                (
                    StatusCode::OK,
                    Json(json!({
                        "ok": false,
                        "status": status,
                        "latency_ms": latency_ms,
                        "error": short
                    })),
                )
                    .into_response()
            }
        }
        Err(e) => {
            let latency_ms = start.elapsed().as_millis() as u64;
            (
                StatusCode::OK,
                Json(json!({
                    "ok": false,
                    "status": 0,
                    "latency_ms": latency_ms,
                    "error": e.to_string()
                })),
            )
                .into_response()
        }
    }
}
