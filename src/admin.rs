use crate::auth::verify_admin_password;
use crate::state::{AppState, UpdateConfigPayload};
use axum::extract::{Path, Query, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{Html, IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::json;
use std::fs;
use std::time::{Duration, Instant};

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

/// CORS middleware for `/admin/api/*` so external dashboards (e.g. Cloudflare Pages) can connect.
pub async fn admin_cors_middleware(req: Request, next: Next) -> Response {
    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        apply_cors_headers(resp.headers_mut());
        return resp;
    }
    let mut resp = next.run(req).await;
    apply_cors_headers(resp.headers_mut());
    resp
}

fn apply_cors_headers(headers: &mut HeaderMap) {
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, PUT, DELETE, OPTIONS"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Content-Type, X-Admin-Password, Authorization"),
    );
    headers.insert(
        header::ACCESS_CONTROL_MAX_AGE,
        HeaderValue::from_static("86400"),
    );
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
    let stats = state.stats.summary();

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
            "stats": stats,
            "keys": keys
        })),
    )
        .into_response()
}

pub async fn admin_stats(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }
    (StatusCode::OK, Json(state.stats.summary())).into_response()
}

#[derive(Debug, Deserialize)]
pub struct LogsQuery {
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub key_id: Option<String>,
    #[serde(default)]
    pub search: Option<String>,
}

pub async fn admin_logs(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<LogsQuery>,
) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }
    let limit = q.limit.unwrap_or(150).clamp(1, 500);
    let logs = state.stats.recent_logs(
        limit,
        q.status.as_deref(),
        q.key_id.as_deref(),
        q.search.as_deref(),
    );
    (StatusCode::OK, Json(json!({ "logs": logs }))).into_response()
}

pub async fn admin_clear_logs(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }
    match state.stats.clear_all() {
        Ok(()) => (StatusCode::OK, Json(json!({ "cleared": true }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response(),
    }
}

pub async fn admin_key_details(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }
    let Some(key_snap) = state.pool.get_snapshot_by_id(&id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Key not found" })),
        )
            .into_response();
    };
    let (models, recent_logs) = state.stats.key_details(&id);
    (
        StatusCode::OK,
        Json(json!({
            "key": key_snap,
            "models": models,
            "logs": recent_logs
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
            state.stats.remove_key_stats(&id);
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

pub async fn admin_reset_key_counts(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }

    match state.pool.reset_counts(&id) {
        Ok(true) => (StatusCode::OK, Json(json!({ "reset": id }))).into_response(),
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

async fn probe_single_key(state: &AppState, id: &str) -> serde_json::Value {
    let Some(selected) = state.pool.get_key_by_id(id) else {
        return json!({ "id": id, "ok": false, "status": 404, "latency_ms": 0, "error": "Key not found" });
    };

    let url = format!("{}/v1beta/models?pageSize=1", state.upstream_base());
    let start = Instant::now();
    match state
        .http
        .get(&url)
        .timeout(Duration::from_secs(15))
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
                json!({
                    "id": selected.id,
                    "ok": true,
                    "status": status,
                    "latency_ms": latency_ms
                })
            } else {
                let body = resp.text().await.unwrap_or_default();
                let short: String = body.chars().take(200).collect();
                json!({
                    "id": selected.id,
                    "ok": false,
                    "status": status,
                    "latency_ms": latency_ms,
                    "error": short
                })
            }
        }
        Err(e) => {
            let latency_ms = start.elapsed().as_millis() as u64;
            json!({
                "id": selected.id,
                "ok": false,
                "status": 0,
                "latency_ms": latency_ms,
                "error": e.to_string()
            })
        }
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

    if state.pool.get_key_by_id(&id).is_none() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": "Key not found" })),
        )
            .into_response();
    }

    let result = probe_single_key(&state, &id).await;
    (StatusCode::OK, Json(result)).into_response()
}

#[derive(Debug, Deserialize)]
pub struct BatchKeyPayload {
    pub action: String,
    pub ids: Vec<String>,
}

pub async fn admin_batch_keys(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<BatchKeyPayload>,
) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }

    if payload.ids.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "No key ids selected" })),
        )
            .into_response();
    }

    match payload.action.as_str() {
        "uncooldown" => {
            let mut affected = 0usize;
            for id in &payload.ids {
                if state.pool.clear_cooldown(id).unwrap_or(false) {
                    affected += 1;
                }
            }
            (StatusCode::OK, Json(json!({ "affected": affected }))).into_response()
        }
        "reset_counts" => {
            let mut affected = 0usize;
            for id in &payload.ids {
                if state.pool.reset_counts(id).unwrap_or(false) {
                    affected += 1;
                }
            }
            (StatusCode::OK, Json(json!({ "affected": affected }))).into_response()
        }
        "enable" | "disable" => {
            let enabled = payload.action == "enable";
            let mut affected = 0usize;
            for id in &payload.ids {
                if state.pool.set_enabled(id, enabled).unwrap_or(false) {
                    affected += 1;
                }
            }
            if let Err(e) = state.persist_keys() {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("Updated in memory but failed to save config: {e}") })),
                )
                    .into_response();
            }
            (StatusCode::OK, Json(json!({ "affected": affected }))).into_response()
        }
        "delete" => {
            let mut affected = 0usize;
            for id in &payload.ids {
                if state.pool.remove_key(id).unwrap_or(false) {
                    state.stats.remove_key_stats(id);
                    affected += 1;
                }
            }
            if let Err(e) = state.persist_keys() {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": format!("Deleted in memory but failed to save config: {e}") })),
                )
                    .into_response();
            }
            (StatusCode::OK, Json(json!({ "affected": affected }))).into_response()
        }
        "test" => {
            let mut results = Vec::with_capacity(payload.ids.len());
            for id in &payload.ids {
                results.push(probe_single_key(&state, id).await);
            }
            let ok_count = results
                .iter()
                .filter(|r| r.get("ok").and_then(|v| v.as_bool()) == Some(true))
                .count();
            (
                StatusCode::OK,
                Json(json!({
                    "affected": results.len(),
                    "ok_count": ok_count,
                    "results": results
                })),
            )
                .into_response()
        }
        other => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("Unsupported batch action: {other}") })),
        )
            .into_response(),
    }
}

pub async fn admin_get_config(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }

    match state.editable_config_view() {
        Ok(view) => (StatusCode::OK, Json(view)).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response(),
    }
}

pub async fn admin_update_config(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<UpdateConfigPayload>,
) -> Response {
    if let Err(resp) = verify_admin_password(&headers, &state.admin_password()) {
        return resp;
    }

    match state.update_config(payload) {
        Ok(view) => (StatusCode::OK, Json(view)).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}
