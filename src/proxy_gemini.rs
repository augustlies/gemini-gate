use crate::auth::verify_client_token;
use crate::state::{exhausted_response, should_retry_status, AppState};
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use serde_json::json;

const STATIC_STRIP_REQ_HEADERS: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "x-goog-api-key",
    "x-api-key",
    "api-key",
    "host",
    "content-length",
    "accept-encoding",
    "cookie",
    "connection",
    "proxy-connection",
    "keep-alive",
    "proxy-authenticate",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

const STATIC_STRIP_RESP_HEADERS: &[&str] = &[
    "connection",
    "proxy-connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "set-cookie",
    "alt-svc",
    "server",
];

/// Strip credential query parameters while preserving all other params verbatim (e.g. `alt=sse`).
pub fn sanitize_query(raw_query: Option<&str>) -> String {
    let Some(q) = raw_query else {
        return String::new();
    };
    let mut kept = Vec::new();
    for seg in q.split('&') {
        if seg.is_empty() {
            continue;
        }
        let key = seg.split('=').next().unwrap_or("");
        let normalized = key.to_ascii_lowercase().replace('-', "_");
        if matches!(
            normalized.as_str(),
            "key" | "api_key" | "apikey" | "x_api_key" | "x_goog_api_key" | "access_token"
        ) {
            continue;
        }
        kept.push(seg);
    }
    kept.join("&")
}

/// Build sanitized upstream headers from downstream request headers.
pub fn build_upstream_headers(incoming: &HeaderMap, api_key: &str) -> HeaderMap {
    let mut connection_tokens: Vec<String> = Vec::new();
    for val in incoming.get_all("connection") {
        if let Ok(s) = val.to_str() {
            for tok in s.split(',') {
                let t = tok.trim().to_ascii_lowercase();
                if !t.is_empty() {
                    connection_tokens.push(t);
                }
            }
        }
    }

    let mut out = HeaderMap::new();
    for (name, value) in incoming {
        let lower = name.as_str().to_ascii_lowercase();
        if STATIC_STRIP_REQ_HEADERS.contains(&lower.as_str())
            || lower.starts_with("proxy-")
            || connection_tokens.iter().any(|c| c == &lower)
        {
            continue;
        }
        out.append(name.clone(), value.clone());
    }

    // Force identity encoding so streaming SSE chunks arrive uncompressed for zero-copy passthrough.
    out.insert(
        HeaderName::from_static("accept-encoding"),
        HeaderValue::from_static("identity"),
    );
    if let Ok(key_val) = HeaderValue::from_str(api_key) {
        out.insert(HeaderName::from_static("x-goog-api-key"), key_val);
    }

    out
}

fn extract_gemini_model(path: &str) -> String {
    if let Some(after) = path.split("/models/").nth(1) {
        let model_part = after.split(':').next().unwrap_or(after);
        let trimmed = model_part.trim_end_matches('/');
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if path.ends_with("/models") {
        return "models.list".to_string();
    }
    path.trim_start_matches('/').to_string()
}

/// Transparent zero-copy streaming reverse proxy for `/v1beta/*` (and `/gemini/v1beta/*`).
/// Never deserializes the request body into JSON structs.
pub async fn proxy_gemini_native(
    State(state): State<AppState>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let expected_token = state.proxy_token();
    if let Err(resp) = verify_client_token(&headers, uri.query(), &expected_token) {
        return resp;
    }

    let raw_path = uri.path();
    let upstream_path = raw_path
        .strip_prefix("/gemini")
        .unwrap_or(raw_path);
    let model_name = extract_gemini_model(upstream_path);

    let sanitized_q = sanitize_query(uri.query());
    let base = state.upstream_base();
    let timeout = state.request_timeout();
    let target_url = if sanitized_q.is_empty() {
        format!("{base}{upstream_path}")
    } else {
        format!("{base}{upstream_path}?{sanitized_q}")
    };

    let is_sse_path = upstream_path.contains(":streamGenerateContent");
    let cooldown_model = if upstream_path.contains(":generateContent")
        || upstream_path.contains(":streamGenerateContent")
    {
        Some(model_name.as_str())
    } else {
        None
    };
    let enabled_total = state.pool.enabled_count();
    let max_attempts = enabled_total.max(3);
    let mut tried_ids: Vec<String> = Vec::with_capacity(enabled_total.max(1));
    let mut last_upstream_err: Option<(StatusCode, String)> = None;

    for attempt in 0..max_attempts {
        if enabled_total > 0 && tried_ids.len() >= enabled_total {
            // Completed a full round across all keys; clear tried_ids and wait briefly before next round.
            tried_ids.clear();
            let backoff_ms = if attempt <= enabled_total { 500 } else { 1500 };
            tokio::time::sleep(std::time::Duration::from_millis(backoff_ms)).await;
        }

        let selected = match state.pool.pick_next_key_for_model(cooldown_model, &tried_ids) {
            Ok(k) => k,
            Err(ex) => {
                if let Some((code, msg)) = last_upstream_err {
                    return (
                        code,
                        [(axum::http::header::CONTENT_TYPE, "application/json")],
                        msg,
                    )
                        .into_response();
                }
                state.stats.record(
                    "local",
                    &model_name,
                    "",
                    "local-guard",
                    "",
                    429,
                    false,
                    0,
                    Some(&format!(
                        "No usable keys (enabled={}, min_retry={}s)",
                        ex.enabled_count, ex.min_retry_after_secs
                    )),
                );
                return exhausted_response(ex);
            }
        };
        tried_ids.push(selected.id.clone());

        let req_headers = build_upstream_headers(&headers, &selected.key);
        let mut req_builder = state
            .http
            .request(method.clone(), &target_url)
            .timeout(timeout)
            .headers(req_headers);

        if !body.is_empty() {
            // Bytes::clone is an O(1) refcount increment (zero copy).
            req_builder = req_builder.body(body.clone());
        }

        let attempt_start = std::time::Instant::now();
        let upstream_resp = match req_builder.send().await {
            Ok(r) => r,
            Err(e) => {
                let latency_ms = attempt_start.elapsed().as_millis() as u64;
                let reason = format!("upstream transport error: {e}");
                state
                    .pool
                    .record_failure_for_model(&selected.id, cooldown_model, None, &reason);
                state.stats.record(
                    "gemini",
                    &model_name,
                    &selected.id,
                    &selected.label,
                    &selected.key,
                    0,
                    false,
                    latency_ms,
                    Some(&reason),
                );
                last_upstream_err = Some((
                    StatusCode::BAD_GATEWAY,
                    json!({ "error": { "code": 502, "message": reason } }).to_string(),
                ));
                continue;
            }
        };

        let status = upstream_resp.status();
        let status_code = status.as_u16();

        if should_retry_status(status_code) {
            let err_text = upstream_resp
                .text()
                .await
                .unwrap_or_else(|_| format!("HTTP {status_code}"));
            let latency_ms = attempt_start.elapsed().as_millis() as u64;
            let reason = format!("HTTP {status_code}: {err_text}");
            state.pool.record_failure_for_model(
                &selected.id,
                cooldown_model,
                Some(status_code),
                &reason,
            );
            state.stats.record(
                "gemini",
                &model_name,
                &selected.id,
                &selected.label,
                &selected.key,
                status_code,
                false,
                latency_ms,
                Some(&reason),
            );
            last_upstream_err = Some((
                StatusCode::from_u16(status_code).unwrap_or(StatusCode::BAD_GATEWAY),
                err_text,
            ));
            continue;
        }

        let latency_ms = attempt_start.elapsed().as_millis() as u64;
        // Upstream returned a non-retryable response (200 OK or 400/404 client error).
        // Commit immediately and stream zero-copy to client — never retry once committed.
        if status.is_success() {
            state
                .pool
                .record_success_for_model(&selected.id, cooldown_model);
            state.stats.record(
                "gemini",
                &model_name,
                &selected.id,
                &selected.label,
                &selected.key,
                status_code,
                true,
                latency_ms,
                None,
            );
        } else {
            let err_text = upstream_resp
                .text()
                .await
                .unwrap_or_else(|_| format!("HTTP {status_code}"));
            state.stats.record(
                "gemini",
                &model_name,
                &selected.id,
                &selected.label,
                &selected.key,
                status_code,
                false,
                latency_ms,
                Some(&err_text),
            );
            return (
                StatusCode::from_u16(status_code).unwrap_or(StatusCode::BAD_REQUEST),
                [(axum::http::header::CONTENT_TYPE, "application/json")],
                err_text,
            )
                .into_response();
        }

        let is_sse_resp = is_sse_path
            || upstream_resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .map(|ct| ct.contains("text/event-stream"))
                .unwrap_or(false);

        let mut resp_builder = Response::builder().status(status);
        for (name, value) in upstream_resp.headers() {
            let lower = name.as_str().to_ascii_lowercase();
            if STATIC_STRIP_RESP_HEADERS.contains(&lower.as_str()) {
                continue;
            }
            if is_sse_resp && (lower == "content-length" || lower == "content-encoding") {
                continue;
            }
            resp_builder = resp_builder.header(name, value);
        }

        if is_sse_resp {
            resp_builder = resp_builder
                .header("x-accel-buffering", "no")
                .header("cache-control", "no-cache");
        }

        let stream = upstream_resp.bytes_stream();
        return match resp_builder.body(Body::from_stream(stream)) {
            Ok(r) => r,
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed to build response: {e}") })),
            )
                .into_response(),
        };
    }

    // All attempts exhausted; return the real upstream error if we received one.
    if let Some((code, msg)) = last_upstream_err {
        return (
            code,
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            msg,
        )
            .into_response();
    }

    match state.pool.pick_next_key_for_model(cooldown_model, &tried_ids) {
        Err(ex) => exhausted_response(ex),
        Ok(_) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": "All retry attempts failed" })),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_query_strips_credentials_preserves_sse() {
        assert_eq!(sanitize_query(Some("alt=sse&key=secret")), "alt=sse");
        assert_eq!(
            sanitize_query(Some("key=foo&pageSize=100&x-goog-api-key=bar")),
            "pageSize=100"
        );
        assert_eq!(sanitize_query(Some("key=only")), "");
        assert_eq!(sanitize_query(None), "");
    }

    #[test]
    fn upstream_headers_strip_hop_by_hop_and_inject_key() {
        let mut incoming = HeaderMap::new();
        incoming.insert("authorization", HeaderValue::from_static("Bearer client"));
        incoming.insert("x-goog-api-key", HeaderValue::from_static("client-key"));
        incoming.insert("host", HeaderValue::from_static("localhost:8000"));
        incoming.insert("content-type", HeaderValue::from_static("application/json"));
        incoming.insert("connection", HeaderValue::from_static("x-custom-hop"));
        incoming.insert("x-custom-hop", HeaderValue::from_static("drop-me"));

        let out = build_upstream_headers(&incoming, "AIzaSyRealKey");
        assert!(out.get("authorization").is_none());
        assert!(out.get("host").is_none());
        assert!(out.get("x-custom-hop").is_none());
        assert_eq!(
            out.get("x-goog-api-key").and_then(|v| v.to_str().ok()),
            Some("AIzaSyRealKey")
        );
        assert_eq!(
            out.get("accept-encoding").and_then(|v| v.to_str().ok()),
            Some("identity")
        );
        assert_eq!(
            out.get("content-type").and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
    }
}
