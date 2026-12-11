use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;

/// Constant-time byte slice comparison to prevent timing side-channels.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Extract client proxy token from:
/// 1. `x-goog-api-key` header
/// 2. `Authorization: Bearer <token>` header
/// 3. `?key=<token>` query parameter
pub fn extract_client_token<'a>(headers: &'a HeaderMap, raw_query: Option<&'a str>) -> Option<&'a str> {
    if let Some(val) = headers.get("x-goog-api-key").and_then(|v| v.to_str().ok()) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }

    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        let trimmed = auth.trim();
        if let Some(rest) = trimmed
            .strip_prefix("Bearer ")
            .or_else(|| trimmed.strip_prefix("bearer "))
        {
            let tok = rest.trim();
            if !tok.is_empty() {
                return Some(tok);
            }
        }
    }

    if let Some(query) = raw_query {
        for pair in query.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                if k.eq_ignore_ascii_case("key") && !v.is_empty() {
                    return Some(v);
                }
            }
        }
    }

    None
}

pub fn verify_client_token(
    headers: &HeaderMap,
    raw_query: Option<&str>,
    expected: &str,
) -> Result<(), Response> {
    match extract_client_token(headers, raw_query) {
        Some(provided) if constant_time_eq(provided.as_bytes(), expected.as_bytes()) => Ok(()),
        _ => Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({
                "error": {
                    "code": 401,
                    "message": "Invalid or missing proxy access token",
                    "status": "UNAUTHENTICATED"
                }
            })),
        )
            .into_response()),
    }
}

pub fn verify_admin_password(headers: &HeaderMap, expected: &str) -> Result<(), Response> {
    let provided = headers
        .get("x-admin-password")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| {
                    let t = v.trim();
                    t.strip_prefix("Bearer ")
                        .or_else(|| t.strip_prefix("bearer "))
                        .map(str::trim)
                })
                .filter(|s| !s.is_empty())
        });

    match provided {
        Some(pw) if constant_time_eq(pw.as_bytes(), expected.as_bytes()) => Ok(()),
        _ => Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "Unauthorized: invalid admin password" })),
        )
            .into_response()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn extracts_from_all_three_sources() {
        let mut headers = HeaderMap::new();
        headers.insert("x-goog-api-key", HeaderValue::from_static("tok-goog"));
        assert_eq!(
            extract_client_token(&headers, Some("key=tok-query")),
            Some("tok-goog")
        );

        let mut headers2 = HeaderMap::new();
        headers2.insert(
            "authorization",
            HeaderValue::from_static("Bearer tok-bearer"),
        );
        assert_eq!(extract_client_token(&headers2, None), Some("tok-bearer"));

        let headers3 = HeaderMap::new();
        assert_eq!(
            extract_client_token(&headers3, Some("alt=sse&key=tok-query")),
            Some("tok-query")
        );
    }

    #[test]
    fn constant_time_eq_works() {
        assert!(constant_time_eq(b"secret123", b"secret123"));
        assert!(!constant_time_eq(b"secret123", b"secret124"));
        assert!(!constant_time_eq(b"short", b"longer"));
    }
}
