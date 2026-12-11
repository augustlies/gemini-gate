mod admin;
mod auth;
mod config;
mod key_pool;
mod proxy_gemini;
mod proxy_openai;
mod state;
mod stats;

use crate::config::load_config;
use crate::key_pool::{CooldownPolicy, KeyPool};
use crate::state::AppState;
use crate::stats::{stats_path_for_config, StatsStore};
use axum::extract::DefaultBodyLimit;
use axum::http::StatusCode;
use axum::middleware;
use axum::routing::{any, delete, get, post};
use axum::{Json, Router};
use serde_json::json;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

/// 64 MiB body limit to accommodate very long TauriTavern / SillyTavern RP contexts.
const MAX_BODY_LIMIT_BYTES: usize = 64 * 1024 * 1024;

pub fn build_router(state: AppState) -> Router {
    let admin_api = Router::new()
        .route("/status", get(admin::admin_status))
        .route("/stats", get(admin::admin_stats))
        .route(
            "/logs",
            get(admin::admin_logs).delete(admin::admin_clear_logs),
        )
        .route(
            "/config",
            get(admin::admin_get_config).put(admin::admin_update_config),
        )
        .route("/keys", post(admin::admin_add_key))
        .route("/keys/batch", post(admin::admin_batch_keys))
        .route("/keys/uncooldown-all", post(admin::admin_uncooldown_all))
        .route("/keys/{id}", delete(admin::admin_delete_key))
        .route("/keys/{id}/details", get(admin::admin_key_details))
        .route("/keys/{id}/toggle", post(admin::admin_toggle_key))
        .route("/keys/{id}/uncooldown", post(admin::admin_uncooldown_key))
        .route(
            "/keys/{id}/reset-counts",
            post(admin::admin_reset_key_counts),
        )
        .route("/keys/{id}/test", post(admin::admin_test_key))
        .route("/{*rest}", any(|| async { StatusCode::NO_CONTENT }))
        .layer(middleware::from_fn(admin::admin_cors_middleware));

    Router::new()
        .route("/health", get(health_check))
        // Native Gemini REST endpoints (zero-copy passthrough)
        .route("/v1beta/models", any(proxy_gemini::proxy_gemini_native))
        .route(
            "/v1beta/models/{*rest}",
            any(proxy_gemini::proxy_gemini_native),
        )
        .route("/v1beta/{*rest}", any(proxy_gemini::proxy_gemini_native))
        .route(
            "/gemini/v1beta/{*rest}",
            any(proxy_gemini::proxy_gemini_native),
        )
        // Lightweight OpenAI-compatible endpoints
        .route("/v1/models", get(proxy_openai::list_openai_models))
        .route(
            "/v1/chat/completions",
            post(proxy_openai::chat_completions),
        )
        // Embedded Admin Web Console & CORS-enabled API
        .route("/admin", get(admin::admin_page))
        .route("/admin/", get(admin::admin_page))
        .nest("/admin/api", admin_api)
        .layer(DefaultBodyLimit::max(MAX_BODY_LIMIT_BYTES))
        .with_state(state)
}

async fn health_check() -> (StatusCode, Json<serde_json::Value>) {
    (
        StatusCode::OK,
        Json(json!({ "status": "ok", "version": env!("CARGO_PKG_VERSION") })),
    )
}

fn resolve_config_path() -> PathBuf {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--config" || arg == "-c" {
            if let Some(p) = args.next() {
                return PathBuf::from(p);
            }
        } else if let Some(p) = arg.strip_prefix("--config=") {
            return PathBuf::from(p);
        }
    }
    if let Ok(env_path) = std::env::var("CONFIG_PATH") {
        if !env_path.trim().is_empty() {
            return PathBuf::from(env_path);
        }
    }
    PathBuf::from("config.json")
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let config_path = resolve_config_path();
    let cfg = match load_config(&config_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[gemini-gate] ERROR: {e}");
            std::process::exit(1);
        }
    };

    let http = match reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(cfg.request_timeout_secs))
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(8)
        .build()
    {
        Ok(client) => client,
        Err(e) => {
            eprintln!("[gemini-gate] ERROR: failed to build HTTP client: {e}");
            std::process::exit(1);
        }
    };

    let policy = CooldownPolicy {
        cooldown_429_secs: cfg.cooldown_429_secs,
        cooldown_daily_secs: cfg.cooldown_daily_secs,
        cooldown_5xx_secs: cfg.cooldown_5xx_secs,
    };
    let pool = KeyPool::from_configs(&cfg.keys, policy);
    let stats_path = stats_path_for_config(&config_path);
    let stats = StatsStore::load_or_new(stats_path.clone());
    let listen_addr = cfg.listen.clone();
    let key_count = cfg.keys.len();

    let state = AppState {
        http,
        pool,
        stats: stats.clone(),
        config_path: config_path.clone(),
        config: Arc::new(RwLock::new(cfg)),
        started_at: Instant::now(),
    };

    // Periodically flush stats.json if modified (every 30s).
    let flush_stats = stats.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(30));
        loop {
            interval.tick().await;
            if let Err(e) = flush_stats.flush_if_dirty() {
                eprintln!("[gemini-gate] WARN: failed to persist stats: {e}");
            }
        }
    });

    let listener = match tokio::net::TcpListener::bind(&listen_addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[gemini-gate] ERROR: failed to bind '{listen_addr}': {e}");
            std::process::exit(1);
        }
    };

    eprintln!(
        "[gemini-gate] v{} listening on http://{} (config: {}, stats: {}, keys: {})",
        env!("CARGO_PKG_VERSION"),
        listen_addr,
        config_path.display(),
        stats_path.display(),
        key_count
    );

    let app = build_router(state);
    if let Err(e) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        eprintln!("[gemini-gate] ERROR: server exited with error: {e}");
        let _ = stats.flush_if_dirty();
        std::process::exit(1);
    }

    if let Err(e) = stats.flush_if_dirty() {
        eprintln!("[gemini-gate] WARN: failed final stats flush: {e}");
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use crate::config::{AppConfig, KeyConfig};
    use axum::body::Body;
    use axum::http::{HeaderMap, Request};
    use axum::response::IntoResponse;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    /// Mock Google Gemini upstream server:
    /// - key-1 always returns 429
    /// - key-2 always returns 503
    /// - key-3 returns 200 OK (SSE stream for `:streamGenerateContent`, JSON otherwise)
    async fn start_mock_upstream() -> String {
        let mock_app = Router::new()
            .route(
                "/v1beta/models/{*rest}",
                any(|headers: HeaderMap, uri: axum::http::Uri| async move {
                    let key = headers
                        .get("x-goog-api-key")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    match key {
                        "AIzaSyMockKey1111111111" => (
                            StatusCode::TOO_MANY_REQUESTS,
                            Json(json!({"error": {"code": 429, "message": "Quota exceeded"}})),
                        )
                            .into_response(),
                        "AIzaSyMockKey2222222222" => (
                            StatusCode::SERVICE_UNAVAILABLE,
                            Json(json!({"error": {"code": 503, "message": "Overloaded"}})),
                        )
                            .into_response(),
                        "AIzaSyMockKey3333333333" => {
                            if uri.path().contains(":streamGenerateContent") {
                                let sse = concat!(
                                    "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hello \"}]}}]}\n\n",
                                    "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Tavern!\"}]},\"finishReason\":\"STOP\"}]}\n\n"
                                );
                                axum::response::Response::builder()
                                    .status(StatusCode::OK)
                                    .header("content-type", "text/event-stream")
                                    .body(Body::from(sse))
                                    .unwrap()
                            } else {
                                (
                                    StatusCode::OK,
                                    Json(json!({
                                        "candidates": [{
                                            "content": {"role": "model", "parts": [{"text": "OK from key 3"}]},
                                            "finishReason": "STOP"
                                        }]
                                    })),
                                )
                                    .into_response()
                            }
                        }
                        _ => (StatusCode::UNAUTHORIZED, Json(json!({"error": "bad key"})))
                            .into_response(),
                    }
                }),
            )
            .route(
                "/v1beta/models",
                get(|| async {
                    Json(json!({
                        "models": [{"name": "models/gemini-2.5-flash"}]
                    }))
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });
        format!("http://{addr}")
    }

    fn make_test_state(upstream: String) -> AppState {
        let cfg = AppConfig {
            listen: "127.0.0.1:0".to_string(),
            proxy_token: "test-proxy-token".to_string(),
            admin_password: "test-admin-pw".to_string(),
            upstream_base_url: upstream,
            request_timeout_secs: 30,
            cooldown_429_secs: 60,
            cooldown_daily_secs: 3600,
            cooldown_5xx_secs: 30,
            keys: vec![
                KeyConfig {
                    key: "AIzaSyMockKey1111111111".to_string(),
                    label: "k1".to_string(),
                    enabled: true,
                },
                KeyConfig {
                    key: "AIzaSyMockKey2222222222".to_string(),
                    label: "k2".to_string(),
                    enabled: true,
                },
                KeyConfig {
                    key: "AIzaSyMockKey3333333333".to_string(),
                    label: "k3".to_string(),
                    enabled: true,
                },
            ],
        };
        let policy = CooldownPolicy {
            cooldown_429_secs: 60,
            cooldown_daily_secs: 3600,
            cooldown_5xx_secs: 30,
        };
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let cfg_path = std::env::temp_dir().join(format!("gemini_gate_test_cfg_{nanos}.json"));
        let stats_path = std::env::temp_dir().join(format!("gemini_gate_test_stats_{nanos}.json"));
        AppState {
            http: reqwest::Client::new(),
            pool: KeyPool::from_configs(&cfg.keys, policy),
            stats: StatsStore::load_or_new(stats_path),
            config_path: cfg_path,
            config: Arc::new(RwLock::new(cfg)),
            started_at: Instant::now(),
        }
    }

    #[tokio::test]
    async fn failover_across_429_and_503_to_200_sse() {
        let upstream = start_mock_upstream().await;
        let state = make_test_state(upstream);
        let app = build_router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse&key=test-proxy-token")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"contents":[{"parts":[{"text":"hi"}]}]}"#))
            .unwrap();

        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("x-accel-buffering")
                .and_then(|v| v.to_str().ok()),
            Some("no")
        );

        let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body_str = String::from_utf8_lossy(&body_bytes);
        assert!(body_str.contains("Hello "));
        assert!(body_str.contains("Tavern!"));

        // Verify k1 and k2 entered cooldown and k3 recorded success.
        let snap = state.pool.snapshot();
        assert!(snap[0].cooldown_remaining_secs > 0);
        assert!(snap[1].cooldown_remaining_secs > 0);
        assert_eq!(snap[2].success_count, 1);

        // Verify stats and logs recorded all 3 attempts (429, 503, 200).
        let logs_req = Request::builder()
            .method("GET")
            .uri("/admin/api/logs?limit=10")
            .header("x-admin-password", "test-admin-pw")
            .body(Body::empty())
            .unwrap();
        let logs_resp = app.oneshot(logs_req).await.unwrap();
        assert_eq!(logs_resp.status(), StatusCode::OK);
        assert_eq!(
            logs_resp
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );
        let logs_bytes = logs_resp.into_body().collect().await.unwrap().to_bytes();
        let logs_json: serde_json::Value = serde_json::from_slice(&logs_bytes).unwrap();
        assert_eq!(logs_json["logs"].as_array().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn openai_stream_translation_and_models_work() {
        let upstream = start_mock_upstream().await;
        let state = make_test_state(upstream);
        let app = build_router(state);

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer test-proxy-token")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"gemini-2.5-flash","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();

        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let s = String::from_utf8_lossy(&bytes);
        assert!(s.contains("chat.completion.chunk"));
        assert!(s.contains("Hello "));
        assert!(s.contains("Tavern!"));
        assert!(s.contains("data: [DONE]"));

        // Verify /v1/models
        let mreq = Request::builder()
            .method("GET")
            .uri("/v1/models")
            .header("authorization", "Bearer test-proxy-token")
            .body(Body::empty())
            .unwrap();
        let mresp = app.oneshot(mreq).await.unwrap();
        assert_eq!(mresp.status(), StatusCode::OK);
        let mbytes = mresp.into_body().collect().await.unwrap().to_bytes();
        let ms = String::from_utf8_lossy(&mbytes);
        assert!(ms.contains("gemini-2.5-flash"));
    }

    #[tokio::test]
    async fn admin_cors_batch_and_config_hot_reload_work() {
        let state = make_test_state("http://127.0.0.1:9".to_string());
        let cfg_path = state.config_path.clone();
        let app = build_router(state.clone());

        // CORS preflight
        let preflight = Request::builder()
            .method("OPTIONS")
            .uri("/admin/api/status")
            .body(Body::empty())
            .unwrap();
        let pre_resp = app.clone().oneshot(preflight).await.unwrap();
        assert_eq!(pre_resp.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            pre_resp
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );

        // Batch disable k1 and k2
        let batch_req = Request::builder()
            .method("POST")
            .uri("/admin/api/keys/batch")
            .header("x-admin-password", "test-admin-pw")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"action":"disable","ids":["k1","k2"]}"#))
            .unwrap();
        let batch_resp = app.clone().oneshot(batch_req).await.unwrap();
        assert_eq!(batch_resp.status(), StatusCode::OK);
        assert_eq!(state.pool.enabled_count(), 1);

        // Update config live
        let cfg_req = Request::builder()
            .method("PUT")
            .uri("/admin/api/config")
            .header("x-admin-password", "test-admin-pw")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"proxy_token":"updated-tok","cooldown_429_secs":90}"#,
            ))
            .unwrap();
        let cfg_resp = app.oneshot(cfg_req).await.unwrap();
        assert_eq!(cfg_resp.status(), StatusCode::OK);
        assert_eq!(state.proxy_token(), "updated-tok");

        let _ = std::fs::remove_file(&cfg_path);
    }

    #[tokio::test]
    async fn unauthorized_request_rejected_with_401() {
        let state = make_test_state("http://127.0.0.1:9".to_string());
        let app = build_router(state);

        let req = Request::builder()
            .method("GET")
            .uri("/v1beta/models")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }
}
