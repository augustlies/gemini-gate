use crate::auth::verify_client_token;
use crate::key_pool::now_unix_secs;
use crate::state::{exhausted_response, should_retry_status, AppState};
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;

#[derive(Debug, Deserialize)]
pub struct OpenAiChatRequest {
    pub model: String,
    pub messages: Vec<OpenAiMessage>,
    #[serde(default)]
    pub stream: bool,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub max_tokens: Option<u64>,
    pub max_completion_tokens: Option<u64>,
    pub stop: Option<Value>,
    pub tools: Option<Vec<Value>>,
}

#[derive(Debug, Deserialize)]
pub struct OpenAiMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
}

/// Default Tavern-friendly safety settings: `OFF` for Gemini 2.5+, `BLOCK_NONE` for earlier models.
fn default_safety_settings(model: &str) -> Value {
    let threshold = if model.contains("gemini-2.5") || model.contains("gemini-3") {
        "OFF"
    } else {
        "BLOCK_NONE"
    };
    json!([
        { "category": "HARM_CATEGORY_HARASSMENT", "threshold": threshold },
        { "category": "HARM_CATEGORY_HATE_SPEECH", "threshold": threshold },
        { "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": threshold },
        { "category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": threshold },
        { "category": "HARM_CATEGORY_CIVIC_INTEGRITY", "threshold": threshold }
    ])
}

fn content_to_gemini_parts(content: &Value) -> Vec<Value> {
    let mut parts = Vec::new();
    match content {
        Value::String(s) if !s.is_empty() => {
            parts.push(json!({ "text": s }));
        }
        Value::Array(items) => {
            for item in items {
                let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "text" => {
                        if let Some(t) = item.get("text").and_then(Value::as_str) {
                            parts.push(json!({ "text": t }));
                        }
                    }
                    "image_url" => {
                        if let Some(url) = item
                            .get("image_url")
                            .and_then(|v| v.get("url"))
                            .and_then(Value::as_str)
                        {
                            if let Some(rest) = url.strip_prefix("data:") {
                                if let Some((meta, data)) = rest.split_once(";base64,") {
                                    parts.push(json!({
                                        "inlineData": {
                                            "mimeType": meta,
                                            "data": data
                                        }
                                    }));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    parts
}

fn strip_unsupported_schema_keys(val: &mut Value) {
    match val {
        Value::Object(map) => {
            map.remove("$schema");
            map.remove("additionalProperties");
            for v in map.values_mut() {
                strip_unsupported_schema_keys(v);
            }
        }
        Value::Array(arr) => {
            for v in arr.iter_mut() {
                strip_unsupported_schema_keys(v);
            }
        }
        _ => {}
    }
}

/// Convert an OpenAI chat completion request into a Gemini native `generateContent` JSON body.
pub fn openai_to_gemini_body(req: &OpenAiChatRequest) -> Value {
    let mut system_parts: Vec<Value> = Vec::new();
    let mut contents: Vec<Map<String, Value>> = Vec::new();

    for msg in &req.messages {
        let role_lower = msg.role.to_ascii_lowercase();
        if role_lower == "system" || role_lower == "developer" {
            system_parts.extend(content_to_gemini_parts(&msg.content));
            continue;
        }

        let gemini_role = match role_lower.as_str() {
            "assistant" | "model" => "model",
            _ => "user",
        };

        let mut parts = content_to_gemini_parts(&msg.content);

        // Preserve assistant tool_calls history if present.
        if let Some(tool_calls) = &msg.tool_calls {
            for tc in tool_calls {
                if let Some(func) = tc.get("function") {
                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                        let args_str = func
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}");
                        let args_val: Value =
                            serde_json::from_str(args_str).unwrap_or_else(|_| json!({}));
                        parts.push(json!({
                            "functionCall": {
                                "name": name,
                                "args": args_val
                            }
                        }));
                    }
                }
            }
        }

        if parts.is_empty() {
            parts.push(json!({ "text": "" }));
        }

        // Merge consecutive turns with the same role (required by Gemini API).
        let can_merge = contents
            .last()
            .and_then(|last| last.get("role"))
            .and_then(Value::as_str)
            == Some(gemini_role);

        if can_merge {
            if let Some(last) = contents.last_mut() {
                if let Some(Value::Array(existing_parts)) = last.get_mut("parts") {
                    existing_parts.extend(parts);
                }
            }
        } else {
            let mut turn = Map::new();
            turn.insert("role".to_string(), Value::String(gemini_role.to_string()));
            turn.insert("parts".to_string(), Value::Array(parts));
            contents.push(turn);
        }
    }

    let mut root = Map::new();
    root.insert(
        "contents".to_string(),
        Value::Array(contents.into_iter().map(Value::Object).collect()),
    );

    if !system_parts.is_empty() {
        root.insert(
            "systemInstruction".to_string(),
            json!({ "parts": system_parts }),
        );
    }

    let mut gen_cfg = Map::new();
    if let Some(t) = req.temperature {
        gen_cfg.insert("temperature".to_string(), json!(t));
    }
    if let Some(p) = req.top_p {
        gen_cfg.insert("topP".to_string(), json!(p));
    }
    if let Some(max_t) = req.max_completion_tokens.or(req.max_tokens) {
        gen_cfg.insert("maxOutputTokens".to_string(), json!(max_t));
    }
    if let Some(stop) = &req.stop {
        match stop {
            Value::String(s) => {
                gen_cfg.insert("stopSequences".to_string(), json!([s]));
            }
            Value::Array(arr) => {
                gen_cfg.insert("stopSequences".to_string(), Value::Array(arr.clone()));
            }
            _ => {}
        }
    }
    if !gen_cfg.is_empty() {
        root.insert("generationConfig".to_string(), Value::Object(gen_cfg));
    }

    if let Some(tools) = &req.tools {
        let mut decls = Vec::new();
        for tool in tools {
            if tool.get("type").and_then(Value::as_str) == Some("function") {
                if let Some(func) = tool.get("function") {
                    let mut decl = func.clone();
                    strip_unsupported_schema_keys(&mut decl);
                    decls.push(decl);
                }
            }
        }
        if !decls.is_empty() {
            root.insert(
                "tools".to_string(),
                json!([{ "functionDeclarations": decls }]),
            );
        }
    }

    root.insert(
        "safetySettings".to_string(),
        default_safety_settings(&req.model),
    );

    Value::Object(root)
}

fn map_finish_reason(reason: Option<&str>, has_tool_calls: bool) -> Option<&'static str> {
    if has_tool_calls {
        return Some("tool_calls");
    }
    match reason {
        Some("STOP") => Some("stop"),
        Some("MAX_TOKENS") => Some("length"),
        Some("SAFETY") | Some("RECITATION") | Some("PROHIBITED_CONTENT") => Some("content_filter"),
        Some(_) => Some("stop"),
        None => None,
    }
}

fn extract_usage(gemini: &Value) -> Option<Value> {
    let u = gemini.get("usageMetadata")?;
    let prompt = u
        .get("promptTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let completion = u
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total = u
        .get("totalTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(prompt + completion);
    Some(json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total
    }))
}

fn extract_parts_content(candidate: &Value) -> (String, String, Vec<Value>) {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();

    if let Some(parts) = candidate
        .get("content")
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
    {
        for (idx, part) in parts.iter().enumerate() {
            let is_thought = part
                .get("thought")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if let Some(t) = part.get("text").and_then(Value::as_str) {
                if is_thought {
                    reasoning.push_str(t);
                } else {
                    text.push_str(t);
                }
            }
            if let Some(fc) = part.get("functionCall") {
                let name = fc.get("name").and_then(Value::as_str).unwrap_or("");
                let args = fc
                    .get("args")
                    .map(|a| a.to_string())
                    .unwrap_or_else(|| "{}".to_string());
                tool_calls.push(json!({
                    "index": idx,
                    "id": format!("call_{idx}_{}", now_unix_secs()),
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args
                    }
                }));
            }
        }
    }

    (text, reasoning, tool_calls)
}

/// Convert a non-streaming Gemini JSON response to OpenAI `chat.completion` JSON.
pub fn gemini_to_openai_response(gemini: &Value, model: &str) -> Value {
    let created = now_unix_secs();
    let id = format!("chatcmpl-{created}");
    let candidate = gemini
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first());

    let (text, reasoning, tool_calls, finish_reason) = if let Some(cand) = candidate {
        let (t, r, tc) = extract_parts_content(cand);
        let fr = map_finish_reason(
            cand.get("finishReason").and_then(Value::as_str),
            !tc.is_empty(),
        )
        .unwrap_or("stop");
        (t, r, tc, fr)
    } else {
        (String::new(), String::new(), Vec::new(), "stop")
    };

    let mut message = Map::new();
    message.insert("role".to_string(), json!("assistant"));
    message.insert("content".to_string(), json!(text));
    if !reasoning.is_empty() {
        message.insert("reasoning_content".to_string(), json!(reasoning));
    }
    if !tool_calls.is_empty() {
        message.insert("tool_calls".to_string(), Value::Array(tool_calls));
    }

    let mut resp = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": finish_reason
        }]
    });

    if let Some(usage) = extract_usage(gemini) {
        if let Some(obj) = resp.as_object_mut() {
            obj.insert("usage".to_string(), usage);
        }
    }

    resp
}

/// Convert a single Gemini SSE JSON object into an OpenAI `chat.completion.chunk` SSE frame.
fn gemini_chunk_to_openai_sse(gemini: &Value, model: &str, id: &str, created: u64) -> Option<Bytes> {
    let candidate = gemini
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first());

    let mut delta = Map::new();
    let mut finish_reason: Option<&'static str> = None;

    if let Some(cand) = candidate {
        let (text, reasoning, tool_calls) = extract_parts_content(cand);
        if !text.is_empty() {
            delta.insert("content".to_string(), json!(text));
        }
        if !reasoning.is_empty() {
            delta.insert("reasoning_content".to_string(), json!(reasoning));
        }
        if !tool_calls.is_empty() {
            delta.insert("tool_calls".to_string(), Value::Array(tool_calls.clone()));
        }
        finish_reason = map_finish_reason(
            cand.get("finishReason").and_then(Value::as_str),
            !tool_calls.is_empty(),
        );
    }

    let usage = extract_usage(gemini);
    if delta.is_empty() && finish_reason.is_none() && usage.is_none() {
        return None;
    }

    let mut chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": Value::Object(delta),
            "finish_reason": finish_reason
        }]
    });

    if let Some(u) = usage {
        if let Some(obj) = chunk.as_object_mut() {
            obj.insert("usage".to_string(), u);
        }
    }

    Some(Bytes::from(format!("data: {chunk}\n\n")))
}

/// `GET /v1/models` — converts Gemini `/v1beta/models` list into OpenAI model list format.
pub async fn list_openai_models(
    State(state): State<AppState>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let expected_token = state.proxy_token();
    if let Err(resp) = verify_client_token(&headers, uri.query(), &expected_token) {
        return resp;
    }

    let target_url = format!("{}/v1beta/models?pageSize=1000", state.upstream_base());
    let max_attempts = state.pool.enabled_count().max(1);
    let mut tried_ids = Vec::with_capacity(max_attempts);

    let timeout = state.request_timeout();
    for _ in 0..max_attempts {
        let selected = match state.pool.pick_next_key(&tried_ids) {
            Ok(k) => k,
            Err(ex) => return exhausted_response(ex),
        };
        tried_ids.push(selected.id.clone());

        let attempt_start = std::time::Instant::now();
        let resp = match state
            .http
            .get(&target_url)
            .timeout(timeout)
            .header("x-goog-api-key", &selected.key)
            .header("accept-encoding", "identity")
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                let latency_ms = attempt_start.elapsed().as_millis() as u64;
                let reason = format!("transport error: {e}");
                state.pool.record_failure(&selected.id, None, &reason);
                state.stats.record(
                    "openai",
                    "models.list",
                    &selected.id,
                    &selected.label,
                    &selected.key,
                    0,
                    false,
                    latency_ms,
                    Some(&reason),
                );
                continue;
            }
        };

        let status = resp.status();
        let code = status.as_u16();
        if should_retry_status(code) {
            let txt = resp.text().await.unwrap_or_default();
            let latency_ms = attempt_start.elapsed().as_millis() as u64;
            let reason = format!("HTTP {code}: {txt}");
            state.pool.record_failure(&selected.id, Some(code), &reason);
            state.stats.record(
                "openai",
                "models.list",
                &selected.id,
                &selected.label,
                &selected.key,
                code,
                false,
                latency_ms,
                Some(&reason),
            );
            continue;
        }

        let latency_ms = attempt_start.elapsed().as_millis() as u64;
        if !status.is_success() {
            let txt = resp.text().await.unwrap_or_default();
            state.stats.record(
                "openai",
                "models.list",
                &selected.id,
                &selected.label,
                &selected.key,
                code,
                false,
                latency_ms,
                Some(&txt),
            );
            return (
                StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY),
                Json(json!({ "error": { "message": txt } })),
            )
                .into_response();
        }

        state.pool.record_success(&selected.id);
        state.stats.record(
            "openai",
            "models.list",
            &selected.id,
            &selected.label,
            &selected.key,
            code,
            true,
            latency_ms,
            None,
        );
        let raw_bytes = match resp.bytes().await {
            Ok(b) => b,
            Err(e) => {
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": format!("failed to read upstream models body: {e}") })),
                )
                    .into_response();
            }
        };
        let body_val: Value = match serde_json::from_slice(&raw_bytes) {
            Ok(v) => v,
            Err(e) => {
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": format!("invalid upstream models JSON: {e}") })),
                )
                    .into_response();
            }
        };

        let created = now_unix_secs();
        let data: Vec<Value> = body_val
            .get("models")
            .and_then(Value::as_array)
            .map(|models| {
                models
                    .iter()
                    .filter_map(|m| {
                        let name = m.get("name").and_then(Value::as_str)?;
                        let id = name.strip_prefix("models/").unwrap_or(name);
                        Some(json!({
                            "id": id,
                            "object": "model",
                            "created": created,
                            "owned_by": "google"
                        }))
                    })
                    .collect()
            })
            .unwrap_or_default();

        return (
            StatusCode::OK,
            Json(json!({ "object": "list", "data": data })),
        )
            .into_response();
    }

    match state.pool.pick_next_key(&tried_ids) {
        Err(ex) => exhausted_response(ex),
        Ok(_) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": "Failed to fetch models from upstream" })),
        )
            .into_response(),
    }
}

/// `POST /v1/chat/completions` — lightweight OpenAI-compatible translation route with
/// multi-key failover and real-time SSE chunk conversion.
pub async fn chat_completions(
    State(state): State<AppState>,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let expected_token = state.proxy_token();
    if let Err(resp) = verify_client_token(&headers, uri.query(), &expected_token) {
        return resp;
    }

    let req: OpenAiChatRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": {
                        "message": format!("Invalid OpenAI chat request: {e}"),
                        "type": "invalid_request_error"
                    }
                })),
            )
                .into_response();
        }
    };

    let clean_model = req
        .model
        .trim()
        .strip_prefix("models/")
        .unwrap_or(req.model.trim())
        .to_string();
    let gemini_payload = openai_to_gemini_body(&req);
    let payload_bytes = match serde_json::to_vec(&gemini_payload) {
        Ok(v) => Bytes::from(v),
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed to encode Gemini payload: {e}") })),
            )
                .into_response();
        }
    };

    let base = state.upstream_base();
    let timeout = state.request_timeout();
    let target_url = if req.stream {
        format!("{base}/v1beta/models/{clean_model}:streamGenerateContent?alt=sse")
    } else {
        format!("{base}/v1beta/models/{clean_model}:generateContent")
    };

    let enabled_total = state.pool.enabled_count();
    let max_attempts = enabled_total.max(3);
    let mut tried_ids = Vec::with_capacity(enabled_total.max(1));
    let mut last_err: Option<(StatusCode, String)> = None;

    let cooldown_model = Some(clean_model.as_str());
    for attempt in 0..max_attempts {
        if enabled_total > 0 && tried_ids.len() >= enabled_total {
            tried_ids.clear();
            let backoff_ms = if attempt <= enabled_total { 500 } else { 1500 };
            tokio::time::sleep(std::time::Duration::from_millis(backoff_ms)).await;
        }

        let selected = match state.pool.pick_next_key_for_model(cooldown_model, &tried_ids) {
            Ok(k) => k,
            Err(ex) => {
                if let Some((code, msg)) = last_err {
                    return (
                        code,
                        [(axum::http::header::CONTENT_TYPE, "application/json")],
                        msg,
                    )
                        .into_response();
                }
                state.stats.record(
                    "local",
                    &clean_model,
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

        let attempt_start = std::time::Instant::now();
        let upstream_resp = match state
            .http
            .post(&target_url)
            .timeout(timeout)
            .header("x-goog-api-key", &selected.key)
            .header("content-type", "application/json")
            .header("accept-encoding", "identity")
            .body(payload_bytes.clone())
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                let latency_ms = attempt_start.elapsed().as_millis() as u64;
                let reason = format!("upstream transport error: {e}");
                state
                    .pool
                    .record_failure_for_model(&selected.id, cooldown_model, None, &reason);
                state.stats.record(
                    "openai",
                    &clean_model,
                    &selected.id,
                    &selected.label,
                    &selected.key,
                    0,
                    false,
                    latency_ms,
                    Some(&reason),
                );
                last_err = Some((StatusCode::BAD_GATEWAY, reason));
                continue;
            }
        };

        let status = upstream_resp.status();
        let code = status.as_u16();
        if should_retry_status(code) {
            let txt = upstream_resp.text().await.unwrap_or_default();
            let latency_ms = attempt_start.elapsed().as_millis() as u64;
            let reason = format!("HTTP {code}: {txt}");
            state
                .pool
                .record_failure_for_model(&selected.id, cooldown_model, Some(code), &reason);
            state.stats.record(
                "openai",
                &clean_model,
                &selected.id,
                &selected.label,
                &selected.key,
                code,
                false,
                latency_ms,
                Some(&reason),
            );
            last_err = Some((
                StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY),
                txt,
            ));
            continue;
        }

        let latency_ms = attempt_start.elapsed().as_millis() as u64;
        if !status.is_success() {
            let txt = upstream_resp.text().await.unwrap_or_default();
            state.stats.record(
                "openai",
                &clean_model,
                &selected.id,
                &selected.label,
                &selected.key,
                code,
                false,
                latency_ms,
                Some(&txt),
            );
            return (
                StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST),
                Json(json!({ "error": { "message": txt } })),
            )
                .into_response();
        }

        state
            .pool
            .record_success_for_model(&selected.id, cooldown_model);
        state.stats.record(
            "openai",
            &clean_model,
            &selected.id,
            &selected.label,
            &selected.key,
            code,
            true,
            latency_ms,
            None,
        );

        if !req.stream {
            let raw_bytes = match upstream_resp.bytes().await {
                Ok(b) => b,
                Err(e) => {
                    return (
                        StatusCode::BAD_GATEWAY,
                        Json(json!({ "error": format!("failed to read Gemini response: {e}") })),
                    )
                        .into_response();
                }
            };
            let gemini_val: Value = match serde_json::from_slice(&raw_bytes) {
                Ok(v) => v,
                Err(e) => {
                    return (
                        StatusCode::BAD_GATEWAY,
                        Json(json!({ "error": format!("invalid Gemini JSON: {e}") })),
                    )
                        .into_response();
                }
            };
            let openai_resp = gemini_to_openai_response(&gemini_val, &clean_model);
            return (StatusCode::OK, Json(openai_resp)).into_response();
        }

        // Real-time incremental SSE translation without buffering the full response.
        let created = now_unix_secs();
        let cmpl_id = format!("chatcmpl-{created}");
        let model_name = clean_model.clone();
        let byte_stream = upstream_resp.bytes_stream();

        struct SseState<S> {
            upstream: S,
            buf: String,
            pending: VecDeque<Bytes>,
            done_sent: bool,
            model: String,
            id: String,
            created: u64,
        }

        let initial = SseState {
            upstream: byte_stream,
            buf: String::new(),
            pending: VecDeque::new(),
            done_sent: false,
            model: model_name,
            id: cmpl_id,
            created,
        };

        let translated = futures_util::stream::unfold(initial, |mut st| async move {
            loop {
                if let Some(frame) = st.pending.pop_front() {
                    return Some((Ok::<Bytes, std::io::Error>(frame), st));
                }
                if st.done_sent {
                    return None;
                }

                match st.upstream.next().await {
                    Some(Ok(chunk)) => {
                        let text = String::from_utf8_lossy(&chunk);
                        st.buf.push_str(&text);

                        while let Some(pos) = st.buf.find('\n') {
                            let line = st.buf[..pos].trim_end_matches('\r').to_string();
                            st.buf.drain(..=pos);

                            if let Some(json_str) = line.strip_prefix("data:") {
                                let trimmed = json_str.trim();
                                if trimmed.is_empty() || trimmed == "[DONE]" {
                                    continue;
                                }
                                if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                                    if let Some(out) = gemini_chunk_to_openai_sse(
                                        &val, &st.model, &st.id, st.created,
                                    ) {
                                        st.pending.push_back(out);
                                    }
                                }
                            }
                        }
                    }
                    Some(Err(_)) | None => {
                        st.done_sent = true;
                        st.pending.push_back(Bytes::from_static(b"data: [DONE]\n\n"));
                    }
                }
            }
        });

        return match Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream; charset=utf-8")
            .header("cache-control", "no-cache")
            .header("x-accel-buffering", "no")
            .body(Body::from_stream(translated))
        {
            Ok(r) => r,
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": format!("failed to build SSE response: {e}") })),
            )
                .into_response(),
        };
    }

    if let Some((code, msg)) = last_err {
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
    fn translates_openai_request_and_merges_same_roles() {
        let req: OpenAiChatRequest = serde_json::from_value(json!({
            "model": "gemini-2.5-pro",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
                {"role": "user", "content": "World"},
                {"role": "assistant", "content": "Hi!"}
            ],
            "temperature": 0.7,
            "max_tokens": 512
        }))
        .ok()
        .unwrap();

        let body = openai_to_gemini_body(&req);
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "Be concise.");
        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 2);
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(contents[0]["parts"].as_array().unwrap().len(), 2);
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(body["safetySettings"][0]["threshold"], "OFF");
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 512);
    }

    #[test]
    fn translates_gemini_response_with_reasoning_and_usage() {
        let gemini = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "thinking...", "thought": true},
                        {"text": "Final answer"}
                    ]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 20,
                "totalTokenCount": 30
            }
        });

        let out = gemini_to_openai_response(&gemini, "gemini-2.5-flash");
        assert_eq!(out["choices"][0]["message"]["content"], "Final answer");
        assert_eq!(
            out["choices"][0]["message"]["reasoning_content"],
            "thinking..."
        );
        assert_eq!(out["choices"][0]["finish_reason"], "stop");
        assert_eq!(out["usage"]["total_tokens"], 30);
    }
}
