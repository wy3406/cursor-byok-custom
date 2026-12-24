//! Serves the Cursor local-loop RunInference stream.
//!
//! The local loop's first append is a RunInferenceClientMessage. Its run
//! request carries a conversation id string, not a ConversationStateStructure.
//! Replies on the open RunInferenceSSE stream are RunInferenceServerMessage
//! frames: run_ready, then invocation text, the turn id, then invocation_end.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    io::Read,
    sync::OnceLock,
    time::Duration,
};

use base64::{engine::general_purpose::STANDARD, Engine};
use flate2::read::GzDecoder;
use futures_util::StreamExt;
use prost::Message;
use prost_types::value::Kind;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::{
    cursor::{
        protocol::{
            connect,
            proto::inference::v1::{
                inference_content_part, inference_core_message, inference_stream_response,
                run_inference_client_message, run_inference_server_message, InferenceAgentTool,
                InferenceContentPart, InferenceCoreMessage, InferenceExtendedUsageInfo,
                InferenceInvocationIdInfo, InferenceModelParameterValue, InferenceStreamRequest,
                InferenceStreamResponse, InferenceTextStreamPart, InferenceThinkingStreamPart,
                InferenceToolCall, InferenceToolCallStreamPart, InferenceToolResultContent,
                InferenceUsageInfo, RunInferenceAgentModeConfig, RunInferenceCompressedRequest,
                RunInferenceHeartbeat, RunInferenceInvocationEnd, RunInferenceInvocationError,
                RunInferenceInvocationResponse, RunInferenceInvokeModel,
                RunInferencePromptModelMetadata, RunInferenceRoutingMessage, RunInferenceRunReady,
                RunInferenceRunRequest, RunInferenceServerMessage, RunInferenceSubagentModelConfig,
                RunInferenceSubagentModelPolicy,
            },
        },
        transport::{TransportHandle, TransportParent, TransportRegistry},
    },
    model::{
        ContentPart, ModelConfig, ModelInvocation, ModelLatency, ModelRequest, ModelSpec,
        ModelType, ProjectedContent, ProjectedMessage, PromptSpec, Role, ToolCallContent,
        ToolDefinition, ToolResultContent, Usage,
    },
    plugin::PluginModelDescriptor,
    provider::ModelEvent,
    Error, Result,
};

const ROLE_USER: i32 = 1;
const ROLE_ASSISTANT: i32 = 2;
const ROLE_SYSTEM: i32 = 4;
const ENCODING_ZSTD: i32 = 1;
const ENCODING_GZIP: i32 = 2;
const MAX_INFERENCE_BYTES: usize = 8 * 1024 * 1024;
const MAX_MEDIA_BYTES: usize = 32 * 1024 * 1024;
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(4);

struct Session {
    model_id: String,
    routing_text: String,
    parameters: Vec<InferenceModelParameterValue>,
    generation: CancellationToken,
    heartbeats: CancellationToken,
    grok_slugs: Vec<String>,
}

impl Session {
    fn new(
        model_id: String,
        routing_text: String,
        parameters: Vec<InferenceModelParameterValue>,
        grok_slugs: Vec<String>,
    ) -> Self {
        Self {
            model_id,
            routing_text,
            parameters,
            generation: CancellationToken::new(),
            heartbeats: CancellationToken::new(),
            grok_slugs,
        }
    }
}

fn sessions() -> &'static Mutex<HashMap<String, Session>> {
    static SESSIONS: OnceLock<Mutex<HashMap<String, Session>>> = OnceLock::new();
    SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub async fn accept(
    registry: &TransportRegistry,
    request_id: &str,
    seqno: i64,
    message: run_inference_client_message::Message,
    parent: Option<TransportParent>,
) -> Result<()> {
    let handle = registry
        .get_or_create_for_append(request_id, model_of(&message).is_some())
        .await?;
    let _admission = handle.admit()?;
    if let Some(conversation_id) = conversation_of(&message) {
        handle.set_conversation_id(conversation_id)?;
    }
    if let Some(parent) = parent {
        handle.set_parent(parent)?;
    }
    tracing::info!(
        request_id,
        seqno,
        kind = message_kind(&message),
        "accepted local inference append"
    );
    match message {
        run_inference_client_message::Message::RunRequest(request) => {
            open_run(registry, &handle, request).await
        }
        run_inference_client_message::Message::InvokeModel(invoke) => {
            start_invocation(registry, &handle, invoke).await
        }
        run_inference_client_message::Message::ClientHeartbeat(_) => {
            let _delivered = emit_heartbeat(&handle)?;
            Ok(())
        }
        run_inference_client_message::Message::CancelInvocation(_) => {
            cancel_generation(request_id).await;
            Ok(())
        }
        run_inference_client_message::Message::FinishRun(_) => {
            finish_session(request_id).await;
            Ok(())
        }
        run_inference_client_message::Message::AgentEvent(_)
        | run_inference_client_message::Message::RunRequestLog(_)
        | run_inference_client_message::Message::ResolveSubagentModels(_)
        | run_inference_client_message::Message::ClientFirstCallTimings(_) => Ok(()),
    }
}

pub async fn project_prompt(
    request: &InferenceStreamRequest,
    routing_fallback: &str,
) -> Result<ModelRequest> {
    let mut instructions = String::new();
    let mut history = Vec::new();
    for (index, message) in request.messages.iter().enumerate() {
        if let Some(inference_core_message::Content::ToolContent(content)) = &message.content {
            push_tool_results(&mut history, index, content).await?;
            continue;
        }
        if message.role == ROLE_ASSISTANT && !message.tool_calls.is_empty() {
            let parts = message_parts(message).await?;
            history.push(assistant_with_calls(index, &parts, &message.tool_calls));
            continue;
        }
        let parts = message_parts(message).await?;
        if parts.is_empty() {
            continue;
        }
        match message.role {
            ROLE_SYSTEM => push_system(&mut instructions, &mut history, index, parts),
            ROLE_ASSISTANT if parts_are_text(&parts) => history.push(ProjectedMessage {
                message_id: format!("inference-{index}"),
                role: Role::Assistant,
                content: ProjectedContent::Assistant {
                    text: join_text(&parts),
                    thinking: String::new(),
                    replay_state: None,
                    calls: Vec::new(),
                },
            }),
            ROLE_ASSISTANT => history.push(projected_parts(index, Role::Assistant, parts)),
            _ => history.push(projected_parts(index, Role::User, parts)),
        }
    }
    if !history
        .iter()
        .any(|message| matches!(message.role, Role::User | Role::Assistant))
        && !routing_fallback.is_empty()
    {
        history.push(ProjectedMessage {
            message_id: "inference-routing".into(),
            role: Role::User,
            content: ProjectedContent::Parts(vec![ContentPart::Text {
                text: routing_fallback.to_owned(),
            }]),
        });
    }
    if history.is_empty() {
        return Err(Error::Protocol(
            "inference request has no user content".into(),
        ));
    }
    if instructions.is_empty() {
        instructions = "Reply to the latest user message.".into();
    }
    let model_id = request_model_id(request);
    Ok(ModelRequest {
        prompt: PromptSpec {
            instructions,
            tools: project_tools(&request.tools),
        },
        model: ModelSpec::new(model_id),
        history,
    })
}

fn project_tools(tools: &[InferenceAgentTool]) -> Vec<ToolDefinition> {
    tools
        .iter()
        .filter(|tool| !tool.name.is_empty())
        .map(|tool| ToolDefinition {
            name: tool.name.clone(),
            description: tool.description.clone(),
            parameters: restore_empty_tool_schema(&tool.name, parameters_value(&tool.parameters)),
        })
        .collect()
}

async fn push_tool_results(
    history: &mut Vec<ProjectedMessage>,
    index: usize,
    content: &InferenceToolResultContent,
) -> Result<()> {
    for (part_index, part) in content.parts.iter().enumerate() {
        let mut provider_parts = Vec::new();
        for content in &part.experimental_content {
            if let Some(decoded) = content_part(content).await? {
                provider_parts.push(decoded);
            }
        }
        history.push(ProjectedMessage {
            message_id: format!("inference-{index}-{part_index}"),
            role: Role::Tool,
            content: ProjectedContent::ToolResult(ToolResultContent {
                call_id: part.tool_call_id.clone(),
                name: part.tool_name.clone(),
                content: value_text(&part.result),
                is_error: part.is_error,
                image: None,
                provider_parts,
            }),
        });
    }
    Ok(())
}

fn assistant_with_calls(
    index: usize,
    parts: &[ContentPart],
    tool_calls: &[InferenceToolCall],
) -> ProjectedMessage {
    ProjectedMessage {
        message_id: format!("inference-{index}"),
        role: Role::Assistant,
        content: ProjectedContent::Assistant {
            text: join_text(parts),
            thinking: String::new(),
            replay_state: None,
            calls: tool_calls
                .iter()
                .enumerate()
                .map(|(call_index, call)| ToolCallContent {
                    index: call_index,
                    call_id: call.tool_call_id.clone(),
                    name: call.tool_name.clone(),
                    arguments: tool_call_arguments(call),
                })
                .collect(),
        },
    }
}

fn tool_call_arguments(call: &InferenceToolCall) -> serde_json::Value {
    if let Ok(value) = serde_json::from_str(&call.raw_tool_call_args) {
        return value;
    }
    parameters_value(&call.args)
}

fn parameters_value(bytes: &[u8]) -> serde_json::Value {
    if bytes.is_empty() {
        return serde_json::json!({});
    }
    if let Some(value) = json_object_bytes(bytes) {
        return unwrap_embedded_schema(value);
    }
    if let Ok(message) = prost_types::Struct::decode(bytes) {
        let value = unwrap_embedded_schema(struct_json(&message));
        if json_schema_has_fields(&value)
            || value.as_object().is_some_and(|object| !object.is_empty())
        {
            return value;
        }
    }
    if let Ok(message) = prost_types::Value::decode(bytes) {
        if let Some(Kind::StringValue(text)) = message.kind.as_ref() {
            if let Some(value) = json_object_bytes(text.as_bytes()) {
                return unwrap_embedded_schema(value);
            }
        }
    }
    serde_json::json!({})
}

fn json_object_bytes(bytes: &[u8]) -> Option<serde_json::Value> {
    let value = serde_json::from_slice::<serde_json::Value>(bytes).ok()?;
    match value {
        serde_json::Value::Object(_) => Some(value),
        serde_json::Value::String(text) => {
            let nested = serde_json::from_str::<serde_json::Value>(&text).ok()?;
            nested.is_object().then_some(nested)
        }
        _ => None,
    }
}

fn unwrap_embedded_schema(value: serde_json::Value) -> serde_json::Value {
    if json_schema_has_fields(&value) {
        return value;
    }
    let Some(object) = value.as_object() else {
        return value;
    };
    for key in ["jsonSchema", "input_schema", "parameters", "schema"] {
        if let Some(inner) = object.get(key).filter(|inner| inner.is_object()).cloned() {
            return unwrap_embedded_schema(inner);
        }
    }
    value
}

fn restore_empty_tool_schema(name: &str, parameters: serde_json::Value) -> serde_json::Value {
    if !parameters
        .as_object()
        .is_some_and(|object| object.is_empty())
    {
        return parameters;
    }
    known_latest_tool_schema(name).unwrap_or(parameters)
}

fn known_latest_tool_schema(name: &str) -> Option<serde_json::Value> {
    static SCHEMAS: OnceLock<serde_json::Map<String, serde_json::Value>> = OnceLock::new();
    SCHEMAS
        .get_or_init(cursor_tool_parameters)
        .get(name)
        .cloned()
}

fn cursor_tool_parameters() -> serde_json::Map<String, serde_json::Value> {
    let document: serde_json::Value =
        serde_json::from_str(include_str!("../../../prompt/cursor/tools.json"))
            .expect("cursor tool definitions are valid");
    let mut schemas = serde_json::Map::new();
    let Some(tools) = document.get("tools").and_then(serde_json::Value::as_array) else {
        return schemas;
    };
    for tool in tools {
        let Some(function) = tool.get("function") else {
            continue;
        };
        let Some(name) = function.get("name").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let Some(parameters) = function.get("parameters").cloned() else {
            continue;
        };
        schemas.insert(name.to_owned(), parameters);
    }
    schemas
}

fn json_schema_has_fields(value: &serde_json::Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    ["properties", "anyOf", "oneOf", "allOf", "items"]
        .into_iter()
        .any(|key| object.contains_key(key))
}

fn struct_json(value: &prost_types::Struct) -> serde_json::Value {
    serde_json::Value::Object(
        value
            .fields
            .iter()
            .map(|(key, value)| (key.clone(), prost_json(value)))
            .collect(),
    )
}

fn prost_json(value: &prost_types::Value) -> serde_json::Value {
    match value.kind.as_ref() {
        None | Some(Kind::NullValue(_)) => serde_json::Value::Null,
        Some(Kind::NumberValue(number)) => serde_json::Number::from_f64(*number)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        Some(Kind::StringValue(text)) => serde_json::Value::String(text.clone()),
        Some(Kind::BoolValue(flag)) => serde_json::Value::Bool(*flag),
        Some(Kind::StructValue(nested)) => struct_json(nested),
        Some(Kind::ListValue(values)) => {
            serde_json::Value::Array(values.values.iter().map(prost_json).collect())
        }
    }
}

fn push_system(
    instructions: &mut String,
    history: &mut Vec<ProjectedMessage>,
    index: usize,
    parts: Vec<ContentPart>,
) {
    let mut media = Vec::new();
    for part in parts {
        match part {
            ContentPart::Text { text } => {
                if text.is_empty() {
                    continue;
                }
                if !instructions.is_empty() {
                    instructions.push('\n');
                }
                instructions.push_str(&text);
            }
            image => media.push(image),
        }
    }
    if !media.is_empty() {
        history.push(projected_parts(index, Role::User, media));
    }
}

fn projected_parts(index: usize, role: Role, parts: Vec<ContentPart>) -> ProjectedMessage {
    ProjectedMessage {
        message_id: format!("inference-{index}"),
        role,
        content: ProjectedContent::Parts(parts),
    }
}

fn parts_are_text(parts: &[ContentPart]) -> bool {
    parts
        .iter()
        .all(|part| matches!(part, ContentPart::Text { .. }))
}

fn join_text(parts: &[ContentPart]) -> String {
    parts
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } => Some(text.as_str()),
            ContentPart::Image { .. } => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

async fn message_parts(message: &InferenceCoreMessage) -> Result<Vec<ContentPart>> {
    match &message.content {
        Some(inference_core_message::Content::Text(text)) => {
            if text.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![ContentPart::Text { text: text.clone() }])
            }
        }
        Some(inference_core_message::Content::Parts(parts)) => {
            let mut output = Vec::new();
            for part in &parts.parts {
                if let Some(part) = content_part(part).await? {
                    output.push(part);
                }
            }
            Ok(output)
        }
        Some(inference_core_message::Content::ToolContent(content)) => {
            let text = content
                .parts
                .iter()
                .map(|part| {
                    let body = value_text(&part.result);
                    if part.tool_name.is_empty() {
                        body
                    } else if body.is_empty() {
                        format!("Tool result ({})", part.tool_name)
                    } else {
                        format!("Tool result ({}): {body}", part.tool_name)
                    }
                })
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            if text.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![ContentPart::Text { text }])
            }
        }
        None => Ok(Vec::new()),
    }
}

async fn content_part(part: &InferenceContentPart) -> Result<Option<ContentPart>> {
    match &part.part {
        Some(inference_content_part::Part::Text(text)) if !text.text.is_empty() => {
            Ok(Some(ContentPart::Text {
                text: text.text.clone(),
            }))
        }
        Some(inference_content_part::Part::Image(image)) => {
            Ok(Some(attached_media(&image.data, &image.mime_type).await?))
        }
        Some(inference_content_part::Part::File(file))
            if visual_hint(&file.media_type, &file.data) =>
        {
            Ok(Some(attached_media(&file.data, &file.media_type).await?))
        }
        Some(inference_content_part::Part::File(file)) => {
            let name = if file.filename.is_empty() {
                "file"
            } else {
                file.filename.as_str()
            };
            Ok(Some(ContentPart::Text {
                text: format!("[File: {name}]"),
            }))
        }
        _ => Ok(None),
    }
}

fn visual_hint(mime: &str, data: &str) -> bool {
    is_visual_mime(mime)
        || data.trim().starts_with("data:image/")
        || data.trim().starts_with("data:video/")
}

pub async fn attached_media(data: &str, mime_hint: &str) -> Result<ContentPart> {
    let data = data.trim();
    if data.is_empty() {
        return Err(Error::Protocol("attached media is empty".into()));
    }
    if let Some(url) = remote_url(data) {
        return fetch_remote_media(url, mime_hint).await;
    }
    let (mime, bytes) = inline_media(data, mime_hint)?;
    if bytes.len() > MAX_MEDIA_BYTES {
        return Err(Error::Protocol(
            "attached media exceeds the size limit".into(),
        ));
    }
    if !is_visual_mime(&mime) {
        return Err(Error::Protocol(format!(
            "attached media type {mime} is not an image or video"
        )));
    }
    Ok(ContentPart::Image {
        mime_type: mime,
        data: bytes,
    })
}

fn remote_url(data: &str) -> Option<&str> {
    if data.starts_with("https://") || data.starts_with("http://") {
        Some(data)
    } else {
        None
    }
}

fn inline_media(data: &str, mime_hint: &str) -> Result<(String, Vec<u8>)> {
    if let Some(rest) = data.strip_prefix("data:") {
        let (header, payload) = rest
            .split_once(',')
            .ok_or_else(|| Error::Protocol("attached media data URL has no payload".into()))?;
        let declared = header.split(';').next().unwrap_or("").trim();
        let bytes = if header.split(';').any(|part| part.trim() == "base64") {
            decode_base64(payload)?
        } else {
            payload.as_bytes().to_vec()
        };
        return Ok((choose_mime(declared, mime_hint, &bytes), bytes));
    }
    let bytes = decode_base64(data)?;
    Ok((choose_mime("", mime_hint, &bytes), bytes))
}

fn choose_mime(declared: &str, hint: &str, bytes: &[u8]) -> String {
    let declared = declared.trim();
    if is_visual_mime(declared) {
        return declared.to_ascii_lowercase();
    }
    let hint = hint.trim();
    if is_visual_mime(hint) {
        return hint.to_ascii_lowercase();
    }
    sniff_mime(bytes)
        .unwrap_or("application/octet-stream")
        .to_string()
}

fn is_visual_mime(mime: &str) -> bool {
    let mime = mime.trim().to_ascii_lowercase();
    mime.starts_with("image/") || mime.starts_with("video/")
}

fn sniff_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        Some("video/mp4")
    } else if bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        Some("video/webm")
    } else {
        None
    }
}

fn decode_base64(payload: &str) -> Result<Vec<u8>> {
    let compact: String = payload
        .chars()
        .filter(|char| !char.is_whitespace())
        .collect();
    STANDARD
        .decode(compact.as_bytes())
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(compact.as_bytes()))
        .map_err(|_| Error::Protocol("attached media is not valid base64".into()))
}

async fn fetch_remote_media(url: &str, mime_hint: &str) -> Result<ContentPart> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .redirect(reqwest::redirect::Policy::limited(4))
        .build()
        .map_err(|error| Error::Protocol(format!("attached media client: {error}")))?;
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|_| Error::Protocol("attached media could not be downloaded".into()))?;
    let status = response.status();
    if !status.is_success() {
        return Err(Error::Protocol(format!(
            "attached media download returned {status}"
        )));
    }
    let header_mime = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .unwrap_or("")
        .trim()
        .to_string();
    let bytes = response
        .bytes()
        .await
        .map_err(|_| Error::Protocol("attached media download ended early".into()))?;
    if bytes.len() > MAX_MEDIA_BYTES {
        return Err(Error::Protocol(
            "attached media exceeds the size limit".into(),
        ));
    }
    let mime = choose_mime(&header_mime, mime_hint, &bytes);
    if !is_visual_mime(&mime) {
        return Err(Error::Protocol(format!(
            "attached media type {mime} is not an image or video"
        )));
    }
    Ok(ContentPart::Image {
        mime_type: mime,
        data: bytes.to_vec(),
    })
}

fn value_text(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    if let Ok(value) = prost_types::Value::decode(bytes) {
        return kind_text(value.kind.as_ref(), 0);
    }
    if let Some(text) = struct_text(bytes) {
        return text;
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    String::new()
}

fn struct_text(bytes: &[u8]) -> Option<String> {
    let message = prost_types::Struct::decode(bytes).ok()?;
    let text = serde_json::to_string(&struct_json(&message)).ok()?;
    (text != "{}").then_some(text)
}

fn kind_text(kind: Option<&Kind>, depth: usize) -> String {
    if depth > 12 {
        return String::new();
    }
    match kind {
        Some(Kind::StringValue(text)) => text.clone(),
        Some(Kind::NumberValue(value)) => value.to_string(),
        Some(Kind::BoolValue(value)) => value.to_string(),
        Some(Kind::StructValue(fields)) => fields
            .fields
            .iter()
            .map(|(key, value)| format!("{key}: {}", kind_text(value.kind.as_ref(), depth + 1)))
            .collect::<Vec<_>>()
            .join("\n"),
        Some(Kind::ListValue(values)) => values
            .values
            .iter()
            .map(|value| kind_text(value.kind.as_ref(), depth + 1))
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

pub fn local_prompt_metadata(
    model_type: Option<ModelType>,
    display_name: &str,
    provider_model_id: &str,
) -> RunInferencePromptModelMetadata {
    let name = format!("{display_name} {provider_model_id}").to_ascii_lowercase();
    let mut metadata = RunInferencePromptModelMetadata {
        prompt_version: "latest".to_owned(),
        self_identity_name: prompt_self_identity(display_name, provider_model_id),
        ..Default::default()
    };

    if name.contains("gemini") {
        metadata.vendor = "google".to_owned();
        metadata.is_gemini3 = true;
    } else if name.contains("grok") {
        metadata.vendor = "xai".to_owned();
        if contains_any(&name, &["4.7", "4-7", "4.6", "4-6"]) {
            metadata.is_grok46_product_prompt = true;
        } else if contains_any(&name, &["4.5", "4-5"]) {
            metadata.is_grok45_product_prompt = true;
        } else {
            metadata.is_grok46_product_prompt = true;
        }
    } else if name.contains("haiku") {
        metadata.vendor = "anthropic".to_owned();
        metadata.prompt_version = "haiku".to_owned();
        metadata.is_claude_4x = true;
    } else if name.contains("fable") {
        metadata.vendor = "anthropic".to_owned();
        metadata.is_claude_4x = true;
        if contains_any(&name, &["5.1", "5-1"]) {
            metadata.is_fable51 = true;
        } else {
            metadata.is_fable5 = true;
        }
    } else if name.contains("opus") {
        metadata.vendor = "anthropic".to_owned();
        metadata.is_claude_4x = true;
        if contains_any(&name, &["5.5", "5-5"]) {
            metadata.is_opus55 = true;
        } else if contains_any(&name, &["4.8", "4-8"]) {
            metadata.is_opus48 = true;
        } else if contains_any(&name, &["4.6", "4-6"]) {
            metadata.is_opus46 = true;
        } else if contains_any(&name, &["4.5", "4-5"]) {
            metadata.is_opus45 = true;
        } else {
            metadata.is_opus5 = true;
        }
    } else if name.contains("sonnet") {
        metadata.vendor = "anthropic".to_owned();
        metadata.is_claude_4x = true;
        if contains_any(&name, &["4.5", "4-5"]) {
            metadata.is_sonnet45 = true;
        } else {
            metadata.is_sonnet4 = true;
        }
    } else if name.contains("claude") {
        metadata.vendor = "anthropic".to_owned();
        metadata.is_claude_4x = true;
    } else if name.contains("matterhorn") {
        metadata.vendor = "cursor".to_owned();
        metadata.is_composer_matterhorn = true;
        metadata.is_composer2 = true;
    } else if name.contains("composer") {
        metadata.vendor = "cursor".to_owned();
        if contains_any(&name, &["1.5", "1-5"]) {
            metadata.is_composer15 = true;
        } else if contains_any(&name, &["composer-2", "composer2", "composer 2"]) {
            metadata.is_composer2 = true;
        } else {
            metadata.is_composer1 = true;
        }
    } else if name.contains("glm") || name.contains("zai") {
        metadata.vendor = "zai".to_owned();
    } else if name.contains("codex") {
        metadata.vendor = "openai".to_owned();
        metadata.prompt_version = "gpt5-codex".to_owned();
        metadata.is_codex_family = true;
        metadata.is_gpt5_family = true;
        if name.contains("spark") {
            metadata.is_gpt53_codex_spark = true;
        } else if contains_any(&name, &["5.3", "5-3"]) {
            metadata.is_gpt53_codex = true;
        } else if contains_any(&name, &["5.2", "5-2"]) {
            metadata.is_gpt52_codex = true;
        }
    } else if contains_any(&name, &["gpt-6", "gpt6", "gpt-5.6", "gpt-5-6", "gpt56"]) {
        metadata.vendor = "openai".to_owned();
        metadata.is_gpt56 = true;
        metadata.is_gpt5_family = true;
    } else if contains_any(&name, &["gpt-5.5", "gpt-5-5"]) {
        metadata.vendor = "openai".to_owned();
        metadata.is_gpt55 = true;
        metadata.is_gpt5_family = true;
    } else if contains_any(&name, &["gpt-5.4", "gpt-5-4"]) {
        metadata.vendor = "openai".to_owned();
        metadata.is_gpt54 = true;
        metadata.is_gpt5_family = true;
    } else if contains_any(&name, &["gpt-5.2", "gpt-5-2"]) {
        metadata.vendor = "openai".to_owned();
        metadata.is_gpt52 = true;
        metadata.is_gpt5_family = true;
    } else if contains_any(&name, &["gpt-5.1", "gpt-5-1"]) {
        metadata.vendor = "openai".to_owned();
        metadata.is_gpt51 = true;
        metadata.is_gpt5_family = true;
    } else if contains_any(&name, &["gpt-5", "gpt5", "gpt"]) {
        metadata.vendor = "openai".to_owned();
        metadata.is_gpt5 = true;
        metadata.is_gpt5_family = true;
    } else {
        metadata.vendor = match model_type {
            Some(ModelType::OpenAi) => "openai",
            Some(ModelType::Anthropic) => "anthropic",
            None => "unknown",
        }
        .to_owned();
    }

    metadata.agent_mode_configs = agent_mode_configs();
    metadata
}

fn agent_mode_configs() -> Vec<RunInferenceAgentModeConfig> {
    ["agent", "chat", "plan", "debug", "triage", "multitask"]
        .into_iter()
        .map(|mode_id| RunInferenceAgentModeConfig {
            mode_id: mode_id.to_owned(),
            enable_ask_question_tool: mode_id == "agent",
            switch_mode_tool_config: None,
        })
        .collect()
}

struct SubagentModelRecord {
    route_id: String,
    display_name: String,
    provider_model_id: String,
}

fn subagent_record(
    route_id: &str,
    display_name: &str,
    provider_model_id: &str,
) -> SubagentModelRecord {
    SubagentModelRecord {
        route_id: route_id.to_owned(),
        display_name: display_name.to_owned(),
        provider_model_id: provider_model_id.to_owned(),
    }
}

fn advertised_slug(record: &SubagentModelRecord) -> String {
    let name = record.display_name.trim();
    if name.is_empty() {
        record.route_id.trim().to_owned()
    } else {
        name.to_owned()
    }
}

fn configured_subagent_models(
    models: &[ModelConfig],
    plugins: &[PluginModelDescriptor],
) -> Vec<SubagentModelRecord> {
    let mut records = Vec::with_capacity(models.len() + plugins.len());
    for model in models {
        records.push(subagent_record(
            &model.model_hash,
            &model.display_name,
            &model.model_id,
        ));
    }
    for model in plugins {
        records.push(subagent_record(
            &model.id,
            &model.display_name,
            &model.model_id,
        ));
    }
    records
}

fn cursor_grok_slugs() -> Vec<String> {
    const TIERS: &[&str] = &["low", "medium", "high", "xhigh"];
    let mut slugs = Vec::with_capacity(TIERS.len() * 4);
    for tier in TIERS {
        for speed in ["", "-fast"] {
            slugs.push(format!("grok-4.7-{tier}{speed}"));
            slugs.push(format!("cursor-grok-4.6-{tier}{speed}"));
        }
    }
    slugs
}

fn grok_seed_slugs() -> Vec<String> {
    let mut slugs = cursor_grok_slugs();
    slugs.push("cursor-grok-4.5-low".to_owned());
    slugs.sort();
    slugs.dedup();
    slugs
}

fn grok_slugs_for(observed: Option<&BTreeSet<String>>) -> Vec<String> {
    match observed {
        Some(slugs) => slugs.iter().cloned().collect(),
        None => grok_seed_slugs(),
    }
}

fn observed_grok_slot() -> &'static std::sync::Mutex<Option<BTreeSet<String>>> {
    static SLOT: OnceLock<std::sync::Mutex<Option<BTreeSet<String>>>> = OnceLock::new();
    SLOT.get_or_init(|| std::sync::Mutex::new(None))
}

fn grok_slugs_for_catalog() -> Vec<String> {
    let observed = observed_grok_slot()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    grok_slugs_for(observed.as_ref())
}

fn remember_task_grok_slugs(tools: &[InferenceAgentTool]) {
    for tool in tools {
        if !tool.name.eq_ignore_ascii_case("Task") {
            continue;
        }
        let Some(found) = observed_grok_slugs(&tool.description) else {
            continue;
        };
        *observed_grok_slot()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(found);
        return;
    }
}

fn observed_grok_slugs(description: &str) -> Option<BTreeSet<String>> {
    let marker_at = description.find(TASK_MODEL_MARKER)?;
    let tail = &description[marker_at + TASK_MODEL_MARKER.len()..];
    let section = match tail.find("\n\n") {
        Some(end) => &tail[..end],
        None => tail,
    };
    let mut found = BTreeSet::new();
    for line in section.lines() {
        let line = line.trim().trim_start_matches(['-', '*']).trim();
        if line.is_empty() || line.eq_ignore_ascii_case("inherit") {
            continue;
        }
        let slug = line
            .split([':', ','])
            .next()
            .unwrap_or(line)
            .split_whitespace()
            .next()
            .unwrap_or("");
        let slug = slug.trim().trim_matches('`').to_ascii_lowercase();
        if is_grok_series_slug(&slug) {
            found.insert(slug);
        }
    }
    Some(found)
}

fn is_grok_series_slug(slug: &str) -> bool {
    !slug.is_empty()
        && !slug.contains(char::is_whitespace)
        && (slug.starts_with("grok-") || slug.starts_with("cursor-grok-"))
}

fn spoken_aliases(slug: &str) -> Vec<String> {
    let slug = slug.trim().to_ascii_lowercase();
    let mut forms = Vec::new();
    let dotted_slug = dotted(&slug);
    push_spoken(&mut forms, &slug, &dotted_slug);
    if slug.starts_with("grok-") || slug.starts_with("cursor-grok-") {
        push_spoken(&mut forms, &slug, &spaced(&dotted_slug));
        if let Some(rest) = dotted_slug.strip_prefix("cursor-") {
            push_spoken(&mut forms, &slug, rest);
            push_spoken(&mut forms, &slug, &spaced(rest));
        }
        return forms;
    }
    if let Some(short) = family_suffix(&slug) {
        push_spoken(&mut forms, &slug, &short);
        push_spoken(&mut forms, &slug, &dotted(&short));
        if let Some(compact) = compact_family(&short) {
            push_spoken(&mut forms, &slug, &compact);
        }
        push_spoken(&mut forms, &slug, &spaced(&short));
    }
    push_spoken(&mut forms, &slug, &spaced(&slug));
    forms
}

fn push_spoken(forms: &mut Vec<String>, slug: &str, form: &str) {
    let form = form.trim();
    if form.is_empty() || form == slug || forms.iter().any(|existing| existing == form) {
        return;
    }
    forms.push(form.to_owned());
}

fn family_suffix(slug: &str) -> Option<String> {
    let (vendor, rest) = slug.split_once('-')?;
    if !matches!(vendor, "claude" | "gemini" | "gpt" | "openai") {
        return None;
    }
    let rest = rest.trim();
    if rest.starts_with(|character: char| character.is_ascii_alphabetic()) {
        Some(rest.to_owned())
    } else {
        None
    }
}

fn dotted(value: &str) -> String {
    let chars: Vec<char> = value.chars().collect();
    let mut output = String::new();
    let mut index = 0;
    while index < chars.len() {
        if chars[index] == '-' {
            let left = output
                .chars()
                .rev()
                .take_while(|character| character.is_ascii_digit())
                .count();
            let mut next = index + 1;
            while next < chars.len() && chars[next].is_ascii_digit() {
                next += 1;
            }
            if left > 0 && next > index + 1 {
                output.push('.');
                index += 1;
                continue;
            }
        }
        output.push(chars[index]);
        index += 1;
    }
    output
}

fn compact_family(short: &str) -> Option<String> {
    let (family, rest) = short.split_once('-')?;
    if family.is_empty()
        || !family
            .chars()
            .all(|character| character.is_ascii_alphabetic())
        || !rest.starts_with(|character: char| character.is_ascii_digit())
    {
        return None;
    }
    Some(format!("{family}{}", dotted(rest)))
}

fn spaced(value: &str) -> String {
    let tokens: Vec<&str> = value.split('-').filter(|token| !token.is_empty()).collect();
    if tokens.len() >= 3
        && tokens[tokens.len() - 1]
            .chars()
            .all(|character| character.is_ascii_digit())
        && tokens[tokens.len() - 2]
            .chars()
            .all(|character| character.is_ascii_digit())
    {
        let head = tokens[..tokens.len() - 2].join(" ");
        format!(
            "{head} {}.{}",
            tokens[tokens.len() - 2],
            tokens[tokens.len() - 1]
        )
    } else {
        tokens.join(" ")
    }
}

const STALE_SUBAGENT_MODEL_LINES: &[&str] = &[
    "- claude-opus-5-thinking-high",
    "- composer-2.5-fast",
    "- cursor-grok-4.5-low",
    "- cursor-grok-4.6-high-fast",
    "- gpt-5.6-sol-medium",
];

const TASK_MODEL_MARKER: &str =
    "Choose from the following list only when the user explicitly requests a subagent model:";

fn task_model_guidance(entries: &[(String, Vec<String>)]) -> String {
    let mut lines = vec![
        "Subagent model".to_owned(),
        String::new(),
        "When the user names a subagent model, set model to the matching slug. Each name after the colon is the same model.".to_owned(),
    ];
    for (slug, aliases) in entries {
        let shown = aliases
            .iter()
            .filter(|alias| alias.as_str() != slug)
            .map(String::as_str)
            .collect::<Vec<_>>();
        if shown.is_empty() {
            lines.push(format!("- {slug}"));
        } else {
            lines.push(format!("- {slug}: {}", shown.join(", ")));
        }
    }
    lines.push(String::new());
    lines.push("When the user does not name a model, set model to inherit.".to_owned());
    lines.join("\n")
}

fn rewrite_task_model_section(description: &str, entries: &[(String, Vec<String>)]) -> String {
    if entries.is_empty() {
        return description.to_owned();
    }
    let guidance = task_model_guidance(entries);
    let stripped = description
        .lines()
        .filter(|line| !STALE_SUBAGENT_MODEL_LINES.contains(&line.trim()))
        .collect::<Vec<_>>()
        .join("\n");
    if let Some(marker) = stripped.find(TASK_MODEL_MARKER) {
        let start = stripped[..marker].rfind("Subagent model").unwrap_or(marker);
        let tail = &stripped[marker + TASK_MODEL_MARKER.len()..];
        let end_rel = tail.find("\n\n").unwrap_or(tail.len());
        let mut output = stripped[..start].trim_end().to_owned();
        if !output.is_empty() {
            output.push_str("\n\n");
        }
        output.push_str(&guidance);
        let rest = tail[end_rel..].trim_start_matches('\n');
        if !rest.is_empty() {
            output.push_str("\n\n");
            output.push_str(rest);
        }
        return output;
    }
    format!("{stripped}\n\n{guidance}")
}

fn apply_task_model_catalog(
    tool: &mut crate::model::ToolDefinition,
    entries: &[(String, Vec<String>)],
) {
    if tool.name != "Task" || entries.is_empty() {
        return;
    }
    tool.description = rewrite_task_model_section(&tool.description, entries);
    let Some(node) = tool.parameters.pointer_mut("/properties/model/description") else {
        return;
    };
    let Some(description) = node.as_str() else {
        return;
    };
    let slugs = entries
        .iter()
        .map(|(slug, _)| slug.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let stale = "Use \"inherit\" unless the user explicitly requested another listed model.";
    let mut base = description.replace(stale, "");
    base.push_str(&format!(
        " When the user names a model, pass its slug from this list: {slugs}. Otherwise pass inherit."
    ));
    *node = serde_json::Value::String(base.trim().to_owned());
}

async fn task_model_entries(
    registry: &crate::cursor::transport::TransportRegistry,
    grok_slugs: &[String],
) -> Result<Vec<(String, Vec<String>)>> {
    let stored_models = registry.store().models().await?;
    let plugin_models = match registry.plugins() {
        Some(plugins) => plugins.configured_models().await,
        None => Vec::new(),
    };
    let config = subagent_model_config(
        "",
        false,
        configured_subagent_models(&stored_models, &plugin_models),
        grok_slugs,
    );
    let Some(config) = config else {
        return Ok(Vec::new());
    };
    Ok(config
        .models
        .into_iter()
        .map(|model| {
            let aliases = model
                .legacy_aliases
                .into_iter()
                .filter(|alias| !is_sixteen_hex(alias))
                .collect();
            (model.slug, aliases)
        })
        .collect())
}

fn subagent_model_config(
    parent_model_id: &str,
    parent_max_mode: bool,
    models: Vec<SubagentModelRecord>,
    grok_slugs: &[String],
) -> Option<RunInferenceSubagentModelConfig> {
    let models = grok_slugs
        .iter()
        .map(|slug| slug.trim())
        .filter(|slug| !slug.is_empty())
        .map(|slug| subagent_record("", slug, slug))
        .chain(models)
        .collect::<Vec<_>>();
    let mut reserved = std::collections::BTreeSet::new();
    for model in &models {
        let slug = advertised_slug(model);
        if slug.is_empty() {
            continue;
        }
        if !reserved.insert(slug) {
            let route_id = model.route_id.trim();
            if !route_id.is_empty() {
                reserved.insert(route_id.to_owned());
            }
        }
    }
    let mut entries = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for model in models {
        let mut slug = advertised_slug(&model);
        let route_id = model.route_id.trim();
        if slug.is_empty() {
            continue;
        }
        if !seen.insert(slug.clone()) {
            if route_id.is_empty() || !seen.insert(route_id.to_owned()) {
                continue;
            }
            slug = route_id.to_owned();
        }
        let mut aliases = Vec::new();
        let mut candidates = vec![
            route_id.to_owned(),
            model.provider_model_id.trim().to_owned(),
        ];
        candidates.extend(spoken_aliases(&slug));
        for alias in candidates {
            let alias = alias.trim();
            if alias.is_empty() || alias == slug || reserved.contains(alias) {
                continue;
            }
            if aliases.iter().any(|existing: &String| existing == alias) {
                continue;
            }
            if entries
                .iter()
                .any(|entry: &RunInferenceSubagentModelPolicy| {
                    entry
                        .legacy_aliases
                        .iter()
                        .any(|existing| existing == alias)
                })
            {
                continue;
            }
            aliases.push(alias.to_owned());
        }
        entries.push(RunInferenceSubagentModelPolicy {
            slug,
            advertised: true,
            valid: true,
            blocked: false,
            requires_max_mode: false,
            representative_cost_dollars: 0.0,
            legacy_aliases: aliases,
        });
    }
    let parent_already_listed = entries.iter().any(|entry| {
        entry.slug == parent_model_id
            || entry
                .legacy_aliases
                .iter()
                .any(|alias| alias == parent_model_id)
    });
    if !parent_model_id.is_empty()
        && !parent_already_listed
        && seen.insert(parent_model_id.to_owned())
    {
        entries.push(RunInferenceSubagentModelPolicy {
            slug: parent_model_id.to_owned(),
            advertised: true,
            valid: true,
            blocked: false,
            requires_max_mode: false,
            representative_cost_dollars: 0.0,
            legacy_aliases: Vec::new(),
        });
    }
    if entries.is_empty() {
        return None;
    }
    Some(RunInferenceSubagentModelConfig {
        force_policy: "none".into(),
        force_model_id: None,
        parent_max_mode,
        models: entries,
        task_tool_omitted: false,
        parent_requested_model_name: parent_model_id.to_owned(),
    })
}

fn prompt_self_identity(display_name: &str, provider_model_id: &str) -> String {
    if !display_name.is_empty() {
        display_name.to_owned()
    } else if !provider_model_id.is_empty() && !is_sixteen_hex(provider_model_id) {
        provider_model_id.to_owned()
    } else {
        String::new()
    }
}

fn is_sixteen_hex(value: &str) -> bool {
    value.len() == 16 && value.chars().all(|character| character.is_ascii_hexdigit())
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

async fn open_run(
    registry: &TransportRegistry,
    handle: &TransportHandle,
    request: RunInferenceRunRequest,
) -> Result<()> {
    let model = request.requested_model.clone().unwrap_or_default();
    let routing_text = routing_user_text(&request.routing_conversation);
    let mut table = sessions().lock().await;
    if let Some(previous) = table.remove(handle.request_id()) {
        previous.heartbeats.cancel();
        previous.generation.cancel();
    }
    let parameters = model.parameters.clone();
    let grok_slugs = grok_slugs_for_catalog();
    let session = Session::new(
        model.model_id.clone(),
        routing_text,
        parameters,
        grok_slugs.clone(),
    );
    let heartbeats = session.heartbeats.clone();
    table.insert(handle.request_id().to_owned(), session);
    drop(table);
    let model_id = model.model_id.clone();
    let mut metadata = if model_id.is_empty() {
        local_prompt_metadata(None, "", "")
    } else {
        match registry.store().model_for_requested_id(&model_id).await? {
            Some(stored) => local_prompt_metadata(
                Some(stored.model_type),
                &stored.display_name,
                &stored.model_id,
            ),
            None => local_prompt_metadata(None, "", &model_id),
        }
    };
    let stored_models = registry.store().models().await?;
    let plugin_models = match registry.plugins() {
        Some(plugins) => plugins.configured_models().await,
        None => Vec::new(),
    };
    metadata.subagent_model_config = subagent_model_config(
        &model_id,
        model.max_mode,
        configured_subagent_models(&stored_models, &plugin_models),
        &grok_slugs,
    );
    if !emit(
        handle,
        &server(run_inference_server_message::Message::RunReady(
            RunInferenceRunReady {
                resolved_model: Some(model),
                prompt_model_metadata: Some(metadata.clone()),
                accepts_client_heartbeat: true,
            },
        )),
    )? {
        return Err(Error::RunNotFound(handle.request_id().to_owned()));
    }
    spawn_heartbeats(handle.clone(), heartbeats);
    tracing::info!(
        request_id = handle.request_id(),
        model_id,
        prompt_vendor = metadata.vendor.as_str(),
        prompt_version = metadata.prompt_version.as_str(),
        "inference run ready"
    );
    Ok(())
}

async fn start_invocation(
    registry: &TransportRegistry,
    handle: &TransportHandle,
    invoke: RunInferenceInvokeModel,
) -> Result<()> {
    let request = stream_request(&invoke)?;
    let invocation_id = invoke.invocation_id.clone();
    let (model_id, routing_text, parameters, cancel, heartbeats, grok_slugs) = {
        let mut table = sessions().lock().await;
        let created = !table.contains_key(handle.request_id());
        let session = table
            .entry(handle.request_id().to_owned())
            .or_insert_with(|| {
                Session::new(
                    String::new(),
                    String::new(),
                    Vec::new(),
                    grok_slugs_for_catalog(),
                )
            });
        if session.model_id.is_empty() {
            session.model_id = request_model_id(&request);
        }
        session.generation.cancel();
        session.generation = CancellationToken::new();
        (
            session.model_id.clone(),
            session.routing_text.clone(),
            session.parameters.clone(),
            session.generation.clone(),
            created.then(|| session.heartbeats.clone()),
            session.grok_slugs.clone(),
        )
    };
    if let Some(heartbeats) = heartbeats {
        spawn_heartbeats(handle.clone(), heartbeats);
    }
    let mut projected = project_prompt(&request, &routing_text).await?;
    match task_model_entries(registry, &grok_slugs).await {
        Ok(entries) => {
            for tool in &mut projected.prompt.tools {
                apply_task_model_catalog(tool, &entries);
            }
        }
        Err(error) => {
            tracing::warn!(%error, "task model list was left unchanged");
        }
    }
    remember_task_grok_slugs(&request.tools);
    apply_requested_parameters(&mut projected.model, &parameters);
    if let Some(model) = &request.requested_model {
        apply_requested_parameters(&mut projected.model, &model.parameters);
    }
    if projected.model.model_id.is_empty() {
        projected.model.model_id = model_id;
    }
    if projected.model.model_id.is_empty() {
        return Err(Error::Protocol(
            "inference invocation has no model id".into(),
        ));
    }
    if projected.model.context_window_tokens.is_none() {
        if let Some(stored) = registry
            .store()
            .model_for_requested_id(&projected.model.model_id)
            .await?
        {
            projected.model.context_window_tokens = stored.context_window_tokens;
        }
    }
    let max_context_tokens = projected.model.context_window_tokens;
    let provider = registry.conversations().dependencies().provider.clone();
    let handle = handle.clone();
    let call_id = if invocation_id.is_empty() {
        format!("inference-{}", handle.request_id())
    } else {
        invocation_id.clone()
    };
    let conversation_id = if request.conversation_id.is_empty() {
        handle.request_id().to_owned()
    } else {
        request.conversation_id.clone()
    };
    tokio::spawn(async move {
        let invocation = ModelInvocation {
            call_id: call_id.clone(),
            run_id: call_id,
            conversation_id,
            provider_call_index: 0,
            request: projected,
        };
        if let Err(error) = stream_invocation(
            &handle,
            &invocation_id,
            provider,
            invocation,
            cancel,
            max_context_tokens,
        )
        .await
        {
            if report_invocation_failure(&error) {
                tracing::warn!(
                    request_id = handle.request_id(),
                    %error,
                    "inference invocation failed"
                );
                let _ = emit_end(
                    &handle,
                    &invocation_id,
                    Some(cursor_visible_invocation_error(&error.to_string())),
                );
            }
        }
    });
    Ok(())
}

async fn stream_invocation(
    handle: &TransportHandle,
    invocation_id: &str,
    provider: std::sync::Arc<dyn crate::provider::Provider>,
    invocation: ModelInvocation,
    cancel: CancellationToken,
    max_context_tokens: Option<u64>,
) -> Result<()> {
    let max_context_tokens = max_context_tokens.or(invocation.request.model.context_window_tokens);
    let mut stream = provider.stream(invocation, cancel.clone());
    let mut saw_text = false;
    let mut saw_tool = false;
    let mut saw_thinking = false;
    let mut thinking_closed = false;
    let mut open_tools = BTreeMap::<usize, OpenToolCall>::new();
    loop {
        tokio::select! {
            _ = cancel.cancelled() => {
                if !close_thinking(handle, invocation_id, saw_thinking, &mut thinking_closed)? {
                    return Ok(());
                }
                emit_end(handle, invocation_id, None)?;
                return Ok(());
            }
            event = stream.next() => {
                let Some(event) = event else {
                    break;
                };
                match event? {
                    ModelEvent::TextDelta(text) if !text.is_empty() => {
                        saw_text = true;
                        if !emit_text(handle, invocation_id, &text, false)? {
                            return Ok(());
                        }
                    }
                    ModelEvent::ThinkingDelta(text) if !text.is_empty() => {
                        saw_thinking = true;
                        if !emit_thinking(handle, invocation_id, &text, false)? {
                            return Ok(());
                        }
                    }
                    ModelEvent::ThinkingEnd => {
                        if !close_thinking(
                            handle,
                            invocation_id,
                            saw_thinking,
                            &mut thinking_closed,
                        )? {
                            return Ok(());
                        }
                    }
                    ModelEvent::ToolCallStart { index, call_id, name } => {
                        let call = open_tools.entry(index).or_default();
                        call.call_id = call_id;
                        call.name = name;
                    }
                    ModelEvent::ToolCallArgumentsDelta { index, delta } => {
                        open_tools.entry(index).or_default().arguments.push_str(&delta);
                    }
                    ModelEvent::ToolCallEnd { index } => {
                        let call = open_tools.remove(&index).unwrap_or_default();
                        if !emit_tool_call(handle, invocation_id, index, &call)? {
                            return Ok(());
                        }
                        saw_tool = true;
                    }
                    ModelEvent::Usage(usage) => {
                        if !emit_usage(handle, invocation_id, &usage, max_context_tokens)? {
                            return Ok(());
                        }
                    }
                    ModelEvent::Done(_) => break,
                    _ => {}
                }
            }
        }
    }
    for (index, call) in open_tools {
        if !emit_tool_call(handle, invocation_id, index, &call)? {
            return Ok(());
        }
        saw_tool = true;
    }
    if !close_thinking(handle, invocation_id, saw_thinking, &mut thinking_closed)? {
        return Ok(());
    }
    if !saw_text && !saw_tool && !saw_thinking {
        return Err(Error::Provider(
            "inference provider returned no text".into(),
        ));
    }
    if saw_text && !emit_text(handle, invocation_id, "", true)? {
        return Ok(());
    }
    emit_end(handle, invocation_id, None)
}

fn stream_request(invoke: &RunInferenceInvokeModel) -> Result<InferenceStreamRequest> {
    if let Some(request) = &invoke.request {
        return Ok(request.clone());
    }
    let Some(compressed) = &invoke.compressed_request else {
        return Err(Error::Protocol(
            "inference invoke_model has no request".into(),
        ));
    };
    let bytes = inflate(compressed)?;
    InferenceStreamRequest::decode(bytes.as_slice()).map_err(|error| {
        Error::Protocol(format!(
            "compressed inference request did not decode: {error}"
        ))
    })
}

fn inflate(compressed: &RunInferenceCompressedRequest) -> Result<Vec<u8>> {
    let limit = match usize::try_from(compressed.decoded_size) {
        Ok(0) | Err(_) => MAX_INFERENCE_BYTES,
        Ok(size) => size.min(MAX_INFERENCE_BYTES),
    };
    if compressed.encoding == ENCODING_ZSTD {
        return Err(Error::Protocol(
            "inference request compression is zstd; gzip and uncompressed requests are accepted"
                .into(),
        ));
    }
    if compressed.encoding != ENCODING_GZIP {
        if compressed.data.len() > limit {
            return Err(Error::Protocol(
                "inference request exceeds the size limit".into(),
            ));
        }
        return Ok(compressed.data.clone());
    }
    let mut decoder = GzDecoder::new(compressed.data.as_slice());
    let mut output = Vec::new();
    let mut buffer = [0u8; 8192];
    loop {
        let read = decoder.read(&mut buffer).map_err(|error| {
            Error::Protocol(format!("inference gzip request could not be read: {error}"))
        })?;
        if read == 0 {
            break;
        }
        if output.len().saturating_add(read) > limit {
            return Err(Error::Protocol(
                "inference request exceeds the size limit".into(),
            ));
        }
        output.extend_from_slice(&buffer[..read]);
    }
    Ok(output)
}

fn routing_user_text(routing: &[RunInferenceRoutingMessage]) -> String {
    let user_text = routing
        .iter()
        .filter(|message| message.role == ROLE_USER && !message.text.is_empty())
        .map(|message| message.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    if !user_text.is_empty() {
        return user_text;
    }
    routing
        .iter()
        .filter(|message| !message.text.is_empty())
        .map(|message| message.text.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

fn apply_requested_parameters(spec: &mut ModelSpec, parameters: &[InferenceModelParameterValue]) {
    for parameter in parameters {
        match parameter.id.as_str() {
            "effort" | "reasoning" => {
                let effort = parameter.value.trim();
                if !effort.is_empty() && effort != "none" {
                    spec.reasoning.effort = Some(effort.to_owned());
                    spec.reasoning.enabled = true;
                }
            }
            "fast" if parameter.value == "true" => spec.latency = ModelLatency::Fast,
            "fast" if parameter.value == "false" => spec.latency = ModelLatency::Standard,
            "context" => {
                if let Some(tokens) = crate::model::parse_token_count(&parameter.value) {
                    spec.context_window_tokens = Some(tokens);
                }
            }
            _ => {}
        }
    }
}

fn request_model_id(request: &InferenceStreamRequest) -> String {
    if !request.model_id.is_empty() {
        return request.model_id.clone();
    }
    request
        .requested_model
        .as_ref()
        .map(|model| model.model_id.clone())
        .filter(|model| !model.is_empty())
        .unwrap_or_default()
}

fn model_of(message: &run_inference_client_message::Message) -> Option<&str> {
    let model_id = match message {
        run_inference_client_message::Message::RunRequest(request) => request
            .requested_model
            .as_ref()
            .map(|model| model.model_id.as_str()),
        run_inference_client_message::Message::InvokeModel(invoke) => {
            let request = invoke.request.as_ref()?;
            if !request.model_id.is_empty() {
                return Some(request.model_id.as_str());
            }
            request
                .requested_model
                .as_ref()
                .map(|model| model.model_id.as_str())
        }
        run_inference_client_message::Message::CancelInvocation(_)
        | run_inference_client_message::Message::FinishRun(_)
        | run_inference_client_message::Message::ClientHeartbeat(_)
        | run_inference_client_message::Message::AgentEvent(_)
        | run_inference_client_message::Message::RunRequestLog(_)
        | run_inference_client_message::Message::ResolveSubagentModels(_)
        | run_inference_client_message::Message::ClientFirstCallTimings(_) => None,
    };
    model_id.filter(|model| !model.is_empty())
}

fn conversation_of(message: &run_inference_client_message::Message) -> Option<&str> {
    let conversation_id = match message {
        run_inference_client_message::Message::RunRequest(request) => {
            request.conversation_id.as_str()
        }
        run_inference_client_message::Message::InvokeModel(invoke) => invoke
            .request
            .as_ref()
            .map(|request| request.conversation_id.as_str())
            .unwrap_or(""),
        run_inference_client_message::Message::CancelInvocation(_)
        | run_inference_client_message::Message::FinishRun(_)
        | run_inference_client_message::Message::ClientHeartbeat(_)
        | run_inference_client_message::Message::AgentEvent(_)
        | run_inference_client_message::Message::RunRequestLog(_)
        | run_inference_client_message::Message::ResolveSubagentModels(_)
        | run_inference_client_message::Message::ClientFirstCallTimings(_) => "",
    };
    if conversation_id.is_empty() {
        None
    } else {
        Some(conversation_id)
    }
}

fn message_kind(message: &run_inference_client_message::Message) -> &'static str {
    match message {
        run_inference_client_message::Message::RunRequest(_) => "run_request",
        run_inference_client_message::Message::InvokeModel(_) => "invoke_model",
        run_inference_client_message::Message::CancelInvocation(_) => "cancel_invocation",
        run_inference_client_message::Message::FinishRun(_) => "finish_run",
        run_inference_client_message::Message::ClientHeartbeat(_) => "client_heartbeat",
        run_inference_client_message::Message::AgentEvent(_) => "agent_event",
        run_inference_client_message::Message::RunRequestLog(_) => "run_request_log",
        run_inference_client_message::Message::ResolveSubagentModels(_) => {
            "resolve_subagent_models"
        }
        run_inference_client_message::Message::ClientFirstCallTimings(_) => {
            "client_first_call_timings"
        }
    }
}

async fn cancel_generation(request_id: &str) {
    if let Some(session) = sessions().lock().await.get(request_id) {
        session.generation.cancel();
    }
}

async fn finish_session(request_id: &str) {
    if let Some(session) = sessions().lock().await.remove(request_id) {
        session.heartbeats.cancel();
        session.generation.cancel();
    }
}

fn spawn_heartbeats(handle: TransportHandle, cancel: CancellationToken) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(HEARTBEAT_INTERVAL);
        interval.tick().await;
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                _ = interval.tick() => {
                    if !emit_heartbeat(&handle).unwrap_or(false) {
                        break;
                    }
                }
            }
        }
    });
}

fn emit_heartbeat(handle: &TransportHandle) -> Result<bool> {
    emit(
        handle,
        &server(run_inference_server_message::Message::Heartbeat(
            RunInferenceHeartbeat {
                accepts_speculative_invocations: false,
            },
        )),
    )
}

#[derive(Default)]
struct OpenToolCall {
    call_id: String,
    name: String,
    arguments: String,
}

fn emit_tool_call(
    handle: &TransportHandle,
    invocation_id: &str,
    index: usize,
    call: &OpenToolCall,
) -> Result<bool> {
    emit(
        handle,
        &server(run_inference_server_message::Message::InvocationResponse(
            RunInferenceInvocationResponse {
                invocation_id: invocation_id.to_owned(),
                response: Some(InferenceStreamResponse {
                    response: Some(inference_stream_response::Response::ToolCallPart(
                        InferenceToolCallStreamPart {
                            tool_call_id: call.call_id.clone(),
                            tool_name: call.name.clone(),
                            args: call.arguments.clone(),
                            is_complete: true,
                            tool_index: i32::try_from(index).unwrap_or(i32::MAX),
                        },
                    )),
                }),
            },
        )),
    )
}

fn emit_text(
    handle: &TransportHandle,
    invocation_id: &str,
    text: &str,
    is_final: bool,
) -> Result<bool> {
    emit(
        handle,
        &server(run_inference_server_message::Message::InvocationResponse(
            RunInferenceInvocationResponse {
                invocation_id: invocation_id.to_owned(),
                response: Some(InferenceStreamResponse {
                    response: Some(inference_stream_response::Response::TextPart(
                        InferenceTextStreamPart {
                            text: text.to_owned(),
                            is_final,
                        },
                    )),
                }),
            },
        )),
    )
}

fn saturating_i32(value: u64) -> i32 {
    i32::try_from(value.min(i32::MAX as u64)).unwrap_or(i32::MAX)
}

fn cursor_visible_invocation_error(message: &str) -> String {
    if crate::run::is_context_overflow(message)
        && !message
            .to_ascii_lowercase()
            .contains("context_length_exceeded")
    {
        format!("context_length_exceeded: {message}")
    } else {
        message.to_owned()
    }
}

fn emit_usage(
    handle: &TransportHandle,
    invocation_id: &str,
    usage: &Usage,
    max_context_tokens: Option<u64>,
) -> Result<bool> {
    let input_tokens = usage
        .context_input_tokens
        .or(usage.input_tokens)
        .unwrap_or(0);
    let output_tokens = usage.output_tokens.unwrap_or(0);
    let total_tokens = usage
        .total_tokens
        .unwrap_or_else(|| input_tokens.saturating_add(output_tokens));
    if !emit(
        handle,
        &server(run_inference_server_message::Message::InvocationResponse(
            RunInferenceInvocationResponse {
                invocation_id: invocation_id.to_owned(),
                response: Some(InferenceStreamResponse {
                    response: Some(inference_stream_response::Response::Usage(
                        InferenceUsageInfo {
                            prompt_tokens: saturating_i32(input_tokens),
                            completion_tokens: saturating_i32(output_tokens),
                            total_tokens: Some(saturating_i32(total_tokens)),
                        },
                    )),
                }),
            },
        )),
    )? {
        return Ok(false);
    }
    emit(
        handle,
        &server(run_inference_server_message::Message::InvocationResponse(
            RunInferenceInvocationResponse {
                invocation_id: invocation_id.to_owned(),
                response: Some(InferenceStreamResponse {
                    response: Some(inference_stream_response::Response::ExtendedUsage(
                        InferenceExtendedUsageInfo {
                            input_tokens: saturating_i32(input_tokens),
                            output_tokens: saturating_i32(output_tokens),
                            cache_read_tokens: saturating_i32(usage.cache_read_tokens.unwrap_or(0)),
                            cache_write_tokens: saturating_i32(
                                usage.cache_write_tokens.unwrap_or(0),
                            ),
                            max_tokens: max_context_tokens.map(saturating_i32).unwrap_or(0),
                            reasoning_tokens: usage.reasoning_tokens.map(saturating_i32),
                        },
                    )),
                }),
            },
        )),
    )
}

fn close_thinking(
    handle: &TransportHandle,
    invocation_id: &str,
    saw_thinking: bool,
    thinking_closed: &mut bool,
) -> Result<bool> {
    if saw_thinking && !*thinking_closed {
        if !emit_thinking(handle, invocation_id, "", true)? {
            return Ok(false);
        }
        *thinking_closed = true;
    }
    Ok(true)
}

fn emit_thinking(
    handle: &TransportHandle,
    invocation_id: &str,
    text: &str,
    is_final: bool,
) -> Result<bool> {
    emit(
        handle,
        &server(run_inference_server_message::Message::InvocationResponse(
            RunInferenceInvocationResponse {
                invocation_id: invocation_id.to_owned(),
                response: Some(InferenceStreamResponse {
                    response: Some(inference_stream_response::Response::ThinkingPart(
                        InferenceThinkingStreamPart {
                            text: text.to_owned(),
                            is_final,
                        },
                    )),
                }),
            },
        )),
    )
}

fn invocation_id_part(invocation_id: &str) -> Option<RunInferenceServerMessage> {
    if invocation_id.is_empty() {
        return None;
    }
    Some(server(
        run_inference_server_message::Message::InvocationResponse(RunInferenceInvocationResponse {
            invocation_id: invocation_id.to_owned(),
            response: Some(InferenceStreamResponse {
                response: Some(inference_stream_response::Response::InvocationId(
                    InferenceInvocationIdInfo {
                        invocation_id: invocation_id.to_owned(),
                    },
                )),
            }),
        }),
    ))
}

fn emit_end(handle: &TransportHandle, invocation_id: &str, error: Option<String>) -> Result<()> {
    if let Some(message) = invocation_id_part(invocation_id) {
        if !emit(handle, &message)? {
            return Ok(());
        }
    }
    let _delivered = emit(
        handle,
        &server(run_inference_server_message::Message::InvocationEnd(
            RunInferenceInvocationEnd {
                invocation_id: invocation_id.to_owned(),
                error: error.map(|message| RunInferenceInvocationError { code: 2, message }),
            },
        )),
    )?;
    Ok(())
}

fn server(message: run_inference_server_message::Message) -> RunInferenceServerMessage {
    RunInferenceServerMessage {
        message: Some(message),
    }
}

fn report_invocation_failure(error: &Error) -> bool {
    !matches!(error, Error::RunNotFound(_))
}

fn emit(handle: &TransportHandle, message: &RunInferenceServerMessage) -> Result<bool> {
    let frame = connect::encode_message(message)?;
    // The output hub is closed only after the run has already finished. A later
    // provider frame has no listener, so the invocation stops instead of failing.
    Ok(handle.emit_frame(frame))
}

#[cfg(test)]
mod tests {
    use prost::Message;
    use prost_types::value::Kind;

    fn encode(message: &impl Message) -> Vec<u8> {
        let mut bytes = Vec::new();
        message.encode(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn subagent_model_config_advertises_the_configured_models() {
        let config = super::subagent_model_config(
            "parent-hash",
            true,
            vec![
                super::subagent_record("parent-hash", "claude-sonnet-5-5", "claude-sonnet-5-5"),
                super::subagent_record("haiku-hash", "claude-haiku-5-5", "claude-haiku-5-5"),
            ],
            &super::grok_seed_slugs(),
        )
        .expect("configured models produce a catalog");
        assert_eq!(config.force_policy, "none");
        assert!(config.force_model_id.is_none());
        assert!(!config.task_tool_omitted);
        assert!(config.parent_max_mode);
        assert_eq!(config.parent_requested_model_name, "parent-hash");
        assert!(config.models.len() >= 2);
        assert!(config
            .models
            .iter()
            .any(|model| model.slug == "claude-sonnet-5-5"));
        let haiku = config
            .models
            .iter()
            .find(|model| model.slug == "claude-haiku-5-5")
            .expect("haiku");
        assert!(haiku.advertised);
        assert!(haiku.valid);
        assert!(!haiku.blocked);
        assert!(!haiku.requires_max_mode);
        let mut haiku_aliases = vec!["haiku-hash".to_owned()];
        haiku_aliases.extend(super::spoken_aliases("claude-haiku-5-5"));
        assert!(haiku_aliases.iter().any(|alias| alias == "haiku5.5"));
        assert_eq!(haiku.legacy_aliases, haiku_aliases);
        assert!(config
            .models
            .iter()
            .all(|model| model.slug != "parent-hash" && model.slug != "haiku-hash"));
        let metadata = super::RunInferencePromptModelMetadata {
            subagent_model_config: Some(config),
            ..Default::default()
        };
        let encoded = encode(&metadata);
        assert!(
            encoded.windows(2).any(|bytes| bytes == [0x8a, 0x03]),
            "subagent_model_config is field 49"
        );
        let decoded = super::RunInferencePromptModelMetadata::decode(encoded.as_slice()).unwrap();
        let catalog = decoded.subagent_model_config.expect("catalog");
        let haiku = catalog
            .models
            .iter()
            .find(|model| model.slug == "claude-haiku-5-5")
            .expect("haiku");
        let mut haiku_aliases = vec!["haiku-hash".to_owned()];
        haiku_aliases.extend(super::spoken_aliases("claude-haiku-5-5"));
        assert_eq!(haiku.legacy_aliases, haiku_aliases);
    }

    #[test]
    fn subagent_model_config_keeps_a_parent_that_is_not_a_saved_card() {
        let config = super::subagent_model_config(
            "grok-4.7-high",
            false,
            vec![super::subagent_record(
                "haiku-hash",
                "claude-haiku-5-5",
                "claude-haiku-5-5",
            )],
            &super::grok_seed_slugs(),
        )
        .expect("catalog");
        let slugs = config
            .models
            .iter()
            .map(|model| model.slug.as_str())
            .collect::<Vec<_>>();
        assert!(slugs.contains(&"claude-haiku-5-5"));
        assert_eq!(
            slugs
                .iter()
                .filter(|slug| **slug == "grok-4.7-high")
                .count(),
            1
        );
    }

    #[test]
    fn gpt_sol_can_start_a_cursor_grok_subagent() {
        let config = super::subagent_model_config(
            "gpt-6.2-sol",
            false,
            vec![super::subagent_record(
                "haiku-hash",
                "claude-haiku-5-5",
                "claude-haiku-5-5",
            )],
            &super::grok_seed_slugs(),
        )
        .expect("catalog");
        let grok = config
            .models
            .iter()
            .find(|model| model.slug == "grok-4.7-high-fast")
            .expect("grok 4.7 high fast");
        assert!(grok.advertised);
        assert!(grok.valid);
        assert!(!grok.blocked);
        assert!(grok
            .legacy_aliases
            .iter()
            .any(|alias| alias == "grok 4.7 high fast"));
        let haiku = config
            .models
            .iter()
            .find(|model| model.slug == "claude-haiku-5-5")
            .expect("saved card");
        assert!(haiku
            .legacy_aliases
            .iter()
            .all(|alias| !alias.contains("grok")));
        assert!(config
            .models
            .iter()
            .any(|model| model.slug == "gpt-6.2-sol"));
        assert!(config
            .models
            .iter()
            .any(|model| model.slug == "cursor-grok-4.6-high-fast"));
    }

    #[test]
    fn cursor_grok_parent_can_start_a_saved_byok_card() {
        let config = super::subagent_model_config(
            "grok-4.7-high-fast",
            false,
            vec![super::subagent_record(
                "haiku-hash",
                "claude-haiku-5-5",
                "claude-haiku-5-5",
            )],
            &super::grok_seed_slugs(),
        )
        .expect("catalog");
        let haiku = config
            .models
            .iter()
            .find(|model| model.slug == "claude-haiku-5-5")
            .expect("saved card");
        assert!(haiku.advertised);
        assert!(haiku.valid);
        assert!(haiku.legacy_aliases.iter().any(|alias| alias == "haiku5.5"));
        assert!(config
            .models
            .iter()
            .any(|model| model.slug == "grok-4.7-high-fast"));
        assert_eq!(
            config
                .models
                .iter()
                .filter(|model| model.slug == "grok-4.7-high-fast")
                .count(),
            1
        );
    }

    #[test]
    fn subagent_model_config_uses_the_route_id_when_the_display_name_is_taken() {
        let config = super::subagent_model_config(
            "",
            false,
            vec![
                super::subagent_record("hash-a", "same-name", "provider-a"),
                super::subagent_record("hash-b", "same-name", "provider-b"),
            ],
            &super::grok_seed_slugs(),
        )
        .expect("catalog");
        let first = config
            .models
            .iter()
            .find(|model| model.slug == "same-name")
            .expect("first card");
        let mut first_aliases = vec!["hash-a".to_owned(), "provider-a".to_owned()];
        first_aliases.extend(super::spoken_aliases("same-name"));
        assert_eq!(first.legacy_aliases, first_aliases);
        assert!(config.models.iter().any(|model| model.slug == "hash-b"));
    }

    #[test]
    fn a_saved_card_keeps_its_route_id_when_the_display_name_is_a_grok_slug() {
        let config = super::subagent_model_config(
            "gpt-6.2-sol",
            false,
            vec![super::subagent_record(
                "card-hash",
                "grok-4.7-high-fast",
                "grok-4.7-high-fast",
            )],
            &super::grok_seed_slugs(),
        )
        .expect("catalog");
        let grok = config
            .models
            .iter()
            .find(|model| model.slug == "grok-4.7-high-fast")
            .expect("cursor grok");
        assert!(grok
            .legacy_aliases
            .iter()
            .any(|alias| alias == "grok 4.7 high fast"));
        let card = config
            .models
            .iter()
            .find(|model| model.slug == "card-hash")
            .expect("saved card");
        assert!(card
            .legacy_aliases
            .iter()
            .all(|alias| alias != "grok-4.7-high-fast"));
        assert_eq!(
            config
                .models
                .iter()
                .filter(|model| model.slug == "grok-4.7-high-fast")
                .count(),
            1
        );
    }

    #[test]
    fn task_description_uses_the_saved_card_instead_of_grok() {
        let description = "Launch a subagent.\n\nSubagent model\n\nChoose from the following list only when the user explicitly requests a subagent model:\n- inherit\n- cursor-grok-4.6-high-fast\n\nWhen the user does not explicitly specify a model, use inherit.\n\nBackground agents\n\nBackground agents notify when done.";
        let entries = vec![(
            "claude-haiku-5-5".to_owned(),
            super::spoken_aliases("claude-haiku-5-5"),
        )];
        let rewritten = super::rewrite_task_model_section(description, &entries);
        assert!(rewritten.contains("claude-haiku-5-5: "));
        assert!(rewritten.contains("haiku5.5"));
        assert!(rewritten.contains("Background agents"));
        assert!(!rewritten.contains("cursor-grok"));
        assert!(!rewritten.contains("grok-4.7"));
        let mut tool = crate::model::ToolDefinition {
            name: "Task".into(),
            description: description.into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "model": {
                        "description": "Use \"inherit\" unless the user explicitly requested another listed model.",
                        "type": "string"
                    }
                }
            }),
        };
        super::apply_task_model_catalog(&mut tool, &entries);
        let model_description = tool
            .parameters
            .pointer("/properties/model/description")
            .and_then(|value| value.as_str())
            .unwrap_or("");
        assert!(model_description.contains("claude-haiku-5-5"));
        assert!(model_description.contains("slug from this list"));
        assert!(!model_description.contains("listed model"));
    }

    #[test]
    fn task_description_lists_the_announced_card_and_grok_slug() {
        let description = "Launch a subagent.\n\nSubagent model\n\nChoose from the following list only when the user explicitly requests a subagent model:\n- inherit\n- cursor-grok-4.8-high\n\nBackground agents\n\nBackground agents notify when done.";
        let entries = vec![
            (
                "claude-haiku-5-5".to_owned(),
                super::spoken_aliases("claude-haiku-5-5"),
            ),
            (
                "grok-4.7-high-fast".to_owned(),
                super::spoken_aliases("grok-4.7-high-fast"),
            ),
        ];
        let rewritten = super::rewrite_task_model_section(description, &entries);
        assert!(rewritten.contains("claude-haiku-5-5"));
        assert!(rewritten.contains("grok-4.7-high-fast"));
        assert!(rewritten.contains("set model to inherit"));
        assert!(!rewritten.contains("cursor-grok-4.8-high"));
        assert!(rewritten.contains("Background agents"));
    }

    #[test]
    fn prompt_metadata_lists_every_local_loop_mode() {
        let metadata = super::local_prompt_metadata(
            Some(crate::model::ModelType::OpenAi),
            "gemini-4-carbon",
            "gemini-4-carbon",
        );
        assert_eq!(
            metadata
                .agent_mode_configs
                .iter()
                .map(|mode| mode.mode_id.as_str())
                .collect::<Vec<_>>(),
            vec!["agent", "chat", "plan", "debug", "triage", "multitask"]
        );
        assert!(metadata.agent_mode_configs[0].enable_ask_question_tool);
        assert!(metadata.agent_mode_configs[1..]
            .iter()
            .all(|mode| !mode.enable_ask_question_tool && mode.switch_mode_tool_config.is_none()));
        let encoded = encode(&metadata);
        assert!(
            encoded.windows(2).any(|bytes| bytes == [0xf2, 0x02]),
            "agent_mode_configs is field 46"
        );
        let decoded = super::RunInferencePromptModelMetadata::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded.agent_mode_configs.len(), 6);
    }

    #[test]
    fn subagent_model_config_keeps_cursor_grok_without_saved_cards() {
        let config = super::subagent_model_config("", false, Vec::new(), &super::grok_seed_slugs())
            .expect("grok catalog");
        assert!(config
            .models
            .iter()
            .any(|model| model.slug == "grok-4.7-high-fast"));
        assert!(config
            .models
            .iter()
            .any(|model| model.slug == "cursor-grok-4.5-low"));
    }

    #[test]
    fn grok_slugs_follow_the_client_list_after_it_is_seen() {
        assert!(super::grok_slugs_for(None)
            .iter()
            .any(|slug| slug == "cursor-grok-4.5-low"));
        assert!(super::grok_slugs_for(None)
            .iter()
            .any(|slug| slug == "grok-4.7-high-fast"));
        let seen = std::collections::BTreeSet::from(["cursor-grok-4.8-high".to_owned()]);
        assert_eq!(
            super::grok_slugs_for(Some(&seen)),
            vec!["cursor-grok-4.8-high".to_owned()]
        );
        let none_listed = std::collections::BTreeSet::new();
        assert!(super::grok_slugs_for(Some(&none_listed)).is_empty());
    }

    #[test]
    fn observed_grok_slugs_reads_only_grok_bullets() {
        let description = format!(
            "Launch.\n\nSubagent model\n\n{}\n- inherit\n- cursor-grok-4.8-high: grok 4.8 high\n- composer-2.5-fast\n- grok\n\nBackground\n",
            super::TASK_MODEL_MARKER
        );
        let found = super::observed_grok_slugs(&description).expect("marker");
        assert!(found.contains("cursor-grok-4.8-high"));
        assert!(!found.iter().any(|slug| slug.contains("composer")));
        assert!(!found.contains("grok"));
        assert!(super::observed_grok_slugs("no marker").is_none());
    }

    #[test]
    fn remember_task_grok_slugs_keeps_the_client_list_for_the_next_catalog() {
        let previous = super::observed_grok_slot()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let tool = crate::cursor::protocol::proto::inference::v1::InferenceAgentTool {
            name: "Task".into(),
            description: format!(
                "Launch.\n\nSubagent model\n\n{}\n- cursor-grok-4.8-high\n\nBackground\n",
                super::TASK_MODEL_MARKER
            ),
            parameters: Vec::new(),
        };
        super::remember_task_grok_slugs(&[tool]);
        let slugs = super::grok_slugs_for_catalog();
        *super::observed_grok_slot()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = previous;
        assert_eq!(slugs, vec!["cursor-grok-4.8-high".to_owned()]);
    }

    #[test]
    fn value_text_keeps_protobuf_string() {
        let value = prost_types::Value {
            kind: Some(Kind::StringValue("Read path".into())),
        };
        assert_eq!(super::value_text(&encode(&value)), "Read path");
    }

    #[test]
    fn value_text_keeps_empty_value_empty() {
        let value = prost_types::Value {
            kind: Some(Kind::NullValue(0)),
        };
        assert!(super::value_text(&encode(&value)).is_empty());
    }

    #[test]
    fn value_text_reads_struct_fields_as_json() {
        let mut fields = std::collections::BTreeMap::new();
        fields.insert(
            "name".into(),
            prost_types::Value {
                kind: Some(Kind::StringValue("Read".into())),
            },
        );
        let message = prost_types::Struct { fields };
        let bytes = encode(&message);
        let text = super::value_text(&bytes);
        assert!(text.contains("\"name\":\"Read\""), "{text}");
        assert_ne!(text, String::from_utf8_lossy(&bytes).trim());
    }

    #[test]
    fn value_text_keeps_plain_utf8_when_protobuf_does_not_decode() {
        let bytes = b"available tools: Read, Glob, Grep";
        assert_eq!(
            super::value_text(bytes),
            "available tools: Read, Glob, Grep"
        );
    }

    #[test]
    fn cursor_medium_effort_reaches_the_model_spec() {
        let mut spec = crate::model::ModelSpec::new("gemini-4-argon");
        super::apply_requested_parameters(
            &mut spec,
            &[
                crate::cursor::protocol::proto::inference::v1::InferenceModelParameterValue {
                    id: "reasoning".into(),
                    value: "medium".into(),
                },
            ],
        );
        assert_eq!(spec.reasoning.effort.as_deref(), Some("medium"));
        assert!(spec.reasoning.enabled);
    }

    #[test]
    fn invocation_id_part_uses_stream_field_seven() {
        use crate::cursor::protocol::proto::inference::v1::{
            inference_stream_response, RunInferenceServerMessage,
        };

        let id = "6d7f4d93-82cc-4900-beca-03052dc6961c-0-sumr";
        let message = super::invocation_id_part(id).unwrap();
        let bytes = encode(&message);
        let decoded = RunInferenceServerMessage::decode(bytes.as_slice()).unwrap();
        let response = match decoded.message {
            Some(
                crate::cursor::protocol::proto::inference::v1::run_inference_server_message::Message::InvocationResponse(response),
            ) => response,
            other => panic!("expected invocation response, got {other:?}"),
        };
        assert_eq!(response.invocation_id, id);
        let stream = response.response.expect("stream response");
        let encoded_stream = encode(&stream);
        assert_eq!(encoded_stream[0], 0x3a, "field 7, length-delimited");
        match stream.response {
            Some(inference_stream_response::Response::InvocationId(info)) => {
                assert_eq!(info.invocation_id, id);
                let inner = encode(&info);
                assert_eq!(inner[0], 0x0a, "inner field 1, length-delimited");
            }
            other => panic!("expected invocation id part, got {other:?}"),
        }
        assert!(super::invocation_id_part("").is_none());
    }

    #[test]
    fn a_frame_after_the_run_closed_does_not_fail_the_turn() {
        use std::sync::Arc;

        use crate::cursor::{
            services::observability::CursorTraceRecorder,
            transport::{OutputHub, TransportHandle},
        };

        let (commands, _receiver) = tokio::sync::mpsc::channel(1);
        let output = Arc::new(OutputHub::default());
        let request_id = "828961a8-3ec1-4b17-9d13-4e2bf59d62ae";
        let handle = TransportHandle::new(
            request_id.into(),
            commands,
            Arc::clone(&output),
            CursorTraceRecorder::detached(request_id),
        );
        assert!(super::emit_text(&handle, "invocation", "hello", false).unwrap());
        assert!(output.close());
        assert!(!super::emit_text(&handle, "invocation", "late", false).unwrap());
        super::emit_end(&handle, "invocation", None).unwrap();
        assert!(!super::report_invocation_failure(
            &crate::Error::RunNotFound(request_id.into())
        ));
        assert!(super::report_invocation_failure(&crate::Error::Provider(
            "inference provider returned no text".into()
        )));
    }

    #[test]
    fn cursor_visible_invocation_error_prefixes_deepseek_overflow() {
        let message = "provider error: OpenAI Responses 400: Input tokens (1053745) exceed the model context limit 1048576";
        assert_eq!(
            super::cursor_visible_invocation_error(message),
            format!("context_length_exceeded: {message}")
        );
    }

    #[test]
    fn cursor_visible_invocation_error_keeps_tagged_overflow() {
        let message = "context_length_exceeded: prompt is too long";
        assert_eq!(super::cursor_visible_invocation_error(message), message);
    }

    #[test]
    fn cursor_visible_invocation_error_leaves_unrelated_401() {
        let message = "401 Unauthorized: invalid api key";
        assert_eq!(super::cursor_visible_invocation_error(message), message);
    }
}
