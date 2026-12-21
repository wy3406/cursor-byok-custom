//! Implements the OpenAI Responses provider adapter.
use async_stream::try_stream;
use base64::{engine::general_purpose::STANDARD, Engine};
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use serde_json::{json, Map, Value};

use crate::{
    config::ProviderConfig,
    model::{
        ContentPart, ModelInvocation, ModelLatency, ProjectedContent, ProjectedMessage, Role, Usage,
    },
    Error, Result,
};

use super::{
    apply_body_allowlist, apply_openai_prompt_cache_key,
    attempt::{send_once, Attempt},
    map_sse_error, merge_extra_params, provider_event_error,
    recorder::recorded_headers,
    CallRecorder, FinishReason, ModelEvent, Provider, ProviderStream,
};

#[derive(Default)]
struct ResponseToolState {
    call_id: Option<String>,
    name: Option<String>,
    arguments: String,
    emitted_arguments: usize,
    started: bool,
    ended: bool,
    argument_delta_events: u32,
}

enum ResponseToolArguments<'a> {
    None,
    Delta(&'a str),
    Snapshot(&'a str),
}

pub struct OpenAiResponsesProvider {
    client: reqwest::Client,
    config: ProviderConfig,
    recorder: Option<CallRecorder>,
}

impl OpenAiResponsesProvider {
    pub fn new(client: reqwest::Client, config: ProviderConfig) -> Self {
        Self {
            client,
            config,
            recorder: None,
        }
    }

    pub fn with_recorder(mut self, recorder: Option<CallRecorder>) -> Self {
        self.recorder = recorder;
        self
    }
}

impl Provider for OpenAiResponsesProvider {
    fn stream(
        &self,
        invocation: ModelInvocation,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> ProviderStream {
        let client = self.client.clone();
        let config = self.config.clone();
        let recorder = self.recorder.clone();
        Box::pin(try_stream! {
            let ModelInvocation { call_id, request, .. } = invocation;
            let input = responses_input(&request.history)?;
            let mut body = json!({
                "model": request.model.model_id, "input": input, "stream": true,
                "instructions": request.prompt.instructions
            });
            if !request.prompt.tools.is_empty() {
                body["tools"] = json!(request.prompt.tools.iter().map(|tool| json!({
                    "type":"function", "name":tool.name, "description":tool.description,
                    "parameters":tool.parameters, "strict":false
                })).collect::<Vec<_>>());
            }
            apply_model(&mut body, &request.model, config.max_output_tokens)?;
            merge_extra_params(&mut body, &request.model.extra_params)?;
            apply_openai_prompt_cache_key(&mut body, &request.model.model_id)?;
            apply_body_allowlist(&mut body, config.allowed_body_fields.as_ref())?;
            let request_headers = recorded_headers(&config, &[("content-type", "application/json")]);
            if let Some(recorder) = &recorder {
                recorder.request(request_headers.clone(), &body).await?;
            }
            let attempt = send_once(
                "OpenAI Responses",
                || client.post(&config.request_url)
                    .bearer_auth(&config.api_key).headers(config.custom_headers.clone()).json(&body),
                &cancellation,
                recorder.as_ref(),
            ).await?;
            let Attempt::Response(response) = attempt else { return };
            yield ModelEvent::Start { model_call_id: call_id };
            let chunk_recorder = recorder.clone();
            let chunks = response.bytes_stream()
                .map(|chunk| chunk.map_err(Error::from))
                .then(move |chunk| {
                    let recorder = chunk_recorder.clone();
                    async move {
                        let chunk = chunk?;
                        if let Some(recorder) = recorder { recorder.response_chunk(&chunk).await?; }
                        Ok::<_, Error>(chunk)
                    }
                });
            let source = chunks.eventsource();
            futures_util::pin_mut!(source);
            let mut text_open = false;
            let mut text = String::new();
            let mut reasoning = String::new();
            let mut saw_usage = false;
            let mut thinking_open = false;
            let mut reasoning_delta_indexes = std::collections::BTreeSet::<usize>::new();
            let mut unindexed_reasoning_delta = false;
            let mut tools = std::collections::BTreeMap::<usize, ResponseToolState>::new();
            let mut reasoning_items = Vec::new();
            let mut saw_tool = false;
            let mut saw_completed_item = false;
            let mut terminal = false;
            let mut reply_split = ReplySplit::default();
            loop {
                let event = tokio::select! {
                    _ = cancellation.cancelled() => { return; }
                    event = source.next() => event,
                };
                let Some(event) = event else { break };
                let event = event.map_err(|error| map_sse_error("OpenAI Responses", error))?;
                if event.data == "[DONE]" { break; }
                let value: Value = serde_json::from_str(&event.data)?;
                if let Some(error) = provider_event_error("OpenAI Responses", &value) {
                    Err(error)?;
                }
                let kind = value.get("type").and_then(Value::as_str).unwrap_or(&event.event);
                match kind {
                    "response.output_text.delta" => {
                        if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                            for event in reply_events(reply_split.push(delta), &mut text_open, &mut text, &mut thinking_open) {
                                yield event;
                            }
                        }
                    }
                    "response.output_text.done" => {
                        if let Some(final_text) = value.get("text").and_then(Value::as_str) {
                            for event in accept_output_text(&mut reply_split, &mut text_open, &mut text, &mut thinking_open, final_text) {
                                yield event;
                            }
                        }
                        for event in reply_events(reply_split.finish(), &mut text_open, &mut text, &mut thinking_open) {
                            yield event;
                        }
                        if text_open { text_open = false; yield ModelEvent::TextEnd; }
                    }
                    "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                        if !thinking_open { thinking_open = true; yield ModelEvent::ThinkingStart; }
                        if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                            note_reasoning_delta(
                                &value,
                                &mut reasoning_delta_indexes,
                                &mut unindexed_reasoning_delta,
                            );
                            reasoning.push_str(delta);
                            yield ModelEvent::ThinkingDelta(delta.into());
                        }
                    }
                    "response.reasoning_summary_text.done" | "response.reasoning_text.done"
                        if thinking_open => { thinking_open = false; yield ModelEvent::ThinkingEnd; }
                    "response.output_item.added" => {
                        let item = value.get("item").unwrap_or(&Value::Null);
                        if item.get("type").and_then(Value::as_str) == Some("function_call") {
                            for event in reply_events(reply_split.close_for_tool(), &mut text_open, &mut text, &mut thinking_open) {
                                yield event;
                            }
                            if thinking_open { thinking_open = false; yield ModelEvent::ThinkingEnd; }
                            let index = required_u64(&value, "output_index")? as usize;
                            saw_tool = true;
                            note_tool_argument_shape(kind, Some(index as u64), item);
                            for event in update_response_tool(index, item, ResponseToolArguments::None, &mut tools)? { yield event; }
                        } else if argument_bearing(item) {
                            let index = value.get("output_index").and_then(Value::as_u64);
                            note_tool_argument_shape(kind, index, item);
                        }
                    }
                    "response.output_item.done" => {
                        let item = value.get("item").unwrap_or(&Value::Null);
                        match item.get("type").and_then(Value::as_str) {
                            Some("reasoning") => {
                                let streamed = take_reasoning_item_streamed(
                                    &value,
                                    &mut reasoning_delta_indexes,
                                    &mut unindexed_reasoning_delta,
                                );
                                if !thinking_open && !streamed {
                                    let text = reasoning_visible_text(item);
                                    if !text.is_empty() {
                                        yield ModelEvent::ThinkingStart;
                                        yield ModelEvent::ThinkingDelta(text);
                                        yield ModelEvent::ThinkingEnd;
                                    }
                                } else if thinking_open {
                                    thinking_open = false;
                                    yield ModelEvent::ThinkingEnd;
                                }
                                reasoning_items.push(item.clone());
                            }
                            Some("message") => {
                                saw_completed_item = true;
                                let thought = reasoning_visible_text(item);
                                if !thinking_open && !thought.is_empty() {
                                    thinking_open = true;
                                    yield ModelEvent::ThinkingStart;
                                    yield ModelEvent::ThinkingDelta(thought);
                                }
                                if let Some(final_text) = response_item_text(item) {
                                    for event in accept_output_text(&mut reply_split, &mut text_open, &mut text, &mut thinking_open, &final_text) {
                                        yield event;
                                    }
                                    for event in reply_events(reply_split.finish(), &mut text_open, &mut text, &mut thinking_open) {
                                        yield event;
                                    }
                                }
                                if text_open { text_open = false; yield ModelEvent::TextEnd; }
                            }
                            Some("function_call") => {
                                saw_completed_item = true;
                                for event in reply_events(reply_split.close_for_tool(), &mut text_open, &mut text, &mut thinking_open) {
                                    yield event;
                                }
                                if thinking_open { thinking_open = false; yield ModelEvent::ThinkingEnd; }
                                let index = required_u64(&value, "output_index")? as usize;
                                saw_tool = true;
                                note_tool_argument_shape(kind, Some(index as u64), item);
                                for event in update_response_tool(index, item, ResponseToolArguments::None, &mut tools)? { yield event; }
                            }
                            _ if argument_bearing(item) => {
                                let index = value.get("output_index").and_then(Value::as_u64);
                                note_tool_argument_shape(kind, index, item);
                            }
                            _ => {}
                        }
                    }
                    "response.function_call_arguments.delta" => {
                        let index = required_u64(&value, "output_index")? as usize;
                        if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                            saw_tool = true;
                            if argument_shape_is_boundary(delta) {
                                note_tool_argument_shape(kind, Some(index as u64), &value);
                            }
                            for event in update_response_tool(index, &Value::Null, ResponseToolArguments::Delta(delta), &mut tools)? { yield event; }
                            if let Some(tool) = tools.get_mut(&index) {
                                tool.argument_delta_events = tool.argument_delta_events.saturating_add(1);
                            }
                        }
                    }
                    "response.function_call_arguments.done" => {
                        let index = required_u64(&value, "output_index")? as usize;
                        saw_tool = true;
                        note_tool_argument_shape(kind, Some(index as u64), &value);
                        let owned = json_text(value.get("arguments"));
                        let arguments = owned.as_deref().map_or(
                                    ResponseToolArguments::None,
                                    ResponseToolArguments::Snapshot,
                                );
                        for event in update_response_tool(index, &Value::Null, arguments, &mut tools)? { yield event; }
                    }
                    "response.completed" | "response.incomplete" => {
                        let response = value.get("response").unwrap_or(&Value::Null);
                        for event in unseen_reasoning_events(response, &mut reasoning_items, &mut thinking_open) { yield event; }
                        if thinking_open { thinking_open = false; yield ModelEvent::ThinkingEnd; }
                        if text_open { text_open = false; yield ModelEvent::TextEnd; }
                        let tool_events = finish_response_tools(&mut tools, response)?;
                        if tool_events.iter().any(|event| matches!(event, ModelEvent::ToolCallEnd { .. })) {
                            saw_tool = true;
                        }
                        for event in tool_events { yield event; }
                        let reported = response
                            .get("usage")
                            .filter(|usage| !usage.is_null())
                            .map(responses_usage);
                        let usage = match reported {
                            Some(usage) if usage_has_token_counts(&usage) => usage,
                            _ => estimated_responses_usage(&request, &text, &reasoning, &reasoning_items, &tools),
                        };
                        if usage_has_token_counts(&usage) || reported.is_some() {
                            saw_usage = true;
                            yield ModelEvent::Usage(usage);
                        }
                        terminal = true;
                        if !reasoning_items.is_empty() {
                            yield ModelEvent::ProviderReplayState(
                                crate::model::ProviderReplayState {
                                    provider_kind: "openai_responses".into(),
                                    value: json!({"items": std::mem::take(&mut reasoning_items)}),
                                },
                            );
                        }
                        yield ModelEvent::Done(if saw_tool {
                            FinishReason::ToolUse
                        } else if kind == "response.incomplete" {
                            FinishReason::Length
                        } else {
                            FinishReason::Stop
                        });
                    }
                    _ => note_unknown_tool_shape(kind, &value),
                }
            }
            if !terminal && saw_completed_item {
                if thinking_open { yield ModelEvent::ThinkingEnd; }
                if text_open { yield ModelEvent::TextEnd; }
                if tools.values().any(|tool| !tool.ended && !tool_call_is_settled(tool)) {
                    Err(Error::Provider("OpenAI Responses stream ended with an incomplete tool call".into()))?;
                }
                let tool_events = finish_response_tools(&mut tools, &Value::Null)?;
                if tool_events.iter().any(|event| matches!(event, ModelEvent::ToolCallEnd { .. })) {
                    saw_tool = true;
                }
                for event in tool_events { yield event; }
                terminal = true;
                if !saw_usage {
                    let usage = estimated_responses_usage(&request, &text, &reasoning, &reasoning_items, &tools);
                    if usage_has_token_counts(&usage) {
                        yield ModelEvent::Usage(usage);
                    }
                }
                if !reasoning_items.is_empty() {
                    yield ModelEvent::ProviderReplayState(crate::model::ProviderReplayState {
                        provider_kind: "openai_responses".into(),
                        value: json!({"items": std::mem::take(&mut reasoning_items)}),
                    });
                }
                yield ModelEvent::Done(if saw_tool { FinishReason::ToolUse } else { FinishReason::Stop });
            }
            if !terminal {
                Err(Error::Provider("OpenAI Responses stream ended without response.completed or response.incomplete".into()))?;
            }
        })
    }
}

#[derive(Default)]
struct ReplySplit {
    raw: String,
    held: String,
    phase: ReplyPhase,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum ReplyPhase {
    #[default]
    Probe,
    Thinking,
    Answer,
}

enum ReplyPiece {
    Thinking(String),
    Answer(String),
}

impl ReplySplit {
    fn push(&mut self, delta: &str) -> Vec<ReplyPiece> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.raw.push_str(delta);
        match self.phase {
            ReplyPhase::Answer => vec![ReplyPiece::Answer(delta.to_owned())],
            ReplyPhase::Probe => {
                self.held.push_str(delta);
                self.decide_probe(false)
            }
            ReplyPhase::Thinking => {
                self.held.push_str(delta);
                self.drain_thinking(false)
            }
        }
    }

    fn finish(&mut self) -> Vec<ReplyPiece> {
        match self.phase {
            ReplyPhase::Probe => self.decide_probe(true),
            ReplyPhase::Thinking => self.drain_thinking(true),
            ReplyPhase::Answer => Vec::new(),
        }
    }

    fn close_for_tool(&mut self) -> Vec<ReplyPiece> {
        let pieces = self.finish();
        self.phase = ReplyPhase::Answer;
        self.held.clear();
        pieces
    }

    fn decide_probe(&mut self, force: bool) -> Vec<ReplyPiece> {
        let first_line_done = self.held.contains('\n');
        if !force
            && !first_line_done
            && could_be_thinking_heading(&self.held)
            && self.held.len() < 80
        {
            return Vec::new();
        }
        if is_thinking_heading(&self.held) {
            self.phase = ReplyPhase::Thinking;
            return self.drain_thinking(force);
        }
        self.phase = ReplyPhase::Answer;
        let held = std::mem::take(&mut self.held);
        if held.is_empty() {
            Vec::new()
        } else {
            vec![ReplyPiece::Answer(held)]
        }
    }

    fn drain_thinking(&mut self, force: bool) -> Vec<ReplyPiece> {
        if let Some(at) = answer_boundary(&self.held, force) {
            let thinking = self.held[..at].to_owned();
            let answer = self.held[at..].to_owned();
            self.held.clear();
            self.phase = ReplyPhase::Answer;
            let mut pieces = Vec::new();
            if !thinking.is_empty() {
                pieces.push(ReplyPiece::Thinking(thinking));
            }
            if !answer.is_empty() {
                pieces.push(ReplyPiece::Answer(answer));
            }
            return pieces;
        }
        let hold = thinking_holdback(&self.held, force);
        let emit_len = self.held.len().saturating_sub(hold);
        if emit_len == 0 {
            return Vec::new();
        }
        let emit = self.held[..emit_len].to_owned();
        self.held.replace_range(..emit_len, "");
        vec![ReplyPiece::Thinking(emit)]
    }
}

fn accept_output_text(
    split: &mut ReplySplit,
    text_open: &mut bool,
    text: &mut String,
    thinking_open: &mut bool,
    final_text: &str,
) -> Vec<ModelEvent> {
    let extra = if final_text.starts_with(&split.raw) {
        &final_text[split.raw.len()..]
    } else if split.raw.is_empty() {
        final_text
    } else {
        return reconcile_response_text(text_open, text, final_text);
    };
    reply_events(split.push(extra), text_open, text, thinking_open)
}

fn reply_events(
    pieces: Vec<ReplyPiece>,
    text_open: &mut bool,
    text: &mut String,
    thinking_open: &mut bool,
) -> Vec<ModelEvent> {
    let mut events = Vec::new();
    for piece in pieces {
        match piece {
            ReplyPiece::Thinking(chunk) => {
                if *text_open {
                    *text_open = false;
                    events.push(ModelEvent::TextEnd);
                }
                if !*thinking_open {
                    *thinking_open = true;
                    events.push(ModelEvent::ThinkingStart);
                }
                events.push(ModelEvent::ThinkingDelta(chunk));
            }
            ReplyPiece::Answer(chunk) => {
                if *thinking_open {
                    *thinking_open = false;
                    events.push(ModelEvent::ThinkingEnd);
                }
                if !*text_open {
                    *text_open = true;
                    events.push(ModelEvent::TextStart);
                }
                text.push_str(&chunk);
                events.push(ModelEvent::TextDelta(chunk));
            }
        }
    }
    events
}

fn could_be_thinking_heading(text: &str) -> bool {
    let head = heading_line(text).to_ascii_lowercase();
    let head = head.trim_end_matches(':').trim();
    "thinking process".starts_with(head) || head.starts_with("thinking process")
}

fn is_thinking_heading(text: &str) -> bool {
    heading_line(text)
        .trim_end_matches(':')
        .trim()
        .eq_ignore_ascii_case("thinking process")
}

fn heading_line(text: &str) -> &str {
    text.trim_start()
        .trim_start_matches('#')
        .trim_start()
        .lines()
        .next()
        .unwrap_or("")
        .trim()
}

fn is_thinking_continuation(line: &str) -> bool {
    if line.starts_with(' ') || line.starts_with('\t') {
        return true;
    }
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    trimmed.starts_with("- ")
        || trimmed.starts_with("* ")
        || trimmed.chars().next().is_some_and(|c| c.is_ascii_digit())
        || lower.starts_with("wait")
        || lower.starts_with("let's")
        || lower.starts_with("lets ")
        || lower.starts_with("first")
}

fn answer_boundary(text: &str, allow_incomplete_line: bool) -> Option<usize> {
    let mut search = 0;
    while let Some(rel) = text[search..].find("\n\n") {
        let at = search + rel;
        let rest = &text[at + 2..];
        let line = rest.lines().next().unwrap_or("");
        if line.is_empty() {
            search = at + 2;
            continue;
        }
        if !allow_incomplete_line && !rest.contains('\n') {
            return None;
        }
        if is_thinking_continuation(line) {
            search = at + 2;
            continue;
        }
        return Some(at + 2);
    }
    None
}

fn thinking_holdback(text: &str, force: bool) -> usize {
    if force {
        return 0;
    }
    if let Some(at) = text.rfind("\n\n") {
        return text.len() - at;
    }
    if text.ends_with('\n') {
        1
    } else {
        0
    }
}

fn note_reasoning_delta(
    event: &Value,
    indexes: &mut std::collections::BTreeSet<usize>,
    unindexed: &mut bool,
) {
    if let Some(index) = event.get("output_index").and_then(Value::as_u64) {
        indexes.insert(index as usize);
    } else {
        *unindexed = true;
    }
}

fn take_reasoning_item_streamed(
    event: &Value,
    indexes: &mut std::collections::BTreeSet<usize>,
    unindexed: &mut bool,
) -> bool {
    if let Some(index) = event.get("output_index").and_then(Value::as_u64) {
        let index = index as usize;
        if indexes.remove(&index) {
            return true;
        }
        if *unindexed && indexes.is_empty() {
            *unindexed = false;
            return true;
        }
        return false;
    }
    let streamed = *unindexed || !indexes.is_empty();
    *unindexed = false;
    indexes.clear();
    streamed
}

fn requests_reasoning_summary(model: &crate::model::ModelSpec) -> bool {
    model.reasoning.enabled
        || model.reasoning.effort.is_some()
        || model_id_requests_reasoning_summary(&model.model_id)
}

fn model_id_requests_reasoning_summary(model_id: &str) -> bool {
    let model_id = model_id.to_ascii_lowercase();
    [
        "gemini", "gpt-5", "gpt-6", "gpt5", "gpt6", "grok", "claude", "opus", "sonnet", "o1", "o3",
        "o4",
    ]
    .into_iter()
    .any(|marker| model_id_has_marker(&model_id, marker))
}

fn model_id_has_marker(model_id: &str, marker: &str) -> bool {
    model_id.match_indices(marker).any(|(index, _)| {
        let before = index == 0 || !model_id.as_bytes()[index - 1].is_ascii_alphanumeric();
        let end = index + marker.len();
        let after = end == model_id.len() || !model_id.as_bytes()[end].is_ascii_alphanumeric();
        before && after
    })
}

fn reasoning_visible_text(item: &Value) -> String {
    let mut pieces = Vec::new();
    match item.get("summary") {
        Some(Value::String(text)) if !text.is_empty() => pieces.push(text.clone()),
        Some(Value::Array(summary)) => {
            for part in summary {
                if let Some(text) = summary_piece_text(part) {
                    pieces.push(text);
                }
            }
        }
        _ => {}
    }
    if let Some(content) = item.get("content").and_then(Value::as_array) {
        for part in content {
            if let Some(text) = content_piece_text(part) {
                pieces.push(text);
            }
        }
    }
    if let Some(text) = item
        .get("reasoning_content")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
    {
        pieces.push(text.to_owned());
    }
    pieces.join("\n")
}

fn unseen_reasoning_events(
    response: &Value,
    seen: &mut Vec<Value>,
    thinking_open: &mut bool,
) -> Vec<ModelEvent> {
    let Some(items) = response.get("output").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut events = Vec::new();
    for item in items {
        let text = reasoning_visible_text(item);
        if text.is_empty() {
            continue;
        }
        let id = item.get("id").and_then(Value::as_str);
        let already = seen.iter().any(|previous| {
            let same_id = id.is_some() && previous.get("id").and_then(Value::as_str) == id;
            let same_text = reasoning_visible_text(previous) == text;
            same_id || same_text
        });
        if already {
            continue;
        }
        if !*thinking_open {
            *thinking_open = true;
            events.push(ModelEvent::ThinkingStart);
            events.push(ModelEvent::ThinkingDelta(text));
        }
        seen.push(item.clone());
    }
    events
}

fn summary_piece_text(part: &Value) -> Option<String> {
    let object = part.as_object()?;
    non_empty_text(object.get("text")).or_else(|| {
        object.get("summary_text").and_then(|summary| {
            non_empty_text(Some(summary)).or_else(|| non_empty_text(summary.get("text")))
        })
    })
}

fn content_piece_text(part: &Value) -> Option<String> {
    if let Some(text) = part.as_str().filter(|text| !text.is_empty()) {
        return Some(text.to_owned());
    }
    let object = part.as_object()?;
    match object.get("type").and_then(Value::as_str) {
        Some("thinking" | "reasoning" | "reasoning_text" | "summary_text") => non_empty_text(
            object
                .get("thinking")
                .or_else(|| object.get("text"))
                .or_else(|| object.get("summary_text")),
        ),
        Some("text") => non_empty_text(object.get("text")),
        _ => non_empty_text(object.get("thinking")),
    }
}

fn non_empty_text(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

fn response_item_text(item: &Value) -> Option<String> {
    let text = item
        .get("content")?
        .as_array()?
        .iter()
        .filter(|part| part.get("type").and_then(Value::as_str) == Some("output_text"))
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect::<String>();
    Some(text)
}

fn reconcile_response_text(
    open: &mut bool,
    streamed: &mut String,
    final_text: &str,
) -> Vec<ModelEvent> {
    let mut events = Vec::new();
    if final_text.starts_with(streamed.as_str()) && final_text.len() > streamed.len() {
        if !*open {
            *open = true;
            events.push(ModelEvent::TextStart);
        }
        let suffix = &final_text[streamed.len()..];
        streamed.push_str(suffix);
        events.push(ModelEvent::TextDelta(suffix.into()));
    }
    events
}

fn arguments_have_fields(text: &str) -> bool {
    serde_json::from_str::<Value>(text)
        .ok()
        .and_then(|value| value.as_object().map(|object| !object.is_empty()))
        .unwrap_or(false)
}

fn recover_argument_object(text: &str) -> Option<String> {
    if arguments_have_fields(text) {
        return None;
    }
    last_argument_object(text, 0)
}

fn last_argument_object(text: &str, depth: usize) -> Option<String> {
    if depth > 2 {
        return None;
    }
    let mut chosen: Option<Map<String, Value>> = None;
    let stream = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    for value in stream {
        let Ok(value) = value else {
            break;
        };
        let Some(object) = argument_object_value(value, depth) else {
            continue;
        };
        match &chosen {
            None => chosen = Some(object),
            Some(existing) if argument_objects_continue(existing, &object) => {
                chosen = Some(object);
            }
            Some(_) => break,
        }
    }
    chosen.and_then(|object| serde_json::to_string(&Value::Object(object)).ok())
}

fn argument_object_value(value: Value, depth: usize) -> Option<Map<String, Value>> {
    match value {
        Value::Object(object) if !object.is_empty() => Some(object),
        Value::String(inner) => {
            let text = last_argument_object(&inner, depth + 1)?;
            serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|value| value.as_object().cloned())
                .filter(|object| !object.is_empty())
        }
        _ => None,
    }
}

fn argument_objects_continue(existing: &Map<String, Value>, incoming: &Map<String, Value>) -> bool {
    existing.keys().all(|key| incoming.contains_key(key))
}

fn arguments_are_settled(text: &str) -> bool {
    text.is_empty() || text == "{}" || arguments_have_fields(text)
}

fn tool_call_is_settled(tool: &ResponseToolState) -> bool {
    tool.started && arguments_are_settled(&tool.arguments)
}

fn apply_argument_snapshot(tool: &mut ResponseToolState, snapshot: &str) -> Result<()> {
    let recovered = recover_argument_object(snapshot);
    let snapshot = recovered.as_deref().unwrap_or(snapshot);
    if !arguments_have_fields(snapshot) {
        return Ok(());
    }
    if !arguments_have_fields(&tool.arguments) {
        tool.arguments = snapshot.to_string();
        tool.emitted_arguments = 0;
        return Ok(());
    }
    if snapshot == tool.arguments
        || snapshot.starts_with(&tool.arguments)
        || json_values_match(&tool.arguments, snapshot)
    {
        if snapshot.starts_with(&tool.arguments) && snapshot.len() > tool.arguments.len() {
            let suffix = &snapshot[tool.arguments.len()..];
            tool.arguments.push_str(suffix);
        }
        return Ok(());
    }
    Err(Error::Provider(
        "OpenAI Responses final tool arguments do not match streamed arguments".into(),
    ))
}

fn apply_tool_arguments(
    tool: &mut ResponseToolState,
    arguments: ResponseToolArguments<'_>,
) -> Result<()> {
    match arguments {
        ResponseToolArguments::None => Ok(()),
        ResponseToolArguments::Delta(delta) => {
            if !delta.is_empty() {
                tool.arguments.push_str(delta);
            }
            Ok(())
        }
        ResponseToolArguments::Snapshot(snapshot) => apply_argument_snapshot(tool, snapshot),
    }
}

fn take_unsent_arguments(tool: &mut ResponseToolState) -> Option<String> {
    if tool.emitted_arguments >= tool.arguments.len() {
        return None;
    }
    let delta = tool.arguments[tool.emitted_arguments..].to_string();
    tool.emitted_arguments = tool.arguments.len();
    Some(delta)
}

fn update_response_tool(
    index: usize,
    item: &Value,
    arguments: ResponseToolArguments<'_>,
    tools: &mut std::collections::BTreeMap<usize, ResponseToolState>,
) -> Result<Vec<ModelEvent>> {
    let tool = tools.entry(index).or_default();
    if let Some(call_id) = item.get("call_id").and_then(Value::as_str) {
        tool.call_id.get_or_insert_with(|| call_id.into());
    }
    if let Some(name) = item.get("name").and_then(Value::as_str) {
        tool.name.get_or_insert_with(|| name.into());
    }
    if let Some(text) = json_text(item.get("arguments")) {
        apply_argument_snapshot(tool, &text)?;
    }
    apply_tool_arguments(tool, arguments)?;

    let mut events = Vec::new();
    if !tool.started {
        if let (Some(call_id), Some(name)) = (&tool.call_id, &tool.name) {
            tool.started = true;
            events.push(ModelEvent::ToolCallStart {
                index,
                call_id: call_id.clone(),
                name: name.clone(),
            });
        }
    }
    Ok(events)
}

fn finish_response_tools(
    tools: &mut std::collections::BTreeMap<usize, ResponseToolState>,
    response: &Value,
) -> Result<Vec<ModelEvent>> {
    let mut events = apply_completed_function_calls(tools, response)?;
    if tools.values().any(|tool| !tool.started) {
        return Err(Error::Provider(
            "OpenAI Responses completed with incomplete tool metadata".into(),
        ));
    }
    for (index, tool) in tools.iter_mut() {
        if tool.ended {
            continue;
        }
        if !arguments_have_fields(&tool.arguments) {
            if let Some(object) = recover_argument_object(&tool.arguments) {
                tool.arguments = object;
                tool.emitted_arguments = 0;
            }
        }
        if let Some(delta) = take_unsent_arguments(tool) {
            events.push(ModelEvent::ToolCallArgumentsDelta {
                index: *index,
                delta,
            });
        }
        if !arguments_have_fields(&tool.arguments) {
            tracing::info!(
                tool = tool.name.as_deref().unwrap_or(""),
                arguments = %string_argument_shape(&tool.arguments),
                argument_delta_events = tool.argument_delta_events,
                "responses tool call finished without argument fields"
            );
        }
        tool.ended = true;
        events.push(ModelEvent::ToolCallEnd { index: *index });
    }
    Ok(events)
}

fn apply_completed_function_calls(
    tools: &mut std::collections::BTreeMap<usize, ResponseToolState>,
    response: &Value,
) -> Result<Vec<ModelEvent>> {
    let Some(output) = response.get("output").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut events = Vec::new();
    for (position, item) in output.iter().enumerate() {
        if item.get("type").and_then(Value::as_str) != Some("function_call") {
            continue;
        }
        let call_id = item.get("call_id").and_then(Value::as_str);
        let matched = call_id.and_then(|call_id| {
            tools
                .iter()
                .find(|(_, tool)| tool.call_id.as_deref() == Some(call_id))
                .map(|(index, _)| *index)
        });
        let index = match matched {
            Some(index) => index,
            None if tool_slot_accepts(tools.get(&position), call_id) => position,
            None => (0..)
                .find(|index| !tools.contains_key(index))
                .unwrap_or(position),
        };
        note_tool_argument_shape("response.output", Some(index as u64), item);
        events.extend(update_response_tool(
            index,
            item,
            ResponseToolArguments::None,
            tools,
        )?);
    }
    Ok(events)
}

fn tool_slot_accepts(tool: Option<&ResponseToolState>, call_id: Option<&str>) -> bool {
    match tool {
        None => true,
        Some(tool) => match (tool.call_id.as_deref(), call_id) {
            (None, _) => true,
            (Some(existing), Some(call_id)) => existing == call_id,
            (Some(_), None) => false,
        },
    }
}

fn apply_model(
    body: &mut Value,
    model: &crate::model::ModelSpec,
    route_max_output_tokens: Option<u64>,
) -> Result<()> {
    let object = body
        .as_object_mut()
        .ok_or_else(|| Error::Provider("OpenAI Responses request body is not an object".into()))?;
    if let Some(max) = model.max_output_tokens.or(route_max_output_tokens) {
        object.insert("max_output_tokens".into(), json!(max));
    }
    if requests_reasoning_summary(model) {
        let mut reasoning = Map::new();
        reasoning.insert("summary".into(), json!("auto"));
        if let Some(effort) = &model.reasoning.effort {
            reasoning.insert("effort".into(), json!(effort));
        }
        object.insert("reasoning".into(), Value::Object(reasoning));
    }
    if model.latency == ModelLatency::Fast {
        object.insert("service_tier".into(), json!("fast"));
    }
    Ok(())
}

fn responses_input(messages: &[ProjectedMessage]) -> Result<Vec<Value>> {
    let mut input = Vec::new();
    for message in messages {
        match &message.content {
            ProjectedContent::Parts(parts) => {
                push_responses_parts(&mut input, &message.role, parts)?
            }
            ProjectedContent::ToolResult(result) => {
                let output = if result.provider_parts.is_empty() {
                    Value::String(result.content.clone())
                } else {
                    Value::Array(responses_content(&result.provider_parts, "input_text")?)
                };
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": result.call_id,
                    "output": output,
                }));
            }
            ProjectedContent::Assistant {
                text,
                replay_state,
                calls,
                ..
            } => {
                if let Some(state) = replay_state
                    .as_ref()
                    .filter(|state| state.provider_kind == "openai_responses")
                {
                    let items = state
                        .value
                        .get("items")
                        .and_then(Value::as_array)
                        .ok_or_else(|| {
                            Error::Protocol("OpenAI Responses replay state is missing items".into())
                        })?;
                    input.extend(
                        items
                            .iter()
                            .filter(|item| reasoning_item_can_be_replayed(item))
                            .map(response_reasoning_input)
                            .collect::<Result<Vec<_>>>()?,
                    );
                }
                push_responses_text(&mut input, &message.role, text);
                for call in calls {
                    input.push(json!({
                        "type": "function_call",
                        "call_id": call.call_id,
                        "name": call.name,
                        "arguments": serde_json::to_string(&call.arguments)?,
                    }));
                }
            }
        }
    }
    Ok(input)
}

fn response_reasoning_input(item: &Value) -> Result<Value> {
    let source = item
        .as_object()
        .filter(|object| object.get("type").and_then(Value::as_str) == Some("reasoning"))
        .ok_or_else(|| {
            Error::Protocol("OpenAI Responses replay state contains a non-reasoning item".into())
        })?;
    let mut projected = Map::new();
    projected.insert("type".into(), json!("reasoning"));
    for field in ["id", "summary", "content", "encrypted_content", "signature"] {
        if let Some(value) = source.get(field) {
            projected.insert(field.into(), value.clone());
        }
    }
    Ok(Value::Object(projected))
}

fn reasoning_item_can_be_replayed(item: &Value) -> bool {
    let Some(object) = item.as_object() else {
        return false;
    };
    ["encrypted_content", "signature"].iter().any(|field| {
        object
            .get(*field)
            .and_then(Value::as_str)
            .is_some_and(|value| !value.is_empty())
    })
}

fn push_responses_parts(input: &mut Vec<Value>, role: &Role, parts: &[ContentPart]) -> Result<()> {
    let text_type = if *role == Role::Assistant {
        "output_text"
    } else {
        "input_text"
    };
    let content = responses_content(parts, text_type)?;
    if !content.is_empty() {
        input.push(json!({
            "type":"message",
            "role":role_name(role),
            "content":content,
        }));
    }
    Ok(())
}

fn responses_content(parts: &[ContentPart], text_type: &str) -> Result<Vec<Value>> {
    parts
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } if text.is_empty() => None,
            ContentPart::Text { text } => Some(Ok(json!({"type":text_type, "text":text}))),
            ContentPart::Image { mime_type, data } => Some(Ok(json!({
                "type":"input_image",
                "detail":"auto",
                "image_url":format!("data:{mime_type};base64,{}", STANDARD.encode(data)),
            }))),
        })
        .collect()
}

fn push_responses_text(input: &mut Vec<Value>, role: &Role, text: &str) {
    if text.is_empty() {
        return;
    }
    let content_type = if *role == Role::Assistant {
        "output_text"
    } else {
        "input_text"
    };
    input.push(json!({
        "type": "message",
        "role": role_name(role),
        "content": [{"type": content_type, "text": text}],
    }));
}

fn role_name(role: &Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

const ARGUMENT_FIELDS: &[&str] = &[
    "arguments",
    "delta",
    "parsed_arguments",
    "args",
    "parameters",
];

fn note_tool_argument_shape(event: &str, index: Option<u64>, value: &Value) {
    let item_type = value.get("type").and_then(Value::as_str).unwrap_or("");
    tracing::info!(
        event,
        output_index = index,
        item_type,
        keys = %value_keys(value),
        arguments = %argument_field_shapes(value),
        "responses tool argument shape"
    );
}

fn note_unknown_tool_shape(kind: &str, value: &Value) {
    let kind_name = kind.to_ascii_lowercase();
    let named = kind_name.contains("function")
        || kind_name.contains("tool")
        || kind_name.contains("argument");
    if named && argument_bearing(value) {
        let index = value.get("output_index").and_then(Value::as_u64);
        note_tool_argument_shape(kind, index, value);
        return;
    }
    let items = value
        .get("output")
        .and_then(Value::as_array)
        .or_else(|| value.pointer("/response/output").and_then(Value::as_array));
    if let Some(items) = items {
        for item in items.iter().filter(|item| argument_bearing(item)) {
            note_tool_argument_shape(kind, None, item);
        }
    }
}

fn argument_bearing(value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    let kind = object.get("type").and_then(Value::as_str).unwrap_or("");
    kind.contains("function")
        || kind.contains("tool")
        || ARGUMENT_FIELDS
            .iter()
            .any(|name| object.contains_key(*name))
}

fn argument_shape_is_boundary(text: &str) -> bool {
    text.is_empty() || text == "{}" || arguments_have_fields(text)
}

fn value_keys(value: &Value) -> String {
    let Some(object) = value.as_object() else {
        return "-".into();
    };
    let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
    keys.sort_unstable();
    keys.join(",")
}

fn argument_field_shapes(value: &Value) -> String {
    argument_field_shapes_at(value, 0)
}

fn argument_field_shapes_at(value: &Value, depth: usize) -> String {
    let Some(object) = value.as_object() else {
        return argument_shape(Some(value));
    };
    let mut parts = Vec::new();
    for name in ARGUMENT_FIELDS {
        if let Some(field) = object.get(*name) {
            parts.push(format!("{name}={}", argument_shape(Some(field))));
        }
    }
    if depth < 2 {
        for name in ["function_call", "tool_call", "item"] {
            let Some(nested) = object.get(name).filter(|nested| argument_bearing(nested)) else {
                continue;
            };
            let nested_shape = argument_field_shapes_at(nested, depth + 1);
            if nested_shape != "none" {
                parts.push(format!("{name}={nested_shape}"));
            }
        }
    }
    if parts.is_empty() {
        "none".into()
    } else {
        parts.join(" ")
    }
}

fn argument_shape(value: Option<&Value>) -> String {
    match value {
        None => "absent".into(),
        Some(Value::Null) => "null".into(),
        Some(Value::Bool(_)) => "bool".into(),
        Some(Value::Number(_)) => "number".into(),
        Some(Value::String(text)) => string_argument_shape(text),
        Some(Value::Array(items)) => format!("array len={}", items.len()),
        Some(Value::Object(object)) => object_argument_shape(object),
    }
}

fn string_argument_shape(text: &str) -> String {
    if text.is_empty() {
        return "empty_string".into();
    }
    if let Ok(Value::Object(object)) = serde_json::from_str::<Value>(text) {
        return object_argument_shape(&object);
    }
    format!("string len={}", text.len())
}

fn object_argument_shape(object: &Map<String, Value>) -> String {
    if object.is_empty() {
        return "empty_object".into();
    }
    let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
    keys.sort_unstable();
    format!("object keys={}", keys.join(","))
}

fn json_text(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(text) => Some(text.clone()),
        value @ (Value::Object(_) | Value::Array(_)) => serde_json::to_string(value).ok(),
        _ => None,
    }
}

fn json_values_match(left: &str, right: &str) -> bool {
    match (
        serde_json::from_str::<Value>(left),
        serde_json::from_str::<Value>(right),
    ) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}

fn required_u64(value: &Value, name: &str) -> Result<u64> {
    value
        .get(name)
        .and_then(Value::as_u64)
        .ok_or_else(|| Error::Provider(format!("OpenAI Responses event is missing {name}")))
}

pub(crate) fn responses_usage(value: &Value) -> Usage {
    let input_tokens = super::first_reported_u64(
        value,
        &[
            "/input_tokens",
            "/prompt_tokens",
            "/promptTokenCount",
            "/total_input_tokens",
        ],
    );
    let output_tokens = super::first_reported_u64(
        value,
        &[
            "/output_tokens",
            "/completion_tokens",
            "/candidatesTokenCount",
            "/total_output_tokens",
        ],
    );
    let total_tokens = super::first_reported_u64(value, &["/total_tokens", "/totalTokenCount"]);
    let cache_read_tokens = super::first_reported_u64(
        value,
        &[
            "/cache_read_input_tokens",
            "/total_cached_tokens",
            "/cachedContentTokenCount",
            "/input_tokens_details/cached_tokens",
            "/prompt_tokens_details/cached_tokens",
        ],
    );
    let cache_write_tokens = super::first_reported_u64(
        value,
        &[
            "/cache_creation_input_tokens",
            "/input_tokens_details/cache_write_tokens",
            "/input_tokens_details/cache_creation_tokens",
            "/input_tokens_details/cache_creation_input_tokens",
            "/cache_write_tokens",
        ],
    );
    let reasoning_tokens = super::first_reported_u64(
        value,
        &[
            "/output_tokens_details/reasoning_tokens",
            "/completion_tokens_details/reasoning_tokens",
            "/thoughtsTokenCount",
            "/total_thought_tokens",
        ],
    );
    Usage {
        input_tokens,
        context_input_tokens: responses_context_tokens(
            input_tokens,
            output_tokens,
            total_tokens,
            cache_read_tokens,
            cache_write_tokens,
        ),
        output_tokens,
        total_tokens,
        cache_read_tokens,
        cache_write_tokens,
        reasoning_tokens,
    }
}

fn usage_has_token_counts(usage: &Usage) -> bool {
    usage.input_tokens.unwrap_or(0) > 0
        || usage.output_tokens.unwrap_or(0) > 0
        || usage.total_tokens.unwrap_or(0) > 0
}

fn estimated_responses_usage(
    request: &crate::model::ModelRequest,
    text: &str,
    reasoning: &str,
    reasoning_items: &[Value],
    tools: &std::collections::BTreeMap<usize, ResponseToolState>,
) -> Usage {
    let input_tokens = crate::model::estimate_context_tokens(&request.prompt, &request.history);
    let mut output_tokens = crate::model::estimate_text_tokens(text);
    if reasoning.trim().is_empty() {
        for item in reasoning_items {
            output_tokens = output_tokens.saturating_add(
                crate::model::estimate_text_tokens(&reasoning_visible_text(item)),
            );
        }
    } else {
        output_tokens = output_tokens.saturating_add(crate::model::estimate_text_tokens(reasoning));
    }
    for tool in tools.values() {
        output_tokens = output_tokens
            .saturating_add(crate::model::estimate_text_tokens(&tool.arguments));
    }
    Usage {
        input_tokens: Some(input_tokens),
        context_input_tokens: Some(input_tokens),
        output_tokens: Some(output_tokens),
        total_tokens: Some(input_tokens.saturating_add(output_tokens)),
        cache_read_tokens: None,
        cache_write_tokens: None,
        reasoning_tokens: None,
    }
}

/// OpenAI reports cached tokens inside `input_tokens`. Gemini and Anthropic-shaped
/// usage report them beside `input_tokens`. `total_tokens` tells the two apart.
fn responses_context_tokens(
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    total_tokens: Option<u64>,
    cache_read_tokens: Option<u64>,
    cache_write_tokens: Option<u64>,
) -> Option<u64> {
    let input = input_tokens?;
    let cache = cache_read_tokens
        .unwrap_or_default()
        .saturating_add(cache_write_tokens.unwrap_or_default());
    if cache == 0 {
        return Some(input);
    }
    let output = output_tokens.unwrap_or_default();
    let with_cache = input.saturating_add(cache).saturating_add(output);
    if total_tokens == Some(with_cache) && total_tokens != Some(input.saturating_add(output)) {
        return Some(input.saturating_add(cache));
    }
    Some(input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        ContentPart, ModelRequest, ModelSpec, ProjectedContent, ProjectedMessage, PromptSpec,
        ProviderReplayState, Role,
    };
    use crate::provider::ModelEvent;

    #[test]
    fn thinking_process_prefix_becomes_thought_and_the_answer_stays_text() {
        let mut split = ReplySplit::default();
        let mut events = split.push("Thinking Process:\n1. Look at the file.\n\n");
        events.extend(split.push("可以开始改了。"));
        events.extend(split.finish());
        let thinking = events
            .iter()
            .filter_map(|piece| match piece {
                ReplyPiece::Thinking(text) => Some(text.as_str()),
                ReplyPiece::Answer(_) => None,
            })
            .collect::<String>();
        let answer = events
            .iter()
            .filter_map(|piece| match piece {
                ReplyPiece::Answer(text) => Some(text.as_str()),
                ReplyPiece::Thinking(_) => None,
            })
            .collect::<String>();
        assert!(thinking.contains("Thinking Process"));
        assert!(thinking.contains("Look at the file"));
        assert_eq!(answer, "可以开始改了。");
    }

    #[test]
    fn ordinary_reply_stays_answer_text() {
        let mut split = ReplySplit::default();
        let events = split.push("你好！有什么需要我帮忙的？");
        assert!(
            matches!(events.as_slice(), [ReplyPiece::Answer(text)] if text == "你好！有什么需要我帮忙的？")
        );
    }

    #[test]
    fn completed_response_output_keeps_reasoning_summary() {
        let response = json!({
            "output": [{
                "type": "reasoning",
                "id": "rs_1",
                "summary": "先看用户只是在打招呼"
            }, {
                "type": "message",
                "content": [{"type": "output_text", "text": "你好！"}]
            }]
        });
        let mut seen = Vec::new();
        let mut thinking_open = false;
        let events = unseen_reasoning_events(&response, &mut seen, &mut thinking_open);
        assert!(thinking_open);
        assert!(events.iter().any(|event| matches!(
            event,
            ModelEvent::ThinkingDelta(text) if text == "先看用户只是在打招呼"
        )));
        let again = unseen_reasoning_events(&response, &mut seen, &mut thinking_open);
        assert!(again.is_empty());
    }

    #[test]
    fn object_function_arguments_reach_the_tool_call() {
        let item = json!({
            "call_id": "call-1",
            "name": "Read",
            "arguments": {"path": "C:/repo/file.txt"}
        });
        let owned = json_text(item.get("arguments")).expect("object arguments");
        let mut tools = std::collections::BTreeMap::new();
        update_response_tool(0, &item, ResponseToolArguments::None, &mut tools).unwrap();
        let events = finish_response_tools(&mut tools, &Value::Null).unwrap();
        let delta = argument_delta(&events);
        assert_eq!(delta, Some(owned.as_str()));
        assert!(events
            .iter()
            .any(|event| matches!(event, ModelEvent::ToolCallEnd { index: 0 })));
    }

    #[test]
    fn empty_argument_event_keeps_the_opening_object() {
        let item = json!({
            "call_id": "call-1",
            "name": "Read",
            "arguments": {"path": "/tmp/file.py", "offset": 1, "limit": 300}
        });
        let mut tools = std::collections::BTreeMap::new();
        update_response_tool(0, &item, ResponseToolArguments::None, &mut tools).unwrap();
        update_response_tool(
            0,
            &Value::Null,
            ResponseToolArguments::Snapshot("{}"),
            &mut tools,
        )
        .unwrap();
        let events = finish_response_tools(&mut tools, &Value::Null).unwrap();
        assert_eq!(
            argument_delta(&events),
            Some(r#"{"limit":300,"offset":1,"path":"/tmp/file.py"}"#)
        );
        assert!(events
            .iter()
            .any(|event| matches!(event, ModelEvent::ToolCallEnd { index: 0 })));
    }

    #[test]
    fn completed_output_fills_an_empty_argument_buffer() {
        let item = json!({
            "call_id": "call_1",
            "name": "Read",
            "arguments": ""
        });
        let mut tools = std::collections::BTreeMap::new();
        update_response_tool(0, &item, ResponseToolArguments::None, &mut tools).unwrap();
        update_response_tool(
            0,
            &Value::Null,
            ResponseToolArguments::Delta("{}"),
            &mut tools,
        )
        .unwrap();
        let response = json!({
            "output": [{
                "type": "function_call",
                "call_id": "call_1",
                "name": "Read",
                "arguments": {"path": "/tmp/file.py", "offset": 1, "limit": 300}
            }]
        });
        let events = finish_response_tools(&mut tools, &response).unwrap();
        assert_eq!(
            argument_delta(&events),
            Some(r#"{"limit":300,"offset":1,"path":"/tmp/file.py"}"#)
        );
        assert!(events
            .iter()
            .any(|event| matches!(event, ModelEvent::ToolCallEnd { index: 0 })));
    }

    #[test]
    fn concatenated_argument_objects_keep_the_last_object() {
        let item = json!({"call_id": "call-1", "name": "Task", "arguments": ""});
        let mut tools = std::collections::BTreeMap::new();
        update_response_tool(0, &item, ResponseToolArguments::None, &mut tools).unwrap();
        let first = r#"{"description":"a","prompt":"one"}"#;
        let second = r#"{"description":"b","prompt":"two"}"#;
        update_response_tool(
            0,
            &Value::Null,
            ResponseToolArguments::Delta(first),
            &mut tools,
        )
        .unwrap();
        update_response_tool(
            0,
            &Value::Null,
            ResponseToolArguments::Delta(second),
            &mut tools,
        )
        .unwrap();
        let events = finish_response_tools(&mut tools, &Value::Null).unwrap();
        assert_eq!(
            argument_delta(&events),
            Some(r#"{"description":"b","prompt":"two"}"#)
        );
    }

    #[test]
    fn string_wrapped_argument_object_is_unwrapped() {
        let item = json!({"call_id": "call-1", "name": "Glob", "arguments": ""});
        let mut tools = std::collections::BTreeMap::new();
        update_response_tool(0, &item, ResponseToolArguments::None, &mut tools).unwrap();
        let wrapped = serde_json::to_string(&serde_json::json!(r#"{"glob":"*.md"}"#)).unwrap();
        update_response_tool(
            0,
            &Value::Null,
            ResponseToolArguments::Snapshot(&wrapped),
            &mut tools,
        )
        .unwrap();
        let events = finish_response_tools(&mut tools, &Value::Null).unwrap();
        assert_eq!(argument_delta(&events), Some(r#"{"glob":"*.md"}"#));
    }

    #[test]
    fn a_later_object_for_another_tool_stays_out_of_the_call() {
        let item = json!({"call_id": "call-1", "name": "Shell", "arguments": ""});
        let mut tools = std::collections::BTreeMap::new();
        update_response_tool(0, &item, ResponseToolArguments::None, &mut tools).unwrap();
        update_response_tool(
            0,
            &Value::Null,
            ResponseToolArguments::Delta(r#"{"command":"pwd","description":"show dir"}"#),
            &mut tools,
        )
        .unwrap();
        update_response_tool(
            0,
            &Value::Null,
            ResponseToolArguments::Delta(r#"{"glob_pattern":"*.md","target_directory":"."}"#),
            &mut tools,
        )
        .unwrap();
        let events = finish_response_tools(&mut tools, &Value::Null).unwrap();
        assert_eq!(
            argument_delta(&events),
            Some(r#"{"command":"pwd","description":"show dir"}"#)
        );

        let item = json!({"call_id": "call-2", "name": "Read", "arguments": ""});
        let mut tools = std::collections::BTreeMap::new();
        update_response_tool(0, &item, ResponseToolArguments::None, &mut tools).unwrap();
        update_response_tool(
            0,
            &Value::Null,
            ResponseToolArguments::Delta(r#"{"limit":300,"offset":1,"path":"a.py"}"#),
            &mut tools,
        )
        .unwrap();
        update_response_tool(
            0,
            &Value::Null,
            ResponseToolArguments::Delta(r#"{"path":"a.py","pattern":"name"}"#),
            &mut tools,
        )
        .unwrap();
        let events = finish_response_tools(&mut tools, &Value::Null).unwrap();
        assert_eq!(
            argument_delta(&events),
            Some(r#"{"limit":300,"offset":1,"path":"a.py"}"#)
        );
    }

    #[test]
    fn different_argument_objects_still_conflict() {
        let item = json!({
            "call_id": "call_1",
            "name": "Read",
            "arguments": {"path": "/tmp/a.py"}
        });
        let mut tools = std::collections::BTreeMap::new();
        update_response_tool(0, &item, ResponseToolArguments::None, &mut tools).unwrap();
        let response = json!({
            "output": [{
                "type": "function_call",
                "call_id": "call_1",
                "name": "Read",
                "arguments": {"path": "/tmp/b.py"}
            }]
        });
        let error = finish_response_tools(&mut tools, &response).unwrap_err();
        assert!(error
            .to_string()
            .contains("do not match streamed arguments"));
    }

    fn argument_delta(events: &[ModelEvent]) -> Option<&str> {
        events.iter().find_map(|event| match event {
            ModelEvent::ToolCallArgumentsDelta { delta, .. } => Some(delta.as_str()),
            _ => None,
        })
    }

    #[test]
    fn all_zero_responses_usage_has_no_token_counts() {
        let usage = responses_usage(&json!({
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0
        }));
        assert!(!usage_has_token_counts(&usage));
    }

    #[test]
    fn positive_responses_usage_has_token_counts() {
        let usage = responses_usage(&json!({
            "input_tokens": 1000,
            "output_tokens": 10,
            "total_tokens": 1010
        }));
        assert!(usage_has_token_counts(&usage));
    }

    #[test]
    fn estimated_responses_usage_counts_request_and_output() {
        let request = ModelRequest {
            prompt: PromptSpec {
                instructions: "system instructions".into(),
                tools: Vec::new(),
            },
            model: ModelSpec::new("deepseek-flash"),
            history: vec![ProjectedMessage {
                message_id: "user-1".into(),
                role: Role::User,
                content: ProjectedContent::Parts(vec![ContentPart::Text {
                    text: "hello from history".into(),
                }]),
            }],
        };
        let usage = estimated_responses_usage(
            &request,
            "streamed answer",
            "",
            &[],
            &std::collections::BTreeMap::new(),
        );
        assert!(usage.input_tokens.unwrap_or(0) > 0);
        assert!(usage.output_tokens.unwrap_or(0) > 0);
    }

    #[test]
    fn responses_usage_records_gateway_cache_write() {
        let usage = responses_usage(&json!({
            "input_tokens": 1000,
            "output_tokens": 10,
            "total_tokens": 1010,
            "input_tokens_details": {
                "cached_tokens": 128,
                "cache_write_tokens": 512
            }
        }));

        assert_eq!(usage.cache_read_tokens, Some(128));
        assert_eq!(usage.cache_write_tokens, Some(512));
    }

    #[test]
    fn responses_usage_prefers_a_later_positive_cache_write() {
        let usage = responses_usage(&json!({
            "input_tokens": 1000,
            "input_tokens_details": { "cache_write_tokens": 0 },
            "cache_creation_input_tokens": 512
        }));

        assert_eq!(usage.cache_write_tokens, Some(512));
    }

    #[test]
    fn reasoning_stays_requested_when_enabled_without_a_known_name() {
        let mut model = ModelSpec::new("plain-chat");
        model.reasoning.enabled = true;
        model.reasoning.effort = None;
        let mut body = json!({});
        apply_model(&mut body, &model, None).unwrap();
        assert_eq!(body["reasoning"], json!({ "summary": "auto" }));
    }

    #[test]
    fn reasoning_name_match_uses_marker_boundaries() {
        assert!(model_id_requests_reasoning_summary("gpt-6.1-sol"));
        assert!(model_id_requests_reasoning_summary("o1-preview"));
        assert!(!model_id_requests_reasoning_summary("foo1"));
        assert!(!model_id_requests_reasoning_summary("plain-chat"));
    }

    #[test]
    fn gemini_cache_read_is_kept_when_the_openai_cached_field_is_zero() {
        let usage = responses_usage(&json!({
            "input_tokens": 10547,
            "output_tokens": 460,
            "total_tokens": 251007,
            "cache_read_input_tokens": 240000,
            "input_tokens_details": { "cached_tokens": 0 }
        }));
        assert_eq!(usage.input_tokens, Some(10547));
        assert_eq!(usage.cache_read_tokens, Some(240000));
        assert_eq!(usage.context_input_tokens, Some(250547));
    }

    #[test]
    fn openai_cached_tokens_stay_inside_the_reported_input() {
        let usage = responses_usage(&json!({
            "input_tokens": 250547,
            "output_tokens": 460,
            "total_tokens": 251007,
            "input_tokens_details": { "cached_tokens": 240000 }
        }));
        assert_eq!(usage.cache_read_tokens, Some(240000));
        assert_eq!(usage.context_input_tokens, Some(250547));
    }

    #[test]
    fn a_zero_input_count_does_not_hide_prompt_tokens() {
        let usage = responses_usage(&json!({
            "input_tokens": 0,
            "output_tokens": 0,
            "prompt_tokens": 173951,
            "completion_tokens": 80,
            "total_tokens": 174031
        }));
        assert_eq!(usage.input_tokens, Some(173951));
        assert_eq!(usage.output_tokens, Some(80));
        assert_eq!(usage.context_input_tokens, Some(173951));
    }

    #[test]
    fn responses_usage_leaves_cache_write_empty_when_unreported() {
        let usage = responses_usage(&json!({
            "input_tokens": 51295,
            "output_tokens": 26,
            "input_tokens_details": { "cached_tokens": 0 }
        }));

        assert_eq!(usage.cache_read_tokens, Some(0));
        assert!(usage.cache_write_tokens.is_none());
    }

    #[test]
    fn apply_model_requests_summary_for_gemini_without_effort() {
        let mut model = ModelSpec::new("gemini-4-argon");
        model.reasoning.enabled = false;
        model.reasoning.effort = None;
        let mut body = json!({});
        apply_model(&mut body, &model, None).unwrap();
        assert_eq!(body["reasoning"], json!({ "summary": "auto" }));
        assert!(body["reasoning"].get("effort").is_none());
    }

    #[test]
    fn apply_model_omits_reasoning_for_plain_chat() {
        let mut model = ModelSpec::new("plain-chat");
        model.reasoning.enabled = false;
        model.reasoning.effort = None;
        let mut body = json!({});
        apply_model(&mut body, &model, None).unwrap();
        assert!(body.get("reasoning").is_none());
    }

    #[test]
    fn message_thinking_field_is_separate_from_the_reply() {
        let item = json!({
            "type": "message",
            "content": [
                {"type": "thinking", "thinking": "先确认用户在打招呼"},
                {"type": "output_text", "text": "你好！"}
            ]
        });
        assert_eq!(reasoning_visible_text(&item), "先确认用户在打招呼");
        assert_eq!(response_item_text(&item).as_deref(), Some("你好！"));
    }

    #[test]
    fn reasoning_visible_text_reads_summary_text() {
        let item = json!({
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "why"}]
        });
        assert_eq!(reasoning_visible_text(&item), "why");
    }

    #[test]
    fn argument_shape_records_field_names_without_values() {
        let value = json!({
            "type": "function_call",
            "name": "Grep",
            "arguments": {"pattern": "secret-pattern", "path": "/secret/file.py"},
            "parsed_arguments": "{}"
        });
        let shape = argument_field_shapes(&value);
        assert!(shape.contains("arguments=object keys=path,pattern"));
        assert!(shape.contains("parsed_arguments=empty_object"));
        assert!(!shape.contains("secret"));
        assert!(!shape.contains("file.py"));
        assert_eq!(string_argument_shape(""), "empty_string");
        assert_eq!(string_argument_shape("{}"), "empty_object");
        assert_eq!(string_argument_shape("not-json"), "string len=8");
    }

    #[test]
    fn reasoning_replay_projects_response_items_to_valid_input_items() {
        let messages = [ProjectedMessage {
            message_id: "assistant-1".into(),
            role: Role::Assistant,
            content: ProjectedContent::Assistant {
                text: String::new(),
                thinking: String::new(),
                replay_state: Some(ProviderReplayState {
                    provider_kind: "openai_responses".into(),
                    value: json!({
                        "items": [{
                            "type": "reasoning",
                            "id": "item-1",
                            "status": "completed",
                            "summary": [{"type": "summary_text", "text": "why"}],
                            "content": [],
                            "encrypted_content": "opaque",
                            "output_only": true
                        }]
                    }),
                }),
                calls: Vec::new(),
            },
        }];

        assert_eq!(
            responses_input(&messages).unwrap(),
            vec![json!({
                "type": "reasoning",
                "id": "item-1",
                "summary": [{"type": "summary_text", "text": "why"}],
                "content": [],
                "encrypted_content": "opaque"
            })]
        );
    }

    #[test]
    fn unsigned_reasoning_is_not_sent_back() {
        let messages = [ProjectedMessage {
            message_id: "assistant-1".into(),
            role: Role::Assistant,
            content: ProjectedContent::Assistant {
                text: "done".into(),
                thinking: String::new(),
                replay_state: Some(ProviderReplayState {
                    provider_kind: "openai_responses".into(),
                    value: json!({
                        "items": [
                            {"type": "reasoning", "summary": "why"},
                            {"type": "reasoning", "signature": "opaque-signature", "summary": []}
                        ]
                    }),
                }),
                calls: Vec::new(),
            },
        }];
        let input = responses_input(&messages).unwrap();
        assert_eq!(input.len(), 2);
        assert_eq!(input[0]["signature"], "opaque-signature");
        assert!(input[0].get("encrypted_content").is_none());
        assert_eq!(input[1]["type"], "message");
    }
}
