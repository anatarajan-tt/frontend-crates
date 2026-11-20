// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GLM-4.7 schema repair through the streaming jail: the repaired arguments do
//! not depend on where the backend splits its chunks, and the counters move
//! once per emitted call.
//!
//! The mode is process-wide here (the jail runs across awaits), so every test
//! holds one lock and sets the mode it needs.

use std::collections::BTreeMap;

use dynamo_parsers::tool_calling::ToolDefinition;
use dynamo_parsers::tool_calling::jail::{Annotated, apply_tool_calling_jail};
use dynamo_parsers::tool_calling::schema_repair::{
    self, METRIC_EMITTED, METRIC_INVALID, METRIC_REPAIRS, Mode,
};
use dynamo_protocols::types::{
    ChatCompletionMessageContent, ChatCompletionToolChoiceOption,
    CreateChatCompletionStreamResponse, FinishReason,
};
use futures::{StreamExt, stream};
use serde_json::{Value, json};

static MODE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn chunk(
    text: &str,
    finish: Option<FinishReason>,
) -> Annotated<CreateChatCompletionStreamResponse> {
    Annotated {
        data: Some(
            serde_json::from_value(json!({
                "id": "synthetic", "object": "chat.completion.chunk", "created": 0,
                "model": "synthetic", "choices": [{
                    "index": 0, "delta": {"content": text}, "finish_reason": finish
                }]
            }))
            .unwrap(),
        ),
        id: None,
        event: None,
        comment: None,
        error: None,
    }
}

fn tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "read".into(),
            parameters: Some(json!({
                "type": "object", "additionalProperties": false, "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer"},
                    "follow": {"type": "boolean"}
                }
            })),
            strict: None,
        },
        ToolDefinition {
            name: "todo".into(),
            parameters: Some(json!({
                "type": "object", "required": ["items"],
                "properties": {"items": {"type": "array", "items": {
                    "type": "object", "required": ["text", "state"],
                    "properties": {
                        "text": {"type": "string"},
                        "state": {"enum": ["open", "done"]},
                        "rank": {"type": "integer"}
                    }
                }}}
            })),
            strict: None,
        },
    ]
}

#[derive(Debug, PartialEq)]
struct Streamed {
    /// (name, arguments) per call, in index order.
    calls: Vec<(String, String)>,
    /// Number of deltas that carried argument text, per call.
    argument_deltas: Vec<usize>,
    text: String,
    finishes: Vec<FinishReason>,
}

/// Feed `wire` to the jail split every `width` characters.
async fn run(wire: &str, width: usize) -> Streamed {
    let mut input: Vec<_> = wire
        .chars()
        .collect::<Vec<_>>()
        .chunks(width)
        .map(|part| chunk(&part.iter().collect::<String>(), None))
        .collect();
    input.push(chunk("", Some(FinishReason::Stop)));
    let output: Vec<_> = apply_tool_calling_jail(
        Some("glm47".into()),
        Some(ChatCompletionToolChoiceOption::Auto),
        Some(tools()),
        false,
        stream::iter(input),
    )
    .collect()
    .await;

    let mut names = BTreeMap::<u32, String>::new();
    let mut arguments = BTreeMap::<u32, String>::new();
    let mut deltas = BTreeMap::<u32, usize>::new();
    let mut text = String::new();
    let mut finishes = Vec::new();
    for frame in output {
        for choice in frame.data.unwrap().choices {
            if let Some(ChatCompletionMessageContent::Text(content)) = choice.delta.content {
                text.push_str(&content);
            }
            for call in choice.delta.tool_calls.into_iter().flatten() {
                let function = call.function.unwrap();
                if let Some(name) = function.name {
                    assert!(names.insert(call.index, name).is_none(), "duplicate opener");
                }
                if let Some(fragment) = function.arguments.filter(|f| !f.is_empty()) {
                    arguments.entry(call.index).or_default().push_str(&fragment);
                    *deltas.entry(call.index).or_default() += 1;
                }
            }
            finishes.extend(choice.finish_reason);
        }
    }
    Streamed {
        calls: names
            .iter()
            .map(|(index, name)| {
                (
                    name.clone(),
                    arguments.get(index).cloned().unwrap_or_default(),
                )
            })
            .collect(),
        argument_deltas: names
            .keys()
            .map(|index| deltas.get(index).copied().unwrap_or(0))
            .collect(),
        text,
        finishes,
    }
}

fn counter(name: &str, label: (&str, &str)) -> u64 {
    schema_repair::snapshot()
        .into_iter()
        .filter(|sample| sample.name == name && sample.labels.contains(&label))
        .map(|sample| sample.value)
        .sum()
}

fn emitted() -> [u64; 5] {
    [
        "valid",
        "repaired",
        "invalid",
        "invalid_repairable",
        "unchecked",
    ]
    .map(|status| counter(METRIC_EMITTED, ("schema", status)))
}

fn delta(after: [u64; 5], before: [u64; 5]) -> [u64; 5] {
    std::array::from_fn(|index| after[index] - before[index])
}

const WIDTHS: [usize; 9] = [1, 2, 3, 5, 8, 13, 21, 64, 4096];

// One call whose value must be repaired, with prose before it. The widths put
// chunk boundaries inside the markers, the key, and the value.
const ONE_CALL: &str = "Reading it. <tool_call>read<arg_key>path</arg_key><arg_value>src/main.rs</arg_value><arg_key>limit</arg_key><arg_value>200.0</arg_value><arg_key>follow</arg_key><arg_value>off</arg_value></tool_call>";

#[tokio::test]
async fn repaired_arguments_do_not_depend_on_chunk_boundaries() {
    let _guard = MODE_LOCK.lock().await;
    schema_repair::set_mode(Mode::Repair);
    let before = emitted();
    let repairs_before = counter(METRIC_REPAIRS, ("kind", "scalar_coerced"));
    for width in WIDTHS {
        let streamed = run(ONE_CALL, width).await;
        assert_eq!(
            streamed.calls,
            [(
                "read".to_string(),
                r#"{"path":"src/main.rs","limit":200,"follow":false}"#.to_string()
            )],
            "width={width}"
        );
        // The jail emits the arguments whole: a value is never split across deltas.
        assert_eq!(streamed.argument_deltas, [1], "width={width}");
        assert_eq!(streamed.text, "Reading it. ", "width={width}");
        assert_eq!(
            streamed.finishes,
            [FinishReason::ToolCalls],
            "width={width}"
        );
    }
    // One count per emitted call, however many times the jail parsed the text.
    assert_eq!(delta(emitted(), before), [0, WIDTHS.len() as u64, 0, 0, 0]);
    assert_eq!(
        counter(METRIC_REPAIRS, ("kind", "scalar_coerced")) - repairs_before,
        WIDTHS.len() as u64
    );
}

#[tokio::test]
async fn mode_off_streams_todays_arguments_and_counts_nothing() {
    let _guard = MODE_LOCK.lock().await;
    schema_repair::set_mode(Mode::Off);
    let before = emitted();
    for width in WIDTHS {
        let streamed = run(ONE_CALL, width).await;
        assert_eq!(
            streamed.calls,
            [(
                "read".to_string(),
                r#"{"path":"src/main.rs","limit":"200.0","follow":"off"}"#.to_string()
            )],
            "width={width}"
        );
        assert_eq!(streamed.text, "Reading it. ");
        assert_eq!(streamed.finishes, [FinishReason::ToolCalls]);
    }
    assert_eq!(delta(emitted(), before), [0; 5]);
}

#[tokio::test]
async fn observe_mode_streams_todays_arguments_and_counts_them() {
    let _guard = MODE_LOCK.lock().await;
    schema_repair::set_mode(Mode::Observe);
    let before = emitted();
    let invalid_before = counter(METRIC_INVALID, ("error_class", "type"));
    let available_before = counter(METRIC_REPAIRS, ("applied", "false"));
    let applied_before = counter(METRIC_REPAIRS, ("applied", "true"));
    for width in [1, 7, 4096] {
        let streamed = run(ONE_CALL, width).await;
        assert_eq!(
            streamed.calls[0].1, r#"{"path":"src/main.rs","limit":"200.0","follow":"off"}"#,
            "width={width}"
        );
    }
    assert_eq!(delta(emitted(), before), [0, 0, 0, 3, 0]);
    assert_eq!(
        counter(METRIC_INVALID, ("error_class", "type")) - invalid_before,
        3
    );
    assert_eq!(
        counter(METRIC_REPAIRS, ("applied", "false")) - available_before,
        3
    );
    assert_eq!(
        counter(METRIC_REPAIRS, ("applied", "true")) - applied_before,
        0
    );
    schema_repair::set_mode(Mode::Off);
}

#[tokio::test]
async fn parallel_calls_are_repaired_and_counted_independently() {
    let _guard = MODE_LOCK.lock().await;
    schema_repair::set_mode(Mode::Repair);
    // 1: valid as written. 2: Python-style list with a wrong-case enum and a
    // string rank (repaired). 3: required `path` missing (emitted as parsed).
    // 4: a tool the request did not offer (dropped by the parser, not counted).
    let wire = concat!(
        "<tool_call>read<arg_key>path</arg_key><arg_value>a.rs</arg_value></tool_call>",
        "<tool_call>todo<arg_key>items</arg_key><arg_value>[{'text': 'ship, then rest', 'state': 'Open', 'rank': '2'},]</arg_value></tool_call>",
        "<tool_call>read<arg_key>limit</arg_key><arg_value>3.0</arg_value></tool_call>",
        "<tool_call>write<arg_key>path</arg_key><arg_value>b.rs</arg_value></tool_call>",
    );
    let before = emitted();
    let required_before = counter(METRIC_INVALID, ("error_class", "required"));
    let mut reference: Option<Streamed> = None;
    for width in WIDTHS {
        let streamed = run(wire, width).await;
        let parsed: Vec<(String, Value)> = streamed
            .calls
            .iter()
            .map(|(name, arguments)| (name.clone(), serde_json::from_str(arguments).unwrap()))
            .collect();
        assert_eq!(
            parsed,
            [
                ("read".to_string(), json!({"path": "a.rs"})),
                (
                    "todo".to_string(),
                    json!({"items": [{"text": "ship, then rest", "state": "open", "rank": 2}]})
                ),
                // Not repaired: `path` is missing and is never invented, so the
                // call is emitted exactly as today, `limit` still a string.
                ("read".to_string(), json!({"limit": "3.0"})),
            ],
            "width={width}"
        );
        assert_eq!(
            streamed.finishes,
            [FinishReason::ToolCalls],
            "width={width}"
        );
        match &reference {
            None => reference = Some(streamed),
            Some(reference) => assert_eq!(&streamed, reference, "width={width}"),
        }
    }
    let runs = WIDTHS.len() as u64;
    assert_eq!(delta(emitted(), before), [runs, runs, runs, 0, 0]);
    assert_eq!(
        counter(METRIC_INVALID, ("error_class", "required")) - required_before,
        runs
    );
    schema_repair::set_mode(Mode::Off);
}

#[tokio::test]
async fn pairs_separated_by_newlines_are_recovered_in_the_stream() {
    let _guard = MODE_LOCK.lock().await;
    let wire = "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>a.rs</arg_value>\n<arg_key>limit</arg_key>\n<arg_value>10</arg_value>\n</tool_call>";
    schema_repair::set_mode(Mode::Off);
    for width in [1, 9, 4096] {
        let streamed = run(wire, width).await;
        assert_eq!(
            streamed.calls,
            [("read".to_string(), "{}".to_string())],
            "width={width}"
        );
    }
    schema_repair::set_mode(Mode::Repair);
    for width in [1, 9, 4096] {
        let streamed = run(wire, width).await;
        assert_eq!(
            streamed.calls,
            [(
                "read".to_string(),
                r#"{"path":"a.rs","limit":10}"#.to_string()
            )],
            "width={width}"
        );
    }
    schema_repair::set_mode(Mode::Off);
}
