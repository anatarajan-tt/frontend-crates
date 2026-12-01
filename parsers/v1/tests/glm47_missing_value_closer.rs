// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GLM-4.7/5.x through the streaming jail: an argument whose closing `</arg_value>` the model dropped must not
//! swallow the next argument, at several chunk widths from one character to the whole text.

use dynamo_parsers::tool_calling::ToolDefinition;
use dynamo_parsers::tool_calling::jail::{Annotated, apply_tool_calling_jail};
use dynamo_protocols::types::{
    ChatCompletionToolChoiceOption, CreateChatCompletionStreamResponse, FinishReason,
};
use futures::{StreamExt, stream};

fn chunk(
    text: &str,
    finish: Option<FinishReason>,
) -> Annotated<CreateChatCompletionStreamResponse> {
    Annotated {
        data: Some(
            serde_json::from_value(serde_json::json!({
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

/// Streams `wire` in chunks of `width` characters and returns the one tool call's arguments as the client
/// reassembles them from the deltas.
async fn streamed_arguments(wire: &str, width: usize) -> serde_json::Value {
    let mut input: Vec<_> = wire
        .chars()
        .collect::<Vec<_>>()
        .chunks(width)
        .map(|part| chunk(&part.iter().collect::<String>(), None))
        .collect();
    input.push(chunk("", Some(FinishReason::Stop)));
    let tools = Some(vec![ToolDefinition {
        name: "t".into(),
        parameters: Some(serde_json::json!({
            "type": "object",
            "properties": {
                "todos": {"type": "array", "items": {"type": "object"}},
                "count": {"type": "integer"},
                "note": {"type": "string"},
                "opts": {"type": "object"}
            },
            "required": ["todos"]
        })),
        strict: None,
    }]);
    let output: Vec<_> = apply_tool_calling_jail(
        Some("glm47".into()),
        Some(ChatCompletionToolChoiceOption::Auto),
        tools,
        false,
        stream::iter(input),
    )
    .collect()
    .await;
    let mut names = Vec::new();
    let mut arguments = String::new();
    for frame in output {
        for choice in frame.data.unwrap().choices {
            for call in choice.delta.tool_calls.into_iter().flatten() {
                let function = call.function.unwrap();
                names.extend(function.name);
                arguments.push_str(function.arguments.as_deref().unwrap_or(""));
            }
        }
    }
    assert_eq!(names, ["t"], "width={width}");
    serde_json::from_str(&arguments).expect("arguments are JSON")
}

#[tokio::test]
async fn missing_value_closer_is_repaired_at_several_chunk_widths() {
    let cases = [
        (
            r#"<tool_call>t<arg_key>todos</arg_key><arg_value>[{"a":1}]<arg_key>opts</arg_key><arg_value>{"x":1}</arg_value></tool_call>"#,
            serde_json::json!({"todos": [{"a": 1}], "opts": {"x": 1}}),
        ),
        (
            r#"<tool_call>t<arg_key>todos</arg_key><arg_value>[{"a":1}]</arg_key><arg_key>opts</arg_key><arg_value>{"x":1}</arg_value></tool_call>"#,
            serde_json::json!({"todos": [{"a": 1}], "opts": {"x": 1}}),
        ),
        (
            r#"<tool_call>t<arg_key>todos</arg_key><arg_value>[]</arg_value><arg_key>count</arg_key><arg_value>5<arg_key>note</arg_key><arg_value>hi</arg_value></tool_call>"#,
            serde_json::json!({"todos": [], "count": 5, "note": "hi"}),
        ),
        // A properly closed string argument quoting a header: the caller's text, unchanged.
        (
            r#"<tool_call>t<arg_key>todos</arg_key><arg_value>[]</arg_value><arg_key>note</arg_key><arg_value>doc: <arg_key>count</arg_key><arg_value>2</arg_value></tool_call>"#,
            serde_json::json!({"todos": [], "note": "doc: <arg_key>count</arg_key><arg_value>2"}),
        ),
        // A literal header inside a JSON string, then a really missing closer.
        (
            r#"<tool_call>t<arg_key>todos</arg_key><arg_value>[{"s":"<arg_key>count</arg_key><arg_value>2"}]<arg_key>opts</arg_key><arg_value>{}</arg_value></tool_call>"#,
            serde_json::json!({"todos": [{"s": "<arg_key>count</arg_key><arg_value>2"}], "opts": {}}),
        ),
        // Well formed: unchanged.
        (
            r#"<tool_call>t<arg_key>todos</arg_key><arg_value>[{"a":1}]</arg_value><arg_key>opts</arg_key><arg_value>{"x":1}</arg_value></tool_call>"#,
            serde_json::json!({"todos": [{"a": 1}], "opts": {"x": 1}}),
        ),
    ];
    for (wire, expected) in cases {
        for width in [1, 3, 7, 16, 1024] {
            assert_eq!(
                streamed_arguments(wire, width).await,
                expected,
                "width={width} wire={wire}"
            );
        }
    }
}
