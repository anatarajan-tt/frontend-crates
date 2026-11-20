// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GLM-4.7 schema repair: one test per way the parser emits valid JSON that
//! fails the tool's JSON Schema (Draft 7), before and after repair, checked with
//! an independent Draft 7 validator (the `jsonschema` crate).

use std::sync::Mutex;

use dynamo_parsers::tool_calling::ToolDefinition;
use dynamo_parsers::tool_calling::config::Glm47ParserConfig;
use dynamo_parsers::tool_calling::schema_repair::{
    self, ErrorClass, METRIC_EMITTED, METRIC_INVALID, METRIC_REPAIRS, Mode, Outcome, RepairKind,
    SchemaStatus, draft7,
};
use dynamo_parsers::tool_calling::xml::try_tool_call_parse_glm47;
use serde_json::{Value, json};

/// Independent Draft 7 verdict. `format` is not asserted (see the report).
fn oracle_valid(schema: &Value, instance: &Value) -> bool {
    jsonschema::options()
        .with_draft(jsonschema::Draft::Draft7)
        .should_validate_formats(false)
        .build(schema)
        .expect("test schema must compile")
        .is_valid(instance)
}

fn wire(name: &str, pairs: &[(&str, &str)]) -> String {
    let mut out = format!("<tool_call>{name}");
    for (key, value) in pairs {
        out.push_str(&format!(
            "<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"
        ));
    }
    out.push_str("</tool_call>");
    out
}

fn tool(parameters: Value) -> Vec<ToolDefinition> {
    vec![ToolDefinition {
        name: "t".into(),
        parameters: Some(parameters),
        strict: None,
    }]
}

struct Parsed {
    text: String,
    value: Value,
    outcome: Option<Outcome>,
}

fn parse(mode: Mode, tools: &[ToolDefinition], message: &str) -> Parsed {
    let (calls, _) = schema_repair::with_mode(mode, || {
        try_tool_call_parse_glm47(message, &Glm47ParserConfig::default(), Some(tools)).unwrap()
    });
    assert_eq!(calls.len(), 1, "expected one call");
    let text = calls[0].function.arguments.clone();
    Parsed {
        value: serde_json::from_str(&text).expect("arguments are always valid JSON"),
        outcome: schema_repair::pending_outcome(&calls[0].id),
        text,
    }
}

fn object(properties: Value, required: &[&str]) -> Value {
    json!({"type": "object", "properties": properties, "required": required})
}

/// A failure mode the repair fixes: today's output fails Draft 7, the repaired
/// output passes and equals `after`, and `observe` reports it without changing it.
fn fixed(parameters: Value, message: &str, before: Value, after: Value, kind: RepairKind) {
    let tools = tool(parameters.clone());
    let off = parse(Mode::Off, &tools, message);
    assert_eq!(off.value, before, "today's output");
    assert!(off.outcome.is_none(), "mode off registers nothing");
    assert!(
        !oracle_valid(&parameters, &off.value),
        "today's output must fail Draft 7: {}",
        off.text
    );

    let observed = parse(Mode::Observe, &tools, message);
    assert_eq!(observed.text, off.text, "observe never changes arguments");
    let outcome = observed.outcome.expect("observe registers an outcome");
    assert!(
        matches!(
            outcome.status,
            SchemaStatus::Invalid {
                repairable: true,
                ..
            }
        ),
        "observe: {outcome:?}"
    );

    let repaired = parse(Mode::Repair, &tools, message);
    assert_eq!(repaired.value, after, "repaired output: {}", repaired.text);
    assert!(
        oracle_valid(&parameters, &repaired.value),
        "repaired output must pass Draft 7: {}",
        repaired.text
    );
    let outcome = repaired.outcome.expect("repair registers an outcome");
    assert_eq!(outcome.status, SchemaStatus::Repaired);
    assert!(outcome.kinds.contains(kind), "kinds: {outcome:?}");
}

/// A failure mode the repair must leave alone: output identical in every mode.
fn unfixed(parameters: Value, message: &str, emitted: Value, class: ErrorClass) {
    let tools = tool(parameters.clone());
    let off = parse(Mode::Off, &tools, message);
    assert_eq!(off.value, emitted);
    assert!(!oracle_valid(&parameters, &off.value));
    for mode in [Mode::Observe, Mode::Repair, Mode::RepairDropExtra] {
        let parsed = parse(mode, &tools, message);
        assert_eq!(parsed.text, off.text, "{mode:?} must not change the output");
        assert_eq!(
            parsed.outcome.unwrap().status,
            SchemaStatus::Invalid {
                class,
                repairable: false
            },
            "{mode:?}"
        );
    }
}

// --- scalars ---------------------------------------------------------------

#[test]
fn integer_written_with_a_fraction_or_exponent() {
    let schema = object(json!({"n": {"type": "integer"}}), &["n"]);
    fixed(
        schema.clone(),
        &wire("t", &[("n", "5.0")]),
        json!({"n": "5.0"}),
        json!({"n": 5}),
        RepairKind::ScalarCoerced,
    );
    fixed(
        schema,
        &wire("t", &[("n", "1e3")]),
        json!({"n": "1e3"}),
        json!({"n": 1000}),
        RepairKind::ScalarCoerced,
    );
}

#[test]
fn integer_that_is_not_a_number_stays_invalid() {
    unfixed(
        object(json!({"n": {"type": "integer"}}), &["n"]),
        &wire("t", &[("n", "ten")]),
        json!({"n": "ten"}),
        ErrorClass::Type,
    );
    unfixed(
        object(json!({"n": {"type": "integer"}}), &["n"]),
        &wire("t", &[("n", "5.5")]),
        json!({"n": "5.5"}),
        ErrorClass::Type,
    );
}

#[test]
fn boolean_written_as_on_off() {
    fixed(
        object(json!({"b": {"type": "boolean"}}), &["b"]),
        &wire("t", &[("b", "off")]),
        json!({"b": "off"}),
        json!({"b": false}),
        RepairKind::ScalarCoerced,
    );
}

#[test]
fn integer_enum_written_with_a_fraction() {
    fixed(
        object(json!({"n": {"type": "integer", "enum": [1, 2, 3]}}), &["n"]),
        &wire("t", &[("n", "2.0")]),
        json!({"n": "2.0"}),
        json!({"n": 2}),
        RepairKind::EnumNormalized,
    );
}

#[test]
fn number_outside_its_range_stays_invalid() {
    unfixed(
        object(json!({"n": {"type": "integer", "minimum": 1}}), &["n"]),
        &wire("t", &[("n", "0")]),
        json!({"n": 0}),
        ErrorClass::NumberRange,
    );
}

// --- null and empty --------------------------------------------------------

#[test]
fn null_for_an_optional_non_nullable_parameter_is_left_out() {
    let schema = object(
        json!({"path": {"type": "string"}, "limit": {"type": "integer"}}),
        &["path"],
    );
    fixed(
        schema.clone(),
        &wire("t", &[("path", "a.txt"), ("limit", "null")]),
        json!({"path": "a.txt", "limit": "null"}),
        json!({"path": "a.txt"}),
        RepairKind::DroppedEmptyOptional,
    );
    fixed(
        schema,
        &wire("t", &[("path", "a.txt"), ("limit", "None")]),
        json!({"path": "a.txt", "limit": "None"}),
        json!({"path": "a.txt"}),
        RepairKind::DroppedEmptyOptional,
    );
}

#[test]
fn empty_text_for_an_optional_typed_parameter_is_left_out() {
    let schema = object(
        json!({
            "path": {"type": "string"},
            "limit": {"type": "integer"},
            "flags": {"type": "array", "items": {"type": "integer"}},
            "opts": {"type": "object"}
        }),
        &["path"],
    );
    fixed(
        schema,
        &wire(
            "t",
            &[
                ("path", "a.txt"),
                ("limit", ""),
                ("flags", ""),
                ("opts", ""),
            ],
        ),
        json!({"path": "a.txt", "limit": "", "flags": [""], "opts": ""}),
        json!({"path": "a.txt"}),
        RepairKind::DroppedEmptyOptional,
    );
}

#[test]
fn null_for_a_required_non_nullable_parameter_stays_invalid() {
    unfixed(
        object(json!({"limit": {"type": "integer"}}), &["limit"]),
        &wire("t", &[("limit", "null")]),
        json!({"limit": "null"}),
        ErrorClass::Type,
    );
}

#[test]
fn empty_or_python_none_for_a_nullable_union_becomes_null() {
    let schema = object(json!({"limit": {"type": ["integer", "null"]}}), &["limit"]);
    fixed(
        schema.clone(),
        &wire("t", &[("limit", "")]),
        json!({"limit": ""}),
        json!({"limit": null}),
        RepairKind::NullCoerced,
    );
    fixed(
        schema,
        &wire("t", &[("limit", "None")]),
        json!({"limit": "None"}),
        json!({"limit": null}),
        RepairKind::NullCoerced,
    );
}

#[test]
fn openapi_nullable_is_not_draft7_null() {
    // The parser treats `nullable: true` as admitting null; Draft 7 has no such keyword.
    fixed(
        object(
            json!({"path": {"type": "string"}, "note": {"type": "string", "nullable": true}}),
            &["path"],
        ),
        &wire("t", &[("path", "a"), ("note", "null")]),
        json!({"path": "a", "note": null}),
        json!({"path": "a"}),
        RepairKind::DroppedEmptyOptional,
    );
}

// --- arrays ----------------------------------------------------------------

#[test]
fn comma_separated_numbers_for_an_integer_array() {
    fixed(
        object(
            json!({"ids": {"type": "array", "items": {"type": "integer"}}}),
            &["ids"],
        ),
        &wire("t", &[("ids", "1, 2, 3")]),
        json!({"ids": ["1", "2", "3"]}),
        json!({"ids": [1, 2, 3]}),
        RepairKind::ArraySplitCoerced,
    );
}

fn todo_schema() -> Value {
    object(
        json!({"todos": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "content": {"type": "string"},
                "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                "priority": {"type": "integer"}
            },
            "required": ["content", "status"],
            "additionalProperties": false
        }}}),
        &["todos"],
    )
}

#[test]
fn python_style_list_of_objects_is_comma_split_today() {
    fixed(
        todo_schema(),
        &wire(
            "t",
            &[(
                "todos",
                "[{'content': 'a, b', 'status': 'pending'}, {'content': 'c', 'status': 'completed', 'priority': 2,},]",
            )],
        ),
        json!({"todos": [
            "[{'content': 'a", "b'", "'status': 'pending'}", "{'content': 'c'",
            "'status': 'completed'", "'priority': 2", "}", "]"
        ]}),
        json!({"todos": [
            {"content": "a, b", "status": "pending"},
            {"content": "c", "status": "completed", "priority": 2}
        ]}),
        RepairKind::LenientJson,
    );
}

#[test]
fn double_encoded_array() {
    fixed(
        object(
            json!({"ids": {"type": "array", "items": {"type": "integer"}}}),
            &["ids"],
        ),
        &wire("t", &[("ids", r#""[1, 2]""#)]),
        json!({"ids": "[1, 2]"}),
        json!({"ids": [1, 2]}),
        RepairKind::DoubleEncoded,
    );
}

#[test]
fn code_fenced_array() {
    fixed(
        object(
            json!({"ids": {"type": "array", "items": {"type": "integer"}}}),
            &["ids"],
        ),
        &wire("t", &[("ids", "```json\n[1, 2]\n```")]),
        json!({"ids": ["```json\n[1", "2]\n```"]}),
        json!({"ids": [1, 2]}),
        RepairKind::JsonDecoded,
    );
}

#[test]
fn single_object_for_an_array_of_objects() {
    fixed(
        todo_schema(),
        &wire(
            "t",
            &[("todos", r#"{"content": "a", "status": "pending"}"#)],
        ),
        json!({"todos": {"content": "a", "status": "pending"}}),
        json!({"todos": [{"content": "a", "status": "pending"}]}),
        RepairKind::ArrayWrapped,
    );
}

#[test]
fn array_items_with_wrong_scalar_types_and_enum_case() {
    fixed(
        todo_schema(),
        &wire(
            "t",
            &[(
                "todos",
                r#"[{"content": "a", "status": "Pending", "priority": "1"}]"#,
            )],
        ),
        json!({"todos": [{"content": "a", "status": "Pending", "priority": "1"}]}),
        json!({"todos": [{"content": "a", "status": "pending", "priority": 1}]}),
        RepairKind::EnumNormalized,
    );
}

#[test]
fn truncated_array_json_stays_invalid() {
    // Unbalanced JSON is not completed: that would invent content.
    unfixed(
        todo_schema(),
        &wire(
            "t",
            &[("todos", r#"[{"content": "a", "status": "pending"}"#)],
        ),
        json!({"todos": [r#"[{"content": "a""#, r#""status": "pending"}"#]}),
        ErrorClass::Type,
    );
}

// --- objects ---------------------------------------------------------------

fn options_schema() -> Value {
    object(
        json!({"options": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer"},
                "recursive": {"type": "boolean"},
                "mode": {"enum": ["fast", "slow"]},
                "tag": {"type": "string"}
            },
            "required": ["limit"]
        }}),
        &["options"],
    )
}

#[test]
fn python_style_dict_stays_a_string_today() {
    fixed(
        options_schema(),
        &wire(
            "t",
            &[("options", "{'limit': 10, 'recursive': True, 'tag': None}")],
        ),
        json!({"options": "{'limit': 10, 'recursive': True, 'tag': None}"}),
        json!({"options": {"limit": 10, "recursive": true}}),
        RepairKind::LenientJson,
    );
}

#[test]
fn double_encoded_object() {
    fixed(
        options_schema(),
        &wire("t", &[("options", r#""{\"limit\": 10}""#)]),
        json!({"options": "{\"limit\": 10}"}),
        json!({"options": {"limit": 10}}),
        RepairKind::DoubleEncoded,
    );
}

#[test]
fn nested_members_are_not_coerced_today() {
    fixed(
        options_schema(),
        &wire(
            "t",
            &[(
                "options",
                r#"{"limit": "10", "recursive": "true", "mode": "FAST", "tag": 7}"#,
            )],
        ),
        json!({"options": {"limit": "10", "recursive": "true", "mode": "FAST", "tag": 7}}),
        json!({"options": {"limit": 10, "recursive": true, "mode": "fast", "tag": "7"}}),
        RepairKind::Stringified,
    );
}

#[test]
fn object_schema_reached_through_a_ref_and_any_of() {
    let schema = json!({
        "type": "object",
        "definitions": {"range": {
            "type": "object",
            "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}},
            "required": ["start"]
        }},
        "properties": {"range": {"anyOf": [{"$ref": "#/definitions/range"}, {"type": "null"}]}},
        "required": ["range"]
    });
    fixed(
        schema,
        &wire("t", &[("range", r#"{"start": "3", "end": "9.0"}"#)]),
        json!({"range": {"start": "3", "end": "9.0"}}),
        json!({"range": {"start": 3, "end": 9}}),
        RepairKind::ScalarCoerced,
    );
}

// --- enums and strings -----------------------------------------------------

#[test]
fn enum_member_with_wrong_case_quotes_or_padding() {
    let schema = object(
        json!({"method": {"type": "string", "enum": ["GET", "POST"]}}),
        &["method"],
    );
    for raw in ["get", "\"GET\"", " GET\n", "'post'"] {
        let expected = if raw.to_ascii_lowercase().contains("get") {
            "GET"
        } else {
            "POST"
        };
        let today = parse(
            Mode::Off,
            &tool(schema.clone()),
            &wire("t", &[("method", raw)]),
        )
        .value;
        fixed(
            schema.clone(),
            &wire("t", &[("method", raw)]),
            today,
            json!({"method": expected}),
            RepairKind::EnumNormalized,
        );
    }
}

#[test]
fn enum_value_matching_no_member_stays_invalid() {
    unfixed(
        object(
            json!({"method": {"type": "string", "enum": ["GET", "POST"]}}),
            &["method"],
        ),
        &wire("t", &[("method", "FETCH")]),
        json!({"method": "FETCH"}),
        ErrorClass::Enum,
    );
    // Two members differ only by case: no unique match.
    unfixed(
        object(json!({"unit": {"enum": ["on", "ON"]}}), &["unit"]),
        &wire("t", &[("unit", "On")]),
        json!({"unit": "On"}),
        ErrorClass::Enum,
    );
}

#[test]
fn string_values_are_never_converted() {
    // Valid as parsed, so no mode may change a byte, whatever the text looks like.
    let schema = object(
        json!({"a": {"type": "string"}, "b": {"type": "string"}, "c": {"type": "string"}, "d": {"type": "string"}}),
        &["a"],
    );
    let message = wire(
        "t",
        &[
            ("a", "123"),
            ("b", "{\"k\": [1, 2]}"),
            ("c", "null"),
            ("d", "  padded\n"),
        ],
    );
    let off = parse(Mode::Off, &tool(schema.clone()), &message);
    assert_eq!(
        off.value,
        json!({"a": "123", "b": "{\"k\": [1, 2]}", "c": "null", "d": "  padded\n"})
    );
    assert!(oracle_valid(&schema, &off.value));
    for mode in [Mode::Observe, Mode::Repair, Mode::RepairDropExtra] {
        let parsed = parse(mode, &tool(schema.clone()), &message);
        assert_eq!(parsed.text, off.text);
        assert_eq!(parsed.outcome.unwrap().status, SchemaStatus::Valid);
    }
}

#[test]
fn string_constraints_stay_invalid() {
    unfixed(
        object(
            json!({"id": {"type": "string", "pattern": "^[a-z]+$", "maxLength": 4}}),
            &["id"],
        ),
        &wire("t", &[("id", "ABC")]),
        json!({"id": "ABC"}),
        ErrorClass::StringConstraint,
    );
}

// --- structure of the call -------------------------------------------------

#[test]
fn whitespace_between_key_and_value_markers_drops_the_pair_today() {
    let schema = object(
        json!({"path": {"type": "string"}, "limit": {"type": "integer"}}),
        &["path", "limit"],
    );
    let message = "<tool_call>t\n<arg_key>path</arg_key>\n<arg_value>a.txt</arg_value>\n<arg_key>limit</arg_key>\n<arg_value>5</arg_value>\n</tool_call>";
    fixed(
        schema,
        message,
        json!({}),
        json!({"path": "a.txt", "limit": 5}),
        RepairKind::PairRecovered,
    );
}

#[test]
fn missing_required_argument_is_never_invented() {
    unfixed(
        object(
            json!({"path": {"type": "string"}, "limit": {"type": "integer"}}),
            &["path", "limit"],
        ),
        &wire("t", &[("path", "a.txt")]),
        json!({"path": "a.txt"}),
        ErrorClass::Required,
    );
}

#[test]
fn extra_argument_is_dropped_only_in_drop_extra_mode() {
    let mut schema = object(json!({"path": {"type": "string"}}), &["path"]);
    schema["additionalProperties"] = json!(false);
    let tools = tool(schema.clone());
    let message = wire("t", &[("path", "a.txt"), ("explanation", "reading it")]);
    let off = parse(Mode::Off, &tools, &message);
    assert_eq!(
        off.value,
        json!({"path": "a.txt", "explanation": "reading it"})
    );
    assert!(!oracle_valid(&schema, &off.value));

    for mode in [Mode::Observe, Mode::Repair] {
        let parsed = parse(mode, &tools, &message);
        assert_eq!(parsed.text, off.text, "{mode:?}");
        assert_eq!(
            parsed.outcome.unwrap().status,
            SchemaStatus::Invalid {
                class: ErrorClass::AdditionalProperties,
                repairable: false
            }
        );
    }
    let dropped = parse(Mode::RepairDropExtra, &tools, &message);
    assert_eq!(dropped.value, json!({"path": "a.txt"}));
    assert!(oracle_valid(&schema, &dropped.value));
    let outcome = dropped.outcome.unwrap();
    assert_eq!(outcome.status, SchemaStatus::Repaired);
    assert!(outcome.kinds.contains(RepairKind::DroppedExtra));
}

#[test]
fn misnamed_required_argument_is_not_dropped_into_a_valid_looking_call() {
    // `file` instead of `path`: dropping the extra key leaves `path` missing, so
    // the repair is rejected and the original is emitted.
    let mut schema = object(json!({"path": {"type": "string"}}), &["path"]);
    schema["additionalProperties"] = json!(false);
    let tools = tool(schema);
    let message = wire("t", &[("file", "a.txt")]);
    let off = parse(Mode::Off, &tools, &message);
    let parsed = parse(Mode::RepairDropExtra, &tools, &message);
    assert_eq!(parsed.text, off.text);
    assert!(matches!(
        parsed.outcome.unwrap().status,
        SchemaStatus::Invalid {
            repairable: false,
            ..
        }
    ));
}

#[test]
fn duplicate_keys_keep_the_last_value_in_every_mode() {
    let schema = object(json!({"n": {"type": "integer"}}), &["n"]);
    let message = wire("t", &[("n", "1"), ("n", "2.0")]);
    assert_eq!(
        parse(Mode::Off, &tool(schema.clone()), &message).value,
        json!({"n": "2.0"})
    );
    assert_eq!(
        parse(Mode::Repair, &tool(schema), &message).value,
        json!({"n": 2})
    );
}

#[test]
fn one_unrepairable_argument_leaves_the_whole_call_as_parsed() {
    let schema = object(
        json!({"n": {"type": "integer"}, "m": {"type": "integer"}}),
        &["n", "m"],
    );
    let tools = tool(schema);
    let message = wire("t", &[("n", "5.0"), ("m", "many")]);
    let off = parse(Mode::Off, &tools, &message);
    let repaired = parse(Mode::Repair, &tools, &message);
    assert_eq!(repaired.text, off.text);
    assert_eq!(off.value, json!({"n": "5.0", "m": "many"}));
}

#[test]
fn key_order_and_untouched_values_are_preserved() {
    let schema = object(
        json!({"big": {"type": "integer"}, "n": {"type": "integer"}, "s": {"type": "string"}}),
        &["n"],
    );
    let message = wire(
        "t",
        &[
            ("s", "x"),
            ("big", "123456789012345678901234567890"),
            ("n", "4.0"),
        ],
    );
    let repaired = parse(Mode::Repair, &tool(schema), &message);
    assert_eq!(
        repaired.text,
        r#"{"s":"x","big":123456789012345678901234567890,"n":4}"#
    );
}

#[test]
fn tools_without_a_schema_and_unsupported_schemas_are_unchecked() {
    let no_schema = vec![ToolDefinition {
        name: "t".into(),
        parameters: None,
        strict: None,
    }];
    let message = wire("t", &[("n", "5.0")]);
    let parsed = parse(Mode::Repair, &no_schema, &message);
    assert_eq!(parsed.outcome.unwrap().status, SchemaStatus::Unchecked);

    let remote = object(
        json!({"n": {"$ref": "https://example.com/schema.json"}}),
        &["n"],
    );
    let off = parse(Mode::Off, &tool(remote.clone()), &message);
    let parsed = parse(Mode::Repair, &tool(remote), &message);
    assert_eq!(parsed.text, off.text);
    assert_eq!(parsed.outcome.unwrap().status, SchemaStatus::Unchecked);
}

#[test]
fn mode_values_parse_and_default_to_off() {
    for (text, mode) in [
        ("", Mode::Off),
        ("0", Mode::Off),
        ("off", Mode::Off),
        ("nonsense", Mode::Off),
        ("observe", Mode::Observe),
        ("1", Mode::Repair),
        ("repair", Mode::Repair),
        (" Repair ", Mode::Repair),
        ("repair+drop_extra", Mode::RepairDropExtra),
    ] {
        assert_eq!(Mode::parse(text), mode, "{text:?}");
    }
    // This test binary never sets the variable or the process-wide mode.
    assert_eq!(schema_repair::mode(), Mode::Off);
}

// --- counters --------------------------------------------------------------

static COUNTER_LOCK: Mutex<()> = Mutex::new(());

fn counter(name: &str, label: (&str, &str), also: Option<(&str, &str)>) -> u64 {
    schema_repair::snapshot()
        .into_iter()
        .filter(|sample| sample.name == name)
        .filter(|sample| sample.labels.contains(&label))
        .filter(|sample| also.is_none_or(|also| sample.labels.contains(&also)))
        .map(|sample| sample.value)
        .sum()
}

#[test]
fn counters_follow_emitted_calls_not_parses() {
    let _guard = COUNTER_LOCK.lock().unwrap();
    let schema = object(
        json!({"n": {"type": "integer"}, "m": {"type": "integer"}}),
        &["n"],
    );
    let tools = tool(schema);
    let emitted = |status| counter(METRIC_EMITTED, ("schema", status), None);
    let before = (
        emitted("valid"),
        emitted("repaired"),
        emitted("invalid"),
        emitted("invalid_repairable"),
        counter(
            METRIC_REPAIRS,
            ("kind", "scalar_coerced"),
            Some(("applied", "true")),
        ),
        counter(
            METRIC_REPAIRS,
            ("kind", "scalar_coerced"),
            Some(("applied", "false")),
        ),
        counter(METRIC_INVALID, ("error_class", "type"), None),
    );

    let emit = |mode, message: &str| {
        let (calls, _) = schema_repair::with_mode(mode, || {
            try_tool_call_parse_glm47(message, &Glm47ParserConfig::default(), Some(&tools)).unwrap()
        });
        calls[0].id.clone()
    };
    // Parsed twice, emitted once: one count.
    let _reparsed = emit(Mode::Repair, &wire("t", &[("n", "5.0")]));
    let repaired = emit(Mode::Repair, &wire("t", &[("n", "5.0")]));
    schema_repair::record_emitted(&repaired);
    schema_repair::record_emitted(&repaired);
    let valid = emit(Mode::Repair, &wire("t", &[("n", "5")]));
    schema_repair::record_emitted(&valid);
    let invalid = emit(Mode::Repair, &wire("t", &[("n", "five")]));
    schema_repair::record_emitted(&invalid);
    let observed = emit(Mode::Observe, &wire("t", &[("n", "5.0")]));
    schema_repair::record_emitted(&observed);
    // Mode off registers nothing, so nothing is counted.
    let off = emit(Mode::Off, &wire("t", &[("n", "5.0")]));
    schema_repair::record_emitted(&off);

    assert_eq!(emitted("valid") - before.0, 1);
    assert_eq!(emitted("repaired") - before.1, 1);
    assert_eq!(emitted("invalid") - before.2, 1);
    assert_eq!(emitted("invalid_repairable") - before.3, 1);
    assert_eq!(
        counter(
            METRIC_REPAIRS,
            ("kind", "scalar_coerced"),
            Some(("applied", "true"))
        ) - before.4,
        1
    );
    assert_eq!(
        counter(
            METRIC_REPAIRS,
            ("kind", "scalar_coerced"),
            Some(("applied", "false"))
        ) - before.5,
        1
    );
    assert_eq!(
        counter(METRIC_INVALID, ("error_class", "type"), None) - before.6,
        2
    );

    let text = schema_repair::render_prometheus_text();
    assert!(text.contains("# TYPE dynamo_frontend_tool_calls_emitted_total counter"));
    assert!(text.contains(
        "dynamo_frontend_tool_call_repairs_total{parser=\"glm47\",kind=\"scalar_coerced\",applied=\"true\"}"
    ));
    assert!(text.contains(
        "dynamo_frontend_tool_call_schema_invalid_total{parser=\"glm47\",error_class=\"required\"}"
    ));
}

// --- the in-crate validator against the independent one ---------------------

#[test]
fn in_crate_validator_agrees_with_the_draft7_oracle() {
    let schemas = [
        json!({"type": "integer", "minimum": 1, "maximum": 10, "multipleOf": 2}),
        json!({"type": ["string", "null"], "minLength": 2, "maxLength": 4, "pattern": "^a"}),
        json!({"enum": [1, "a", null, [1], {"k": 1.0}]}),
        json!({"const": 2}),
        json!({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3, "uniqueItems": true}),
        json!({"type": "array", "items": [{"type": "integer"}, {"type": "string"}], "additionalItems": false}),
        json!({"type": "array", "contains": {"const": "x"}}),
        json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": false}),
        json!({"type": "object", "patternProperties": {"^x_": {"type": "boolean"}}, "additionalProperties": {"type": "string"}, "minProperties": 1, "maxProperties": 2}),
        json!({"type": "object", "propertyNames": {"pattern": "^[a-z]+$"}, "dependencies": {"a": ["b"], "c": {"required": ["d"]}}}),
        json!({"anyOf": [{"type": "integer"}, {"type": "string", "maxLength": 1}]}),
        json!({"oneOf": [{"type": "number"}, {"type": "integer"}]}),
        json!({"allOf": [{"type": "integer"}, {"minimum": 3}], "not": {"const": 5}}),
        json!({"if": {"type": "string"}, "then": {"minLength": 2}, "else": {"type": "integer"}}),
        json!({"definitions": {"n": {"type": "integer"}}, "type": "object", "properties": {"a": {"$ref": "#/definitions/n", "type": "string"}}}),
        json!({"exclusiveMinimum": 0, "exclusiveMaximum": 1.5}),
        json!({"type": "string", "nullable": true}),
        json!(true),
        json!(false),
    ];
    let instances = [
        json!(null),
        json!(true),
        json!(0),
        json!(1),
        json!(1.0),
        json!(1.5),
        json!(2),
        json!(4),
        json!(5),
        json!(12),
        json!(""),
        json!("a"),
        json!("ab"),
        json!("abcde"),
        json!("x"),
        json!([]),
        json!([1]),
        json!([1, 1]),
        json!([1, "a"]),
        json!([1, "a", 2]),
        json!(["x"]),
        json!([1, 2, 3, 4]),
        json!({}),
        json!({"a": 1}),
        json!({"a": "1"}),
        json!({"a": 1, "b": 2}),
        json!({"x_1": true}),
        json!({"x_1": 1}),
        json!({"k": 1}),
        json!({"k": "v"}),
        json!({"c": 1}),
        json!({"c": 1, "d": 2}),
        json!({"A": 1}),
        json!({"a": 1, "b": 2, "c": 3}),
    ];
    let mut compared = 0;
    for schema in &schemas {
        for instance in &instances {
            let expected = oracle_valid(schema, instance);
            match draft7::validate(schema, schema, instance) {
                draft7::Verdict::Valid => assert!(expected, "{schema} accepts {instance}?"),
                draft7::Verdict::Invalid(_) => assert!(!expected, "{schema} rejects {instance}?"),
                draft7::Verdict::Unknown => panic!("{schema} unknown for {instance}"),
            }
            compared += 1;
        }
    }
    assert_eq!(compared, schemas.len() * instances.len());
}
