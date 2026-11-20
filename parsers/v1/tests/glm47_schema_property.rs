// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Property-style test of GLM-4.7 schema repair over realistic tool schemas.
//!
//! For each tool a deterministic generator builds schema-valid arguments, then
//! writes them to the GLM wire format the way a model gets them wrong (integers
//! as `5.0`, Python literals, double encoding, strings for nested scalars, enum
//! case, null for optional parameters, whitespace between markers, ...). The
//! parser runs with repair off and on, and an independent Draft 7 validator
//! (`jsonschema`) judges both outputs.

use dynamo_parsers::tool_calling::ToolDefinition;
use dynamo_parsers::tool_calling::config::Glm47ParserConfig;
use dynamo_parsers::tool_calling::schema_repair::{self, Mode, SchemaStatus, draft7};
use dynamo_parsers::tool_calling::xml::try_tool_call_parse_glm47;
use serde_json::{Map, Value, json};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

/// Tool schemas shaped like the ones coding and automation agents send.
fn tools() -> Vec<(&'static str, Value)> {
    vec![
        (
            "read_file",
            json!({"type": "object", "additionalProperties": false, "required": ["file_path"],
            "properties": {
                "file_path": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1}
            }}),
        ),
        (
            "edit_file",
            json!({"type": "object", "additionalProperties": false,
            "required": ["file_path", "old_string", "new_string"],
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean"}
            }}),
        ),
        (
            "bash",
            json!({"type": "object", "required": ["command"],
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "number", "maximum": 600000},
                "run_in_background": {"type": "boolean"},
                "env": {"type": "object", "additionalProperties": {"type": "string"}}
            }}),
        ),
        (
            "todo_write",
            json!({"type": "object", "additionalProperties": false, "required": ["todos"],
            "properties": {"todos": {"type": "array", "items": {
                "type": "object", "additionalProperties": false,
                "required": ["content", "status"],
                "properties": {
                    "content": {"type": "string", "minLength": 1},
                    "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                    "priority": {"type": "integer", "minimum": 1, "maximum": 5},
                    "blocked": {"type": "boolean"}
                }}}}}),
        ),
        (
            "grep",
            json!({"type": "object", "additionalProperties": false, "required": ["pattern"],
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "output_mode": {"type": "string", "enum": ["content", "files_with_matches", "count"]},
                "-n": {"type": "boolean"},
                "head_limit": {"type": "integer"},
                "context": {"type": ["integer", "null"]},
                "globs": {"type": "array", "items": {"type": "string"}}
            }}),
        ),
        (
            "ask_user",
            json!({"type": "object", "required": ["questions"],
            "properties": {"questions": {"type": "array", "minItems": 1, "items": {
                "type": "object", "required": ["question", "options"],
                "properties": {
                    "question": {"type": "string"},
                    "multi_select": {"type": "boolean"},
                    "options": {"type": "array", "minItems": 1, "items": {
                        "type": "object", "required": ["label"],
                        "properties": {"label": {"type": "string"}, "weight": {"type": "number"}}
                    }}
                }}}}}),
        ),
        (
            "http_request",
            json!({"type": "object", "additionalProperties": false, "required": ["method", "url"],
            "properties": {
                "method": {"enum": ["GET", "POST", "PUT", "DELETE"]},
                "url": {"type": "string"},
                "headers": {"type": "object", "additionalProperties": {"type": "string"}},
                "query": {"anyOf": [
                    {"type": "object", "properties": {"page": {"type": "integer"}, "all": {"type": "boolean"}}},
                    {"type": "null"}
                ]},
                "retries": {"type": ["integer", "null"], "minimum": 0},
                "timeout_s": {"type": "number", "exclusiveMinimum": 0},
                "follow_redirects": {"type": "boolean"}
            }}),
        ),
        (
            "create_event",
            json!({"type": "object", "required": ["title", "start"],
            "definitions": {
                "moment": {"type": "object", "required": ["day", "hour"], "additionalProperties": false,
                    "properties": {"day": {"type": "string"}, "hour": {"type": "integer", "minimum": 0, "maximum": 23},
                                   "all_day": {"type": "boolean"}}},
                "place": {"type": "object", "required": ["name"],
                    "properties": {"name": {"type": "string"}, "floor": {"type": "integer"}}}
            },
            "properties": {
                "title": {"type": "string"},
                "start": {"$ref": "#/definitions/moment"},
                "end": {"$ref": "#/definitions/moment"},
                "reminder_minutes": {"type": "array", "items": {"type": "integer", "minimum": 0}, "uniqueItems": true},
                "attendees": {"type": "array", "items": {"type": "string"}},
                "visibility": {"type": "string", "enum": ["public", "private"]},
                "location": {"anyOf": [{"$ref": "#/definitions/place"}, {"type": "null"}]},
                "kind": {"const": "meeting"}
            }}),
        ),
    ]
}

fn resolve<'a>(root: &'a Value, schema: &'a Value) -> &'a Value {
    match schema.get("$ref").and_then(Value::as_str) {
        Some(reference) => root.pointer(reference.trim_start_matches('#')).unwrap(),
        None => schema,
    }
}

const STRINGS: [&str; 12] = [
    "a.txt",
    "src/lib.rs",
    "hello world",
    "line one\nline two",
    "x, y",
    "it's here",
    "say \"hi\"",
    "123",
    "true",
    "{not json",
    "[1, 2]",
    "  indented",
];

/// A schema-valid instance.
fn generate(rng: &mut Rng, root: &Value, schema: &Value) -> Value {
    let schema = resolve(root, schema);
    if let Some(constant) = schema.get("const") {
        return constant.clone();
    }
    if let Some(members) = schema.get("enum").and_then(Value::as_array) {
        return rng.pick(members).clone();
    }
    if let Some(branches) = schema.get("anyOf").and_then(Value::as_array) {
        let branch = rng.pick(branches);
        return generate(rng, root, branch);
    }
    let ty = match schema.get("type") {
        Some(Value::String(name)) => name.clone(),
        Some(Value::Array(names)) => rng.pick(names).as_str().unwrap().to_string(),
        _ => "string".to_string(),
    };
    let bound = |keyword: &str, default: i64| {
        schema
            .get(keyword)
            .and_then(Value::as_f64)
            .map_or(default, |f| f as i64)
    };
    match ty.as_str() {
        "null" => Value::Null,
        "boolean" => Value::Bool(rng.chance(50)),
        "integer" => {
            let low = bound("minimum", -3);
            let high = bound("maximum", low + 40).max(low);
            json!(low + rng.below((high - low + 1) as usize) as i64)
        }
        "number" => {
            let low = bound("minimum", bound("exclusiveMinimum", 0)) + 1;
            json!(low as f64 + rng.below(50) as f64 + 0.5)
        }
        "string" => json!(*rng.pick(&STRINGS)),
        "array" => {
            let min = bound("minItems", 0) as usize;
            let len = min + rng.below(3);
            let mut items: Vec<Value> = Vec::new();
            for _ in 0..len {
                let item = generate(rng, root, schema.get("items").unwrap());
                if schema.get("uniqueItems") == Some(&json!(true)) && items.contains(&item) {
                    continue;
                }
                items.push(item);
            }
            Value::Array(items)
        }
        "object" => {
            let mut out = Map::new();
            let required: Vec<&str> = schema
                .get("required")
                .and_then(Value::as_array)
                .map(|names| names.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            if let Some(properties) = schema.get("properties").and_then(Value::as_object) {
                for (key, property) in properties {
                    if required.contains(&key.as_str()) || rng.chance(55) {
                        out.insert(key.clone(), generate(rng, root, property));
                    }
                }
            }
            if let Some(extra) = schema
                .get("additionalProperties")
                .filter(|extra| extra.is_object())
            {
                for index in 0..rng.below(3) {
                    out.insert(format!("K{index}"), generate(rng, root, extra));
                }
            }
            Value::Object(out)
        }
        other => panic!("unsupported type {other}"),
    }
}

fn exact_type<'a>(root: &'a Value, schema: &'a Value) -> Option<&'a str> {
    resolve(root, schema).get("type").and_then(Value::as_str)
}

/// Whether a wrong rendering of a container can hide as a valid string.
fn admits_string(root: &Value, schema: &Value) -> bool {
    let schema = resolve(root, schema);
    match schema.get("type") {
        Some(Value::String(name)) => name == "string",
        Some(Value::Array(names)) => names.iter().any(|name| name == "string"),
        _ => schema
            .get("anyOf")
            .and_then(Value::as_array)
            .is_some_and(|branches| branches.iter().any(|branch| admits_string(root, branch))),
    }
}

/// Members of containers written as the wrong scalar type, where the schema
/// names exactly one type for the member.
fn stringify_nested(rng: &mut Rng, root: &Value, schema: &Value, value: &Value) -> Value {
    let schema = resolve(root, schema);
    let schema = match schema.get("anyOf").and_then(Value::as_array) {
        // The object branch of an `anyOf [object, null]`.
        Some(branches) if value.is_object() => branches
            .iter()
            .map(|branch| resolve(root, branch))
            .find(|branch| branch.get("type") == Some(&json!("object")))
            .unwrap_or(schema),
        _ => schema,
    };
    match value {
        Value::Object(members) => Value::Object(
            members
                .iter()
                .map(|(key, member)| {
                    let member_schema = schema
                        .get("properties")
                        .and_then(|properties| properties.get(key))
                        .or_else(|| schema.get("additionalProperties").filter(|s| s.is_object()));
                    let member = match member_schema {
                        Some(member_schema) => stringify_nested(rng, root, member_schema, member),
                        None => member.clone(),
                    };
                    (key.clone(), member)
                })
                .collect(),
        ),
        Value::Array(items) => match schema.get("items") {
            Some(item_schema) => Value::Array(
                items
                    .iter()
                    .map(|item| stringify_nested(rng, root, item_schema, item))
                    .collect(),
            ),
            None => value.clone(),
        },
        Value::Number(number) if number.is_i64() && exact_type(root, schema) == Some("integer") => {
            match rng.below(3) {
                0 => json!(number.to_string()),
                1 => json!(format!("{number}.0")),
                _ => value.clone(),
            }
        }
        Value::Bool(flag) if exact_type(root, schema) == Some("boolean") => match rng.below(3) {
            0 => json!(flag.to_string()),
            1 => json!(if *flag { "True" } else { "False" }),
            _ => value.clone(),
        },
        Value::String(text)
            if schema.get("enum").is_some() && exact_type(root, schema) == Some("string") =>
        {
            match rng.below(3) {
                0 => json!(text.to_uppercase()),
                1 => json!(format!(" {text} ")),
                _ => value.clone(),
            }
        }
        _ => value.clone(),
    }
}

fn python_literal(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => format!(
            "'{}'",
            text.replace('\\', "\\\\")
                .replace('\'', "\\'")
                .replace('\n', "\\n")
        ),
        Value::Array(items) => {
            let mut parts: Vec<String> = items.iter().map(python_literal).collect();
            if !parts.is_empty() {
                // Trailing comma, as Python reprs and hand-written lists often have.
                let last = parts.pop().unwrap();
                parts.push(format!("{last},"));
            }
            format!("[{}]", parts.join(", "))
        }
        Value::Object(members) => {
            let parts: Vec<String> = members
                .iter()
                .map(|(key, member)| format!("'{key}': {}", python_literal(member)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// The text a model writes between the value markers. With `noisy`, a wrong
/// spelling that a schema-aware reader can still recover exactly.
fn render(rng: &mut Rng, root: &Value, schema: &Value, value: &Value, noisy: bool) -> String {
    let resolved = resolve(root, schema);
    match value {
        Value::String(text) => {
            let enumerated = resolved.get("enum").or(resolved.get("const")).is_some();
            if noisy && enumerated {
                match rng.below(4) {
                    0 => text.to_lowercase(),
                    1 => format!("\"{text}\""),
                    2 => format!("{text}\n"),
                    _ => format!(" {text}"),
                }
            } else {
                text.clone()
            }
        }
        Value::Null => "null".into(),
        Value::Bool(flag) => {
            if noisy && !admits_string(root, schema) {
                (*rng.pick(&[
                    ["False", "True"],
                    ["off", "on"],
                    ["NO", "YES"],
                    ["\"false\"", "\"true\""],
                ]))[*flag as usize]
                    .to_string()
            } else {
                flag.to_string()
            }
        }
        Value::Number(number) => {
            if noisy && number.is_i64() && !admits_string(root, schema) {
                match rng.below(3) {
                    0 => format!("{number}.0"),
                    1 => format!("\"{number}\""),
                    _ => format!(" {number}.00 "),
                }
            } else {
                number.to_string()
            }
        }
        Value::Array(_) | Value::Object(_) => {
            if !noisy || admits_string(root, schema) {
                return value.to_string();
            }
            let items_type = resolved
                .get("items")
                .and_then(|items| exact_type(root, items));
            // An array of strings written any non-JSON way is comma-split today
            // into strings: wrong, but it validates, so no mode touches it. Only
            // the double-encoded spelling fails the schema.
            if items_type == Some("string") {
                return Value::String(value.to_string()).to_string();
            }
            match rng.below(7) {
                0 => python_literal(value),
                1 => Value::String(value.to_string()).to_string(),
                2 => stringify_nested(rng, root, schema, value).to_string(),
                3 => format!(
                    "```json\n{}\n```",
                    serde_json::to_string_pretty(value).unwrap()
                ),
                4 if items_type == Some("integer") && !value.as_array().unwrap().is_empty() => {
                    value
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(Value::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                }
                5 if items_type == Some("object") && value.as_array().unwrap().len() == 1 => {
                    value[0].to_string()
                }
                _ => python_literal(&stringify_nested(rng, root, schema, value)),
            }
        }
    }
}

struct Case {
    message: String,
    /// The arguments the model meant.
    intended: Value,
}

fn build_case(rng: &mut Rng, name: &str, schema: &Value, noisy: bool) -> Case {
    let intended = generate(rng, schema, schema);
    let properties = schema["properties"].as_object().unwrap();
    let gap = if noisy && rng.chance(12) { "\n" } else { "" };
    let mut message = format!("<tool_call>{name}{gap}");
    for (key, value) in intended.as_object().unwrap() {
        let property = properties.get(key).unwrap();
        let wrong = noisy && rng.chance(60);
        let text = render(rng, schema, property, value, wrong);
        message.push_str(&format!(
            "<arg_key>{key}</arg_key>{gap}<arg_value>{text}</arg_value>{gap}"
        ));
    }
    if noisy {
        // Optional typed parameters the model "fills in" with nothing.
        for (key, property) in properties {
            let typed = matches!(
                exact_type(schema, property),
                Some("integer" | "number" | "boolean" | "array" | "object")
            );
            // Empty text for an array of strings is `[""]` today: wrong, but it
            // validates, so no mode touches it (valid arguments never change).
            let string_array = property
                .get("items")
                .and_then(|items| exact_type(schema, items))
                == Some("string");
            if typed
                && !string_array
                && !intended.as_object().unwrap().contains_key(key)
                && rng.chance(20)
            {
                let empty = *rng.pick(&["null", "None", "", " "]);
                message.push_str(&format!(
                    "<arg_key>{key}</arg_key>{gap}<arg_value>{empty}</arg_value>{gap}"
                ));
            }
        }
    }
    message.push_str("</tool_call>");
    Case { message, intended }
}

fn oracle(schema: &Value) -> jsonschema::Validator {
    jsonschema::options()
        .with_draft(jsonschema::Draft::Draft7)
        .should_validate_formats(false)
        .build(schema)
        .unwrap()
}

fn parse(
    mode: Mode,
    tools: &[ToolDefinition],
    message: &str,
) -> (String, Value, Option<SchemaStatus>) {
    let (calls, _) = schema_repair::with_mode(mode, || {
        try_tool_call_parse_glm47(message, &Glm47ParserConfig::default(), Some(tools)).unwrap()
    });
    assert_eq!(calls.len(), 1, "one call per message: {message}");
    let text = calls[0].function.arguments.clone();
    let value: Value = serde_json::from_str(&text).expect("arguments are JSON");
    assert!(value.is_object(), "arguments are a JSON object");
    let status = schema_repair::pending_outcome(&calls[0].id).map(|outcome| outcome.status);
    (text, value, status)
}

fn numbers_equal(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| numbers_equal(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, a)| b.get(key).is_some_and(|b| numbers_equal(a, b)))
        }
        _ => left == right,
    }
}

#[derive(Default)]
struct Tally {
    cases: usize,
    invalid_today: usize,
    invalid_repaired: usize,
    changed: usize,
}

/// Invariants that hold for every input, recoverable or not.
fn check_invariants(
    schema: &Value,
    validator: &jsonschema::Validator,
    tools: &[ToolDefinition],
    message: &str,
    tally: &mut Tally,
) -> (Value, bool) {
    let (off_text, off_value, off_status) = parse(Mode::Off, tools, message);
    assert!(off_status.is_none(), "mode off registers nothing");
    let (observe_text, _, observe_status) = parse(Mode::Observe, tools, message);
    assert_eq!(observe_text, off_text, "observe never changes arguments");
    let (text, value, status) = parse(Mode::Repair, tools, message);
    let status = status.expect("repair registers an outcome");

    let valid_today = validator.is_valid(&off_value);
    let valid_repaired = validator.is_valid(&value);
    // The in-crate validator agrees with the independent one on both outputs.
    for (candidate, expected) in [(&off_value, valid_today), (&value, valid_repaired)] {
        match draft7::validate(schema, schema, candidate) {
            draft7::Verdict::Valid => {
                assert!(expected, "in-crate accepts, oracle rejects: {candidate}")
            }
            draft7::Verdict::Invalid(_) => {
                assert!(!expected, "in-crate rejects, oracle accepts: {candidate}")
            }
            draft7::Verdict::Unknown => panic!("schema not evaluated"),
        }
    }
    if valid_today {
        assert_eq!(text, off_text, "valid arguments must not change: {message}");
        assert_eq!(status, SchemaStatus::Valid);
        assert_eq!(observe_status.unwrap(), SchemaStatus::Valid);
    } else if text != off_text {
        assert!(
            valid_repaired,
            "a changed output must validate: {message} -> {text}"
        );
        assert_eq!(status, SchemaStatus::Repaired);
        assert!(matches!(
            observe_status.unwrap(),
            SchemaStatus::Invalid {
                repairable: true,
                ..
            }
        ));
    } else {
        assert!(
            matches!(
                status,
                SchemaStatus::Invalid {
                    repairable: false,
                    ..
                }
            ),
            "{status:?}"
        );
    }
    tally.cases += 1;
    tally.invalid_today += !valid_today as usize;
    tally.invalid_repaired += !valid_repaired as usize;
    tally.changed += (text != off_text) as usize;
    (value, valid_repaired)
}

#[test]
fn correctly_written_calls_are_valid_and_untouched() {
    let mut tally = Tally::default();
    for (index, (name, schema)) in tools().into_iter().enumerate() {
        let validator = oracle(&schema);
        let defs = vec![ToolDefinition {
            name: name.into(),
            parameters: Some(schema.clone()),
            strict: None,
        }];
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (index as u64 + 1));
        for _ in 0..300 {
            let case = build_case(&mut rng, name, &schema, false);
            assert!(
                validator.is_valid(&case.intended),
                "generator: {}",
                case.intended
            );
            let (value, valid) =
                check_invariants(&schema, &validator, &defs, &case.message, &mut tally);
            assert!(valid, "{name}: {} -> {value}", case.message);
            assert!(
                numbers_equal(&value, &case.intended),
                "{name}: {} -> {value}",
                case.message
            );
        }
    }
    assert_eq!(tally.cases, 2400);
    assert_eq!(tally.invalid_today, 0);
    assert_eq!(tally.changed, 0);
}

#[test]
fn recoverable_model_mistakes_are_repaired_to_the_intended_arguments() {
    let mut tally = Tally::default();
    let mut per_tool = Vec::new();
    for (index, (name, schema)) in tools().into_iter().enumerate() {
        let validator = oracle(&schema);
        let defs = vec![ToolDefinition {
            name: name.into(),
            parameters: Some(schema.clone()),
            strict: None,
        }];
        let mut rng = Rng(0xD1B5_4A32_D192_ED03 ^ (index as u64 + 1));
        let before = (tally.invalid_today, tally.invalid_repaired);
        for _ in 0..600 {
            let case = build_case(&mut rng, name, &schema, true);
            let (value, valid) =
                check_invariants(&schema, &validator, &defs, &case.message, &mut tally);
            assert!(valid, "{name}: not repaired: {} -> {value}", case.message);
            assert!(
                numbers_equal(&value, &case.intended),
                "{name}: repaired to something else:\n wire {}\n got  {value}\n want {}",
                case.message,
                case.intended
            );
        }
        per_tool.push((
            name,
            tally.invalid_today - before.0,
            tally.invalid_repaired - before.1,
        ));
    }
    println!(
        "recoverable noise: {} cases, {} invalid today, {} invalid after repair; per tool (name, today, after): {per_tool:?}",
        tally.cases, tally.invalid_today, tally.invalid_repaired
    );
    assert_eq!(tally.cases, 4800);
    assert_eq!(tally.invalid_repaired, 0);
    // The noise must actually exercise the failure modes.
    assert!(
        tally.invalid_today > tally.cases / 3,
        "{}",
        tally.invalid_today
    );
    assert!(
        per_tool.iter().all(|(_, today, _)| *today > 0),
        "{per_tool:?}"
    );
}

#[test]
fn unrecoverable_mistakes_never_produce_a_wrong_repair() {
    // Garbage in typed slots, missing required arguments, unknown arguments.
    // The repair may fix what it can prove; everything else stays as parsed.
    let mut tally = Tally::default();
    for (index, (name, schema)) in tools().into_iter().enumerate() {
        let validator = oracle(&schema);
        let defs = vec![ToolDefinition {
            name: name.into(),
            parameters: Some(schema.clone()),
            strict: None,
        }];
        let mut rng = Rng(0xA076_1D64_78BD_642F ^ (index as u64 + 1));
        let properties = schema["properties"].as_object().unwrap();
        for _ in 0..400 {
            let intended = generate(&mut rng, &schema, &schema);
            let mut message = format!("<tool_call>{name}");
            for (key, value) in intended.as_object().unwrap() {
                if rng.chance(10) {
                    continue; // omitted, possibly required
                }
                let text = if rng.chance(25) {
                    (*rng.pick(&[
                        "maybe", "[1, 2", "{'a': }", "1,5", "<b>x</b>", "--", "NaN", "\"", "[]]",
                        "{}",
                    ]))
                    .to_string()
                } else {
                    let wrong = rng.chance(50);
                    render(&mut rng, &schema, &properties[key], value, wrong)
                };
                message.push_str(&format!(
                    "<arg_key>{key}</arg_key><arg_value>{text}</arg_value>"
                ));
            }
            if rng.chance(20) {
                message.push_str("<arg_key>reason</arg_key><arg_value>because</arg_value>");
            }
            message.push_str("</tool_call>");
            check_invariants(&schema, &validator, &defs, &message, &mut tally);
        }
    }
    println!(
        "unrecoverable noise: {} cases, {} invalid today, {} invalid after repair, {} changed",
        tally.cases, tally.invalid_today, tally.invalid_repaired, tally.changed
    );
    assert_eq!(tally.cases, 3200);
    assert!(tally.invalid_repaired <= tally.invalid_today);
    assert!(
        tally.invalid_repaired > 0,
        "this set must contain calls no repair can fix"
    );
}
