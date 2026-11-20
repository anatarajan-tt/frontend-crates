// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schema-directed repair of tool-call arguments.
//!
//! Every function here is a pure function of the schema and the value. A value
//! that already validates is returned unchanged; a repaired value is returned
//! only when it validates against the schema it was repaired for.

use serde_json::{Map, Number, Value};

use super::draft7::{Verdict, json_eq, validate};
use super::{ArgumentPair, RepairKind, RepairKinds};
use crate::tool_calling::xml::resolve_local_schema_ref;

const MAX_DEPTH: usize = 24;

pub(super) struct Entry {
    pub key: String,
    pub raw: Option<String>,
    pub value: Value,
    pub emitted_today: bool,
    pub changed: bool,
}

pub(super) fn to_object<'a>(entries: impl Iterator<Item = &'a Entry>) -> Value {
    let mut map = Map::new();
    for entry in entries {
        map.insert(entry.key.clone(), entry.value.clone());
    }
    Value::Object(map)
}

/// Serialize repaired entries in order. Untouched values keep the exact JSON
/// text the parser produced (including integers beyond 64 bits).
pub(super) fn serialize(entries: &[Entry], pairs: &[ArgumentPair]) -> String {
    let mut out = String::from("{");
    for (index, entry) in entries.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&Value::String(entry.key.clone()).to_string());
        out.push(':');
        let original = (!entry.changed)
            .then(|| pairs.iter().find(|pair| pair.key == entry.key))
            .flatten();
        match original {
            Some(pair) => out.push_str(&pair.parsed_json),
            None => out.push_str(&entry.value.to_string()),
        }
    }
    out.push('}');
    out
}

struct Ctx<'a> {
    root: &'a Value,
    allow_drop_extra: bool,
}

fn resolve<'a>(root: &'a Value, mut schema: &'a Value) -> Option<&'a Value> {
    for _ in 0..16 {
        match schema.get("$ref") {
            None => return Some(schema),
            Some(reference) => schema = resolve_local_schema_ref(reference.as_str()?, root)?,
        }
    }
    None
}

/// The object-level keywords of the root schema that argument repair may use.
struct ObjectView<'a> {
    nodes: Vec<&'a Value>,
    closed: bool,
}

impl<'a> ObjectView<'a> {
    fn of(root: &'a Value) -> Option<Self> {
        let node = resolve(root, root)?;
        let mut nodes = vec![node];
        if let Some(branches) = node.get("allOf").and_then(Value::as_array) {
            nodes.extend(branches.iter().filter_map(|branch| resolve(root, branch)));
        }
        // Dropping an extra key is only safe to reason about for a plain object schema.
        let closed = node.get("additionalProperties") == Some(&Value::Bool(false))
            && ["patternProperties", "allOf", "anyOf", "oneOf", "if", "not"]
                .iter()
                .all(|keyword| node.get(keyword).is_none());
        Some(Self { nodes, closed })
    }

    fn property(&self, key: &str) -> Option<&'a Value> {
        self.nodes
            .iter()
            .find_map(|node| node.get("properties").and_then(|props| props.get(key)))
    }

    fn requires(&self, key: &str) -> bool {
        self.nodes.iter().any(|node| {
            node.get("required")
                .and_then(Value::as_array)
                .is_some_and(|names| names.iter().any(|name| name.as_str() == Some(key)))
        })
    }
}

/// Repair the top-level arguments. Returns `None` when nothing changed.
pub(super) fn repair_arguments(
    root: &Value,
    entries: Vec<Entry>,
    allow_drop_extra: bool,
) -> Option<(Vec<Entry>, RepairKinds)> {
    let ctx = Ctx {
        root,
        allow_drop_extra,
    };
    let view = ObjectView::of(root)?;
    let mut kinds = RepairKinds::default();
    let mut out = Vec::with_capacity(entries.len());
    for mut entry in entries {
        if !entry.emitted_today {
            kinds.insert(RepairKind::PairRecovered);
            entry.changed = true;
        }
        match view.property(&entry.key) {
            Some(schema) => {
                if matches!(validate(root, schema, &entry.value), Verdict::Invalid(_)) {
                    // Repair from the model's own text when the parser kept it.
                    let source = entry
                        .raw
                        .as_ref()
                        .map(|raw| Value::String(raw.clone()))
                        .unwrap_or_else(|| entry.value.clone());
                    // A parsed null the schema rejects (OpenAPI `nullable`, which Draft 7
                    // ignores) is not re-read as the text "null".
                    let repaired = (!entry.value.is_null())
                        .then(|| repair_value(&ctx, schema, &source, 0))
                        .flatten()
                        .filter(|(_, found)| !found.is_empty());
                    if let Some((value, found)) = repaired {
                        entry.value = value;
                        entry.changed = true;
                        kinds.merge(found);
                    } else if !view.requires(&entry.key) && entry_is_empty(&entry) {
                        kinds.insert(RepairKind::DroppedEmptyOptional);
                        continue;
                    }
                }
            }
            None => {
                if view.closed && ctx.allow_drop_extra {
                    kinds.insert(RepairKind::DroppedExtra);
                    continue;
                }
            }
        }
        out.push(entry);
    }
    (!kinds.is_empty()).then_some((out, kinds))
}

fn is_null_word(text: &str) -> bool {
    let text = unquote(text.trim());
    text.is_empty()
        || ["null", "none", "nil", "undefined"]
            .iter()
            .any(|word| text.eq_ignore_ascii_case(word))
}

fn value_is_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(text) => is_null_word(text),
        // Today's comma split of empty text.
        Value::Array(items) => items.len() == 1 && items[0].as_str().is_some_and(is_null_word),
        _ => false,
    }
}

fn entry_is_empty(entry: &Entry) -> bool {
    match &entry.raw {
        Some(raw) => is_null_word(raw),
        None => value_is_empty(&entry.value),
    }
}

fn unquote(text: &str) -> &str {
    for quote in ['"', '\'', '`'] {
        if text.len() >= 2 && text.starts_with(quote) && text.ends_with(quote) {
            return &text[1..text.len() - 1];
        }
    }
    text
}

/// Repair `value` for `schema`. `Some` only when the result validates.
fn repair_value(
    ctx: &Ctx,
    schema: &Value,
    value: &Value,
    depth: usize,
) -> Option<(Value, RepairKinds)> {
    if depth > MAX_DEPTH {
        return None;
    }
    let schema = resolve(ctx.root, schema)?;
    match validate(ctx.root, schema, value) {
        Verdict::Valid => return Some((value.clone(), RepairKinds::default())),
        Verdict::Unknown => return None,
        Verdict::Invalid(_) => {}
    }
    let object = schema.as_object()?;
    let accept = |candidate: Option<(Value, RepairKinds)>| {
        candidate.filter(|(value, _)| validate(ctx.root, schema, value).is_valid())
    };

    if let Some(found) = accept(enum_match(object, value)) {
        return Some(found);
    }
    for keyword in ["anyOf", "oneOf"] {
        for branch in object
            .get(keyword)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(found) = accept(repair_value(ctx, branch, value, depth + 1)) {
                return Some(found);
            }
        }
    }
    if let Some(branches) = object.get("allOf").and_then(Value::as_array) {
        let mut current = value.clone();
        let mut kinds = RepairKinds::default();
        for branch in branches {
            if let Some((next, found)) = repair_value(ctx, branch, &current, depth + 1) {
                current = next;
                kinds.merge(found);
            }
        }
        if !kinds.is_empty()
            && let Some(found) = accept(Some((current, kinds)))
        {
            return Some(found);
        }
    }
    for ty in declared_types(object) {
        let candidate = match ty {
            "null" => coerce_null(value),
            "integer" => coerce_integer(value),
            "number" => coerce_number(value),
            "boolean" => coerce_boolean(value),
            "array" => coerce_array(ctx, schema, value, depth),
            "object" => coerce_object(ctx, schema, value, depth),
            "string" => coerce_string(value),
            _ => None,
        };
        if let Some(found) = accept(candidate) {
            return Some(found);
        }
    }
    None
}

/// The types a schema node declares, most specific conversion first.
fn declared_types(object: &Map<String, Value>) -> Vec<&'static str> {
    const ORDER: [&str; 7] = [
        "null", "integer", "number", "boolean", "array", "object", "string",
    ];
    let declared: Vec<&str> = match object.get("type") {
        Some(Value::String(name)) => vec![name.as_str()],
        Some(Value::Array(names)) => names.iter().filter_map(Value::as_str).collect(),
        _ => {
            let mut inferred = Vec::new();
            if object.contains_key("properties") || object.contains_key("required") {
                inferred.push("object");
            }
            if object.contains_key("items") {
                inferred.push("array");
            }
            inferred
        }
    };
    ORDER
        .into_iter()
        .filter(|name| declared.contains(name))
        .collect()
}

fn one(kind: RepairKind) -> RepairKinds {
    let mut kinds = RepairKinds::default();
    kinds.insert(kind);
    kinds
}

fn enum_match(object: &Map<String, Value>, value: &Value) -> Option<(Value, RepairKinds)> {
    let members: Vec<&Value> = match (object.get("enum"), object.get("const")) {
        (Some(Value::Array(members)), _) => members.iter().collect(),
        (None, Some(constant)) => vec![constant],
        _ => return None,
    };
    let text = value.as_str()?.trim();
    let bare = unquote(text);
    let kinds = one(RepairKind::EnumNormalized);
    for candidate in [text, bare] {
        if let Some(member) = members.iter().find(|m| m.as_str() == Some(candidate)) {
            return Some(((*member).clone(), kinds));
        }
    }
    let mut folded = members
        .iter()
        .filter(|m| m.as_str().is_some_and(|m| m.eq_ignore_ascii_case(bare)));
    if let (Some(member), None) = (folded.next(), folded.next()) {
        return Some(((*member).clone(), kinds));
    }
    let parsed: Value = serde_json::from_str(bare).ok()?;
    if parsed.is_string() {
        return None;
    }
    members
        .iter()
        .find(|member| json_eq(member, &parsed))
        .map(|member| ((*member).clone(), kinds))
}

fn coerce_null(value: &Value) -> Option<(Value, RepairKinds)> {
    is_null_word(value.as_str()?).then(|| (Value::Null, one(RepairKind::NullCoerced)))
}

fn numeric_text(value: &Value) -> Option<&str> {
    let text = unquote(value.as_str()?.trim()).trim();
    let numeric = !text.is_empty()
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-'))
        && text.bytes().any(|b| b.is_ascii_digit());
    numeric.then_some(text)
}

fn integer_from_text(text: &str) -> Option<Number> {
    let unsigned = text.strip_prefix('+').unwrap_or(text);
    if let Ok(n) = unsigned.parse::<i64>() {
        return Some(n.into());
    }
    if let Ok(n) = unsigned.parse::<u64>() {
        return Some(n.into());
    }
    let float = unsigned.parse::<f64>().ok()?;
    // Integral and exactly representable: `5.0`, `1e3`.
    (float.is_finite() && float.fract() == 0.0 && float.abs() < 9_007_199_254_740_992.0)
        .then(|| (float as i64).into())
}

fn coerce_integer(value: &Value) -> Option<(Value, RepairKinds)> {
    let number = integer_from_text(numeric_text(value)?)?;
    Some((Value::Number(number), one(RepairKind::ScalarCoerced)))
}

fn coerce_number(value: &Value) -> Option<(Value, RepairKinds)> {
    let text = numeric_text(value)?;
    let number = match integer_from_text(text) {
        Some(number) if !text.contains(['.', 'e', 'E']) => number,
        _ => {
            let float = text.strip_prefix('+').unwrap_or(text).parse::<f64>().ok()?;
            Number::from_f64(float)?
        }
    };
    Some((Value::Number(number), one(RepairKind::ScalarCoerced)))
}

fn coerce_boolean(value: &Value) -> Option<(Value, RepairKinds)> {
    let flag = match value {
        Value::String(text) => match unquote(text.trim()).to_ascii_lowercase().as_str() {
            "true" | "yes" | "on" | "1" => true,
            "false" | "no" | "off" | "0" => false,
            _ => return None,
        },
        Value::Number(number) if number.as_i64() == Some(1) => true,
        Value::Number(number) if number.as_i64() == Some(0) => false,
        _ => return None,
    };
    Some((Value::Bool(flag), one(RepairKind::ScalarCoerced)))
}

fn coerce_string(value: &Value) -> Option<(Value, RepairKinds)> {
    match value {
        Value::Number(_) | Value::Bool(_) => Some((
            Value::String(value.to_string()),
            one(RepairKind::Stringified),
        )),
        _ => None,
    }
}

fn strip_code_fence(text: &str) -> &str {
    let Some(rest) = text.strip_prefix("```") else {
        return text;
    };
    let Some(rest) = rest.strip_suffix("```") else {
        return text;
    };
    // Drop the info string (`json`) on the opening line.
    match rest.find('\n') {
        Some(newline) => rest[newline + 1..].trim(),
        None => rest.trim(),
    }
}

/// Rewrite a Python-style literal as JSON: single-quoted strings, `True`,
/// `False`, `None`, and a trailing comma before a closing bracket.
fn pythonish_to_json(text: &str) -> Option<String> {
    if !text.starts_with(['[', '{']) {
        return None;
    }
    let mut out = String::with_capacity(text.len() + 8);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                out.push('"');
                loop {
                    let c = chars.next()?;
                    out.push(c);
                    if c == '\\' {
                        out.push(chars.next()?);
                    } else if c == '"' {
                        break;
                    }
                }
            }
            '\'' => {
                out.push('"');
                loop {
                    match chars.next()? {
                        '\\' => match chars.next()? {
                            '\'' => out.push('\''),
                            other => {
                                out.push('\\');
                                out.push(other);
                            }
                        },
                        '"' => out.push_str("\\\""),
                        '\n' => out.push_str("\\n"),
                        '\'' => break,
                        other => out.push(other),
                    }
                }
                out.push('"');
            }
            ']' | '}' => {
                let kept = out.trim_end().len();
                if out[..kept].ends_with(',') {
                    out.truncate(kept - 1);
                }
                out.push(c);
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let mut word = String::from(c);
                while let Some(next) = chars.peek().copied()
                    && (next.is_ascii_alphanumeric() || next == '_')
                {
                    word.push(next);
                    chars.next();
                }
                out.push_str(match word.as_str() {
                    "True" => "true",
                    "False" => "false",
                    "None" => "null",
                    other => other,
                });
            }
            other => out.push(other),
        }
    }
    Some(out)
}

fn parse_container_text(text: &str, kinds: &mut RepairKinds) -> Option<Value> {
    let text = strip_code_fence(text.trim());
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        return Some(value);
    }
    let value = serde_json::from_str::<Value>(&pythonish_to_json(text)?).ok()?;
    kinds.insert(RepairKind::LenientJson);
    Some(value)
}

/// Decode text that should hold a JSON array or object, including one more
/// level of string encoding.
fn decode_container(text: &str) -> Option<(Value, RepairKinds)> {
    let mut kinds = RepairKinds::default();
    let mut value = parse_container_text(text, &mut kinds)?;
    for _ in 0..2 {
        let Value::String(inner) = &value else {
            break;
        };
        if !inner.trim_start().starts_with(['[', '{']) {
            break;
        }
        let Some(decoded) = parse_container_text(inner, &mut kinds) else {
            break;
        };
        kinds.insert(RepairKind::DoubleEncoded);
        value = decoded;
    }
    if kinds.is_empty() {
        kinds.insert(RepairKind::JsonDecoded);
    }
    Some((value, kinds))
}

fn repair_items(
    ctx: &Ctx,
    schema: &Value,
    items: &[Value],
    depth: usize,
) -> Option<(Vec<Value>, RepairKinds)> {
    let mut kinds = RepairKinds::default();
    let mut out = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let item_schema = match schema.get("items") {
            Some(Value::Array(positional)) => positional
                .get(index)
                .or_else(|| schema.get("additionalItems")),
            other => other,
        };
        match item_schema {
            None => out.push(item.clone()),
            Some(item_schema) => {
                let (value, found) = repair_value(ctx, item_schema, item, depth + 1)?;
                kinds.merge(found);
                out.push(value);
            }
        }
    }
    Some((out, kinds))
}

fn coerce_array(
    ctx: &Ctx,
    schema: &Value,
    value: &Value,
    depth: usize,
) -> Option<(Value, RepairKinds)> {
    let finish = |items: &[Value], mut kinds: RepairKinds| -> Option<(Value, RepairKinds)> {
        let (items, found) = repair_items(ctx, schema, items, depth)?;
        kinds.merge(found);
        let array = Value::Array(items);
        validate(ctx.root, schema, &array)
            .is_valid()
            .then_some((array, kinds))
    };
    let wrap = |item: Value, mut kinds: RepairKinds| -> Option<(Value, RepairKinds)> {
        kinds.insert(RepairKind::ArrayWrapped);
        finish(&[item], kinds)
    };
    match value {
        Value::Array(items) => finish(items, RepairKinds::default()),
        Value::String(text) => {
            if text.trim().is_empty() {
                return None;
            }
            if let Some((decoded, kinds)) = decode_container(text) {
                let found = match decoded {
                    Value::Array(items) => finish(&items, kinds),
                    Value::String(_) => None,
                    other => wrap(other, kinds),
                };
                if found.is_some() {
                    return found;
                }
            }
            // Comma-separated text, as the parser splits it today, with each
            // item then converted to the item schema's type.
            let trimmed = text.trim();
            let inner = trimmed
                .strip_prefix('[')
                .and_then(|rest| rest.strip_suffix(']'))
                .unwrap_or(trimmed);
            if inner.contains(',') {
                let pieces: Vec<Value> = inner
                    .split(',')
                    .map(|piece| Value::String(unquote(piece.trim()).to_string()))
                    .collect();
                if let Some(found) = finish(&pieces, one(RepairKind::ArraySplitCoerced)) {
                    return Some(found);
                }
            }
            wrap(Value::String(text.clone()), RepairKinds::default())
        }
        Value::Null => None,
        other => wrap(other.clone(), RepairKinds::default()),
    }
}

fn coerce_object(
    ctx: &Ctx,
    schema: &Value,
    value: &Value,
    depth: usize,
) -> Option<(Value, RepairKinds)> {
    let (members, mut kinds) = match value {
        Value::Object(members) => (members.clone(), RepairKinds::default()),
        Value::String(text) => match decode_container(text)? {
            (Value::Object(members), kinds) => (members, kinds),
            _ => return None,
        },
        _ => return None,
    };
    let properties = schema.get("properties").and_then(Value::as_object);
    let required = |key: &str| {
        schema
            .get("required")
            .and_then(Value::as_array)
            .is_some_and(|names| names.iter().any(|name| name.as_str() == Some(key)))
    };
    let closed = schema.get("additionalProperties") == Some(&Value::Bool(false))
        && schema.get("patternProperties").is_none();
    let mut out = Map::new();
    for (key, member) in members {
        match properties.and_then(|properties| properties.get(&key)) {
            Some(member_schema) => match repair_value(ctx, member_schema, &member, depth + 1) {
                Some((repaired, found)) => {
                    kinds.merge(found);
                    out.insert(key, repaired);
                }
                None if !required(&key) && value_is_empty(&member) => {
                    kinds.insert(RepairKind::DroppedEmptyOptional);
                }
                None => {
                    out.insert(key, member);
                }
            },
            None if closed && ctx.allow_drop_extra => {
                kinds.insert(RepairKind::DroppedExtra);
            }
            None => {
                out.insert(key, member);
            }
        }
    }
    Some((Value::Object(out), kinds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn pythonish_literals_become_json() {
        let json_text =
            pythonish_to_json("[{'a': True, 'b': None, 'c': 'it\\'s \"x\"',}, False,]").unwrap();
        let value: Value = serde_json::from_str(&json_text).unwrap();
        assert_eq!(
            value,
            json!([{"a": true, "b": null, "c": "it's \"x\""}, false])
        );
        // Words inside strings are untouched.
        let json_text = pythonish_to_json("{'note': 'None of True', \"k\": \"False\"}").unwrap();
        let value: Value = serde_json::from_str(&json_text).unwrap();
        assert_eq!(value, json!({"note": "None of True", "k": "False"}));
        assert!(pythonish_to_json("plain text").is_none());
        assert!(pythonish_to_json("['unterminated").is_none());
    }

    #[test]
    fn numeric_text_rejects_words_rust_would_parse() {
        for text in ["inf", "NaN", "infinity", "", "-", "e", "1,000", "5 apples"] {
            assert!(coerce_number(&json!(text)).is_none(), "{text}");
            assert!(coerce_integer(&json!(text)).is_none(), "{text}");
        }
        assert_eq!(coerce_integer(&json!("5.0")).unwrap().0, json!(5));
        assert_eq!(coerce_integer(&json!("1e3")).unwrap().0, json!(1000));
        assert_eq!(coerce_integer(&json!("\"42\"")).unwrap().0, json!(42));
        assert!(coerce_integer(&json!("5.5")).is_none());
        assert_eq!(coerce_number(&json!("+2.50")).unwrap().0, json!(2.5));
        assert_eq!(coerce_number(&json!("7")).unwrap().0, json!(7));
    }

    #[test]
    fn code_fences_are_stripped() {
        assert_eq!(strip_code_fence("```json\n[1]\n```"), "[1]");
        assert_eq!(strip_code_fence("```[1]```"), "[1]");
        assert_eq!(strip_code_fence("[1]"), "[1]");
    }
}
