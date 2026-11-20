// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A small JSON Schema Draft 7 validator for tool-call arguments.
//!
//! It answers one question: would a Draft 7 validator accept these arguments
//! for this tool's `parameters` schema? Three answers are possible. `Unknown`
//! means the schema uses something this validator cannot evaluate (a remote or
//! scoped `$ref`, a pattern the `regex` crate rejects, a reference cycle); the
//! caller must then leave the arguments alone.
//!
//! Draft 7 rules that matter here: `$ref` hides its sibling keywords, a number
//! with a zero fraction is an integer, `nullable` is not a keyword, and
//! `format` is not asserted (this validator never checks it).

use serde_json::{Map, Value};

use super::ErrorClass;
use crate::tool_calling::xml::resolve_local_schema_ref;

/// The result of validating one instance against one schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Valid,
    Invalid(ErrorClass),
    Unknown,
}

impl Verdict {
    pub fn is_valid(self) -> bool {
        self == Verdict::Valid
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fail {
    Invalid(ErrorClass),
    Unknown,
}

const MAX_DEPTH: usize = 64;
const MAX_NODES: usize = 200_000;

/// Validate `instance` against `schema`; local references resolve against `root`.
pub fn validate(root: &Value, schema: &Value, instance: &Value) -> Verdict {
    let mut budget = MAX_NODES;
    match check(root, schema, instance, 0, &mut budget) {
        Ok(()) => Verdict::Valid,
        Err(Fail::Invalid(class)) => Verdict::Invalid(class),
        Err(Fail::Unknown) => Verdict::Unknown,
    }
}

fn invalid<T>(class: ErrorClass) -> Result<T, Fail> {
    Err(Fail::Invalid(class))
}

/// JSON equality with numbers compared by value (`1` equals `1.0`).
pub(super) fn json_eq(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) => {
            if let (Some(a), Some(b)) = (a.as_i64(), b.as_i64()) {
                return a == b;
            }
            if let (Some(a), Some(b)) = (a.as_u64(), b.as_u64()) {
                return a == b;
            }
            a.as_f64() == b.as_f64()
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| json_eq(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, a)| b.get(key).is_some_and(|b| json_eq(a, b)))
        }
        _ => left == right,
    }
}

pub(super) fn type_matches(name: &str, instance: &Value) -> bool {
    match name {
        "null" => instance.is_null(),
        "boolean" => instance.is_boolean(),
        "object" => instance.is_object(),
        "array" => instance.is_array(),
        "string" => instance.is_string(),
        "number" => instance.is_number(),
        "integer" => match instance {
            Value::Number(n) => {
                n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|f| f.fract() == 0.0)
            }
            _ => false,
        },
        _ => false,
    }
}

fn check(
    root: &Value,
    schema: &Value,
    instance: &Value,
    depth: usize,
    budget: &mut usize,
) -> Result<(), Fail> {
    if depth > MAX_DEPTH || *budget == 0 {
        return Err(Fail::Unknown);
    }
    *budget -= 1;
    let object = match schema {
        Value::Bool(true) => return Ok(()),
        Value::Bool(false) => return invalid(ErrorClass::FalseSchema),
        Value::Object(object) => object,
        _ => return Err(Fail::Unknown),
    };
    // Draft 7: a `$ref` replaces the schema object; its siblings are ignored.
    if let Some(reference) = object.get("$ref") {
        let target = reference
            .as_str()
            .and_then(|reference| resolve_local_schema_ref(reference, root))
            .ok_or(Fail::Unknown)?;
        return check(root, target, instance, depth + 1, budget);
    }

    if let Some(ty) = object.get("type") {
        let ok = match ty {
            Value::String(name) => type_matches(name, instance),
            Value::Array(names) => names.iter().any(|name| {
                name.as_str()
                    .is_some_and(|name| type_matches(name, instance))
            }),
            _ => return Err(Fail::Unknown),
        };
        if !ok {
            return invalid(ErrorClass::Type);
        }
    }
    if let Some(members) = object.get("enum") {
        let members = members.as_array().ok_or(Fail::Unknown)?;
        if !members.iter().any(|member| json_eq(member, instance)) {
            return invalid(ErrorClass::Enum);
        }
    }
    if let Some(constant) = object.get("const")
        && !json_eq(constant, instance)
    {
        return invalid(ErrorClass::Const);
    }

    match instance {
        Value::Number(number) => check_number(object, number.as_f64().ok_or(Fail::Unknown)?)?,
        Value::String(text) => check_string(object, text)?,
        Value::Array(items) => check_array(root, object, items, depth, budget)?,
        Value::Object(members) => check_object(root, object, members, depth, budget)?,
        _ => {}
    }

    if let Some(branches) = object.get("allOf") {
        for branch in branches.as_array().ok_or(Fail::Unknown)? {
            check(root, branch, instance, depth + 1, budget)?;
        }
    }
    if let Some(branches) = object.get("anyOf") {
        let mut unknown = false;
        let mut matched = false;
        for branch in branches.as_array().ok_or(Fail::Unknown)? {
            match check(root, branch, instance, depth + 1, budget) {
                Ok(()) => {
                    matched = true;
                    break;
                }
                Err(Fail::Unknown) => unknown = true,
                Err(Fail::Invalid(_)) => {}
            }
        }
        if !matched {
            return if unknown {
                Err(Fail::Unknown)
            } else {
                invalid(ErrorClass::Combinator)
            };
        }
    }
    if let Some(branches) = object.get("oneOf") {
        let mut unknown = false;
        let mut matches = 0;
        for branch in branches.as_array().ok_or(Fail::Unknown)? {
            match check(root, branch, instance, depth + 1, budget) {
                Ok(()) => matches += 1,
                Err(Fail::Unknown) => unknown = true,
                Err(Fail::Invalid(_)) => {}
            }
        }
        if unknown {
            return Err(Fail::Unknown);
        }
        if matches != 1 {
            return invalid(ErrorClass::Combinator);
        }
    }
    if let Some(negated) = object.get("not") {
        match check(root, negated, instance, depth + 1, budget) {
            Ok(()) => return invalid(ErrorClass::Combinator),
            Err(Fail::Unknown) => return Err(Fail::Unknown),
            Err(Fail::Invalid(_)) => {}
        }
    }
    if let Some(condition) = object.get("if") {
        let branch = match check(root, condition, instance, depth + 1, budget) {
            Ok(()) => object.get("then"),
            Err(Fail::Invalid(_)) => object.get("else"),
            Err(Fail::Unknown) => return Err(Fail::Unknown),
        };
        if let Some(branch) = branch {
            check(root, branch, instance, depth + 1, budget)?;
        }
    }
    Ok(())
}

fn number_keyword(object: &Map<String, Value>, keyword: &str) -> Result<Option<f64>, Fail> {
    match object.get(keyword) {
        None => Ok(None),
        Some(Value::Number(n)) => n.as_f64().map(Some).ok_or(Fail::Unknown),
        // Draft 4 spelled exclusiveMinimum/Maximum as booleans; not Draft 7.
        Some(_) => Err(Fail::Unknown),
    }
}

fn count_keyword(object: &Map<String, Value>, keyword: &str) -> Result<Option<usize>, Fail> {
    match number_keyword(object, keyword)? {
        None => Ok(None),
        Some(n) if n >= 0.0 && n.fract() == 0.0 => Ok(Some(n as usize)),
        Some(_) => Err(Fail::Unknown),
    }
}

fn check_number(object: &Map<String, Value>, value: f64) -> Result<(), Fail> {
    if let Some(limit) = number_keyword(object, "minimum")?
        && value < limit
    {
        return invalid(ErrorClass::NumberRange);
    }
    if let Some(limit) = number_keyword(object, "maximum")?
        && value > limit
    {
        return invalid(ErrorClass::NumberRange);
    }
    if let Some(limit) = number_keyword(object, "exclusiveMinimum")?
        && value <= limit
    {
        return invalid(ErrorClass::NumberRange);
    }
    if let Some(limit) = number_keyword(object, "exclusiveMaximum")?
        && value >= limit
    {
        return invalid(ErrorClass::NumberRange);
    }
    if let Some(step) = number_keyword(object, "multipleOf")? {
        if step <= 0.0 {
            return Err(Fail::Unknown);
        }
        if value % step != 0.0 {
            return invalid(ErrorClass::NumberRange);
        }
    }
    Ok(())
}

fn check_string(object: &Map<String, Value>, text: &str) -> Result<(), Fail> {
    let needs_length = object.contains_key("minLength") || object.contains_key("maxLength");
    if needs_length {
        let length = text.chars().count();
        if let Some(limit) = count_keyword(object, "minLength")?
            && length < limit
        {
            return invalid(ErrorClass::StringConstraint);
        }
        if let Some(limit) = count_keyword(object, "maxLength")?
            && length > limit
        {
            return invalid(ErrorClass::StringConstraint);
        }
    }
    if let Some(pattern) = object.get("pattern") {
        let pattern = pattern.as_str().ok_or(Fail::Unknown)?;
        // ECMA 262 patterns the `regex` crate cannot compile stay unknown.
        let regex = regex::RegexBuilder::new(pattern)
            .size_limit(1 << 20)
            .build()
            .map_err(|_| Fail::Unknown)?;
        if !regex.is_match(text) {
            return invalid(ErrorClass::StringConstraint);
        }
    }
    Ok(())
}

fn check_array(
    root: &Value,
    object: &Map<String, Value>,
    items: &[Value],
    depth: usize,
    budget: &mut usize,
) -> Result<(), Fail> {
    if let Some(limit) = count_keyword(object, "minItems")?
        && items.len() < limit
    {
        return invalid(ErrorClass::ArrayConstraint);
    }
    if let Some(limit) = count_keyword(object, "maxItems")?
        && items.len() > limit
    {
        return invalid(ErrorClass::ArrayConstraint);
    }
    match object.get("items") {
        None => {}
        Some(Value::Array(positional)) => {
            for (index, item) in items.iter().enumerate() {
                if let Some(schema) = positional.get(index) {
                    check(root, schema, item, depth + 1, budget)?;
                } else if let Some(schema) = object.get("additionalItems") {
                    check(root, schema, item, depth + 1, budget)?;
                }
            }
        }
        Some(schema) => {
            for item in items {
                check(root, schema, item, depth + 1, budget)?;
            }
        }
    }
    if object.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
        for (index, item) in items.iter().enumerate() {
            if items[..index].iter().any(|seen| json_eq(seen, item)) {
                return invalid(ErrorClass::ArrayConstraint);
            }
        }
    }
    if let Some(schema) = object.get("contains") {
        let mut unknown = false;
        let mut found = false;
        for item in items {
            match check(root, schema, item, depth + 1, budget) {
                Ok(()) => {
                    found = true;
                    break;
                }
                Err(Fail::Unknown) => unknown = true,
                Err(Fail::Invalid(_)) => {}
            }
        }
        if !found {
            return if unknown {
                Err(Fail::Unknown)
            } else {
                invalid(ErrorClass::ArrayConstraint)
            };
        }
    }
    Ok(())
}

fn check_object(
    root: &Value,
    object: &Map<String, Value>,
    members: &Map<String, Value>,
    depth: usize,
    budget: &mut usize,
) -> Result<(), Fail> {
    if let Some(required) = object.get("required") {
        for name in required.as_array().ok_or(Fail::Unknown)? {
            let name = name.as_str().ok_or(Fail::Unknown)?;
            if !members.contains_key(name) {
                return invalid(ErrorClass::Required);
            }
        }
    }
    if let Some(limit) = count_keyword(object, "minProperties")?
        && members.len() < limit
    {
        return invalid(ErrorClass::ObjectConstraint);
    }
    if let Some(limit) = count_keyword(object, "maxProperties")?
        && members.len() > limit
    {
        return invalid(ErrorClass::ObjectConstraint);
    }
    let properties = match object.get("properties") {
        None => None,
        Some(Value::Object(properties)) => Some(properties),
        Some(_) => return Err(Fail::Unknown),
    };
    let mut patterns = Vec::new();
    if let Some(pattern_properties) = object.get("patternProperties") {
        for (pattern, schema) in pattern_properties.as_object().ok_or(Fail::Unknown)? {
            let regex = regex::RegexBuilder::new(pattern)
                .size_limit(1 << 20)
                .build()
                .map_err(|_| Fail::Unknown)?;
            patterns.push((regex, schema));
        }
    }
    let additional = object.get("additionalProperties");
    let names = object.get("propertyNames");
    for (key, value) in members {
        let mut evaluated = false;
        if let Some(schema) = properties.and_then(|properties| properties.get(key)) {
            evaluated = true;
            check(root, schema, value, depth + 1, budget)?;
        }
        for (regex, schema) in &patterns {
            if regex.is_match(key) {
                evaluated = true;
                check(root, schema, value, depth + 1, budget)?;
            }
        }
        if !evaluated && let Some(schema) = additional {
            match check(root, schema, value, depth + 1, budget) {
                Ok(()) => {}
                Err(Fail::Unknown) => return Err(Fail::Unknown),
                Err(Fail::Invalid(_)) if schema == &Value::Bool(false) => {
                    return invalid(ErrorClass::AdditionalProperties);
                }
                Err(fail) => return Err(fail),
            }
        }
        if let Some(schema) = names {
            match check(root, schema, &Value::String(key.clone()), depth + 1, budget) {
                Ok(()) => {}
                Err(Fail::Unknown) => return Err(Fail::Unknown),
                Err(Fail::Invalid(_)) => return invalid(ErrorClass::ObjectConstraint),
            }
        }
    }
    if let Some(dependencies) = object.get("dependencies") {
        for (key, dependency) in dependencies.as_object().ok_or(Fail::Unknown)? {
            if !members.contains_key(key) {
                continue;
            }
            match dependency {
                Value::Array(names) => {
                    for name in names {
                        let name = name.as_str().ok_or(Fail::Unknown)?;
                        if !members.contains_key(name) {
                            return invalid(ErrorClass::Required);
                        }
                    }
                }
                schema => check(
                    root,
                    schema,
                    &Value::Object(members.clone()),
                    depth + 1,
                    budget,
                )?,
            }
        }
    }
    Ok(())
}
