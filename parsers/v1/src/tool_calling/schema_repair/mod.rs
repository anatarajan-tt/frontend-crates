// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schema validation, repair and counters for parsed tool-call arguments.
//!
//! The GLM-4.7 wire format carries every argument as text, so the parser has to
//! decide each value's JSON type. When the result does not validate against the
//! tool's `parameters` schema (JSON Schema Draft 7), a client or an aggregator
//! scores the call as a schema mismatch.
//!
//! Behaviour is selected by the environment variable [`MODE_ENV`], read once:
//!
//! | value                         | effect                                                    |
//! |-------------------------------|-----------------------------------------------------------|
//! | unset, `0`, `off`, `false`    | nothing: output and cost identical to a build without this |
//! | `observe`                     | validate and count; never change the arguments            |
//! | `1`, `on`, `true`, `repair`   | repair without removing anything the model supplied a value for |
//! | `repair+drop_extra`           | as `repair`, and also drop properties the schema forbids  |
//!
//! Invariants of the repair modes:
//! - arguments that already validate are never touched;
//! - a repair is emitted only when the repaired arguments validate; otherwise the
//!   original arguments are emitted unchanged and the call is counted as invalid;
//! - a missing required argument is never invented;
//! - a `string` value is never converted to another type.
//!
//! Counters are process-wide atomics; [`snapshot`] and [`render_prometheus_text`]
//! expose them to the embedding frontend. A call is counted when the stream jail
//! emits it, not when it is parsed (the jail may parse the same text several times).

pub mod draft7;
mod repair;

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use serde_json::Value;

use draft7::Verdict;

/// Environment variable that selects the [`Mode`].
pub const MODE_ENV: &str = "DYN_GLM47_SCHEMA_REPAIR";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// No validation, no counters, no change.
    Off,
    /// Validate and count; arguments are never changed.
    Observe,
    /// Repair without discarding model-supplied values.
    Repair,
    /// `Repair`, and drop properties forbidden by `additionalProperties: false`.
    RepairDropExtra,
}

impl Mode {
    /// Parse the value of [`MODE_ENV`]. Unknown values mean `Off`.
    pub fn parse(value: &str) -> Mode {
        match value.trim().to_ascii_lowercase().as_str() {
            "observe" | "count" => Mode::Observe,
            "1" | "on" | "true" | "repair" => Mode::Repair,
            "repair+drop_extra" | "drop_extra" | "2" => Mode::RepairDropExtra,
            _ => Mode::Off,
        }
    }

    fn encode(self) -> u8 {
        match self {
            Mode::Off => 0,
            Mode::Observe => 1,
            Mode::Repair => 2,
            Mode::RepairDropExtra => 3,
        }
    }

    fn decode(value: u8) -> Mode {
        match value {
            1 => Mode::Observe,
            2 => Mode::Repair,
            3 => Mode::RepairDropExtra,
            _ => Mode::Off,
        }
    }
}

const MODE_UNSET: u8 = u8::MAX;
static MODE: AtomicU8 = AtomicU8::new(MODE_UNSET);

thread_local! {
    static MODE_OVERRIDE: Cell<Option<Mode>> = const { Cell::new(None) };
}

/// The process-wide mode: [`set_mode`] if called, else [`MODE_ENV`], read once.
pub fn mode() -> Mode {
    let current = MODE.load(Ordering::Relaxed);
    if current != MODE_UNSET {
        return Mode::decode(current);
    }
    let raw = std::env::var(MODE_ENV).unwrap_or_default();
    let parsed = Mode::parse(&raw);
    if parsed == Mode::Off
        && !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "off" | "false"
        )
    {
        tracing::warn!(
            variable = MODE_ENV,
            "unrecognised schema repair mode; schema repair stays off"
        );
    }
    // The first reader wins; a concurrent `set_mode` is not overwritten.
    let _ = MODE.compare_exchange(
        MODE_UNSET,
        parsed.encode(),
        Ordering::Relaxed,
        Ordering::Relaxed,
    );
    Mode::decode(MODE.load(Ordering::Relaxed))
}

/// Override the process-wide mode (embedders with their own configuration; tests).
pub fn set_mode(mode: Mode) {
    MODE.store(mode.encode(), Ordering::Relaxed);
}

/// Run `body` with `mode` in force on this thread only.
pub fn with_mode<T>(mode: Mode, body: impl FnOnce() -> T) -> T {
    struct Restore(Option<Mode>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MODE_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(MODE_OVERRIDE.with(|cell| cell.replace(Some(mode))));
    body()
}

pub(crate) fn effective_mode() -> Mode {
    MODE_OVERRIDE.with(Cell::get).unwrap_or_else(mode)
}

/// Why arguments fail Draft 7 validation (first failure found).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorClass {
    Type,
    Enum,
    Const,
    Required,
    AdditionalProperties,
    NumberRange,
    StringConstraint,
    ArrayConstraint,
    ObjectConstraint,
    Combinator,
    FalseSchema,
}

impl ErrorClass {
    pub const ALL: [ErrorClass; 11] = [
        ErrorClass::Type,
        ErrorClass::Enum,
        ErrorClass::Const,
        ErrorClass::Required,
        ErrorClass::AdditionalProperties,
        ErrorClass::NumberRange,
        ErrorClass::StringConstraint,
        ErrorClass::ArrayConstraint,
        ErrorClass::ObjectConstraint,
        ErrorClass::Combinator,
        ErrorClass::FalseSchema,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ErrorClass::Type => "type",
            ErrorClass::Enum => "enum",
            ErrorClass::Const => "const",
            ErrorClass::Required => "required",
            ErrorClass::AdditionalProperties => "additional_properties",
            ErrorClass::NumberRange => "number_range",
            ErrorClass::StringConstraint => "string_constraint",
            ErrorClass::ArrayConstraint => "array_constraint",
            ErrorClass::ObjectConstraint => "object_constraint",
            ErrorClass::Combinator => "combinator",
            ErrorClass::FalseSchema => "false_schema",
        }
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|class| *class == self).unwrap()
    }
}

/// What a repair did. One call may carry several kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepairKind {
    /// Text converted to the declared integer, number or boolean.
    ScalarCoerced,
    /// `null`/`None`/empty text converted to JSON null where the schema admits null.
    NullCoerced,
    /// Text mapped to the one enum member it matches after trimming, unquoting or case folding.
    EnumNormalized,
    /// A string holding JSON decoded for an array- or object-typed schema.
    JsonDecoded,
    /// A JSON string that itself holds the JSON array or object (double encoding).
    DoubleEncoded,
    /// Python-style literal (single quotes, `True`/`False`/`None`, trailing commas) decoded.
    LenientJson,
    /// Comma-separated text split and each item converted to the item schema's type.
    ArraySplitCoerced,
    /// A single value wrapped in a one-element array.
    ArrayWrapped,
    /// A number or boolean inside a container converted to the declared string.
    Stringified,
    /// An optional property whose value was null or empty, and invalid, left out.
    DroppedEmptyOptional,
    /// A property forbidden by `additionalProperties: false` left out.
    DroppedExtra,
    /// An argument pair the strict wire pattern skipped (whitespace between the
    /// key and value markers) recovered.
    PairRecovered,
}

impl RepairKind {
    pub const ALL: [RepairKind; 12] = [
        RepairKind::ScalarCoerced,
        RepairKind::NullCoerced,
        RepairKind::EnumNormalized,
        RepairKind::JsonDecoded,
        RepairKind::DoubleEncoded,
        RepairKind::LenientJson,
        RepairKind::ArraySplitCoerced,
        RepairKind::ArrayWrapped,
        RepairKind::Stringified,
        RepairKind::DroppedEmptyOptional,
        RepairKind::DroppedExtra,
        RepairKind::PairRecovered,
    ];

    pub fn label(self) -> &'static str {
        match self {
            RepairKind::ScalarCoerced => "scalar_coerced",
            RepairKind::NullCoerced => "null_coerced",
            RepairKind::EnumNormalized => "enum_normalized",
            RepairKind::JsonDecoded => "json_decoded",
            RepairKind::DoubleEncoded => "double_encoded",
            RepairKind::LenientJson => "lenient_json",
            RepairKind::ArraySplitCoerced => "array_split_coerced",
            RepairKind::ArrayWrapped => "array_wrapped",
            RepairKind::Stringified => "stringified",
            RepairKind::DroppedEmptyOptional => "dropped_empty_optional",
            RepairKind::DroppedExtra => "dropped_extra",
            RepairKind::PairRecovered => "pair_recovered",
        }
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|kind| *kind == self).unwrap()
    }
}

/// A set of [`RepairKind`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RepairKinds(u16);

impl RepairKinds {
    pub fn insert(&mut self, kind: RepairKind) {
        self.0 |= 1 << kind.index();
    }

    pub fn merge(&mut self, other: RepairKinds) {
        self.0 |= other.0;
    }

    pub fn contains(self, kind: RepairKind) -> bool {
        self.0 & (1 << kind.index()) != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn iter(self) -> impl Iterator<Item = RepairKind> {
        RepairKind::ALL
            .into_iter()
            .filter(move |kind| self.contains(*kind))
    }
}

/// How one call's arguments stand against the tool's schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchemaStatus {
    /// The arguments validated as parsed.
    Valid,
    /// The arguments were invalid and are emitted repaired; they now validate.
    Repaired,
    /// Invalid, emitted unchanged. `repairable` is true when a repair that
    /// validates exists but the mode (`observe`) did not apply it.
    Invalid { class: ErrorClass, repairable: bool },
    /// No schema for the tool, or a schema this validator cannot evaluate.
    Unchecked,
}

impl SchemaStatus {
    pub fn label(self) -> &'static str {
        match self {
            SchemaStatus::Valid => "valid",
            SchemaStatus::Repaired => "repaired",
            SchemaStatus::Invalid {
                repairable: false, ..
            } => "invalid",
            SchemaStatus::Invalid {
                repairable: true, ..
            } => "invalid_repairable",
            SchemaStatus::Unchecked => "unchecked",
        }
    }

    fn index(self) -> usize {
        match self {
            SchemaStatus::Valid => 0,
            SchemaStatus::Repaired => 1,
            SchemaStatus::Invalid {
                repairable: false, ..
            } => 2,
            SchemaStatus::Invalid {
                repairable: true, ..
            } => 3,
            SchemaStatus::Unchecked => 4,
        }
    }
}

const STATUS_LABELS: [&str; 5] = [
    "valid",
    "repaired",
    "invalid",
    "invalid_repairable",
    "unchecked",
];

/// The schema outcome for one parsed call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub status: SchemaStatus,
    /// Repairs applied (`Repaired`) or available but not applied (`Invalid { repairable: true }`).
    pub kinds: RepairKinds,
}

impl Outcome {
    pub(crate) const UNCHECKED: Outcome = Outcome {
        status: SchemaStatus::Unchecked,
        kinds: RepairKinds(0),
    };
}

/// One argument pair as the parser saw it.
pub(crate) struct ArgumentPair {
    pub key: String,
    /// The text between the value markers.
    pub raw: Option<String>,
    /// The JSON text the parser emits for this pair today.
    pub parsed_json: String,
    /// False when only the lenient pair pattern matched: today's output omits the pair.
    pub emitted_today: bool,
}

pub(crate) struct Processed {
    /// Replacement for the serialized arguments; `None` keeps today's text.
    pub arguments: Option<String>,
    pub outcome: Outcome,
}

/// Validate one call's arguments and, when the mode allows, repair them.
pub(crate) fn process(mode: Mode, schema: &Value, pairs: &[ArgumentPair]) -> Processed {
    let unchecked = Processed {
        arguments: None,
        outcome: Outcome::UNCHECKED,
    };
    if mode == Mode::Off {
        return unchecked;
    }
    let mut entries: Vec<repair::Entry> = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let Ok(value) = serde_json::from_str::<Value>(&pair.parsed_json) else {
            return unchecked;
        };
        entries.push(repair::Entry {
            key: pair.key.clone(),
            raw: pair.raw.clone(),
            value,
            emitted_today: pair.emitted_today,
            changed: false,
        });
    }
    let original = repair::to_object(entries.iter().filter(|entry| entry.emitted_today));
    let class = match draft7::validate(schema, schema, &original) {
        Verdict::Valid => {
            return Processed {
                arguments: None,
                outcome: Outcome {
                    status: SchemaStatus::Valid,
                    kinds: RepairKinds::default(),
                },
            };
        }
        Verdict::Unknown => return unchecked,
        Verdict::Invalid(class) => class,
    };
    let allow_drop_extra = mode == Mode::RepairDropExtra;
    let repaired =
        repair::repair_arguments(schema, entries, allow_drop_extra).filter(|(entries, _)| {
            draft7::validate(schema, schema, &repair::to_object(entries.iter())).is_valid()
        });
    match repaired {
        Some((entries, kinds)) if mode != Mode::Observe => Processed {
            arguments: Some(repair::serialize(&entries, pairs)),
            outcome: Outcome {
                status: SchemaStatus::Repaired,
                kinds,
            },
        },
        Some((_, kinds)) => Processed {
            arguments: None,
            outcome: Outcome {
                status: SchemaStatus::Invalid {
                    class,
                    repairable: true,
                },
                kinds,
            },
        },
        None => Processed {
            arguments: None,
            outcome: Outcome {
                status: SchemaStatus::Invalid {
                    class,
                    repairable: false,
                },
                kinds: RepairKinds::default(),
            },
        },
    }
}

// ---------------------------------------------------------------------------
// Outcome registry: parser -> emission point.
// ---------------------------------------------------------------------------

const MAX_PENDING_OUTCOMES: usize = 8192;

#[derive(Default)]
struct Pending {
    by_id: HashMap<String, Outcome>,
    order: VecDeque<String>,
}

static PENDING: Mutex<Option<Pending>> = Mutex::new(None);

/// Remember the outcome of a parsed call until the jail emits it. Bounded: the
/// oldest entries are forgotten (a re-parsed or filtered call is never emitted).
pub(crate) fn register(id: &str, outcome: Outcome) {
    let mut guard = PENDING.lock().unwrap_or_else(|poison| poison.into_inner());
    let pending = guard.get_or_insert_with(Pending::default);
    if pending.by_id.insert(id.to_string(), outcome).is_none() {
        pending.order.push_back(id.to_string());
    }
    while pending.order.len() > MAX_PENDING_OUTCOMES {
        if let Some(oldest) = pending.order.pop_front() {
            pending.by_id.remove(&oldest);
        }
    }
}

/// The outcome registered for a parsed call id, if it is still pending.
pub fn pending_outcome(id: &str) -> Option<Outcome> {
    let guard = PENDING.lock().unwrap_or_else(|poison| poison.into_inner());
    guard
        .as_ref()
        .and_then(|pending| pending.by_id.get(id).copied())
}

/// Count a call at the point it is emitted to the client. A call with no
/// registered outcome (mode off, or another parser) is not counted.
pub fn record_emitted(id: &str) {
    let outcome = {
        let mut guard = PENDING.lock().unwrap_or_else(|poison| poison.into_inner());
        let Some(pending) = guard.as_mut() else {
            return;
        };
        let Some(outcome) = pending.by_id.remove(id) else {
            return;
        };
        // `order` keeps the stale id; eviction tolerates ids already removed.
        outcome
    };
    count(outcome);
}

// ---------------------------------------------------------------------------
// Counters.
// ---------------------------------------------------------------------------

static EMITTED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static REPAIRS_APPLIED: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static REPAIRS_AVAILABLE: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static INVALID: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

fn count(outcome: Outcome) {
    EMITTED[outcome.status.index()].fetch_add(1, Ordering::Relaxed);
    match outcome.status {
        SchemaStatus::Repaired => {
            for kind in outcome.kinds.iter() {
                REPAIRS_APPLIED[kind.index()].fetch_add(1, Ordering::Relaxed);
            }
        }
        SchemaStatus::Invalid { class, repairable } => {
            INVALID[class.index()].fetch_add(1, Ordering::Relaxed);
            if repairable {
                for kind in outcome.kinds.iter() {
                    REPAIRS_AVAILABLE[kind.index()].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        SchemaStatus::Valid | SchemaStatus::Unchecked => {}
    }
}

/// Counter of emitted tool calls by schema status.
pub const METRIC_EMITTED: &str = "dynamo_frontend_tool_calls_emitted_total";
/// Counter of repairs by kind; `applied="false"` are repairs `observe` mode found but did not apply.
pub const METRIC_REPAIRS: &str = "dynamo_frontend_tool_call_repairs_total";
/// Counter of calls emitted with schema-invalid arguments, by Draft 7 error class.
pub const METRIC_INVALID: &str = "dynamo_frontend_tool_call_schema_invalid_total";

/// One counter sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    pub name: &'static str,
    pub help: &'static str,
    pub labels: Vec<(&'static str, &'static str)>,
    pub value: u64,
}

const HELP_EMITTED: &str =
    "Tool calls emitted to clients, by Draft 7 validity of their arguments against the tool schema";
const HELP_REPAIRS: &str = "Tool-call argument repairs by kind (a call may carry several)";
const HELP_INVALID: &str =
    "Tool calls emitted with arguments that fail the tool schema, by first Draft 7 error class";

/// Every counter, including zeros, in a stable order.
pub fn snapshot() -> Vec<Sample> {
    let mut samples = Vec::new();
    for (index, status) in STATUS_LABELS.into_iter().enumerate() {
        samples.push(Sample {
            name: METRIC_EMITTED,
            help: HELP_EMITTED,
            labels: vec![("parser", "glm47"), ("schema", status)],
            value: EMITTED[index].load(Ordering::Relaxed),
        });
    }
    for kind in RepairKind::ALL {
        for (applied, counters) in [("true", &REPAIRS_APPLIED), ("false", &REPAIRS_AVAILABLE)] {
            samples.push(Sample {
                name: METRIC_REPAIRS,
                help: HELP_REPAIRS,
                labels: vec![
                    ("parser", "glm47"),
                    ("kind", kind.label()),
                    ("applied", applied),
                ],
                value: counters[kind.index()].load(Ordering::Relaxed),
            });
        }
    }
    for class in ErrorClass::ALL {
        samples.push(Sample {
            name: METRIC_INVALID,
            help: HELP_INVALID,
            labels: vec![("parser", "glm47"), ("error_class", class.label())],
            value: INVALID[class.index()].load(Ordering::Relaxed),
        });
    }
    samples
}

/// The counters in the Prometheus text exposition format.
pub fn render_prometheus_text() -> String {
    let mut out = String::new();
    let mut last = "";
    for sample in snapshot() {
        if sample.name != last {
            out.push_str(&format!(
                "# HELP {} {}\n# TYPE {} counter\n",
                sample.name, sample.help, sample.name
            ));
            last = sample.name;
        }
        let labels: Vec<String> = sample
            .labels
            .iter()
            .map(|(name, value)| format!("{name}=\"{value}\""))
            .collect();
        out.push_str(&format!(
            "{}{{{}}} {}\n",
            sample.name,
            labels.join(","),
            sample.value
        ));
    }
    out
}
