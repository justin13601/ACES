## Configuration Language Specification

This document specifies the configuration language for the automatic extraction of task dataframes and cohorts
from structured EHR data organized either via the [MEDS](https://github.com/Medical-Event-Data-Standard/meds)
format (recommended) or the [ESGPT](https://eventstreamml.readthedocs.io/en/latest/) format. This extraction
system works by defining a configuration object that details the underlying concepts, inclusion/exclusion, and
labeling criteria for the cohort/task to be extracted, then using a recursive algorithm to identify all
realizations of valid patient time-ranges of data that satisfy those constraints from the raw data. For more
details on the recursive algorithm, see [Algorithm Design](https://eventstreamaces.readthedocs.io/en/latest/technical.html#algorithm-design).

As indicated above, these cohorts are specified through a combination of concepts (realized as event
_predicate_ functions, _aka_ "predicates") which are _dataset specific_ and inclusion/exclusion/labeling
criteria which, conditioned on a set of predicate definitions, are _dataset agnostic_.

Predicates are currently limited to "count" predicates, which are predicates that count the number of times a
boolean condition is satisfied over a given time window, which can either be a single timestamp, thus tracking
whether how many observations there were that satisfied the boolean condition in that event (_aka_ at that
timestamp) or over 1-dimensional windows. In the future, predicates may expand to include other notions of
functional characterization, such as tracking the average/min/max value a concept takes on over a time-period,
etc.

Constraints are specified in terms of time-points that can be bounded by events that satisfy predicates or
temporal relationships on said events. The windows between these time-points can then either be constrained to
contain events that satisfy certain aggregation functions over predicates for these time frames.

______________________________________________________________________

In the machine form used by ACES, the configuration file consists of three parts:

- `predicates`, stored as a dictionary from string predicate names (which must be unique) to either
  {py:class}`aces.config.PlainPredicateConfig` objects, which store raw predicates with no dependencies on other predicates, or
  {py:class}`aces.config.DerivedPredicateConfig` objects, which store predicates that build on other predicates.
- `trigger`, stored as a string to `EventConfig`
- `windows`, stored as a dictionary from string window names (which must be unique) to {py:class}`aces.config.WindowConfig`
  objects.

Below, we will detail each of these configuration objects.

A configuration file can also declare the ACES versions it is written for, with an optional top-level
`aces_version` key holding a [PEP 440](https://peps.python.org/pep-0440/#version-specifiers) version range.
Quote it, as YAML reads a leading `>` as the start of a block of text:

```yaml
aces_version: '>=0.8.2'
```

When the configuration is loaded, the installed ACES version is checked against this range before anything
else, and loading fails with a clear error if it does not match (e.g., `This config requires ACES >=0.8.2, but 0.8.1 is installed.`). Releases can change the cohort an unchanged configuration extracts (e.g., the window
bounds in 0.8.0, or the handling of `MEDS_BIRTH` rows in 0.8.0 to 0.8.2), so declaring a version keeps a
configuration from silently giving a different cohort elsewhere. ACES versions from before this key was added
reject it as an unrecognized key, so a configuration that declares a version also fails on those, rather than
running unchecked. Development builds made after a release satisfy a range starting at that release (e.g.,
`0.8.3.dev1` satisfies `>=0.8.2`).

______________________________________________________________________

### Predicates: `PlainPredicateConfig` and `DerivedPredicateConfig`

#### {py:class}`aces.config.PlainPredicateConfig`: Configuration of Predicates that can be Computed Directly from Raw Data

These configs consist of the following four fields:

- `code`: The string expression for the code object that is relevant for this predicate. An
  observation will only satisfy this predicate if there is an occurrence of this code in the observation.
  The field can additionally be a dictionary with either a `regex` key and the value being a regular
  expression (satisfied if the regular expression evaluates to True), or a `any` key and the value being a
  list of strings (satisfied if there is an occurrence for any code in the list). For MEDS data, it can also
  be a dictionary with a `descendants_of` key and a list of codes, which is satisfied by those codes and all
  of their descendants: ACES follows the `parent_codes` links in the dataset's `metadata/codes.parquet` file
  (looked up in the parent directories of the data path) and rewrites the predicate as an `any` list. Only
  links present in that file are followed, so how complete the expansion is depends on how the MEDS ETL
  filled in `parent_codes`. The number of matched codes is logged.

  > [!NOTE]
  > Each individual definition of `PlainPredicateConfig` and `code` will generate a separate predicate
  > column. Thus, for memory optimization, it is strongly recommended to match multiple values using either
  > the List of Values or Regular Expression formats whenever possible.

- `value_min`: If specified, an observation will only satisfy this predicate if the occurrence of the
  underlying `code` with a reported numerical value that is either greater than or greater than or equal to
  `value_min` (with these options being decided on the basis of `value_min_inclusive`, where
  `value_min_inclusive=True` indicating that an observation satisfies this predicate if its value is greater
  than or equal to `value_min`, and `value_min_inclusive=False` indicating a greater than but not equal to
  will be used).

- `value_max`: If specified, an observation will only satisfy this predicate if the occurrence of the
  underlying `code` with a reported numerical value that is either less than or less than or equal to
  `value_max` (with these options being decided on the basis of `value_max_inclusive`, where
  `value_max_inclusive=True` indicating that an observation satisfies this predicate if its value is less
  than or equal to `value_max`, and `value_max_inclusive=False` indicating a less than but not equal to
  will be used).

- `value_min_inclusive`: See `value_min`

- `value_max_inclusive`: See `value_max`

- `other_cols`: This optional field accepts a 1-to-1 dictionary of column names to column values, and can be
  used to specify further constraints on other columns (ie., not `code`) for this predicate. For MEDS data,
  like `code`, each value can also be a dictionary with a `regex` or an `any` key (e.g.,
  `text_value: {regex: "^1[4-9][0-9]/"}`).

A given observation will be gauged to satisfy or fail to satisfy this predicate in one of two ways, depending
on its source format.

1. If the source data is in [MEDS](https://github.com/Medical-Event-Data-Standard/meds) format
   (recommended), then the `code` will be checked directly against MEDS' `code` field and the `value_min`
   and `value_max` constraints will be compared against MEDS' `numeric_value` field.

   > [!NOTE]
   > This syntax does not currently support defining predicates that also rely on matching other, optional
   > fields in the MEDS syntax; if this is a desired feature for you, please let us know by filing a GitHub
   > issue or pull request or upvoting any existing issue/PR that requests/implements this feature, and we
   > will add support for this capability.

2. If the source data is in [ESGPT](https://eventstreamml.readthedocs.io/en/latest/) format, then the
   `code` will be interpreted in the following manner:
   a. If the code contains a `"//"`, it will be interpreted as being a two element list joined by the
   `"//"` character, with the first element specifying the name of the ESGPT measurement under
   consideration, which should either be of the multi-label classification or multivariate regression
   type, and the second element being the name of the categorical key corresponding to the code in
   question within the underlying measurement specified. If either of `value_min` and `value_max` are
   present, then this measurement must be of a multivariate regression type, and the corresponding
   `values_column` for extracting numerical observations from ESGPT's `dynamic_measurements_df` will be
   sourced from the ESGPT dataset configuration object.
   b. If the code does not contain a `"//"`, it will be interpreted as a direct measurement name that must
   be of the univariate regression type and its value, if needed, will be pulled from the corresponding
   column.

#### {py:class}`aces.config.DerivedPredicateConfig`: Configuration of Predicates that Depend on Other Predicates

These configuration objects consist of only a single string field--`expr`--which contains a limited grammar of
accepted operations that can be applied to other predicates, containing precisely the following:

- `and(pred_1_name, pred_2_name, ...)`: Asserts that all of the specified predicates must be true.
- `or(pred_1_name, pred_2_name, ...)`: Asserts that any of the specified predicates must be true.

`and`'s and `or`'s cannot be written inside one another in a single `expr`, but a derived predicate can use
other derived predicates as inputs, to any depth (e.g., `or(abnormal_lab_male, abnormal_lab_female)`, where both
inputs are themselves derived predicates). A derived predicate can also combine predicates from
`patient_demographics` with plain predicates (e.g., `and(abnormal_lab_male_range, male)`), in which case the
demographic's value applies to all of the subject's events.

> [!NOTE]
> Derived predicates are evaluated per event, i.e., per unique `(subject_id, timestamp)`, _after_ the counts
> of the plain predicates have been summed over all rows (measurements) that share that timestamp. This has
> two consequences:
>
> - `and(A, B)` is true at a timestamp if `A` and `B` are each satisfied by some row at that timestamp, not
>   necessarily by the same row. For example, `and(creatinine, high_potassium)` is true when a creatinine and a
>   high potassium are recorded at the same time. To require a code and a value range on the same
>   measurement, put both in one plain predicate (`code` together with `value_min`/`value_max`).
> - A derived predicate counts at most once per timestamp, whereas a plain predicate counts every matching
>   row. For example, two high potassium measurements at one timestamp count 2 for `high_potassium` but 1
>   for `and(creatinine, high_potassium)`.

#### {py:class}`aces.config.WithinPredicateConfig`: Counts of Another Predicate Around Each Event

A `within` predicate is true at an event when another predicate occurs a given number of times in a window
relative to that event's timestamp. Combined with the event in `and(...)`, it qualifies that event, e.g. "a heart
failure diagnosis confirmed by another one within a year", "a diagnosis with no type 1 diabetes recorded before
it", or "a diagnosis at age 18 or older". This differs from a window constraint (`has`), which is anchored at the
trigger or a window boundary: a `within` predicate is anchored at every event, so it can qualify the label event
anywhere in the target window.

```yaml
predicates:
  hf: {code: {regex: ^DIAGNOSIS//ICD//10CM//I50}}
  t1dm: {code: {regex: ^DIAGNOSIS//ICD//10CM//E10}}
  birth: {code: MEDS_BIRTH}
  hf_again_within_1y:
    within: {of: hf, start: 1d, end: 365d} # at least 1 (the default) other hf 1-365 days later
  no_t1dm_before:
    within: {of: t1dm, start: null, end: 0d, max: 0} # none on or before the event
  adult:
    within: {of: birth, start: null, end: -6570d, truncate: 1y} # YEAR(event) - YEAR(birth) >= 18
  hf_confirmed: {expr: 'and(hf, hf_again_within_1y, no_t1dm_before, adult)'}
```

Fields of `within`:

- `of` (required): the predicate counted: a plain or derived predicate, another `within` predicate, or one
  of `_ANY_EVENT`, `_RECORD_START`, `_RECORD_END`. It cannot be a static predicate (use `and(...)`).
- `start`, `end`: the window bounds relative to the event's timestamp `t`, as durations with an optional
  leading `-` (`-30d`, `1d 12h`, `0d`), or `null` for no bound. Defaults: `null`.
- `start_inclusive`, `end_inclusive`: whether an `of` event exactly at `t + start` / `t + end` counts.
  Defaults: `true`.
- `min`, `max`: the predicate is true when the count is in `[min, max]`. `min` defaults to 1, or to 0 when
  `max` is given (`max: 0` alone means "absent"); `max` defaults to no upper bound.
- `truncate`: an optional [polars duration](https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.Expr.dt.truncate.html)
  (`1d`, `1h`, `1y`) to which every timestamp, the event's and the counted ones', is floored first. With
  `truncate: 1d`, `start: -1d, end: 1d` means the previous, same or next calendar day (OMOP-style dates). It
  must be more than zero and at most about 292 years.

Semantics:

1. The count sums the `of` column over the subject's rows in the window: plain predicates count matching
   measurements (two rows at one timestamp count twice), derived predicates count timestamps (they are 0/1),
   and `_ANY_EVENT` counts timestamps with an event other than `MEDS_BIRTH`.
2. If the window contains `t` (e.g. `start: null, end: 0d`), the event's own `of` count is included; use
   `end: 0d, end_inclusive: false` for "strictly before".
3. Like the other derived predicates, it is evaluated per `(subject_id, timestamp)` row, after the plain
   predicates and before the windows, and only at rows that exist; null-time (static) rows get 0. A zero-length
   window (`start == end`) needs both bounds inclusive; `start > end` and `min: 0` without `max` (always true)
   are rejected.
4. Used inside `and(event, ...)`, it is non-zero only at that event's rows and the result does not depend on
   which other rows exist. Used on its own (as the trigger, the label or in `has`), it is evaluated at every
   row, including rows that match no predicate, so ACES does not prune such rows for that task (nor when it is
   counted by another `within` predicate). Window summaries still list every predicate column; for `within`
   columns, and predicates derived from them, those counts are counts of the rows that exist.

> [!WARNING]
> A `within` predicate whose window can reach past the event (`end` after `0d`, no `end`, or `end: 0d` inclusive
> with `truncate`, which counts later events of the same day) looks into the future of the row it is evaluated
> at, and so does every predicate derived from it, directly or through another `within`. That is expected in the
> label, but in the trigger or in a window other than the label window it makes the cohort depend on data
> recorded after the event, possibly after the prediction time. ACES logs a warning when a config does that; end
> the window at or before the event (`end: 0d` or earlier; with `truncate`, `end_inclusive: false`) unless the
> look-ahead is intended.

A plain predicate can still filter a MEDS column named `within`, as any other extra column: with `code` present,
`within: night` or `within: {regex: ...}` is a column filter, not a `within` predicate.

#### {py:class}`aces.config.DuringPredicateConfig`: Whether Each Event Lies Inside an Interval

A `during` predicate is true at an event that lies inside an interval opened by one predicate and closed by
another, such as a hospital stay. Combined with the event in `and(...)`, it qualifies that event, e.g. "a
diabetic ketoacidosis diagnosis recorded during an inpatient or emergency stay":

```yaml
predicates:
  admission: {code: {regex: ^HOSPITAL_ADMISSION}}
  discharge: {code: {regex: ^HOSPITAL_DISCHARGE}}
  ed_registration: {code: ED_REGISTRATION}
  ed_out: {code: ED_OUT}
  dka: {code: {regex: '^DIAGNOSIS//ICD//10CM//E1[013]1'}}
  in_hospital:
    during: {opens: admission, closes: discharge}
  in_ed:
    during: {opens: ed_registration, closes: ed_out}
  in_stay: {expr: 'or(in_hospital, in_ed)'}
  dka_in_stay: {expr: 'and(dka, in_stay)'}
```

Fields of `during`:

- `opens`, `closes` (required): the predicates whose events open and close the interval. They must differ
  and cannot be static.
- `start_inclusive`, `end_inclusive`: whether an event at the opening / closing timestamp is inside.
  Defaults: `true` (so a diagnosis timed at the discharge of its stay is inside the stay).
- `truncate`: an optional polars duration (`1d`) to which every timestamp is floored first; with `1d`, events
  anywhere on the admission or discharge day are inside, as with OMOP visit dates. It must be more than zero
  and at most about 292 years.

Semantics: the interval state is a forward scan over each subject's (truncated) timestamps. At a timestamp
with `a` opens and `b` closes events (the sums of the two predicates' columns there), the interval is open
afterwards if `a > b`, closed if `a < b`, and unchanged if `a = b`. Without ties this is the latest event: an
`opens` while already inside keeps the interval open and a single `closes` closes it. Ties, which date-only
data makes common, are read from the state before the timestamp: the closes first end the interval that was
open, each further close ends a zero-length interval with one of the opens, and an open left over starts a
new interval. So with `truncate: 1d`:

| before day D | on day D                               | after day D |
| ------------ | -------------------------------------- | ----------- |
| inside       | a stay closes, the next one opens      | inside      |
| outside      | a one-day stay                         | outside     |
| inside       | a stay closes, a one-day stay          | outside     |
| outside      | a one-day visit and a longer stay open | inside      |

With `truncate`, all events on one day are one timestamp: their order within the day is not used. Every
event of a plain predicate counts, duplicates included, so a tie depends on what `opens` and `closes` match (a
derived `and()`/`or()` counts once per timestamp, as its column is 0 or 1). `opens` and `closes`
work best as clean start and end events of one kind of interval. If `opens` also matches events that are not
interval starts (e.g. drug administrations), then an `opens` on the day an open interval closes keeps it open,
and more `opens` than `closes` on a day open it.

An event at time `t` is inside if the interval was open before `t` and nothing closes at `t` (or
`end_inclusive`), or if something opens at `t` (and `start_inclusive`) and the interval is open after `t`, or
if both flags are set and something opens and closes at `t` (a zero-length interval). Like other derived
predicates, it is evaluated per `(subject_id, timestamp)` row, only at rows that exist, and is 0 on null-time
rows. Used inside `and(event, ...)` its value does not depend on which other rows exist; used on its own (as
the trigger, the label or in `has`), or as an input of another `during` predicate, it makes ACES keep every row
for that task (no pruning). Window summaries count `during` columns, and predicates derived from them, over the
rows that exist.

A plain predicate can still filter a MEDS column named `during`, as any other extra column: with `code` present,
`during: night` or `during: {regex: ...}` is a column filter, not a `during` predicate.

______________________________________________________________________

### Events: {py:class}`aces.config.EventConfig`

The event config consists of only a single field, `predicate`, which specifies the predicate that must be
observed with value greater than one to satisfy the event. There can only be one defined "event" with an
"EventConfig" in a valid configuration, and it will define the "trigger" event of the cohort.

The value of its field can be any defined predicate.

To predict at regular intervals instead (e.g., every hour of an ICU stay), the trigger can be given as a
dictionary with an `every` field (a time span, e.g. `1h`) and, optionally, an `until` predicate:

```yaml
trigger:
  predicate: icu_admission
  every: 1h
  until: icu_discharge
```

Each `predicate` event then starts a series of trigger times every `every`, starting at the event itself and
running up to (but excluding) the next `until` or `predicate` event, whichever comes first, or up to (and
including) the end of the subject's record if neither follows. An `until` event at the same time as the
`predicate` event does not end its series (e.g., a transfer recorded as a discharge and an admission at the
same time). Trigger times that do not coincide with an existing event are added as empty events, so they do
not change any window's predicate counts. To skip the first hours of a stay, add a window
constraint, e.g. a window `start: end - 4h, end: trigger` with `icu_admission: (None, 0)`.

______________________________________________________________________

### Windows: {py:class}`aces.config.WindowConfig`

Windows contain a tracking `name` field, and otherwise are specified with two parts: (1) A set of four
parameters (`start`, `end`, `start_inclusive`, and `end_inclusive`) that specify the time range of the window,
and (2) a set of constraints specified through two fields, dictionary of constraints (the `has` field) that
specify the constraints that must be satisfied over the defined predicates for a possible realization of this
window to be valid.

#### Time Range Fields

##### `start` and `end`

Valid windows always progress in time from the `start` field to the `end` field. These two fields define, in
symbolic form, the relationship between the start and end time of the window. These two fields must obey the
following rules:

1. _Linkage to other windows_: Firstly, exactly one of these two fields must reference an external event, as
   specified either through the name of the trigger event or the start or end event of another window. The other
   field must either be `null`/`None`/omitted (which has a very specific meaning, to be explained shortly) or
   must reference the field that references the external event.

2. _Linkage reference language_: Secondly, for both events, regardless of whether they reference an external
   event or an internal event, that reference must be expressed in one of the following ways.

   1. `$REFERENCING = $REFERENCED + $TIME_DELTA`, `$REFERENCING = $REFERENCED - $TIME_DELTA`, etc.
      In this case, the referencing event (either the start or end of the window) will be defined as occurring
      exactly `$TIME_DELTA` either after or before the event being referenced (either the external event or the
      end or start of the window).

      > [!NOTE]
      > If `$REFERENCED` is the `start` field, then `$TIME_DELTA` must be positive, and if
      > `$REFERENCED` is the `end` field, then `$TIME_DELTA` must be negative to preserve the time ordering of
      > the window fields.

   2. `$REFERENCING = $REFERENCED -> $PREDICATE`, `$REFERENCING = $REFERENCED <- $PREDICATE`
      In this case, the referencing event will be defined as the next or previous event satisfying the
      predicate, `$PREDICATE`.

      > [!NOTE]
      > If the `$REFERENCED` is the `start` field, then the "next predicate
      > ordering" (`$REFERENCED -> $PREDICATE`) must be used, and if the `$REFERENCED` is the `end` field, then
      > the "previous predicate ordering" (`$REFERENCED <- $PREDICATE`) must be used to preserve the time
      > ordering of the window fields. These forms can lead to windows being defined as single point events, if
      > the `$REFERENCED` event itself satisfies `$PREDICATE` and the appropriate constraints are satisfied and
      > inclusive values are set.

   3. `$REFERENCING = $REFERENCED`
      In this case, the referencing event will be defined as the same event as the referenced event.

3. _`null`/`None`/omitted_: If `start` is `null`/`None`/omitted, then the window will start at the beginning of
   the patient's record. If `end` is `null`/`None`/omitted, then the window will end at the end of the patient's
   record. In either of these cases, the other field must reference an external event, per rule 1.

##### `start_inclusive` and `end_inclusive`

These two fields specify whether the start and end of the window are inclusive or exclusive, respectively.
This applies both to whether they are included in the calculation of the predicate values over the windows,
but also, in the `$REFERENCING = $REFERENCED -> $PREDICATE` and `$REFERENCING = $PREDICATE -> $REFERENCED`
cases, to which events are possible to use for valid next or prior `$PREDICATE` events. E.g., if we have that
`start_inclusive=False` and the `end` field is equal to `start -> $PREDICATE`, and it so happens that the
`start` event itself satisfies `$PREDICATE`, the fact that `start_inclusive=False` will mean that we do not
consider the `start` event itself to be a valid start to any window that ends at the same `start` event, as
its timestamp when considered as the prospective "window start timestamp" occurs "after" the effective
timestamp of itself when considered as the `$PREDICATE` event that marks the window end given that
`start_inclusive=False` and thus we will think of the window as truly starting an iota after the timestamp of
the `start` event itself.

#### Constraints Field

The constraints field is a dictionary that maps predicate names to tuples of the form `(min_valid, max_valid)`
that define the valid range the count of observations of the named predicate that must be found in a window
for it to be considered valid. Either `min_valid` or `max_valid` constraints can be `None`, in which case
those endpoints are left unconstrained. Likewise, unreferenced predicates are also left unconstrained.

> [!NOTE]
> As predicate counts are always integral, this specification does not need an additional
> inclusive/exclusive endpoint field, as one can simply increment the bound by one in the appropriate direction
> to achieve the result. Instead, this bound is always interpreted to be inclusive, so a window would satisfy
> the constraint for predicate `name` with constraint `name: (1, 2)` if the count of observations of predicate
> `name` in a window was either 1 or 2. All constraints in the dictionary must be satisfied on a window for it
> to be included.

______________________________________________________________________

### Reusing parts of a task: `includes`

Variants of a task often differ from the original in a few lines, such as one extra constraint. Rather than
copying the whole file, a configuration can list other YAML files under `includes`, as one path or a list of
paths relative to the file itself. ACES merges them in order and then merges the file's own keys on top:

- mappings (`predicates`, `windows`, a window's `has`, `metadata`, ...) merge key by key, recursively;
- any other value (a string, number, list or `null`) replaces the earlier one, so a list such as
  `supported_datasets` is replaced, not extended;
- keys cannot be removed, so a partial can add or change predicates, windows and constraints, but not delete
  them.

An included file need not be a complete task: a _partial_ holds only the part it changes, and may itself list
`includes`. For example, a partial that excludes patients who die in the target window,
`partials/death_censored.yaml`:

```yaml
predicates:
  death:
    code: MEDS_DEATH
windows:
  target:
    has:
      death: (None, 0)
```

and a variant of a task that uses it, `tasks/my_task_death_censored.yaml`:

```yaml
includes:
  - my_task.yaml
  - ../partials/death_censored.yaml
metadata:
  description: my_task, excluding patients who die in the target window.
```

The variant extracts exactly what the merged configuration would if written out in full, and a
`predicates_path` overrides its predicates as it would for any other task. To see the merged configuration,
call {py:func}`aces.config.load_config_dict`, which is also how tools that read a task's `metadata` should
read a file that uses `includes`.
