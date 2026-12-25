# ToolSelect Catalog Design & Representation Decisions (Phase 2)

> **Status:** Implemented in Phase 2 (`catalog/tools_v1.json`, `src/toolselect/catalog.py`). No labeled dataset or trained model exists yet.

---

## 1. Choosing the Catalog Representation

We evaluated four candidate ways to author, validate, and distribute the 30-tool catalog:

| Option | Strengths | Weaknesses | Decision |
| --- | --- | --- | --- |
| **Canonical JSON (`catalog/tools_v1.json`)** | Strict, unambiguous typing (no YAML implicit boolean/date coercion); native Python stdlib & browser/TypeScript support; directly mirrors JSON Schema and MCP `tools/list`; deterministic canonical serialization for SHA-256 hashing; zero code execution when loading untrusted catalogs. | No inline comments; slightly more verbose quoting for long descriptions. | **Selected as authoritative storage format.** |
| **YAML** | Supports inline comments and clean multiline strings; matches `configs/project.yaml`. | Subtle YAML 1.1 type footguns (e.g., `on`/`off`/`yes`/`no` silently coerced to booleans, unquoted escape pitfalls); inconsistent round-tripping across parsers; requires a YAML parser in JS/TS or external tools; slower parsing. | **Rejected for catalog storage** (retained only for small human-edited runtime config `configs/project.yaml`). |
| **Python-native definitions** | IDE autocomplete, refactoring, and static typing directly at authoring time. | Mixes data with executable code—unsafe for dynamically imported/untrusted catalogs; harder to hash canonically across Python versions; non-portable to future TypeScript UI or MCP services; awkward dataset-version diffs. | **Rejected as storage format.** |
| **Pydantic v2 models** | Strong runtime validation, strict `extra="forbid"`, cross-field invariant enforcement, frozen immutability, typed accessors, clean error diagnostics. | Not a standalone serialized on-disk snapshot format. | **Selected as runtime contract & validation layer** over JSON. |

### Resulting Single-Source-of-Truth Architecture

- **On disk:** `catalog/tools_v1.json` holds the single authoritative catalog snapshot (`schema_version`, `catalog_id`, `catalog_version`, 6 `domains`, 30 `tools`).
- **In Python:** `src/toolselect/catalog.py` validates every invariant with frozen Pydantic v2 models (`ToolCatalog`, `ToolDefinition`, `ToolInputSchema`, `ParameterSchema`).
- **Zero schema duplication:** Each tool stores **one** canonical `input_schema` (restricted JSON Schema object).
  - `tool.required_parameters` and `tool.optional_parameters` are derived read-only properties.
  - `tool.to_mcp_tool()` and `catalog.to_mcp_tools()` derive MCP-compatible `{name, description, inputSchema}` objects directly from the canonical schema.

---

## 2. Extensibility & Future Growth

- Adding a new tool normally requires only adding one validated entry to a new versioned catalog file (e.g., `catalog/tools_v2.json`), updating any `confused_with` references if relevant, and running `toolselect validate-catalog` + `pytest`.
- Unrelated modules (`config.py`, `logging_utils.py`, future inference/ranker layers) do not hardcode tool lists or class indices.
- `load_catalog(path)` accepts any catalog file path explicitly. If the catalog grows beyond ~100–200 tools, a directory-based loader merging per-domain JSON files can be added behind the same `ToolCatalog` contract without changing downstream consumers.

---

## 3. Enforced Invariants

`src/toolselect/catalog.py` fails loudly (`CatalogError`) on any of the following:

1. Unsupported `schema_version` (currently only `"1.0.0"`).
2. Malformed SemVer (`MAJOR.MINOR.PATCH`) on `catalog_version` or tool `version`.
3. Duplicate `domain_id` or duplicate `tool_id` entries.
4. `tool_id` format mismatch (must be `<domain>.<action>` in lower `snake_case`, with prefix matching `domain`).
5. Undefined `domain`, `confused_with`, `replacement_tool_id`, or `negative_examples[].better_tool_id` cross-references, or self-references.
6. Invalid or wildcard permissions (must match `segment:segment[:segment]...`, lowercase only, no `*`, no duplicates).
7. Policy contradictions:
   - `operation == "read"` must have `risk_level == "low"` and `confirmation_policy == "none"`.
   - `risk_level` in `{"high", "critical"}` must have `confirmation_policy == "required"`.
   - `availability == "deprecated"` must include `deprecation_note` or `replacement_tool_id`.
8. Malformed JSON Schema definitions:
   - `required` referencing missing properties or containing duplicates.
   - Non-`array` using `items`/`minItems`/`maxItems`, or `array` missing `items`.
   - Non-numeric types using `minimum`/`maximum`, or `minimum > maximum`.
   - Non-string types using `minLength`/`maxLength`/`pattern`/`format`, invalid regex `pattern`, or `minLength > maxLength`.
   - Non-`object` using nested `properties`/`required`/`additionalProperties`.
   - `enum` empty, containing duplicates, or containing values incompatible with `type` (strictly distinguishing `bool` from `int`).
   - `default` incompatible with `type` or missing from `enum`.
9. Duplicate or overlapping `positive_examples` and `negative_examples`.

---

## 4. Deterministic Ordering & Hashing

- On validation, `ToolCatalog` sorts `domains` by `domain_id` and `tools` by `tool_id`.
- `ToolDefinition` sorts `required_permissions` and `confused_with`.
- `to_json_schema()` sorts `properties` keys and `required` names.
- `content_hash()` computes SHA-256 over compact UTF-8 canonical JSON (`sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=False`).
- Reordering JSON keys, domains, or tools in the source file leaves `content_hash()` unchanged; editing any semantic field (description, parameter bound, enum, risk tier, permission, availability) produces a completely different digest.

---

## 5. Versioning & Backward Compatibility Policy

- `schema_version` versions the **catalog container format** itself (`1.0.0`). Breaking structural changes bump the major version and require an explicit loader update.
- `catalog_version` versions the **set of tool definitions** (`1.0.0`):
  - **PATCH:** typo fixes or clarifying wording that does not alter tool boundaries or schemas.
  - **MINOR:** backward-compatible additions (new tool, new optional parameter, expanded positive/negative examples).
  - **MAJOR:** breaking changes (renaming/removing a `tool_id`, removing/renaming parameters, making optional parameters required, changing tool semantics).
- Future datasets, trained models, and evaluation reports must record both `catalog_version` and `content_hash()`.

---

## 6. Risk Tiers & Domain Summary (v1.0.0 — 30 Tools)

Each of the 6 domains contains **5 tools**: `commerce`, `communication`, `documents`, `finance`, `projects`, and `support`.

- **Low risk (17 tools):** all 13 `read` tools plus 4 reversible/local writes (`communication.draft_email`, `documents.create_document`, `projects.create_task`, `support.add_ticket_note`).
- **Medium risk (8 tools):** internal workflow/state mutations (`finance.flag_billing_dispute`, `communication.send_internal_message`, `communication.schedule_notification`, `documents.archive_document`, `projects.assign_task`, `projects.update_task_status`, `support.create_ticket`, `support.update_ticket_status`).
- **High risk (5 tools):** external, irreversible, financial, or urgent-paging mutations (`commerce.cancel_order`, `commerce.request_refund`, `communication.send_email`, `finance.create_invoice`, `support.escalate_ticket`). All require `confirmation_policy = "required"`.
- **Critical risk (0 tools in v1):** tier reserved in schema for future irreversible destructive operations (e.g., permanent deletion, wire transfer).
