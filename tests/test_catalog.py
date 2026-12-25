"""Comprehensive validation tests for the ToolSelect tool catalog and CLI."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from toolselect.catalog import (
    AvailabilityStatus,
    CatalogError,
    ConfirmationPolicy,
    RiskLevel,
    ToolCatalog,
    ToolOperation,
    load_catalog,
)
from toolselect.cli import main

REPO_CATALOG_PATH = Path(__file__).resolve().parent.parent / "catalog" / "tools_v1.json"

REQUIRED_CONFUSING_PAIRS: tuple[tuple[str, str], ...] = (
    ("finance.search_invoices", "finance.get_payment_status"),
    ("finance.create_invoice", "finance.search_invoices"),
    ("communication.draft_email", "communication.send_email"),
    ("commerce.cancel_order", "commerce.request_refund"),
    ("commerce.search_orders", "commerce.get_order_status"),
    ("projects.search_tasks", "projects.update_task_status"),
    ("documents.search_documents", "documents.summarize_document"),
    ("support.create_ticket", "support.escalate_ticket"),
)


def _load_raw_catalog() -> dict[str, Any]:
    return json.loads(REPO_CATALOG_PATH.read_text(encoding="utf-8"))


def _write_and_load(tmp_path: Path, payload: Any, name: str = "catalog.json") -> ToolCatalog:
    target = tmp_path / name
    target.write_text(json.dumps(payload), encoding="utf-8")
    return load_catalog(target)


def _minimal_valid_catalog() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "catalog_id": "test-catalog",
        "catalog_version": "1.0.0",
        "description": "Minimal valid test catalog.",
        "domains": [
            {
                "domain_id": "alpha",
                "display_name": "Alpha",
                "description": "Alpha test domain.",
            }
        ],
        "tools": [
            {
                "tool_id": "alpha.read_item",
                "name": "Read Item",
                "domain": "alpha",
                "version": "1.0.0",
                "description": "Read a single item record by identifier.",
                "operation": "read",
                "capabilities": ["Fetch one item by ID"],
                "limitations": ["Cannot modify items"],
                "positive_examples": ["Get item ITM-1", "Fetch ITM-2"],
                "negative_examples": [
                    {"text": "Delete item ITM-1", "reason": "Write unsupported."},
                    {"text": "Update item ITM-2", "reason": "Write unsupported."},
                ],
                "confused_with": [],
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "item_id": {
                            "type": "string",
                            "description": "Unique item identifier.",
                            "minLength": 2,
                        }
                    },
                    "required": ["item_id"],
                    "additionalProperties": False,
                },
                "risk_level": "low",
                "required_permissions": ["alpha:items:read"],
                "confirmation_policy": "none",
                "availability": "active",
            },
            {
                "tool_id": "alpha.delete_item",
                "name": "Delete Item",
                "domain": "alpha",
                "version": "1.0.0",
                "description": "Remove an existing item record by identifier.",
                "operation": "write",
                "capabilities": ["Delete one item by ID"],
                "limitations": ["Cannot restore deleted items"],
                "positive_examples": ["Delete item ITM-1", "Remove ITM-2"],
                "negative_examples": [
                    {
                        "text": "Read item ITM-1",
                        "reason": "Read operation.",
                        "better_tool_id": "alpha.read_item",
                    },
                    {"text": "Export all items", "reason": "Unsupported."},
                ],
                "confused_with": ["alpha.read_item"],
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "item_id": {
                            "type": "string",
                            "description": "Unique item identifier.",
                        }
                    },
                    "required": ["item_id"],
                    "additionalProperties": False,
                },
                "risk_level": "high",
                "required_permissions": ["alpha:items:delete"],
                "confirmation_policy": "required",
                "availability": "active",
            },
        ],
    }


def _repository_tool_ids() -> list[str]:
    return [tool["tool_id"] for tool in _load_raw_catalog()["tools"]]


def test_load_repository_catalog_counts_and_domains() -> None:
    catalog = load_catalog(REPO_CATALOG_PATH)
    assert catalog.schema_version == "1.0.0"
    assert catalog.catalog_version == "1.0.0"
    assert len(catalog.domains) == 6
    assert len(catalog.tools) == 30
    assert catalog.domain_counts() == {
        "commerce": 5,
        "communication": 5,
        "documents": 5,
        "finance": 5,
        "projects": 5,
        "support": 5,
    }
    assert catalog.tool_ids == tuple(sorted(catalog.tool_ids))


@pytest.mark.parametrize("tool_id", _repository_tool_ids())
def test_every_repository_tool_individually_valid_and_mcp_consistent(tool_id: str) -> None:
    catalog = load_catalog(REPO_CATALOG_PATH)
    tool = catalog.get_tool(tool_id)

    assert tool.tool_id.startswith(f"{tool.domain}.")
    assert tool.availability is AvailabilityStatus.ACTIVE
    assert len(tool.capabilities) >= 1
    assert len(tool.limitations) >= 1
    assert len(tool.positive_examples) >= 2
    assert len(tool.negative_examples) >= 2
    assert len(tool.required_permissions) >= 1

    if tool.operation is ToolOperation.READ:
        assert tool.risk_level is RiskLevel.LOW
        assert tool.confirmation_policy is ConfirmationPolicy.NONE
    if tool.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL):
        assert tool.confirmation_policy is ConfirmationPolicy.REQUIRED

    # Single source of truth checks: derived param lists match input_schema & MCP export
    schema_props = set(tool.input_schema.properties)
    req = set(tool.required_parameters)
    opt = set(tool.optional_parameters)
    assert req.isdisjoint(opt)
    assert req | opt == schema_props

    mcp = tool.to_mcp_tool()
    assert mcp["name"] == tool.tool_id
    assert mcp["description"] == tool.description
    assert mcp["inputSchema"]["type"] == "object"
    assert set(mcp["inputSchema"]["properties"]) == schema_props
    assert set(mcp["inputSchema"]["required"]) == req
    assert mcp["inputSchema"]["additionalProperties"] is False

    for other_id in tool.confused_with:
        assert other_id != tool.tool_id
        assert catalog.has_tool(other_id)


@pytest.mark.parametrize(("tool_a", "tool_b"), REQUIRED_CONFUSING_PAIRS)
def test_required_confusing_pairs_present_and_cross_referenced(tool_a: str, tool_b: str) -> None:
    catalog = load_catalog(REPO_CATALOG_PATH)
    a = catalog.get_tool(tool_a)
    b = catalog.get_tool(tool_b)
    assert tool_b in a.confused_with
    assert tool_a in b.confused_with


def test_deterministic_ordering_and_hashing_invariant_to_key_and_list_order(tmp_path: Path) -> None:
    raw = _load_raw_catalog()
    original_catalog = load_catalog(REPO_CATALOG_PATH)
    original_hash = original_catalog.content_hash()
    assert len(original_hash) == 64

    reordered = copy.deepcopy(raw)
    reordered["domains"] = list(reversed(reordered["domains"]))
    reordered["tools"] = list(reversed(reordered["tools"]))
    for tool in reordered["tools"]:
        tool["required_permissions"] = list(reversed(tool["required_permissions"]))
        tool["confused_with"] = list(reversed(tool["confused_with"]))
        props = list(tool["input_schema"]["properties"].items())
        tool["input_schema"]["properties"] = dict(reversed(props))

    # Dump with reversed key order as well
    reordered_path = tmp_path / "reordered.json"
    reordered_path.write_text(json.dumps(reordered), encoding="utf-8")
    reordered_catalog = load_catalog(reordered_path)

    assert reordered_catalog.tool_ids == original_catalog.tool_ids
    assert reordered_catalog.content_hash() == original_hash

    # Any semantic edit must change the SHA-256 hash
    mutated = copy.deepcopy(raw)
    mutated["tools"][0]["description"] += " Extra semantic constraint."
    mutated_catalog = _write_and_load(tmp_path, mutated, "mutated.json")
    assert mutated_catalog.content_hash() != original_hash


def test_lookup_and_filtering_operations() -> None:
    catalog = load_catalog(REPO_CATALOG_PATH)

    assert catalog.has_tool("finance.search_invoices") is True
    assert catalog.has_tool("finance.nonexistent") is False
    assert catalog.find_tool("finance.nonexistent") is None
    with pytest.raises(KeyError, match="Tool not found"):
        catalog.get_tool("finance.nonexistent")

    high_risk = catalog.filter_tools(risk_level=RiskLevel.HIGH)
    assert len(high_risk) == 5
    assert all(t.confirmation_policy is ConfirmationPolicy.REQUIRED for t in high_risk)

    comm_reads = catalog.filter_tools(domain="communication", operation="read")
    assert [t.tool_id for t in comm_reads] == ["communication.search_messages"]

    perm_match = catalog.filter_tools(permission="commerce:orders:read")
    assert [t.tool_id for t in perm_match] == [
        "commerce.get_order_status",
        "commerce.search_orders",
    ]

    assert catalog.filter_tools(domain="finance", risk_level="critical") == ()
    assert len(catalog.to_mcp_tools(active_only=True)) == 30

    with pytest.raises(ValueError):
        catalog.filter_tools(risk_level="extreme")


def test_load_catalog_missing_malformed_and_non_object_root(tmp_path: Path) -> None:
    with pytest.raises(CatalogError, match="not found"):
        load_catalog(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken", encoding="utf-8")
    with pytest.raises(CatalogError, match="Invalid JSON"):
        load_catalog(bad_json)

    list_json = tmp_path / "list.json"
    list_json.write_text('["not", "an", "object"]', encoding="utf-8")
    with pytest.raises(CatalogError, match="JSON object"):
        load_catalog(list_json)


def test_rejects_duplicate_tool_and_domain_ids(tmp_path: Path) -> None:
    dup_tool = _minimal_valid_catalog()
    dup_tool["tools"].append(copy.deepcopy(dup_tool["tools"][0]))
    with pytest.raises(CatalogError, match="Duplicate tool_id"):
        _write_and_load(tmp_path, dup_tool, "dup_tool.json")

    dup_domain = _minimal_valid_catalog()
    dup_domain["domains"].append(copy.deepcopy(dup_domain["domains"][0]))
    with pytest.raises(CatalogError, match="Duplicate domain_id"):
        _write_and_load(tmp_path, dup_domain, "dup_domain.json")


@pytest.mark.parametrize(
    "missing_field",
    [
        "description",
        "capabilities",
        "limitations",
        "positive_examples",
        "negative_examples",
        "required_permissions",
        "input_schema",
    ],
)
def test_rejects_missing_required_tool_metadata(tmp_path: Path, missing_field: str) -> None:
    payload = _minimal_valid_catalog()
    del payload["tools"][0][missing_field]
    with pytest.raises(CatalogError, match="validation failed"):
        _write_and_load(tmp_path, payload, f"missing_{missing_field}.json")


def test_rejects_unsupported_schema_version_and_bad_semver(tmp_path: Path) -> None:
    bad_schema_ver = _minimal_valid_catalog()
    bad_schema_ver["schema_version"] = "2.0.0"
    with pytest.raises(CatalogError, match="Unsupported catalog schema_version"):
        _write_and_load(tmp_path, bad_schema_ver, "bad_schema_ver.json")

    bad_cat_ver = _minimal_valid_catalog()
    bad_cat_ver["catalog_version"] = "v1.0"
    with pytest.raises(CatalogError, match="Invalid catalog_version"):
        _write_and_load(tmp_path, bad_cat_ver, "bad_cat_ver.json")

    bad_tool_ver = _minimal_valid_catalog()
    bad_tool_ver["tools"][0]["version"] = "1.0"
    with pytest.raises(CatalogError, match="Invalid tool version"):
        _write_and_load(tmp_path, bad_tool_ver, "bad_tool_ver.json")


@pytest.mark.parametrize(
    ("mutator_name", "param_override", "expected_match"),
    [
        (
            "array_without_items",
            {"type": "array", "description": "Missing items."},
            "must specify 'items'",
        ),
        (
            "non_array_with_items",
            {
                "type": "string",
                "description": "Bad items.",
                "items": {"type": "string", "description": "x"},
            },
            "only valid for array",
        ),
        (
            "non_numeric_with_minimum",
            {"type": "string", "description": "Bad min.", "minimum": 1},
            "only valid for integer/number",
        ),
        (
            "inverted_numeric_bounds",
            {"type": "number", "description": "Bad range.", "minimum": 10, "maximum": 5},
            "must be <= maximum",
        ),
        (
            "invalid_regex_pattern",
            {"type": "string", "description": "Bad regex.", "pattern": "[unclosed"},
            "Invalid regex pattern",
        ),
        (
            "bool_enum_for_integer",
            {"type": "integer", "description": "Bool in int enum.", "enum": [1, True]},
            "does not match schema type",
        ),
        (
            "wrong_default_type",
            {"type": "integer", "description": "String default.", "default": "5"},
            "Default value",
        ),
        (
            "default_not_in_enum",
            {"type": "string", "description": "Bad default.", "enum": ["a", "b"], "default": "c"},
            "must be one of enum",
        ),
        (
            "bool_minimum",
            {"type": "integer", "description": "Bool minimum.", "minimum": True},
            "not boolean",
        ),
        (
            "object_required_without_props",
            {"type": "object", "description": "Missing props.", "required": ["x"]},
            "without 'properties'",
        ),
    ],
)
def test_rejects_malformed_parameter_schemas(
    tmp_path: Path,
    mutator_name: str,
    param_override: dict[str, Any],
    expected_match: str,
) -> None:
    payload = _minimal_valid_catalog()
    payload["tools"][0]["input_schema"]["properties"]["bad_param"] = param_override
    with pytest.raises(CatalogError, match=expected_match):
        _write_and_load(tmp_path, payload, f"{mutator_name}.json")


def test_rejects_unknown_and_duplicate_required_parameters(tmp_path: Path) -> None:
    unknown_req = _minimal_valid_catalog()
    unknown_req["tools"][0]["input_schema"]["required"] = ["missing_arg"]
    with pytest.raises(CatalogError, match="unknown properties"):
        _write_and_load(tmp_path, unknown_req, "unknown_req.json")

    dup_req = _minimal_valid_catalog()
    dup_req["tools"][0]["input_schema"]["required"] = ["item_id", "item_id"]
    with pytest.raises(CatalogError, match="duplicate parameter"):
        _write_and_load(tmp_path, dup_req, "dup_req.json")


@pytest.mark.parametrize("bad_perm", ["*", "alpha:*", "ALPHA:read", "read_only", "alpha:bad perm"])
def test_rejects_invalid_permissions(tmp_path: Path, bad_perm: str) -> None:
    payload = _minimal_valid_catalog()
    payload["tools"][0]["required_permissions"] = [bad_perm]
    with pytest.raises(CatalogError, match="Invalid permission"):
        _write_and_load(tmp_path, payload, "bad_perm.json")


def test_rejects_invalid_risk_confirmation_and_deprecation_policies(tmp_path: Path) -> None:
    high_no_confirm = _minimal_valid_catalog()
    high_no_confirm["tools"][1]["confirmation_policy"] = "none"
    with pytest.raises(CatalogError, match="confirmation_policy='required'"):
        _write_and_load(tmp_path, high_no_confirm, "high_no_confirm.json")

    read_high_risk = _minimal_valid_catalog()
    read_high_risk["tools"][0]["risk_level"] = "high"
    read_high_risk["tools"][0]["confirmation_policy"] = "required"
    with pytest.raises(CatalogError, match=r"Read tool.*must have risk_level='low'"):
        _write_and_load(tmp_path, read_high_risk, "read_high_risk.json")

    read_confirm = _minimal_valid_catalog()
    read_confirm["tools"][0]["confirmation_policy"] = "optional"
    with pytest.raises(CatalogError, match=r"Read tool.*must have confirmation_policy='none'"):
        _write_and_load(tmp_path, read_confirm, "read_confirm.json")

    dep_no_info = _minimal_valid_catalog()
    dep_no_info["tools"][0]["availability"] = "deprecated"
    with pytest.raises(CatalogError, match="deprecation_note or replacement_tool_id"):
        _write_and_load(tmp_path, dep_no_info, "dep_no_info.json")


def test_rejects_bad_cross_references_and_prefix_mismatch(tmp_path: Path) -> None:
    bad_prefix = _minimal_valid_catalog()
    bad_prefix["tools"][0]["tool_id"] = "beta.read_item"
    with pytest.raises(CatalogError, match="does not match domain"):
        _write_and_load(tmp_path, bad_prefix, "bad_prefix.json")

    self_confused = _minimal_valid_catalog()
    self_confused["tools"][0]["confused_with"] = ["alpha.read_item"]
    with pytest.raises(CatalogError, match="cannot list itself"):
        _write_and_load(tmp_path, self_confused, "self_confused.json")

    unknown_confused = _minimal_valid_catalog()
    unknown_confused["tools"][0]["confused_with"] = ["alpha.ghost"]
    with pytest.raises(CatalogError, match="unknown confused_with"):
        _write_and_load(tmp_path, unknown_confused, "unknown_confused.json")

    unknown_better = _minimal_valid_catalog()
    unknown_better["tools"][0]["negative_examples"][0]["better_tool_id"] = "alpha.ghost"
    with pytest.raises(CatalogError, match="unknown better_tool_id"):
        _write_and_load(tmp_path, unknown_better, "unknown_better.json")

    overlap_ex = _minimal_valid_catalog()
    overlap_ex["tools"][0]["negative_examples"][0]["text"] = "Get item ITM-1"
    with pytest.raises(CatalogError, match="overlapping positive and negative"):
        _write_and_load(tmp_path, overlap_ex, "overlap_ex.json")


def test_cli_validate_list_and_show_catalog_commands(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert main(["validate-catalog", "--catalog", str(REPO_CATALOG_PATH), "--json"]) == 0
    val_payload = json.loads(capsys.readouterr().out)
    assert val_payload["status"] == "valid"
    assert val_payload["tool_count"] == 30
    assert len(val_payload["content_hash"]) == 64

    assert (
        main(["list-tools", "--catalog", str(REPO_CATALOG_PATH), "--risk", "high", "--json"]) == 0
    )
    list_payload = json.loads(capsys.readouterr().out)
    assert len(list_payload) == 5
    assert all(item["risk_level"] == "high" for item in list_payload)

    assert (
        main(
            [
                "show-tool",
                "finance.search_invoices",
                "--catalog",
                str(REPO_CATALOG_PATH),
                "--mcp",
            ]
        )
        == 0
    )
    mcp_payload = json.loads(capsys.readouterr().out)
    assert mcp_payload["name"] == "finance.search_invoices"
    assert "inputSchema" in mcp_payload

    assert main(["show-tool", "finance.does_not_exist", "--catalog", str(REPO_CATALOG_PATH)]) == 1

    missing = tmp_path / "missing_catalog.json"
    assert main(["--log-level", "ERROR", "validate-catalog", "--catalog", str(missing)]) == 1
