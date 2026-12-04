"""Check that the JSON Schema files in schemas/ match the pydantic models.

If this test fails, run:  python -m carefetch.schemas.export
"""

import json

import pytest

from carefetch.schemas.export import SCHEMAS_FOLDER, build_all_schemas, schema_to_text

ALL_SCHEMAS = build_all_schemas()


@pytest.mark.parametrize("relative_path", sorted(ALL_SCHEMAS))
def test_schema_file_is_up_to_date(relative_path):
    schema_file = SCHEMAS_FOLDER / relative_path
    assert schema_file.exists(), f"{relative_path} is missing; run python -m carefetch.schemas.export"
    expected_text = schema_to_text(ALL_SCHEMAS[relative_path])
    assert schema_file.read_text() == expected_text, (
        f"{relative_path} is out of date; run python -m carefetch.schemas.export"
    )


def test_there_are_no_leftover_schema_files():
    files_on_disk = {
        str(schema_file.relative_to(SCHEMAS_FOLDER)) for schema_file in SCHEMAS_FOLDER.rglob("*.json")
    }
    assert files_on_disk == set(ALL_SCHEMAS)


def test_every_tool_schema_is_a_plain_object():
    # Gemini function declarations need each tool's parameters to be an "object".
    for tool_name in ["goto", "scan_room", "pick", "place", "ask_human", "done"]:
        tool_schema = json.loads((SCHEMAS_FOLDER / "tools" / f"{tool_name}.json").read_text())
        assert tool_schema["type"] == "object"
