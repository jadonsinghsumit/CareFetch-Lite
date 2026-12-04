"""Write every schema out as a JSON Schema file in the schemas/ folder.

Why: the pydantic models are the source of truth, but JSON Schema files can
be read by anyone (and by Gemini, which takes JSON Schema for tool inputs)
without running our Python code.

Run it from the repo root after changing any schema:

    python -m carefetch.schemas.export

A test (tests/test_json_schemas.py) fails if you forget.
"""

import json
from pathlib import Path

from carefetch.schemas.belief import BeliefEntry, BeliefState
from carefetch.schemas.tools import TOOL_ARGUMENTS_BY_NAME, TOOL_CALL_ADAPTER, ToolResult
from carefetch.schemas.world import WorldConfig

# The schemas/ folder at the top of the repo.
SCHEMAS_FOLDER = Path(__file__).resolve().parent.parent.parent / "schemas"


def build_all_schemas() -> dict[str, dict]:
    """Return a mapping from file path (inside schemas/) to the JSON Schema it should contain."""
    schemas_by_file: dict[str, dict] = {}

    # One file per tool, holding just its arguments. Step 3 turns these into
    # Gemini function declarations.
    for tool_name, arguments_model in TOOL_ARGUMENTS_BY_NAME.items():
        schemas_by_file[f"tools/{tool_name}.json"] = arguments_model.model_json_schema()

    # The full tool call (name + arguments) and the result sent back.
    schemas_by_file["tool_call.json"] = TOOL_CALL_ADAPTER.json_schema()
    schemas_by_file["tool_result.json"] = ToolResult.model_json_schema()

    # Belief state.
    schemas_by_file["belief_entry.json"] = BeliefEntry.model_json_schema()
    schemas_by_file["belief_state.json"] = BeliefState.model_json_schema()

    # World configuration.
    schemas_by_file["world_config.json"] = WorldConfig.model_json_schema()

    return schemas_by_file


def schema_to_text(schema: dict) -> str:
    """Turn a schema into neatly formatted JSON text, the same way every time."""
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def write_all_schemas(output_folder: Path = SCHEMAS_FOLDER) -> list[Path]:
    """Write every schema file and return the list of paths written."""
    written_paths = []
    for relative_path, schema in build_all_schemas().items():
        file_path = output_folder / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(schema_to_text(schema))
        written_paths.append(file_path)
    return written_paths


if __name__ == "__main__":
    for written_path in write_all_schemas():
        print(f"wrote {written_path.relative_to(SCHEMAS_FOLDER.parent)}")
