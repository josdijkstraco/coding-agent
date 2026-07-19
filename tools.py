"""Shared tool definitions and handlers for the coding agents.

Single source of truth for tool specs; `anthropic_tools()` / `openai_tools()`
render them into the format each API expects.
"""

import glob
import subprocess
from pathlib import Path

TOOL_SPECS = {
    "read_file": {
        "description": "Read the contents of a file at the given path.",
        "schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to read."}
            },
            "required": ["path"],
        },
    },
    "write_file": {
        "description": "Write content to a file, creating parent directories if needed.",
        "schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to write."},
                "content": {"type": "string", "description": "Content to write to the file."},
            },
            "required": ["path", "content"],
        },
    },
    "bash": {
        "description": "Run a shell command and return its output.",
        "schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."}
            },
            "required": ["command"],
        },
    },
    "find_files": {
        "description": "Find files matching a glob pattern (supports ** for recursive).",
        "schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern to match files."}
            },
            "required": ["pattern"],
        },
    },
    "read_skill": {
        "description": "Read the contents of a skill file at the given path.",
        "schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the skill file."}
            },
            "required": ["path"],
        },
    },
}

DEFAULT_TOOLS = ["read_file", "write_file", "bash", "find_files"]


def anthropic_tools(names: list[str] = DEFAULT_TOOLS) -> list[dict]:
    return [
        {
            "name": name,
            "description": TOOL_SPECS[name]["description"],
            "input_schema": TOOL_SPECS[name]["schema"],
        }
        for name in names
    ]


def openai_tools(names: list[str] = DEFAULT_TOOLS) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": TOOL_SPECS[name]["description"],
                "parameters": TOOL_SPECS[name]["schema"],
            },
        }
        for name in names
    ]


def handle_read_file(params: dict) -> str:
    path = Path(params["path"])
    if not path.exists():
        return f"Error: File not found: {path}"
    return path.read_text(encoding="utf-8", errors="replace")


def handle_write_file(params: dict) -> str:
    path = Path(params["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(params["content"])
    return f"Successfully wrote {len(params['content'])} bytes to {path}"


def handle_bash(params: dict) -> str:
    try:
        result = subprocess.run(
            params["command"],
            shell=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += result.stderr
        if result.returncode != 0:
            output += f"\n[Exit code: {result.returncode}]"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Command timed out after 30 seconds."


def handle_find_files(params: dict) -> str:
    matches = glob.glob(params["pattern"], recursive=True)
    if not matches:
        return "No files found."
    return "\n".join(sorted(matches))


TOOL_HANDLERS = {
    "read_file": handle_read_file,
    "write_file": handle_write_file,
    "bash": handle_bash,
    "find_files": handle_find_files,
    "read_skill": handle_read_file,
}


def execute_tool(name: str, params: dict) -> str:
    handler = TOOL_HANDLERS.get(name)
    if not handler:
        return f"Error: Unknown tool '{name}'"
    try:
        return handler(params)
    except Exception as e:
        return f"Error: {e}"
