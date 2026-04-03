#!/usr/bin/env python3
"""Minimal coding agent — interactive REPL powered by Claude Opus via raw HTTP."""

import glob
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-sonnet-4-6" # "claude-opus-4-20250514"
MAX_TOKENS = 4096

API_KEY = os.environ.get("ANTHROPIC_API_KEY")
if not API_KEY:
    print("Error: ANTHROPIC_API_KEY environment variable is required.")
    sys.exit(1)

SYSTEM_PROMPT = (
    """You are a coding agent. You operate in the current working directory:
    {os.getcwd()}. You have 4 tools available: read_file, write_file, bash,
    and find_files. Use them to help the user with coding tasks.
    You have the following skills available. When using a skill, use the read_skill tool to read the contents of the skill file.
    <available_skills>
      <skill>
        <name>brainstorming</name>
        <description>Brainstorm ideas for a project.</description>
        <file>skills/brainstorming/SKILL.md</file>
      </skill>
    </available_skills>
    """
)

TOOLS = [
    {
        "name": "read_file",
        "description": "Read the contents of a file at the given path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to read."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file, creating parent directories if needed.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to write."},
                "content": {"type": "string", "description": "Content to write to the file."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "bash",
        "description": "Run a shell command and return its output.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."}
            },
            "required": ["command"],
        },
    },
    {
        "name": "find_files",
        "description": "Find files matching a glob pattern (supports ** for recursive).",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern to match files."}
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "read_skill",
        "description": "Read the contents of a skill file at the given path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the skill file."}
            },
            "required": ["path"],
        },
    },
]

def handle_read_file(params: dict) -> str:
    path = Path(params["path"])
    if not path.exists():
        return f"Error: File not found: {path}"
    return path.read_text()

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
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Command timed out after 30 seconds."

def handle_find_files(params: dict) -> str:
    matches = glob.glob(params["pattern"], recursive=True)
    if not matches:
        return "No files found."
    return "\n".join(sorted(matches))

def handle_read_skill(params: dict) -> str:
    path = Path(params["path"])
    if not path.exists():
        return f"Error: Skill file not found: {path}"
    return path.read_text()

TOOL_HANDLERS = {
    "read_file": handle_read_file,
    "write_file": handle_write_file,
    "bash": handle_bash,
    "find_files": handle_find_files,
    "read_skill": handle_read_skill,
}

def execute_tool(name: str, params: dict) -> str:
    handler = TOOL_HANDLERS.get(name)
    if not handler:
        return f"Error: Unknown tool '{name}'"
    try:
        return handler(params)
    except Exception as e:
        return f"Error: {e}"

def call_api(messages: list, system: str, tools: list) -> dict:
    max_retries = 5
    for attempt in range(max_retries):
        response = httpx.post(
            API_URL,
            headers={
                "x-api-key": API_KEY,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": MODEL,
                "max_tokens": MAX_TOKENS,
                "system": system,
                "tools": tools,
                "messages": messages,
            },
            timeout=300.0,
        )
        if response.status_code == 529 or response.status_code == 429:
            delay = 2 ** attempt
            print(f"  [API overloaded, retrying in {delay}s...]")
            time.sleep(delay)
            continue
        response.raise_for_status()
        return response.json()

    return {}  # unreachable

def agent_loop(user_message: str, messages: list, system: str, tools: list) -> None:
    messages.append({"role": "user", "content": user_message})

    while True:
        response = call_api(messages, system, tools)
        messages.append({"role": "assistant", "content": response["content"]})

        for block in response["content"]:
            if block["type"] == "text":
                print(block["text"])

        if response["stop_reason"] == "end_turn":
            usage = response["usage"]
            print(f"  [Tokens: {usage.get('input_tokens', '?')} in, {usage.get('output_tokens', '?')} out]")
            break

        tool_results = []
        for block in response["content"]:
            if block["type"] == "tool_use":
                print(f"  [Tool: {block['name']}], params: {block['input']}")
                result = execute_tool(block["name"], block["input"])
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": result,
                })

        messages.append({"role": "user", "content": tool_results})

def main() -> None:
    print("Coding Agent (type 'exit' to quit)")
    messages: list = []
    while True:
        try:
            user_input = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_input.strip().lower() in ("exit", "quit"):
            break
        if not user_input.strip():
            continue
        agent_loop(user_input, messages, SYSTEM_PROMPT, TOOLS)

if __name__ == "__main__":
    main()