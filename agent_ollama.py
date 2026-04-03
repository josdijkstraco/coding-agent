#!/usr/bin/env python3
"""Minimal coding agent — interactive REPL powered by gemma4 via Ollama."""

import glob
import os
import subprocess
import sys
from pathlib import Path

import httpx

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:e4b"
SYSTEM_PROMPT = (
    "You are a coding agent. You operate in the current working directory: "
    f"{os.getcwd()}. You have 4 tools available: read_file, write_file, bash, "
    "and find_files. Use them to help the user with coding tasks."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file at the given path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to read."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file, creating parent directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to write."},
                    "content": {"type": "string", "description": "Content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command and return its output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_files",
            "description": "Find files matching a glob pattern (supports ** for recursive).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern to match files."}
                },
                "required": ["pattern"],
            },
        },
    },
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
}


def execute_tool(name: str, params: dict) -> str:
    handler = TOOL_HANDLERS.get(name)
    if not handler:
        return f"Error: Unknown tool '{name}'"
    try:
        return handler(params)
    except Exception as e:
        return f"Error: {e}"


def call_api(messages: list, tools: list) -> dict:
    try:
        response = httpx.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "stream": False,
                "messages": messages,
                "tools": tools,
                "options": {"num_predict": 4096},
            },
            timeout=300.0,
        )
        response.raise_for_status()
        return response.json()
    except httpx.ConnectError:
        print("Error: Cannot connect to Ollama. Is it running? Try: ollama serve")
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        print(f"Error: Ollama returned HTTP {e.response.status_code}: {e.response.text[:200]}")
        sys.exit(1)


def agent_loop(user_message: str, messages: list, tools: list) -> None:
    messages.append({"role": "user", "content": user_message})

    while True:
        response = call_api(messages, tools)
        msg = response["message"]
        messages.append(msg)

        if msg.get("content"):
            print(msg["content"])

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            break

        for tc in tool_calls:
            fn = tc["function"]
            print(f"  [Tool: {fn['name']}], params: {fn['arguments']}")
            result = execute_tool(fn["name"], fn["arguments"])
            messages.append({"role": "tool", "content": result})


def main() -> None:
    print(f"Coding Agent — {MODEL} via Ollama (type 'exit' to quit)")
    messages: list = []
    messages.append({"role": "system", "content": SYSTEM_PROMPT})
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
        agent_loop(user_input, messages, TOOLS)


if __name__ == "__main__":
    main()
