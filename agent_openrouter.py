#!/usr/bin/env python3
"""Minimal coding agent — interactive REPL powered by Claude via OpenRouter."""

import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from dotenv import load_dotenv
load_dotenv()

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "z-ai/glm-4.5-air:free" # "qwen/qwen3.6-plus:free"
MAX_TOKENS = 4096

API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not API_KEY:
    print("Error: OPENROUTER_API_KEY environment variable is required.")
    sys.exit(1)

SYSTEM_PROMPT = (
    "You are a coding agent. You operate in the current working directory: "
    f"{os.getcwd()}. You have 4 tools available: read_file, write_file, bash, "
    "and find_files. Use them to help the user with coding tasks."
)

# OpenAI-compatible tool format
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
                    "content": {"type": "string", "description": "Content to write to the file."},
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

def call_api_streaming(messages: list):
    """Yield parsed SSE data dicts from a streaming API call, with retry on overload."""
    max_retries = 5
    for attempt in range(max_retries):
        with httpx.stream(
            "POST",
            API_URL,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "content-type": "application/json",
            },
            json={
                "model": MODEL,
                "max_tokens": MAX_TOKENS,
                "tools": TOOLS,
                "messages": messages,
                "stream": True,
            },
            timeout=300.0,
        ) as response:
            if response.status_code in (429, 529):
                delay = 2 ** attempt
                print(f"  [API overloaded, retrying in {delay}s...]")
                time.sleep(delay)
                continue
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: "):
                    payload = line[6:]
                    if payload == "[DONE]":
                        return
                    yield json.loads(payload)
            return
    return


def agent_loop(user_message: str, messages: list) -> None:
    messages.append({"role": "user", "content": user_message})

    while True:
        content_parts: list[str] = []
        tool_calls_acc: dict[int, dict] = {}
        finish_reason = None
        usage: dict = {}

        for chunk in call_api_streaming(messages):
            choice = chunk["choices"][0]
            finish_reason = choice.get("finish_reason") or finish_reason
            delta = choice.get("delta", {})

            # Accumulate and stream text content
            if delta.get("content"):
                print(delta["content"], end="", flush=True)
                content_parts.append(delta["content"])

            # Accumulate tool call deltas
            for tc in delta.get("tool_calls", []):
                idx = tc["index"]
                if idx not in tool_calls_acc:
                    tool_calls_acc[idx] = {
                        "id": tc.get("id", ""),
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    }
                acc = tool_calls_acc[idx]
                if tc.get("id"):
                    acc["id"] = tc["id"]
                fn = tc.get("function", {})
                if fn.get("name"):
                    acc["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    acc["function"]["arguments"] += fn["arguments"]

            if chunk.get("usage"):
                usage = chunk["usage"]

        if content_parts:
            print()  # newline after streamed content

        content = "".join(content_parts) or None
        tool_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc)] or None
        message = {"role": "assistant"}
        if content is not None:
            message["content"] = content
        if tool_calls is not None:
            message["tool_calls"] = tool_calls
        messages.append(message)

        if finish_reason == "stop":
            print(f"  [Tokens: {usage.get('prompt_tokens', '?')} in, {usage.get('completion_tokens', '?')} out]")
            break

        if finish_reason == "tool_calls" and tool_calls:
            tool_results = []
            for tool_call in tool_calls:
                name = tool_call["function"]["name"]
                params = json.loads(tool_call["function"]["arguments"])
                print(f"  [Tool: {name}], params: {params}")
                result = execute_tool(name, params)
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": result,
                })
            messages.extend(tool_results)


def main() -> None:
    print("Coding Agent (type 'exit' to quit)")
    messages: list = [{"role": "system", "content": SYSTEM_PROMPT}]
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
        agent_loop(user_input, messages)

if __name__ == "__main__":
    main()
