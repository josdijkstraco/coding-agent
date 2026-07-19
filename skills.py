#!/usr/bin/env python3
"""Minimal coding agent — interactive REPL powered by Claude Opus via raw HTTP."""

import os
import sys
import time

import httpx

from tools import DEFAULT_TOOLS, anthropic_tools, execute_tool

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-sonnet-4-6" # "claude-opus-4-20250514"
MAX_TOKENS = 4096

API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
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

TOOLS = anthropic_tools(DEFAULT_TOOLS + ["read_skill"])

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