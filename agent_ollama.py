#!/usr/bin/env python3
"""Minimal coding agent — interactive REPL powered by gemma4 via Ollama."""

import os
import sys

import httpx

from tools import execute_tool, openai_tools

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:e4b"
SYSTEM_PROMPT = (
    "You are a coding agent. You operate in the current working directory: "
    f"{os.getcwd()}. You have 4 tools available: read_file, write_file, bash, "
    "and find_files. Use them to help the user with coding tasks."
)

TOOLS = openai_tools()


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
