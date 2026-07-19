#!/usr/bin/env python3
"""Minimal coding agent — interactive REPL powered by Claude via OpenRouter."""

import json
import os
import sys
import time
import uuid

import httpx
from langfuse import Langfuse, observe, propagate_attributes

import tools

from dotenv import load_dotenv
load_dotenv()

langfuse = Langfuse()

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "moonshotai/kimi-k3" # "z-ai/glm-4.5-air:free" (removed from OpenRouter)
MAX_TOKENS = 4096

API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not API_KEY:
    print("Error: OPENROUTER_API_KEY environment variable is required.")
    sys.exit(1)

SYSTEM_PROMPT = (
    "You are a coding agent. You operate in the current working directory: "
    f"{os.getcwd()}. You have 5 tools available: read_file, write_file, bash, "
    "find_files, and read_skill. Use them to help the user with coding tasks.\n"
    "You have the following skills available. When using a skill, use the "
    "read_skill tool to read the contents of the skill file.\n"
    "<available_skills>\n"
    "  <skill>\n"
    "    <name>brainstorming</name>\n"
    "    <description>Brainstorm ideas for a project.</description>\n"
    "    <file>skills/brainstorming/SKILL.md</file>\n"
    "  </skill>\n"
    "</available_skills>"
)

TOOLS = tools.openai_tools(tools.DEFAULT_TOOLS + ["read_skill"])

@observe(as_type="span", name="tool-execution")
def execute_tool(name: str, params: dict) -> str:
    return tools.execute_tool(name, params)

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
            if response.status_code >= 400:
                response.read()
                print(f"  [API error {response.status_code}: {response.text}]")
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: "):
                    payload = line[6:]
                    if payload == "[DONE]":
                        return
                    yield json.loads(payload)
            return
    return


@observe(as_type="agent", name="agent-turn")
def agent_loop(user_message: str, messages: list) -> None:
    messages.append({"role": "user", "content": user_message})

    while True:
        content_parts: list[str] = []
        tool_calls_acc: dict[int, dict] = {}
        finish_reason = None
        usage: dict = {}

        with langfuse.start_as_current_observation(name="llm-generation", as_type="generation") as gen:
            gen.update(input=messages, model=MODEL)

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

            content = "".join(content_parts) or None
            gen.update(
                output=content,
                usage_details={
                    "input": usage.get("prompt_tokens", 0),
                    "output": usage.get("completion_tokens", 0),
                },
            )

        if content_parts:
            print()  # newline after streamed content

        tool_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc)] or None
        message: dict = {"role": "assistant"}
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
    session_id = str(uuid.uuid4())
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
        with propagate_attributes(session_id=session_id, tags=["openrouter", MODEL]):
            agent_loop(user_input, messages)
    langfuse.flush()

if __name__ == "__main__":
    main()
