# coding-agent

A collection of minimal coding agents — interactive REPLs that use tool calls to read/write files, run shell commands, and search the filesystem.

## Agents

### `agent.py` — Claude (Anthropic API)

Coding agent powered by Claude via the Anthropic API.

**Requirements:** `ANTHROPIC_API_KEY` environment variable must be set.

```bash
export ANTHROPIC_API_KEY=sk-...
python agent.py
```

**Tools:** `read_file`, `write_file`, `bash`, `find_files`

---

### `skills.py` — Claude with Skills

Same as `agent.py` but with an additional `read_skill` tool that lets the model load skill files from the `skills/` directory. The system prompt advertises available skills so the model can invoke them when relevant.

**Requirements:** `ANTHROPIC_API_KEY` environment variable must be set.

```bash
export ANTHROPIC_API_KEY=sk-...
python skills.py
```

**Tools:** `read_file`, `write_file`, `bash`, `find_files`, `read_skill`

**Skills directory:** `skills/` — each skill is a subdirectory with a `SKILL.md` file.

---

### `agent_ollama.py` — Local model via Ollama

Coding agent powered by a local model (default: `gemma4:e4b`) via [Ollama](https://ollama.com). No API key required.

**Requirements:** Ollama must be running locally.

```bash
ollama serve          # start Ollama if not already running
ollama pull gemma4:e4b  # pull the model
python agent_ollama.py
```

**Tools:** `read_file`, `write_file`, `bash`, `find_files`

---

## Setup

```bash
uv sync
source .venv/bin/activate
```

## Usage

All agents start an interactive REPL. Type your coding task and the agent will use tools to complete it. Type `exit` or `quit` to stop.

```
Coding Agent (type 'exit' to quit)
> list all python files in this directory
  [Tool: find_files], params: {'pattern': '**/*.py'}
agent.py
agent_ollama.py
skills.py
```
