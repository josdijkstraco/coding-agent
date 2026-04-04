# coding-agent

A collection of minimal coding agents — interactive REPLs that use tool calls to read/write files, run shell commands, and search the filesystem.

## Setup

```bash
uv sync
source .venv/bin/activate
```

> **Note:** Run `source .venv/bin/activate` before running any `python agent_*.py` command.

## Agents

### `agent.py` — Claude (Anthropic API)

Coding agent powered by Claude via the Anthropic API.

**Requirements:** `ANTHROPIC_API_KEY` must be set.

```bash
# Option 1: environment variable
export ANTHROPIC_API_KEY=sk-...

# Option 2: .env file
echo "ANTHROPIC_API_KEY=sk-..." >> .env
```

```bash
python agent.py
```

**Tools:** `read_file`, `write_file`, `bash`, `find_files`

---

### `skills.py` — Claude with Skills

Same as `agent.py` but with an additional `read_skill` tool that lets the model load skill files from the `skills/` directory. The system prompt advertises available skills so the model can invoke them when relevant.

**Requirements:** `ANTHROPIC_API_KEY` must be set (see above).

```bash
python skills.py
```

**Tools:** `read_file`, `write_file`, `bash`, `find_files`, `read_skill`

**Skills directory:** `skills/` — each skill is a subdirectory with a `SKILL.md` file.

---

### `agent_openrouter.py` — Free model via OpenRouter

Coding agent powered by a free model (`z-ai/glm-4.5-air:free`) via [OpenRouter](https://openrouter.ai). Supports streaming output.

**Getting an API key:**
1. Sign up at [openrouter.ai](https://openrouter.ai)
2. Go to **Keys** → **Create Key**
3. The selected model is free — no credits needed, no usage limits to worry about

```bash
# Option 1: environment variable
export OPENROUTER_API_KEY=sk-or-...

# Option 2: .env file
echo "OPENROUTER_API_KEY=sk-or-..." >> .env
```

```bash
python agent_openrouter.py
```

**Tools:** `read_file`, `write_file`, `bash`, `find_files`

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
