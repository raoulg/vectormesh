# VectorMesh course as an MCP server

This repo ships a small [MCP](https://modelcontextprotocol.io) server,
[`vectormesh_mcp.py`](vectormesh_mcp.py), that gives a coding assistant (Claude Code, Cursor,
Codex, Claude Desktop, …) the course docs as material for coaching — for **designing** a deep
learning architecture for a problem from the library's own principles, and for **searching**
an architecture once there's more than one plausible design.

the main idea here is to learn how to work *with* an assistant while building a deep learning architecture, grounded in the vectormesh library's ideas
(the tensor-flow ladder, composition over configuration, is a gate worth its parameters) instead of generic advice.

## How to use it

- **Designing for a problem:** in Claude Code, run `/vectormesh:design` (optionally describe your
  problem). In any client, just say **"Coach me from my problem to a deep learning model using
  the vectormesh server: I want to predict … from …."** Your assistant asks which lesson you are in, opens the stage of design that fits where you are, and asks the one or two questions you can answer now. What you cannot answer yet, you find out together: it helps you build a small model, you run it, and you read the result.
- **Searching an architecture:** `/vectormesh:search`, or **"Help me set up a search over
  my architecture using the vectormesh server."**
- **Looking something up:** "Using the vectormesh server, get the chapter on components." /
  "Search the vectormesh docs for masked mean." / "What does vectormesh say about chunk alignment?"

The server is a source for the assistant, not a gate in front of your work. The aim is that you go round the cycle of design, experiment and analysis many times: the assistant matches its help to you, code may be written at any point, and every run ends with reading the result together. The server tells the assistant so in its instructions; a course's own instructions for coaching or for running a search decide where they differ.

## What it exposes

**Tools**

| Tool | What it does |
| --- | --- |
| `vectormesh_list_concepts` | List all 10 course chapters, in reading order. |
| `vectormesh_get_concept` | Fetch the full markdown of one chapter. |
| `vectormesh_search` | Keyword search across every chapter. |
| `vectormesh_design_checklist` | Eight stages of design questions, one table per stage, opened in any order — see below. |
| `vectormesh_search_budget` | How many search trials fit in a time budget, and what repeating runs would cost. |
| `vectormesh_search_method` | The method for an architecture search with Optuna: floor, baseline, space, reading the result. |

**`vectormesh_design_checklist` is the centerpiece.** It holds the questions of a design, from
the problem to a shared result, in eight stages. A call returns one stage's table; the stages
are a map, not a gate, and any stage opens in any order. A design from scratch starts at
`problem`; a variation on a design that exists starts at `architecture` or `search_space`:

1. **problem** — what is predicted, from what, for whom? Is deep learning needed at all, or does a simple algorithm do it? Which metrics, and what is the acceptance bound: the lowest score that is good enough to use?
2. **tensors** — what is the obvious tensor for this data, its rank, what each axis means, and which preprocessor produces it?
3. **pretrained** — is there a pretrained or foundation model for this modality, can this hardware run it, and does a simpler one already clear the bound? The simplest model that meets the acceptance bound wins.
4. **context** — what extra signal could be added before touching architecture (other sensors, domain knowledge, regex features, a second encoder, seasonality or Fourier features for sequential data)? Does that make it multimodal, and where do the streams meet?
5. **architecture** — the baseline first, then up in complexity: `Serial`/`Parallel`, residual, gated, the fusion point, a range for the model width. Only architectures of the student's lesson or earlier are offered; a later one is named as "comes in lesson N".
6. **search_space** — which hyperparameters and ranges are worth searching, in what budget, and many short trials or fewer long ones?
7. **search_practices** — how will a search result be trusted, not just read (no-training floor, a trained baseline, stopping rule, whether a repeat is worth its cost, the winner against the baseline in points, what the study logs)?
8. **results** — which views of the runs answer the hypothesis, does the result clear the bound, and how are the runs shared, named and tagged so others can see who made them and what was explored?

The tool takes an optional `lesson` (1 to 7); if you use the server outside the course, pass lesson 7. Every stage offers only the material of that lesson or earlier. Until the lesson is known, every response asks the assistant to ask for it, the tables are written for lesson 1, and stage 5 returns only that request. Once given, the lesson is kept with the progress; a different lesson on a later call replaces it, and the response says so. `reset=true` clears the progress to start a new conversation. Once `problem` is recorded, later stages quote the metric, acceptance bound and no-training floor from it.

With the first recorded stage the assistant gives the design a home: the file your work already has for such notes, or `design-log.md` next to it. Progress lives in the server's memory, one per client session, so a restarted server starts empty; the file is how to pick up.

Each stage returns a markdown table — question / why it matters / what a good answer names — plus a note to the assistant: these are questions to choose from, ask the one or two the student can answer now, an unanswered one is a reason to experiment, and what gets recorded says what the student said and what the assistant chose for them. Recording a stage (`answers`) returns the roadmap with what is recorded so far; the closing summary comes once every stage has an answer.

**`vectormesh_search_budget`** takes `seconds_per_trial`, `budget_minutes`, and optionally
`parallel_trials` (default 1) and `repeats` (default 1: the baseline runs once and the winner is
not run again). It reserves the baseline, says how many trials are left for the search and what
repeating would cost in trials (cheap for runs under two minutes, an investment the student
chooses above that), and puts
the trade — a wide scan of short trials against fewer long ones — to the student as a question.

**Prompts**

- `design` — think a design through with the eight stages of questions. Takes an optional `idea` (a short
  description; defaults to a generic framing if you haven't narrowed it down yet).
- `search` — coach me through setting up a search. Takes an optional `idea`.

**Resources**

- `vectormesh://concept/{name}` — each chapter's raw markdown, addressable by number (`9`),
  filename (`09-architecture-search.md`), stem, or title.

The content comes from [`docs/`](docs); no build step, no database, no embeddings. The
[Architecture search](docs/09-architecture-search.md) chapter is the Optuna companion: it
captures the durable principles (a no-training cosine-similarity floor, a trained baseline as the
first trial, search-space design, an epoch ceiling plus plateau/early-stop instead of a guessed
epoch count, reading results one axis at a time, the study as the log) independent of any one
dataset or notebook, so it stays correct as courses built on top of it change.

## Requirements

- [`uv`](https://docs.astral.sh/uv/)
- Python 3.12+

## Install

`uv` runs the server straight from a URL: it downloads the single script, provisions Python and
the `fastmcp` package from the script's own [PEP 723](https://peps.python.org/pep-0723/) metadata,
and the server fetches its docs from the repo over HTTP.

You pin a version with `VECTORMESH_REF` — a git ref (branch, tag, or commit). That one variable
selects both the script (in the URL) and the docs it fetches (inside the script), so a whole
cohort runs exactly the same thing and the two can't drift apart.

Use **`stable`**. It is a tag that moves to the newest release, so a config that names it never
goes out of date, and nothing on `main` reaches you before it has been released. The
[releases](https://github.com/raoulg/vectormesh/tags) also carry a versioned tag `vX.Y.Z` per
release for anyone who needs to freeze one: pick the release whose notes mention the coach you
want. You can also point `VECTORMESH_REF` to a branch or
work from a local clone (see below).

### Claude Code

```bash
claude mcp add vectormesh -s user -e VECTORMESH_REF=stable -- \
  sh -c 'uv run --no-project https://raw.githubusercontent.com/raoulg/vectormesh/$VECTORMESH_REF/vectormesh_mcp.py'
```

### Cursor

Add to `.cursor/mcp.json` (per-project) or `~/.cursor/mcp.json` (global):

```json
{
  "mcpServers": {
    "vectormesh": {
      "command": "sh",
      "args": ["-c", "uv run --no-project https://raw.githubusercontent.com/raoulg/vectormesh/$VECTORMESH_REF/vectormesh_mcp.py"],
      "env": { "VECTORMESH_REF": "stable" }
    }
  }
}
```

### Codex

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.vectormesh]
command = "sh"
args = ["-c", "uv run --no-project https://raw.githubusercontent.com/raoulg/vectormesh/$VECTORMESH_REF/vectormesh_mcp.py"]
env = { VECTORMESH_REF = "stable" }
```

### Claude Desktop

Add to `claude_desktop_config.json` (Settings → Developer → Edit Config), then restart the app:

```json
{
  "mcpServers": {
    "vectormesh": {
      "command": "sh",
      "args": ["-c", "uv run --no-project https://raw.githubusercontent.com/raoulg/vectormesh/$VECTORMESH_REF/vectormesh_mcp.py"],
      "env": { "VECTORMESH_REF": "stable" }
    }
  }
}
```

(The `sh` wrapper is for macOS/Linux; on Windows, drop `sh -c` and put the ref directly in the URL
instead, keeping the `VECTORMESH_REF` env value in sync.)

## Working from a local clone instead

If a student has already cloned `vectormesh` and run `uv sync`, point the same command at the
local file instead of the URL — the server then reads `docs/` straight off disk, so any edits show
up without a restart:

```bash
claude mcp add vectormesh -s user -- uv run --no-project /path/to/vectormesh/vectormesh_mcp.py
```

## Tracking the bleeding edge instead

Set `VECTORMESH_REF=main` to always run whatever is on `main`, including chapters or checklist
changes not in a release yet. Fine for your own use; for a cohort of students, `stable` (or a
versioned tag) keeps everyone on released docs during an assignment.

## Update to a new version

With `VECTORMESH_REF=stable`, restart your assistant: the server is fetched fresh on every
launch, and the tag already points at the newest release.

If you froze a versioned tag instead, pick the release whose notes mention the coach you want
from the [releases](https://github.com/raoulg/vectormesh/tags) and change the `VECTORMESH_REF` value in
your config. In Claude Code, re-running `add` errors if the server already exists, so remove
first:

```bash
claude mcp remove vectormesh -s user
claude mcp add vectormesh -s user -e VECTORMESH_REF=vX.Y.Z -- \
  sh -c 'uv run --no-project https://raw.githubusercontent.com/raoulg/vectormesh/$VECTORMESH_REF/vectormesh_mcp.py'
```

**Cursor / Codex / Claude Desktop** — edit the `VECTORMESH_REF` value in the config, then restart
your assistant so it relaunches the server.

## Releasing (maintainer)

A release is a versioned tag plus moving `stable` onto it, alongside the PyPI publish:

```bash
git tag -a vX.Y.Z -m "vX.Y.Z"
git tag -fa stable -m "stable: vX.Y.Z" "vX.Y.Z^{commit}"
git push origin vX.Y.Z
git push -f origin refs/tags/stable
```

Everyone on `stable` gets it the next time their assistant starts.
