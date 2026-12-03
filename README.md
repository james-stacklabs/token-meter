# Antigravity Token Meter

Zero-dependency Python CLI that reads local Antigravity transcript logs and reports exact provider token counts, cache hit rates, daily burn, per-model totals, and subagent call counts without spending any tokens.

## Why It Burns Zero Tokens

Antigravity already records provider telemetry locally inside each conversation directory:

`~/.gemini/antigravity/brain/<conversation-id>/.system_generated/logs/transcript.jsonl`

Every `PLANNER_RESPONSE` JSONL record includes `model`, `input_tokens` (uncached input), `cache_read_tokens`, `output_tokens`, `created_at`, and `tool_calls`. `token_meter.py` aggregates those local JSONL files using only the Python 3.9+ standard library.

## Quick Start

```bash
git clone https://github.com/james-stacklabs/token-meter.git
cd token-meter
python3 token_meter.py
```

No `pip install`, virtual environment, or API key is required.

## CLI Options

| Flag | Default | Purpose |
|---|---|---|
| `--days N` | `7` | Roll up sessions across the last `N` days |
| `--all` | off | Scan every conversation directory on disk |
| `--latest` | off | Inspect the most recent session turn by turn |
| `--session ID` | off | Inspect one session by full UUID or unique prefix |
| `--top N` | `10` / `5` | Limit displayed sessions or heaviest turns |
| `--no-titles` | off | Redact `<USER_REQUEST>` snippets before sharing output |
| `--dir PATH` | auto | Override `~/.gemini/antigravity/brain` |
| `--json` | off | Emit machine-readable JSON |

## Examples

```bash
# Last 7 days across all local sessions, prompt titles hidden for sharing
python3 token_meter.py --days 7 --no-titles

# Inspect the most recent session turn by turn
python3 token_meter.py --latest

# Inspect a specific session by prefix
python3 token_meter.py --session 0fa33635

# Export all-time JSON metrics
python3 token_meter.py --all --json > token_usage.json
```

## Sample Output

```text
====================================================================================
ANTIGRAVITY NATIVE TOKEN METER (LAST 7 DAYS) - ZERO TOKENS BURNED
====================================================================================
Brain dir:          ~/.gemini/antigravity/brain
Sessions scanned:   7 (1 legacy unmetered)
Metered turns:      257 (unmetered entries: 611)
Uncached input:     9,865,905
Cache read tokens:  47,672,189 (82.9% cache hit rate)
Output tokens:      513,919
Uncached + Output:  10,379,824
Subagent spawns:    0
------------------------------------------------------------------------------------
BY MODEL (sorted by uncached input + output)
  gemini-4-hydrogen-high       turns=  88  in= 5,780,924  cache= 15,842,316 (73.3%)  out=  258,721
  gemini-4-neon-high           turns= 169  in= 4,084,981  cache= 31,829,873 (88.6%)  out=  255,198
====================================================================================
```

## Notes on Legacy Transcripts & Privacy

- Older transcripts without native `input_tokens` fields are counted under `unmetered_steps` in multi-session mode and reported separately as `~chars/4` in single-session mode so approximations never pollute exact counts.
- Everything runs offline against local files. Pass `--no-titles` if you post terminal output or screenshots publicly.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT — see `LICENSE`.
