#!/usr/bin/env python3
"""
Antigravity Native Token Meter (Zero-Dependency Python CLI)

Reads local Antigravity transcript.jsonl files under ~/.gemini/antigravity/brain/
and reports exact provider token counts (uncached input, cache reads, output),
per-model rollups, daily burn, and tool / subagent call counts with zero
external dependencies and zero LLM tokens burned.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

SUBAGENT_TOOLS = frozenset({"invoke_subagent", "swarm", "run_workflow"})
USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL | re.IGNORECASE)
IGNORED_DIR_NAMES = frozenset({"tempmediaStorage"})


def resolve_brain_dir(override: Optional[str] = None) -> Path:
    """Resolve Antigravity's local brain directory cross-platform."""
    if override:
        return Path(override).expanduser()
    primary = Path.home() / ".gemini" / "antigravity" / "brain"
    if primary.is_dir():
        return primary
    legacy = Path.home() / ".gemini" / "antigravity-ide" / "brain"
    if legacy.is_dir():
        return legacy
    return primary


def parse_iso_utc(raw: Any) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def extract_session_title(raw_content: Any, max_len: int = 60) -> str:
    """Extract a concise one-line title from the first user prompt."""
    if isinstance(raw_content, (list, dict)):
        text = json.dumps(raw_content, ensure_ascii=True)
    elif isinstance(raw_content, str):
        text = raw_content
    else:
        return ""

    match = USER_REQUEST_RE.search(text)
    snippet = match.group(1) if match else text
    collapsed = " ".join(snippet.split()).strip()
    if not collapsed:
        return ""
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3].rstrip() + "..."


def _text_char_len(entry: Dict[str, Any]) -> int:
    total = 0
    for key in ("content", "thinking"):
        val = entry.get(key)
        if isinstance(val, str):
            total += len(val)
        elif isinstance(val, (list, dict)):
            total += len(json.dumps(val))
    tool_calls = entry.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        total += len(json.dumps(tool_calls))
    return total


def _session_transcript_path(session_dir: Path) -> Optional[Path]:
    logs_dir = session_dir / ".system_generated" / "logs"
    compact = logs_dir / "transcript.jsonl"
    if compact.is_file():
        return compact
    full = logs_dir / "transcript_full.jsonl"
    if full.is_file():
        return full
    return None


def list_session_dirs(brain_dir: Path) -> List[Path]:
    """List conversation directories sorted by newest activity first."""
    if not brain_dir.is_dir():
        return []
    dirs: List[Path] = []
    for entry in brain_dir.iterdir():
        if not entry.is_dir():
            continue
        if entry.name.startswith(".") or entry.name in IGNORED_DIR_NAMES:
            continue
        if _session_transcript_path(entry) is not None:
            dirs.append(entry)

    def _mtime(p: Path) -> float:
        tp = _session_transcript_path(p)
        try:
            return tp.stat().st_mtime if tp is not None else p.stat().st_mtime
        except OSError:
            return 0.0

    dirs.sort(key=_mtime, reverse=True)
    return dirs


def find_session_dir(brain_dir: Path, session_ref: str) -> Optional[Path]:
    """Locate a session directory by exact UUID or unique prefix."""
    dirs = list_session_dirs(brain_dir)
    for d in dirs:
        if d.name == session_ref:
            return d
    matches = [d for d in dirs if d.name.startswith(session_ref)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous session prefix '{session_ref}' matched {len(matches)} sessions.")
    return None


def _empty_bucket() -> Dict[str, int]:
    return {
        "steps": 0,
        "input_tokens": 0,
        "cache_read_tokens": 0,
        "output_tokens": 0,
    }


def analyze_session(
    session_dir: Path,
    cutoff_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Parse one session transcript and return exact token, model, daily, and tool metrics."""
    transcript_path = _session_transcript_path(session_dir)
    if transcript_path is None:
        return {"session_id": session_dir.name, "error": f"No transcript found in {session_dir}"}

    title = ""
    first_dt: Optional[datetime] = None
    last_dt: Optional[datetime] = None
    try:
        fallback_dt = datetime.fromtimestamp(transcript_path.stat().st_mtime, tz=timezone.utc)
    except OSError:
        fallback_dt = datetime.now(timezone.utc)

    total_steps = 0
    metered_steps = 0
    unmetered_steps = 0
    input_tokens = 0
    cache_read_tokens = 0
    output_tokens = 0
    total_chars = 0
    subagent_calls = 0

    models: Dict[str, Dict[str, int]] = {}
    daily: Dict[str, Dict[str, int]] = {}
    tool_counts: Counter[str] = Counter()
    step_records: List[Dict[str, Any]] = []

    try:
        raw_text = transcript_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"session_id": session_dir.name, "error": str(exc)}

    for raw_line in raw_text.splitlines():
        if not raw_line.strip():
            continue
        try:
            entry = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict):
            continue

        if not title and (entry.get("type") == "USER_INPUT" or entry.get("source") == "USER_EXPLICIT"):
            title = extract_session_title(entry.get("content"))

        step_dt = parse_iso_utc(entry.get("created_at"))
        effective_dt = step_dt or fallback_dt
        if cutoff_utc is not None and effective_dt < cutoff_utc:
            continue

        total_steps += 1
        if step_dt is not None:
            if first_dt is None or step_dt < first_dt:
                first_dt = step_dt
            if last_dt is None or step_dt > last_dt:
                last_dt = step_dt

        day_key = effective_dt.strftime("%Y-%m-%d")
        char_len = _text_char_len(entry)
        total_chars += char_len

        raw_tools = entry.get("tool_calls") or []
        step_tools: List[str] = []
        if isinstance(raw_tools, list):
            for tc in raw_tools:
                if isinstance(tc, dict):
                    tname = str(tc.get("name") or "unknown").strip() or "unknown"
                    tool_counts[tname] += 1
                    step_tools.append(tname)
                    if tname in SUBAGENT_TOOLS:
                        subagent_calls += 1
                        if day_key not in daily:
                            daily[day_key] = {**_empty_bucket(), "subagent_calls": 0}
                        daily[day_key]["subagent_calls"] += 1

        in_tok = entry.get("input_tokens")
        out_tok = entry.get("output_tokens")
        cache_tok = entry.get("cache_read_tokens")
        has_native = any(isinstance(v, int) for v in (in_tok, out_tok, cache_tok))

        if has_native:
            step_in = int(in_tok or 0)
            step_cache = int(cache_tok or 0)
            step_out = int(out_tok or 0)
            model_name = str(entry.get("model") or "unknown").strip() or "unknown"

            metered_steps += 1
            input_tokens += step_in
            cache_read_tokens += step_cache
            output_tokens += step_out

            if model_name not in models:
                models[model_name] = _empty_bucket()
            models[model_name]["steps"] += 1
            models[model_name]["input_tokens"] += step_in
            models[model_name]["cache_read_tokens"] += step_cache
            models[model_name]["output_tokens"] += step_out

            if day_key not in daily:
                daily[day_key] = {**_empty_bucket(), "subagent_calls": 0}
            daily[day_key]["steps"] += 1
            daily[day_key]["input_tokens"] += step_in
            daily[day_key]["cache_read_tokens"] += step_cache
            daily[day_key]["output_tokens"] += step_out

            step_ctx = step_in + step_cache
            step_cache_pct = round((step_cache / step_ctx) * 100.0, 1) if step_ctx > 0 else 0.0
            step_records.append(
                {
                    "step_index": int(entry.get("step_index") or 0),
                    "model": model_name,
                    "input_tokens": step_in,
                    "cache_read_tokens": step_cache,
                    "output_tokens": step_out,
                    "uncached_plus_output": step_in + step_out,
                    "cache_hit_pct": step_cache_pct,
                    "tools": step_tools,
                    "chars": char_len,
                    "created_at": entry.get("created_at") or "",
                }
            )
        else:
            unmetered_steps += 1
            if metered_steps == 0:
                step_records.append(
                    {
                        "step_index": int(entry.get("step_index") or 0),
                        "model": "unmetered",
                        "input_tokens": 0,
                        "cache_read_tokens": 0,
                        "output_tokens": 0,
                        "uncached_plus_output": 0,
                        "cache_hit_pct": 0.0,
                        "tools": step_tools,
                        "chars": char_len,
                        "estimated_tokens_approx": char_len // 4,
                        "created_at": entry.get("created_at") or "",
                    }
                )

    total_context = input_tokens + cache_read_tokens
    cache_hit_pct = round((cache_read_tokens / total_context) * 100.0, 1) if total_context > 0 else 0.0
    if metered_steps > 0:
        heaviest = sorted(
            [s for s in step_records if s.get("model") != "unmetered"],
            key=lambda s: (s["uncached_plus_output"], s["cache_read_tokens"]),
            reverse=True,
        )
        est_approx = None
    else:
        heaviest = sorted(step_records, key=lambda s: s["chars"], reverse=True)
        est_approx = total_chars // 4

    return {
        "session_id": session_dir.name,
        "transcript_path": str(transcript_path),
        "title": title,
        "first_ts": first_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if first_dt else "",
        "last_ts": last_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if last_dt else fallback_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_steps": total_steps,
        "metered_steps": metered_steps,
        "unmetered_steps": unmetered_steps,
        "input_tokens": input_tokens,
        "cache_read_tokens": cache_read_tokens,
        "output_tokens": output_tokens,
        "total_context_tokens": total_context,
        "uncached_plus_output": input_tokens + output_tokens,
        "cache_hit_pct": cache_hit_pct,
        "total_chars": total_chars,
        "estimated_tokens_approx": est_approx,
        "subagent_calls": subagent_calls,
        "models": models,
        "daily": daily,
        "tool_counts": dict(tool_counts),
        "heaviest_steps": heaviest,
    }


def aggregate_sessions(
    brain_dir: Path,
    days: Optional[int] = 7,
    include_all: bool = False,
) -> Dict[str, Any]:
    """Roll up native token usage across multiple local Antigravity sessions."""
    cutoff_utc: Optional[datetime] = None
    if not include_all and days is not None:
        cutoff_utc = datetime.now(timezone.utc) - timedelta(days=max(0, int(days)))

    sessions: List[Dict[str, Any]] = []
    models_agg: Dict[str, Dict[str, int]] = {}
    daily_agg: Dict[str, Dict[str, int]] = {}
    tool_agg: Counter[str] = Counter()

    total_input = 0
    total_cache = 0
    total_output = 0
    total_metered_steps = 0
    total_unmetered_steps = 0
    total_subagent_calls = 0
    unmetered_sessions = 0

    for sdir in list_session_dirs(brain_dir):
        report = analyze_session(sdir, cutoff_utc=cutoff_utc)
        if report.get("error") or report.get("total_steps", 0) == 0:
            continue

        if report["metered_steps"] == 0:
            unmetered_sessions += 1

        total_input += report["input_tokens"]
        total_cache += report["cache_read_tokens"]
        total_output += report["output_tokens"]
        total_metered_steps += report["metered_steps"]
        total_unmetered_steps += report["unmetered_steps"]
        total_subagent_calls += report["subagent_calls"]

        for mname, mstats in report["models"].items():
            if mname not in models_agg:
                models_agg[mname] = _empty_bucket()
            for k in ("steps", "input_tokens", "cache_read_tokens", "output_tokens"):
                models_agg[mname][k] += mstats[k]

        for dkey, dstats in report["daily"].items():
            if dkey not in daily_agg:
                daily_agg[dkey] = {**_empty_bucket(), "subagent_calls": 0}
            for k in ("steps", "input_tokens", "cache_read_tokens", "output_tokens", "subagent_calls"):
                daily_agg[dkey][k] += dstats[k]

        tool_agg.update(report["tool_counts"])
        sessions.append(
            {
                "session_id": report["session_id"],
                "title": report["title"],
                "last_ts": report["last_ts"],
                "metered_steps": report["metered_steps"],
                "unmetered_steps": report["unmetered_steps"],
                "input_tokens": report["input_tokens"],
                "cache_read_tokens": report["cache_read_tokens"],
                "output_tokens": report["output_tokens"],
                "uncached_plus_output": report["uncached_plus_output"],
                "cache_hit_pct": report["cache_hit_pct"],
                "subagent_calls": report["subagent_calls"],
                "models": sorted(report["models"].keys()),
            }
        )

    sessions.sort(key=lambda s: (s["uncached_plus_output"], s["cache_read_tokens"]), reverse=True)
    total_context = total_input + total_cache
    cache_hit_pct = round((total_cache / total_context) * 100.0, 1) if total_context > 0 else 0.0

    return {
        "brain_dir": str(brain_dir),
        "window_days": None if include_all else days,
        "sessions_scanned": len(sessions),
        "unmetered_sessions": unmetered_sessions,
        "metered_steps": total_metered_steps,
        "unmetered_steps": total_unmetered_steps,
        "input_tokens": total_input,
        "cache_read_tokens": total_cache,
        "output_tokens": total_output,
        "total_context_tokens": total_context,
        "uncached_plus_output": total_input + total_output,
        "cache_hit_pct": cache_hit_pct,
        "subagent_calls": total_subagent_calls,
        "models": models_agg,
        "daily": dict(sorted(daily_agg.items(), reverse=True)),
        "tool_counts": dict(tool_agg.most_common(15)),
        "sessions": sessions,
    }


def _fmt_num(val: int) -> str:
    return f"{val:,}"


def format_fleet_report(summary: Dict[str, Any], top_n: int = 10, hide_titles: bool = False) -> str:
    """Format multi-session native telemetry summary for terminal reading."""
    window_label = "ALL TIME" if summary["window_days"] is None else f"LAST {summary['window_days']} DAYS"
    lines = [
        "=" * 84,
        f"ANTIGRAVITY NATIVE TOKEN METER ({window_label}) - ZERO TOKENS BURNED",
        "=" * 84,
        f"Brain dir:          {summary['brain_dir']}",
        f"Sessions scanned:   {summary['sessions_scanned']} ({summary['unmetered_sessions']} legacy unmetered)",
        f"Metered turns:      {_fmt_num(summary['metered_steps'])} (unmetered entries: {_fmt_num(summary['unmetered_steps'])})",
        f"Uncached input:     {_fmt_num(summary['input_tokens'])}",
        f"Cache read tokens:  {_fmt_num(summary['cache_read_tokens'])} ({summary['cache_hit_pct']:.1f}% cache hit rate)",
        f"Output tokens:      {_fmt_num(summary['output_tokens'])}",
        f"Uncached + Output:  {_fmt_num(summary['uncached_plus_output'])}",
        f"Subagent spawns:    {_fmt_num(summary['subagent_calls'])}",
    ]

    if summary["models"]:
        lines.extend(["-" * 84, "BY MODEL (sorted by uncached input + output)"])
        sorted_models = sorted(
            summary["models"].items(),
            key=lambda kv: kv[1]["input_tokens"] + kv[1]["output_tokens"],
            reverse=True,
        )
        for mname, st in sorted_models:
            ctx = st["input_tokens"] + st["cache_read_tokens"]
            hit = (st["cache_read_tokens"] / ctx * 100.0) if ctx > 0 else 0.0
            lines.append(
                f"  {mname:<28} turns={st['steps']:>4}  in={st['input_tokens']:>10,}  "
                f"cache={st['cache_read_tokens']:>11,} ({hit:4.1f}%)  out={st['output_tokens']:>9,}"
            )

    if summary["daily"]:
        lines.extend(["-" * 84, "BY DAY (UTC)"])
        for dkey, st in list(summary["daily"].items())[:14]:
            ctx = st["input_tokens"] + st["cache_read_tokens"]
            hit = (st["cache_read_tokens"] / ctx * 100.0) if ctx > 0 else 0.0
            lines.append(
                f"  {dkey}  turns={st['steps']:>4}  in={st['input_tokens']:>10,}  "
                f"cache={st['cache_read_tokens']:>11,} ({hit:4.1f}%)  out={st['output_tokens']:>8,}  "
                f"subagents={st['subagent_calls']:>3}"
            )

    if summary["tool_counts"]:
        lines.extend(["-" * 84, "TOP TOOLS"])
        top_tools = ", ".join(f"{k}={v}" for k, v in list(summary["tool_counts"].items())[:10])
        lines.append(f"  {top_tools}")

    if summary["sessions"]:
        lines.extend(["-" * 84, f"TOP {min(top_n, len(summary['sessions']))} SESSIONS (by uncached input + output)"])
        for s in summary["sessions"][:top_n]:
            short_id = s["session_id"][:8]
            label = "[redacted]" if hide_titles else (s["title"] or "(no title)")
            lines.append(
                f"  {short_id}  in={s['input_tokens']:>9,}  cache={s['cache_read_tokens']:>10,} ({s['cache_hit_pct']:4.1f}%)  "
                f"out={s['output_tokens']:>7,}  sub={s['subagent_calls']:>2}  {label}"
            )

    lines.append("=" * 84)
    return "\n".join(lines)


def format_session_report(data: Dict[str, Any], top_n: int = 5, hide_titles: bool = False) -> str:
    """Format a single-session native telemetry breakdown."""
    if data.get("error"):
        return f"Error: {data['error']}"

    title_line = "[redacted]" if hide_titles else (data.get("title") or "(no title)")
    lines = [
        "=" * 84,
        f"ANTIGRAVITY SESSION AUDIT: {data['session_id']}",
        "=" * 84,
        f"Title:              {title_line}",
        f"Transcript:         {data['transcript_path']}",
        f"Last activity UTC:  {data['last_ts']}",
        f"Steps:              {data['total_steps']} total ({data['metered_steps']} metered, {data['unmetered_steps']} unmetered)",
        f"Subagent spawns:    {data['subagent_calls']}",
    ]

    if data["metered_steps"] > 0:
        lines.extend(
            [
                f"Uncached input:     {_fmt_num(data['input_tokens'])}",
                f"Cache read tokens:  {_fmt_num(data['cache_read_tokens'])} ({data['cache_hit_pct']:.1f}% cache hit rate)",
                f"Output tokens:      {_fmt_num(data['output_tokens'])}",
                f"Uncached + Output:  {_fmt_num(data['uncached_plus_output'])}",
            ]
        )
    else:
        lines.append(
            f"Legacy transcript:  No native token fields logged (~{data['estimated_tokens_approx'] or 0:,} approx tokens from {data['total_chars']:,} chars)"
        )

    if data["models"]:
        lines.extend(["-" * 84, "BY MODEL"])
        for mname, st in sorted(data["models"].items(), key=lambda kv: kv[1]["input_tokens"] + kv[1]["output_tokens"], reverse=True):
            lines.append(
                f"  {mname:<28} turns={st['steps']:>3}  in={st['input_tokens']:>9,}  "
                f"cache={st['cache_read_tokens']:>10,}  out={st['output_tokens']:>8,}"
            )

    if data["tool_counts"]:
        lines.extend(["-" * 84, "TOOLS CALLED"])
        top_tools = ", ".join(f"{k}={v}" for k, v in sorted(data["tool_counts"].items(), key=lambda kv: kv[1], reverse=True)[:12])
        lines.append(f"  {top_tools}")

    if data["heaviest_steps"]:
        lines.extend(["-" * 84, f"TOP {min(top_n, len(data['heaviest_steps']))} HEAVIEST TURNS"])
        for s in data["heaviest_steps"][:top_n]:
            tools_txt = ",".join(s["tools"][:4]) if s["tools"] else "none"
            if data["metered_steps"] > 0:
                lines.append(
                    f"  step={s['step_index']:>3}  {s['model']:<22}  in={s['input_tokens']:>7,}  "
                    f"cache={s['cache_read_tokens']:>8,} ({s['cache_hit_pct']:4.1f}%)  "
                    f"out={s['output_tokens']:>6,}  tools=[{tools_txt}]"
                )
            else:
                lines.append(
                    f"  step={s['step_index']:>3}  est~={s.get('estimated_tokens_approx', 0):>7,}  "
                    f"chars={s['chars']:>8,}  tools=[{tools_txt}]"
                )

    lines.append("=" * 84)
    return "\n".join(lines)


def _strip_titles(payload: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(payload)
    if "title" in out:
        out["title"] = ""
    if "sessions" in out and isinstance(out["sessions"], list):
        out["sessions"] = [{**s, "title": ""} for s in out["sessions"]]
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-dependency Antigravity native token & quota auditor (reads local transcript.jsonl)."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--days", type=int, default=7, help="Roll up sessions over the last N days (default: 7).")
    mode.add_argument("--all", action="store_true", help="Roll up all sessions in the brain directory.")
    mode.add_argument("--latest", action="store_true", help="Audit only the most recently updated session.")
    mode.add_argument("--session", "-s", type=str, default=None, help="Audit a specific session UUID or unique prefix.")
    parser.add_argument("--dir", type=str, default=None, help="Override Antigravity brain directory.")
    parser.add_argument("--top", type=int, default=None, help="Number of top sessions/steps to display.")
    parser.add_argument("--no-titles", action="store_true", help="Redact user prompt titles from output.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    brain_dir = resolve_brain_dir(args.dir)
    if not brain_dir.is_dir():
        print(f"Error: Antigravity brain directory not found: {brain_dir}", file=sys.stderr)
        return 1

    if args.session or args.latest:
        if args.latest:
            dirs = list_session_dirs(brain_dir)
            if not dirs:
                print(f"Error: No transcript sessions found under {brain_dir}", file=sys.stderr)
                return 1
            target_dir = dirs[0]
        else:
            try:
                target_dir = find_session_dir(brain_dir, args.session)
            except ValueError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            if target_dir is None:
                print(f"Error: Session '{args.session}' not found under {brain_dir}", file=sys.stderr)
                return 1

        report = analyze_session(target_dir)
        top_n = args.top if args.top is not None else 5
        if args.no_titles:
            report = _strip_titles(report)
        if args.json:
            output_data = {**report, "heaviest_steps": report.get("heaviest_steps", [])[:top_n]}
            print(json.dumps(output_data, indent=2))
        else:
            print(format_session_report(report, top_n=top_n, hide_titles=args.no_titles))
        return 0 if not report.get("error") else 1

    summary = aggregate_sessions(brain_dir, days=args.days, include_all=args.all)
    top_n = args.top if args.top is not None else 10
    if args.no_titles:
        summary = _strip_titles(summary)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_fleet_report(summary, top_n=top_n, hide_titles=args.no_titles))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
