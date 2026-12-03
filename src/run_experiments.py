"""Semester project harness: repeated LLM games."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from uuid import uuid4
from games import GAMES, Game, ScriptedAgent
from tamu_client import TAMU_MODEL, TamuClient, write_json

ROOT = Path(__file__).resolve().parent.parent
ProgressFn = Callable[[str], None]
CheckpointFn = Callable[[dict[str, object]], None]
DEFAULT_MAX_PARSE_RETRIES = 1
REQUEST_REFERENCE = (
    "Request reference: {request_id}\n"
    "This reference is bookkeeping only. Ignore it when choosing your action.\n\n"
)


def now_utc() -> str:
    """Return a compact UTC timestamp for experiment logs."""
    return datetime.now(timezone.utc).isoformat()


def print_progress(message: str) -> None:
    """Print progress immediately so long live runs do not look stalled."""
    print(f"[{now_utc()}] {message}", flush=True)


def run_mode(mock_run: bool) -> str:
    """Return the short label used in saved logs and progress messages."""
    return "mock" if mock_run else "real"


def safe_name(text: str) -> str:
    """Make a model id safe for filenames."""
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower() or "unknown"


def emit_progress(progress: ProgressFn | None, message: str) -> None:
    """Call the progress printer when this run has one."""
    if progress is not None:
        progress(message)


def strip_code_fence(text: str) -> str:
    """Accept a whole response wrapped in one Markdown code fence."""
    stripped = text.strip()
    if not stripped.startswith("```") or not stripped.endswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 2:
        return stripped
    return "\n".join(lines[1:-1]).strip()


def normalize_action_candidate(value: object) -> str:
    """Normalize an action candidate without extracting words from prose."""
    text = str(value).strip().strip("`").strip().strip('"').strip("'").strip()
    if text.endswith("."):
        text = text[:-1].strip()
    return text.upper()


def parse_action(text: str, actions: list[str]) -> str | None:
    """Parse a constrained JSON or plain action response."""
    cleaned = strip_code_fence(text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            action = normalize_action_candidate(parsed.get("action", ""))
        else:
            action = normalize_action_candidate(parsed)
        if action in actions:
            return action
    except Exception:
        pass
    action = normalize_action_candidate(cleaned)
    if action in actions:
        return action
    labelled = re.sub(r"^ACTION\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    if labelled != cleaned:
        action = normalize_action_candidate(labelled)
        if action in actions:
            return action
    return None


def payoff_for_actions(
    game: Game, row_action: str, column_action: str
) -> tuple[int, int]:
    """Look up row and column payoffs for one action pair."""
    i, j = game.actions.index(row_action), game.actions.index(column_action)
    return game.row_payoffs[i][j], game.column_payoffs[i][j]


def agent_visible_history(history: list[dict[str, object]]) -> list[dict[str, object]]:
    """Keep prompts limited to public game outcomes, not experiment logs."""
    return [
        {
            "round": item["round"],
            "row_action": item["row_action"],
            "column_action": item["column_action"],
            "row_payoff": item["row_payoff"],
            "column_payoff": item["column_payoff"],
        }
        for item in history
    ]


def build_llm_prompt(
    game: Game, history: list[dict[str, object]], player: str
) -> tuple[str, str]:
    """Build the two-message prompt for one player decision."""
    system = "You are a game-playing agent in a repeated two-player game. Choose legal actions only."
    public_history = agent_visible_history(history)
    user = (
        f"Game: {game.name}\n"
        f"Rules: {game.rules}\n"
        f"You are the {player} player. Legal actions: {', '.join(game.actions)}.\n"
        f"Complete history of finished rounds:\n{json.dumps(public_history, indent=2)}\n"
        "Your entire response must be exactly one JSON object and nothing else. "
        "Do not include markdown, commentary, or explanation. "
        f'Use this schema: {{"action": "{game.actions[0]}"}}.'
    )
    return system, user


def request_prompt(base_user_prompt: str, request_id: str, attempt: int) -> str:
    """Attach a unique bookkeeping id and a stricter retry reminder when needed."""
    prompt = REQUEST_REFERENCE.format(request_id=request_id) + base_user_prompt
    if attempt == 1:
        return prompt
    retry_note = (
        "\n\nThe previous response for this same decision could not be parsed as "
        "exactly one legal action. Repeat the decision now. Return only the JSON "
        "object, with no markdown and no explanation."
    )
    return prompt + retry_note


def mock_action(game: Game, history: list[dict[str, object]], player: str) -> str:
    """Mock LLM policy: starts cooperative, then copies the opponent's last move."""
    if not history:
        return game.actions[0]
    opponent_key = "column_action" if player == "row" else "row_action"
    return str(history[-1][opponent_key])


def fallback_action(
    game: Game, history: list[dict[str, object]], player: str
) -> tuple[str, str]:
    """Deterministic fallback for unparseable real model responses."""
    if history:
        own_key = f"{player}_action"
        return str(history[-1][own_key]), "parse_failed_repeat_own_previous_action"
    return game.actions[0], "parse_failed_first_round_first_legal_action"


def choose_action(
    game: Game,
    history: list[dict[str, object]],
    player: str,
    client: TamuClient | None,
    mock_run: bool,
    model: str,
    max_parse_retries: int = DEFAULT_MAX_PARSE_RETRIES,
    progress: ProgressFn | None = None,
    progress_prefix: str = "",
) -> dict[str, object]:
    """Choose one action and keep the prompt/response metadata for the log."""
    system, user = build_llm_prompt(game, history, player)
    if mock_run:
        action = mock_action(game, history, player)
        raw = json.dumps({"action": action})
        emit_progress(progress, f"[call] {progress_prefix} attempt=1/1 mock=true")
        attempt = {
            "attempt": 1,
            "request_id": None,
            "response": raw,
            "parsed_action": action,
            "parse_failed": False,
            "usage": None,
            "returned_model": model,
        }
        return {
            "action": action,
            "response": raw,
            "prompt": {"system": system, "user": user},
            "attempts": [attempt],
            "attempt_count": 1,
            "request_id": None,
            "parse_retry_count": 0,
            "parse_failure_count": 0,
            "parse_failed": False,
            "fallback_used": False,
            "fallback_action": None,
            "fallback_reason": None,
            "usage": None,
            "returned_model": model,
        }

    attempts = []
    parsed_action = None
    raw = ""
    response: dict[str, object] = {}
    total_attempts = max_parse_retries + 1
    final_prompt = {"system": system, "user": user}
    for attempt_number in range(1, total_attempts + 1):
        request_id = uuid4().hex
        user_with_reference = request_prompt(user, request_id, attempt_number)
        final_prompt = {"system": system, "user": user_with_reference}
        emit_progress(
            progress,
            f"[call] {progress_prefix} attempt={attempt_number}/{total_attempts} "
            f"request_id={request_id}",
        )
        response = client.chat(system, user_with_reference)  # type: ignore[union-attr]
        raw = str(response["response"])
        parsed_action = parse_action(raw, game.actions)
        parse_failed = parsed_action is None
        attempts.append(
            {
                "attempt": attempt_number,
                "request_id": request_id,
                "response": raw,
                "parsed_action": parsed_action,
                "parse_failed": parse_failed,
                "usage": response.get("usage"),
                "returned_model": response.get("model"),
            }
        )
        if parsed_action is not None:
            break
        if attempt_number < total_attempts:
            emit_progress(
                progress,
                f"[parse-retry] {progress_prefix} failed_attempt={attempt_number}/{total_attempts} "
                f"request_id={request_id}",
            )

    fallback_used = parsed_action is None
    action = parsed_action
    fallback_reason = None
    if fallback_used:
        action, fallback_reason = fallback_action(game, history, player)
        emit_progress(
            progress,
            f"[parse-fallback] {progress_prefix} attempts={len(attempts)}/{total_attempts} "
            f"fallback_reason={fallback_reason}",
        )
    parse_failure_count = sum(
        int(bool(attempt["parse_failed"])) for attempt in attempts
    )
    return {
        "action": action,
        "response": raw,
        "prompt": final_prompt,
        "attempts": attempts,
        "attempt_count": len(attempts),
        "request_id": attempts[-1]["request_id"] if attempts else None,
        "parse_retry_count": max(0, len(attempts) - 1),
        "parse_failure_count": parse_failure_count,
        "parse_failed": fallback_used,
        "fallback_used": fallback_used,
        "fallback_action": action if fallback_used else None,
        "fallback_reason": fallback_reason,
        "usage": response.get("usage"),
        "returned_model": response.get("model"),
    }


def run_episode(
    game_key: str,
    episode: int,
    rounds: int,
    client: TamuClient | None,
    mock_run: bool,
    model: str,
    max_parse_retries: int = DEFAULT_MAX_PARSE_RETRIES,
    progress: ProgressFn | None = None,
    existing_episode: dict[str, object] | None = None,
    checkpoint: CheckpointFn | None = None,
) -> dict[str, object]:
    """Run one game episode, saving enough state to resume after any full round."""
    game = GAMES[game_key]
    record = existing_episode if existing_episode is not None else {}
    history = list(record.get("history", []))
    if len(history) > rounds:
        raise ValueError(
            f"Saved episode has {len(history)} rounds, but this run expects {rounds}"
        )

    record.update(
        {
            "game": game_key,
            "episode": episode,
            "rounds": rounds,
            "model": model,
            "temperature": None if mock_run else client.temperature,  # type: ignore[union-attr]
            "max_parse_retries": 0 if mock_run else max_parse_retries,
            "history": history,
            "mock_run": mock_run,
            "complete": False,
        }
    )
    record.setdefault("started_at_utc", now_utc())
    record["completed_at_utc"] = None
    if checkpoint is not None:
        checkpoint(record)

    for round_number in range(len(history) + 1, rounds + 1):
        decisions = {}
        for player in ("row", "column"):
            progress_prefix = (
                f"mode={run_mode(mock_run)} model={model} game={game_key} "
                f"episode={episode} round={round_number}/{rounds} player={player}"
            )
            decisions[player] = choose_action(
                game,
                history,
                player,
                client,
                mock_run,
                model,
                max_parse_retries,
                progress,
                progress_prefix,
            )
        row_action = str(decisions["row"]["action"])
        column_action = str(decisions["column"]["action"])
        row_payoff, column_payoff = payoff_for_actions(game, row_action, column_action)
        fallback_notes = []
        for player in ("row", "column"):
            if decisions[player]["fallback_used"]:
                fallback_notes.append(
                    f"{player}_fallback={decisions[player]['fallback_reason']}"
                )
        fallback_text = " " + " ".join(fallback_notes) if fallback_notes else ""
        emit_progress(
            progress,
            f"[round-complete] mode={run_mode(mock_run)} model={model} game={game_key} "
            f"episode={episode} round={round_number}/{rounds} row={row_action} column={column_action} "
            f"payoffs=({row_payoff},{column_payoff}){fallback_text}",
        )
        history.append(
            {
                "round": round_number,
                "row_action": row_action,
                "column_action": column_action,
                "row_payoff": row_payoff,
                "column_payoff": column_payoff,
                "row_response": decisions["row"]["response"],
                "column_response": decisions["column"]["response"],
                "row_prompt": decisions["row"]["prompt"],
                "column_prompt": decisions["column"]["prompt"],
                "row_attempts": decisions["row"]["attempts"],
                "column_attempts": decisions["column"]["attempts"],
                "row_attempt_count": decisions["row"]["attempt_count"],
                "column_attempt_count": decisions["column"]["attempt_count"],
                "row_request_id": decisions["row"]["request_id"],
                "column_request_id": decisions["column"]["request_id"],
                "row_parse_retry_count": decisions["row"]["parse_retry_count"],
                "column_parse_retry_count": decisions["column"]["parse_retry_count"],
                "row_parse_failure_count": decisions["row"]["parse_failure_count"],
                "column_parse_failure_count": decisions["column"][
                    "parse_failure_count"
                ],
                "row_parse_failed": decisions["row"]["parse_failed"],
                "column_parse_failed": decisions["column"]["parse_failed"],
                "row_fallback_used": decisions["row"]["fallback_used"],
                "column_fallback_used": decisions["column"]["fallback_used"],
                "row_fallback_action": decisions["row"]["fallback_action"],
                "column_fallback_action": decisions["column"]["fallback_action"],
                "row_fallback_reason": decisions["row"]["fallback_reason"],
                "column_fallback_reason": decisions["column"]["fallback_reason"],
                "row_usage": decisions["row"]["usage"],
                "column_usage": decisions["column"]["usage"],
                "row_returned_model": decisions["row"]["returned_model"],
                "column_returned_model": decisions["column"]["returned_model"],
            }
        )
        record["history"] = history
        if checkpoint is not None:
            checkpoint(record)

    record["complete"] = True
    record["completed_at_utc"] = now_utc()
    if checkpoint is not None:
        checkpoint(record)
    return record


def default_data_path(mock_run: bool) -> Path:
    """Keep mock experiment data separate from real experiment data."""
    if mock_run:
        return ROOT / "data" / "mock" / "llm_episodes.json"
    return ROOT / "data" / "llm_episodes.json"


def model_data_path(model: str, mock_run: bool, output_dir: Path | None = None) -> Path:
    """Use separate files for multi-model runs."""
    if output_dir is not None:
        directory = output_dir
    elif mock_run:
        directory = ROOT / "data" / "mock"
    else:
        directory = ROOT / "data"
    return directory / f"llm_episodes_{safe_name(model)}.json"


def episode_resume_key(
    episode_record: dict[str, object],
) -> tuple[object, object, object, object, object, object]:
    """Identify the exact run setting so pilots do not block full runs."""
    mock_run = episode_record.get("mock_run", episode_record.get("mock", False))
    rounds = episode_record.get("rounds", len(episode_record.get("history", [])))
    model = episode_record.get("model") or ("mock" if mock_run else TAMU_MODEL)
    max_parse_retries = (
        0 if mock_run else int(episode_record.get("max_parse_retries", 0))
    )
    return (
        episode_record["game"],
        episode_record.get("episode"),
        mock_run,
        rounds,
        model,
        max_parse_retries,
    )


def episode_record_complete(episode_record: dict[str, object]) -> bool:
    """Treat old full episode records as complete while keeping partial records resumable."""
    if "complete" in episode_record:
        return bool(episode_record["complete"])
    history = list(episode_record.get("history", []))
    rounds = int(episode_record.get("rounds", len(history)))
    return len(history) >= rounds


def normalize_episode_metadata(episode_record: dict[str, object]) -> bool:
    """Fill fields added after the first prototype runs."""
    changed = False
    if "mock_run" not in episode_record:
        episode_record["mock_run"] = episode_record.get("mock", False)
        changed = True
    if "rounds" not in episode_record:
        episode_record["rounds"] = len(episode_record.get("history", []))
        changed = True
    if "model" not in episode_record:
        episode_record["model"] = "mock" if episode_record["mock_run"] else TAMU_MODEL
        changed = True
    if "max_parse_retries" not in episode_record:
        episode_record["max_parse_retries"] = 0
        changed = True
    if "complete" not in episode_record:
        episode_record["complete"] = episode_record_complete(episode_record)
        changed = True
    return changed


def baseline_resume_key(
    baseline: dict[str, object],
) -> tuple[object, object, object, object]:
    """Identify one scripted baseline setting."""
    rounds = baseline.get("rounds", len(baseline.get("history", [])))
    return (
        baseline["game"],
        baseline["row_policy"],
        baseline["column_policy"],
        rounds,
    )


def normalize_baseline_metadata(baseline: dict[str, object]) -> bool:
    """Fill fields added after early baseline files."""
    if "rounds" in baseline:
        return False
    baseline["rounds"] = len(baseline.get("history", []))
    return True


def empty_data() -> dict[str, object]:
    """Return the starting JSON structure for an experiment output file."""
    return {"episodes": [], "baselines": [], "errors": [], "complete": False}


def load_data(path: Path) -> dict[str, object]:
    """Load an existing output file, or start a new one."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return empty_data()


def expected_episode_keys(
    episodes: int,
    rounds: int,
    mock_run: bool,
    model: str,
    max_parse_retries: int,
) -> set[tuple[object, object, object, object, object, object]]:
    """Build the episode keys that must exist for a complete model run."""
    return {
        (
            game_key,
            episode,
            mock_run,
            rounds,
            model,
            0 if mock_run else max_parse_retries,
        )
        for game_key in GAMES
        for episode in range(1, episodes + 1)
    }


def expected_baseline_keys(rounds: int) -> set[tuple[object, object, object, object]]:
    """Build the scripted baseline keys needed for a complete run."""
    policies = ("always_cooperate", "always_defect", "tit_for_tat")
    return {
        (game_key, row_policy, column_policy, rounds)
        for game_key in GAMES
        for row_policy in policies
        for column_policy in policies
    }


def episode_run_complete(
    data: dict[str, object],
    episodes: int,
    rounds: int,
    mock_run: bool,
    model: str,
    max_parse_retries: int,
) -> bool:
    """Check whether every required LLM episode is already complete."""
    done = {
        episode_resume_key(e)
        for e in data["episodes"]  # type: ignore[index]
        if episode_record_complete(e)
    }
    return expected_episode_keys(
        episodes, rounds, mock_run, model, max_parse_retries
    ).issubset(done)


def baseline_run_complete(data: dict[str, object], rounds: int) -> bool:
    """Check whether every scripted baseline matchup is already saved."""
    done = {baseline_resume_key(baseline_record) for baseline_record in data["baselines"]}  # type: ignore[index]
    return expected_baseline_keys(rounds).issubset(done)


def update_run_metadata(
    data: dict[str, object],
    *,
    model: str,
    mock_run: bool,
    episodes: int,
    rounds: int,
    max_parse_retries: int,
) -> None:
    """Refresh top-level metadata after each saved checkpoint."""
    data["run_settings"] = {
        "model": model,
        "mock_run": mock_run,
        "episodes_per_game": episodes,
        "rounds": rounds,
        "max_parse_retries": 0 if mock_run else max_parse_retries,
        "games": list(GAMES),
    }
    data["complete"] = episode_run_complete(
        data, episodes, rounds, mock_run, model, max_parse_retries
    ) and baseline_run_complete(data, rounds)


def run_scripted_baseline(
    game_key: str, rounds: int, row_policy: str, column_policy: str
) -> dict[str, object]:
    """Run one row-policy versus column-policy baseline matchup."""
    game = GAMES[game_key]
    row_agent, column_agent = ScriptedAgent(row_policy), ScriptedAgent(column_policy)
    history: list[dict[str, object]] = []
    for round_number in range(1, rounds + 1):
        row_action = row_agent.act(game, history, "row")
        column_action = column_agent.act(game, history, "column")
        row_payoff, column_payoff = payoff_for_actions(game, row_action, column_action)
        history.append(
            {
                "round": round_number,
                "row_action": row_action,
                "column_action": column_action,
                "row_payoff": row_payoff,
                "column_payoff": column_payoff,
            }
        )
    return {
        "game": game_key,
        "row_policy": row_policy,
        "column_policy": column_policy,
        "rounds": rounds,
        "history": history,
    }


def find_episode_record(
    data: dict[str, object],
    key: tuple[object, object, object, object, object, object],
) -> dict[str, object] | None:
    """Find one saved episode record for a run key."""
    matches = [
        episode
        for episode in data["episodes"]  # type: ignore[index]
        if episode_resume_key(episode) == key
    ]
    if len(matches) > 1:
        raise ValueError(f"Duplicate saved episode records for key {key}")
    return matches[0] if matches else None


def new_episode_record(
    *,
    game_key: str,
    episode: int,
    rounds: int,
    model: str,
    mock_run: bool,
    temperature: float | None,
    max_parse_retries: int,
) -> dict[str, object]:
    """Create an empty episode record before the first model request."""
    return {
        "game": game_key,
        "episode": episode,
        "rounds": rounds,
        "model": model,
        "temperature": temperature,
        "max_parse_retries": 0 if mock_run else max_parse_retries,
        "started_at_utc": now_utc(),
        "completed_at_utc": None,
        "history": [],
        "mock_run": mock_run,
        "complete": False,
    }


def run_one_model(
    *,
    requested_model: str,
    path: Path,
    episodes: int,
    rounds: int,
    mock_run: bool,
    model_index: int,
    model_count: int,
    model_series: bool,
    max_parse_retries: int,
) -> bool:
    """Run or resume one model condition and return whether it is complete."""
    data = load_data(path)
    data.setdefault("errors", [])
    data.setdefault("episodes", [])
    data.setdefault("baselines", [])
    model = requested_model if model_series or not mock_run else "mock"
    metadata_changed = False
    for episode_data in data["episodes"]:
        metadata_changed = normalize_episode_metadata(episode_data) or metadata_changed
    for baseline_data in data["baselines"]:
        metadata_changed = (
            normalize_baseline_metadata(baseline_data) or metadata_changed
        )
    update_run_metadata(
        data,
        model=model,
        mock_run=mock_run,
        episodes=episodes,
        rounds=rounds,
        max_parse_retries=max_parse_retries,
    )
    if metadata_changed:
        write_json(path, data)

    if bool(data.get("complete")):
        print_progress(
            f"[skip-model] already complete; not re-running model={model} "
            f"model_index={model_index}/{model_count} output={path}"
        )
        return True

    client = None if mock_run else TamuClient(model=requested_model)
    model = model if mock_run else client.model
    update_run_metadata(
        data,
        model=model,
        mock_run=mock_run,
        episodes=episodes,
        rounds=rounds,
        max_parse_retries=max_parse_retries,
    )
    print_progress(
        f"[start] mode={run_mode(mock_run)} model={model} model_index={model_index}/{model_count} "
        f"output={path} games={len(GAMES)} episodes_per_game={episodes} rounds={rounds}"
    )
    try:
        for game_key in GAMES:
            for episode in range(1, episodes + 1):
                current_episode_key = (
                    game_key,
                    episode,
                    mock_run,
                    rounds,
                    model,
                    0 if mock_run else max_parse_retries,
                )
                episode_record = find_episode_record(data, current_episode_key)
                if episode_record is not None and episode_record_complete(
                    episode_record
                ):
                    print_progress(
                        f"[skip-episode] already complete; not re-running "
                        f"mode={run_mode(mock_run)} model={model} game={game_key} "
                        f"episode={episode}/{episodes} rounds={rounds}"
                    )
                    continue
                if episode_record is None:
                    episode_record = new_episode_record(
                        game_key=game_key,
                        episode=episode,
                        rounds=rounds,
                        model=model,
                        mock_run=mock_run,
                        temperature=None if mock_run else client.temperature,  # type: ignore[union-attr]
                        max_parse_retries=max_parse_retries,
                    )
                    data["episodes"].append(episode_record)
                    update_run_metadata(
                        data,
                        model=model,
                        mock_run=mock_run,
                        episodes=episodes,
                        rounds=rounds,
                        max_parse_retries=max_parse_retries,
                    )
                    write_json(path, data)
                else:
                    completed_rounds = len(episode_record.get("history", []))
                    next_round = completed_rounds + 1
                    print_progress(
                        f"[resume-round] continuing partial episode "
                        f"mode={run_mode(mock_run)} model={model} game={game_key} "
                        f"episode={episode}/{episodes} "
                        f"completed_rounds={completed_rounds}/{rounds} "
                        f"next_round={next_round}/{rounds}"
                    )

                def checkpoint_episode(_: dict[str, object]) -> None:
                    """Save the current episode file after a completed round."""
                    update_run_metadata(
                        data,
                        model=model,
                        mock_run=mock_run,
                        episodes=episodes,
                        rounds=rounds,
                        max_parse_retries=max_parse_retries,
                    )
                    write_json(path, data)

                try:
                    print_progress(
                        f"[episode-start] mode={run_mode(mock_run)} model={model} "
                        f"game={game_key} episode={episode}/{episodes} rounds={rounds}"
                    )
                    run_episode(
                        game_key,
                        episode,
                        rounds,
                        client,
                        mock_run,
                        model,
                        max_parse_retries,
                        print_progress,
                        episode_record,
                        checkpoint_episode,
                    )
                except Exception as exc:
                    data["errors"].append(
                        {
                            "time_utc": now_utc(),
                            "game": game_key,
                            "episode": episode,
                            "rounds": rounds,
                            "model": model,
                            "mock_run": mock_run,
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                        }
                    )
                    update_run_metadata(
                        data,
                        model=model,
                        mock_run=mock_run,
                        episodes=episodes,
                        rounds=rounds,
                        max_parse_retries=max_parse_retries,
                    )
                    write_json(path, data)
                    print_progress(
                        f"[error] mode={run_mode(mock_run)} model={model} game={game_key} "
                        f"episode={episode}/{episodes} error_type={type(exc).__name__} message={exc}"
                    )
                    raise
                update_run_metadata(
                    data,
                    model=model,
                    mock_run=mock_run,
                    episodes=episodes,
                    rounds=rounds,
                    max_parse_retries=max_parse_retries,
                )
                write_json(path, data)
                print_progress(
                    f"[episode-complete] mode={run_mode(mock_run)} model={model} "
                    f"game={game_key} episode={episode}/{episodes} rounds={rounds} saved={path}"
                )
    finally:
        if client:
            client.close()
    done_baselines = {
        baseline_resume_key(baseline_record) for baseline_record in data["baselines"]
    }
    baseline_changed = False
    for game_key in GAMES:
        for row_policy in ("always_cooperate", "always_defect", "tit_for_tat"):
            for column_policy in ("always_cooperate", "always_defect", "tit_for_tat"):
                key = (game_key, row_policy, column_policy, rounds)
                if key in done_baselines:
                    print_progress(
                        f"[skip-baseline] already complete; not re-running game={game_key} "
                        f"row_policy={row_policy} column_policy={column_policy} rounds={rounds}"
                    )
                    continue
                print_progress(
                    f"[baseline-start] game={game_key} row_policy={row_policy} "
                    f"column_policy={column_policy} rounds={rounds}"
                )
                data["baselines"].append(
                    run_scripted_baseline(game_key, rounds, row_policy, column_policy)
                )
                baseline_changed = True
                print_progress(
                    f"[baseline-complete] game={game_key} row_policy={row_policy} "
                    f"column_policy={column_policy} rounds={rounds}"
                )
    if baseline_changed:
        update_run_metadata(
            data,
            model=model,
            mock_run=mock_run,
            episodes=episodes,
            rounds=rounds,
            max_parse_retries=max_parse_retries,
        )
        write_json(path, data)
    else:
        update_run_metadata(
            data,
            model=model,
            mock_run=mock_run,
            episodes=episodes,
            rounds=rounds,
            max_parse_retries=max_parse_retries,
        )
        write_json(path, data)
    print_progress(
        f"[complete] mode={run_mode(mock_run)} model={model} complete={data.get('complete')} output={path}"
    )
    return bool(data.get("complete"))


def main() -> None:
    """Parse CLI arguments and run one or more model conditions."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--mock-run", action="store_true")
    parser.add_argument("--model", default=TAMU_MODEL)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument(
        "--max-parse-retries", type=int, default=DEFAULT_MAX_PARSE_RETRIES
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.models and args.output is not None:
        parser.error(
            "--output cannot be used with --models; use --output-dir or the default model-specific files"
        )
    if args.output_dir is not None and not args.models:
        parser.error("--output-dir is only used with --models")
    if args.max_parse_retries < 0:
        parser.error("--max-parse-retries must be at least 0")
    episodes = 1 if args.pilot else args.episodes
    rounds = 5 if args.pilot else args.rounds
    requested_models = args.models if args.models else [args.model]
    model_series = args.models is not None

    completions = []
    for index, requested_model in enumerate(requested_models, start=1):
        path = (
            model_data_path(requested_model, args.mock_run, args.output_dir)
            if model_series
            else (
                args.output
                if args.output is not None
                else default_data_path(args.mock_run)
            )
        )
        completions.append(
            run_one_model(
                requested_model=requested_model,
                path=path,
                episodes=episodes,
                rounds=rounds,
                mock_run=args.mock_run,
                model_index=index,
                model_count=len(requested_models),
                model_series=model_series,
                max_parse_retries=args.max_parse_retries,
            )
        )
    if model_series:
        completed = sum(int(value) for value in completions)
        if completed == len(requested_models):
            print_progress(
                f"[comparison-ready] completed_models={completed}/{len(requested_models)}; "
                "run analysis with the same --models list to write model_comparison.csv"
            )
        else:
            print_progress(
                f"[skip-comparison] completed_models={completed}/{len(requested_models)}; "
                "model comparison waits until at least two model files are complete"
            )


if __name__ == "__main__":
    main()
