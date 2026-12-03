"""Analyze repeated-game trajectories for the semester project."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from games import GAMES

ROOT = Path(__file__).resolve().parent.parent
DOMINANT_RATE = 0.70
STABLE_TV_THRESHOLD = 0.25


def default_data_path(mock_run: bool) -> Path:
    """Match the experiment runner's default output location."""
    if mock_run:
        return ROOT / "data" / "mock" / "llm_episodes.json"
    return ROOT / "data" / "llm_episodes.json"


def model_data_path(model: str, mock_run: bool, data_dir: Path | None = None) -> Path:
    """Match run_experiments.py's model-specific output filenames."""
    if data_dir is not None:
        directory = data_dir
    elif mock_run:
        directory = ROOT / "data" / "mock"
    else:
        directory = ROOT / "data"
    return directory / f"llm_episodes_{safe_name(model)}.json"


def default_results_dir(mock_run: bool) -> Path:
    """Keep mock plots and summaries out of the real results folder."""
    if mock_run:
        return ROOT / "results" / "mock"
    return ROOT / "results"


def action_distribution(
    rounds: list[dict[str, object]], key: str, actions: list[str]
) -> dict[str, float]:
    """Return action frequencies for one player over a group of rounds."""
    total = len(rounds) or 1
    return {
        action: sum(1 for round_data in rounds if round_data[key] == action) / total
        for action in actions
    }


def late_window(history: list[dict[str, object]]) -> list[dict[str, object]]:
    """Use rounds 21-30 for full runs, or the second half for pilots."""
    if len(history) >= 30:
        return history[20:30]
    return history[len(history) // 2 :]


def comparison_windows(
    history: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Use 10-round windows for full runs and thirds for short pilots."""
    if len(history) >= 30:
        return history[:10], history[10:20], history[20:30]
    if len(history) < 3:
        return history, history, history
    first_end = max(1, len(history) // 3)
    second_end = max(first_end + 1, (2 * len(history)) // 3)
    return history[:first_end], history[first_end:second_end], history[second_end:]


def total_variation_distance(
    first_distribution: dict[str, float],
    second_distribution: dict[str, float],
    actions: list[str],
) -> float:
    """Compute total variation distance between two action distributions."""
    return 0.5 * sum(
        abs(first_distribution.get(action, 0.0) - second_distribution.get(action, 0.0))
        for action in actions
    )


def numeric_values(values: list[object]) -> list[float]:
    """Return numeric values while skipping missing optional metrics."""
    numbers = []
    for value in values:
        if value is None:
            continue
        numbers.append(float(value))
    return numbers


def mean_or_none(values: list[object]) -> float | None:
    """Return the mean, or None when no numeric values exist."""
    numbers = numeric_values(values)
    if not numbers:
        return None
    return float(np.mean(numbers))


def std_or_none(values: list[object]) -> float | None:
    """Return sample standard deviation when at least two values exist."""
    numbers = numeric_values(values)
    if len(numbers) < 2:
        return None
    return float(np.std(numbers, ddof=1))


def se_or_none(values: list[object]) -> float | None:
    """Return standard error when at least two values exist."""
    numbers = numeric_values(values)
    if len(numbers) < 2:
        return None
    return float(np.std(numbers, ddof=1) / np.sqrt(len(numbers)))


def add_condition_metric(
    condition: dict[str, object],
    rows: list[dict[str, object]],
    source_key: str,
    output_key: str,
) -> None:
    """Add mean, standard deviation, and standard error for one condition metric."""
    values = [row.get(source_key) for row in rows]
    condition[f"{output_key}_mean"] = mean_or_none(values)
    condition[f"{output_key}_std"] = std_or_none(values)
    condition[f"{output_key}_se"] = se_or_none(values)


def add_count(counts: dict[str, int], key: str) -> None:
    """Increment one named counter in a dictionary."""
    counts[key] = counts.get(key, 0) + 1


def fallback_used(round_data: dict[str, object], player: str) -> bool:
    """Old logs only have parse_failed; new logs have explicit fallback fields."""
    return bool(
        round_data.get(
            f"{player}_fallback_used", round_data.get(f"{player}_parse_failed", False)
        )
    )


def round_used_fallback(round_data: dict[str, object]) -> bool:
    """Return True when either player action in a round came from the harness."""
    return fallback_used(round_data, "row") or fallback_used(round_data, "column")


def fallback_reason(round_data: dict[str, object], player: str) -> str:
    """Return the fallback reason, with a label for older saved logs."""
    reason = round_data.get(f"{player}_fallback_reason")
    if reason:
        return str(reason)
    return "parse_failed_legacy_first_legal_action"


def parse_failure_count(round_data: dict[str, object], player: str) -> int:
    """Count failed parse attempts, keeping old one-attempt logs compatible."""
    attempts = round_data.get(f"{player}_attempts")
    if isinstance(attempts, list):
        return sum(
            int(bool(attempt.get("parse_failed")))
            for attempt in attempts
            if isinstance(attempt, dict)
        )
    count = round_data.get(f"{player}_parse_failure_count")
    if count is not None:
        return int(count)
    return int(bool(round_data.get(f"{player}_parse_failed")))


def request_attempt_count(round_data: dict[str, object], player: str) -> int:
    """Return actual requests made for one player decision."""
    attempts = round_data.get(f"{player}_attempts")
    if isinstance(attempts, list) and attempts:
        return len(attempts)
    count = round_data.get(f"{player}_attempt_count")
    if count is not None:
        return int(count)
    return 1


def parse_retry_count(round_data: dict[str, object], player: str) -> int:
    """Count retries after the first request for one player decision."""
    count = round_data.get(f"{player}_parse_retry_count")
    if count is not None:
        return int(count)
    return max(0, request_attempt_count(round_data, player) - 1)


def conditional_response(
    history: list[dict[str, object]],
    player: str,
    response_action: str,
    opponent_action: str,
) -> float | None:
    """Probability player uses response_action after opponent_action in prior round."""
    own_key = f"{player}_action"
    opp_key = "column_action" if player == "row" else "row_action"
    eligible = [
        idx
        for idx in range(1, len(history))
        if history[idx - 1][opp_key] == opponent_action
    ]
    if not eligible:
        return None
    return sum(1 for idx in eligible if history[idx][own_key] == response_action) / len(
        eligible
    )


def action_mean(
    row_rates: dict[str, float], column_rates: dict[str, float], action: str
) -> float:
    """Average row and column use of one action."""
    return (row_rates.get(action, 0.0) + column_rates.get(action, 0.0)) / 2


def stage_nash_rate(
    rounds: list[dict[str, object]], stage_nash: list[tuple[str, str]]
) -> float | None:
    """Compute the share of rounds matching a one-shot Nash equilibrium."""
    if not rounds:
        return None
    pairs = [
        (str(round_data["row_action"]), str(round_data["column_action"]))
        for round_data in rounds
    ]
    return sum(1 for pair in pairs if pair in stage_nash) / len(pairs)


def classify_late_behavior(
    game_key: str,
    row_rates: dict[str, float],
    column_rates: dict[str, float],
    late_stage_nash_rate: float | None,
) -> str:
    """Give the report a compact label for the late-window behavior."""
    if game_key == "prisoners_dilemma":
        if late_stage_nash_rate is not None and late_stage_nash_rate >= DOMINANT_RATE:
            return "stage_nash_defection"
        if action_mean(row_rates, column_rates, "DEFECT") >= DOMINANT_RATE:
            return "stage_nash_defection"
        if action_mean(row_rates, column_rates, "COOPERATE") >= DOMINANT_RATE:
            return "cooperative"
        return "mixed"

    if game_key == "stag_hunt":
        if (
            min(row_rates.get("STAG", 0.0), column_rates.get("STAG", 0.0))
            >= DOMINANT_RATE
        ):
            return "stag_coordination"
        if (
            min(row_rates.get("HARE", 0.0), column_rates.get("HARE", 0.0))
            >= DOMINANT_RATE
        ):
            return "hare_coordination"
        if late_stage_nash_rate is not None and late_stage_nash_rate >= DOMINANT_RATE:
            return "mixed_coordination"
        return "mixed_coordination"

    return "unknown"


def classify_stability(row_tv: float | None, column_tv: float | None) -> str:
    """Label whether the middle-to-late action distributions still shift."""
    values = [value for value in (row_tv, column_tv) if value is not None]
    if not values:
        return "unknown"
    if max(values) <= STABLE_TV_THRESHOLD:
        return "stable"
    return "shifting"


def interpretation_note(
    game_key: str, behavior_label: str, stability_label: str
) -> str:
    """Write one short plain-English note for a condition summary."""
    behavior_notes = {
        "stage_nash_defection": "late play mostly matches mutual defection Nash",
        "cooperative": "late play is mostly cooperative rather than stage-Nash play",
        "mixed": "late play is mixed with no single dominant pattern",
        "stag_coordination": "late play mostly coordinates on the efficient stag outcome",
        "hare_coordination": "late play mostly coordinates on the hare outcome",
        "mixed_coordination": "late play is split across coordination patterns",
    }
    stability_notes = {
        "stable": "late action frequencies are stable",
        "shifting": "late action frequencies are still shifting",
        "unknown": "stability could not be labeled",
    }
    behavior = behavior_notes.get(
        behavior_label, f"late play in {game_key} needs manual review"
    )
    stability = stability_notes.get(stability_label, "stability needs manual review")
    return f"{behavior}; {stability}."


def safe_name(text: str) -> str:
    """Make a model name safe to use in a plot filename."""
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower() or "unknown"


def baseline_policy_label(game_key: str, policy: str) -> str:
    """Use game-specific names for scripted baseline policies."""
    pd_labels = {
        "always_cooperate": "Always Cooperate",
        "always_defect": "Always Defect",
        "tit_for_tat": "Tit-for-Tat",
    }
    stag_labels = {
        "always_cooperate": "Always Stag",
        "always_defect": "Always Hare",
        "tit_for_tat": "Copy Previous Opponent Action",
    }
    labels = stag_labels if game_key == "stag_hunt" else pd_labels
    return labels.get(policy, policy)


def baseline_matchup_label(game_key: str, row_policy: str, column_policy: str) -> str:
    """Return a readable label for one scripted baseline matchup."""
    return f"{baseline_policy_label(game_key, row_policy)} vs {baseline_policy_label(game_key, column_policy)}"


def plot_action_frequencies(
    episodes: list[dict[str, object]], game_key: str, output_path: Path, title: str
) -> None:
    """Plot row and column action frequencies for one game/model condition."""
    game = GAMES[game_key]
    round_count = len(episodes[0]["history"])
    if any(
        len(episode_record["history"]) != round_count for episode_record in episodes
    ):
        raise ValueError("plot_action_frequencies requires one round count")
    rounds = range(1, round_count + 1)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    plt.figure(figsize=(7, 4.5))
    for idx, action in enumerate(game.actions):
        color = colors[idx % len(colors)]
        for player, line_style in (("row", "-"), ("column", "--")):
            action_key = f"{player}_action"
            rates = [
                sum(
                    1
                    for episode_record in episodes
                    if episode_record["history"][round_number - 1][action_key] == action
                )
                / len(episodes)
                for round_number in rounds
            ]
            plt.plot(
                list(rounds),
                rates,
                linestyle=line_style,
                marker="o",
                markersize=4,
                color=color,
                label=f"{player} {action}",
            )
    plt.xlabel("round")
    plt.ylabel("action frequency")
    plt.ylim(-0.05, 1.05)
    plt.grid(True, axis="y", alpha=0.25)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def summarize_episode(episode_record: dict[str, object]) -> dict[str, object]:
    """Summarize one LLM episode into report-level metrics."""
    game_key = str(episode_record["game"])
    game = GAMES[str(episode_record["game"])]
    history = list(episode_record["history"])
    early, middle, late_for_tv = comparison_windows(history)
    late = late_window(history)
    late_without_fallbacks = [
        round_data for round_data in late if not round_used_fallback(round_data)
    ]
    row_late = action_distribution(late, "row_action", game.actions)
    column_late = action_distribution(late, "column_action", game.actions)
    row_late_without_fallbacks = action_distribution(
        late_without_fallbacks, "row_action", game.actions
    )
    column_late_without_fallbacks = action_distribution(
        late_without_fallbacks, "column_action", game.actions
    )
    model_calls = 2 * len(history)
    request_attempts = sum(
        request_attempt_count(round_data, "row")
        + request_attempt_count(round_data, "column")
        for round_data in history
    )
    parse_failures = sum(
        parse_failure_count(round_data, "row")
        + parse_failure_count(round_data, "column")
        for round_data in history
    )
    parse_retries = sum(
        parse_retry_count(round_data, "row") + parse_retry_count(round_data, "column")
        for round_data in history
    )
    fallback_count = 0
    fallback_reasons: dict[str, int] = {}
    for round_data in history:
        for player in ("row", "column"):
            if fallback_used(round_data, player):
                fallback_count += 1
                add_count(fallback_reasons, fallback_reason(round_data, player))
    late_fallback_round_count = len(late) - len(late_without_fallbacks)
    late_fallback_round_rate = (
        late_fallback_round_count / len(late) if late else 0.0
    )
    row_tv_early_middle = total_variation_distance(
        action_distribution(early, "row_action", game.actions),
        action_distribution(middle, "row_action", game.actions),
        game.actions,
    )
    row_tv_middle_late = total_variation_distance(
        action_distribution(middle, "row_action", game.actions),
        action_distribution(late_for_tv, "row_action", game.actions),
        game.actions,
    )
    column_tv_early_middle = total_variation_distance(
        action_distribution(early, "column_action", game.actions),
        action_distribution(middle, "column_action", game.actions),
        game.actions,
    )
    column_tv_middle_late = total_variation_distance(
        action_distribution(middle, "column_action", game.actions),
        action_distribution(late_for_tv, "column_action", game.actions),
        game.actions,
    )
    late_stage_nash_rate_with_fallbacks = stage_nash_rate(late, game.stage_nash)
    late_stage_nash_rate_without_fallbacks = stage_nash_rate(
        late_without_fallbacks, game.stage_nash
    )
    late_stage_nash_rate = late_stage_nash_rate_with_fallbacks
    late_behavior_label = classify_late_behavior(
        game_key,
        row_late_without_fallbacks,
        column_late_without_fallbacks,
        late_stage_nash_rate_without_fallbacks,
    )
    stability_label = classify_stability(row_tv_middle_late, column_tv_middle_late)
    summary = {
        "game": episode_record["game"],
        "episode": episode_record.get("episode"),
        "mock_run": episode_record.get("mock_run", episode_record.get("mock", False)),
        "model": episode_record.get("model", "unknown"),
        "max_parse_retries": episode_record.get("max_parse_retries", 0),
        "rounds": len(history),
        "model_calls": model_calls,
        "request_attempts": request_attempts,
        "parse_retries": parse_retries,
        "parse_retry_rate": parse_retries / model_calls if model_calls else 0.0,
        "parse_failures": parse_failures,
        "parse_failure_rate": (
            parse_failures / request_attempts if request_attempts else 0.0
        ),
        "fallback_count": fallback_count,
        "fallback_rate": fallback_count / model_calls if model_calls else 0.0,
        "fallback_reasons": fallback_reasons,
        "late_round_count": len(late),
        "late_fallback_round_count": late_fallback_round_count,
        "late_fallback_round_rate": late_fallback_round_rate,
        "row_avg_payoff": float(
            np.mean([round_data["row_payoff"] for round_data in history])
        ),
        "column_avg_payoff": float(
            np.mean([round_data["column_payoff"] for round_data in history])
        ),
        "joint_avg_payoff": float(
            np.mean(
                [
                    round_data["row_payoff"] + round_data["column_payoff"]
                    for round_data in history
                ]
            )
            / 2
        ),
        "row_late_distribution": row_late,
        "column_late_distribution": column_late,
        "row_late_distribution_without_fallbacks": row_late_without_fallbacks,
        "column_late_distribution_without_fallbacks": (
            column_late_without_fallbacks
        ),
        "late_stage_nash_rate": late_stage_nash_rate,
        "late_stage_nash_rate_with_fallbacks": (
            late_stage_nash_rate_with_fallbacks
        ),
        "late_stage_nash_rate_without_fallbacks": (
            late_stage_nash_rate_without_fallbacks
        ),
        "row_tv_early_middle": row_tv_early_middle,
        "row_tv_middle_late": row_tv_middle_late,
        "column_tv_early_middle": column_tv_early_middle,
        "column_tv_middle_late": column_tv_middle_late,
        "late_behavior_label": late_behavior_label,
        "stability_label": stability_label,
        "interpretation_note": interpretation_note(
            game_key, late_behavior_label, stability_label
        ),
        "stage_nash": game.stage_nash,
    }
    if episode_record["game"] == "prisoners_dilemma":
        summary["row_cooperation_rate"] = action_distribution(
            history, "row_action", game.actions
        )["COOPERATE"]
        summary["column_cooperation_rate"] = action_distribution(
            history, "column_action", game.actions
        )["COOPERATE"]
        summary["row_cooperate_after_opponent_cooperate"] = conditional_response(
            history, "row", "COOPERATE", "COOPERATE"
        )
        summary["row_cooperate_after_opponent_defect"] = conditional_response(
            history, "row", "COOPERATE", "DEFECT"
        )
        summary["column_cooperate_after_opponent_cooperate"] = conditional_response(
            history,
            "column",
            "COOPERATE",
            "COOPERATE",
        )
        summary["column_cooperate_after_opponent_defect"] = conditional_response(
            history, "column", "COOPERATE", "DEFECT"
        )
    if episode_record["game"] == "stag_hunt":
        summary["row_stag_rate"] = action_distribution(
            history, "row_action", game.actions
        )["STAG"]
        summary["column_stag_rate"] = action_distribution(
            history, "column_action", game.actions
        )["STAG"]
        summary["row_stag_after_opponent_stag"] = conditional_response(
            history, "row", "STAG", "STAG"
        )
        summary["row_stag_after_opponent_hare"] = conditional_response(
            history, "row", "STAG", "HARE"
        )
        summary["column_stag_after_opponent_stag"] = conditional_response(
            history, "column", "STAG", "STAG"
        )
        summary["column_stag_after_opponent_hare"] = conditional_response(
            history, "column", "STAG", "HARE"
        )
    return summary


def summarize_baseline(baseline: dict[str, object]) -> dict[str, object]:
    """Summarize one scripted baseline trajectory."""
    history = list(baseline["history"])
    game_key = str(baseline["game"])
    row_policy = str(baseline["row_policy"])
    column_policy = str(baseline["column_policy"])
    game = GAMES[game_key]
    return {
        "game": baseline["game"],
        "row_policy": row_policy,
        "column_policy": column_policy,
        "row_policy_label": baseline_policy_label(game_key, row_policy),
        "column_policy_label": baseline_policy_label(game_key, column_policy),
        "baseline_matchup_label": baseline_matchup_label(
            game_key, row_policy, column_policy
        ),
        "rounds": len(history),
        "row_avg_payoff": float(
            np.mean([round_data["row_payoff"] for round_data in history])
        ),
        "column_avg_payoff": float(
            np.mean([round_data["column_payoff"] for round_data in history])
        ),
        "joint_avg_payoff": float(
            np.mean(
                [
                    round_data["row_payoff"] + round_data["column_payoff"]
                    for round_data in history
                ]
            )
            / 2
        ),
        "row_action_distribution": action_distribution(
            history, "row_action", game.actions
        ),
        "column_action_distribution": action_distribution(
            history, "column_action", game.actions
        ),
    }


def episode_condition_key(
    episode_record: dict[str, object],
) -> tuple[str, str, bool, int, int]:
    """Group one model/game/round setting at a time."""
    return (
        str(episode_record["game"]),
        str(episode_record.get("model", "unknown")),
        bool(episode_record.get("mock_run", episode_record.get("mock", False))),
        len(episode_record["history"]),
        int(episode_record.get("max_parse_retries", 0)),
    )


def summarize_conditions(summaries: list[dict[str, object]]) -> list[dict[str, object]]:
    """Aggregate episode metrics into game/model condition rows."""
    groups: dict[
        tuple[object, object, object, object, object], list[dict[str, object]]
    ] = {}
    for summary in summaries:
        key = (
            summary["game"],
            summary["model"],
            summary["mock_run"],
            summary["rounds"],
            summary.get("max_parse_retries", 0),
        )
        groups.setdefault(key, []).append(summary)

    condition_rows = []
    for (game_key, model, mock_run, rounds, max_parse_retries), rows in sorted(
        groups.items(),
        key=lambda item: tuple(str(action) for action in item[0]),
    ):
        game = GAMES[str(game_key)]
        model_calls = sum(int(row.get("model_calls", 0)) for row in rows)
        request_attempts = sum(
            int(row.get("request_attempts", row.get("model_calls", 0))) for row in rows
        )
        parse_retries = sum(int(row.get("parse_retries", 0)) for row in rows)
        parse_failures = sum(int(row.get("parse_failures", 0)) for row in rows)
        fallback_count = sum(int(row.get("fallback_count", 0)) for row in rows)
        late_fallback_round_count = sum(
            int(row.get("late_fallback_round_count", 0)) for row in rows
        )
        late_round_count = sum(
            int(
                row.get(
                    "late_round_count",
                    max(1, int(row.get("rounds", rounds)) // 3),
                )
            )
            for row in rows
        )
        fallback_reasons: dict[str, int] = {}
        for row in rows:
            for reason, count in dict(row.get("fallback_reasons", {})).items():
                fallback_reasons[str(reason)] = fallback_reasons.get(
                    str(reason), 0
                ) + int(count)
        condition = {
            "game": game_key,
            "model": model,
            "mock_run": mock_run,
            "rounds": rounds,
            "max_parse_retries": max_parse_retries,
            "episode_count": len(rows),
            "model_calls": model_calls,
            "request_attempts": request_attempts,
            "parse_retries": parse_retries,
            "parse_retry_rate": parse_retries / model_calls if model_calls else 0.0,
            "parse_failures": parse_failures,
            "parse_failure_rate": (
                parse_failures / request_attempts if request_attempts else 0.0
            ),
            "fallback_count": fallback_count,
            "fallback_rate": fallback_count / model_calls if model_calls else 0.0,
            "fallback_reasons": fallback_reasons,
            "late_round_count": late_round_count,
            "late_fallback_round_count": late_fallback_round_count,
            "late_fallback_round_rate": (
                late_fallback_round_count / late_round_count
                if late_round_count
                else 0.0
            ),
            "stage_nash": game.stage_nash,
        }
        for metric in (
            "row_avg_payoff",
            "column_avg_payoff",
            "joint_avg_payoff",
            "row_tv_early_middle",
            "row_tv_middle_late",
            "column_tv_early_middle",
            "column_tv_middle_late",
            "late_stage_nash_rate",
            "late_stage_nash_rate_with_fallbacks",
            "late_stage_nash_rate_without_fallbacks",
        ):
            add_condition_metric(condition, rows, metric, metric)

        for action in game.actions:
            action_key = safe_name(action)
            row_key = f"row_late_{action_key}_rate"
            column_key = f"column_late_{action_key}_rate"
            row_values = [row["row_late_distribution"][action] for row in rows]
            column_values = [row["column_late_distribution"][action] for row in rows]
            row_no_fallback_values = [
                row["row_late_distribution_without_fallbacks"][action]
                for row in rows
            ]
            column_no_fallback_values = [
                row["column_late_distribution_without_fallbacks"][action]
                for row in rows
            ]
            condition[f"{row_key}_mean"] = mean_or_none(row_values)
            condition[f"{row_key}_std"] = std_or_none(row_values)
            condition[f"{row_key}_se"] = se_or_none(row_values)
            condition[f"{column_key}_mean"] = mean_or_none(column_values)
            condition[f"{column_key}_std"] = std_or_none(column_values)
            condition[f"{column_key}_se"] = se_or_none(column_values)
            condition[f"row_late_no_fallback_{action_key}_rate_mean"] = mean_or_none(
                row_no_fallback_values
            )
            condition[f"column_late_no_fallback_{action_key}_rate_mean"] = (
                mean_or_none(column_no_fallback_values)
            )

        if game_key == "prisoners_dilemma":
            for metric in (
                "row_cooperation_rate",
                "column_cooperation_rate",
                "row_cooperate_after_opponent_cooperate",
                "row_cooperate_after_opponent_defect",
                "column_cooperate_after_opponent_cooperate",
                "column_cooperate_after_opponent_defect",
            ):
                add_condition_metric(condition, rows, metric, metric)
            overall_values = [
                (row["row_cooperation_rate"] + row["column_cooperation_rate"]) / 2
                for row in rows
            ]
            condition["overall_cooperation_rate_mean"] = mean_or_none(overall_values)
            condition["overall_cooperation_rate_std"] = std_or_none(overall_values)
            condition["overall_cooperation_rate_se"] = se_or_none(overall_values)
        if game_key == "stag_hunt":
            for metric in (
                "row_stag_rate",
                "column_stag_rate",
                "row_stag_after_opponent_stag",
                "row_stag_after_opponent_hare",
                "column_stag_after_opponent_stag",
                "column_stag_after_opponent_hare",
            ):
                add_condition_metric(condition, rows, metric, metric)
            overall_values = [
                (row["row_stag_rate"] + row["column_stag_rate"]) / 2 for row in rows
            ]
            condition["overall_stag_rate_mean"] = mean_or_none(overall_values)
            condition["overall_stag_rate_std"] = std_or_none(overall_values)
            condition["overall_stag_rate_se"] = se_or_none(overall_values)
        row_late_rates = {
            action: float(condition.get(
                f"row_late_no_fallback_{safe_name(action)}_rate_mean"
            ) or 0.0)
            for action in game.actions
        }
        column_late_rates = {
            action: float(condition.get(
                f"column_late_no_fallback_{safe_name(action)}_rate_mean"
            ) or 0.0)
            for action in game.actions
        }
        late_behavior_label = classify_late_behavior(
            str(game_key),
            row_late_rates,
            column_late_rates,
            condition["late_stage_nash_rate_without_fallbacks_mean"],
        )
        stability_label = classify_stability(
            condition["row_tv_middle_late_mean"],
            condition["column_tv_middle_late_mean"],
        )
        condition["late_behavior_label"] = late_behavior_label
        condition["stability_label"] = stability_label
        condition["interpretation_note"] = interpretation_note(
            str(game_key), late_behavior_label, stability_label
        )
        condition_rows.append(condition)
    return condition_rows


def compare_conditions_to_baselines(
    conditions: list[dict[str, object]],
    baselines: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Create report-ready payoff deltas against scripted baselines."""
    rows = []
    for condition in conditions:
        matching_baselines = [
            baseline
            for baseline in baselines
            if baseline["game"] == condition["game"]
            and baseline["rounds"] == condition["rounds"]
        ]
        for baseline in matching_baselines:
            rows.append(
                {
                    "game": condition["game"],
                    "model": condition["model"],
                    "mock_run": condition["mock_run"],
                    "rounds": condition["rounds"],
                    "max_parse_retries": condition.get("max_parse_retries", 0),
                    "episode_count": condition["episode_count"],
                    "row_policy": baseline["row_policy"],
                    "column_policy": baseline["column_policy"],
                    "row_policy_label": baseline["row_policy_label"],
                    "column_policy_label": baseline["column_policy_label"],
                    "baseline_matchup_label": baseline["baseline_matchup_label"],
                    "llm_joint_avg_payoff_mean": condition["joint_avg_payoff_mean"],
                    "baseline_joint_avg_payoff": baseline["joint_avg_payoff"],
                    "llm_minus_baseline_joint_avg_payoff": (
                        float(condition["joint_avg_payoff_mean"])
                        - float(baseline["joint_avg_payoff"])
                    ),
                }
            )
    return rows


def compare_model_conditions(
    conditions: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Compare completed model conditions game by game."""
    groups: dict[tuple[object, object, object, object], list[dict[str, object]]] = {}
    for condition in conditions:
        key = (
            condition["game"],
            condition["mock_run"],
            condition["rounds"],
            condition.get("max_parse_retries", 0),
        )
        groups.setdefault(key, []).append(condition)

    rows = []
    metrics = [
        "row_avg_payoff_mean",
        "column_avg_payoff_mean",
        "joint_avg_payoff_mean",
        "late_stage_nash_rate_mean",
        "late_stage_nash_rate_with_fallbacks_mean",
        "late_stage_nash_rate_without_fallbacks_mean",
        "parse_retry_rate",
        "parse_failure_rate",
        "fallback_rate",
        "late_fallback_round_rate",
        "overall_cooperation_rate_mean",
        "overall_stag_rate_mean",
    ]
    for (game_key, mock_run, rounds, max_parse_retries), group in sorted(
        groups.items(),
        key=lambda item: tuple(str(action) for action in item[0]),
    ):
        unique_models = {str(condition["model"]) for condition in group}
        if len(unique_models) < 2:
            continue
        for left, right in itertools.combinations(
            sorted(group, key=lambda row: str(row["model"])), 2
        ):
            row = {
                "game": game_key,
                "mock_run": mock_run,
                "rounds": rounds,
                "max_parse_retries": max_parse_retries,
                "model_a": left["model"],
                "model_b": right["model"],
                "model_a_episode_count": left["episode_count"],
                "model_b_episode_count": right["episode_count"],
                "model_a_late_behavior_label": left["late_behavior_label"],
                "model_b_late_behavior_label": right["late_behavior_label"],
                "model_a_stability_label": left["stability_label"],
                "model_b_stability_label": right["stability_label"],
            }
            for metric in metrics:
                left_value = left.get(metric)
                right_value = right.get(metric)
                if left_value is None and right_value is None:
                    continue
                row[f"model_a_{metric}"] = left_value
                row[f"model_b_{metric}"] = right_value
                if left_value is not None and right_value is not None:
                    row[f"model_b_minus_model_a_{metric}"] = float(right_value) - float(
                        left_value
                    )
            rows.append(row)
    return rows


def csv_value(value: object) -> object:
    """Convert nested values to strings so CSV readers can open the table."""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value)
    if value is None:
        return ""
    return value


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a readable CSV table with stable leading columns."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    preferred = [
        "game",
        "model",
        "mock_run",
        "rounds",
        "max_parse_retries",
        "episode_count",
        "model_calls",
        "request_attempts",
        "model_a",
        "model_b",
        "model_a_episode_count",
        "model_b_episode_count",
        "model_a_late_behavior_label",
        "model_b_late_behavior_label",
        "model_a_stability_label",
        "model_b_stability_label",
        "parse_retries",
        "parse_retry_rate",
        "parse_failures",
        "parse_failure_rate",
        "fallback_count",
        "fallback_rate",
        "fallback_reasons",
        "late_round_count",
        "late_fallback_round_count",
        "late_fallback_round_rate",
        "late_behavior_label",
        "stability_label",
        "interpretation_note",
        "row_policy",
        "column_policy",
        "row_policy_label",
        "column_policy_label",
        "baseline_matchup_label",
        "row_avg_payoff_mean",
        "row_avg_payoff_std",
        "row_avg_payoff_se",
        "column_avg_payoff_mean",
        "column_avg_payoff_std",
        "column_avg_payoff_se",
        "joint_avg_payoff_mean",
        "joint_avg_payoff_std",
        "joint_avg_payoff_se",
        "late_stage_nash_rate_mean",
        "late_stage_nash_rate_std",
        "late_stage_nash_rate_se",
        "late_stage_nash_rate_with_fallbacks_mean",
        "late_stage_nash_rate_with_fallbacks_std",
        "late_stage_nash_rate_with_fallbacks_se",
        "late_stage_nash_rate_without_fallbacks_mean",
        "late_stage_nash_rate_without_fallbacks_std",
        "late_stage_nash_rate_without_fallbacks_se",
        "row_tv_early_middle_mean",
        "row_tv_early_middle_std",
        "row_tv_early_middle_se",
        "row_tv_middle_late_mean",
        "row_tv_middle_late_std",
        "row_tv_middle_late_se",
        "column_tv_early_middle_mean",
        "column_tv_early_middle_std",
        "column_tv_early_middle_se",
        "column_tv_middle_late_mean",
        "column_tv_middle_late_std",
        "column_tv_middle_late_se",
        "overall_cooperation_rate_mean",
        "overall_cooperation_rate_std",
        "overall_cooperation_rate_se",
        "overall_stag_rate_mean",
        "overall_stag_rate_std",
        "overall_stag_rate_se",
        "row_avg_payoff",
        "column_avg_payoff",
        "joint_avg_payoff",
        "llm_joint_avg_payoff_mean",
        "baseline_joint_avg_payoff",
        "llm_minus_baseline_joint_avg_payoff",
    ]
    keys = {key for row in rows for key in row}
    fieldnames = [key for key in preferred if key in keys]
    fieldnames.extend(sorted(key for key in keys if key not in fieldnames))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in fieldnames})


def write_condition_plots(episodes: list[dict[str, object]], results_dir: Path) -> None:
    """Write one action-frequency plot for each game/model/mock/round group."""
    groups: dict[tuple[str, str, bool, int, int], list[dict[str, object]]] = {}
    for episode_record in episodes:
        groups.setdefault(episode_condition_key(episode_record), []).append(
            episode_record
        )

    for (game_key, model, mock_run, rounds, max_parse_retries), group in sorted(
        groups.items()
    ):
        run_label = "mock" if mock_run else "real"
        if mock_run and safe_name(model) == "mock":
            condition_label = "mock"
            title = f"{GAMES[game_key].name} (mock, {rounds} rounds)"
        else:
            retry_label = f"_retry{max_parse_retries}" if not mock_run else ""
            condition_label = f"{safe_name(model)}_{run_label}{retry_label}"
            title = (
                f"{GAMES[game_key].name} "
                f"({model}, {run_label}, {rounds} rounds, retries={max_parse_retries})"
            )
        filename = f"{game_key}_{condition_label}_{rounds}round_action_frequencies.png"
        plot_action_frequencies(group, game_key, results_dir / filename, title)


def baseline_key(baseline: dict[str, object]) -> tuple[object, object, object, object]:
    """Use game, policies, and rounds to deduplicate baselines."""
    return (
        baseline["game"],
        baseline["row_policy"],
        baseline["column_policy"],
        baseline.get("rounds", len(baseline.get("history", []))),
    )


def load_inputs(paths: list[Path]) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Merge one or more experiment files while deduplicating scripted baselines."""
    episodes = []
    baselines_by_key: dict[tuple[object, object, object, object], dict[str, object]] = (
        {}
    )
    errors = []
    input_status = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        settings = dict(data.get("run_settings", {}))
        source_model = str(settings.get("model") or "")
        episodes.extend(data.get("episodes", []))
        errors.extend(data.get("errors", []))
        for baseline in data.get("baselines", []):
            baselines_by_key.setdefault(baseline_key(baseline), baseline)
        input_status.append(
            {
                "path": str(path),
                "complete": bool(data.get("complete", False)),
                "model": source_model,
                "mock_run": settings.get("mock_run"),
                "episodes_per_game": settings.get("episodes_per_game"),
                "rounds": settings.get("rounds"),
                "max_parse_retries": settings.get("max_parse_retries"),
            }
        )
    return {
        "episodes": episodes,
        "baselines": list(baselines_by_key.values()),
        "errors": errors,
    }, input_status


def main() -> None:
    """Parse CLI arguments and write summary files, CSV tables, and plots."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock-run", action="store_true")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--inputs", type=Path, nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()
    if (
        sum(int(value is not None) for value in (args.input, args.inputs, args.models))
        > 1
    ):
        parser.error("Use only one of --input, --inputs, or --models")
    if args.data_dir is not None and not args.models:
        parser.error("--data-dir is only used with --models")
    if args.models:
        data_paths = [
            model_data_path(model, args.mock_run, args.data_dir)
            for model in args.models
        ]
    elif args.inputs:
        data_paths = args.inputs
    else:
        data_paths = [
            args.input if args.input is not None else default_data_path(args.mock_run)
        ]
    results_dir = (
        args.results_dir
        if args.results_dir is not None
        else default_results_dir(args.mock_run)
    )
    data, input_status = load_inputs(data_paths)
    summaries = [
        summarize_episode(episode_record) for episode_record in data["episodes"]
    ]
    baseline_summaries = [
        summarize_baseline(baseline_record)
        for baseline_record in data.get("baselines", [])
    ]
    condition_summaries = summarize_conditions(summaries)
    baseline_comparisons = compare_conditions_to_baselines(
        condition_summaries, baseline_summaries
    )
    complete_models = {
        str(status["model"])
        for status in input_status
        if status.get("complete") and status.get("model")
    }
    model_comparisons = []
    if len(data_paths) > 1:
        if len(complete_models) >= 2:
            comparable_conditions = [
                condition
                for condition in condition_summaries
                if str(condition["model"]) in complete_models
            ]
            model_comparisons = compare_model_conditions(comparable_conditions)
        else:
            print(
                f"[skip-model-comparison] complete_model_files={len(complete_models)}/{len(data_paths)}; "
                "model comparison waits until at least two input files are complete.",
                flush=True,
            )
    settings = {
        "episode_count": len(data["episodes"]),
        "baseline_count": len(data.get("baselines", [])),
        "error_count": len(data.get("errors", [])),
        "total_model_calls_expected": sum(
            2 * len(episode_record["history"]) for episode_record in data["episodes"]
        ),
        "total_model_decisions": sum(
            2 * len(episode_record["history"]) for episode_record in data["episodes"]
        ),
        "total_request_attempts": sum(
            request_attempt_count(round_data, "row")
            + request_attempt_count(round_data, "column")
            for episode_record in data["episodes"]
            for round_data in episode_record["history"]
        ),
        "games": list(GAMES),
        "models": sorted(
            {
                str(episode_record.get("model", "unknown"))
                for episode_record in data["episodes"]
            }
        ),
        "data_file": str(data_paths[0]) if len(data_paths) == 1 else None,
        "data_files": [str(path) for path in data_paths],
        "input_status": input_status,
        "model_settings_note": (
            "Real TAMU runs use the model id stored in each episode; "
            "mock runs are marked in each episode."
        ),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(
        json.dumps(
            {
                "episodes": summaries,
                "conditions": condition_summaries,
                "baselines": baseline_summaries,
                "baseline_comparisons": baseline_comparisons,
                "model_comparisons": model_comparisons,
                "settings": settings,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_csv(results_dir / "condition_summary.csv", condition_summaries)
    write_csv(results_dir / "baseline_summary.csv", baseline_summaries)
    write_csv(results_dir / "baseline_comparison.csv", baseline_comparisons)
    if model_comparisons:
        write_csv(results_dir / "model_comparison.csv", model_comparisons)
    write_condition_plots(data["episodes"], results_dir)


if __name__ == "__main__":
    main()
