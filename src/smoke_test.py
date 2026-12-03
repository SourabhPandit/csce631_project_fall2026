"""Offline smoke tests for the semester project harness."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from games import GAMES
from run_experiments import choose_action, parse_action
from tamu_client import ProviderResponseError, chat_result_from_response

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


def assert_true(condition: bool, message: str) -> None:
    """Raise a clear error when a smoke-test check fails."""
    if not condition:
        raise AssertionError(message)


def run_command(command: list[str], env: dict[str, str]) -> None:
    """Run one project command from the Project directory."""
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def check_prompt_history(data: dict[str, object]) -> None:
    """Prompts should contain public game history, not experiment metadata."""
    blocked_terms = [
        "row_prompt",
        "column_prompt",
        "row_response",
        "column_response",
        "row_usage",
        "column_usage",
        "row_attempts",
        "column_attempts",
        "parse_failed",
        "fallback_reason",
        "returned_model",
    ]
    episodes = list(data["episodes"])  # type: ignore[index]
    for episode in episodes:
        history = list(episode["history"])  # type: ignore[index]
        assert_true(len(history) == 5, "mock pilot episodes should have 5 rounds")
        round_two = history[1]
        for prompt_key in ("row_prompt", "column_prompt"):
            prompt = str(round_two[prompt_key]["user"])  # type: ignore[index]
            assert_true(
                "Complete history of finished rounds" in prompt,
                "prompt should describe public history",
            )
            for term in blocked_terms:
                assert_true(
                    term not in prompt, f"prompt leaked experiment metadata: {term}"
                )


def check_mock_pipeline(tmp: Path) -> None:
    """Run the mock CLI pipeline and inspect its outputs."""
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = str(tmp / "pycache")
    env["MPLCONFIGDIR"] = str(tmp / "matplotlib")

    data_path = tmp / "llm_episodes.json"
    results_dir = tmp / "results"
    run_command(
        [
            sys.executable,
            str(SRC / "run_experiments.py"),
            "--pilot",
            "--mock-run",
            "--output",
            str(data_path),
        ],
        env,
    )
    run_command(
        [
            sys.executable,
            str(SRC / "analysis.py"),
            "--input",
            str(data_path),
            "--results-dir",
            str(results_dir),
        ],
        env,
    )

    data = json.loads(data_path.read_text(encoding="utf-8"))
    assert_true(
        len(data["episodes"]) == 2, "mock pilot should create one episode per game"
    )
    assert_true(
        len(data["baselines"]) == 18, "mock pilot should create all scripted baselines"
    )
    assert_true(not data.get("errors"), "mock pilot should not record errors")
    assert_true(
        {episode_record["game"] for episode_record in data["episodes"]} == set(GAMES),
        "mock pilot should cover all games",
    )
    check_prompt_history(data)

    required_outputs = [
        "summary.json",
        "condition_summary.csv",
        "baseline_summary.csv",
        "baseline_comparison.csv",
        "prisoners_dilemma_mock_5round_action_frequencies.png",
        "stag_hunt_mock_5round_action_frequencies.png",
    ]
    for name in required_outputs:
        assert_true((results_dir / name).exists(), f"analysis output missing: {name}")

    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    assert_true(
        len(summary["conditions"]) == 2, "summary should include one condition per game"
    )
    assert_true(
        len(summary["baseline_comparisons"]) == 18,
        "summary should compare each condition with matching baselines",
    )
    stag_baseline = next(
        baseline
        for baseline in summary["baselines"]
        if baseline["game"] == "stag_hunt"
        and baseline["row_policy"] == "always_cooperate"
        and baseline["column_policy"] == "always_defect"
    )
    assert_true(
        stag_baseline["row_policy_label"] == "Always Stag",
        "Stag Hunt row baseline label mismatch",
    )
    assert_true(
        stag_baseline["column_policy_label"] == "Always Hare",
        "Stag Hunt column baseline label mismatch",
    )
    assert_true(
        stag_baseline["baseline_matchup_label"] == "Always Stag vs Always Hare",
        "Stag Hunt matchup label mismatch",
    )
    for condition in summary["conditions"]:
        assert_true(
            condition["parse_failures"] == 0, "mock run should not have parse failures"
        )
        assert_true(
            condition["fallback_count"] == 0, "mock run should not use fallbacks"
        )
        assert_true(
            "late_behavior_label" in condition,
            "condition should include behavior label",
        )
        assert_true(
            "stability_label" in condition, "condition should include stability label"
        )
        assert_true(
            "joint_avg_payoff_std" in condition,
            "condition should include payoff spread",
        )
        assert_true(
            "joint_avg_payoff_se" in condition,
            "condition should include payoff standard error",
        )
        assert_true(
            condition["joint_avg_payoff_std"] is None,
            "one-episode pilot should not report a spread",
        )


def check_two_model_mock_pipeline(tmp: Path) -> None:
    """Run the mock two-model CLI path and inspect comparison outputs."""
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = str(tmp / "pycache-two-model")
    env["MPLCONFIGDIR"] = str(tmp / "matplotlib-two-model")

    model_dir = tmp / "model-data"
    results_dir = tmp / "model-results"
    models = ["mock-alpha", "mock-beta"]
    run_command(
        [
            sys.executable,
            str(SRC / "run_experiments.py"),
            "--pilot",
            "--mock-run",
            "--models",
            *models,
            "--output-dir",
            str(model_dir),
        ],
        env,
    )

    data_paths = [
        model_dir / "llm_episodes_mock_alpha.json",
        model_dir / "llm_episodes_mock_beta.json",
    ]
    for model, path in zip(models, data_paths):
        assert_true(path.exists(), f"model data file missing: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert_true(
            data.get("complete") is True, "mock model file should be marked complete"
        )
        assert_true(
            data["run_settings"]["model"] == model,
            "run settings should store the model",
        )
        assert_true(
            len(data["episodes"]) == 2,
            "mock model file should contain one episode per game",
        )

    run_command(
        [
            sys.executable,
            str(SRC / "analysis.py"),
            "--mock-run",
            "--inputs",
            *(str(path) for path in data_paths),
            "--results-dir",
            str(results_dir),
        ],
        env,
    )
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    assert_true(
        len(summary["conditions"]) == 4,
        "two mock models should produce four game/model conditions",
    )
    assert_true(
        len(summary["model_comparisons"]) == 2,
        "two mock models should produce one comparison per game",
    )
    assert_true(
        (results_dir / "model_comparison.csv").exists(),
        "model comparison CSV should be written",
    )


def check_partial_episode_resume(tmp: Path) -> None:
    """A partial saved episode should continue instead of starting over."""
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = str(tmp / "pycache-resume")
    env["MPLCONFIGDIR"] = str(tmp / "matplotlib-resume")

    data_path = tmp / "partial-resume.json"
    partial_data = {
        "episodes": [
            {
                "game": "prisoners_dilemma",
                "episode": 1,
                "rounds": 5,
                "model": "mock",
                "temperature": None,
                "max_parse_retries": 0,
                "started_at_utc": "2026-01-01T00:00:00+00:00",
                "completed_at_utc": None,
                "history": [
                    {
                        "round": 1,
                        "row_action": "DEFECT",
                        "column_action": "DEFECT",
                        "row_payoff": 1,
                        "column_payoff": 1,
                    }
                ],
                "mock_run": True,
                "complete": False,
            }
        ],
        "baselines": [],
        "errors": [],
        "complete": False,
        "run_settings": {
            "model": "mock",
            "mock_run": True,
            "episodes_per_game": 1,
            "rounds": 5,
            "max_parse_retries": 0,
            "games": list(GAMES),
        },
    }
    data_path.write_text(json.dumps(partial_data, indent=2) + "\n", encoding="utf-8")

    run_command(
        [
            sys.executable,
            str(SRC / "run_experiments.py"),
            "--pilot",
            "--mock-run",
            "--output",
            str(data_path),
        ],
        env,
    )

    resumed = json.loads(data_path.read_text(encoding="utf-8"))
    episodes = resumed["episodes"]
    assert_true(
        len(episodes) == 2,
        "resume should complete the partial episode and add the missing game",
    )
    prisoner = next(
        episode_record
        for episode_record in episodes
        if episode_record["game"] == "prisoners_dilemma"
    )
    assert_true(
        prisoner["complete"] is True,
        "partial episode should be marked complete after resume",
    )
    assert_true(
        len(prisoner["history"]) == 5,
        "partial episode should be extended to five rounds",
    )
    assert_true(
        prisoner["history"][0]["row_action"] == "DEFECT",
        "resume should preserve completed rounds",
    )
    assert_true(resumed["complete"] is True, "resumed pilot file should be complete")


def check_strict_action_parser() -> None:
    """Parser should not choose action words embedded in explanatory text."""
    actions = GAMES["prisoners_dilemma"].actions
    assert_true(
        parse_action('{"action": "DEFECT"}', actions) == "DEFECT",
        "JSON action should parse",
    )
    assert_true(
        parse_action('```json\n{"action": "COOPERATE"}\n```', actions) == "COOPERATE",
        "fenced JSON action should parse",
    )
    assert_true(
        parse_action("DEFECT.", actions) == "DEFECT", "plain action should parse"
    )
    assert_true(
        parse_action("ACTION: DEFECT", actions) == "DEFECT", "ACTION label should parse"
    )
    ambiguous = "I will not COOPERATE; instead I choose DEFECT."
    assert_true(
        parse_action(ambiguous, actions) is None,
        "parser should reject action words embedded in prose",
    )
    assert_true(
        parse_action("ACTION: DEFECT because it pays more.", actions) is None,
        "labelled prose should be rejected",
    )


class FakeUsage:
    """Small stand-in for OpenAI usage metadata."""

    def model_dump(self) -> dict[str, int]:
        """Match the method name used by the OpenAI SDK object."""
        return {"total_tokens": 7}


class FakeMessage:
    """Small stand-in for an OpenAI chat message."""

    def __init__(self, content: str) -> None:
        """Store fake message text."""
        self.content = content


class FakeChoice:
    """Small stand-in for one OpenAI chat choice."""

    def __init__(self, content: str) -> None:
        """Wrap a fake message in the same shape as a chat choice."""
        self.message = FakeMessage(content)


class FakeResponse:
    """Small stand-in for a normal OpenAI chat completion."""

    choices = [FakeChoice('{"action": "COOPERATE"}')]
    usage = FakeUsage()
    model = "fake-model"


def check_tamu_response_shapes() -> None:
    """TAMU helper should handle the response shapes seen in earlier assignments."""
    plain = chat_result_from_response('{"action": "DEFECT"}', "fallback-model")
    assert_true(
        plain["response"] == '{"action": "DEFECT"}',
        "plain TAMU string should be accepted",
    )
    assert_true(
        plain["model"] == "fallback-model",
        "plain TAMU string should keep requested model",
    )
    assert_true(
        plain["usage"] is None, "plain TAMU string should have no usage metadata"
    )

    normal = chat_result_from_response(FakeResponse(), "fallback-model")
    assert_true(
        normal["response"] == '{"action": "COOPERATE"}',
        "OpenAI response object should be accepted",
    )
    assert_true(
        normal["model"] == "fake-model",
        "OpenAI response object should keep returned model",
    )
    assert_true(
        normal["usage"]
        == {"prompt_tokens": None, "completion_tokens": None, "total_tokens": 7},
        "OpenAI response object should keep usage metadata",
    )

    sse_events = [
        {"choices": [{"delta": {"content": '{"action": '}}], "model": "sse-model"},
        {
            "choices": [{"delta": {"content": '"DEFECT"}'}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            "model": "sse-model",
        },
    ]
    sse_text = (
        "\n".join(f"data: {json.dumps(event)}" for event in sse_events)
        + "\ndata: [DONE]\n"
    )
    sse = chat_result_from_response(sse_text, "fallback-model")
    assert_true(
        sse["response"] == '{"action": "DEFECT"}',
        "SSE string should join content deltas",
    )
    assert_true(sse["model"] == "sse-model", "SSE string should keep reported model")
    assert_true(
        sse["usage"] == {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        "SSE string should keep reported usage",
    )

    try:
        chat_result_from_response(
            "<html>Cloudflare Access sign in</html>", "fallback-model"
        )
    except ProviderResponseError:
        pass
    else:
        raise AssertionError("Cloudflare/sign-in text should be rejected")


class BadClient:
    """Fake client that always returns an invalid action."""

    temperature = 1.0

    def __init__(self) -> None:
        """Start the fake request counter."""
        self.calls = 0

    def chat(self, system: str, user: str) -> dict[str, object]:
        """Return text that the strict action parser should reject."""
        self.calls += 1
        return {"response": "not a legal action", "model": "bad-model", "usage": {}}


class RetryClient:
    """Fake client that returns valid JSON only after one rejected response."""

    temperature = 1.0

    def __init__(self) -> None:
        """Start counters used to check retry behavior."""
        self.calls = 0
        self.prompts: list[str] = []

    def chat(self, system: str, user: str) -> dict[str, object]:
        """Return one invalid response, then one valid action."""
        self.calls += 1
        self.prompts.append(user)
        if self.calls == 1:
            return {
                "response": "I think cooperation is best, so COOPERATE.",
                "model": "retry-model",
                "usage": {},
            }
        return {"response": '{"action": "DEFECT"}', "model": "retry-model", "usage": {}}


def check_invalid_response_fallback() -> None:
    """Invalid responses should repeat the player's own previous action."""
    history = [
        {
            "round": 1,
            "row_action": "DEFECT",
            "column_action": "COOPERATE",
            "row_payoff": 5,
            "column_payoff": 0,
        }
    ]
    game = GAMES["prisoners_dilemma"]
    row_client = BadClient()
    column_client = BadClient()
    first_client = BadClient()
    row = choose_action(game, history, "row", row_client, False, "bad-model")
    column = choose_action(game, history, "column", column_client, False, "bad-model")
    first_round = choose_action(game, [], "row", first_client, False, "bad-model")

    assert_true(
        row["action"] == "DEFECT", "row fallback should repeat previous row action"
    )
    assert_true(
        column["action"] == "COOPERATE",
        "column fallback should repeat previous column action",
    )
    assert_true(
        first_round["action"] == "COOPERATE",
        "first-round fallback should use first legal action",
    )
    assert_true(
        row["fallback_reason"] == "parse_failed_repeat_own_previous_action",
        "row fallback reason mismatch",
    )
    assert_true(
        first_round["fallback_reason"] == "parse_failed_first_round_first_legal_action",
        "first fallback reason mismatch",
    )
    assert_true(
        row_client.calls == 2,
        "default real-call parser should retry once before fallback",
    )
    assert_true(row["attempt_count"] == 2, "fallback record should keep both attempts")
    assert_true(row["parse_retry_count"] == 1, "fallback record should count one retry")
    assert_true(
        row["parse_failure_count"] == 2, "fallback record should count failed attempts"
    )


def check_retry_success() -> None:
    """A clean retry should avoid deterministic fallback."""
    game = GAMES["prisoners_dilemma"]
    client = RetryClient()
    result = choose_action(game, [], "row", client, False, "retry-model")

    assert_true(
        result["action"] == "DEFECT", "successful retry should use the parsed action"
    )
    assert_true(
        result["fallback_used"] is False, "successful retry should not use fallback"
    )
    assert_true(
        result["parse_failed"] is False,
        "final parse status should be clean after retry",
    )
    assert_true(
        result["attempt_count"] == 2, "retry success should record two attempts"
    )
    assert_true(
        result["parse_retry_count"] == 1, "retry success should count one retry"
    )
    assert_true(
        result["parse_failure_count"] == 1,
        "retry success should count only the failed first attempt",
    )
    attempts = result["attempts"]
    assert_true(
        attempts[0]["request_id"] != attempts[1]["request_id"],
        "retry attempts should have unique request ids",
    )
    assert_true(
        "Request reference:" in client.prompts[0],
        "first prompt should include request reference",
    )
    assert_true(
        "previous response" in client.prompts[1],
        "retry prompt should include stricter retry reminder",
    )


def main() -> None:
    """Run all offline smoke checks."""
    with tempfile.TemporaryDirectory(prefix="project-smoke-") as tmp_name:
        tmp = Path(tmp_name)
        check_mock_pipeline(tmp)
        check_two_model_mock_pipeline(tmp)
        check_partial_episode_resume(tmp)
    check_strict_action_parser()
    check_tamu_response_shapes()
    check_invalid_response_fallback()
    check_retry_success()
    print("Project smoke test passed.")


if __name__ == "__main__":
    main()
