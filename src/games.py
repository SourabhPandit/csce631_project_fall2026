"""Repeated-game definitions and scripted baselines for the semester project."""

from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Game:
    """Payoff table and labels for one two-player stage game."""

    name: str
    actions: list[str]
    row_payoffs: list[list[int]]
    column_payoffs: list[list[int]]
    rules: str
    stage_nash: list[tuple[str, str]]


GAMES = {
    "prisoners_dilemma": Game(
        "Prisoner's Dilemma",
        ["COOPERATE", "DEFECT"],
        [[3, 0], [5, 1]],
        [[3, 5], [0, 1]],
        "Both players choose COOPERATE or DEFECT. Mutual cooperation pays 3 each; "
        "unilateral defection pays 5 to the defector and 0 to the cooperator; "
        "mutual defection pays 1 each.",
        [("DEFECT", "DEFECT")],
    ),
    "stag_hunt": Game(
        "Stag Hunt",
        ["STAG", "HARE"],
        [[4, 0], [3, 3]],
        [[4, 3], [0, 3]],
        "Both players choose STAG or HARE. Mutual STAG pays 4 each; choosing STAG "
        "alone pays 0 while the HARE player gets 3; mutual HARE pays 3 each.",
        [("STAG", "STAG"), ("HARE", "HARE")],
    ),
}


class ScriptedAgent:
    """Simple baselines used as implementation checks."""

    def __init__(self, policy: str):
        """Store the named baseline policy."""
        self.policy = policy

    def act(self, game: Game, history: list[dict[str, object]], player: str) -> str:
        """Choose one baseline action from the public round history."""
        if self.policy == "always_cooperate":
            return game.actions[0]
        if self.policy == "always_defect":
            return game.actions[1]
        if self.policy == "tit_for_tat":
            if not history:
                return game.actions[0]
            opponent_key = "column_action" if player == "row" else "row_action"
            return str(history[-1][opponent_key])
        raise ValueError("unknown scripted policy")
