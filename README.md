# Semester Project: Repeated Game Behavior of LLM Agents

This project studies whether two separately prompted LLM agents converge to
stable behavior in repeated Prisoner's Dilemma and Stag Hunt games. The core
experiment records full repeated-game trajectories, compares them with scripted
baselines, and summarizes action frequencies, payoffs, stability, and
history-conditioned responses.

## Setup

Install the small dependency set:

```bash
python3 -m pip install -r requirements.txt
```

For real TAMU runs, export credentials before running the experiment:

```bash
export TAMU_API_KEY="..."
export CF_COOKIE="CF_Authorization=..."
```

The code also accepts `TAMU_COURSE_API_KEY` instead of `TAMU_API_KEY`, and
`CF_AUTHORIZATION` or `TAMU_CF_AUTH_KEY` instead of `CF_COOKIE`. The optional
`TAMU_BASE_URL` defaults to `https://chat.tamu.ai/api`.

## Mock Validation

Use this only to check that the pipeline runs without spending TAMU calls:

```bash
python3 src/run_experiments.py --pilot --mock-run
python3 src/analysis.py --mock-run
```

Mock data is written under `data/mock/`, and mock plots/summaries are written
under `results/mock/`. Mock output is structural validation only; do not use it
as empirical evidence in the final report.

## Smoke Test

Run the offline smoke test before real TAMU runs:

```bash
python3 src/smoke_test.py
```

The smoke test uses temporary files to check the mock runner, analysis outputs,
prompt-history isolation, behavior/stability labels, invalid-response retries,
and deterministic fallback handling.

## Real Pilot

Run one 5-round episode per game for the default model:

```bash
python3 src/run_experiments.py --pilot
python3 src/analysis.py
```

This pilot uses about 20 model calls: 2 games x 1 episode x 5 rounds x 2
players. Real runs attach a unique bookkeeping request reference to each model
request and retry an unparseable action response once by default before using
the deterministic fallback.

## Full Real Run

Run the default one-model experiment:

```bash
python3 src/run_experiments.py
python3 src/analysis.py
```

The default model is `protected.Claude Sonnet 4.5`. A full one-model run uses
about 1,200 model calls: 2 games x 10 episodes x 30 rounds x 2 players.

## Two-Model Real Run

The planned model-family comparison uses:

- `protected.Claude Sonnet 4.5`
- `protected.gpt-5-nano`

Run both model conditions sequentially. The final analyzed run used 20
episodes per game-model condition:

```bash
python3 src/run_experiments.py --episodes 20 --models "protected.Claude Sonnet 4.5" "protected.gpt-5-nano"
python3 src/analysis.py --models "protected.Claude Sonnet 4.5" "protected.gpt-5-nano"
```

The final two-model experiment uses about 4,800 model calls. Each model is saved
to a separate file, such as
`data/llm_episodes_protected_claude_sonnet_4_5.json` and
`data/llm_episodes_protected_gpt_5_nano.json`. The runner completes one model
file before starting the next. Rerunning the same command skips completed model
files, episodes, and baselines. If a run stops mid-episode, the runner resumes
after the last completed round in that episode. The analysis writes
`model_comparison.csv` only when at least two model files are complete.

## Custom Paths

By default, real data is stored in `data/llm_episodes.json`, and real summaries
and plots are written to `results/`. To use a separate data file:

```bash
python3 src/run_experiments.py --output data/pilot_claude.json --pilot
python3 src/analysis.py --input data/pilot_claude.json --results-dir results/pilot_claude
```

For a custom directory with `--models`, use:

```bash
python3 src/run_experiments.py --models "protected.Claude Sonnet 4.5" "protected.gpt-5-nano" --output-dir data/model_runs
python3 src/analysis.py --models "protected.Claude Sonnet 4.5" "protected.gpt-5-nano" --data-dir data/model_runs --results-dir results/model_runs
```

To change the explicit parse-retry policy for real model calls, use
`--max-parse-retries`. For example, `--max-parse-retries 2` allows two repeat
requests after malformed action responses. Use `--max-parse-retries 0` to
restore the original no-retry behavior.

## Outputs

The experiment data records:

- prompts sent to each player;
- raw model responses;
- request ids, retry attempts, parsed actions, parse-fallback flags, fallback
  actions, and fallback reasons;
- payoff trajectories;
- returned model names and usage metadata;
- episode start/completion timestamps;
- API errors that stop a run.

The runner writes the data file before an episode starts and after each
completed round. On restart, progress messages distinguish complete skipped
work from partial resumed work with `[skip-model]`, `[skip-episode]`,
`[skip-baseline]`, and `[resume-round]`.

The analysis writes:

- `summary.json` with per-episode metrics, condition-level aggregates,
  late-behavior labels, stability labels, scripted-baseline summaries, and
  LLM-versus-baseline payoff comparisons;
- `condition_summary.csv` for report-ready `game x model x rounds` rows;
- `baseline_summary.csv` for scripted baseline outcomes, with raw policy ids
  and game-specific readable labels;
- `baseline_comparison.csv` for LLM payoff deltas against each labeled
  baseline;
- `model_comparison.csv`, when at least two complete model files are analyzed,
  for behavior and payoff deltas between model conditions;
- action-frequency plots for each `game x model x mock/real x rounds`
  condition, with row-player and column-player frequencies shown separately.

If a real model response cannot be parsed as a legal action, the runner records
the raw response and repeats the request with a new request id. If all allowed
attempts fail, it uses a deterministic fallback: repeat that player's own
previous action when possible, otherwise use the first legal action in round 1.
Check retry, parse-failure, and fallback rates before interpreting real results.
The analysis reports late-window Nash rates both with fallback rounds included
and with fallback rounds excluded; the late-behavior label uses the no-fallback
rate so deterministic harness actions are not treated as model strategy.


