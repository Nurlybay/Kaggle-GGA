# Kaggle GGA — Generalist Gaming Agent

Notebooks for the Kaggle **Generalist Gaming Agent (GGA)** competition. An agent watches a game screen and picks one action per step. It has to play games it has never seen before.

## Notebooks

| Notebook | Model / stack | Public LB | Summary |
|---|---|---|---|
| [`gga-starter-gemma-4-31b-on-transformers.ipynb`](gga-starter-gemma-4-31b-on-transformers.ipynb) | Gemma 4 31B on plain 🤗 transformers | — | A minimal starter agent. Gemma looks at the screenshot and returns one action as JSON. |
| [`gga-0-388-coach-actor.ipynb`](gga-0-388-coach-actor.ipynb) | Qwen3.8-Flash-Next (125B MoE, 6B active) on SGLang (Pennyroyal fork v2.5.3, MTP drafter) | **0.374 / 0.388** (two runs) | A fast actor plus a stateful thinking coach, with scripted solvers for the sample games. |

### 1. Starter: Gemma 4 31B on transformers

- Gemma 4 31B is multimodal. It reads the game frame and replies with `{"tool": ..., "params": ...}`, using screen coordinates on a 0–999 grid.
- Every reply is pre-filled with `{"tool":"`, and decoding uses prompt lookup to speed it up.
- If the reply is not valid JSON, the agent plays `skip`. Each reply has a budget of about 1.25 s (`REPLY_SECONDS`).
- The notebook runs in four steps:
  1. **Setup** installs Chromium and loads Gemma (1–2 min).
  2. **The agent** defines the `Agent` class.
  3. **Play** plays one sample game locally and saves a recording. Choose the game with `GAME` (`asteroid_capitalist`, `blarglike`, `cavebots`, `off_line`); `PLAY_SECONDS` and `AGENT_VIEW` are also set here.
  4. **Submit** is done with *Save & Run All*, then by submitting that version.

### 2. GGA 0.388: Stateful Thinking Coach + Fast Actor

This notebook builds on the public Qwen3.8-Flash-Next stack and adds a stronger coach.

- **Fast actor:** a low-latency picker (`ACT_SECONDS=0.25`) that turns the current plan into concrete clicks and keys.
- **Thinking coach:** runs in the background and spends up to 2000 reasoning tokens per call.
- **Stateful coach:** keeps one prefix-cached conversation per game, with a 64k context trimmed to the most recent exchanges, so it remembers what it has already tried.
- **v2 stack features:**
  - crops the frame to the game area
  - uses a 1.5 s program commit window
  - fixes an off-by-one error in input attribution
- **Scripted solvers** for the sample games each score close to 1.0: `asteroid_capitalist`, `blarglike` and `cavebots`. A `generic` fallback handles other games, and `dispatch.py` routes each game to its solver.
- **Startup:** a prebuilt SGLang SM120 cache brings startup down to about 6.5 min.

The notebook has four sections:
1. Config & setup
2. Launch SGLang in the background
3. Model backends
4. The agent

The agent itself is split into modules: `o1_perception.py`, `o1_actions.py`, `o1_pickers.py`, and `o1_agent.py`. The main class, `TwoTierAgent`, pairs an orchestrator with a picker and clicks through game menus on the first step.

## Agent interface

A submission exposes an agent with a single method:

```python
class Agent:
    def step(self, obs, tools) -> gga.protocol.Action:
        ...
```

It is served with `kaggle_evaluation.gga.gga_inference_server.GGAInferenceServer`. The competition sets two limits:
- the server must be up within **15 minutes**
- each decision must take **≤ 90 seconds**

## Running

1. Upload the notebook to Kaggle and attach the competition data and the model or dataset inputs it references.
2. Run it interactively to watch a local game, or use **Save & Run All** to produce a submission.
3. Submit the saved version from the competition page.

## Learning exercises and latency measurements

Besides the notebooks, this repo holds small exercises written while studying how the coach-actor notebook's backend works. They run locally with plain Python and need no GPU.

| File | What it practices |
|---|---|
| `ops.py` | Parsing `click x y; press k` text into operations; tolerating malformed input |
| `img.py` | JPEG + base64 size and encode time at different resolutions and qualities |
| `server.py` | A toy HTTP "coach" with random latency (one slow reply in ten) |
| `bench.py` | A benchmark client: mean, median, p95, max and failed count |
| `play.py` | `BackgroundCoach`: one worker thread and a `Future` polled each turn |
| `manager.py` | `Backend`: an error counter with a bounded number of relaunches |
| `game.py` | Detecting a new game from a decreasing elapsed clock |
| `delta.py` | A frame-change metric with numpy |
| `latency_bench_cell.py` | The Kaggle cell that measures the real actor and coach latency |

### Measured on Kaggle (Qwen3.8-Flash-Next on SGLang)

The actor reply is capped at `ACT_MAX_TOKENS=56`. The benchmark sends a fresh noise screenshot on every call, so the prefix cache does not help.

| Scenario | n | p50 | p95 | max | failed |
|---|---|---|---|---|---|
| Actor alone | 50 | 0.20 s | 0.20 s | 0.21 s | 0 |
| Actor while the thinking coach runs | 50 | 0.22 s | 0.22 s | 1.12 s | 0 |

- The notebook assumes `ACT_SECONDS=0.25`; the measured 0.20 s agrees with it.
- A background coach barely moves the median, but it adds rare spikes (about 5x) when a coach call starts.
- A thinking coach call took about 7.5 s on average (2 calls in the sample, so the tail is only a rough estimate).
- The model server was ready only about 44 minutes after notebook start in the test run, long after the 13 minute `SERVE_AT_S`. A competition rerun therefore begins on the scripted `no-model` fallback until the model is up.
- The README table above shows 0.374 / 0.388 for the original notebook. A resubmission with added timing code scored 0.365. The added code does not change behavior, so this is most likely run-to-run noise, but only one measurement exists for each version.

### Lessons

- Report p50, p95 and max, and count failed calls instead of dropping them (survivorship bias).
- Do one warm-up call before measuring.
- Initialize per-game state before `_new_game()` runs, and reset it at the end of that method.
- A bare `except Exception` hides typos such as `NameError`; log what it catches.
- One score from a stochastic agent says little without an estimate of its run-to-run spread.

## Credits

The coach–actor notebook builds on public work by:
- **nihilisticneuralnet**: GGA: QwenFN agent
- **dfranzen**: the Qwen3.8-Flash-Next serving stack from ARC-AGI-3, built on Tufa Labs' Duck harness
- **Tong Hui Kang**: GGA Public Solver
- **lightningv08**: background coach
- **kozykappa**: lb-0-327 v2 stack
- **ozertuu**: gga-sglang-cache-builder
