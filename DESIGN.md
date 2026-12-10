# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed? | Why |
|---|---|---|
| Q-table | Saved | Contains the knowledge accumulated by training. Illegal entries are represented by zero on disk and restored to negative infinity using the mask. |
| Visit counts | Saved | The step-size schedule depends on previous visits to each state-action pair. |
| Fee, seed, alpha, half-life, epsilon | Saved | Recreates the same configuration and detects incompatible resume options. |
| Total days | Saved | Needed to report progress and validate the episode position. |
| Shop stock, episode day and demand RNG state | Saved | Restores the exact next environment transition. |
| Exploration RNG state | Saved | Continues the sequence of random choices rather than restarting it. |
| Version and checksum | Saved | Identifies the format and detects accidental changes. |
| Legal mask, policy, score, optimum, regret, Q hash | Recomputed | Derived directly from the settings and saved table. |

Replaying would repeat every previous environment step, taking time proportional to all earlier training. Changes to random-number consumption or algorithm behavior could also change the replay. Restoring the state instead makes the work proportional to the newly requested training days, plus reading and writing the fixed-size table. An episode is reset immediately after its final update, so the same boundary behavior is preserved across sessions.

## 2. Tools and storage

- **Checkpoint:** JSON instead of pickle, because JSON is inspectable and does not execute Python objects when loaded. Non-finite illegal values are reconstructed from the mask, and infinite half-life is encoded as a string. A checksum detects accidental corruption; atomic replacement protects an existing output during writes.
- **CLI:** argparse instead of Click, because the standard library handles subcommands and required arguments without another dependency.
- **Tests:** unittest instead of pytest, because it supports assertions, temporary files and regression tests without installing another library.
- **Dependency pinning:** requirements.txt instead of uv, because a standard virtual environment and one exact NumPy version are sufficient here.
- **CI:** GitHub Actions instead of manually running tests, because every push is tested in a clean Python 3.12 environment.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing checkpoint | Nonzero exit and a short error | test_failures |
| Truncated checkpoint | Rejects invalid JSON | test_failures |
| Unsupported version | Rejects checkpoint | test_failures |
| Invalid arguments | Rejects before writing output | test_failures |
| Resume setting mismatch | Rejects without writing output | test_failures |
| Resume mid-episode or at boundary | Restores state and continues | test_resume_boundaries, test_cli_resume |

Concurrent writers to the same checkpoint are not coordinated. Supporting this would require locking or a conflict-detection mechanism. Atomic replacement prevents a partially written file but does not prevent one writer from overwriting another writer's result.

## 4. AI-use declaration

ChatGPT (GPT-6.2) was used to recover the three learning functions from my Lab 07 notebook and generate the Python package, checkpoint logic, command-line interface, regression tests, dependency pin, CI workflow, README and these design notes. The supplied lab08_core.py was not modified. The generated code must be reviewed and understood before submission; the tests provide checks rather than a substitute for that review.
