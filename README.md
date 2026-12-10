# ShopLearn — Lab 08

A command-line inventory learner that uses tabular Q-learning and can resume from a checkpoint. The supplied shop simulator is unchanged.

## Setup

Use Python 3.12. From a fresh clone, open a terminal in the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1` instead.

## Run

```bash
python -m shoplearn train --fee 200 --days 1000 --seed 7 --out shop.checkpoint.json
python -m shoplearn train --fee 200 --days 2000 --seed 7 --resume shop.checkpoint.json --out shop.checkpoint.json
python -m shoplearn evaluate shop.checkpoint.json
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Training days are additional days when resuming. Fee and seed must match the checkpoint. Optional `--alpha`, `--half-life` and `--epsilon` default to 0.5, 50 and 0.2 for a new run; on resume, omitted options use the saved settings. A half-life of `inf` keeps the step size constant. The discount is 0.95. Evaluation reports the policy, its exact score, optimum, regret and Q-table SHA-256. Compare reports the three Lab 07 routes. Invalid arguments and checkpoints produce errors on stderr and a nonzero exit status.

## Tests

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs the tests on every push. See DESIGN.md for checkpoint design and AI disclosure.
