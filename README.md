# shoplearn

Persistent tabular Q-learning and policy evaluation for the inventory shop (`lab08_core`).

## Setup (Python 3.12)

```bash
git clone [https://github.com/](https://github.com/)<YOUR_USERNAME>/<YOUR_REPOSITORY>.git
cd <YOUR_REPOSITORY>
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

```bash
python -m shoplearn train --fee 100 --days 5000 --seed 0 --out ckpt.json
python -m shoplearn train --fee 100 --days 5000 --seed 0 --resume ckpt.json --out ckpt.json
python -m shoplearn evaluate ckpt.json
python -m shoplearn compare --fee 100 --days 5000 --n-seeds 5
```

## Running Tests

```bash
pytest -q
```
