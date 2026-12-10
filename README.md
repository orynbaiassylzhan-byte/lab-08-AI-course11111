# shoplearn

Persistent tabular Q-learning and policy evaluation for the inventory shop (`lab08_core`).

## Overview

This package provides tabular Q-learning training, checkpointing, policy evaluation, and multi-seed comparison for the inventory management environment defined in `lab08_core.py`, while keeping `lab08_core.py` unchanged.

## Setup (Python 3.12)

Clone the repository, create and activate a virtual environment, and install the dependencies:

```bash
git clone [https://github.com/orynbaiassylzhan-byte/lab-08-AI-course11111.git](https://github.com/orynbaiassylzhan-byte/lab-08-AI-course11111.git)
cd lab-08-AI-course11111
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

Usage
Train a Q-learning agent and save the learned policy to a checkpoint:

Bash
python -m shoplearn train --fee 100 --days 5000 --seed 0 --out ckpt.json
Resume training from an existing checkpoint:

Bash
python -m shoplearn train --fee 100 --days 5000 --seed 0 --resume ckpt.json --out ckpt.json
Evaluate a saved checkpoint:

Bash
python -m shoplearn evaluate ckpt.json
Compare learning performance across multiple random seeds:

Bash
python -m shoplearn compare --fee 100 --days 5000 --n-seeds 5
Running Tests
Run the test suite with pytest:

Bash
pytest -q

Осы мәтінді `README.md` ішіне толық қойып сақтасаң, сосын PyCharm терминалында мына командалармен GitHub-қа жібере аласың:

```powershell
git add README.md
git commit -m "Update README.md"
git push
