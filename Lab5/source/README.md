# Lab 05 — Adversarial Search and Games (completed)

## Contents
- Tic-Tac-Toe: reference notebooks for game definitions, AND-OR, Minimax/Alpha-Beta, heuristic Alpha-Beta, Pure Monte Carlo, UCB1/MCTS and interactive play.
- Connect 4, Mean Connect 4 and Dots and Boxes: completed exercise cells and runnable experiments.
- `game_search_lab.py`: shared implementations used by the three assignment notebooks.

## Run
1. Extract the ZIP while preserving the `lab05 - game` directory.
2. Install dependencies: `python -m pip install numpy matplotlib notebook`.
3. Start Jupyter from the extracted `lab05 - game` directory: `jupyter notebook`.
4. Run the required notebooks from top to bottom. Keep `game_search_lab.py` beside the three assignment notebooks.

## Modeling notes
- Connect 4 uses `0`, `+1`, `-1`, gravity-based drops, four-in-a-row terminal checks and depth-limited alpha-beta. Full-width search on 6x7 is not tractable.
- Mean Connect 4 allows dropping a disc or lifting an opponent disc from the bottom row and dropping it into a destination column. Mean moves can create cycles; the random baseline detects repeated states and caps a game at 100 plies.
- Dots and Boxes represents edges as `(orientation, row, col)` and box ownership as `(row, col): player`. A player retains the turn after completing one or more boxes.
- Monte Carlo results are stochastic. Set `random.seed(...)` for repeatability.
- Runtime values depend on hardware and software versions.

## Before submission
Fill in your name and initials in the first cell of `assignment_connect4.ipynb`. Review the code and rerun the experiments on your own machine; add your own interpretation. Included outputs are example runs, not a substitute for your own verification.
