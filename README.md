# PixelDuel: Dual-GPU Tic-Tac-Toe

PixelDuel is a CUDA C++ game in which two GPU-based competitors play Tic-Tac-Toe against one another. GPU 0 controls **X** and GPU 1 controls **O** by default. On each turn, the active GPU evaluates all currently empty board cells in parallel, assigns a score to each legal move, and returns its highest-scoring move to the host program.

> **Important:** A genuine two-GPU run requires two CUDA-capable NVIDIA GPUs visible to the process. The optional single-GPU demo mode is only for testing the game flow; it does not satisfy the two-physical-GPU requirement.

## Features

- Two separate GPU competitors, configurable by device index.
- CUDA kernel evaluates candidate moves in parallel.
- Immediate-win and opponent-threat blocking priorities.
- Center and corner preference for strategic tie-breaking.
- Host program manages turns, validates moves, and displays the board.
- Command-line options select the GPU assigned to each player.

## How the GPU competitors decide

For each turn, the host copies the 3x3 board to the GPU assigned to the active player. One CUDA thread evaluates one board cell. Occupied cells receive an invalid score. Empty cells are scored using this priority:

1. Take an immediate winning move.
2. Block an opponent's immediate winning move.
3. Prefer the center.
4. Prefer corners, then edges.
5. Reward moves that create a two-in-a-row opportunity.

The host copies the nine scores back, selects the highest-scoring legal cell, updates the board, and hands the next turn to the other GPU. The game ends when a player makes a line of three or the board is full.

## Requirements

- Two CUDA-capable NVIDIA GPUs for the assignment's actual dual-GPU mode.
- NVIDIA driver and CUDA Toolkit with `nvcc`.
- A C++17-compatible host compiler.
- GNU Make (or compile manually with `nvcc`).

Check the environment:

```bash
nvidia-smi
nvcc --version
```

## Build

From the repository root:

```bash
make
```

Or:

```bash
nvcc -O2 -std=c++17 src/main.cu -o dual_gpu_game
```

## Run on two GPUs

```bash
./dual_gpu_game
```

By default, GPU 0 controls X and GPU 1 controls O. Choose different device indices with:

```bash
./dual_gpu_game --x-gpu 0 --o-gpu 1
```

If the machine has only one GPU, you can test the program flow using:

```bash
./dual_gpu_game --allow-single-gpu-demo
```

This explicitly labels the run as demo mode and must not be represented as a two-GPU execution.

## Command-line options

| Option | Purpose |
|---|---|
| `--x-gpu N` | CUDA device index assigned to X |
| `--o-gpu N` | CUDA device index assigned to O |
| `--allow-single-gpu-demo` | Allows both competitors to share GPU 0 for testing only |
| `--help` | Prints usage |

## Game visualization

The board is printed in the terminal after every move. `X` and `O` represent the two competitors; `.` represents an empty cell. Each move message identifies which GPU selected the move.

Example board layout:

```text
X | O | .
--+---+--
. | X | .
--+---+--
O | . | X
```

The example above illustrates the display format only; it is not a claimed execution result.

## Project structure

```text
PixelDuel/
├── src/
│   └── main.cu
├── Makefile
├── .gitignore
└── README.md
```

## Testing and evidence

Run the program on a machine with two visible NVIDIA GPUs and capture:
- `nvidia-smi` showing both GPUs.
- Terminal output showing which GPU controls X and O.
- The turn-by-turn board and final winner/draw message.

Save genuine output as a log, for example:

```bash
./dual_gpu_game --x-gpu 0 --o-gpu 1 | tee game_execution.log
```

Do not use single-GPU demo output as proof of a two-GPU run.

## Design limitation

This is a compact strategy demonstration, not a full minimax solver. The GPU kernel scores each legal move using tactical heuristics. The host coordinates turn order and selects the maximum score. The two GPUs are assigned different competitors, but turns are coordinated sequentially by the host rather than running simultaneous independent games.

## License and attribution

Add or retain the license required by any source code or assets reused in this project. Document any borrowed code and dependencies clearly.
