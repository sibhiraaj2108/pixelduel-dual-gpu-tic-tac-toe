# Presentation outline (3–4 minutes)

1. **Project goal (30 sec):** Introduce PixelDuel, a Tic-Tac-Toe game where two CUDA GPUs compete as X and O.
2. **Architecture (45 sec):** Explain that GPU 0 and GPU 1 are assigned to different players. The CPU coordinates turns and displays the board.
3. **Move-selection kernel (60 sec):** Show `scoreMoves` in `src/main.cu`. Explain that one CUDA thread evaluates one board cell and scores winning moves, blocks, center, corners, and two-in-a-row opportunities.
4. **Turn flow (45 sec):** Show the board copied to the active GPU, the kernel launch, scores copied back, best legal move applied, and the turn passed to the other GPU.
5. **Demonstration (45 sec):** Run on a two-GPU system and show `nvidia-smi`, both device names, move-by-move output, and final result.
6. **Limitations (20 sec):** State that the strategy is heuristic rather than minimax and the host coordinates turns sequentially.

Record your own screen and narration, then upload the video to a public platform if the course requires a public URL.
