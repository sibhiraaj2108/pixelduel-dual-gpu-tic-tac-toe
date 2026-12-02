#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    std::cerr << "CUDA error: " << cudaGetErrorString(err) \
              << " at " << __FILE__ << ":" << __LINE__ << '\n'; \
    std::exit(EXIT_FAILURE); \
  } \
} while (0)

constexpr int kCells = 9;
constexpr int kWinLines[8][3] = {
    {0, 1, 2}, {3, 4, 5}, {6, 7, 8},
    {0, 3, 6}, {1, 4, 7}, {2, 5, 8},
    {0, 4, 8}, {2, 4, 6}
};

__device__ bool makesLine(const int* board, int player) {
  const int lines[8][3] = {
      {0,1,2},{3,4,5},{6,7,8},{0,3,6},
      {1,4,7},{2,5,8},{0,4,8},{2,4,6}
  };
  for (int i = 0; i < 8; ++i) {
    if (board[lines[i][0]] == player &&
        board[lines[i][1]] == player &&
        board[lines[i][2]] == player) return true;
  }
  return false;
}

__global__ void scoreMoves(const int* board, int player, int* scores) {
  const int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= 9) return;
  if (board[cell] != 0) {
    scores[cell] = -100000;
    return;
  }

  int candidate[9];
  for (int i = 0; i < 9; ++i) candidate[i] = board[i];
  candidate[cell] = player;

  // Prefer an immediate win, then block the opponent's immediate win.
  if (makesLine(candidate, player)) {
    scores[cell] = 10000;
    return;
  }

  const int opponent = -player;
  int threatBoard[9];
  for (int i = 0; i < 9; ++i) threatBoard[i] = board[i];
  threatBoard[cell] = opponent;
  if (makesLine(threatBoard, opponent)) {
    scores[cell] = 9000;
    return;
  }

  int score = 0;
  if (cell == 4) score += 40;
  if (cell == 0 || cell == 2 || cell == 6 || cell == 8) score += 20;
  if (cell == 1 || cell == 3 || cell == 5 || cell == 7) score += 10;

  // Reward moves that create a two-in-a-row opportunity.
  for (int line = 0; line < 8; ++line) {
    int own = 0, empty = 0;
    const int lines[8][3] = {
      {0,1,2},{3,4,5},{6,7,8},{0,3,6},
      {1,4,7},{2,5,8},{0,4,8},{2,4,6}
    };
    for (int j = 0; j < 3; ++j) {
      const int value = candidate[lines[line][j]];
      if (value == player) ++own;
      if (value == 0) ++empty;
    }
    if (own == 2 && empty == 1) score += 30;
  }
  scores[cell] = score;
}

int chooseMove(int device, const std::array<int, kCells>& board, int player) {
  CUDA_CHECK(cudaSetDevice(device));
  int* dBoard = nullptr;
  int* dScores = nullptr;
  CUDA_CHECK(cudaMalloc(&dBoard, kCells * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&dScores, kCells * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(dBoard, board.data(), kCells * sizeof(int),
                        cudaMemcpyHostToDevice));

  scoreMoves<<<1, 32>>>(dBoard, player, dScores);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::array<int, kCells> scores{};
  CUDA_CHECK(cudaMemcpy(scores.data(), dScores, kCells * sizeof(int),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(dBoard));
  CUDA_CHECK(cudaFree(dScores));

  int bestCell = -1;
  int bestScore = std::numeric_limits<int>::min();
  for (int i = 0; i < kCells; ++i) {
    if (scores[i] > bestScore) {
      bestScore = scores[i];
      bestCell = i;
    }
  }
  return bestCell;
}

bool hasWinner(const std::array<int, kCells>& board, int player) {
  for (const auto& line : kWinLines) {
    if (board[line[0]] == player && board[line[1]] == player &&
        board[line[2]] == player) return true;
  }
  return false;
}

void printBoard(const std::array<int, kCells>& board) {
  std::cout << "\n";
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      const int v = board[r * 3 + c];
      std::cout << (v == 1 ? 'X' : (v == -1 ? 'O' : '.'));
      if (c != 2) std::cout << " | ";
    }
    std::cout << "\n";
    if (r != 2) std::cout << "--+---+--\n";
  }
  std::cout << "\n";
}

int main(int argc, char** argv) {
  int xDevice = 0, oDevice = 1;
  bool allowSingle = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--x-gpu" && i + 1 < argc) xDevice = std::stoi(argv[++i]);
    else if (arg == "--o-gpu" && i + 1 < argc) oDevice = std::stoi(argv[++i]);
    else if (arg == "--allow-single-gpu-demo") allowSingle = true;
    else if (arg == "--help") {
      std::cout << "Usage: ./dual_gpu_game [--x-gpu N] [--o-gpu N] "
                   "[--allow-single-gpu-demo]\n";
      return 0;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return 1;
    }
  }

  int deviceCount = 0;
  CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
  if (deviceCount < 1) {
    std::cerr << "No CUDA-capable GPU detected.\n";
    return 1;
  }
  if (deviceCount < 2 && !allowSingle) {
    std::cerr << "This assignment mode requires two CUDA GPUs. Detected "
              << deviceCount << ". For a demonstration only, rerun with "
                 "--allow-single-gpu-demo (both agents will share GPU 0).\n";
    return 2;
  }
  if (deviceCount < 2) {
    xDevice = 0;
    oDevice = 0;
    std::cout << "DEMO MODE: both competitors share GPU 0; this is not a "
                 "two-physical-GPU run.\n";
  }
  if (xDevice < 0 || oDevice < 0 || xDevice >= deviceCount ||
      oDevice >= deviceCount) {
    std::cerr << "GPU index is outside the detected device range.\n";
    return 1;
  }

  cudaDeviceProp xProp{}, oProp{};
  CUDA_CHECK(cudaGetDeviceProperties(&xProp, xDevice));
  CUDA_CHECK(cudaGetDeviceProperties(&oProp, oDevice));
  std::cout << "PixelDuel: Dual-GPU Tic-Tac-Toe\n"
            << "X competitor: GPU " << xDevice << " (" << xProp.name << ")\n"
            << "O competitor: GPU " << oDevice << " (" << oProp.name << ")\n";

  std::array<int, kCells> board{};
  int moveNumber = 0;
  while (moveNumber < kCells) {
    const int player = (moveNumber % 2 == 0) ? 1 : -1;
    const int device = (player == 1) ? xDevice : oDevice;
    const int cell = chooseMove(device, board, player);
    if (cell < 0 || board[cell] != 0) {
      std::cerr << "No valid move returned by GPU " << device << ".\n";
      return 1;
    }
    board[cell] = player;
    std::cout << "Move " << (moveNumber + 1) << ": "
              << (player == 1 ? "X" : "O") << " on GPU " << device
              << " selected cell " << cell << "\n";
    printBoard(board);
    ++moveNumber;
    if (hasWinner(board, player)) {
      std::cout << (player == 1 ? "X" : "O")
                << " wins! Competitor GPU: " << device << "\n";
      return 0;
    }
  }
  std::cout << "The game is a draw.\n";
  return 0;
}
