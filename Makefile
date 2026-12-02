NVCC ?= nvcc
TARGET := dual_gpu_game
SRC := src/main.cu
NVCCFLAGS ?= -O2 -std=c++17 -lineinfo

.PHONY: all clean run
all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) *.o
