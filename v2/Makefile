LLAMA_INC ?= $(LLAMA_DIR)/include
LLAMA_LIB ?= $(LLAMA_DIR)/build/bin
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17

all: capture_activations

capture_activations: capture_activations.cpp
	@if [ -z "$(LLAMA_DIR)" ] && [ "$(LLAMA_INC)" = "/include" ]; then \
		echo "Set LLAMA_DIR=/path/to/llama.cpp (or LLAMA_INC and LLAMA_LIB)"; exit 1; \
	fi
	$(CXX) $(CXXFLAGS) -I"$(LLAMA_INC)" capture_activations.cpp \
		-L"$(LLAMA_LIB)" -Wl,-rpath,"$(LLAMA_LIB)" -lllama -lggml -lggml-base \
		-o capture_activations

clean:
	rm -f capture_activations

.PHONY: all clean
