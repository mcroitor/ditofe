CXX = g++
CXXFLAGS = -std=c++17 -O3 -Wall -Wextra -fPIC -I./src/neural -I./src/utils
LDFLAGS = -static -static-libgcc -static-libstdc++ -Wl,-Bstatic -ljpeg -lpng -lz -ljsoncpp -lm

# Detect if running in MSYS2
ifdef MSYSTEM
    ifeq ($(MSYSTEM),MINGW64)
        CXXFLAGS += -march=native
    endif
endif

# Output directory
OBJDIR = obj
$(shell mkdir -p $(OBJDIR))
BINDIR = bin
$(shell mkdir -p $(BINDIR))
SRCDIR = src

# Source files
ARGS_SRC         = $(SRCDIR)/utils/arguments.cpp
IMAGE_SRC        = $(SRCDIR)/utils/image.cpp
NEURAL_CELL_SRC  = $(SRCDIR)/neural/neural_cell.cpp
NEURAL_LAYER_SRC = $(SRCDIR)/neural/neural_layer.cpp
NEURAL_NET_SRC   = $(SRCDIR)/neural/neural_network.cpp
UTILS_SRC        = $(SRCDIR)/utils/utils.cpp
NEURAL_UTILS_SRC = $(SRCDIR)/utils/neural_utils.cpp

# Object files
ARGS_OBJ         = $(OBJDIR)/arguments.o
IMAGE_OBJ        = $(OBJDIR)/image.o
NEURAL_CELL_OBJ  = $(OBJDIR)/neural_cell.o
NEURAL_LAYER_OBJ = $(OBJDIR)/neural_layer.o
NEURAL_NET_OBJ   = $(OBJDIR)/neural_network.o
NEURAL_OBJS      = $(NEURAL_CELL_OBJ) $(NEURAL_LAYER_OBJ) $(NEURAL_NET_OBJ)
UTILS_OBJ        = $(OBJDIR)/utils.o
NEURAL_UTILS_OBJ = $(OBJDIR)/neural_utils.o

# Targets
TARGETS = prepare.exe train.exe test.exe ditofe.exe

.PHONY: all clean help

all: $(TARGETS)

train.exe: $(SRCDIR)/train.cpp $(IMAGE_OBJ) $(NEURAL_OBJS) $(ARGS_OBJ) $(UTILS_OBJ) $(NEURAL_UTILS_OBJ)
	$(CXX) $(CXXFLAGS) -o $(BINDIR)/$@ $(SRCDIR)/train.cpp $(IMAGE_OBJ) $(NEURAL_OBJS) $(ARGS_OBJ) $(UTILS_OBJ) $(NEURAL_UTILS_OBJ) $(LDFLAGS)

prepare.exe: $(SRCDIR)/prepare.cpp $(IMAGE_OBJ) $(ARGS_OBJ) $(UTILS_OBJ)
	$(CXX) $(CXXFLAGS) -o $(BINDIR)/$@ $(SRCDIR)/prepare.cpp $(IMAGE_OBJ) $(ARGS_OBJ) $(UTILS_OBJ) $(LDFLAGS)

test.exe: $(SRCDIR)/test.cpp $(IMAGE_OBJ) $(NEURAL_OBJS) $(ARGS_OBJ) $(UTILS_OBJ) $(NEURAL_UTILS_OBJ)
	$(CXX) $(CXXFLAGS) -o $(BINDIR)/$@ $(SRCDIR)/test.cpp $(IMAGE_OBJ) $(NEURAL_OBJS) $(ARGS_OBJ) $(UTILS_OBJ) $(NEURAL_UTILS_OBJ) $(LDFLAGS)

ditofe.exe: $(SRCDIR)/ditofe.cpp $(IMAGE_OBJ) $(NEURAL_OBJS) $(ARGS_OBJ) $(UTILS_OBJ) $(NEURAL_UTILS_OBJ)
	$(CXX) $(CXXFLAGS) -o $(BINDIR)/$@ $(SRCDIR)/ditofe.cpp $(IMAGE_OBJ) $(NEURAL_OBJS) $(ARGS_OBJ) $(UTILS_OBJ) $(NEURAL_UTILS_OBJ) $(LDFLAGS)

$(IMAGE_OBJ): $(IMAGE_SRC) $(SRCDIR)/utils/image.hpp
	$(CXX) $(CXXFLAGS) -c $(IMAGE_SRC) -o $@

$(NEURAL_CELL_OBJ): $(NEURAL_CELL_SRC) $(SRCDIR)/neural/neural_cell.hpp $(SRCDIR)/neural/neural_json_utils.hpp
	$(CXX) $(CXXFLAGS) -c $(NEURAL_CELL_SRC) -o $@

$(NEURAL_LAYER_OBJ): $(NEURAL_LAYER_SRC) $(SRCDIR)/neural/neural_layer.hpp $(SRCDIR)/neural/neural_json_utils.hpp
	$(CXX) $(CXXFLAGS) -c $(NEURAL_LAYER_SRC) -o $@

$(NEURAL_NET_OBJ): $(NEURAL_NET_SRC) $(SRCDIR)/neural/neural_network.hpp $(SRCDIR)/neural/neural_json_utils.hpp
	$(CXX) $(CXXFLAGS) -c $(NEURAL_NET_SRC) -o $@

$(ARGS_OBJ): $(ARGS_SRC) $(SRCDIR)/utils/arguments.hpp
	$(CXX) $(CXXFLAGS) -c $(ARGS_SRC) -o $@

$(UTILS_OBJ): $(UTILS_SRC) $(SRCDIR)/utils/utils.hpp
	$(CXX) $(CXXFLAGS) -c $(UTILS_SRC) -o $@

$(NEURAL_UTILS_OBJ): $(NEURAL_UTILS_SRC) $(SRCDIR)/utils/neural_utils.hpp
	$(CXX) $(CXXFLAGS) -c $(NEURAL_UTILS_SRC) -o $@

clean:
	rm -f *.exe $(OBJDIR)/*.o
	rmdir $(OBJDIR) 2>/dev/null || true
	rmdir $(BINDIR) 2>/dev/null || true

help:
	@echo "Usage: make [all|clean]"
	@echo "  Builds C++ image processor and neural network CLIs"
	@echo "  Output: $(BINDIR)/prepare.exe, $(BINDIR)/train.exe, $(BINDIR)/test.exe, $(BINDIR)/ditofe.exe"
	@echo "  Requires: libjpeg-turbo, libpng, jsoncpp, zlib"
