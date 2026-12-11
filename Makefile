CXX ?= g++
CXXFLAGS ?= -O3 -Wall -Wextra -march=native -fopenmp -shared -fPIC -std=c++17
PYTHON ?= python3
TARGET ?= DNp02

.PHONY: all build test verify semantic blind benchmark lean conformance reproduce fetch decompile clean

all: build test verify semantic lean conformance

build: cpp/flybrain_ode.so cpp/shiu_sim.so

cpp/flybrain_ode.so: cpp/flybrain_ode.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

cpp/shiu_sim.so: cpp/shiu_sim.cpp
	$(CXX) -O3 -Wall -Wextra -shared -fPIC -std=c++17 $< -o $@

fetch:
	$(PYTHON) scripts/fetch_flywire.py

verify:
	$(PYTHON) fly_brain.py --verify

test: build
	$(PYTHON) -m unittest discover -s tests -v

semantic:
	$(PYTHON) decoded_fly_brain.py
	$(PYTHON) decompilers/semantic/lever5_multitrial_arena.py

blind: build
	$(PYTHON) decompilers/blind/run_blind_decompiler.py

benchmark: build
	$(PYTHON) scripts/benchmark.py

lean:
	$(PYTHON) lean/verify_lean.py

conformance: build
	$(PYTHON) lean/check_conformance.py

reproduce:
	$(PYTHON) scripts/reproduce_all.py

decompile:
	$(PYTHON) fly_brain.py --decompile $(TARGET)

clean:
	rm -f cpp/flybrain_ode.so cpp/shiu_sim.so
