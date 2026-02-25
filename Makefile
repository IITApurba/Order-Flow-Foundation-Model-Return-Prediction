.PHONY: install synth pretrain finetune baseline distill export evaluate cpp clean

CFG ?= configs/default.yaml
PY ?= python3

install:
	$(PY) -m pip install -e .

synth pretrain finetune baseline distill export evaluate:
	$(PY) -m orderflow.cli $@ --config $(CFG)

cpp:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
	cmake --build build -j

clean:
	rm -rf build
