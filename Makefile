export PYTHONPATH := $(CURDIR)/build:$(PYTHONPATH)
.PHONY: build data test train validate bench profile frontend check verify

build:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$$(command -v python)"
	cmake --build build -j 4

data:
	python -m digitlab.mnist

test: build
	python -m pytest -q

train: build
	python -m digitlab.train

validate: build
	python -m digitlab.validate

verify:
	python -m digitlab.verify

bench: build
	python -m digitlab.benchmark

profile: build
	ncu --section LaunchStats --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis --apply-rules no --page raw --csv --log-file build/profile.csv ./build/profile_step
	python -m digitlab.profile build/profile.csv

frontend:
	npm --prefix site run build

check: test frontend
	ruff check digitlab tests
	ruff format --check digitlab tests
	npm --prefix site run check
	npm --prefix site test
