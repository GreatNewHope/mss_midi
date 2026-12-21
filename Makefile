# Prefers uv locally and uses Colab's existing pip/Python environment when the
# COLAB_RELEASE_TAG marker is present. Override values as needed, e.g.:
# make run-duet INPUT=/path/to/song.flac DEVICE=mps

UV ?= uv
IN_COLAB := $(if $(COLAB_RELEASE_TAG),1,0)

ifeq ($(IN_COLAB),1)
DEFAULT_PYTHON := python
DEFAULT_PACKAGE_MANAGER := pip
CORE_REQUIREMENTS := requirements-colab.txt
else
DEFAULT_PYTHON := python3
DEFAULT_PACKAGE_MANAGER := auto
CORE_REQUIREMENTS := requirements.txt
endif

PYTHON ?= $(DEFAULT_PYTHON)
PACKAGE_MANAGER ?= $(DEFAULT_PACKAGE_MANAGER)
THIRD_PARTY ?= third_party
UNMIXX_REPO ?= $(THIRD_PARTY)/unmixx
MSS_REPO ?= $(THIRD_PARTY)/Music-Source-Separation-Training
MSS_REPO_URL := https://github.com/ZFTurbo/Music-Source-Separation-Training.git
GAME_REPO ?= $(THIRD_PARTY)/GAME
GAME_MODEL_DIR ?= $(THIRD_PARTY)/GAME-model-large
UNMIXX_REQUIREMENTS_MODE ?= runtime
MSS_REQUIREMENTS_MODE ?= runtime

INPUT ?= songs/FallingSlowly/01 - Falling Slowly.flac
OUTPUT_DIR ?= run_song
DEVICE ?= auto
STEMS ?=
UNMIXX_CHUNK_SECONDS ?= 4
UNMIXX_OVERLAP_SECONDS ?= 1
UNMIXX_SILENCE_THRESHOLD_DB ?= -80
UNMIXX_IDENTITY_MODEL ?= byol
UNMIXX_IDENTITY_MIN_PEAK_DB ?= -45
UNMIXX_IDENTITY_MIN_MARGIN ?= 0.05
UNMIXX_IDENTITY_GLOBAL_REFINE ?= 1
UNMIXX_IDENTITY_GLOBAL_MIN_MARGIN ?= 0.02
UNMIXX_IDENTITY_GLOBAL_SWITCH_PENALTY ?= 0.10
UNMIXX_ALIGNMENT_REVIEW_DIR ?=
CHOIR_INPUT ?=
CHOIR_OUTPUT_DIR ?= choir_parts
CHOIR_DEVICE ?= $(DEVICE)
CHOIR_SEGMENT_SECONDS ?= 5.046
CHOIR_OVERLAP_SECONDS ?= 0.5
MIDI_INPUT ?=
MIDI_OUTPUT_DIR ?= midi
MIDI_LANGUAGE ?=
MIDI_BATCH_SIZE ?= 4
MIDI_TEMPO ?= 120
MIDI_GLOB ?=
GUITAR_INPUT ?=
GUITAR_MIDI ?= guitar_midi/guitar.mid
GUITAR_MODEL ?= medium
GUITAR_INSTRUMENTS ?= acoustic_guitar,clean_electric_guitar,distorted_electric_guitar
MUSCRIPTOR ?= $(UV) tool run $(if $(wildcard .env),--env-file .env) --index "$(UV_INDEX_URL)" --python 3.12 muscriptor@0.4.0
GUITAR_TUNING ?= EADGBE
GUITAR_MAX_FRET ?= 24
GUITAR_TAP_INPUT ?= $(if $(GUITAR_INPUT),$(GUITAR_INPUT),$(GUITAR_MIDI))
GUITAR_SILENT ?= 0
GUITAR_TIMER_START ?= 0
GUITAR_SYNC_AUDIO ?=
GUITAR_SYNC_WINDOW ?= 1.5
GUITAR_PLAYBACK_FLAGS = $(if $(filter 1 true yes,$(GUITAR_SILENT)),--silent --timer-start "$(GUITAR_TIMER_START)",--playback "$(GUITAR_TAP_INPUT)")
GUITAR_POSITIONS ?=
GUITAR_BARLINES ?=
GUITAR_METER ?= 4/4
GUITAR_TAB ?=
GUITAR_TAB_PYTHON ?= $(UV) run --no-project --python 3.12 --index "$(UV_INDEX_URL)" --with-requirements requirements-piano-tap.txt python
GUITAR_TAB_FLAGS = --tuning "$(GUITAR_TUNING)" --max-fret "$(GUITAR_MAX_FRET)" --meter "$(GUITAR_METER)" $(if $(GUITAR_POSITIONS),--positions "$(GUITAR_POSITIONS)") $(if $(GUITAR_BARLINES),--barlines "$(GUITAR_BARLINES)") $(if $(GUITAR_SYNC_AUDIO),--sync-audio "$(GUITAR_SYNC_AUDIO)" --sync-window "$(GUITAR_SYNC_WINDOW)") $(if $(GUITAR_TAB),--output "$(GUITAR_TAB)")
PIANO_INPUT ?=
PIANO_OUTPUT_DIR ?= run_piano_score
PIANO_DEVICE ?= auto
PIANO_CACHE ?= $(THIRD_PARTY)/piano-score
PIANO_ENV ?= $(PIANO_CACHE)/.venv
PIANO_KEY ?= auto
PIANO_TIME ?= common
PIANO_TEMPO ?=
PIANO_GRID ?= 8
PIANO_BAR_ANCHORS ?=
PIANO_MIDI ?= $(PIANO_OUTPUT_DIR)/piano.score.mid
PIANO_TAP_INPUT ?= $(if $(PIANO_INPUT),$(PIANO_INPUT),$(PIANO_MIDI))
PIANO_TAP_START ?= 0
PIANO_TAP_BAR ?= 1
PIANO_NOTATION_FLAGS = --key "$(PIANO_KEY)" --time-signature "$(PIANO_TIME)" --grid "$(PIANO_GRID)" $(if $(PIANO_TEMPO),--tempo "$(PIANO_TEMPO)") $(if $(PIANO_BAR_ANCHORS),--bar-anchors "$(PIANO_BAR_ANCHORS)")

UV_INDEX_STRATEGY=first-index
UV_INDEX_URL=https://pypi.org/simple
UV_EXTRA_INDEX_URL=

UV_AVAILABLE := $(shell command -v $(UV) >/dev/null 2>&1 && printf uv || printf pip)
ifeq ($(PACKAGE_MANAGER),auto)
RESOLVED_PACKAGE_MANAGER := $(UV_AVAILABLE)
else
RESOLVED_PACKAGE_MANAGER := $(PACKAGE_MANAGER)
endif

ifeq ($(RESOLVED_PACKAGE_MANAGER),uv)
PREPARE_ENVIRONMENT = $(UV) sync --upgrade --inexact
PIP_INSTALL = $(UV) pip install
RUN_PYTHON = $(UV) run python
else ifeq ($(RESOLVED_PACKAGE_MANAGER),pip)
PREPARE_ENVIRONMENT = $(PYTHON) -m pip install --upgrade pip
PIP_INSTALL = $(PYTHON) -m pip install
RUN_PYTHON = $(PYTHON)
else
$(error PACKAGE_MANAGER must be auto, uv, or pip)
endif

INSTALL_REQUIREMENTS = $(PIP_INSTALL) --upgrade -r

ifeq ($(RESOLVED_PACKAGE_MANAGER),uv)
PIANO_PYTHON ?= 3.12
CREATE_PIANO_ENV = $(UV) venv --python "$(PIANO_PYTHON)" "$(PIANO_ENV)"
INSTALL_PIANO_REQUIREMENTS = $(UV) pip install --python "$(PIANO_ENV)/bin/python"
else
PIANO_PYTHON ?= $(PYTHON)
CREATE_PIANO_ENV = "$(PIANO_PYTHON)" -m venv "$(PIANO_ENV)"
INSTALL_PIANO_REQUIREMENTS = "$(PIANO_ENV)/bin/python" -m pip install
endif

ifeq ($(UNMIXX_REQUIREMENTS_MODE),runtime)
# UNMIXX's upstream requirements.txt is a frozen author workstation export.
# Runtime mode installs only the curated inference dependencies we need.
INSTALL_UNMIXX_REQUIREMENTS = $(INSTALL_REQUIREMENTS) requirements-unmixx-runtime.txt
else ifeq ($(UNMIXX_REQUIREMENTS_MODE),full)
INSTALL_UNMIXX_REQUIREMENTS = $(INSTALL_REQUIREMENTS) "$(UNMIXX_REPO)/requirements.txt"
else
$(error UNMIXX_REQUIREMENTS_MODE must be runtime or full)
endif

ifeq ($(MSS_REQUIREMENTS_MODE),runtime)
# Music-Source-Separation-Training's requirements also include training tools,
# GUI packages, and optional CUDA kernels. Runtime mode installs only the
# curated Mega53 / bs_roformer inference dependencies we actually need.
INSTALL_MSS_REQUIREMENTS = $(INSTALL_REQUIREMENTS) requirements-mss-runtime.txt
else ifeq ($(MSS_REQUIREMENTS_MODE),full)
INSTALL_MSS_REQUIREMENTS = $(INSTALL_REQUIREMENTS) "$(MSS_REPO)/requirements.txt"
else
$(error MSS_REQUIREMENTS_MODE must be runtime or full)
endif

GAME_LANGUAGE_FLAG = $(if $(MIDI_LANGUAGE),--language "$(MIDI_LANGUAGE)")
GAME_GLOB_FLAG = $(if $(MIDI_GLOB),--glob "$(MIDI_GLOB)")

ifeq ($(IN_COLAB),1)
# Colab supplies CUDA-enabled torch. Install the matching TorchAudio wheel from
# PyTorch's CUDA index rather than allowing PyPI to select a different CUDA build.
# TorchAudio 2.11 uses PyTorch's stable ABI and supports PyTorch 2.11 and newer.
# It is the newest TorchAudio release currently published for CUDA 13.0.
COLAB_TORCHAUDIO_VERSION ?= 2.11.0
COLAB_TORCH_CUDA := $(shell $(PYTHON) -c 'import torch; print(torch.version.cuda.replace(".", ""))')
INSTALL_COLAB_TORCHAUDIO = $(PYTHON) -m pip install --upgrade --force-reinstall --no-deps "torchaudio==$(COLAB_TORCHAUDIO_VERSION)" --index-url "https://download.pytorch.org/whl/cu$(COLAB_TORCH_CUDA)"
else
INSTALL_COLAB_TORCHAUDIO =
endif

.PHONY: help prepare prepare-stems prepare-game-midi prepare-choir-parts prepare-polyphonic-choir-midi repositories patch-unmixx-requirements dependencies game-dependencies choir-parts-dependencies polyphonic-choir-midi-dependencies download-game-model run-duet duet run-full full run-stems stems run-choir-parts choir-parts run-midi midi run-singing-midi singing-midi run-polyphonic-choir-midi polyphonic-choir-midi
.PHONY: prepare-piano-score run-piano-score engrave-piano-score tap-piano-anchors
.PHONY: run-guitar-midi guitar-to-midi run-guitar-tab tap-guitar-positions tap-guitar-barlines engrave-guitar-tab

help:
	@echo "make prepare    Update separation repositories and install only separation runtime requirements ($(RESOLVED_PACKAGE_MANAGER))."
	@echo "make prepare-game-midi  Additionally install GAME and download its current MIDI model."
	@echo "make prepare-choir-parts  Additionally install the DPTNet choir-part runtime."
	@echo "make run-duet   Prepare the environment and run the duet pipeline."
	@echo "make run-full   Prepare the environment and run the full lead/choir/duet pipeline."
	@echo 'make run-stems INPUT=... STEMS="vocals piano guitar"  Extract selected song stems into OUTPUT_DIR.'
	@echo "make run-choir-parts CHOIR_INPUT=...  Split an existing 01_choir_backing.wav into vocal-ensemble parts."
	@echo "make run-midi MIDI_INPUT=...  Create MIDI from isolated lead or choir-part stems with GAME Large."
	@echo "make run-polyphonic-choir-midi MIDI_INPUT=...  Create one polyphonic MIDI from an unseparated choir mix."
	@echo "make run-guitar-midi GUITAR_INPUT=...  Transcribe an isolated guitar stem to MIDI with MuScriptor."
	@echo "make run-guitar-tab GUITAR_MIDI=... GUITAR_TUNING=EADGBE  Tap guitar positions during playback and engrave tab."
	@echo "make tap-guitar-positions GUITAR_MIDI=...  Save hand-position taps for later engraving."
	@echo "make tap-guitar-barlines GUITAR_MIDI=... GUITAR_METER=12/8  Tap the first beat of each bar."
	@echo "make engrave-guitar-tab GUITAR_MIDI=...  Engrave tab using saved position and barline taps."
	@echo "make run-piano-score PIANO_INPUT=...  Transcribe a piano stem into MusicXML for MuseScore."
	@echo "make engrave-piano-score PIANO_MIDI=...  Regenerate MusicXML from an existing PM2S score MIDI."
	@echo "make tap-piano-anchors PIANO_TAP_INPUT=...  Play a WAV or MIDI and collect bar anchors."

prepare: repositories patch-unmixx-requirements dependencies

ifeq ($(RESOLVED_PACKAGE_MANAGER),uv)
STEMS_UV_ENV = "$${VIRTUAL_ENV:-$${UV_PROJECT_ENVIRONMENT:-.venv}}"
prepare-stems: PREPARE_ENVIRONMENT = test -x $(STEMS_UV_ENV)/bin/python || $(UV) venv $(STEMS_UV_ENV)
prepare-stems: PIP_INSTALL = $(UV) pip install --python $(STEMS_UV_ENV)/bin/python
run-stems stems: RUN_PYTHON = $(STEMS_UV_ENV)/bin/python
endif

prepare-stems:
	@if ! test -f "$(MSS_REPO)/inference.py"; then \
		mkdir -p "$(THIRD_PARTY)" && git clone "$(MSS_REPO_URL)" "$(MSS_REPO)"; \
	fi
	$(PREPARE_ENVIRONMENT)
	$(PIP_INSTALL) -r requirements-mss-runtime.txt -r "$(CORE_REQUIREMENTS)"
	$(INSTALL_COLAB_TORCHAUDIO)

prepare-game-midi: prepare game-dependencies download-game-model

prepare-choir-parts: prepare choir-parts-dependencies

prepare-polyphonic-choir-midi: prepare polyphonic-choir-midi-dependencies

repositories:
	@mkdir -p "$(THIRD_PARTY)"
	@if test -d "$(UNMIXX_REPO)/.git"; then \
		git -C "$(UNMIXX_REPO)" checkout -- requirements.txt look2hear/models/unmixx_model.py look2hear/utils/__init__.py && git -C "$(UNMIXX_REPO)" pull --ff-only; \
	else \
		git clone https://github.com/jihoojung0106/unmixx.git "$(UNMIXX_REPO)"; \
	fi
	@if test -d "$(MSS_REPO)/.git"; then \
		git -C "$(MSS_REPO)" pull --ff-only; \
	else \
		git clone "$(MSS_REPO_URL)" "$(MSS_REPO)"; \
	fi
	@if test -d "$(GAME_REPO)/.git"; then \
		git -C "$(GAME_REPO)" pull --ff-only; \
	else \
		git clone https://github.com/openvpi/GAME.git "$(GAME_REPO)"; \
	fi

patch-unmixx-requirements: repositories patch_unmixx_requirements.py
	$(RUN_PYTHON) patch_unmixx_requirements.py "$(UNMIXX_REPO)"

dependencies: patch-unmixx-requirements $(CORE_REQUIREMENTS) requirements-unmixx-runtime.txt requirements-mss-runtime.txt pyproject.toml
	$(PREPARE_ENVIRONMENT)
	$(INSTALL_UNMIXX_REQUIREMENTS)
	$(INSTALL_MSS_REQUIREMENTS)
	$(INSTALL_REQUIREMENTS) $(CORE_REQUIREMENTS)
	$(INSTALL_COLAB_TORCHAUDIO)

game-dependencies: repositories
	$(INSTALL_REQUIREMENTS) "$(GAME_REPO)/requirements.txt"

choir-parts-dependencies: requirements-choir-parts.txt
	$(INSTALL_REQUIREMENTS) requirements-choir-parts.txt

polyphonic-choir-midi-dependencies: requirements-polyphonic-choir-midi.txt
	$(INSTALL_REQUIREMENTS) requirements-polyphonic-choir-midi.txt

download-game-model: repositories download_game_model.py
	$(RUN_PYTHON) download_game_model.py --output-dir "$(GAME_MODEL_DIR)" --upgrade

run-duet duet: prepare
	$(RUN_PYTHON) pipeline.py "$(INPUT)" \
		--mode duet \
		--unmixx-repo "$(UNMIXX_REPO)" \
		--device "$(DEVICE)" \
		--unmixx-chunk-seconds "$(UNMIXX_CHUNK_SECONDS)" \
		--unmixx-overlap-seconds "$(UNMIXX_OVERLAP_SECONDS)" \
		--unmixx-silence-threshold-db "$(UNMIXX_SILENCE_THRESHOLD_DB)" \
		--unmixx-identity-model "$(UNMIXX_IDENTITY_MODEL)" \
		--unmixx-identity-min-peak-db "$(UNMIXX_IDENTITY_MIN_PEAK_DB)" \
		--unmixx-identity-min-margin "$(UNMIXX_IDENTITY_MIN_MARGIN)" \
		$(if $(filter 0 false no,$(UNMIXX_IDENTITY_GLOBAL_REFINE)),--no-unmixx-identity-global-refine,) \
		--unmixx-identity-global-min-margin "$(UNMIXX_IDENTITY_GLOBAL_MIN_MARGIN)" \
		--unmixx-identity-global-switch-penalty "$(UNMIXX_IDENTITY_GLOBAL_SWITCH_PENALTY)" \
		$(if $(UNMIXX_ALIGNMENT_REVIEW_DIR),--unmixx-alignment-review-dir "$(UNMIXX_ALIGNMENT_REVIEW_DIR)") \
		--output-dir "$(OUTPUT_DIR)"

run-full full: prepare
	$(RUN_PYTHON) pipeline.py "$(INPUT)" \
		--mode full \
		--mss-repo "$(MSS_REPO)" \
		--unmixx-repo "$(UNMIXX_REPO)" \
		--device "$(DEVICE)" \
		--unmixx-chunk-seconds "$(UNMIXX_CHUNK_SECONDS)" \
		--unmixx-overlap-seconds "$(UNMIXX_OVERLAP_SECONDS)" \
		--unmixx-silence-threshold-db "$(UNMIXX_SILENCE_THRESHOLD_DB)" \
		--unmixx-identity-model "$(UNMIXX_IDENTITY_MODEL)" \
		--unmixx-identity-min-peak-db "$(UNMIXX_IDENTITY_MIN_PEAK_DB)" \
		--unmixx-identity-min-margin "$(UNMIXX_IDENTITY_MIN_MARGIN)" \
		$(if $(filter 0 false no,$(UNMIXX_IDENTITY_GLOBAL_REFINE)),--no-unmixx-identity-global-refine,) \
		--unmixx-identity-global-min-margin "$(UNMIXX_IDENTITY_GLOBAL_MIN_MARGIN)" \
		--unmixx-identity-global-switch-penalty "$(UNMIXX_IDENTITY_GLOBAL_SWITCH_PENALTY)" \
		$(if $(UNMIXX_ALIGNMENT_REVIEW_DIR),--unmixx-alignment-review-dir "$(UNMIXX_ALIGNMENT_REVIEW_DIR)") \
		--output-dir "$(OUTPUT_DIR)"

run-stems stems: prepare-stems
	$(RUN_PYTHON) separate_stems.py "$(INPUT)" \
		--stems "$(STEMS)" \
		--mss-repo "$(MSS_REPO)" \
		--cache-dir "$(THIRD_PARTY)/bs-roformer-sw-model" \
		--device "$(DEVICE)" \
		--output-dir "$(OUTPUT_DIR)"

run-choir-parts choir-parts: prepare-choir-parts
	@test -n "$(CHOIR_INPUT)" || (echo "Set CHOIR_INPUT to an existing 01_choir_backing.wav file." >&2; exit 2)
	$(RUN_PYTHON) choir_parts_separation.py "$(CHOIR_INPUT)" \
		--output-dir "$(CHOIR_OUTPUT_DIR)" \
		--device "$(CHOIR_DEVICE)" \
		--segment-seconds "$(CHOIR_SEGMENT_SECONDS)" \
		--overlap-seconds "$(CHOIR_OVERLAP_SECONDS)"

run-midi midi: run-singing-midi

run-singing-midi singing-midi: prepare-game-midi
	@test -n "$(MIDI_INPUT)" || (echo "Set MIDI_INPUT to an isolated singing file or directory of stems." >&2; exit 2)
	$(RUN_PYTHON) game_to_midi.py "$(MIDI_INPUT)" --output-dir "$(MIDI_OUTPUT_DIR)" --game-repo "$(GAME_REPO)" --model-dir "$(GAME_MODEL_DIR)" --batch-size "$(MIDI_BATCH_SIZE)" --tempo "$(MIDI_TEMPO)" $(GAME_LANGUAGE_FLAG) $(GAME_GLOB_FLAG)

run-polyphonic-choir-midi polyphonic-choir-midi: prepare-polyphonic-choir-midi
	@test -n "$(MIDI_INPUT)" || (echo "Set MIDI_INPUT to a non-separated choir mix or directory." >&2; exit 2)
	$(RUN_PYTHON) audio_to_midi.py "$(MIDI_INPUT)" \
		--output-dir "$(MIDI_OUTPUT_DIR)"

run-guitar-midi guitar-to-midi:
	@test -f "$(GUITAR_INPUT)" || (echo "Set GUITAR_INPUT to an existing guitar stem audio file." >&2; exit 2)
	@mkdir -p "$$(dirname -- "$(GUITAR_MIDI)")"
	$(MUSCRIPTOR) transcribe --format midi --output "$(GUITAR_MIDI)" \
		--model "$(GUITAR_MODEL)" --device "$(DEVICE)" \
		--instruments "$(GUITAR_INSTRUMENTS)" -- "$(GUITAR_INPUT)"

run-guitar-tab: GUITAR_TAB_ACTION = run
tap-guitar-positions: GUITAR_TAB_ACTION = tap
tap-guitar-barlines: GUITAR_TAB_ACTION = tap-bars
engrave-guitar-tab: GUITAR_TAB_ACTION = engrave

run-guitar-tab tap-guitar-positions tap-guitar-barlines engrave-guitar-tab:
	@test -f "$(GUITAR_MIDI)" || (echo "Set GUITAR_MIDI to an existing guitar MIDI file." >&2; exit 2)
	$(GUITAR_TAB_PYTHON) guitar_tab.py $(GUITAR_TAB_ACTION) "$(GUITAR_MIDI)" \
		$(GUITAR_PLAYBACK_FLAGS) $(GUITAR_TAB_FLAGS)

prepare-piano-score:
	@test -x "$(PIANO_ENV)/bin/python" || $(CREATE_PIANO_ENV)
	$(INSTALL_PIANO_REQUIREMENTS) -r requirements-piano-score.txt

run-piano-score:
	@test -f "$(PIANO_INPUT)" || (echo "Set PIANO_INPUT to an existing piano stem audio file." >&2; exit 2)
	$(MAKE) prepare-piano-score
	"$(PIANO_ENV)/bin/python" piano_to_score.py "$(PIANO_INPUT)" \
		--output-dir "$(PIANO_OUTPUT_DIR)" \
		--cache-dir "$(PIANO_CACHE)" \
		--device "$(PIANO_DEVICE)" $(PIANO_NOTATION_FLAGS)

engrave-piano-score:
	@test -f "$(PIANO_MIDI)" || (echo "Set PIANO_MIDI to an existing PM2S score MIDI file." >&2; exit 2)
	$(MAKE) prepare-piano-score
	"$(PIANO_ENV)/bin/python" piano_notation.py "$(PIANO_MIDI)" $(PIANO_NOTATION_FLAGS)

tap-piano-anchors:
	@test -f "$(PIANO_TAP_INPUT)" || (echo "Set PIANO_TAP_INPUT to an existing audio or MIDI file." >&2; exit 2)
	@test -x "$(PIANO_ENV)/bin/python" || $(CREATE_PIANO_ENV) >&2
	@$(INSTALL_PIANO_REQUIREMENTS) -r requirements-piano-tap.txt >&2
	@"$(PIANO_ENV)/bin/python" tap_piano_anchors.py "$(PIANO_TAP_INPUT)" \
		--start "$(PIANO_TAP_START)" --bar "$(PIANO_TAP_BAR)"

clean:
	rm -rf *.egg-info
