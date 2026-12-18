"""Template for env.py (which is gitignored — see .gitignore: **/env.py).

Copy this to env.py and adjust, OR just export the OMDR_* environment variables
in your shell. These define the two machine-specific roots so no absolute paths
are hardcoded in the repo:

    cp env.example.py env.py
    # or:
    export OMDR_WORKSPACE=/abs/path/to/failure_is_feedback   # repo root
    export OMDR_MOUNT=/abs/path/to/omdr_mountspace           # data mount
    export OMDR_MODELS=/abs/path/to/models                   # model checkpoints

The same OMDR_* vars are also expanded inside YAML configs (read_yaml runs
os.path.expandvars), e.g. config/dataset/benchmark_config.yaml uses
``${OMDR_MOUNT}/datasets/...``.
"""
import os

# Repo / workspace root (where this file lives). Defaults to this file's dir so
# a fresh clone works without setting anything.
WORK_DIRECTORY = os.environ.get(
    "OMDR_WORKSPACE", os.path.dirname(os.path.abspath(__file__))
)

# Config subdirectory under WORK_DIRECTORY.
CONFIG_DIR = "config"

# Data mount root — algorithm_artifacts / algorithm_results live here.
# Defaults to data/fif_mount in this folder (the fif_mount archive from Zenodo, unzipped next to
# data/DB15K_fif and data/FB15K-237_fif so its relative embedding links resolve). Set OMDR_MOUNT to override.
MNT_DIRECTORY = os.environ.get("OMDR_MOUNT", os.path.join(WORK_DIRECTORY, "data", "fif_mount"))

# OpenAI key for the chatgpt5* clients (imported by src/model/mllm/mllms/chatgpt5*/client.py).
CHATGPT_API = os.environ.get("CHATGPT_API") or os.environ.get("OPENAI_API_KEY")
