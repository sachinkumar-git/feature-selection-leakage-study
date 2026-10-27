"""Repository locations shared by every module."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

CONFIGS_DIR = PROJECT_ROOT / "configs"
MANIFEST_FILE = CONFIGS_DIR / "outer_fold_manifest.csv"
CONSENSUS_CONFIG_FILE = CONFIGS_DIR / "consensus_experiment_config.json"

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "leukemia_big.csv"
PROCESSED_FILE = PROJECT_ROOT / "data" / "processed" / "leukemia.csv"

RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
CORE_DIR = RESULTS_DIR / "core"
CONSENSUS_DIR = RESULTS_DIR / "consensus"
COMBINED_DIR = RESULTS_DIR / "combined"
FIGURES_DIR = PROJECT_ROOT / "figures"
