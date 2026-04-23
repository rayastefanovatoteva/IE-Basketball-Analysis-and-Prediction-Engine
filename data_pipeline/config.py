"""
Configuration Module
Centralized settings for directory paths, model hyperparameters, and data mappings.
"""

import os

# ------------------- Directory Structure -------------------

# Set base directory relative to this file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data storage location
DATA_DIR = os.path.join(BASE_DIR, "data")

# Output directory for models and logs
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------- Dataset Paths -------------------

NBA_CSV = os.path.join(DATA_DIR, "NBA Season 2024_25 Dataset - Sheet1.csv")
IE_CSV = os.path.join(DATA_DIR, "IE Basketball Dataset - Sheet1.csv")

# ------------------- Feature Engineering Parameters -------------------

# Rolling window sizes for temporal features
SHORT_WINDOW = 5   # Recent form analysis
LONG_WINDOW = 10   # Season-long trend analysis

# Minimum historical data required before inclusion in training set
MIN_PRIOR_GAMES = 3

# ------------------- Model Hyper-parameters -------------------

RANDOM_STATE = 42
TEST_SIZE = 0.20
CALIB_FOLDS = 5

# Path for serialized model storage
# Delete this file to force a model re-train on next execution
MODEL_PATH = os.path.join(OUTPUT_DIR, "nba_models.pkl")