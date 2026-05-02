#!/usr/bin/env bash
# ============================================================
# run_slam.sh — Launch MSF-SLAM on TUM or Bonn RGB-D datasets
#
# Usage:
#   ./run_slam.sh <tum|bonn> <dataset_path>
#
# Examples:
#   ./run_slam.sh tum  dataset/rgbd_dataset_freiburg3_walking_xyz
#   ./run_slam.sh bonn dataset/rgbd_bonn_person_tracking2
#
# The script auto-detects the TUM camera config (fr1/fr2/fr3)
# and regenerates associations.txt if it is missing.
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Argument validation ────────────────────────────────────────────────────────
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <tum|bonn> <dataset_path>"
    echo "  tum  - TUM RGB-D (fr1 / fr2 / fr3 sequences)"
    echo "  bonn - Bonn RGB-D (person_tracking, etc.)"
    exit 1
fi

TYPE="${1,,}"          # lowercase
DATASET_DIR="${2%/}"   # strip trailing slash

if [[ ! -d "$DATASET_DIR" ]]; then
    echo "[ERROR] Dataset directory not found: $DATASET_DIR"
    exit 1
fi

VOCAB="$SCRIPT_DIR/Vocabulary/ORBvoc.txt"
BINARY="$SCRIPT_DIR/Examples/RGB-D/rgbd_tum"

if [[ ! -f "$VOCAB" ]]; then
    echo "[ERROR] Vocabulary not found: $VOCAB"
    exit 1
fi
if [[ ! -x "$BINARY" ]]; then
    echo "[ERROR] Executable not found (did you build the project?): $BINARY"
    exit 1
fi

# ── associations.txt ──────────────────────────────────────────────────────────
ASSOC="$DATASET_DIR/associations.txt"
ASSOCIATE_PY="$SCRIPT_DIR/tools/associate_tum.py"

if [[ ! -f "$ASSOC" ]]; then
    echo "[INFO] Generating associations.txt ..."
    if [[ ! -f "$ASSOCIATE_PY" ]]; then
        echo "[ERROR] Association script not found: $ASSOCIATE_PY"
        exit 1
    fi
    python3 "$ASSOCIATE_PY" "$DATASET_DIR"
    if [[ ! -f "$ASSOC" ]]; then
        echo "[ERROR] Failed to create associations.txt"
        exit 1
    fi
    echo "[INFO] Created: $ASSOC"
else
    # Regenerate if only comment/header lines exist (empty from old broken run)
    DATA_LINES=$(grep -v '^#' "$ASSOC" | grep -c '[^ ]' || true)
    if [[ "$DATA_LINES" -eq 0 ]]; then
        echo "[WARN] associations.txt has no data lines, regenerating ..."
        python3 "$ASSOCIATE_PY" "$DATASET_DIR"
    fi
fi

# ── Config selection ──────────────────────────────────────────────────────────
if [[ "$TYPE" == "tum" ]]; then
    # Detect seq number from path: fr1 → TUM1, fr2 → TUM2, fr3 → TUM3
    if   [[ "$DATASET_DIR" =~ freiburg1|_fr1_ || "$(basename "$DATASET_DIR")" =~ ^rgbd_dataset_freiburg1 ]]; then
        CONFIG="$SCRIPT_DIR/Examples/RGB-D/TUM1.yaml"
    elif [[ "$DATASET_DIR" =~ freiburg2|_fr2_ || "$(basename "$DATASET_DIR")" =~ ^rgbd_dataset_freiburg2 ]]; then
        CONFIG="$SCRIPT_DIR/Examples/RGB-D/TUM2.yaml"
    elif [[ "$DATASET_DIR" =~ freiburg3|_fr3_ || "$(basename "$DATASET_DIR")" =~ ^rgbd_dataset_freiburg3 ]]; then
        CONFIG="$SCRIPT_DIR/Examples/RGB-D/TUM3.yaml"
    else
        echo "[WARN] Cannot detect TUM sequence (freiburg1/2/3) from path."
        echo "       Defaulting to TUM3.yaml. Override with TUM1.yaml / TUM2.yaml if needed."
        CONFIG="$SCRIPT_DIR/Examples/RGB-D/TUM3.yaml"
    fi

elif [[ "$TYPE" == "bonn" ]]; then
    CONFIG="$SCRIPT_DIR/Examples/RGB-D/Bonn.yaml"

else
    echo "[ERROR] Unknown dataset type '$TYPE'. Use 'tum' or 'bonn'."
    exit 1
fi

if [[ ! -f "$CONFIG" ]]; then
    echo "[ERROR] Config file not found: $CONFIG"
    exit 1
fi

# ── Launch ────────────────────────────────────────────────────────────────────
echo "=============================================="
echo "  MSF-SLAM RGB-D"
echo "  Type    : $TYPE"
echo "  Dataset : $DATASET_DIR"
echo "  Config  : $(basename "$CONFIG")"
echo "  Assoc   : $ASSOC  ($(grep -v '^#' "$ASSOC" | grep -c '[^ ]') pairs)"
echo "=============================================="
echo ""

"$BINARY" "$VOCAB" "$CONFIG" "$DATASET_DIR" "$ASSOC"
