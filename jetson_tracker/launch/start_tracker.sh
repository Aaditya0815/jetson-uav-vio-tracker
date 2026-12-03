#!/bin/bash
# =============================================================================
# start_tracker.sh  â€”  Run on: JETSON NANO (<JETSON_IP>)
# =============================================================================
# Purpose:
#   Starts the full perception + tracking + MAVLink follow pipeline.
#   Reads all configuration from config/settings.yaml â€” no flags needed.
#
# Modes:
#   ./launch/start_tracker.sh              # Full pipeline (camera + AI + MAVLink)
#   ./launch/start_tracker.sh --headless   # No GUI window (SSH/remote use)
#   ./launch/start_tracker.sh --no-follow  # No MAVLink commands (tracking only)
#
# Usage:
#   chmod +x launch/start_tracker.sh     (first time only)
#   ./launch/start_tracker.sh
# =============================================================================

# --- Resolve project root (works regardless of where script is called from) --
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
# -----------------------------------------------------------------------------

echo ""
echo "=============================================="
echo "  Jetson Tracker â€” Perception Pipeline"
echo "  Project : $PROJECT_ROOT"
echo "  Config  : $PROJECT_ROOT/config/settings.yaml"
echo "=============================================="
echo ""

# Check we're on the right machine / in the right directory
if [ ! -f "$PROJECT_ROOT/main.py" ]; then
    echo "[ERROR] main.py not found in $PROJECT_ROOT"
    echo "        Make sure this script lives inside the jetson_tracker/ project."
    exit 1
fi

# Show the MAVLink target so the user knows what they're connecting to
CONN=$(grep "connection_string" "$PROJECT_ROOT/config/settings.yaml" | awk '{print $2}' | tr -d '"')
echo "[INFO] MAVLink connection : $CONN"
echo "[INFO] Make sure SITL is running on Ubuntu BEFORE continuing."
echo ""

cd "$PROJECT_ROOT"
python3 main.py "$@"
