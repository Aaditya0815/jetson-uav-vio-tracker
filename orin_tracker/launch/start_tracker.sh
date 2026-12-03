#!/bin/bash
# =============================================================================
# start_tracker.sh  —  Run on: JETSON ORIN NANO SUPER
# =============================================================================
# Purpose:
#   Starts the full perception + tracking + MAVLink follow pipeline.
#   Reads all configuration from config/settings.yaml — no flags needed.
#
# Pre-flight:
#   Set Orin to max performance before running:
#     sudo nvpmodel -m 0        # 25W MAXN (Super) mode
#     sudo jetson_clocks        # lock CPU/GPU/EMC clocks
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
echo "  Orin Tracker — Perception Pipeline"
echo "  Project : $PROJECT_ROOT"
echo "  Config  : $PROJECT_ROOT/config/settings.yaml"
echo "=============================================="
echo ""

# Check we're on the right machine / in the right directory
if [ ! -f "$PROJECT_ROOT/main.py" ]; then
    echo "[ERROR] main.py not found in $PROJECT_ROOT"
    echo "        Make sure this script lives inside the orin_tracker/ project."
    exit 1
fi

# Verify and ENFORCE max performance mode.
# nvpmodel and jetson_clocks require sudo. The script applies them automatically
# if the mode is wrong. To suppress the sudo password prompt permanently, do a
# one-time setup on the Orin:
#   echo "nano ALL=(ALL) NOPASSWD: /usr/sbin/nvpmodel, /usr/bin/jetson_clocks" | sudo tee /etc/sudoers.d/orin_tracker
POWER_MODE=$(nvpmodel -q 2>/dev/null | grep "NV Power Mode" | awk -F': ' '{print $2}')
if [ -n "$POWER_MODE" ] && [ "$POWER_MODE" != "MAXN" ]; then
    echo "[WARNING] NV Power Mode is '$POWER_MODE', not MAXN."
    echo "          Applying MAXN mode now (requires sudo)..."
    if sudo nvpmodel -m 0; then
        echo "[INFO] Waiting 3s for frequencies to ramp to 25W..."
        sleep 3   # nvpmodel needs time to ramp before jetson_clocks can lock them
        sudo jetson_clocks
        echo "[INFO] ✅ MAXN mode set (25W). CPU/GPU/EMC clocks locked to max."
    else
        echo "[WARNING] Could not apply MAXN mode. Run manually: sudo nvpmodel -m 0 && sudo jetson_clocks"
    fi
    echo ""
else
    echo "[INFO] ✅ Power mode: MAXN (25W). Clocks at max."
    echo ""
fi

# Show the MAVLink target so the user knows what they're connecting to
CONN=$(grep "connection_string" "$PROJECT_ROOT/config/settings.yaml" | awk '{print $2}' | tr -d '"')
echo "[INFO] MAVLink connection : $CONN"
echo "[INFO] Make sure Mission Planner is running on Windows BEFORE continuing."
echo ""

cd "$PROJECT_ROOT"
python3 main.py "$@"
