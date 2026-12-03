#!/bin/bash
# =============================================================================
# verify_link.sh  â€”  Run on: JETSON ORIN NANO SUPER
# =============================================================================
# Purpose:
#   Tests that the MAVLink heartbeat is flowing from Mission Planner â†’ Orin.
#   Run this BEFORE start_tracker.sh to confirm the network link is live.
#   If this fails, do NOT run the tracker â€” fix the link first.
#
# Usage:
#   chmod +x launch/verify_link.sh     (first time only)
#   ./launch/verify_link.sh
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

CONN=$(grep "connection_string" "$PROJECT_ROOT/config/settings.yaml" | awk '{print $2}' | tr -d '"')
TIMEOUT=15

echo ""
echo "=============================================="
echo "  MAVLink Link Verification"
echo "  Listening on : $CONN"
echo "  Timeout      : ${TIMEOUT}s"
echo "=============================================="
echo ""
echo "[INFO] Make sure Mission Planner is already running on Windows first!"
echo ""

python3 - <<EOF
from pymavlink import mavutil
import sys

conn = "$CONN"
timeout = $TIMEOUT

print(f"[INFO] Opening MAVLink connection: {conn}")
try:
    m = mavutil.mavlink_connection(conn)
    print(f"[INFO] Waiting for heartbeat (timeout={timeout}s)...")
    hb = m.wait_heartbeat(timeout=timeout)
    if hb:
        print()
        print("  âœ…  SUCCESS â€” MAVLink link is LIVE")
        print(f"      System ID  : {m.target_system}")
        print(f"      Component  : {m.target_component}")
        print()
        sys.exit(0)
    else:
        print()
        print("  âŒ  TIMEOUT â€” No heartbeat received")
        print()
        print("  Checklist:")
        print("  1. Is Mission Planner running on Windows?")
        print("  2. Is the FC connected and showing 'ArduPilot Ready'?")
        print("  3. Is Mission Planner MAVLink listener on port 14552?")
        print("  4. Can Orin ping Windows PC?  (ping <GCS_IP>)")
        sys.exit(1)
except Exception as e:
    print(f"[ERROR] {e}")
    sys.exit(1)
EOF
