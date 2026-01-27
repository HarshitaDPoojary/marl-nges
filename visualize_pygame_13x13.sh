#!/bin/bash
# Pygame-based visualization for trained Adversarial Pursuit agents - 13x13 Map
# Usage: ./visualize_pygame_13x13.sh <checkpoint_name> [episodes] [fps] [format]
#
# Examples:
#   ./visualize_pygame_13x13.sh nges_standard_seed42_best
#   ./visualize_pygame_13x13.sh nges_standard_seed42_best 5
#   ./visualize_pygame_13x13.sh nges_standard_seed42_best 5 15 mp4

CHECKPOINT_NAME="${1:-nges_standard_seed42_best}"
EPISODES="${2:-3}"
FPS="${3:-10}"
FORMAT="${4:-gif}"

CHECKPOINT_PATH="results_adversarial_13x13/checkpoints/${CHECKPOINT_NAME}.pt"

if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "ERROR: Checkpoint not found: $CHECKPOINT_PATH"
    echo ""
    echo "Available checkpoints:"
    ls -1 results_adversarial_13x13/checkpoints/*.pt 2>/dev/null || echo "  No checkpoints found"
    exit 1
fi

echo "============================================================"
echo "  Pygame Visualization (13x13 Map): $CHECKPOINT_NAME"
echo "  Episodes: $EPISODES"
echo "  FPS: $FPS"
echo "  Format: $FORMAT"
echo "============================================================"
echo ""

python3 visualize_pygame_13x13.py \
    --checkpoint "$CHECKPOINT_PATH" \
    --episodes "$EPISODES" \
    --fps "$FPS" \
    --format "$FORMAT" \
    --output visualizations_13x13 \
    --device cpu \
    --seed 99999
