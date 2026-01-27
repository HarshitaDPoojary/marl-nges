#!/bin/bash
# Visualization Script for Adversarial Pursuit (Linux/Server)
# Usage: ./visualize.sh [checkpoint_name] [num_episodes]

if [ -z "$1" ]; then
    echo "Usage: ./visualize.sh [checkpoint_name] [num_episodes]"
    echo ""
    echo "Examples:"
    echo "  ./visualize.sh nges_standard_seed42_best 3"
    echo "  ./visualize.sh nges_standard_seed42_final 5"
    echo ""
    echo "Available checkpoints:"
    ls -1 results/checkpoints/*.pt 2>/dev/null || echo "  No checkpoints found in results/checkpoints/"
    exit 1
fi

CHECKPOINT="results/checkpoints/$1.pt"
EPISODES="${2:-3}"  # Default to 3 episodes if not specified

echo ""
echo "============================================================"
echo "  Visualizing: $1"
echo "  Episodes: $EPISODES"
echo "============================================================"
echo ""

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "ERROR: Checkpoint not found: $CHECKPOINT"
    echo ""
    echo "Available checkpoints:"
    ls -1 results/checkpoints/*.pt 2>/dev/null
    exit 1
fi

# Run visualization (use python3 or python depending on your system)
python3 visualize_simple.py \
    --checkpoint "$CHECKPOINT" \
    --episodes "$EPISODES" \
    --output visualizations \
    --seed 99999 \
    --device cpu

echo ""
echo "============================================================"
echo "  Done! Check the visualizations folder."
echo "============================================================"
