# Server Quick Start Guide

Quick reference for running visualization on your Linux server.

## Two Visualization Options

### Option 1: Pygame Rendering (Recommended - Shows Actual Gameplay)
Generates GIF/MP4 showing agents moving on the grid

### Option 2: Plot-based Analysis
Generates PNG plots of statistics

## Setup (One-time)

```bash
# Fix Windows line endings for both scripts
sed -i 's/\r$//' visualize_pygame.sh
sed -i 's/\r$//' visualize.sh

# Make scripts executable
chmod +x visualize_pygame.sh
chmod +x visualize.sh

# Verify checkpoint exists
ls -la results/checkpoints/nges_standard_seed42_best.pt
```

**Alternative if sed doesn't work:**
```bash
# Just run with bash directly (no chmod needed)
bash visualize_pygame.sh nges_standard_seed42_best 10
bash visualize.sh nges_standard_seed42_best 10
```

## Run Pygame Visualization (Animated GIF/MP4)

```bash
# Basic usage (3 episodes, GIF format)
./visualize_pygame.sh nges_standard_seed42_best

# Specify number of episodes
./visualize_pygame.sh nges_standard_seed42_best 5

# High FPS for smoother animation
./visualize_pygame.sh nges_standard_seed42_best 3 20

# MP4 format (smaller file size)
./visualize_pygame.sh nges_standard_seed42_best 3 15 mp4

# Or run Python directly
python3 visualize_pygame.py \
    --checkpoint results/checkpoints/nges_standard_seed42_best.pt \
    --episodes 3 \
    --fps 10 \
    --format gif \
    --device cpu
```

## Run Plot Visualization (Statistical Analysis)

```bash
# Basic usage (3 episodes)
./visualize.sh nges_standard_seed42_best

# Specify number of episodes
./visualize.sh nges_standard_seed42_best 5

# Or run Python directly
python3 visualize_simple.py \
    --checkpoint results/checkpoints/nges_standard_seed42_best.pt \
    --episodes 3 \
    --device cpu
```

## View Results

**Option 1: Transfer to local machine**
```bash
# On your local machine (replace 'server-address' with your actual server)

# Transfer GIF/MP4 files (pygame visualization)
scp server-address:~/marl/visualizations/*.gif ./local_viz/
scp server-address:~/marl/visualizations/*.mp4 ./local_viz/

# Transfer PNG files (plot visualization)
scp server-address:~/marl/visualizations/*.png ./local_viz/
```

**Option 2: View on server (if you have X11/display)**
```bash
# Install viewers if needed
sudo apt-get install eog mpv  # Eye of GNOME for images, mpv for videos

# View GIF files
eog visualizations/*.gif

# View MP4 files
mpv visualizations/*.mp4

# View PNG plots
eog visualizations/*.png
```

## Output Files

### Pygame Rendering Output
The script creates GIF/MP4 files in `visualizations/` folder:
- `nges_standard_seed42_best_ep1_seed99999.gif`
- `nges_standard_seed42_best_ep2_seed100000.gif`
- etc.

Each GIF/MP4 shows:
- Agents moving on 18×18 grid
- Predators (red) chasing prey (blue)
- Attack animations
- Actual trained behavior

### Plot Visualization Output
The script creates PNG files in `visualizations/` folder:
- `nges_standard_seed42_best_ep1_seed12345.png`
- `nges_standard_seed42_best_ep2_seed12346.png`
- etc.

Each PNG contains 2 plots:
- **Top**: Agent counts over time (red=predators, blue=prey)
- **Bottom**: Cumulative rewards (how well each team performs)

## Available Checkpoints

List all checkpoints:
```bash
ls -1 results/checkpoints/*.pt
```

Your trained checkpoints:
- `nges_standard_seed42_best.pt` - Best prey reward (-417.8)
- `nges_standard_seed42_final.pt` - Final checkpoint
- `nges_standard_seed42_checkpoint.pt` - Intermediate
- `pretrained_predators_seed42.pt` - Phase 1 predators

## Troubleshooting

**"cannot execute: required file not found" error:**
```bash
# This means Windows line endings (CRLF) need to be converted to Unix (LF)
sed -i 's/\r$//' visualize.sh
chmod +x visualize.sh

# Or just run with bash directly:
bash visualize.sh nges_standard_seed42_best 10
```

**Script not found:**
```bash
# Make sure you're in the correct directory
cd ~/path/to/marl
pwd
ls -la visualize.sh
```

**Python module missing:**
```bash
# Install dependencies
pip3 install torch numpy matplotlib pillow imageio magent2
```

**Checkpoint not found:**
```bash
# Check exact filename
ls results/checkpoints/

# Use filename without .pt extension
./visualize.sh nges_standard_seed42_best  # ✓ Correct
./visualize.sh nges_standard_seed42_best.pt  # ✗ Wrong
```

## Compare Multiple Checkpoints

```bash
# Visualize all checkpoints
./visualize.sh nges_standard_seed42_best 3
./visualize.sh nges_standard_seed42_final 3

# Transfer all visualizations to local machine
scp server:~/marl/visualizations/*.png ./local_viz/
```

## Expected Output

```
============================================================
  Visualizing: nges_standard_seed42_best
  Episodes: 3
============================================================

✓ Loaded 12 agents from checkpoint

Episode 1/3:
  Starting episode: 4 predators vs 8 prey
    Step 100: Pred=4, Prey=7
    Step 200: Pred=4, Prey=6
    Step 300: Pred=4, Prey=5
    Step 400: Pred=4, Prey=4
  Episode complete: 500 steps | Predator: 8.2 | Prey: -4.0
✓ Saved static plot: visualizations/nges_standard_seed42_best_ep1_seed99999.png

[Episodes 2 and 3...]

============================================================
  ✓ Visualization Complete!
  3 plot(s) saved to: visualizations
============================================================
```

## Next Steps

1. Generate visualizations on server
2. Transfer PNG files to your local machine
3. Open with any image viewer
4. Compare NGES vs Independent baseline to see performance difference

## Full Documentation

See [VISUALIZATION_README.md](VISUALIZATION_README.md) for complete documentation.
