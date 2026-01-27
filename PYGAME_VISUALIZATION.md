# Pygame Visualization for Adversarial Pursuit

This document explains how to use MAgent2's native pygame rendering to visualize your trained agents.

## What It Does

The pygame visualization script (`visualize_pygame.py`) creates **animated GIF or MP4 videos** showing:
- Agents moving on the 18×18 grid in real-time
- Predators (red squares) actively chasing prey (blue circles)
- Attack animations when predators tag prey
- Actual trained behavior from your checkpoint

This is different from `visualize_simple.py`, which only creates statistical plots.

## Quick Start (Linux Server)

```bash
# One-time setup: Fix line endings and make executable
sed -i 's/\r$//' visualize_pygame.sh
chmod +x visualize_pygame.sh

# Run visualization (creates GIFs)
./visualize_pygame.sh nges_standard_seed42_best 3

# Output: 3 GIF files in visualizations/ folder
```

## Usage Examples

### Basic Usage
```bash
# 3 episodes, 10 FPS, GIF format (default)
./visualize_pygame.sh nges_standard_seed42_best
```

### High-Quality Animation
```bash
# 5 episodes, 20 FPS for smoother playback
./visualize_pygame.sh nges_standard_seed42_best 5 20
```

### MP4 Format (Smaller File Size)
```bash
# 3 episodes, 15 FPS, MP4 format
./visualize_pygame.sh nges_standard_seed42_best 3 15 mp4
```

### Both GIF and MP4
```bash
# 3 episodes, 10 FPS, save both formats
./visualize_pygame.sh nges_standard_seed42_best 3 10 both
```

## Python Script Direct Usage

If you prefer to run the Python script directly with more control:

```bash
python3 visualize_pygame.py \
    --checkpoint results/checkpoints/nges_standard_seed42_best.pt \
    --episodes 5 \
    --fps 15 \
    --format mp4 \
    --max-steps 500 \
    --epsilon 0.0 \
    --seed 99999 \
    --output visualizations \
    --device cpu
```

### Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--checkpoint` | (required) | Path to trained checkpoint (.pt file) |
| `--episodes` | 3 | Number of episodes to render |
| `--fps` | 10 | Frames per second for output video |
| `--format` | gif | Output format: gif, mp4, or both |
| `--max-steps` | 500 | Maximum steps per episode |
| `--epsilon` | 0.0 | Exploration rate (0.0 = greedy/no exploration) |
| `--seed` | 99999 | Random seed for reproducibility |
| `--output` | ./visualizations | Output directory |
| `--device` | auto | Device (cuda/cpu) |

## Output Files

The script creates files in the `visualizations/` folder:

```
visualizations/
├── nges_standard_seed42_best_ep1_seed99999.gif
├── nges_standard_seed42_best_ep2_seed100000.gif
├── nges_standard_seed42_best_ep3_seed100001.gif
└── ...
```

Each file shows one complete episode of the trained agents in action.

## Viewing Results

### On Your Local Machine

Transfer GIF/MP4 files from server:
```bash
# From your local machine
scp your-server:~/marl/visualizations/*.gif ./local_viz/
scp your-server:~/marl/visualizations/*.mp4 ./local_viz/
```

Then open with any video/image viewer:
- Windows: Default Photos app, VLC, web browser
- macOS: Preview, QuickTime, VLC
- Linux: eog, mpv, vlc

### On Server (if you have X11)

```bash
# View GIF files
eog visualizations/*.gif

# View MP4 files
mpv visualizations/*.mp4
```

## What You'll See

The visualization shows:

1. **Grid Layout**: 18×18 grid representing the environment
2. **Predators**: Red squares (4 agents)
   - Larger size (2×2 cells)
   - Move 1 cell per step
   - View range: 5 cells
3. **Prey**: Blue circles (8 agents)
   - Smaller size (1×1 cells)
   - Move 1.5 cells per step (faster)
   - View range: 4 cells
4. **Actions**: Visual representation of movement and attacks
5. **Episode Progress**: Agents disappearing when eliminated

## Performance Tips

### File Size Considerations

**GIF files** are larger but universally supported:
- 500 frames @ 10 FPS ≈ 5-10 MB per episode
- Good for quick viewing and sharing

**MP4 files** are smaller and more efficient:
- 500 frames @ 10 FPS ≈ 1-2 MB per episode
- Better for long episodes or many visualizations
- Requires video player

### FPS Recommendations

- **10 FPS**: Standard, good balance (default)
- **15 FPS**: Smoother animation, slightly larger files
- **20+ FPS**: Very smooth, but files get large quickly

### Speed Up Rendering

If rendering is slow:
```bash
# Use MP4 format (faster encoding)
./visualize_pygame.sh nges_standard_seed42_best 3 10 mp4

# Reduce max steps
python3 visualize_pygame.py --max-steps 300 ...

# Use GPU if available (faster network inference)
python3 visualize_pygame.py --device cuda ...
```

## Comparison with Plot Visualization

| Feature | Pygame Rendering | Plot Visualization |
|---------|------------------|-------------------|
| Output | GIF/MP4 animation | PNG static plots |
| Shows | Actual gameplay | Statistics over time |
| File size | 1-10 MB per episode | ~100-200 KB per episode |
| Best for | Demonstrating behavior | Analyzing performance |
| Rendering time | Slower (captures frames) | Faster (just metrics) |

**Recommendation**: Use both!
- Pygame for presentations and visual demonstrations
- Plots for quantitative analysis and comparisons

## Troubleshooting

### Error: "cannot execute: required file not found"
```bash
# Fix Windows line endings
sed -i 's/\r$//' visualize_pygame.sh

# Or run with bash directly
bash visualize_pygame.sh nges_standard_seed42_best 3
```

### Error: Module not found (imageio)
```bash
# Install missing dependency
pip3 install imageio imageio-ffmpeg
```

### Error: Checkpoint not found
```bash
# List available checkpoints
ls results/checkpoints/*.pt

# Use correct checkpoint name (without .pt extension)
./visualize_pygame.sh nges_standard_seed42_best  # ✓ Correct
./visualize_pygame.sh nges_standard_seed42_best.pt  # ✗ Wrong
```

### No frames captured
If the output says "0 frames captured", check:
1. Environment renders correctly: `render_mode="rgb_array"` is set
2. Episodes actually run (check step count in console)
3. MAgent2 version supports rendering

### GIF/MP4 playback issues
- Try different FPS values (10-15 recommended)
- Use MP4 format for better compatibility
- Ensure you have a proper video player installed

## Advanced Usage

### Visualize Multiple Checkpoints
```bash
# Compare different training stages
./visualize_pygame.sh nges_standard_seed42_checkpoint 3
./visualize_pygame.sh nges_standard_seed42_best 3
./visualize_pygame.sh nges_standard_seed42_final 3
```

### Longer Episodes
```bash
# Run for 1000 steps instead of 500
python3 visualize_pygame.py \
    --checkpoint results/checkpoints/nges_standard_seed42_best.pt \
    --max-steps 1000 \
    --episodes 1 \
    --format mp4
```

### Add Exploration (Random Actions)
```bash
# 10% random actions to see exploration behavior
python3 visualize_pygame.py \
    --checkpoint results/checkpoints/nges_standard_seed42_best.pt \
    --epsilon 0.1 \
    --episodes 3
```

## Next Steps

1. **Generate visualizations** for your best checkpoint
2. **Compare** different training methods (NGES vs Independent)
3. **Share** GIFs to demonstrate learned behavior
4. **Analyze** prey evasion strategies visually

For full documentation, see [VISUALIZATION_README.md](VISUALIZATION_README.md).
