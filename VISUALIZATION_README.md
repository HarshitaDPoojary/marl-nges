# Adversarial Pursuit Visualization Guide

This guide explains how to visualize your trained agents from the SUPER paper experiments.

## Two Types of Visualization

### 1. Pygame Rendering (Recommended - Shows Actual Gameplay)
Uses MAgent2's native rendering to show agents moving on the grid with visual animations.

### 2. Plot-based Analysis (Statistical Overview)
Generates PNG plots showing agent counts and rewards over time.

## Quick Start - Pygame Rendering

### Linux/Server (Recommended for your setup)

Make the script executable and run it:

```bash
chmod +x visualize_pygame.sh
./visualize_pygame.sh nges_standard_seed42_best 3
```

This will:
1. Load the best checkpoint from your training
2. Run 3 evaluation episodes
3. Generate animated GIFs showing:
   - Agents moving on the grid
   - Predators (red) chasing prey (blue)
   - Attack animations when predators tag prey
4. Save GIF files to `visualizations/` folder

**Output**: `nges_standard_seed42_best_ep1_seed99999.gif`, `nges_standard_seed42_best_ep2_seed100000.gif`, etc.

## Quick Start - Plot-based Analysis

### Linux/Server

Make the script executable and run it:

```bash
chmod +x visualize.sh
./visualize.sh nges_standard_seed42_best 3
```

This will:
1. Load the best checkpoint from your training
2. Run 3 evaluation episodes
3. Generate visualization plots showing:
   - Agent counts over time (predators vs prey)
   - Cumulative rewards over time
4. Save PNG plots to `visualizations/` folder

### Windows (Local Machine)

Simply run the batch script with your checkpoint name:

```bash
visualize.bat nges_standard_seed42_best 3
```

### Manual Method (Any Platform)

If you prefer to run the Python script directly:

**Linux/Server:**
```bash
python3 visualize_simple.py \
    --checkpoint results/checkpoints/nges_standard_seed42_best.pt \
    --episodes 3 \
    --output visualizations \
    --device cpu
```

**Windows:**
```bash
venv_magent2\Scripts\python.exe visualize_simple.py ^
    --checkpoint results\checkpoints\nges_standard_seed42_best.pt ^
    --episodes 3 ^
    --output visualizations ^
    --device cpu
```

## Available Checkpoints

You have the following trained checkpoints available:

### NGES Standard Variant (Seed 42)
- **nges_standard_seed42_best.pt** - Best performing checkpoint (prey reward: -417.8)
- **nges_standard_seed42_final.pt** - Final checkpoint after 600k steps
- **nges_standard_seed42_checkpoint.pt** - Intermediate checkpoint
- **pretrained_predators_seed42.pt** - Pre-trained predators from Phase 1

### Independent Baseline (Seed 42)
- **independent_seed42_eval.csv** - Evaluation metrics
- **independent_seed42_train.csv** - Training metrics

## Visualization Options

### Pygame Rendering Options

**Command-Line Arguments (visualize_pygame.py)**:
```bash
--checkpoint PATH      # Path to .pt checkpoint file (required)
--output DIR          # Output directory (default: ./visualizations)
--episodes N          # Number of episodes to render (default: 3)
--seed SEED           # Random seed for reproducibility (default: 99999)
--max-steps STEPS     # Max steps per episode (default: 500)
--epsilon FLOAT       # Exploration rate, 0.0 = greedy (default: 0.0)
--fps FPS             # Frames per second for output (default: 10)
--format FORMAT       # Output format: gif, mp4, or both (default: gif)
--device cuda/cpu     # Device to run on (default: auto-detect)
```

**Shell Script Usage (Linux)**:
```bash
./visualize_pygame.sh <checkpoint_name> [episodes] [fps] [format]

# Examples:
./visualize_pygame.sh nges_standard_seed42_best 5          # 5 episodes, default FPS
./visualize_pygame.sh nges_standard_seed42_best 3 15       # 3 episodes, 15 FPS
./visualize_pygame.sh nges_standard_seed42_best 3 10 mp4   # MP4 format
./visualize_pygame.sh nges_standard_seed42_best 3 10 both  # Both GIF and MP4
```

### Plot-based Visualization Options

**Command-Line Arguments (visualize_simple.py)**:
```bash
--checkpoint PATH      # Path to .pt checkpoint file (required)
--output DIR          # Output directory (default: ./visualizations)
--episodes N          # Number of episodes to render (default: 3)
--seed SEED           # Random seed for reproducibility (default: 12345)
--max-steps STEPS     # Max steps per episode (default: 500)
--epsilon FLOAT       # Exploration rate, 0.0 = greedy (default: 0.0)
--device cuda/cpu     # Device to run on (default: auto-detect)
```

### Example Commands

**Pygame rendering with high FPS:**
```bash
./visualize_pygame.sh nges_standard_seed42_best 5 20
```

**Create MP4 videos instead of GIFs:**
```bash
./visualize_pygame.sh nges_standard_seed42_best 3 15 mp4
```

**Statistical plots:**
```bash
./visualize.sh nges_standard_seed42_best 5
```

**Compare different checkpoints:**
```bash
./visualize_pygame.sh nges_standard_seed42_best 3
./visualize_pygame.sh nges_standard_seed42_final 3
```

## Output Files

### Pygame Rendering Output

The pygame visualization creates:

1. **GIF/MP4 videos** showing:
   - Actual agents moving on the 18×18 grid
   - Predators (red squares) chasing prey (blue circles)
   - Attack animations when tagging occurs
   - Visual representation of trained behavior
   - File naming: `{checkpoint}_ep{N}_seed{SEED}.gif` or `.mp4`

2. **Console output** showing:
   - Episode progress with step counts
   - Number of frames captured
   - Final predator/prey rewards

### Plot-based Visualization Output

The plot-based visualization creates:

1. **PNG plots** showing:
   - Top panel: Agent counts over time
   - Bottom panel: Cumulative rewards
   - File naming: `{checkpoint}_ep{N}_seed{SEED}.png`

2. **Console output** showing:
   - Episode progress
   - Step-by-step agent counts
   - Final rewards

## Understanding the Visualizations

### Agent Counts Plot
- **Red line**: Number of predators still active
- **Blue line**: Number of prey still active
- Shows how the pursuit dynamics unfold

### Rewards Plot
- **Red line**: Cumulative predator reward
  - Increases when predators tag prey (+1.0 per tag)
  - Decreases with tag penalties (-0.2 per tag attempt)
- **Blue line**: Cumulative prey reward
  - Decreases when prey get tagged (-1.0 per tag)
  - Shows how well prey evade predators

### What Good Performance Looks Like

**For Predators (frozen, pre-trained):**
- Stable tag success rate
- Positive cumulative reward
- Effectively hunt down prey

**For Prey (trained with NGES):**
- Higher survival rate vs baseline
- Less negative cumulative reward
- Better evasion strategies learned

## Comparing Training Methods

To compare NGES vs Independent:

1. Visualize NGES checkpoint:
   ```bash
   visualize.bat nges_standard_seed42_best 5
   ```

2. Train and visualize independent baseline:
   ```bash
   python train_v4_adversarial_pursuit.py --method independent --variant standard --seed 42 --steps 600000 --pretrain-steps 300000
   visualize.bat independent_standard_seed42_best 5
   ```

3. Compare the PNG plots:
   - NGES prey should show better evasion (higher survival)
   - Independent prey may get caught more quickly

## Server Workflow (Linux)

If you trained on a Linux server and want to view results locally:

### Step 1: Generate visualizations on server
```bash
# On your server
chmod +x visualize.sh
./visualize.sh nges_standard_seed42_best 3
```

### Step 2: Transfer PNG files to local machine
```bash
# On your local machine (Windows/Mac/Linux)
# Replace 'your-server' with your actual server address

# Using scp:
scp your-server:~/path/to/marl/visualizations/*.png ./local_visualizations/

# Or using rsync:
rsync -avz your-server:~/path/to/marl/visualizations/ ./local_visualizations/
```

### Step 3: View PNG files locally
Open the PNG files in any image viewer. Each file shows:
- Agent counts over time (top panel)
- Cumulative rewards over time (bottom panel)

## Troubleshooting

**Error: Checkpoint not found (Linux)**
- Check that the checkpoint exists: `ls -la results/checkpoints/*.pt`
- Use the full checkpoint name without `.pt` extension in the script

**Error: Checkpoint not found (Windows)**
- Check that the checkpoint exists: `dir results\checkpoints\*.pt`
- Use the full checkpoint name without `.pt` extension in the script

**Error: Module not found (Linux)**
- Install required packages:
  ```bash
  pip3 install torch numpy matplotlib imageio pillow
  pip3 install magent2
  ```

**Error: Module not found (Windows)**
- Make sure you're using the MAgent2 virtual environment:
  ```bash
  venv_magent2\Scripts\python.exe visualize_simple.py ...
  ```

**"cannot execute: required file not found" (Linux)**
- This means Windows line endings need conversion:
  ```bash
  sed -i 's/\r$//' visualize.sh
  chmod +x visualize.sh
  ```
- Or use: `dos2unix visualize.sh` (if installed)
- Or just run: `bash visualize.sh nges_standard_seed42_best 10`

**Permission denied (Linux)**
- Make the script executable: `chmod +x visualize.sh`

**Memory issues**
- Add `--device cpu` to run on CPU instead of GPU
- Reduce `--episodes` to generate fewer visualizations

**Slow rendering**
- Reduce `--max-steps` to shorten episodes
- Use CPU mode if GPU is busy training

## Advanced Usage

### Generate visualizations for multiple seeds

**Linux:**
```bash
for seed in 42 43 44; do
    ./visualize.sh nges_standard_seed${seed}_best 3
done
```

**Windows:**
```bash
for /L %%i in (42,1,44) do (
    visualize.bat nges_standard_seed%%i_best 3
)
```

### Custom evaluation seed

**Linux:**
```bash
python3 visualize_simple.py \
    --checkpoint results/checkpoints/nges_standard_seed42_best.pt \
    --seed 777 \
    --episodes 1
```

**Windows:**
```bash
venv_magent2\Scripts\python.exe visualize_simple.py ^
    --checkpoint results\checkpoints\nges_standard_seed42_best.pt ^
    --seed 777 ^
    --episodes 1
```

### Longer episodes

**Linux:**
```bash
python3 visualize_simple.py \
    --checkpoint results/checkpoints/nges_standard_seed42_best.pt \
    --episodes 3 \
    --max-steps 1000
```

**Windows:**
```bash
python visualize_simple.py ^
    --checkpoint results\checkpoints\nges_standard_seed42_best.pt ^
    --episodes 3 ^
    --max-steps 1000
```

## Next Steps

1. **Generate visualizations** for your trained checkpoints
2. **Compare** NGES vs baseline methods
3. **Analyze** the learning curves in the PNG plots
4. **Share** visualizations to demonstrate results

For questions or issues, check:
- Training logs in `results/*.csv`
- Checkpoint files in `results/checkpoints/`
- Console output during visualization
