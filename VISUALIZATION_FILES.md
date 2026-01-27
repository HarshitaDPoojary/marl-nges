# Visualization Files Summary

All files created for visualizing your trained Adversarial Pursuit agents.

## Files Created

### 1. **visualize.sh** (Linux/Server - PRIMARY)
   - Bash script for running on your server
   - Usage: `./visualize.sh nges_standard_seed42_best 3`
   - Auto-detects checkpoints, handles errors
   - **This is what you should use on your server**

### 2. **visualize.bat** (Windows)
   - Batch script for local Windows machine
   - Usage: `visualize.bat nges_standard_seed42_best 3`
   - Same functionality as .sh but for Windows

### 3. **visualize_simple.py** (Core Script)
   - Main Python visualization script
   - Called by both .sh and .bat scripts
   - Can also be run directly with custom arguments
   - Generates PNG plots (not GIFs - easier to view)

### 4. **visualize_adversarial.py** (Alternative)
   - Original version with MAgent2 rendering
   - More complex, requires display server
   - Use visualize_simple.py instead (recommended)

### 5. **VISUALIZATION_README.md** (Full Documentation)
   - Complete guide for all platforms
   - All command-line options
   - Troubleshooting tips
   - Advanced usage examples

### 6. **SERVER_QUICKSTART.md** (Quick Reference)
   - Fast reference for server usage
   - Just the commands you need
   - Example output
   - Common issues and fixes

## Quick Start (Copy-Paste Ready)

### On Your Linux Server:

```bash
# Step 1: Make executable
chmod +x visualize.sh

# Step 2: Run visualization
./visualize.sh nges_standard_seed42_best 3

# Step 3: Check output
ls -la visualizations/*.png
```

### Transfer to Local Machine:

```bash
# On your local machine
scp your-server:~/marl/visualizations/*.png ./local_viz/
```

## What You'll Get

PNG files showing:
- **Top panel**: Agent survival over time
  - Red line = Predators (frozen, pre-trained)
  - Blue line = Prey (trained with NGES)
- **Bottom panel**: Cumulative rewards
  - Shows learning effectiveness

## Why PNG Instead of GIF?

1. **Easier to generate** - No complex rendering needed
2. **Easier to transfer** - Smaller file sizes
3. **Easier to view** - Open with any image viewer
4. **More informative** - Shows actual metrics, not just positions
5. **Publication-ready** - High-quality plots for papers

## Example Workflow

```bash
# Server: Generate visualizations
./visualize.sh nges_standard_seed42_best 3

# Local: Download results
scp server:~/marl/visualizations/*.png ./results/

# Local: View and analyze
# Open PNG files to see:
# - How many prey survive against frozen predators
# - Whether NGES prey learned better evasion strategies
# - Comparison with independent baseline
```

## Files Size Reference

- `visualize.sh`: 1.5 KB (small bash script)
- `visualize.bat`: 1.1 KB (small batch script)
- `visualize_simple.py`: 10.5 KB (main script)
- Output PNGs: ~100-200 KB each (easy to transfer)

## Documentation Hierarchy

1. **Quick start** → `SERVER_QUICKSTART.md` (read this first!)
2. **Full guide** → `VISUALIZATION_README.md` (if you need details)
3. **This file** → `VISUALIZATION_FILES.md` (overview of all files)

## What to Do Next

1. ✅ Transfer files to your server (if not already there)
2. ✅ Run `./visualize.sh nges_standard_seed42_best 3`
3. ✅ Transfer PNG files to local machine
4. ✅ Compare NGES vs Independent to see if sharing helps!

## Questions?

- Check `SERVER_QUICKSTART.md` for common commands
- Check `VISUALIZATION_README.md` for troubleshooting
- PNG files not generating? Make sure matplotlib is installed:
  ```bash
  pip3 install matplotlib pillow
  ```

---

**TL;DR:** On your server, run `./visualize.sh nges_standard_seed42_best 3` and transfer the PNG files to view locally.
