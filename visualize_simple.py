"""
Simple Visualization Script for Adversarial Pursuit
Renders trained agents as GIF using matplotlib instead of MAgent2's native rendering.
"""

import torch
import numpy as np
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
from typing import Optional, Dict
import sys

from magent2.environments import adversarial_pursuit_v4

# Import network classes
from train_v4_adversarial_pursuit import PredatorDuelingDQN, PreyDuelingDQN, get_agent_type


def load_checkpoint(checkpoint_path: str, device: str = "cuda"):
    """Load trained agent networks from checkpoint."""
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    q_nets = {}

    for agent_id in state['q_nets'].keys():
        agent_type = get_agent_type(agent_id)

        if agent_type == "predator":
            obs_shape = (10, 10, 29)
            n_actions = 13  # move_4 + tag_8 + idle = 13 actions
            network = PredatorDuelingDQN(obs_shape, n_actions).to(device)
        else:  # prey
            obs_shape = (9, 9, 25)
            n_actions = 9  # move_8 + idle = 9 actions
            network = PreyDuelingDQN(obs_shape, n_actions).to(device)

        network.load_state_dict(state['q_nets'][agent_id])
        network.eval()
        q_nets[agent_id] = network

    print(f"✓ Loaded {len(q_nets)} agents from checkpoint")
    return q_nets


def select_action(network: torch.nn.Module, observation: np.ndarray, device: str, epsilon: float = 0.0):
    """Select action using trained network."""
    if np.random.random() < epsilon:
        return np.random.randint(network.advantage[-1].out_features)

    with torch.no_grad():
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(device)
        q_values = network(obs_tensor)
        return q_values.argmax().item()


def render_frame_matplotlib(env, predator_positions, prey_positions, step_num, max_steps):
    """
    Create a matplotlib visualization of the current state.

    Returns a numpy array (H, W, 3) suitable for animation.
    """
    fig, ax = plt.subplots(figsize=(8, 8), dpi=100)

    # Set up the grid
    map_size = 18
    ax.set_xlim(0, map_size)
    ax.set_ylim(0, map_size)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(map_size))
    ax.set_yticks(range(map_size))

    # Draw predators (red squares)
    for pos in predator_positions:
        rect = patches.Rectangle((pos[0], pos[1]), 1, 1,
                                 linewidth=2, edgecolor='darkred',
                                 facecolor='red', alpha=0.7)
        ax.add_patch(rect)

    # Draw prey (blue circles)
    for pos in prey_positions:
        circle = patches.Circle((pos[0] + 0.5, pos[1] + 0.5), 0.4,
                               linewidth=2, edgecolor='darkblue',
                               facecolor='blue', alpha=0.7)
        ax.add_patch(circle)

    # Add title with step info
    ax.set_title(f"Adversarial Pursuit - Step {step_num}/{max_steps}\n"
                f"Predators: {len(predator_positions)} | Prey: {len(prey_positions)}",
                fontsize=14, fontweight='bold')

    # Convert to numpy array
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    plt.close(fig)
    return img


def get_agent_positions(env) -> tuple:
    """Extract predator and prey positions from environment state."""
    # This is a simplified version - you may need to adjust based on actual env structure
    # MAgent2 doesn't expose positions directly, so we'll track them during simulation
    predator_pos = []
    prey_pos = []

    # Note: Actual position extraction depends on MAgent2 internal state
    # For now, return empty lists - we'll populate during episode rollout
    return predator_pos, prey_pos


def run_episode_and_record(
    q_nets: Dict,
    seed: int,
    device: str,
    max_steps: int = 500,
    epsilon: float = 0.0
):
    """
    Run episode and record frame data for visualization.

    Returns list of (predator_positions, prey_positions, step_num) tuples.
    """
    env = adversarial_pursuit_v4.parallel_env(
        map_size=18,
        minimap_mode=False,
        tag_penalty=-0.2,
        max_cycles=max_steps,
        extra_features=True
    )

    obs = env.reset(seed=seed)
    frames_data = []

    episode_rewards = {"predator": 0.0, "prey": 0.0}
    step_num = 0

    # Initialize position tracking (simplified)
    # In a real implementation, you'd extract actual positions from env
    predator_count = len([a for a in obs.keys() if get_agent_type(a) == "predator"])
    prey_count = len([a for a in obs.keys() if get_agent_type(a) == "prey"])

    print(f"  Starting episode: {predator_count} predators vs {prey_count} prey")

    while env.agents and step_num < max_steps:
        actions = {}

        for agent in env.agents:
            if agent in q_nets:
                actions[agent] = select_action(q_nets[agent], obs[agent], device, epsilon)
            else:
                actions[agent] = env.action_space(agent).sample()

        obs, rewards, terms, truncs, _ = env.step(actions)

        # Track rewards
        for agent, reward in rewards.items():
            agent_type = get_agent_type(agent)
            episode_rewards[agent_type] += reward

        # Count remaining agents
        pred_alive = len([a for a in env.agents if get_agent_type(a) == "predator"])
        prey_alive = len([a for a in env.agents if get_agent_type(a) == "prey"])

        # Store frame data (positions would need actual extraction from env)
        # For now, store counts as a placeholder
        frames_data.append({
            'step': step_num,
            'predator_count': pred_alive,
            'prey_count': prey_alive,
            'predator_reward': episode_rewards["predator"],
            'prey_reward': episode_rewards["prey"]
        })

        step_num += 1

        if step_num % 100 == 0:
            print(f"    Step {step_num}: Pred={pred_alive}, Prey={prey_alive}")

    env.close()

    info = {
        "steps": step_num,
        "predator_reward": episode_rewards["predator"],
        "prey_reward": episode_rewards["prey"],
        "num_frames": len(frames_data)
    }

    print(f"  Episode complete: {step_num} steps | "
          f"Predator: {info['predator_reward']:.1f} | "
          f"Prey: {info['prey_reward']:.1f}")

    return frames_data, info


def create_simple_gif(frames_data, output_path: str, fps: int = 10):
    """Create a simple line plot GIF showing agent counts over time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    steps = [f['step'] for f in frames_data]
    pred_counts = [f['predator_count'] for f in frames_data]
    prey_counts = [f['prey_count'] for f in frames_data]
    pred_rewards = [f['predator_reward'] for f in frames_data]
    prey_rewards = [f['prey_reward'] for f in frames_data]

    # Plot agent counts
    ax1.plot(steps, pred_counts, 'r-', linewidth=2, label='Predators')
    ax1.plot(steps, prey_counts, 'b-', linewidth=2, label='Prey')
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Agent Count')
    ax1.set_title('Agent Counts Over Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot cumulative rewards
    ax2.plot(steps, pred_rewards, 'r-', linewidth=2, label='Predator Reward')
    ax2.plot(steps, prey_rewards, 'b-', linewidth=2, label='Prey Reward')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Cumulative Reward')
    ax2.set_title('Rewards Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path.replace('.gif', '.png'), dpi=150)
    print(f"✓ Saved static plot: {output_path.replace('.gif', '.png')}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize trained Adversarial Pursuit agents")

    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to trained checkpoint (.pt file)")
    parser.add_argument("--output", type=str, default="./visualizations",
                       help="Output directory")
    parser.add_argument("--episodes", type=int, default=3,
                       help="Number of episodes to render")
    parser.add_argument("--seed", type=int, default=12345,
                       help="Random seed")
    parser.add_argument("--max-steps", type=int, default=500,
                       help="Maximum steps per episode")
    parser.add_argument("--epsilon", type=float, default=0.0,
                       help="Exploration rate")
    parser.add_argument("--device", type=str,
                       default="cuda" if torch.cuda.is_available() else "cpu",
                       help="Device (cuda/cpu)")

    args = parser.parse_args()

    # Setup output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  Adversarial Pursuit Visualization")
    print(f"{'=' * 60}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Device: {args.device}")
    print(f"  Episodes: {args.episodes}")
    print(f"  Output: {output_dir}")
    print(f"{'=' * 60}\n")

    # Load trained networks
    q_nets = load_checkpoint(args.checkpoint, device=args.device)

    # Render episodes
    for ep in range(args.episodes):
        print(f"\nEpisode {ep + 1}/{args.episodes}:")

        frames_data, info = run_episode_and_record(
            q_nets,
            seed=args.seed + ep,
            device=args.device,
            max_steps=args.max_steps,
            epsilon=args.epsilon
        )

        # Create visualization
        checkpoint_name = Path(args.checkpoint).stem
        output_path = str(output_dir / f"{checkpoint_name}_ep{ep+1}_seed{args.seed + ep}.gif")

        create_simple_gif(frames_data, output_path)

    print(f"\n{'=' * 60}")
    print(f"  ✓ Visualization Complete!")
    print(f"  {args.episodes} plot(s) saved to: {output_dir}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
