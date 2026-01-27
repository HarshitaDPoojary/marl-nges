"""
Pygame-based Visualization for Trained Adversarial Pursuit Agents - 13x13 Map
Uses MAgent2's native rendering to show agents moving on the grid.
This version is configured for 13x13 map size.
"""

import torch
import numpy as np
from pathlib import Path
import argparse
from typing import Dict
import imageio

from magent2.environments import adversarial_pursuit_v4

# Import network classes
from train_v4_adversarial_pursuit_13x13 import PredatorDuelingDQN, PreyDuelingDQN, get_agent_type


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


def run_episode_with_rendering(
    q_nets: Dict,
    seed: int,
    device: str,
    max_steps: int = 500,
    epsilon: float = 0.0,
    render: bool = True
):
    """
    Run episode and capture frames using MAgent2's native rendering.

    Returns list of RGB frames (H, W, 3) arrays.
    """
    env = adversarial_pursuit_v4.parallel_env(
        map_size=13,
        minimap_mode=False,
        tag_penalty=-0.2,
        max_cycles=max_steps,
        extra_features=True,
        render_mode="rgb_array" if render else None
    )

    obs = env.reset(seed=seed)
    frames = []

    episode_rewards = {"predator": 0.0, "prey": 0.0}
    step_num = 0

    # Capture initial frame
    if render:
        frame = env.render()
        if frame is not None:
            frames.append(frame)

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

        # Capture frame after step
        if render:
            frame = env.render()
            if frame is not None:
                frames.append(frame)

        # Track rewards
        for agent, reward in rewards.items():
            agent_type = get_agent_type(agent)
            episode_rewards[agent_type] += reward

        step_num += 1

        if step_num % 100 == 0:
            pred_alive = len([a for a in env.agents if get_agent_type(a) == "predator"])
            prey_alive = len([a for a in env.agents if get_agent_type(a) == "prey"])
            print(f"    Step {step_num}: Pred={pred_alive}, Prey={prey_alive}")

    env.close()

    info = {
        "steps": step_num,
        "predator_reward": episode_rewards["predator"],
        "prey_reward": episode_rewards["prey"],
        "num_frames": len(frames)
    }

    print(f"  Episode complete: {step_num} steps | "
          f"Predator: {info['predator_reward']:.1f} | "
          f"Prey: {info['prey_reward']:.1f} | "
          f"Frames: {len(frames)}")

    return frames, info


def save_gif(frames, output_path: str, fps: int = 10):
    """Save frames as GIF using imageio."""
    if not frames:
        print("  WARNING: No frames to save")
        return

    # Convert frames to uint8 if needed
    frames_uint8 = []
    for frame in frames:
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)
        frames_uint8.append(frame)

    # Save as GIF
    imageio.mimsave(output_path, frames_uint8, fps=fps, loop=0)
    print(f"✓ Saved GIF: {output_path} ({len(frames)} frames)")


def save_mp4(frames, output_path: str, fps: int = 10):
    """Save frames as MP4 video using imageio."""
    if not frames:
        print("  WARNING: No frames to save")
        return

    # Convert frames to uint8 if needed
    frames_uint8 = []
    for frame in frames:
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)
        frames_uint8.append(frame)

    # Save as MP4
    imageio.mimsave(output_path, frames_uint8, fps=fps, codec='libx264')
    print(f"✓ Saved video: {output_path} ({len(frames)} frames)")


def main():
    parser = argparse.ArgumentParser(description="Visualize trained Adversarial Pursuit agents with pygame rendering (13x13 map)")

    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to trained checkpoint (.pt file)")
    parser.add_argument("--output", type=str, default=None,
                       help="Output directory (if not specified, uses checkpoint's run_dir/visualizations)")
    parser.add_argument("--episodes", type=int, default=3,
                       help="Number of episodes to render")
    parser.add_argument("--seed", type=int, default=99999,
                       help="Random seed")
    parser.add_argument("--max-steps", type=int, default=500,
                       help="Maximum steps per episode")
    parser.add_argument("--epsilon", type=float, default=0.0,
                       help="Exploration rate")
    parser.add_argument("--fps", type=int, default=10,
                       help="Frames per second for output video/GIF")
    parser.add_argument("--format", type=str, default="gif",
                       choices=["gif", "mp4", "both"],
                       help="Output format: gif, mp4, or both")
    parser.add_argument("--device", type=str,
                       default="cuda" if torch.cuda.is_available() else "cpu",
                       help="Device (cuda/cpu)")

    args = parser.parse_args()

    # Setup output directory
    checkpoint_path = Path(args.checkpoint)

    if args.output is None:
        # Auto-detect run directory and use its visualizations folder
        if checkpoint_path.is_file():
            # Checkpoint file: use parent's parent / visualizations
            run_dir = checkpoint_path.parent.parent
            output_dir = run_dir / "visualizations"
        else:
            # Default fallback
            output_dir = Path("./visualizations_13x13")
    else:
        output_dir = Path(args.output)

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  Adversarial Pursuit Pygame Visualization (13x13 Map)")
    print("=" * 60)
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Device: {args.device}")
    print(f"  Episodes: {args.episodes}")
    print(f"  Output: {output_dir}")
    print(f"  Format: {args.format}")
    print("=" * 60 + "\n")

    # Load trained networks
    q_nets = load_checkpoint(args.checkpoint, device=args.device)

    # Render episodes
    for ep in range(args.episodes):
        print(f"\nEpisode {ep + 1}/{args.episodes}:")

        frames, info = run_episode_with_rendering(
            q_nets,
            seed=args.seed + ep,
            device=args.device,
            max_steps=args.max_steps,
            epsilon=args.epsilon,
            render=True
        )

        # Create output filename
        checkpoint_name = Path(args.checkpoint).stem
        base_filename = f"{checkpoint_name}_ep{ep+1}_seed{args.seed + ep}"

        # Save in requested format(s)
        if args.format in ["gif", "both"]:
            gif_path = str(output_dir / f"{base_filename}.gif")
            save_gif(frames, gif_path, fps=args.fps)

        if args.format in ["mp4", "both"]:
            mp4_path = str(output_dir / f"{base_filename}.mp4")
            save_mp4(frames, mp4_path, fps=args.fps)

    print("\n" + "=" * 60)
    print("  ✓ Visualization Complete!")
    print(f"  {args.episodes} video(s) saved to: {output_dir}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
