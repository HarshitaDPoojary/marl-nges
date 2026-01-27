"""
Visualization Script for Adversarial Pursuit
Renders trained agents (predators vs prey) as GIF animations.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import argparse
from PIL import Image
import imageio

from magent2.environments import adversarial_pursuit_v4

# Import network classes from training script
import sys
sys.path.append(str(Path(__file__).parent))
from train_v4_adversarial_pursuit import PredatorDuelingDQN, PreyDuelingDQN, get_agent_type


def create_env(seed: Optional[int] = None, render_mode: str = "rgb_array"):
    """Create MAgent2 Adversarial Pursuit environment with rendering enabled."""
    env = adversarial_pursuit_v4.parallel_env(
        map_size=18,
        minimap_mode=False,
        tag_penalty=-0.2,
        max_cycles=500,
        extra_features=True,
        render_mode=render_mode
    )
    if seed is not None:
        env.reset(seed=seed)
    return env


def load_checkpoint(checkpoint_path: str, device: str = "cuda"):
    """Load trained agent networks from checkpoint."""
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract agent information from checkpoint
    q_nets = {}

    for agent_id in state['q_nets'].keys():
        agent_type = get_agent_type(agent_id)

        # Determine observation shape and action space from saved networks
        if agent_type == "predator":
            # Predator: (10, 10, 29) obs with extra_features, 9 actions
            obs_shape = (10, 10, 29)
            n_actions = 9
            network = PredatorDuelingDQN(obs_shape, n_actions).to(device)
        else:  # prey
            # Prey: (9, 9, 25) obs with extra_features, 13 actions
            obs_shape = (9, 9, 25)
            n_actions = 13
            network = PreyDuelingDQN(obs_shape, n_actions).to(device)

        network.load_state_dict(state['q_nets'][agent_id])
        network.eval()
        q_nets[agent_id] = network

    print(f"✓ Loaded {len(q_nets)} agents from {checkpoint_path}")
    return q_nets


def select_action(network: torch.nn.Module, observation: np.ndarray, device: str, epsilon: float = 0.0):
    """Select action using trained network (greedy or epsilon-greedy)."""
    if np.random.random() < epsilon:
        # Random action
        return np.random.randint(network.advantage[-1].out_features)

    with torch.no_grad():
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(device)
        q_values = network(obs_tensor)
        return q_values.argmax().item()


def render_episode(
    q_nets: dict,
    seed: int,
    device: str,
    max_steps: int = 500,
    epsilon: float = 0.0,
    save_path: Optional[str] = None
) -> Tuple[list, dict]:
    """
    Render a single episode and collect frames.

    Returns:
        frames: List of RGB arrays (H, W, 3)
        info: Episode statistics
    """
    env = create_env(seed=seed, render_mode="rgb_array")

    obs, _ = env.reset()
    frames = []

    episode_rewards = {"predator": 0.0, "prey": 0.0}
    episode_steps = 0

    # Collect initial frame
    frame = env.render()
    if frame is not None:
        frames.append(frame)

    while env.agents and episode_steps < max_steps:
        actions = {}

        for agent in env.agents:
            if agent in q_nets:
                actions[agent] = select_action(
                    q_nets[agent],
                    obs[agent],
                    device,
                    epsilon=epsilon
                )
            else:
                # Fallback: random action if agent not in checkpoint
                actions[agent] = env.action_space(agent).sample()

        obs, rewards, terms, truncs, _ = env.step(actions)

        # Track rewards by agent type
        for agent, reward in rewards.items():
            agent_type = get_agent_type(agent)
            episode_rewards[agent_type] += reward

        # Capture frame
        frame = env.render()
        if frame is not None:
            frames.append(frame)

        episode_steps += 1

    env.close()

    info = {
        "steps": episode_steps,
        "predator_reward": episode_rewards["predator"],
        "prey_reward": episode_rewards["prey"],
        "total_reward": sum(episode_rewards.values()),
        "num_frames": len(frames)
    }

    print(f"  Episode: {episode_steps} steps | Predator: {info['predator_reward']:.1f} | Prey: {info['prey_reward']:.1f}")

    return frames, info


def save_gif(frames: list, output_path: str, fps: int = 10, add_frame_numbers: bool = True):
    """Save frames as GIF animation."""
    from PIL import ImageDraw, ImageFont

    processed_frames = []

    for i, frame in enumerate(frames):
        img = Image.fromarray(frame)

        if add_frame_numbers:
            draw = ImageDraw.Draw(img)
            # Add frame number in top-left corner
            text = f"Step {i}"
            try:
                font = ImageFont.truetype("arial.ttf", 16)
            except:
                font = ImageFont.load_default()

            # Get text bounding box for background
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]

            # Draw semi-transparent background
            draw.rectangle(
                [(5, 5), (15 + text_width, 15 + text_height)],
                fill=(0, 0, 0, 180)
            )
            draw.text((10, 10), text, fill=(255, 255, 255), font=font)

        processed_frames.append(np.array(img))

    # Save as GIF
    imageio.mimsave(
        output_path,
        processed_frames,
        fps=fps,
        loop=0  # Infinite loop
    )

    print(f"✓ Saved GIF: {output_path} ({len(frames)} frames, {fps} fps)")


def main():
    parser = argparse.ArgumentParser(description="Visualize trained Adversarial Pursuit agents")

    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained checkpoint (.pt file)")
    parser.add_argument("--output", type=str, default="./visualizations",
                        help="Output directory for GIF files")
    parser.add_argument("--episodes", type=int, default=3,
                        help="Number of episodes to render")
    parser.add_argument("--seed", type=int, default=12345,
                        help="Random seed for reproducibility")
    parser.add_argument("--fps", type=int, default=10,
                        help="Frames per second for GIF")
    parser.add_argument("--max-steps", type=int, default=500,
                        help="Maximum steps per episode")
    parser.add_argument("--epsilon", type=float, default=0.0,
                        help="Exploration rate (0.0 = greedy, >0.0 = epsilon-greedy)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run on (cuda/cpu)")
    parser.add_argument("--no-frame-numbers", action="store_true",
                        help="Disable frame number overlay")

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
        print(f"\nRendering Episode {ep + 1}/{args.episodes}...")

        frames, info = render_episode(
            q_nets,
            seed=args.seed + ep,
            device=args.device,
            max_steps=args.max_steps,
            epsilon=args.epsilon
        )

        # Save GIF
        checkpoint_name = Path(args.checkpoint).stem
        gif_path = output_dir / f"{checkpoint_name}_ep{ep+1}_seed{args.seed + ep}.gif"

        save_gif(
            frames,
            str(gif_path),
            fps=args.fps,
            add_frame_numbers=not args.no_frame_numbers
        )

        print(f"  → {info['num_frames']} frames | {info['steps']} steps")

    print(f"\n{'=' * 60}")
    print(f"  ✓ Visualization Complete!")
    print(f"  {args.episodes} GIF(s) saved to: {output_dir}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
