#!/usr/bin/env python3
"""
Exploration Script for MAgent2 Adversarial Pursuit
===================================================
Determines observation ranges and properties for proper normalization.
Run this BEFORE implementing the full training script.

Author: Manish Reddy Vuyyuru
Date: 2026-01-18
"""

import numpy as np
import sys

try:
    from magent2.environments import adversarial_pursuit_v4
except ImportError:
    print("ERROR: MAgent2 not installed. Run:")
    print("  pip install magent2")
    sys.exit(1)


def explore_environment():
    """Explore MAgent2 Adversarial Pursuit environment properties."""

    print("=" * 80)
    print("  MAgent2 Adversarial Pursuit - Environment Exploration")
    print("=" * 80)

    # Create environment with user-specified parameters
    print("\nCreating environment with:")
    print("  map_size=18, minimap_mode=False, tag_penalty=-0.2")
    print("  max_cycles=500, extra_features=True")

    env = adversarial_pursuit_v4.parallel_env(
        map_size=18,
        minimap_mode=False,
        tag_penalty=-0.2,
        max_cycles=500,
        extra_features=True  # User decision
    )

    # Reset and get initial observations
    obs = env.reset(seed=42)

    # Analyze agent structure
    print("\n" + "=" * 80)
    print("AGENT STRUCTURE")
    print("=" * 80)

    all_agents = list(obs.keys())
    predators = [a for a in all_agents if a.startswith("predator_")]
    prey = [a for a in all_agents if a.startswith("prey_")]

    print(f"\nTotal agents: {len(all_agents)}")
    print(f"  Predators: {len(predators)}")
    print(f"  Prey: {len(prey)}")
    print(f"\nPredator IDs: {predators}")
    print(f"Prey IDs: {prey}")

    # Analyze observation spaces per agent type
    print("\n" + "=" * 80)
    print("OBSERVATION ANALYSIS")
    print("=" * 80)

    # Predator observations
    if len(predators) > 0:
        pred_agent = predators[0]
        pred_obs = obs[pred_agent]
        print(f"\nPredator observations ({pred_agent}):")
        print(f"  Shape: {pred_obs.shape}")
        print(f"  Dtype: {pred_obs.dtype}")
        print(f"  Global Min: {pred_obs.min():.4f}")
        print(f"  Global Max: {pred_obs.max():.4f}")
        print(f"  Per-channel min: {pred_obs.min(axis=(0,1))}")
        print(f"  Per-channel max: {pred_obs.max(axis=(0,1))}")

        # Determine normalization
        max_val = pred_obs.max()
        print(f"\n  Recommended normalization divisor: {max_val}")

    # Prey observations
    if len(prey) > 0:
        prey_agent = prey[0]
        prey_obs = obs[prey_agent]
        print(f"\nPrey observations ({prey_agent}):")
        print(f"  Shape: {prey_obs.shape}")
        print(f"  Dtype: {prey_obs.dtype}")
        print(f"  Global Min: {prey_obs.min():.4f}")
        print(f"  Global Max: {prey_obs.max():.4f}")
        print(f"  Per-channel min: {prey_obs.min(axis=(0,1))}")
        print(f"  Per-channel max: {prey_obs.max(axis=(0,1))}")

        # Determine normalization
        max_val = prey_obs.max()
        print(f"\n  Recommended normalization divisor: {max_val}")

    # Analyze action spaces
    print("\n" + "=" * 80)
    print("ACTION SPACE ANALYSIS")
    print("=" * 80)

    if len(predators) > 0:
        pred_action_space = env.action_space(predators[0])
        print(f"\nPredator action space: {pred_action_space}")
        print(f"  Number of actions: {pred_action_space.n}")

    if len(prey) > 0:
        prey_action_space = env.action_space(prey[0])
        print(f"\nPrey action space: {prey_action_space}")
        print(f"  Number of actions: {prey_action_space.n}")

    # Run a few steps to see observation dynamics
    print("\n" + "=" * 80)
    print("OBSERVATION DYNAMICS (10 steps)")
    print("=" * 80)

    obs_history = {'predator': [], 'prey': []}

    for step in range(10):
        # Sample random actions
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}

        # Step environment
        obs, rewards, terminations, truncations, infos = env.step(actions)

        # Track observation ranges
        if len(predators) > 0 and predators[0] in obs:
            obs_history['predator'].append(obs[predators[0]].max())
        if len(prey) > 0 and prey[0] in obs:
            obs_history['prey'].append(obs[prey[0]].max())

    if obs_history['predator']:
        print(f"\nPredator max values across 10 steps: {obs_history['predator']}")
        print(f"  Overall max: {max(obs_history['predator'])}")

    if obs_history['prey']:
        print(f"\nPrey max values across 10 steps: {obs_history['prey']}")
        print(f"  Overall max: {max(obs_history['prey'])}")

    # Reward structure analysis
    print("\n" + "=" * 80)
    print("REWARD STRUCTURE TEST")
    print("=" * 80)

    env.reset(seed=42)

    # Run 50 steps and collect reward stats
    pred_rewards = []
    prey_rewards = []

    for _ in range(50):
        if not env.agents:
            break

        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)

        for agent, reward in rewards.items():
            if agent.startswith("predator_"):
                pred_rewards.append(reward)
            else:
                prey_rewards.append(reward)

    if pred_rewards:
        print(f"\nPredator rewards (50 steps):")
        print(f"  Mean: {np.mean(pred_rewards):.4f}")
        print(f"  Std: {np.std(pred_rewards):.4f}")
        print(f"  Min: {min(pred_rewards):.4f}")
        print(f"  Max: {max(pred_rewards):.4f}")
        print(f"  Unique values: {sorted(set(pred_rewards))}")

    if prey_rewards:
        print(f"\nPrey rewards (50 steps):")
        print(f"  Mean: {np.mean(prey_rewards):.4f}")
        print(f"  Std: {np.std(prey_rewards):.4f}")
        print(f"  Min: {min(prey_rewards):.4f}")
        print(f"  Max: {max(prey_rewards):.4f}")
        print(f"  Unique values: {sorted(set(prey_rewards))}")

    env.close()

    print("\n" + "=" * 80)
    print("EXPLORATION COMPLETE")
    print("=" * 80)
    print("\nKey Takeaways:")
    print("  1. Document observation shapes for network architecture")
    print("  2. Use recommended normalization divisors in forward() methods")
    print("  3. Verify action space sizes match network outputs")
    print("  4. Confirm reward structure matches paper specification")
    print("=" * 80)


if __name__ == "__main__":
    explore_environment()
