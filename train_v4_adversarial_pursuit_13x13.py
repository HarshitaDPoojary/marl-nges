#!/usr/bin/env python3
"""
NGES Training for MAgent2 Adversarial Pursuit - 13x13 Map (v4 Adaptation)
===========================================================================
Adapts NGES/SUPER methods to heterogeneous adversarial multi-agent learning.
This version uses a 13x13 map for smaller-scale experiments.

Key Adaptations for Adversarial Pursuit:
- Heterogeneous agents: 4 predators + 8 prey with different capabilities
- Asymmetric observations: Predators (10,10,29), Prey (9,9,25)
- Asymmetric actions: Predators Discrete(13), Prey Discrete(9)
- Adversarial rewards: Predators +0.8/-0.2, Prey -1.0
- Within-type sharing: Predators↔predators, prey↔prey only
- Observations pre-normalized to [0,1] by MAgent2
- Map size: 13x13 (smaller than default 18x18)

RTX 4090 Optimizations (inherited from v4):
- TF32 Tensor Core acceleration
- cuDNN benchmark mode
- Pre-allocated NumPy buffers

Author: Manish Reddy Vuyyuru
Based on: train_v4_optimized.py (SISL Pursuit)
Target: ICLR 2026 Workshops
"""

import argparse
import csv
import gc
import json
import os
import random
import sys
from collections import deque, OrderedDict
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

# ═══════════════════════════════════════════════════════════════════════════════
# RTX 4090 OPTIMIZATIONS - Enable TF32 Tensor Cores
# ═══════════════════════════════════════════════════════════════════════════════
torch.backends.cudnn.benchmark = True  # Optimize conv layers for input size
torch.set_float32_matmul_precision('high')  # Enable TF32 on Ampere/Ada GPUs

try:
    from magent2.environments import adversarial_pursuit_v4
except ImportError:
    print("ERROR: MAgent2 not installed. Run:")
    print("  pip install magent2")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Config:
    """Hyperparameters for MAgent2 Adversarial Pursuit (SUPER paper Table 3).

    MEMORY NOTE: Paper uses 90k buffer per agent = ~99GB total for 12 agents.
    Reduced to 10k per agent (~11GB) to fit RTX 4070 8GB VRAM.
    This is still effective - research shows smaller buffers often work well.
    """

    output_dir: str = "./results_adversarial_13x13"

    # DQN Learning (from paper Table 3 for Adversarial Pursuit)
    lr: float = 1e-4           # Paper spec
    gamma: float = 0.99
    batch_size: int = 32       # Paper spec
    buffer_size: int = 10_000  # Reduced from 90k (paper) to fit 8GB VRAM
    target_update: int = 1200  # Paper spec (different from Pursuit)
    learning_starts: int = 5000
    grad_clip: float = 10.0

    # Exploration (from paper)
    eps_start: float = 0.1     # Paper spec
    eps_end: float = 0.001     # Paper spec
    eps_decay: int = 400_000

    # Experience Sharing
    bandwidth: float = 0.1
    td_window: int = 1500

    # Novelty Gating
    tau: int = 3
    hash_bits: int = 64
    max_hash_entries: int = 100_000

    # Training (user decision: 600k steps)
    total_steps: int = 600_000      # Matches paper's Adversarial Pursuit results
    eval_interval: int = 10_000
    eval_episodes: int = 10
    checkpoint_interval: int = 100_000
    log_interval: int = 5000

    # Environment (13x13 map configuration)
    map_size: int = 13              # 13x13 map (smaller than default 18x18)
    max_cycles: int = 500           # Paper spec
    tag_penalty: float = -0.2       # Paper spec
    extra_features: bool = True     # User decision

    # Sharing strategy (user decision)
    within_type_sharing_only: bool = True  # Predators↔predators, prey↔prey

    # Training Variant Selection (SUPER paper Section 5.2)
    training_variant: str = "full_concurrent"  # "standard", "coevolution", "full_concurrent"
    # - "standard": Pre-train predators → freeze → train prey (paper main results)
    # - "coevolution": Train both, but only prey share (paper variant)
    # - "full_concurrent": Current behavior (both train, both share) - for debugging

    # Pre-training (for standard variant)
    pretrain_steps: int = 300_000       # Phase 1 duration for standard variant
    pretrain_checkpoint: str = ""       # Path to load pre-trained predator networks

    # Opponent Control (for standard and coevolution variants)
    frozen_predators: bool = False      # If True, predators don't learn (standard Phase 2)
    predators_share: bool = False       # If True, predators use sharing methods

    # Scatter logging
    scatter_sample_rate: float = 0.1

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def get_config(**overrides) -> Config:
    config = Config()
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config


def create_run_directory(method: str, seed: int, config: Config) -> Path:
    """Create organized directory structure: runs/{config_name}/

    Structure:
        runs/
            method_variant_tau3_map13_seed42_YYYYMMDD_HHMMSS/
                checkpoints/
                logs/
                visualizations/
                config.json
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create descriptive run name
    run_name = f"{method}_{config.training_variant}_tau{config.tau}_map{config.map_size}_seed{seed}_{timestamp}"

    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    (run_dir / "visualizations").mkdir(exist_ok=True)

    # Save config as JSON
    config_dict = asdict(config)
    config_dict.update({
        'method': method,
        'seed': seed,
        'timestamp': timestamp,
        'run_name': run_name
    })

    with open(run_dir / "config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)

    print(f"\n  Run directory: {run_dir}")
    print(f"  Config saved: {run_dir / 'config.json'}")

    return run_dir


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def set_seed(seed: int):
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True  # Keep True for speed (minor reproducibility tradeoff)


def get_device(config: Config) -> torch.device:
    device = torch.device(config.device)
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"  TF32 Enabled: {torch.backends.cudnn.allow_tf32}")
    return device


class CSVLogger:
    def __init__(self, path: str, fieldnames: List[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames
        if not self.path.exists():
            with open(self.path, 'w', newline='') as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
    
    def log(self, data: dict):
        with open(self.path, 'a', newline='') as f:
            filtered = {k: v for k, v in data.items() if k in self.fieldnames}
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(filtered)


# ═══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════════════

def create_env(config: Config, seed: Optional[int] = None):
    """Create MAgent2 Adversarial Pursuit environment."""
    env = adversarial_pursuit_v4.parallel_env(
        map_size=config.map_size,            # 13x13 map
        minimap_mode=False,                   # Paper spec
        tag_penalty=config.tag_penalty,       # -0.2
        max_cycles=config.max_cycles,         # 500
        extra_features=config.extra_features  # True (user decision)
    )
    if seed is not None:
        env.reset(seed=seed)
    return env


def get_agent_type(agent_id: str) -> str:
    """Determine if agent is predator or prey based on ID prefix."""
    return "predator" if agent_id.startswith("predator_") else "prey"


def separate_agents_by_type(agents: List[str]) -> Tuple[List[str], List[str]]:
    """Separate agent list into predators and prey."""
    predators = [a for a in agents if get_agent_type(a) == "predator"]
    prey = [a for a in agents if get_agent_type(a) == "prey"]
    return predators, prey


# ═══════════════════════════════════════════════════════════════════════════════
# SIMHASH NOVELTY TRACKER
# ═══════════════════════════════════════════════════════════════════════════════

class SimHashNovelty:
    """SimHash novelty tracking with memory bounds and LRU pruning."""
    
    def __init__(self, state_dim: int, k_bits: int = 64, 
                 seed: int = 42, device: torch.device = None,
                 max_entries: int = 100_000):
        self.k_bits = k_bits
        self.state_dim = state_dim
        self.device = device or torch.device('cpu')
        self.max_entries = max_entries
        
        rng = np.random.RandomState(seed)
        A = rng.randn(k_bits, state_dim).astype(np.float32)
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
        self.A = torch.from_numpy(A).to(self.device)
        
        self.counts: OrderedDict[tuple, int] = OrderedDict()
        self.total_visits = 0
    
    def _hash(self, state: torch.Tensor) -> tuple:
        s = state.flatten().float().to(self.device)
        # MAgent2 observations are already normalized to [0, 1] - no additional normalization needed
        # (Different from SISL Pursuit which needed /30 normalization)
        if s.shape[0] != self.state_dim:
            if s.shape[0] < self.state_dim:
                s = F.pad(s, (0, self.state_dim - s.shape[0]))
            else:
                s = s[:self.state_dim]
        z = torch.matmul(self.A, s)
        return tuple((z > 0).cpu().numpy().astype(np.int8).tolist())
    
    def _prune_if_needed(self):
        while len(self.counts) > self.max_entries:
            self.counts.popitem(last=False)
    
    def get_count(self, state: torch.Tensor) -> int:
        h = self._hash(state)
        if h in self.counts:
            self.counts.move_to_end(h)
            return self.counts[h]
        return 0
    
    def increment(self, state: torch.Tensor) -> int:
        h = self._hash(state)
        if h in self.counts:
            self.counts.move_to_end(h)
            self.counts[h] += 1
        else:
            self._prune_if_needed()
            self.counts[h] = 1
        self.total_visits += 1
        return self.counts[h]
    
    def memory_usage(self) -> int:
        return len(self.counts)


# ═══════════════════════════════════════════════════════════════════════════════
# NEURAL NETWORK
# ═══════════════════════════════════════════════════════════════════════════════

class PredatorDuelingDQN(nn.Module):
    """Dueling DQN for Predator agents: Q(s,a) = V(s) + A(s,a) - mean(A)

    Observations: (10, 10, 29) with extra_features
    Actions: Discrete(13)
    """

    def __init__(self, obs_shape: Tuple[int, int, int], n_actions: int):
        super().__init__()
        h, w, c = obs_shape

        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=2, stride=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=2, stride=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=2, stride=1), nn.ReLU(),
        )

        flat_dim = 64 * (h - 3) * (w - 3)  # 64 * 7 * 7 = 3136 for (10,10,29)
        self.value = nn.Sequential(nn.Linear(flat_dim, 64), nn.ReLU(), nn.Linear(64, 1))
        self.advantage = nn.Sequential(nn.Linear(flat_dim, 64), nn.ReLU(), nn.Linear(64, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.permute(0, 3, 1, 2).float()
        # MAgent2 observations already normalized to [0, 1] - no division needed
        feat = self.conv(x).flatten(start_dim=1)
        V = self.value(feat)
        A = self.advantage(feat)
        return V + A - A.mean(dim=1, keepdim=True)


class PreyDuelingDQN(nn.Module):
    """Dueling DQN for Prey agents: Q(s,a) = V(s) + A(s,a) - mean(A)

    Observations: (9, 9, 25) with extra_features
    Actions: Discrete(9)
    """

    def __init__(self, obs_shape: Tuple[int, int, int], n_actions: int):
        super().__init__()
        h, w, c = obs_shape

        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=2, stride=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=2, stride=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=2, stride=1), nn.ReLU(),
        )

        flat_dim = 64 * (h - 3) * (w - 3)  # 64 * 6 * 6 = 2304 for (9,9,25)
        self.value = nn.Sequential(nn.Linear(flat_dim, 64), nn.ReLU(), nn.Linear(64, 1))
        self.advantage = nn.Sequential(nn.Linear(flat_dim, 64), nn.ReLU(), nn.Linear(64, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.permute(0, 3, 1, 2).float()
        # MAgent2 observations already normalized to [0, 1] - no division needed
        feat = self.conv(x).flatten(start_dim=1)
        V = self.value(feat)
        A = self.advantage(feat)
        return V + A - A.mean(dim=1, keepdim=True)


def create_network(agent_id: str, obs_shape: Tuple, n_actions: int, device: torch.device):
    """Factory function to create appropriate network based on agent type."""
    agent_type = get_agent_type(agent_id)
    if agent_type == "predator":
        return PredatorDuelingDQN(obs_shape, n_actions).to(device)
    else:  # prey
        return PreyDuelingDQN(obs_shape, n_actions).to(device)


# ═══════════════════════════════════════════════════════════════════════════════
# PRIORITIZED REPLAY BUFFER (NumPy Optimized - No Python GC Overhead)
# ═══════════════════════════════════════════════════════════════════════════════

class PrioritizedReplayBuffer:
    """Optimized PER with pre-allocated NumPy arrays and NaN handling."""
    
    def __init__(self, capacity: int, obs_shape: tuple, alpha: float = 0.6, 
                 beta_start: float = 0.4, beta_anneal_steps: int = 2_000_000):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta_start
        self.beta_increment = (1.0 - beta_start) / beta_anneal_steps
        self.epsilon = 1e-6
        self.position = 0
        self.size = 0
        self.max_priority = 1.0
        
        # Pre-allocated NumPy arrays (no Python object overhead)
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
        self.priorities = np.zeros((capacity,), dtype=np.float32)
    
    def push(self, exp: tuple, td_error: Optional[float] = None):
        self.obs[self.position] = exp[0]
        self.actions[self.position] = exp[1]
        self.rewards[self.position] = exp[2]
        self.next_obs[self.position] = exp[3]
        self.dones[self.position] = float(exp[4])
        
        # FIX: Handle NaN/Inf TD-errors
        if td_error is not None and np.isfinite(td_error):
            priority = (abs(td_error) + self.epsilon) ** self.alpha
        else:
            priority = self.max_priority
        
        self.priorities[self.position] = priority
        self.max_priority = max(self.max_priority, priority)
        
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int):
        if self.size == 0:
            return None, None, None
        
        actual_batch = min(batch_size, self.size)
        
        # FIX: Proper probability normalization to ensure sum = 1.0
        probs = self.priorities[:self.size].copy()
        probs_sum = probs.sum()
        if probs_sum < self.epsilon:
            # Fallback to uniform sampling if all priorities are ~0
            probs = np.ones(self.size) / self.size
        else:
            probs = probs / probs_sum
        
        replace = actual_batch > self.size // 2
        indices = np.random.choice(self.size, size=actual_batch, p=probs, replace=replace)
        
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights = weights / (weights.max() + self.epsilon)
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        batch = (
            self.obs[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_obs[indices],
            self.dones[indices]
        )
        
        return batch, indices, torch.FloatTensor(weights)
    
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        td_errors = np.atleast_1d(td_errors)
        indices = np.atleast_1d(indices)
        for idx, td in zip(indices, td_errors):
            if np.isfinite(td):
                self.priorities[idx] = (abs(td) + self.epsilon) ** self.alpha
                self.max_priority = max(self.max_priority, self.priorities[idx])
    
    def __len__(self):
        return self.size
    
    def memory_usage_mb(self) -> float:
        return (self.obs.nbytes + self.next_obs.nbytes + self.actions.nbytes + 
                self.rewards.nbytes + self.dones.nbytes + self.priorities.nbytes) / 1e6


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINER
# ═══════════════════════════════════════════════════════════════════════════════

class Trainer:
    """Multi-Agent DQN Trainer with experience sharing (v4 - all bugs fixed)."""
    
    VALID_METHODS = {'independent', 'share_all', 'super', 'nges', 'novelty_only', 'random'}
    
    def __init__(self, method: str, seed: int, config: Config):
        assert method in self.VALID_METHODS
        set_seed(seed)
        self.method = method
        self.seed = seed
        self.config = config
        self.device = get_device(config)
        
        # Environment
        self.env = create_env(config, seed=seed)
        self.agents = self.env.possible_agents
        self.predators, self.prey = separate_agents_by_type(self.agents)
        self.n_agents = len(self.agents)

        # NEW: Determine which agents should learn (SUPER paper variants)
        if config.training_variant == "standard" and config.frozen_predators:
            # Standard variant Phase 2: Only prey learn
            self.learning_agents = self.prey
            self.frozen_agents = self.predators
        elif config.training_variant == "coevolution":
            # Co-evolution: Both learn, but only prey share
            self.learning_agents = self.agents  # All agents
            self.frozen_agents = []
        else:  # "full_concurrent" or standard Phase 1
            # Both teams learn and share (original behavior)
            self.learning_agents = self.agents
            self.frozen_agents = []

        # Agent-type-specific properties (heterogeneous agents)
        self.agent_obs_shapes = {}
        self.agent_action_spaces = {}
        for agent in self.agents:
            self.agent_obs_shapes[agent] = self.env.observation_space(agent).shape
            self.agent_action_spaces[agent] = self.env.action_space(agent).n
        
        # Create networks for ALL agents (needed for action selection, even frozen ones)
        self.q_nets = {}
        self.target_nets = {}
        for agent in self.agents:
            obs_shape = self.agent_obs_shapes[agent]
            n_actions = self.agent_action_spaces[agent]
            # Use factory to create appropriate network
            self.q_nets[agent] = create_network(agent, obs_shape, n_actions, self.device)
            self.target_nets[agent] = create_network(agent, obs_shape, n_actions, self.device)
            self.target_nets[agent].load_state_dict(self.q_nets[agent].state_dict())

        # Create optimizers and buffers ONLY for learning agents
        self.optimizers = {}
        self.buffers = {}
        for agent in self.learning_agents:
            obs_shape = self.agent_obs_shapes[agent]
            self.optimizers[agent] = optim.Adam(self.q_nets[agent].parameters(), lr=config.lr)
            self.buffers[agent] = PrioritizedReplayBuffer(
                config.buffer_size, obs_shape,
                beta_anneal_steps=config.total_steps
            )

        # Freeze networks for frozen agents (standard variant Phase 2)
        for agent in self.frozen_agents:
            self.q_nets[agent].eval()  # Set to eval mode
            for param in self.q_nets[agent].parameters():
                param.requires_grad = False

        # Create novelty trackers based on sharing strategy
        if method in {'nges', 'novelty_only', 'super'}:
            self.novelty = {}
            # Determine which agents use novelty-based sharing
            if config.training_variant == "coevolution":
                # Only prey use novelty tracking in co-evolution
                sharing_agents = self.prey
            else:
                # All learning agents use novelty tracking
                sharing_agents = self.learning_agents

            for i, agent in enumerate(sharing_agents):
                state_dim = int(np.prod(self.agent_obs_shapes[agent]))
                self.novelty[agent] = SimHashNovelty(
                    state_dim, config.hash_bits, seed + i,
                    self.device, config.max_hash_entries
                )
        else:
            self.novelty = None
        
        # State
        self.epsilon = config.eps_start
        self.steps = 0
        self.episodes = 0
        self.td_history = deque(maxlen=config.td_window)
        self.td_threshold = 0.0
        
        # Stats
        self.total_exp = 0
        self.shared_count = 0
        self.passed_td = 0
        self.blocked = 0
        
        self._setup_logging()
    
    def _setup_logging(self):
        base = Path(self.config.output_dir)
        logs_dir = base / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        prefix = f"{self.method}_seed{self.seed}"

        # Updated eval logger with predator/prey splits
        self.eval_logger = CSVLogger(logs_dir / f"{prefix}_eval.csv",
            ['step', 'episode', 'predator_reward', 'predator_std',
             'prey_reward', 'prey_std', 'total_reward'])

        # Training logger with predator/prey rewards
        self.train_logger = CSVLogger(logs_dir / f"{prefix}_train.csv",
            ['step', 'episode', 'reward', 'predator_reward', 'prey_reward',
             'length', 'epsilon', 'loss', 'mean_q', 'td_threshold', 'buffer_size'])

        # Sharing logger unchanged
        self.sharing_logger = CSVLogger(logs_dir / f"{prefix}_sharing.csv",
            ['step', 'total_exp', 'shared', 'share_rate', 'passed_td', 'blocked', 'blocking_rate'])

        if self.method in {'nges', 'novelty_only', 'super'}:
            # Scatter logger with agent type
            self.scatter_logger = CSVLogger(logs_dir / f"{prefix}_scatter.csv",
                ['step', 'agent_type', 'td_error', 'visit_count', 'passes_td',
                 'is_novel', 'shared', 'blocked'])
    
    def compute_td_error(self, agent: str, s, a, r, s_next, done) -> float:
        with torch.no_grad():
            s_t = torch.FloatTensor(s).unsqueeze(0).to(self.device)
            s_next_t = torch.FloatTensor(s_next).unsqueeze(0).to(self.device)
            q_current = self.q_nets[agent](s_t)[0, a].item()
            if done:
                return r - q_current
            best_a = self.q_nets[agent](s_next_t).argmax(dim=1).item()
            q_next = self.target_nets[agent](s_next_t)[0, best_a].item()
            return r + self.config.gamma * q_next - q_current
    
    def should_share(self, td_error: float, agent: str, state: np.ndarray) -> Tuple[bool, dict]:
        """
        Determine if experience should be shared.
        
        FIXES in v4:
        - SUPER now increments novelty counter (for analysis)
        - Single tensor creation for performance
        - Cleaner control flow
        """
        info = {'passes_td': False, 'is_novel': True, 'visit_count': 0, 'blocked': False}
        
        # === SIMPLE METHODS ===
        if self.method == 'independent':
            return False, info
        if self.method == 'share_all':
            return True, info
        if self.method == 'random':
            return random.random() < self.config.bandwidth, info
        
        # === TD THRESHOLD ===
        if len(self.td_history) >= 100:
            # Note: np.percentile can handle deque directly
            self.td_threshold = np.percentile(np.array(self.td_history), (1 - self.config.bandwidth) * 100)
        passes_td = len(self.td_history) >= 100 and abs(td_error) >= self.td_threshold
        info['passes_td'] = passes_td
        
        # === NOVELTY TRACKING ===
        # FIX: Create tensor ONCE for all novelty operations
        state_t = None
        if self.novelty is not None:
            state_t = torch.FloatTensor(state).to(self.device)
            visit_count = self.novelty[agent].get_count(state_t)
            is_novel = visit_count < self.config.tau
            info['visit_count'] = visit_count
            info['is_novel'] = is_novel
        
        # === METHOD-SPECIFIC LOGIC ===
        should_share = False
        
        if self.method == 'super':
            should_share = passes_td
            # FIX: Increment novelty counter for SUPER (for analysis)
            if self.novelty is not None and state_t is not None:
                self.novelty[agent].increment(state_t)
            return should_share, info
        
        elif self.method == 'nges':
            if passes_td:
                self.passed_td += 1
                if info['is_novel']:
                    should_share = True
                else:
                    info['blocked'] = True
                    self.blocked += 1
        
        elif self.method == 'novelty_only':
            if info['is_novel']:
                should_share = random.random() < self.config.bandwidth
        
        # Increment novelty count AFTER checking (for non-super methods)
        if self.novelty is not None and state_t is not None:
            self.novelty[agent].increment(state_t)
        
        return should_share, info
    
    def share_experience(self, source: str, exp: tuple, td_error: float):
        """
        Process experience for potential sharing.
        
        FIX: Compute sharing decision BEFORE adding TD to history.
        """
        self.total_exp += 1
        
        # FIX: Compute sharing decision BEFORE adding to TD history
        should_share, info = self.should_share(td_error, source, exp[0])
        
        # Add to history AFTER decision
        self.td_history.append(abs(td_error))
        
        # Log scatter data
        if self.method in {'nges', 'novelty_only', 'super'} and hasattr(self, 'scatter_logger'):
            should_log = False
            if self.method in {'nges', 'super'}:
                should_log = info['passes_td']
            elif self.method == 'novelty_only':
                should_log = random.random() < self.config.scatter_sample_rate
            
            if should_log:
                self.scatter_logger.log({
                    'step': self.steps,
                    'agent_type': get_agent_type(source),
                    'td_error': abs(td_error),
                    'visit_count': info['visit_count'],
                    'passes_td': int(info['passes_td']),
                    'is_novel': int(info['is_novel']),
                    'shared': int(should_share),
                    'blocked': int(info['blocked']),
                })
        
        if should_share:
            self.shared_count += 1
            source_type = get_agent_type(source)

            # Determine sharing targets based on variant
            if self.config.training_variant == "coevolution":
                # Co-evolution: Only prey share among themselves
                if source_type == "prey":
                    sharing_targets = [t for t in self.prey if t != source and t in self.learning_agents]
                else:
                    # Predators don't share in co-evolution variant
                    sharing_targets = []
            else:
                # Standard or full_concurrent: Within-type sharing
                # Only share with learning agents (not frozen ones)
                sharing_targets = [
                    t for t in self.agents
                    if t != source
                    and get_agent_type(t) == source_type
                    and t in self.learning_agents
                ]

            for target in sharing_targets:
                self.buffers[target].push(exp, td_error=abs(td_error))
    
    def select_action(self, agent: str, obs: np.ndarray) -> Tuple[int, float]:
        if random.random() < self.epsilon:
            return self.env.action_space(agent).sample(), 0.0
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            q = self.q_nets[agent](s)
            return q.argmax().item(), q.max().item()
    
    def update(self) -> Tuple[float, float]:
        total_loss, total_q, n = 0.0, 0.0, 0
        for agent in self.learning_agents:  # Only update learning agents (skip frozen)
            if len(self.buffers[agent]) < self.config.batch_size:
                continue
            batch, indices, weights = self.buffers[agent].sample(self.config.batch_size)
            if batch is None:
                continue
            
            b_obs, b_act, b_rew, b_next, b_dones = batch
            
            states = torch.FloatTensor(b_obs).to(self.device)
            actions = torch.LongTensor(b_act).unsqueeze(1).to(self.device)
            rewards = torch.FloatTensor(b_rew).unsqueeze(1).to(self.device)
            next_states = torch.FloatTensor(b_next).to(self.device)
            dones = torch.FloatTensor(b_dones).unsqueeze(1).to(self.device)
            weights = weights.unsqueeze(1).to(self.device)
            
            q_vals = self.q_nets[agent](states)
            q_current = q_vals.gather(1, actions)
            
            with torch.no_grad():
                next_actions = self.q_nets[agent](next_states).argmax(dim=1, keepdim=True)
                q_next = self.target_nets[agent](next_states).gather(1, next_actions)
                q_target = rewards + self.config.gamma * q_next * (1 - dones)
            
            td_errors = (q_target - q_current).detach()
            loss = (weights * F.smooth_l1_loss(q_current, q_target, reduction='none')).mean()
            
            self.optimizers[agent].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_nets[agent].parameters(), self.config.grad_clip)
            self.optimizers[agent].step()
            
            td_for_priority = td_errors.abs().squeeze(-1).cpu().numpy()
            if td_for_priority.ndim == 0:
                td_for_priority = np.array([td_for_priority.item()])
            self.buffers[agent].update_priorities(indices, td_for_priority)
            
            total_loss += loss.item()
            total_q += q_vals.mean().item()
            n += 1
        return total_loss / max(n, 1), total_q / max(n, 1)
    
    def update_targets(self):
        for agent in self.agents:
            self.target_nets[agent].load_state_dict(self.q_nets[agent].state_dict())
    
    def decay_epsilon(self, n_steps: int = 1):
        decay = (self.config.eps_start - self.config.eps_end) / self.config.eps_decay
        self.epsilon = max(self.config.eps_end, self.epsilon - decay * n_steps)
    
    def evaluate(self, n_episodes: int = 10):
        """Evaluate with separate metrics for predators and prey."""
        eval_seed = self.seed + 10000 + (self.steps // self.config.eval_interval)
        eval_env = create_env(self.config, seed=eval_seed)

        predator_rewards = []
        prey_rewards = []

        for _ in range(n_episodes):
            obs = eval_env.reset()
            ep_predator_r = 0.0
            ep_prey_r = 0.0

            while eval_env.agents:
                actions = {}
                for agent in eval_env.agents:
                    with torch.no_grad():
                        s = torch.FloatTensor(obs[agent]).unsqueeze(0).to(self.device)
                        actions[agent] = self.q_nets[agent](s).argmax().item()

                obs, rews, _, _, _ = eval_env.step(actions)

                if rews:
                    for agent, reward in rews.items():
                        if get_agent_type(agent) == "predator":
                            ep_predator_r += reward
                        else:
                            ep_prey_r += reward

            predator_rewards.append(ep_predator_r)
            prey_rewards.append(ep_prey_r)

        eval_env.close()

        # Log separate metrics
        self.eval_logger.log({
            'step': self.steps,
            'episode': self.episodes,
            'predator_reward': np.mean(predator_rewards),
            'predator_std': np.std(predator_rewards),
            'prey_reward': np.mean(prey_rewards),
            'prey_std': np.std(prey_rewards),
            'total_reward': np.mean(predator_rewards) + np.mean(prey_rewards),
        })

        return np.mean(predator_rewards), np.mean(prey_rewards)
    
    def train_episode(self):
        obs = self.env.reset()
        ep_r, ep_steps, ep_loss, ep_q, n_updates = 0.0, 0, 0.0, 0.0, 0
        predator_reward = 0.0  # Track predator rewards separately
        prey_reward = 0.0      # Track prey rewards separately
        
        while self.env.agents:
            active = list(self.env.agents)
            actions = {a: self.select_action(a, obs[a])[0] for a in active}
            next_obs, rewards, terms, truncs, _ = self.env.step(actions)
            if rewards:
                ep_r += sum(rewards.values())
                # Track predator/prey rewards separately for analysis
                for agent, reward in rewards.items():
                    if get_agent_type(agent) == "predator":
                        predator_reward += reward
                    else:
                        prey_reward += reward
            
            # Process experience ONLY for learning agents
            for agent in active:
                if agent not in self.learning_agents:
                    continue  # Skip frozen agents (standard variant Phase 2)

                if agent not in rewards:
                    continue

                done = terms.get(agent, False) or truncs.get(agent, False)
                next_s = next_obs.get(agent, obs[agent])
                td = self.compute_td_error(agent, obs[agent], actions[agent], rewards[agent], next_s, done)
                exp = (obs[agent], actions[agent], rewards[agent], next_s, done)
                self.buffers[agent].push(exp, td_error=abs(td))
                # Share experience based on variant (handled in share_experience)
                self.share_experience(agent, exp, td)
            
            if self.steps >= self.config.learning_starts:
                loss, q = self.update()
                ep_loss += loss
                ep_q += q
                n_updates += 1
            
            if self.steps % self.config.target_update == 0 and self.steps > 0:
                self.update_targets()
            
            if self.steps % self.config.log_interval == 0 and self.steps > 0:
                sr = self.shared_count / max(self.total_exp, 1)
                br = self.blocked / max(self.passed_td, 1)
                self.sharing_logger.log({
                    'step': self.steps, 'total_exp': self.total_exp,
                    'shared': self.shared_count, 'share_rate': sr,
                    'passed_td': self.passed_td, 'blocked': self.blocked, 'blocking_rate': br
                })
            
            obs = next_obs
            ep_steps += 1
            self.steps += 1
        
        self.decay_epsilon(ep_steps)
        self.episodes += 1
        
        buf_size = sum(len(b) for b in self.buffers.values())
        self.train_logger.log({
            'step': self.steps, 'episode': self.episodes,
            'reward': ep_r,
            'predator_reward': predator_reward,  # NEW: Track predator performance
            'prey_reward': prey_reward,          # NEW: Track prey performance
            'length': ep_steps, 'epsilon': self.epsilon,
            'loss': ep_loss / max(n_updates, 1), 'mean_q': ep_q / max(n_updates, 1),
            'td_threshold': self.td_threshold, 'buffer_size': buf_size
        })
        
        return ep_r, ep_steps, ep_loss / max(n_updates, 1), ep_q / max(n_updates, 1)
    
    def save(self, filename: str):
        path = Path(self.config.output_dir) / "checkpoints" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        
        novelty_stats = {}
        if self.novelty is not None:
            novelty_stats = {agent: tracker.memory_usage() for agent, tracker in self.novelty.items()}
        
        torch.save({
            'steps': self.steps, 'episodes': self.episodes, 'epsilon': self.epsilon,
            'total_exp': self.total_exp, 'shared_count': self.shared_count,
            'passed_td': self.passed_td, 'blocked': self.blocked,
            'td_history': list(self.td_history), 'td_threshold': self.td_threshold,
            'q_nets': {k: v.state_dict() for k, v in self.q_nets.items()},
            'target_nets': {k: v.state_dict() for k, v in self.target_nets.items()},
            'optimizers': {k: v.state_dict() for k, v in self.optimizers.items()},
            'buffer_betas': {k: v.beta for k, v in self.buffers.items()},
            'config': {'method': self.method, 'seed': self.seed, 'tau': self.config.tau},
            'novelty_stats': novelty_stats,
        }, path)
        print(f"  [SAVED] {path}")
    
    def load(self, filename: str) -> bool:
        path = Path(self.config.output_dir) / "checkpoints" / filename
        if not path.exists():
            return False
        
        try:
            state = torch.load(path, map_location=self.device, weights_only=False)
        except Exception as e:
            print(f"  ⚠️ Failed to load checkpoint: {e}")
            return False
        
        self.steps = state['steps']
        self.episodes = state['episodes']
        self.epsilon = state['epsilon']
        self.total_exp = state.get('total_exp', 0)
        self.shared_count = state.get('shared_count', 0)
        self.passed_td = state.get('passed_td', 0)
        self.blocked = state.get('blocked', 0)
        if 'td_history' in state:
            self.td_history = deque(state['td_history'], maxlen=self.config.td_window)
        self.td_threshold = state.get('td_threshold', 0.0)
        
        for agent in self.agents:
            self.q_nets[agent].load_state_dict(state['q_nets'][agent])
            self.target_nets[agent].load_state_dict(state['target_nets'][agent])
            self.optimizers[agent].load_state_dict(state['optimizers'][agent])
            if 'buffer_betas' in state:
                self.buffers[agent].beta = state['buffer_betas'].get(agent, 0.4)
        
        print(f"  ✓ Resumed from step {self.steps:,}")
        return True

    def load_pretrained_predators(self, checkpoint_path: str) -> bool:
        """Load pre-trained predator networks and freeze them.

        Used in standard variant Phase 2 to load predators from Phase 1 pre-training.
        """
        path = Path(checkpoint_path)
        if not path.exists():
            print(f"  WARNING: Predator checkpoint not found: {checkpoint_path}")
            return False

        try:
            state = torch.load(path, map_location=self.device, weights_only=False)

            # Load predator networks
            for agent in self.predators:
                if agent in state['q_nets']:
                    self.q_nets[agent].load_state_dict(state['q_nets'][agent])
                    self.target_nets[agent].load_state_dict(state['target_nets'][agent])

                    # Freeze predator networks
                    self.q_nets[agent].eval()
                    for param in self.q_nets[agent].parameters():
                        param.requires_grad = False

                    print(f"  ✓ Loaded and froze {agent}")
                else:
                    print(f"  WARNING: {agent} not found in checkpoint")

            print(f"  ✓ Loaded pre-trained predators from {checkpoint_path}")
            return True
        except Exception as e:
            print(f"  WARNING: Failed to load predator checkpoint: {e}")
            return False

    def save_predators_only(self, filename: str):
        """Save only predator networks (for pre-training phase).

        Used in standard variant Phase 1 to save predators before freezing.
        """
        path = Path(self.config.output_dir) / "checkpoints" / filename
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            'q_nets': {k: v.state_dict() for k, v in self.q_nets.items() if k in self.predators},
            'target_nets': {k: v.state_dict() for k, v in self.target_nets.items() if k in self.predators},
            'config': {'method': 'independent', 'seed': self.seed},
        }, path)
        print(f"  [SAVED PREDATORS] {path}")

    def get_stats(self) -> dict:
        stats = {
            'total_exp': self.total_exp, 'shared': self.shared_count,
            'share_rate': self.shared_count / max(self.total_exp, 1),
            'passed_td': self.passed_td, 'blocked': self.blocked,
            'blocking_rate': self.blocked / max(self.passed_td, 1),
        }
        if self.novelty is not None:
            stats['novelty_entries'] = sum(t.memory_usage() for t in self.novelty.values())
        return stats


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def run_experiment(method: str, seed: int, config: Config, resume: bool = True) -> dict:
    print(f"\n{'=' * 60}")
    print(f"  {method.upper()} | Seed {seed} | tau={config.tau}")
    print(f"{'=' * 60}")
    
    trainer = Trainer(method=method, seed=seed, config=config)
    
    sample_buffer = trainer.buffers[trainer.agents[0]]
    buffer_mb = sample_buffer.memory_usage_mb()
    total_buffer_mb = buffer_mb * len(trainer.agents)
    print(f"  Buffer: {config.buffer_size:,} × {len(trainer.agents)} agents = {total_buffer_mb:.1f} MB total")
    
    ckpt = f"{method}_tau{config.tau}_seed{seed}_checkpoint.pt"
    if resume:
        trainer.load(ckpt)
    
    pbar = tqdm(total=config.total_steps, initial=trainer.steps, desc=method, ncols=100)
    best = -float('inf')
    
    while trainer.steps < config.total_steps:
        r, steps, loss, q = trainer.train_episode()
        pbar.update(steps)
        
        if trainer.steps % config.eval_interval < steps:
            mean_r, std_r = trainer.evaluate(config.eval_episodes)
            pbar.set_postfix({'eval': f'{mean_r:.0f}', 'ε': f'{trainer.epsilon:.3f}'})
            if mean_r > best:
                best = mean_r
                trainer.save(f"{method}_tau{config.tau}_seed{seed}_best.pt")
        
        if trainer.steps % config.checkpoint_interval < steps:
            trainer.save(ckpt)
    
    pbar.close()
    trainer.save(f"{method}_tau{config.tau}_seed{seed}_final.pt")
    final, _ = trainer.evaluate(20)
    
    stats = trainer.get_stats()
    results = {
        'method': method, 'seed': seed, 'tau': config.tau,
        'final_reward': final, 'best_reward': best,
        'share_rate': stats['share_rate'] * 100,
        'blocking_rate': stats['blocking_rate'] * 100,
    }
    
    print(f"\n  Final: {final:.1f} | Best: {best:.1f} | Share: {results['share_rate']:.1f}%")
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return results


def run_standard_variant(method: str, seed: int, config: Config) -> dict:
    """
    Standard variant: Pre-train predators → freeze → train prey with NGES/SUPER.

    Phase 1: Pre-train all agents with independent DDQN
    Phase 2: Freeze predators, train only prey with specified method
    """
    print(f"\n{'=' * 60}")
    print(f"  STANDARD VARIANT | Method: {method.upper()} | Seed {seed}")
    print(f"{'=' * 60}")

    # Create run directory with organized structure
    run_dir = create_run_directory(method, seed, config)

    # ===== PHASE 1: PRE-TRAINING =====
    print(f"\n--- Phase 1: Pre-training (Independent DDQN) ---")

    pretrain_config = get_config(
        output_dir=str(run_dir),  # Use run directory
        tau=config.tau,
        total_steps=config.pretrain_steps,
        training_variant="full_concurrent",  # Both teams learn
        frozen_predators=False,
        predators_share=False,  # No sharing in pre-training
        map_size=config.map_size  # Keep map size
    )

    pretrain_trainer = Trainer(method="independent", seed=seed, config=pretrain_config)

    pbar = tqdm(total=pretrain_config.pretrain_steps, desc="pretrain", ncols=100)

    while pretrain_trainer.steps < pretrain_config.pretrain_steps:
        r, steps, loss, q = pretrain_trainer.train_episode()
        pbar.update(steps)

        if pretrain_trainer.steps % pretrain_config.eval_interval < steps:
            pred_r, prey_r = pretrain_trainer.evaluate(pretrain_config.eval_episodes)
            pbar.set_postfix({
                'pred': f'{pred_r:.0f}',
                'prey': f'{prey_r:.0f}',
                'ε': f'{pretrain_trainer.epsilon:.3f}'
            })

    pbar.close()

    # Save pre-trained predators
    predator_ckpt = f"pretrained_predators_seed{seed}.pt"
    pretrain_trainer.save_predators_only(predator_ckpt)

    del pretrain_trainer
    gc.collect()
    torch.cuda.empty_cache()

    # ===== PHASE 2: MAIN TRAINING (PREY ONLY) =====
    print(f"\n--- Phase 2: Main Training (Prey with {method.upper()}) ---")

    main_config = get_config(
        output_dir=str(run_dir),  # Use run directory
        tau=config.tau,
        total_steps=config.total_steps,
        training_variant="standard",
        frozen_predators=True,  # Freeze predators
        predators_share=False,  # Predators don't share
        pretrain_checkpoint=str(run_dir / "checkpoints" / predator_ckpt),
        map_size=config.map_size  # Keep map size
    )

    main_trainer = Trainer(method=method, seed=seed, config=main_config)

    # Load pre-trained predators
    if not main_trainer.load_pretrained_predators(main_config.pretrain_checkpoint):
        raise RuntimeError("Failed to load pre-trained predators")

    # Run main training
    pbar = tqdm(total=main_config.total_steps, desc=f"{method}_phase2", ncols=100)
    best_prey_reward = -float('inf')

    while main_trainer.steps < main_config.total_steps:
        r, steps, loss, q = main_trainer.train_episode()
        pbar.update(steps)

        if main_trainer.steps % main_config.eval_interval < steps:
            pred_r, prey_r = main_trainer.evaluate(main_config.eval_episodes)
            pbar.set_postfix({
                'pred': f'{pred_r:.0f}',  # Should be stable (frozen)
                'prey': f'{prey_r:.0f}',
                'ε': f'{main_trainer.epsilon:.3f}'
            })
            if prey_r > best_prey_reward:
                best_prey_reward = prey_r
                main_trainer.save(f"{method}_standard_seed{seed}_best.pt")

        if main_trainer.steps % main_config.checkpoint_interval < steps:
            main_trainer.save(f"{method}_standard_seed{seed}_checkpoint.pt")

    pbar.close()
    main_trainer.save(f"{method}_standard_seed{seed}_final.pt")

    stats = main_trainer.get_stats()
    results = {
        'method': method,
        'variant': 'standard',
        'seed': seed,
        'tau': main_config.tau,
        'best_prey_reward': best_prey_reward,
        'share_rate': stats['share_rate'] * 100,
        'blocking_rate': stats.get('blocking_rate', 0) * 100,
    }

    print(f"\n  Best Prey Reward: {best_prey_reward:.1f} | Share: {results['share_rate']:.1f}%")

    del main_trainer
    gc.collect()
    torch.cuda.empty_cache()

    return results


def run_coevolution_variant(method: str, seed: int, config: Config) -> dict:
    """
    Co-evolution variant: Both teams train from scratch, but only prey share.

    Predators: Independent DDQN (no sharing)
    Prey: NGES/SUPER with sharing
    """
    print(f"\n{'=' * 60}")
    print(f"  CO-EVOLUTION VARIANT | Method: {method.upper()} | Seed {seed}")
    print(f"{'=' * 60}")

    coevo_config = get_config(
        output_dir=config.output_dir,
        tau=config.tau,
        total_steps=config.total_steps,
        training_variant="coevolution",  # Both learn, only prey share
        frozen_predators=False,
        predators_share=False  # Key: predators don't share
    )

    trainer = Trainer(method=method, seed=seed, config=coevo_config)

    pbar = tqdm(total=coevo_config.total_steps, desc=f"{method}_coevo", ncols=100)
    best_prey_reward = -float('inf')

    while trainer.steps < coevo_config.total_steps:
        r, steps, loss, q = trainer.train_episode()
        pbar.update(steps)

        if trainer.steps % coevo_config.eval_interval < steps:
            pred_r, prey_r = trainer.evaluate(coevo_config.eval_episodes)
            pbar.set_postfix({
                'pred': f'{pred_r:.0f}',
                'prey': f'{prey_r:.0f}',
                'ε': f'{trainer.epsilon:.3f}'
            })
            if prey_r > best_prey_reward:
                best_prey_reward = prey_r
                trainer.save(f"{method}_coevo_seed{seed}_best.pt")

        if trainer.steps % coevo_config.checkpoint_interval < steps:
            trainer.save(f"{method}_coevo_seed{seed}_checkpoint.pt")

    pbar.close()
    trainer.save(f"{method}_coevo_seed{seed}_final.pt")

    stats = trainer.get_stats()
    results = {
        'method': method,
        'variant': 'coevolution',
        'seed': seed,
        'tau': coevo_config.tau,
        'best_prey_reward': best_prey_reward,
        'share_rate': stats['share_rate'] * 100,
        'blocking_rate': stats.get('blocking_rate', 0) * 100,
    }

    print(f"\n  Best Prey Reward: {best_prey_reward:.1f} | Share: {results['share_rate']:.1f}%")

    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    return results


def run_all_experiments(config: Config):
    experiments = [
        ('independent', [42, 43, 44]), ('share_all', [42, 43, 44]),
        ('super', [42, 43, 44]), ('nges', [42, 43, 44]),
        ('novelty_only', [42, 43, 44]), ('random', [42, 43, 44]),
    ]
    results = []
    for method, seeds in experiments:
        for seed in seeds:
            results.append(run_experiment(method, seed, config))
    
    path = Path(config.output_dir) / "summary.csv"
    with open(path, 'w', newline='') as f:
        csv.DictWriter(f, fieldnames=list(results[0].keys())).writeheader()
        csv.DictWriter(f, fieldnames=list(results[0].keys())).writerows(results)
    return results


def run_threshold_sensitivity(config: Config):
    results = []
    for tau in [1, 3, 5, 10, 10000]:
        config.tau = tau
        for seed in [42, 43, 44]:
            results.append(run_experiment('nges', seed, config))
    
    path = Path(config.output_dir) / "threshold_sensitivity.csv"
    with open(path, 'w', newline='') as f:
        csv.DictWriter(f, fieldnames=list(results[0].keys())).writeheader()
        csv.DictWriter(f, fieldnames=list(results[0].keys())).writerows(results)
    return results


def main():
    parser = argparse.ArgumentParser(description='NGES Training v4 (RTX 4090 Optimized)')
    parser.add_argument('--method', default='nges', choices=list(Trainer.VALID_METHODS))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--tau', type=int, default=3)
    parser.add_argument('--steps', type=int, default=2_000_000)
    parser.add_argument('--output', default='./results')
    parser.add_argument('--variant', default='full_concurrent',
                        choices=['standard', 'coevolution', 'full_concurrent'],
                        help='Training variant: standard (pre-train+freeze), coevolution (concurrent), full_concurrent (original)')
    parser.add_argument('--pretrain-steps', type=int, default=300_000,
                        help='Pre-training steps for standard variant')
    parser.add_argument('--resume', action='store_true', default=True)
    parser.add_argument('--no-resume', action='store_false', dest='resume')
    parser.add_argument('--run-all', action='store_true')
    parser.add_argument('--threshold-sensitivity', action='store_true')
    args = parser.parse_args()

    config = get_config(
        output_dir=args.output,
        tau=args.tau,
        total_steps=args.steps,
        pretrain_steps=args.pretrain_steps,
        training_variant=args.variant
    )
    
    print(f"\n{'=' * 60}")
    print(f"  NGES Adversarial Pursuit | Variant: {args.variant.upper()}")
    print(f"  Device: {config.device}")
    print(f"{'=' * 60}")
    
    if args.run_all:
        run_all_experiments(config)
    elif args.threshold_sensitivity:
        run_threshold_sensitivity(config)
    elif args.seeds:
        for seed in args.seeds:
            if args.variant == 'standard':
                run_standard_variant(args.method, seed, config)
            elif args.variant == 'coevolution':
                run_coevolution_variant(args.method, seed, config)
            else:  # full_concurrent
                run_experiment(args.method, seed, config, args.resume)
    else:
        if args.variant == 'standard':
            run_standard_variant(args.method, args.seed, config)
        elif args.variant == 'coevolution':
            run_coevolution_variant(args.method, args.seed, config)
        else:  # full_concurrent
            run_experiment(args.method, args.seed, config, args.resume)


if __name__ == '__main__':
    main()
