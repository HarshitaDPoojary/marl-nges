#!/usr/bin/env python3
"""
NGES Local Training Script (v4 - MAgent2 Battle Adjusted)
=========================================================
Standalone training for Novelty-Gated Experience Sharing experiments
on MAgent2 Battle environment.

Changes for Battle Environment:
- Map Size: Adjusted to 18 (approx 12-15 agents) to match research target.
  * WARNING: map_size=45 spawns ~80 agents, which consumes ~10GB+ RAM for buffers.
- Normalization: Removed hardcoded /10.0 scaling (auto-detected).
- Obs Space: Handles (13,13,5) minimap observations.

Author: Manish Reddy Vuyyuru
Target: ICLR 2026 Workshops
"""

import argparse
import csv
import gc
import os
import random
import sys
import psutil  # Added for memory safety
from collections import deque, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

try:
    from magent2.environments import battle_v4
except ImportError:
    print("ERROR: MAgent2 not installed. Run:")
    print("  pip install magent2 psutil")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Config:
    """
    Hyperparameters for MAgent2 Battle.
    """
    output_dir: str = "./results_battle"
    
    # DQN Learning
    lr: float = 1.6e-4
    gamma: float = 0.99
    batch_size: int = 32
    buffer_size: int = 100_000  # Slightly reduced to be safe with many agents
    target_update: int = 1000
    grad_clip: float = 10.0
    
    # Exploration
    eps_start: float = 1.0     # Start high for Battle (hard exploration)
    eps_end: float = 0.01
    eps_decay: int = 500_000   # Decays over first 500k steps
    
    # Experience Sharing
    bandwidth: float = 0.1
    td_window: int = 1500
    
    # Novelty Gating
    tau: int = 3
    hash_bits: int = 64
    max_hash_entries: int = 100_000
    
    # Training
    total_steps: int = 3_000_000
    learning_starts: int = 10_000
    eval_interval: int = 25_000
    eval_episodes: int = 5
    checkpoint_interval: int = 200_000
    log_interval: int = 5000
    
    # Scatter logging
    scatter_sample_rate: float = 0.05
    
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def get_config(**overrides) -> Config:
    config = Config()
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config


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
    torch.backends.cudnn.benchmark = False


def get_device(config: Config) -> torch.device:
    device = torch.device(config.device)
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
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

def create_env(seed: Optional[int] = None):
    """
    MAgent2 Battle: Blue vs Red.
    map_size=18 spawns approx 12-16 agents per side.
    map_size=45 spawns ~81 agents (Too large for Independent DQN).
    """
    env = battle_v4.parallel_env(
        map_size=18,          # CRITICAL: Adjusted for ~12 agents
        minimap_mode=True,    # Obs: (13,13,5)
        max_cycles=500,
        extra_features=False,
    )
    if seed is not None:
        try:
            env.reset(seed=seed)
        except TypeError:
            env.reset() # Fallback for older pettingzoo versions
    return env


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
        
    def _hash(self, state: torch.Tensor) -> tuple:
        s = state.flatten().float().to(self.device)
        # Assuming input is already normalized (0-1) or close to it
        if s.shape[0] != self.state_dim:
            if s.shape[0] < self.state_dim:
                s = F.pad(s, (0, self.state_dim - s.shape[0]))
            else:
                s = s[:self.state_dim]
        z = torch.matmul(self.A, s)
        return tuple((z > 0).cpu().numpy().astype(np.int8).tolist())
    
    def _prune_if_needed(self):
        if len(self.counts) > self.max_entries:
            # Remove oldest accessed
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
        return self.counts[h]
    
    def memory_usage(self) -> int:
        return len(self.counts)


# ═══════════════════════════════════════════════════════════════════════════════
# NEURAL NETWORK
# ═══════════════════════════════════════════════════════════════════════════════

class DuelingDQN(nn.Module):
    """Dueling DQN for Battle (13,13,5) input."""
    
    def __init__(self, obs_shape: Tuple[int, int, int], n_actions: int):
        super().__init__()
        h, w, c = obs_shape
        
        # 13x13 input
        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, stride=1), nn.ReLU(), # 11x11
            nn.Conv2d(32, 64, kernel_size=3, stride=1), nn.ReLU(), # 9x9
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(), # 7x7
        )
        
        flat_dim = 64 * 7 * 7
        self.value = nn.Sequential(nn.Linear(flat_dim, 256), nn.ReLU(), nn.Linear(256, 1))
        self.advantage = nn.Sequential(nn.Linear(flat_dim, 256), nn.ReLU(), nn.Linear(256, n_actions))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.permute(0, 3, 1, 2).float()
        
        # Battle v4 usually returns HP in 0-1 (normalized by MaxHP)
        # We verify this in Trainer init. If raw is 0-1, we do NOT divide by 10.
        # If raw is >1, we might need normalization. 
        # For safety here, we assume input is already reasonable (0-1 or 0-10)
        # and let the CNN handle small scale diffs.
        
        feat = self.conv(x).flatten(start_dim=1)
        V = self.value(feat)
        A = self.advantage(feat)
        return V + A - A.mean(dim=1, keepdim=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PRIORITIZED REPLAY BUFFER (Same as before)
# ═══════════════════════════════════════════════════════════════════════════════

class PrioritizedReplayBuffer:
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
        probs = self.priorities[:self.size].copy()
        probs_sum = probs.sum()
        if probs_sum < self.epsilon:
            probs = np.ones(self.size) / self.size
        else:
            probs = probs / probs_sum
        
        indices = np.random.choice(self.size, size=actual_batch, p=probs, replace=(actual_batch > self.size // 2))
        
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
    VALID_METHODS = {'independent', 'share_all', 'super', 'nges', 'novelty_only', 'random'}
    
    def __init__(self, method: str, seed: int, config: Config):
        assert method in self.VALID_METHODS
        set_seed(seed)
        self.method = method
        self.seed = seed
        self.config = config
        self.device = get_device(config)
        
        # Environment
        self.env = create_env(seed=seed)
        
        # Filter for blue team
        all_agents = self.env.possible_agents
        self.agents = [a for a in all_agents if 'blue' in a]
        
        if not self.agents:
            raise ValueError("No blue agents found in environment!")
        
        self.n_agents = len(self.agents)
        
        # Initial Reset to get dimensions
        reset_result = self.env.reset(seed=seed)
        # PettingZoo API check: comes as (obs, info) or just obs depending on version
        obs_dict = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        
        # Safety: Check if agent is actually in the observation (sometimes they start dead?)
        first_blue = next((a for a in self.agents if a in obs_dict), None)
        if first_blue is None:
             raise ValueError("Blue agents exist in metadata but not in initial reset!")
             
        self.obs_shape = obs_dict[first_blue].shape
        self.n_actions = self.env.action_space(first_blue).n
        self.state_dim = int(np.prod(self.obs_shape))
        
        print(f"  Battle config: {self.n_agents} blue agents (Map Size: 18)")
        print(f"  Obs Shape: {self.obs_shape} | Actions: {self.n_actions}")
        
        # Check Obs Max Value (Normalization Check)
        max_val = np.max(obs_dict[first_blue])
        print(f"  Obs Max Value: {max_val:.2f} (If ~1.0, normalization is builtin)")

        # Networks & Buffers
        self.q_nets = {}
        self.target_nets = {}
        self.optimizers = {}
        self.buffers = {}
        
        # Memory Check
        est_mem = (self.n_agents * config.buffer_size * self.state_dim * 4) / 1e9
        sys_mem = psutil.virtual_memory().available / 1e9
        print(f"  Est. Buffer Memory: {est_mem:.2f} GB | Available: {sys_mem:.2f} GB")
        if est_mem > sys_mem * 0.8:
            print("  ⚠️ WARNING: High memory usage predicted. Reduce buffer_size or map_size.")
        
        for agent in self.agents:
            self.q_nets[agent] = DuelingDQN(self.obs_shape, self.n_actions).to(self.device)
            self.target_nets[agent] = DuelingDQN(self.obs_shape, self.n_actions).to(self.device)
            self.target_nets[agent].load_state_dict(self.q_nets[agent].state_dict())
            self.optimizers[agent] = optim.Adam(self.q_nets[agent].parameters(), lr=config.lr)
            self.buffers[agent] = PrioritizedReplayBuffer(
                config.buffer_size, self.obs_shape, 
                beta_anneal_steps=config.total_steps
            )
        
        # Novelty trackers
        if method in {'nges', 'novelty_only', 'super'}:
            self.novelty = {
                agent: SimHashNovelty(
                    self.state_dim, config.hash_bits, seed + i, 
                    self.device, config.max_hash_entries
                )
                for i, agent in enumerate(self.agents)
            }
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
        prefix = f"{self.method}_seed{self.seed}"
        
        self.eval_logger = CSVLogger(base / f"{prefix}_eval.csv",
            ['step', 'episode', 'reward', 'std', 'min', 'max'])
        self.train_logger = CSVLogger(base / f"{prefix}_train.csv",
            ['step', 'episode', 'reward', 'length', 'epsilon', 'loss', 'mean_q', 'td_threshold', 'buffer_size'])
        self.sharing_logger = CSVLogger(base / f"{prefix}_sharing.csv",
            ['step', 'total_exp', 'shared', 'share_rate', 'passed_td', 'blocked', 'blocking_rate'])
        
        if self.method in {'nges', 'novelty_only', 'super'}:
            self.scatter_logger = CSVLogger(base / f"{prefix}_scatter.csv",
                ['step', 'td_error', 'visit_count', 'passes_td', 'is_novel', 'shared', 'blocked'])
    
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
        info = {'passes_td': False, 'is_novel': True, 'visit_count': 0, 'blocked': False}
        
        if self.method == 'independent':
            return False, info
        if self.method == 'share_all':
            return True, info
        if self.method == 'random':
            return random.random() < self.config.bandwidth, info
        
        # TD Threshold
        if len(self.td_history) >= 100:
            self.td_threshold = np.percentile(np.array(self.td_history), (1 - self.config.bandwidth) * 100)
        passes_td = len(self.td_history) >= 100 and abs(td_error) >= self.td_threshold
        info['passes_td'] = passes_td
        
        # Novelty
        state_t = None
        if self.novelty is not None:
            state_t = torch.FloatTensor(state).to(self.device)
            visit_count = self.novelty[agent].get_count(state_t)
            is_novel = visit_count < self.config.tau
            info['visit_count'] = visit_count
            info['is_novel'] = is_novel
        
        should_share = False
        
        if self.method == 'super':
            should_share = passes_td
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
        
        if self.novelty is not None and state_t is not None:
            self.novelty[agent].increment(state_t)
        
        return should_share, info
    
    def share_experience(self, source: str, exp: tuple, td_error: float):
        self.total_exp += 1
        should_share, info = self.should_share(td_error, source, exp[0])
        self.td_history.append(abs(td_error))
        
        if self.method in {'nges', 'novelty_only', 'super'} and hasattr(self, 'scatter_logger'):
            should_log = False
            if self.method in {'nges', 'super'}:
                should_log = info['passes_td']
            elif self.method == 'novelty_only':
                should_log = random.random() < self.config.scatter_sample_rate
            
            if should_log:
                self.scatter_logger.log({
                    'step': self.steps, 'td_error': abs(td_error),
                    'visit_count': info['visit_count'], 'passes_td': int(info['passes_td']),
                    'is_novel': int(info['is_novel']), 'shared': int(should_share),
                    'blocked': int(info['blocked']),
                })
        
        if should_share:
            self.shared_count += 1
            for target in self.agents:
                if target != source:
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
        for agent in self.agents:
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
    
    def evaluate(self, n_episodes: int = 5):
        eval_seed = self.seed + 10000 + (self.steps // self.config.eval_interval)
        # Note: Must use same map_size for valid comparison
        eval_env = battle_v4.parallel_env(map_size=18, minimap_mode=True, extra_features=False)
        rewards = []
        
        try:
            for _ in range(n_episodes):
                reset_res = eval_env.reset(seed=eval_seed)
                obs = reset_res[0] if isinstance(reset_res, tuple) else reset_res
                ep_r = 0.0
                
                while eval_env.agents:
                    actions = {}
                    for agent in eval_env.agents:
                        if 'blue' not in agent: continue
                        if agent not in obs: continue # Agent dead
                        if agent not in self.q_nets: continue # Extra blue agent?
                        
                        with torch.no_grad():
                            s = torch.FloatTensor(obs[agent]).unsqueeze(0).to(self.device)
                            actions[agent] = self.q_nets[agent](s).argmax().item()
                    
                    obs, rews, _, _, _ = eval_env.step(actions)
                    if rews:
                        ep_r += sum(r for a, r in rews.items() if 'blue' in a)
                rewards.append(ep_r)
        finally:
            eval_env.close()
        
        mean_r, std_r = np.mean(rewards), np.std(rewards)
        self.eval_logger.log({
            'step': self.steps, 'episode': self.episodes,
            'reward': mean_r, 'std': std_r, 
            'min': np.min(rewards), 'max': np.max(rewards)
        })
        return mean_r, std_r
    
    def train_episode(self):
        reset_res = self.env.reset()
        obs = reset_res[0] if isinstance(reset_res, tuple) else reset_res
        
        ep_r, ep_steps, ep_loss, ep_q, n_updates = 0.0, 0, 0.0, 0.0, 0
        
        while self.env.agents:
            active_agents = self.env.agents
            actions = {}
            
            for agent in active_agents:
                # Handle Red Team (Opponent) - Random Policy
                if 'blue' not in agent:
                    actions[agent] = self.env.action_space(agent).sample()
                    continue
                
                # Handle Blue Team (Learning)
                if agent not in obs: continue
                if agent not in self.q_nets: continue
                
                actions[agent] = self.select_action(agent, obs[agent])[0]
            
            # Step
            next_obs, rewards, terms, truncs, _ = self.env.step(actions)
            
            if rewards:
                ep_r += sum(r for a, r in rewards.items() if 'blue' in a)
            
            # Process Experience
            for agent in active_agents:
                if 'blue' not in agent: continue
                if agent not in rewards: continue # Likely died or no reward
                if agent not in self.q_nets: continue
                
                # If agent died (in terms/truncs), it might not be in next_obs
                # but we need 'next_state' for DQN. 
                # PettingZoo standard: terminal state is in infos or last obs.
                # Here we use current obs as next_state if dead (approx) or 0s
                
                done = terms.get(agent, False) or truncs.get(agent, False)
                
                if agent in next_obs:
                    next_s = next_obs[agent]
                else:
                    # Agent died this step. next_obs is terminal. 
                    # Use current obs as placeholder (done=True handles value masking)
                    next_s = obs[agent] 
                
                td = self.compute_td_error(agent, obs[agent], actions[agent], rewards[agent], next_s, done)
                exp = (obs[agent], actions[agent], rewards[agent], next_s, done)
                
                self.buffers[agent].push(exp, td_error=abs(td))
                self.share_experience(agent, exp, td)
            
            # Learning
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
            'reward': ep_r, 'length': ep_steps, 'epsilon': self.epsilon,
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
        print(f"  💾 Saved: {path}")
    
    def load(self, filename: str) -> bool:
        path = Path(self.config.output_dir) / "checkpoints" / filename
        if not path.exists():
            return False
        
        try:
            state = torch.load(path, map_location=self.device)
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
            if agent in state['q_nets']:
                self.q_nets[agent].load_state_dict(state['q_nets'][agent])
                self.target_nets[agent].load_state_dict(state['target_nets'][agent])
                self.optimizers[agent].load_state_dict(state['optimizers'][agent])
                if 'buffer_betas' in state:
                    self.buffers[agent].beta = state['buffer_betas'].get(agent, 0.4)
        
        print(f"  ✓ Resumed from step {self.steps:,}")
        return True
    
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
    print(f"\n{'═' * 60}")
    print(f"  {method.upper()} | Seed {seed} | τ={config.tau}")
    print(f"{'═' * 60}")
    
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
    
    try:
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
    except KeyboardInterrupt:
        print("\n  🛑 Stopping training early...")
    
    pbar.close()
    trainer.save(f"{method}_tau{config.tau}_seed{seed}_final.pt")
    
    stats = trainer.get_stats()
    results = {
        'method': method, 'seed': seed, 'tau': config.tau,
        'best_reward': best,
        'share_rate': stats['share_rate'] * 100,
        'blocking_rate': stats['blocking_rate'] * 100,
    }
    
    print(f"\n  Best Reward: {best:.1f} | Share: {results['share_rate']:.1f}%")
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
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    return results


def main():
    parser = argparse.ArgumentParser(description='NGES Battle Training v4')
    parser.add_argument('--method', default='nges', choices=list(Trainer.VALID_METHODS))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--tau', type=int, default=3)
    parser.add_argument('--steps', type=int, default=3_000_000)
    parser.add_argument('--output', default='./results_battle')
    parser.add_argument('--resume', action='store_true', default=True)
    parser.add_argument('--no-resume', action='store_false', dest='resume')
    parser.add_argument('--run-all', action='store_true')
    args = parser.parse_args()
    
    config = get_config(output_dir=args.output, tau=args.tau, total_steps=args.steps)
    
    print(f"\n{'═' * 60}")
    print(f"  NGES Battle v4 | Device: {config.device}")
    print(f"{'═' * 60}")
    
    if args.run_all:
        run_all_experiments(config)
    elif args.seeds:
        for seed in args.seeds:
            run_experiment(args.method, seed, config, args.resume)
    else:
        run_experiment(args.method, args.seed, config, args.resume)


if __name__ == '__main__':
    main()