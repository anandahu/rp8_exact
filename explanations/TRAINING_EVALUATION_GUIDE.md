# Training & Evaluation Guide
## Complete Training Pipeline and Evaluation Methodology

**Document Purpose:** Comprehensive guide to training process, hyperparameters, evaluation metrics  
**Covers:** Training pipeline, hyperparameter selection, evaluation methodology, results interpretation

---

## Table of Contents

1. [Training Pipeline Overview](#1-training-pipeline-overview)
2. [Hyperparameter Selection & Justification](#2-hyperparameter-selection--justification)
3. [Training Process Details](#3-training-process-details)
4. [Evaluation Methodology](#4-evaluation-methodology)
5. [Results Interpretation](#5-results-interpretation)
6. [Debugging & Troubleshooting](#6-debugging--troubleshooting)

---

## 1. Training Pipeline Overview

### 1.1 Complete Training Flow

**File:** `main_paper_exact.py`

**High-Level Pipeline:**
```
Initialize Environment & Agent
    ↓
For each seed [100, 200, 300]:
    ↓
    Training Phase (2000 episodes):
    - Explore & Collect Experience
    - Learn from Replay Buffer
    - Update Networks (Actor+Critic)
    - Track Metrics (Reward, Power, Delay)
    - Check Refresh Threshold
    ↓
    Testing Phase (200 episodes):
    - Deterministic Policy (argmax)
    - Evaluate Performance
    - Collect Test Metrics
    ↓
    Save Model & Results
    ↓
Aggregate Multi-Seed Statistics
```

### 1.2 Training Phase (2000 Episodes × 200 Steps)

**Total Steps per Seed:** 2000 × 200 = 400,000 steps

**Per Episode:**
```python
for episode in range(2000):
    # 1. Reset environment
    states = env.reset()  # Random node positions, min power
    episode_reward = 0
    
    for step in range(200):
        # 2. Choose actions (exploration)
        coord_signals = agent.get_coordination_signals(states)
        actions = agent.choose_actions(states, coord_signals, explore=True)
        
        # 3. Environment step
        next_states, rewards, done, info = env.step(actions)
        
        # 4. Store transition
        agent.replay_buffer.push(states, actions, rewards, next_states, done)
        
        # 5. Learn (if buffer has enough samples)
        if len(agent.replay_buffer) >= 64:
            agent.learn(batch_size=64)
        
        # 6. Update
        states = next_states
        episode_reward += rewards.mean()
    
    # 7. Log metrics
    avg_100 = np.mean(episode_rewards[-100:])
    print(f"Episode {episode}: Reward={episode_reward:.2f}, Avg100={avg_100:.2f}")
    
    # 8. Check refresh threshold
    if avg_100 >= 200:
        agent.refresh_networks()
```

### 1.3 Testing Phase (200 Episodes)

**Purpose:** Evaluate learned policy without exploration

```python
for test_episode in range(200):
    states = env.reset()
    episode_reward = 0
    aggregative_scores = []
    
    for step in range(200):
        # Deterministic actions (no exploration)
        actions = agent.choose_actions(states, explore=False)
        
        next_states, rewards, done, info = env.step(actions)
        
        # Track aggregative indicator
        aggregative = info['power'] + info['delay']
        aggregative_scores.append(aggregative)
        
        states = next_states
        episode_reward += rewards.mean()
    
    # Record statistics
    test_results.append({
        'reward': episode_reward,
        'aggregative_mean': np.mean(aggregative_scores),
        'aggregative_std': np.std(aggregative_scores)
    })
```

---

## 2. Hyperparameter Selection & Justification

### 2.1 Learning Rates

**Actor Learning Rate: 0.001**
```python
actor_lr = 0.001
```

**Why 0.001?**
- Actor controls policy directly → needs slow, stable updates
- Too high (>0.01): Policy oscillates, unstable behavior
- Too low (<0.0001): Convergence too slow (>5000 episodes)
- 0.001: Sweet spot from paper's experiments

**Critic Learning Rate: 0.01 (10× higher!)**
```python
critic_lr = 0.01
```

**Why 10× Higher?**
- Critics learn value functions → can update faster
- Need accurate Q-values to guide actor updates
- Faster critic learning → better policy gradients
- Paper found 10:1 ratio critical for convergence

**Learning Rate Schedule:**
- No decay in paper
- Constant throughout 2000 episodes
- Works because: (1) Replay buffer, (2) Soft target updates

### 2.2 Discount Factor γ

**Value: 0.99**
```python
gamma = 0.99
```

**Interpretation:**
- Reward 100 steps ahead valued at: 0.99^100 ≈ 0.37 (37%)
- Reward 200 steps ahead valued at: 0.99^200 ≈ 0.13 (13%)

**Why 0.99 (High)?**
- WMN optimization requires long-term planning
- Power decision now affects network 100+ steps later
- Too low (0.9): Myopic, ignores future topology
- Too high (0.999): Training instability

### 2.3 Soft Update Rate τ

**Value: 0.01**
```python
tau = 0.01
```

**Target Update Rule:**
```
θ'_target ← 0.01 × θ_online + 0.99 × θ'_target
```

**Effect:**
- Target networks change slowly (1% per update)
- Takes ~100 updates for 63% convergence
- Stabilizes learning (prevents moving targets)

### 2.4 Batch Size

**Value: 64**
```python
batch_size = 64
```

**Trade-offs:**
- Larger (128): More stable gradients, slower per-update
- Smaller (32): Faster updates, noisier gradients
- 64: Balance between stability and speed

### 2.5 Replay Buffer Capacity

**Value: 100,000**
```python
buffer_capacity = 100000
```

**Calculation:**
- Per episode: 200 transitions
- Buffer holds: 100,000 / 200 = 500 episodes
- At 2000 episodes: Uses last 500 (25% of training)

### 2.6 Episode Count

**Training: 2000 Episodes**
- Convergence typically by episode ~1500
- Extra 500 episodes for stability
- Total: 400,000 steps (sufficient for complex policy)

**Testing: 200 Episodes**
- Statistical significance (mean ± std)
- Evaluate stability across random initializations
- Paper's standard evaluation protocol

---

## 3. Training Process Details

### 3.1 Warmup Period

**Minimum Buffer Size: 64 (1 batch)**

```python
if len(replay_buffer) < batch_size:
    continue  # Don't learn yet, just collect experience
```

**Warmup Steps:** ~64 steps (random actions)
- Ensures diverse initial experiences
- Prevents learning from very limited data

### 3.2 Learning Frequency

**Every Step:**
```python
for step in range(200):
    # ... take action ...
    agent.learn()  # Learn every step
```

**Why Every Step?**
- Maximizes sample efficiency
- 200 learning updates per episode
- 400,000 total learning updates across 2000 episodes

**Alternative:** Learn every N steps (less common in MADDPG)

### 3.3 Refresh Mechanism

**Threshold: Average Reward ≥ 200**

```python
avg_reward_100 = np.mean(rewards[-100:])
if avg_reward_100 >= 200:
    agent.refresh_networks()
    print(f"Refreshed at episode {episode}")
```

**What Refresh Does:**
- Reset target networks to current networks
- Clear replay buffer (optional)
- Restart exploration from current policy

**Purpose:**
- Escape local optima
- Adapt to changing environment dynamics
- Paper's method for continued improvement

**Typical Refreshes:** 0-3 times in 2000 episodes

---

## 4. Evaluation Methodology

### 4.1 Metrics Tracked

**Per Episode:**
| Metric | Formula | Typical Range | Goal |
|--------|---------|---------------|------|
| **Episode Reward** | Σ rewards over 200 steps | -2000 to -600 | Maximize (less negative) |
| **Total Power** | Σ all node powers (dBm) | 800-900 | Minimize |
| **Average Delay** | Mean delay across nodes (ms) | 0.3-0.5 | Minimize |
| **Aggregative Indicator** | Power + Delay | 800-900 | Minimize |

### 4.2 Training Metrics

**Logged Every Episode:**
```python
train_metrics = {
    'episode': episode,
    'reward': episode_reward,
    'avg_reward_100': avg_100,
    'total_power': total_power,
    'avg_delay': avg_delay,
    'aggregative': aggregative,
    'refresh_count': refresh_count
}
```

**Saved to:** `results/seed_XXX/train_metrics.csv`

### 4.3 Test Metrics

**Logged Every Test Episode:**
```python
test_metrics = {
    'episode': test_episode,
    'reward': episode_reward,
    'aggregative_mean': agg_mean,
    'aggregative_std': agg_std,
    'power': total_power,
    'delay': avg_delay
}
```

**Saved to:** `results/seed_XXX/test_metrics.csv`

### 4.4 Multi-Seed Aggregation

**Across 3 Seeds [100, 200, 300]:**
```python
stats = {
    'train_reward_mean': mean([seed_100, seed_200, seed_300]),
    'train_reward_std': std([seed_100, seed_200, seed_300]),
    'test_aggregative_mean': mean([...]),
    'test_aggregative_std': std([...])
}
```

**Statistical Validity:**
- Report: Mean ± Std across seeds
- Shows algorithm robustness
- Standard in MARL research

---

## 5. Results Interpretation

### 5.1 Expected Training Curves

**Reward Curve Should Show:**
```
Episodes 0-500: Exploration phase
  - Reward: -2000 to -1500
  - Lots of variance
  - Learning basic power control

Episodes 500-1500: Improvement phase
  - Reward: -1500 to -800
  - Steady improvement
  - Learning coordination

Episodes 1500-2000: Convergence phase
  - Reward: -800 to -600
  - Low variance
  - Fine-tuning policy
```

### 5.2 Power vs Delay Tradeoff

**Optimal Behavior:**
- Not all nodes at max power (wastes energy)
- Not all nodes at min power (high delay)
- Learned balance: ~820-850 dBm total

**Power Distribution After Training:**
```
Node 0: 82-85 dBm
Node 1: 81-84 dBm
Node 7: 75-78 dBm (closest to router, needs least)
Node 4: 88-92 dBm (farthest, needs most)
...
```

### 5.3 Convergence Indicators

**Algorithm has converged when:**
1. Reward plateau (last 100 episodes similar)
2. Low variance in test episodes
3. Stable aggregative indicator
4. Power levels don't oscillate

**Non-Convergence Signs:**
- Reward still increasing at episode 2000
- High variance in test metrics
- Power levels oscillating episode-to-episode

### 5.4 Comparison with Paper Results

**Paper Figure 4 Results:**
- Final training reward: ~-700
- Test aggregative indicator: ~0.6
- Convergence: Around episode 1500

**Our Implementation Should Match:**
- Within 10% (reward -630 to -770)
- Test aggregative: 0.5-0.7
- Similar convergence episode

**If Significantly Different:**
- Check hyperparameters match
- Verify environment implementation
- Ensure LSTM critics if going for 100% match

---

## 6. Debugging & Troubleshooting

### 6.1 Common Issues

**Issue: Reward Not Improving**

Symptoms: Reward stays around -1800 for all episodes

Possible Causes:
- Learning rate too low (change 0.001 → 0.01 for testing)
- Replay buffer too small
- Coordination signals not working

Debug:
```python
# Check if networks are updating
print(f"Actor params before: {list(actor.parameters())[0][0]}")
agent.learn()
print(f"Actor params after: {list(actor.parameters())[0][0]}")
# Should be different
```

**Issue: Training Unstable**

Symptoms: Reward oscillates wildly, never converges

Possible Causes:
- Learning rate too high
- Batch size too small
- γ too high

Solutions:
- Reduce actor_lr to 0.0005
- Increase batch_size to 128
- Reduce γ to 0.95

**Issue: Out of Memory**

Symptoms: CUDA out of memory error

Solutions:
- Reduce batch_size: 64 → 32
- Reduce buffer capacity: 100k → 50k
- Use CPU instead: `device='cpu'`

### 6.2 Validation Checks

**Before Training:**
```python
# 1. Check environment
states = env.reset()
assert states.shape == (10, 4)

# 2. Check agent
actions = agent.choose_actions(states)
assert len(actions) == 10

# 3. Check learning
agent.learn()  # Should not error
```

**During Training:**
```python
# Monitor key metrics every 100 episodes
if episode % 100 == 0:
    print(f"Avg reward: {avg_100:.2f}")
    print(f"Buffer size: {len(replay_buffer)}")
    print(f"Actor grad norm: {grad_norm}")
```

---

**END OF TRAINING_EVALUATION_GUIDE.md**

For complete function references and advanced concepts, see:
- `FUNCTION_REFERENCE.md`
- `ADVANCED_CONCEPTS.md`
