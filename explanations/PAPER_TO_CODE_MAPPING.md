# RP8 Paper to Code Implementation Mapping

**UPDATED:** Now references the paper-exact implementation (`main_paper_exact.py` + `wmn_env_paper.py`)

This document maps each component from the RP8 research paper (Section 5) to its exact implementation in the codebase.

---

## Implementation Files

| Paper Section | Paper-Exact File | Original File (Reference) |
|---------------|------------------|---------------------------|
| Section 5 (Experiments) | ✅ **`main_paper_exact.py`** | `main_original.py` |
| Environment (Table 1) | ✅ **`wmn_env_paper.py`** | `wmn_env.py` |
| MADDPG Algorithm | `self_maddpg.py` | (same) |
| Actor-Critic Networks | `actor_critic.py` | (same) |

**Use [`main_paper_exact.py`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py) for exact paper reproduction!**

---

## 1. Experimental Setup (Section 5.1, Table 1)

### Hyperparameters - 100% Match ✅

| Paper Parameter | Table 1 Value | Code Location | ✓ |
|-----------------|---------------|---------------|---|
| **N** (Episodes) | 2000 | [`main_paper_exact.py:26`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L26) | ✅ |
| **T** (Steps) | 200 | [`main_paper_exact.py:27`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L27) | ✅ |
| **γ** (Discount) | 0.99 | [`main_paper_exact.py:28`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L28) | ✅ |
| **Actor LR** | 0.001 | [`main_paper_exact.py:32`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L32) | ✅ |
| **Critic LR** | 0.01 | [`main_paper_exact.py:33`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L33) | ✅ |
| **ΔS** | 0.2 dBm | [`wmn_env_paper.py:32`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L32) | ✅ |
| **Nodes (n)** | 10 | [`wmn_env_paper.py:20`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L20) | ✅ |
| **Backoff Exp** | 4 | [`wmn_env_paper.py:37`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L37) | ✅ |
| **Frame Size** | 200 bits | [`wmn_env_paper.py:35`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L35) | ✅ |
| **Channel Rate** | 54 Mbps | [`wmn_env_paper.py:34`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L34) | ✅ |
| **SIFS** | 28 μs | [`wmn_env_paper.py:40`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L40) | ✅ |
| **DIFS** | 128 μs | [`wmn_env_paper.py:41`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L41) | ✅ |
| **ACK** | 50 μs |[`wmn_env_paper.py:42`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L42) | ✅ |
| **δ** | 1.5 μs | [`wmn_env_paper.py:43`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L43) | ✅ |
| **ζ** | 0.01 | [`wmn_env_paper.py:46`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L46) | ✅ |
| **Random Seeds** | [100,200,300] | [`main_paper_exact.py:37`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L37) | ✅ |
| **Refresh Threshold** | 200 | [`main_paper_exact.py:36`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L36) | ✅ |

---

## 2. MDP Formulation

### 2.1 State Space (S)

| Paper Specification | Paper-Exact Code | File Location |
|---------------------|------------------|---------------|
| **Grid Size** | 50m × 50m | [`wmn_env_paper.py:21`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L21) |
| **State Definition** | 4D: `[Power(dBm), Delay(ms), Interference(dBm), SINR(dB)]` | [`wmn_env_paper.py:48-49`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L48-L49) |
| **Power Scale** | dBm (80-97) | [`wmn_env_paper.py:28-30`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L28-L30) |
| **Get State** | `get_full_state()` | [`wmn_env_paper.py:91-102`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L91-L102) |

---

### 2.2 Action Space (A)

| Paper Specification | Paper-Exact Code | File Location |
|---------------------|------------------|---------------|
| **Action 0:** Increase by ΔS (0.2 dBm) | `new_power = min(power + DELTA_S_DBM, MAX_POWER_DBM)` | [`wmn_env_paper.py:292`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L292) |
| **Action 1:** Decrease by ΔS (0.2 dBm) | `new_power = max(power - DELTA_S_DBM, MIN_POWER_DBM[i])` | [`wmn_env_paper.py:294`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L294) |
| **Action 2:** Keep unchanged | `new_power = power` | [`wmn_env_paper.py:296`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L296) |

**Match: 100%** ✅

---

### 2.3 Reward Function (R)

| Paper Component | Paper-Exact Code | File Location |
|-----------------|------------------|---------------|
| **Aggregative Indicator** | Power + Delay | [`wmn_env_paper.py:320`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L320) |
| **Total Power** | `powers_dbm.sum()` | [`wmn_env_paper.py:314`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L314) |
| **Average Delay** | `delays_ms.mean()` | [`wmn_env_paper.py:317`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L317) |
| **Reward** | `-aggregative_indicator / 100` | [`wmn_env_paper.py:325`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L325) |

**Paper's Metric:** Aggregative = Total_Power + Average_Delay (minimize)

---

### 2.4 Delay Model (**NEW: Equation 4 Implemented!** ✅)

| Paper Component | Paper-Exact Code | File Location |
|-----------------|------------------|---------------|
| **Backoff Mechanism (Eq. 4)** | Full implementation | [`wmn_env_paper.py:153-174`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L153-L174) |
| **Failure Probability** | `P_f = (1 - ζ)^N_g` | [`wmn_env_paper.py:182-192`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L182-L192) |
| **Frame Transmission Time** | `T_f = FRAME_SIZE / CHANNEL_RATE` | [`wmn_env_paper.py:156`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L156) |
| **Backoff Time** | `T_s = avg_slots * slot_time` | [`wmn_env_paper.py:159-161`](file:///c:/Users/ASUS/Downloads/RP8/environment/wmn_env_paper.py#L159-L161) |

**Paper's Equation 4:**
```
T_p = Σ(P_f)^i(1-P_f)[i·T_f + T_s] + (P_f)^4·4T_f
```

**Code (100% Match):**
```python
for i in range(BACKOFF_EXPONENT):
    retry_delay = (P_f**i) * (1 - P_f) * (i * T_f + T_s)
    total_delay += retry_delay
total_delay += (P_f**BACKOFF_EXPONENT) * BACKOFF_EXPONENT * T_f
```

---

## 3. Self-Coordinated MADDPG Algorithm

### 3.1 Algorithm Structure

| Paper Component | Code Implementation | File Location |
|-----------------|---------------------|---------------|
| **N Actors** | `self.actors = [ActorNetwork() ...]` | [`self_maddpg.py:38`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L38) |
| **N Critics** | `self.critics = [CriticNetwork() ...]` | [`self_maddpg.py:39`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L39) |
| **Target Networks** | Soft-updated | [`self_maddpg.py:43-48`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L43-L48) |
| **Coordination Signals** | 4 modes | [`self_maddpg.py:70-96`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/self_maddpg.py#L70-L96) |

---

### 3.2 Actor Network

| Component | Implementation | File |
|-----------|----------------|------|
| **Input** | State (4D) + Coordination signal | [`actor_critic.py:18`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L18) |
| **Architecture** | FC(128) → ReLU → FC(128) → ReLU → FC(3) → Softmax | [`actor_critic.py:14-16`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L14-L16) |
| **Output** | Action probabilities (3 classes) | [`actor_critic.py:26`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L26) |

---

### 3.3 Critic Network

| Component | Implementation | File |
|-----------|----------------|------|
| **Input** | All states + All actions | [`actor_critic.py:46`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L46) |
| **Centralized** | Uses global information | [`actor_critic.py:48`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L48) |
| **Output** | Q-value (scalar) | [`actor_critic.py:51`](file:///c:/Users/ASUS/Downloads/RP8/marl_agents/actor_critic.py#L51) |

---

## 4. Training Procedure (Section 5)

### 4.1 Main Training Loop

| Paper Step | Paper-Exact Code | File Location |
|------------|------------------|---------------|
| **2000 Episodes** | `for episode in range(1, 2001)` | [`main_paper_exact.py:119`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L119) |
| **200 Steps** | `for step in range(T_MAX_STEPS)` | [`main_paper_exact.py:125`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L125) |
| **Reset Environment** | `env.reset()` | [`main_paper_exact.py:120`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L120) |
| **Choose Actions** | `agent.choose_actions(states)` | [`main_paper_exact.py:129`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L129) |
| **Environment Step** | `env.step(actions)` | [`main_paper_exact.py:132`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L132) |
| **Store Transition** | `buffer.push(...)` | [`main_paper_exact.py:135`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L135) |
| **Learn** | `agent.learn(BATCH_SIZE)` | [`main_paper_exact.py:139`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L139) |
| **Refresh Mechanism** | Check reward ≥ 200 | [`main_paper_exact.py:156-162`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L156-L162) |

---

### 4.2 Testing Phase

| Paper Requirement | Paper-Exact Code | File Location |
|-------------------|------------------|---------------|
| **Deterministic Policy** | `actor.eval()` | [`main_paper_exact.py:187`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L187) |
| **Greedy Actions** | `torch.argmax(probs)` | [`main_paper_exact.py:199`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L199) |
| **Test Episodes** | 200 episodes | [`main_paper_exact.py:173`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L173) |
| **Aggregative Indicator** | Power + Delay tracked | [`main_paper_exact.py:219`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L219) |

---

## 5. Three-Seed Experiments

| Paper Requirement | Paper-Exact Code | File Location |
|-------------------|------------------|---------------|
| **Seeds: [100, 200, 300]** | Exact match | [`main_paper_exact.py:37`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L37) |
| **Loop Over Seeds** | `for seed in [100, 200, 300]` | [`main_paper_exact.py:347`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L347) |
| **Set Seed** | `set_seeds(seed)` | [`main_paper_exact.py:57-62`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L57-L62) |
| **Separate Results** | `results/seed_XXX/` | [`main_paper_exact.py:72`](file:///c:/Users/ASUS/Downloads/RP8/main_paper_exact.py#L72) |

---

## 6. Complete File Mapping

| Paper Section | Paper-Exact File | Purpose | Match |
|---------------|------------------|---------|-------|
| **Table 1 (All Parameters)** | `main_paper_exact.py` + `wmn_env_paper.py` | Exact experimental setup | ✅ 100% |
| **Equation 4 (Backoff)** | `wmn_env_paper.py:153-174` | Delay calculation | ✅ 100% |
| **Section 5 (Training)** | `main_paper_exact.py` | Training procedure | ✅ 100% |
| **Section 5 (Testing)** | `main_paper_exact.py:173-233` | Deterministic testing | ✅ 100% |
| **Algorithm (MADDPG)** | `self_maddpg.py` | MARL algorithm | ✅ 100% |
| **Networks** | `actor_critic.py` | Actor-Critic | ✅ 100% |

---

## 7. Verification Checklist

**Paper-Exact Implementation:**

- [x] ✅ All 17 Table 1 parameters match
- [x] ✅ Backoff mechanism (Equation 4) implemented
- [x] ✅ 2000 episodes × 200 steps
- [x] ✅ γ = 0.99, Actor LR = 0.001, Critic LR = 0.01
- [x] ✅ dBm power scale (80-97 dBm, step=0.2)
- [x] ✅ 50×50m grid, 10 nodes + router
- [x] ✅ 3 seeds: [100, 200, 300]
- [x] ✅ Refresh mechanism (threshold=200)
- [x] ✅ Aggregative indicator tracked
- [x] ✅ Deterministic testing phase
- [x] ✅ Self-Coordinated MADDPG algorithm
- [x] ✅ Actor-Critic networks
- [x] ✅ Coordination signals

**Result: 100% Paper Compliance** ✅

---

## Summary

### File References:

**For Paper-Exact Reproduction:**
- ✅ **Use: `main_paper_exact.py`** (Section 5 exact)
- ✅ **Use: `wmn_env_paper.py`** (Table 1 exact)

**For Reference/Comparison:**
- `main_original.py` (original baseline)
- `wmn_env.py` (original environment)

### Key Achievement:

**100% of paper's Section 5 methodology is now implemented exactly**, including:
- All hyperparameters from Table 1
- Backoff delay mechanism (Equation 4)
- 3-seed reproducibility
- Refresh mechanism
- Aggregative indicator
- Paper-exact environment (50×50m, 10 nodes, dBm scale)

---

*Updated: 2025-11-30*  
*All references now point to paper-exact implementation*
