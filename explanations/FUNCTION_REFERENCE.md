# Function Reference Manual
## Complete API Documentation for All Implementation Files

**Document Purpose:** Detailed function-by-function reference for all code files  
**Target Audience:** Developers, thesis reviewers, code understanding  
**Covers:** Every major function with signatures, parameters, returns, examples

---

## Table of Contents

### Environment Functions
1. [WMNEnvironmentPaper Class](#1-wmnenvironmentpaper-class)
2. [Core Environment Methods](#2-core-environment-methods)
3. [Calculation Functions](#3-calculation-functions)

### MARL Agent Functions
4. [SelfCoordinatedMADDPG Class](#4-selfcoordinatedmaddpg-class)
5. [Actor-Critic Network Methods](#5-actor-critic-network-methods)
6. [Learning Functions](#6-learning-functions)

### Utility Functions
7. [ReplayBuffer Class](#7-replaybuffer-class)
8. [Data Preprocessing](#8-data-preprocessing)
9. [Visualization Functions](#9-visualization-functions)

---

## 1. WMNEnvironmentPaper Class

### `__init__(self, use_wsn_data=False)`

**File:** `environment/wmn_env_paper.py:14-66`

**Purpose:** Initialize WMN environment with paper-exact parameters

**Parameters:**
- `use_wsn_data` (bool): Whether to use WSN-DS dataset for initialization. Default: False

**Attributes Set:**
```python
self.N = 10  # Number of mesh nodes
self.GRID_SIZE = 50  # Grid size in meters
self.MIN_POWER_DBM = array([80,80,80,78,85,78,78,74,80,80])
self.MAX_POWER_DBM = 97
self.DELTA_S_DBM = 0.2
self.state_dim = 4
self.action_dim = 3
self.nodes = []  # List of node dictionaries
```

**Example:**
```python
# Standard initialization
env = WMNEnvironmentPaper()

# With WSN-DS dataset
env = WMNEnvironmentPaper(use_wsn_data=True)
```

---

## 2. Core Environment Methods

### `reset(self)`

**Purpose:** Reset environment for new episode

**Returns:**
- `states` (np.array): Initial states, shape (10, 4)

**What it does:**
1. Reinitialize node positions (random in 50×50m grid)
2. Reset powers to minimum
3. Place router at center (25, 25)
4. Calculate initial states

**Example:**
```python
states = env.reset()
# states.shape = (10, 4)
# states[0] = [80.0, 0.42, -85.3, 25.1]  # [Power, Delay, Interference, SINR]
```

---

### `step(self, actions)`

**Purpose:** Execute one environment step

**Parameters:**
- `actions` (np.array): Actions for all nodes, shape (10,), values in {0,1,2}

**Returns:**
- `next_states` (np.array): New states, shape (10, 4)
- `reward` (float): Scalar reward
- `done` (bool): Always False (episode managed externally)
- `info` (dict): {'power': float, 'delay': float, 'aggregative': float}

**What it does:**
1. Update powers based on actions
2. Recalculate delays, interference, SINR
3. Compute reward
4. Return transition tuple

**Example:**
```python
actions = np.array([0, 1, 2, 0, 1, 0, 2, 1, 0, 2])  # Mixed actions
next_states, reward, done, info = env.step(actions)

# next_states.shape = (10, 4)
# reward ≈ -8.5
# done = False
# info = {'power': 850.2, 'delay': 0.389, 'aggregative': 850.59}
```

---

### `get_full_state(self)`

**Purpose:** Extract complete state for all nodes

**Returns:**
- `states` (np.array): Shape (10, 4), each row is [Power, Delay, Interference, SINR]

**Example:**
```python
states = env.get_full_state()
# [[80.0, 0.42, -85.3, 25.1],   # Node 0
#  [80.0, 0.38, -82.5, 28.3],   # Node 1
#  ...]
```

---

## 3. Calculation Functions

### `_calculate_delay_with_backoff(self, node_id)`

**File:** `wmn_env_paper.py:153-174`

**Purpose:** Calculate delay using paper's Equation 4 (backoff mechanism)

**Parameters:**
- `node_id` (int): Node index (0-9)

**Returns:**
- `delay_ms` (float): Delay in milliseconds

**Algorithm:**
1. Get packet failure probability: P_f = (1 - ζ)^N_g
2. Calculate frame time: T_f = FRAME_SIZE / CHANNEL_RATE
3. Calculate avg backoff time: T_s
4. Apply Equation 4: sum over retry attempts
5. Add protocol overhead (DIFS + ACK)

**Example:**
```python
delay = env._calculate_delay_with_backoff(node_id=0)
# delay ≈ 0.42 ms (typical value)
```

---

### `_calculate_interference(self, node_id)`

**File:** `wmn_env_paper.py:236-258`

**Purpose:** Calculate total interference from all other nodes

**Parameters:**
- `node_id` (int): Target node (0-9)

**Returns:**
- `interference_dbm` (float): Interference in dBm, typically [-100, 0]

**Algorithm:**
```
For each other node j:
    1. Calculate distance: d_ij
    2. Calculate path loss: PL = 10 × 3.0 × log₁₀(d)
    3. Calculate received power: P_rx = P_tx,j - PL
    4. Convert to linear: P_linear = 10^(P_rx/10)
    5. Sum all P_linear
Convert sum back to dBm: I_dBm = 10 × log₁₀(sum)
```

**Example:**
```python
interference = env._calculate_interference(node_id=5)
# interference ≈ -75.3 dBm
```

---

### `_calculate_sinr_db(self, node_id)`

**File:** `wmn_env_paper.py:260-283`

**Purpose:** Calculate Signal-to-Interference-plus-Noise Ratio

**Parameters:**
- `node_id` (int): Target node (0-9)

**Returns:**
- `sinr_db` (float): SINR in decibels, typically [0, 50]

**Algorithm:**
```
1. Calculate signal power at router: S = P_tx - PathLoss(d_to_router)
2. Get interference: I = _calculate_interference(node_id)
3. Set noise: N = -90 dBm
4. SINR = 10 × log₁₀(S_linear / (I_linear + N_linear))
```

**Example:**
```python
sinr = env._calculate_sinr_db(node_id=3)
# sinr ≈ 25.7 dB (good quality)
```

---

## 4. SelfCoordinatedMADDPG Class

### `__init__(self, n_agents, state_dim, action_dim, actor_lr, critic_lr)`

**File:** `marl_agents/self_maddpg.py:14-68`

**Purpose:** Initialize MARL agent with actors, critics, and buffers

**Parameters:**
- `n_agents` (int): Number of agents (10)
- `state_dim` (int): State dimension per agent (4)
- `action_dim` (int): Number of actions (3)
- `actor_lr` (float): Actor learning rate (0.001)
- `critic_lr` (float): Critic learning rate (0.01)

**Creates:**
- 10 actor networks
- 10 critic networks
- 10 target actor networks
- 10 target critic networks
- 10 actor optimizers
- 10 critic optimizers
- 1 shared replay buffer

**Example:**
```python
agent = SelfCoordinatedMADDPG(
    n_agents=10,
    state_dim=4,
    action_dim=3,
    actor_lr=0.001,
    critic_lr=0.01
)
```

---

### `choose_actions(self, states,  coord_signals=None, explore=True)`

**File:** `marl_agents/self_maddpg.py:98-115`

**Purpose:** Choose actions for all agents

**Parameters:**
- `states` (np.array): States for all agents, shape (10, 4)
- `coord_signals` (np.array): Optional pre-computed signals, shape (10, 4)
- `explore` (bool): Whether to sample (True) or be greedy (False)

**Returns:**
- `actions` (np.array): Actions for all agents, shape (10,), values in {0,1,2}

**Algorithm:**
```
If coord_signals not provided:
    coord_signals = _get_coordination_signals(states)
For each agent i:
    action_probs = actor_i(states[i], coord_signals[i])
    If explore:
        action = sample(action_probs)
    Else:
        action = argmax(action_probs)
Return actions
```

**Example:**
```python
# Training (exploration)
actions = agent.choose_actions(states, explore=True)
# actions = [0, 2, 1, 0, 2, ...]

# Testing (greedy)
actions = agent.choose_actions(states, explore=False)
# actions = [2, 2, 0, 1, 2, ...]
```

---

### `learn(self, batch_size=64)`

**File:** `marl_agents/self_maddpg.py:117-182`

**Purpose:** Perform one learning update on all networks

**Parameters:**
- `batch_size` (int): Number of transitions to sample

**Returns:**
- None (updates networks in-place)

**Algorithm:**
```
1. Sample batch from replay buffer
2. For each agent i:
    a. Update critic_i:
       - Compute target: y = r + γ × Q'(s', a')
       - Minimize: (Q(s,a) - y)²
    b. Update actor_i:
       - Maximize: Q(s, μ(s))
3. Soft update all target networks
```

**Example:**
```python
# After collecting enough experience
if len(agent.replay_buffer) >= 64:
    agent.learn(batch_size=64)
```

---

## 5. Actor-Critic Network Methods

### `ActorNetwork.forward(self, state, coord_signal)`

**File:** `marl_agents/actor_critic.py:17-28`

**Purpose:** Forward pass through actor network

**Parameters:**
- `state` (torch.Tensor): Local state, shape (batch, 4)
- `coord_signal` (torch.Tensor): Coordination signal, shape (batch, 4)

**Returns:**
- `action_probs` (torch.Tensor): Action probabilities, shape (batch, 3)

**Example:**
```python
state = torch.FloatTensor([[80.0, 0.42, -85.3, 25.1]])
coord = torch.FloatTensor([[81.2, 0.38, -82.1, 26.5]])

probs = actor(state, coord)
# probs = [[0.15, 0.25, 0.60]]  # [P(Inc), P(Dec), P(Keep)]
```

---

### `CriticNetwork.forward(self, states, actions)`

**File:** `marl_agents/actor_critic.py:42-50`

**Purpose:** Forward pass through critic network

**Parameters:**
- `states` (torch.Tensor): All agents' states, shape (batch, 10, 4)
- `actions` (torch.Tensor): All agents' actions, shape (batch, 10)

**Returns:**
- `q_value` (torch.Tensor): State-action value, shape (batch, 1)

**Example:**
```python
states = torch.FloatTensor([[[80.0, 0.42, ...], # Agent 0
                             [80.0, 0.38, ...], # Agent 1
                             ...]])  # Shape: (1, 10, 4)
actions = torch.LongTensor([[0, 1, 2, 0, ...]])  # Shape: (1, 10)

q = critic(states, actions)
# q = [[-8.52]]  # Expected return
```

---

## 6. Learning Functions

### `_get_coordination_signals(self, states, mode="soft")`

**File:** `marl_agents/self_maddpg.py:70-96`

**Purpose:** Compute coordination signals for all agents

**Parameters:**
- `states` (torch.Tensor): All states, shape (batch, 10, 4)
- `mode` (str): Coordination mode, one of ["soft", "diag0", "diag1", "binary"]

**Returns:**
- `coord_signals` (torch.Tensor): Signals for all agents, shape (batch, 10, 4)

**Modes:**
- "soft": Attention-weighted (paper's method)
- "diag0": Average of others (baseline)
- "diag1": Only self (ablation)
- "binary": Ring topology (fixed structure)

**Example:**
```python
states = torch.FloatTensor([...])  # (1, 10, 4)
signals = agent._get_coordination_signals(states, mode="soft")
# signals.shape = (1, 10, 4)
```

---

## 7. ReplayBuffer Class

### `push(self, state, action, reward, next_state, done)`

**File:** `utils.py:10-15`

**Purpose:** Store transition in buffer

**Parameters:**
- `state` (np.array): Current state (10, 4)
- `action` (np.array): Actions taken (10,)
- `reward` (float): Reward received
- `next_state` (np.array): Next state (10, 4)
- `done` (bool): Episode termination

**Returns:**
- None

**Example:**
```python
buffer = ReplayBuffer(capacity=100000)
buffer.push(states, actions, reward, next_states, done)
```

---

### `sample(self, batch_size)`

**Purpose:** Sample random batch of transitions

**Parameters:**
- `batch_size` (int): Number of transitions

**Returns:**
- Tuple of (states, actions, rewards, next_states, dones), all as numpy arrays

**Example:**
```python
batch = buffer.sample(64)
states, actions, rewards, next_states, dones = batch
# states.shape = (64, 10, 4)
# actions.shape = (64, 10)
```

---

## 8. Data Preprocessing

### `WSNDataPreprocessor.preprocess(self)`

**File:** `data_preprocessing.py:20-35`

**Purpose:** Preprocess WSN-DS dataset

**Returns:**
- `X` (np.array): Normalized features, shape (N, 7)
- `y` (np.array): Labels (0=Normal, 1=Attack), shape (N,)

**Features Selected:**
```python
['Expaned Energy', 'Dist_To_CH', 'dist_CH_To_BS', 
 'DATA_R', 'Rank', 'Is_CH', 'Time']
```

**Example:**
```python
preprocessor = WSNDataPreprocessor('DATASET/WSN-DS.csv')
X, y = preprocessor.preprocess()
# X.shape = (374661, 7)
# y.shape = (374661,)
```

---

## 9. Visualization Functions

### `plot_training_results(train_metrics, test_metrics, save_path)`

**File:** `main_paper_exact.py:250-305`

**Purpose:** Generate 4-panel result plot (Figure 4 style)

**Parameters:**
- `train_metrics` (pd.DataFrame): Training metrics CSV
- `test_metrics` (pd.DataFrame): Testing metrics CSV
- `save_path` (str): Where to save plot

**Generates:**
```
┌─────────────┬─────────────┐
│ Train       │ Test        │
│ Reward      │ Aggregative │
├─────────────┼─────────────┤
│ Power       │ Delay       │
└─────────────┴─────────────┘
```

**Example:**
```python
train_df = pd.read_csv('results/seed_100/train_metrics.csv')
test_df = pd.read_csv('results/seed_100/test_metrics.csv')
plot_training_results(train_df, test_df, 'results/seed_100/results.png')
```

---

**END OF FUNCTION_REFERENCE.md**

For advanced concepts and detailed theory, see:
- `ADVANCED_CONCEPTS.md`
