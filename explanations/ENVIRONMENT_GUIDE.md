# System Environment & Configuration Guide
## Comprehensive Technical Reference for RP8 Implementation

This document provides detailed technical documentation of the WMN environment configuration, system parameters, and all key functions used in the RP8 implementation.

---

## 1. Environment Overview

**File:** `environment/wmn_env_paper.py`

The Wireless Mesh Network (WMN) environment simulates a realistic IEEE 802.11-based mesh network where multiple nodes cooperatively relay data to a central router/gateway. All parameters follow the paper's Table 1 specifications exactly.

**Purpose:**
- Simulate 10-node + 1-router mesh network
- Model realistic WiFi 802.11a/g communication
- Provide 4-dimensional state observations
- Execute discrete power control actions
- Calculate rewards based on power consumption and delay

---

## 2. Network Topology Configuration

### 2.1 Grid Deployment Area

```python
GRID_SIZE = 50  # meters × meters
```

**Physical Setup:**
- **Deployment Area:** 50m × 50m square
- **Total Coverage:** 2,500 m²  
- **Maximum Distance:** 50√2 ≈ 70.7 meters (diagonal)
- **Coordinate System:** Cartesian (x, y) with origin at (0, 0)

**Rationale:**
- Realistic for small office building or campus deployment
- Matches WiFi 802.11a/g indoor range (~70m max at 97 dBm)
- Allows full network coverage with proper power control
- Standard mesh network deployment scale

### 2.2 Node Configuration

```python
N = 10  # Number of mesh nodes
router_id = 10  # Base station/gateway (Node 11)
```

**Network Composition:**

| Component | Count | IDs | Role | Placement |
|-----------|-------|-----|------|-----------|
| **Mesh Nodes** | 10 | 0-9 | Relay traffic, client devices | Random positions |
| **Router/Gateway** | 1 | 10 | Internet connection point | Center (25m, 25m) |
| **Total Devices** | 11 | 0-10 | Complete network | 50×50m grid |

**Node Properties:**
```python
# Mesh node structure
node = {
    'id': int,              # Unique identifier (0-10)
    'pos': np.array([x, y]), # 2D position in meters
    'power_dbm': float,     # Current transmission power (dBm)
    'is_router': bool       # True only for router (node 10)
}
```

**Initialization Code:**
```python
def _initialize_nodes(self):
    nodes = []
    
    # Create 10 mesh nodes at random positions
    for i in range(10):
        nodes.append({
            'id': i,
            'pos': np.random.rand(2) * self.GRID_SIZE,
            'power_dbm': self.MIN_POWER_DBM[i],  # Start at minimum
        })
    
    # Create router at center with max power
    router_pos = np.array([self.GRID_SIZE/2, self.GRID_SIZE/2])
    nodes.append({
        'id': 10,
        'pos': router_pos,
        'power_dbm': self.MAX_POWER_DBM,
        'is_router': True
    })
    
    return nodes
```

---

## 3. Power Management System

### 3.1 Power Scale: dBm (Decibel-Milliwatts)

**What is dBm?**
```
dBm = 10 × log₁₀(Power_mW / 1 mW)

Conversion Examples:
0 dBm   = 1 mW
10 dBm  = 10 mW
20 dBm  = 100 mW = 0.1 W
30 dBm  = 1 W
74 dBm  = 25 kW
80 dBm  = 100 kW
97 dBm  = 5 MW
```

**Why Use dBm?**
1. **Logarithmic Nature:** Path loss is logarithmic, making calculations simpler (subtraction vs division)
2. **Industry Standard:** All WiFi hardware reports/controls in dBm
3. **Dynamic Range:** Handles tiny (μW) to huge (kW) powers without precision issues
4. **Easier Math:** P_rx = P_tx - PathLoss (simple subtraction in dB)

### 3.2 Power Range Configuration

```python
MIN_POWER_DBM = np.array([80, 80, 80, 78, 85, 78, 78, 74, 80, 80])
MAX_POWER_DBM = 97
DELTA_S_DBM = 0.2
```

**Per-Node Power Specifications:**

| Node | Min (dBm) | Max (dBm) | Range (dBm) | Levels | Linear Min | Linear Max |
|------|-----------|-----------|-------------|--------|------------|------------|
| 0 | 80 | 97 | 17 | 85 | 100 kW | 5 MW |
| 1 | 80 | 97 | 17 | 85 | 100 kW | 5 MW |
| 2 | 80 | 97 | 17 | 85 | 100 kW | 5 MW |
| 3 | 78 | 97 | 19 | 95 | 63 kW | 5 MW |
| 4 | 85 | 97 | 12 | 60 | 316 kW | 5 MW |
| 5 | 78 | 97 | 19 | 95 | 63 kW | 5 MW |
| 6 | 78 | 97 | 19 | 95 | 63 kW | 5 MW |
| **7** | **74** | **97** | **23** | **115** | **25 kW** | **5 MW** |
| 8 | 80 | 97 | 17 | 85 | 100 kW | 5 MW |
| 9 | 80 | 97 | 17 | 85 | 100 kW | 5 MW |

**Why Different Minimums?**
- Node 7: 74 dBm (lowest) - Likely closest to router, needs less power
- Node 4: 85 dBm (highest) - Likely farthest from router, needs more baseline power
- Others: 78-80 dBm (standard) - Average deployment positions

**Power Step Size:**
```
ΔS = 0.2 dBm

Examples:
- From min to max (Node 7): (97 - 74) / 0.2 = 115 steps
- Single episode exploration: 200 steps × 0.2 = 40 dBm range
- Total discrete levels: 115 (most granular control)
```

### 3.3 Action Space

```python
action_dim = 3  # Discrete actions per node
```

**Available Actions:**

| Action Code | Name | Effect | Formula | Bounds Check |
|-------------|------|--------|---------|--------------|
| 0 | Increase | +0.2 dBm | P_new = P_old + 0.2 | min(P_new, 97) |
| 1 | Decrease | -0.2 dBm | P_new = P_old - 0.2 | max(P_new, P_min[i]) |
| 2 | Keep | No change | P_new = P_old | N/A |

**Implementation:**
```python
def step(self, actions):
    for i in range(self.N):
        current_power = self.nodes[i]['power_dbm']
        
        if actions[i] == 0:  # Increase
            new_power = min(current_power + self.DELTA_S_DBM, self.MAX_POWER_DBM)
        elif actions[i] == 1:  # Decrease
            new_power = max(current_power - self.DELTA_S_DBM, self.MIN_POWER_DBM[i])
        else:  # Keep (action == 2)
            new_power = current_power
        
        self.nodes[i]['power_dbm'] = new_power
```

**Example Power Trajectory:**
```
Episode Start (Node 7):
Step 0: Power = 74.0 dBm (minimum)
Step 1: Action=0 → Power = 74.2 dBm
Step 2: Action=0 → Power = 74.4 dBm
...
Step 115: Action=0 → Power = 97.0 dBm (maximum)

Then agent can decrease or keep:
Step 116: Action=1 → Power = 96.8 dBm
Step 117: Action=2 → Power = 96.8 dBm (keep)
```

---

## 4. State Space Definition

### 4.1 State Dimensions

```python
state_dim = 4  # Per-node state vector
full_state_dim = 4 × 10 = 40  # All nodes
```

**State Structure:**
```
States = [
    [Power₀, Delay₀, Interference₀, SINR₀],
    [Power₁, Delay₁, Interference₁, SINR₁],
    ...
    [Power₉, Delay₉, Interference₉, SINR₉]
]  # Shape: (10, 4)
```

### 4.2 State Components

| Index | Component | Unit | Typical Range | Description |
|-------|-----------|------|---------------|-------------|
| 0 | Power | dBm | [74-97] | Current transmission power |
| 1 | Delay | ms | [0.3-2.0] | End-to-end delay to router (Eq 4) |
| 2 | Interference | dBm | [-100, 0] | Sum of received power from others |
| 3 | SINR | dB | [0-50] | Signal quality at router |

**Detailed Component Explanations:**

#### Component 0: Power (dBm)
- **Source:** Current node's transmission power setting
- **Direct Control:** Modified by agent actions
- **Purpose:** Primary optimization variable for energy efficiency

#### Component 1: Delay (milliseconds)
- **Source:** Calculated via backoff mechanism (Paper Equation 4)
- **Factors:** Packet failure probability, retries, protocol overhead
- **Formula:** See Section 5.3 (Backoff Calculation)
- **Range Meaning:**
  - 0.3-0.5 ms: Good (low congestion, high power)
  - 0.5-1.0 ms: Moderate (some retries)
  - 1.0-2.0 ms: Poor (high collision rate)

#### Component 2: Interference (dBm)
- **Source:** Sum of received power from all other transmitting nodes
- **Formula:** I_i = 10·log₁₀(Σⱼ≠ᵢ 10^(P_rx,j→i / 10))
- **Negative Values:** Normal (interference lower than 1 mW reference)
- **Purpose:** Indicates network congestion level

#### Component 3: SINR (dB)
- **Formula:** SINR = 10·log₁₀(Signal / (Interference + Noise))
- **Interpretation:**
  - \> 30 dB: Excellent (max 54 Mbps rate)
  - 20-30 dB: Very good
  - 10-20 dB: Good (adequate for most apps)
  - 5-10 dB: Fair (reduced rate ~24 Mbps)
  - < 5 dB: Poor (high packet loss)

### 4.3 State Extraction Function

```python
def get_full_state(self):
    """
    Extract 4D state vector for all 10 nodes
    
    Returns:
        states: np.array shape (10, 4)
    """
    states = []
    
    for i in range(self.N):
        # Component 0: Power
        power_dbm = self.nodes[i]['power_dbm']
        
        # Component 1: Delay
        delay_ms = self._calculate_delay_with_backoff(i)
        
        # Component 2: Interference
        interference_dbm = self._calculate_interference(i)
        
        # Component 3: SINR
        sinr_db = self._calculate_sinr_db(i)
        
        # Combine into 4D vector
        state_vector = [power_dbm, delay_ms, interference_dbm, sinr_db]
        states.append(state_vector)
    
    return np.array(states)  # Shape: (10, 4)
```

---

## 5. IEEE 802.11 Protocol Parameters

### 5.1 Communication Parameters

```python
CHANNEL_RATE = 54e6  # 54 Mbps (bits per second)
FRAME_SIZE = 200  # bits per data packet
BACKOFF_EXPONENT = 4  # Maximum retries (BE)
```

**Data Rate Analysis:**
- **Channel:** WiFi 802.11a/g maximum rate
- **Frequency:** 5 GHz (802.11a) or 2.4 GHz (802.11g)
- **Modulation:** OFDM (Orthogonal Frequency Division Multiplexing)
- **Frame Transmission Time:** 200 bits ÷ 54 Mbps = 3.7 microseconds

**Backoff Mechanism:**
- **Exponent:** BE = 4 (paper specification)
- **Max Backoff Slots:** 2^4 - 1 = 15 time slots
- **Retry Attempts:** Up to 4 retries before packet drop
- **Purpose:** Collision avoidance in shared medium

### 5.2 Timing Parameters (Paper Table 1)

```python
SIFS = 28e-6  # Short Inter-Frame Space (28 μs)
DIFS = 128e-6  # DCF Inter-Frame Space (128 μs)
ACK_TIME = 50e-6  # Acknowledgment transmission time (50 μs)
DELTA_TIME = 1.5e-6  # Propagation delay (1.5 μs)
```

**Protocol Timing Diagram:**
```
┌─────────────┐
│ Data Frame  │ (3.7 μs)
└─────────────┘
      ↓ SIFS (28 μs)
┌─────────────┐
│  ACK Frame  │ (50 μs)
└─────────────┘
      ↓ DIFS (128 μs)
┌─────────────┐
│  Backoff    │ (variable, avg 221 μs)
└─────────────┘
      ↓
┌─────────────┐
│ Next Frame  │
└─────────────┘
```

**Slot Time Calculation:**
```python
slot_time = SIFS + DELTA_TIME
          = 28 μs + 1.5 μs
          = 29.5 μs

Average backoff slots = (2^BE - 1) / 2
                      = (16 - 1) / 2
                      = 7.5 slots

Average backoff time = 7.5 × 29.5 μs
                     = 221.25 μs
```

### 5.3 Collision Avoidance Parameter

```python
ZETA = 0.01  # ζ = per-neighbor collision avoidance probability
```

**Failure Probability Model:**
```
P_f = (1 - ζ)^N_g

Where:
- ζ = 0.01 (1% collision avoidance per neighbor)
- N_g = number of neighbors within transmission range
```

**Example Calculations:**
```
Scenario 1: Isolated node (N_g = 0)
P_f = (0.99)^0 = 1 
→ No collisions possible, 100% success

Scenario 2: Moderate density (N_g = 5)
P_f = (0.99)^5 = 0.951
→ 95.1% success rate, 4.9% failure

Scenario 3: High density (N_g = 10)
P_f = (0.99)^10 = 0.904
→ 90.4% success rate, 9.6% failure
```

---

## 6. Key Environment Functions

### 6.1 Reset Function

```python
def reset(self):
    """
    Initialize new episode
    
    Returns:
        states: np.array (10, 4) - Initial state for all nodes
    """
```

**Operations Performed:**
1. **Reinitialize Node Positions:** Random (x,y) coordinates in 50×50m grid
2. **Reset Powers:** All mesh nodes to their minimum power
3. **Reset Router:** Fixed position (25, 25), power = 97 dBm
4. **Calculate Initial State:** Call `get_full_state()`
5. **Return:** (10, 4) array with [Power, Delay, Interference, SINR] for each node

**Example Output:**
```python
states = env.reset()
# Shape: (10, 4)
# states[0] = [80.0, 0.42, -85.3, 25.1]  # Node 0: 80 dBm, 0.42 ms delay, -85.3 dBm interference, 25.1 dB SINR
# states[1] = [80.0, 0.38, -82.5, 28.3]  # Node 1: similar structure
# ...
```

### 6.2 Step Function

```python
def step(self, actions):
    """
    Execute one environment timestep
    
    Args:
        actions: np.array (10,) - Integer actions {0,1,2} for each node
    
    Returns:
        next_states: np.array (10, 4) - New state after power adjustments
        reward: float - Scalar reward (negative aggregative indicator)
        done: bool - Always False (episodes end after T=200 steps externally)
        info: dict - Additional metrics {'power': float, 'delay': float}
    """
```

**Step-by-Step Process:**

1. **Apply Power Actions:**
```python
for i in range(10):
    if actions[i] == 0:  # Increase
        power[i] = min(power[i] + 0.2, 97)
    elif actions[i] == 1:  # Decrease
        power[i] = max(power[i] - 0.2, MIN_POWER[i])
    # else: keep current power
```

2. **Recalculate States:**
```python
next_states = get_full_state()
# This recomputes delay, interference, SINR based on new powers
```

3. **Compute Reward:**
```python
total_power = next_states[:, 0].sum()  # Sum all powers
avg_delay = next_states[:, 1].mean()  # Average delay
aggregative = total_power + avg_delay
reward = -aggregative / 100  # Negative (minimize cost)
```

4. **Prepare Info Dictionary:**
```python
info = {
    'power': total_power,
    'delay': avg_delay,
    'aggregative': aggregative
}
```

5. **Return Transition:**
```python
return next_states, reward, False, info
```

### 6.3 Delay Calculation (Paper Equation 4)

```python
def _calculate_delay_with_backoff(self, node_id):
    """
    Implements backoff mechanism from Paper Equation 4
    
    Args:
        node_id: int - Node index (0-9)
    
    Returns:
        delay_ms: float - End-to-end delay in milliseconds
    """
```

**Paper's Equation 4:**
```
T_p = Σ_{i=0}^{BE-1} (P_f)^i(1-P_f)[i·T_f + T_s] + (P_f)^BE·BE·T_f

Components:
- P_f: Packet failure probability
- T_f: Frame transmission time
- T_s: Average backoff time
- BE: Backoff exponent (4)
- i: Retry attempt number
```

**Implementation:**
```python
def _calculate_delay_with_backoff(self, node_id):
    # Step 1: Calculate packet failure probability
    neighbors = self._get_neighbors(node_id)
    N_g = len(neighbors)
    P_f = (1 - self.ZETA)**N_g
    P_f = np.clip(P_f, 0.01, 0.5)  # Practical bounds
    
    # Step 2: Frame transmission time
    T_f = self.FRAME_SIZE / self.CHANNEL_RATE  # 3.7 microseconds
    
    # Step 3: Average backoff time
    avg_slots = (2**self.BACKOFF_EXPONENT - 1) / 2  # 7.5 slots
    slot_time = self.SIFS + self.DELTA_TIME  # 29.5 μs
    T_s = avg_slots * slot_time  # 221.25 μs
    
    # Step 4: Apply Equation 4
    total_delay = 0
    
    # Sum over retry attempts (i = 0, 1, 2, 3)
    for i in range(self.BACKOFF_EXPONENT):
        retry_prob = (P_f**i) * (1 - P_f)
        retry_delay = i * T_f + T_s
        total_delay += retry_prob * retry_delay
    
    # Packet drop case (all retries failed)
    drop_delay = (P_f**self.BACKOFF_EXPONENT) * self.BACKOFF_EXPONENT * T_f
    total_delay += drop_delay
    
    # Step 5: Add protocol overhead
    total_delay += self.DIFS + self.ACK_TIME  # 178 μs
    
    # Step 6: Convert to milliseconds
    return total_delay * 1000
```

**Numerical Example:**
```
Assume: P_f = 0.1, T_f = 3.7 μs, T_s = 221.25 μs

i=0: prob=0.9, delay=221.25 μs → contribution = 199.125 μs
i=1: prob=0.09, delay=224.95 μs → contribution = 20.246 μs
i=2: prob=0.009, delay=228.65 μs → contribution = 2.058 μs
i=3: prob=0.0009, delay=232.35 μs → contribution = 0.209 μs
drop: prob=0.0001, delay=14.8 μs → contribution = 0.0015 μs

Sum = 221.64 μs
+ DIFS + ACK = 221.64 + 178 = 399.64 μs ≈ 0.4 ms
```

### 6.4 Interference Calculation

```python
def _calculate_interference(self, node_id):
    """
    Calculate total interference from all other nodes
    
    Args:
        node_id: int - Target node (0-9)
    
    Returns:
        interference_dbm: float - Total interference in dBm
    """
```

**Process:**
1. For each other node j (j ≠ node_id):
   - Calculate distance: d = ||pos_i - pos_j||
   - Calculate path loss: PL = 10 × 3.0 × log₁₀(d)
   - Calculate received power: P_rx = P_tx,j - PL
   - Convert to linear: P_linear = 10^(P_rx/10)
2. Sum all linear powers
3. Convert back to dBm

**Implementation:**
```python
def _calculate_interference(self, node_id):
    my_pos = self.nodes[node_id]['pos']
    interference_linear = 0
    
    for j in range(len(self.nodes)):
        if j != node_id:
            other_pos = self.nodes[j]['pos']
            other_power = self.nodes[j]['power_dbm']
            
            # Distance
            distance = np.linalg.norm(my_pos - other_pos)
            
            if distance > 0.1:  # Avoid division by zero
                # Path loss (α = 3.0)
                path_loss_db = 10 * 3.0 * np.log10(distance)
                
                # Received power
                rx_power_dbm = other_power - path_loss_db
                
                # Convert to linear and accumulate
                rx_power_linear = 10**(rx_power_dbm / 10)
                interference_linear += rx_power_linear
    
    # Convert back to dBm
    if interference_linear > 0:
        interference_dbm = 10 * np.log10(interference_linear)
    else:
        interference_dbm = -100  # Noise floor
    
    return interference_dbm
```

### 6.5 SINR Calculation

```python
def _calculate_sinr_db(self, node_id):
    """
    Calculate Signal-to-Interference-plus-Noise Ratio
    
    Args:
        node_id: int - Target node (0-9)
    
    Returns:
        sinr_db: float - SINR in decibels
    """
```

**Formula:**
```
SINR = Signal / (Interference + Noise)

In dB:
SINR_dB = 10·log₁₀(S_linear / (I_linear + N_linear))

Where:
- S: Signal power at router from this node
- I: Interference from all other nodes
- N: Thermal noise (-90 dBm)
```

**Implementation:**
```python
def _calculate_sinr_db(self, node_id):
    my_pos = self.nodes[node_id]['pos']
    my_power = self.nodes[node_id]['power_dbm']
    router_pos = self.nodes[self.router_id]['pos']
    
    # Signal power at router
    distance = np.linalg.norm(my_pos - router_pos)
    if distance > 0.1:
        path_loss_db = 10 * 3.0 * np.log10(distance)
        signal_dbm = my_power - path_loss_db
    else:
        signal_dbm = my_power
    
    # Interference
    interference_dbm = self._calculate_interference(node_id)
    
    # Noise
    noise_dbm = -90  # Thermal noise floor
    
    # Convert to linear for addition
    signal_linear = 10**(signal_dbm / 10)
    interference_linear = 10**(interference_dbm / 10)
    noise_linear = 10**(noise_dbm / 10)
    
    # SINR in dB
    total_noise = interference_linear + noise_linear
    if total_noise > 0:
        sinr_db = 10 * np.log10(signal_linear / total_noise)
    else:
        sinr_db = 50  # Very high (no interference)
    
    return sinr_db
```

### 6.6 Reward Function

```python
def _calculate_reward(self, states):
    """
    Calculate reward based on aggregative indicator
    
    Args:
        states: np.array (10, 4) - Current state
    
    Returns:
        reward: float - Negative aggregative indicator
        total_power: float - Sum of all powers (dBm)
        avg_delay: float - Average delay (ms)
    """
```

**Formula:**
```python
total_power = states[:, 0].sum()  # Sum of column 0 (power)
avg_delay = states[:, 1].mean()  # Mean of column 1 (delay)

aggregative_indicator = total_power + avg_delay

reward = -aggregative_indicator / 100
```

**Why Negative?**
- RL algorithms **maximize** cumulative reward
- Our goal: **minimize** (power + delay)
- Solution: reward = -cost
- Higher reward (less negative) = lower cost = better performance

**Typical Values:**
```
Scenario: All nodes at ~85 dBm, delay ~0.4 ms

Total power = 85 × 10 = 850 dBm
Avg delay = 0.4 ms
Aggregative = 850 + 0.4 = 850.4
Reward = -850.4 / 100 = -8.504

Per-step reward: -8.5
Episode reward (200 steps): 200 × -8.5 = -1700
```

**Reward Interpretation:**
- Reward = -10: High cost (poor performance)
- Reward = -8: Moderate cost
- Reward = -6: Low cost (good performance)
- Goal: Learn policy that maximizes reward (minimizes cost)

---

## 7. Complete Environment Usage Example

```python
from environment.wmn_env_paper import WMNEnvironmentPaper
import numpy as np

# Create environment
env = WMNEnvironmentPaper(use_wsn_data=False)

# Initialize episode
states = env.reset()
print(f"Initial states shape: {states.shape}")  # (10, 4)
print(f"Node 0 state: Power={states[0,0]:.1f} dBm, Delay={states[0,1]:.3f} ms")

# Run one episode
episode_reward = 0

for step in range(200):  # T = 200 steps
    # Random policy (for demonstration)
    actions = np.random.randint(0, 3, size=10)  # Random actions for all nodes
    
    # Environment step
    next_states, reward, done, info = env.step(actions)
    
    # Accumulate reward
    episode_reward += reward
    
    # Print statistics every 50 steps
    if (step + 1) % 50 == 0:
        print(f"\nStep {step+1}/200:")
        print(f"  Reward: {reward:.3f}")
        print(f"  Total Power: {info['power']:.2f} dBm")
        print(f"  Avg Delay: {info['delay']:.4f} ms")
        print(f"  Aggregative: {info['aggregative']:.2f}")
    
    # Update state
    states = next_states

print(f"\nEpisode complete!")
print(f"Total episode reward: {episode_reward:.2f}")
```

**Expected Output:**
```
Initial states shape: (10, 4)
Node 0 state: Power=80.0 dBm, Delay=0.425 ms

Step 50/200:
  Reward: -8.523
  Total Power: 851.45 dBm
  Avg Delay: 0.3889 ms
  Aggregative: 851.84

Step 100/200:
  Reward: -8.412
  Total Power: 840.67 dBm
  Avg Delay: 0.3921 ms
  Aggregative: 841.06

...

Episode complete!
Total episode reward: -1695.23
```

---

**End of System Environment & Configuration Guide**

For algorithm implementation details, see [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md).  
For paper-to-code mapping, see [`PAPER_TO_CODE_MAPPING.md`](PAPER_TO_CODE_MAPPING.md).
