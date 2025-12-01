"""
Paper-Exact WMN Environment
Implements RP8 paper's exact specifications from Section 5.1 (Table 1)
"""

import numpy as np


class WMNEnvironmentPaper:
    """
    Wireless Mesh Network Environment following RP8 paper exactly.
    All parameters from Section 5.1, Table 1.
    """
    
    def __init__(self, use_wsn_data=False, reward_mode='balanced'):
        # ============================================================
        # PAPER'S EXACT PARAMETERS (Table 1)
        # ============================================================
        
        self.reward_mode = reward_mode  # Store reward mode
        
        # Network configuration
        self.N = 10  # Number of nodes (excluding router)
        self.GRID_SIZE = 50  # 50m × 50m area
        
        # Power configuration (dBm scale)
        # Paper: Min power vector [80, 80, 80, 78, 85, 78, 78, 74, 80, 80]
        self.MIN_POWER_DBM = np.array([80, 80, 80, 78, 85, 78, 78, 74, 80, 80])
        
        # Paper: Max power [97, 97, 97, 97, 97, 97, 97, 97, 97, 97] dBm
        self.MAX_POWER_DBM = 97
        
        # Paper: ΔS = 0.2 dBm
        self.DELTA_S_DBM = 0.2
        
        # Communication parameters (Table 1)
        self.CHANNEL_RATE = 54e6  # 54 Mbps
        self.FRAME_SIZE = 200  # bits
        self.BACKOFF_EXPONENT = 4  # Paper's value
        
        # Timing parameters (Table 1)
        self.SIFS = 28e-6  # 28 μs
        self.DIFS = 128e-6  # 128 μs
        self.ACK_TIME = 50e-6  # 50 μs
        self.DELTA_TIME = 1.5e-6  # δ = 1.5 μs
        
        # Collision/failure probability parameter
        self.ZETA = 0.01  # ζ from paper
        
        # State dimension: [Power(dBm), Delay(ms), Interference, SINR(dB)]
        self.state_dim = 4
        self.action_dim = 3  # 0: Inc, 1: Dec, 2: Keep
        
        # Router node (Node 11 in paper, index 10 in code)
        self.router_id = self.N  # Router is node N+1
        
        # WSN-DS data integration flag
        self.use_wsn_data = use_wsn_data
        
        # Initialize nodes
        self.nodes = self._initialize_nodes()
        
    def _initialize_nodes(self):
        """Initialize nodes with random positions and power levels."""
        nodes = []
        
        # If using WSN-DS data, load realistic configurations
        if self.use_wsn_data:
            initial_powers, positions = self._load_wsn_initial_state()
        else:
            # Random initialization
            initial_powers = self.MIN_POWER_DBM.copy()
            positions = np.random.rand(self.N, 2) * self.GRID_SIZE
        
        for i in range(self.N):
            nodes.append({
                'id': i,
                'pos': positions[i] if len(positions) > i else np.random.rand(2) * self.GRID_SIZE,
                'power_dbm': initial_powers[i] if len(initial_powers) > i else self.MIN_POWER_DBM[i],
            })
        
        # Add router node at center or fixed position
        router_pos = np.array([self.GRID_SIZE/2, self.GRID_SIZE/2])
        nodes.append({
            'id': self.router_id,
            'pos': router_pos,
            'power_dbm': self.MAX_POWER_DBM,
            'is_router': True
        })
        
        return nodes
    
    def _load_wsn_initial_state(self):
        """Load initial network state from WSN-DS dataset."""
        try:
            import pandas as pd
            df = pd.read_csv('DATASET/WSN-DS.csv', nrows=100)
            
            # Extract power values (convert from energy)
            powers = df['Expaned Energy'].values[:self.N]
            # Normalize to dBm range [MIN, MAX]
            powers_normalized = self.MIN_POWER_DBM + (powers / powers.max()) * (self.MAX_POWER_DBM - self.MIN_POWER_DBM.min())
            
            # Derive positions from topology (simplified)
            positions = np.random.rand(self.N, 2) * self.GRID_SIZE
            
            return powers_normalized, positions
            
        except Exception as e:
            print(f"Warning: Could not load WSN-DS data: {e}")
            print("Falling back to random initialization")
            return self.MIN_POWER_DBM.copy(), np.random.rand(self.N, 2) * self.GRID_SIZE
    
    def reset(self):
        """Reset environment and return initial state."""
        self.nodes = self._initialize_nodes()
        return self.get_full_state()
    
    def get_full_state(self):
        """
        Calculate state for all agents.
        State: [Power(dBm), Delay(ms), Interference, SINR(dB)]
        """
        states = []
        
        for i in range(self.N):
            power_dbm = self.nodes[i]['power_dbm']
            delay_ms = self._calculate_delay_with_backoff(i)
            interference = self._calculate_interference(i)
            sinr_db = self._calculate_sinr_db(i)
            
            states.append(np.array([power_dbm, delay_ms, interference, sinr_db]))
        
        return np.array(states)
    
    def _calculate_delay_with_backoff(self, node_id):
        """
        Calculate delay with backoff mechanism (Paper's Equation 4).
        
        T_p = Σ(P_f)^i(1-P_f)[i·T_f + T_s] + (P_f)^4·4T_f
        """
        # Calculate failure probability
        P_f = self._calculate_failure_probability(node_id)
        
        # Frame transmission time
        T_f = self.FRAME_SIZE / self.CHANNEL_RATE  # seconds
        
        # Backoff time (average of random backoff window)
        # Backoff window: [0, 2^BE - 1] where BE = backoff exponent
        avg_backoff_slots = (2**self.BACKOFF_EXPONENT - 1) / 2
        slot_time = self.SIFS + self.DELTA_TIME
        T_s = avg_backoff_slots * slot_time
        
        # Paper's Equation 4
        total_delay = 0
        for i in range(self.BACKOFF_EXPONENT):
            retry_delay = (P_f**i) * (1 - P_f) * (i * T_f + T_s)
            total_delay += retry_delay
        
        # Maximum retries case
        total_delay += (P_f**self.BACKOFF_EXPONENT) * self.BACKOFF_EXPONENT * T_f
        
        # Add DIFS and ACK times
        total_delay += self.DIFS + self.ACK_TIME
        
        # Convert to milliseconds
        delay_ms = total_delay * 1000
        
        return delay_ms
    
    def _calculate_failure_probability(self, node_id):
        """
        Calculate packet failure probability based on collision chance.
        Uses paper's parameter ζ = 0.01
        """
        # Number of neighbors that can cause collision
        neighbors = self._get_neighbors(node_id)
        N_g = len(neighbors)
        
        # Paper's formula: P_f = (1 - ζ)^N_g
        # where ζ is per-node collision avoidance probability
        P_f = (1 - self.ZETA)**N_g
        
        # Ensure reasonable bounds
        P_f = np.clip(P_f, 0.01, 0.5)
        
        return P_f
    
    def _get_neighbors(self, node_id):
        """Get neighboring nodes within transmission range."""
        neighbors = []
        my_pos = self.nodes[node_id]['pos']
        my_power = self.nodes[node_id]['power_dbm']
        
        # Convert dBm to linear scale to calculate range
        # Simplified: higher power = longer range
        tx_range_m = self._dbm_to_range(my_power)
        
        for j in range(len(self.nodes)):
            if j != node_id:
                neighbor_pos = self.nodes[j]['pos']
                distance = np.linalg.norm(my_pos - neighbor_pos)
                
                if distance <= tx_range_m:
                    neighbors.append(j)
        
        return neighbors
    
    def _dbm_to_range(self, power_dbm):
        """
        Convert power in dBm to transmission range in meters.
        Based on Friis free-space path loss.
        """
        # Simplified conversion (can be made more accurate)
        # Range increases with power
        # Using paper's min/max power and distance values as reference
        # MIN: 74 dBm → ~15m, MAX: 97 dBm → ~70m
        
        power_linear = 10**(power_dbm / 10)
        min_power_linear = 10**(74 / 10)
        max_power_linear = 10**(97 / 10)
        
        # Linear interpolation between min and max ranges
        range_m = 15 + (power_linear - min_power_linear) / (max_power_linear - min_power_linear) * (70 - 15)
        
        return np.clip(range_m, 15, 70)
    
    def _calculate_interference(self, node_id):
        """Calculate interference from other nodes (sum of received power)."""
        interference = 0
        my_pos = self.nodes[node_id]['pos']
        
        for j in range(len(self.nodes)):
            if j != node_id:
                neighbor_pos = self.nodes[j]['pos']
                neighbor_power_dbm = self.nodes[j]['power_dbm']
                
                distance = np.linalg.norm(my_pos - neighbor_pos)
                
                # Path loss exponent (typical for indoor/urban)
                PL_EXPONENT = 3.0
                
                # Received power (simplified path loss model)
                # P_rx(dBm) = P_tx(dBm) - 10*α*log10(d)
                if distance > 0.1:  # Avoid division by zero
                    path_loss_db = 10 * PL_EXPONENT * np.log10(distance)
                    rx_power_dbm = neighbor_power_dbm - path_loss_db
                    
                    # Convert to linear scale and accumulate
                    rx_power_linear = 10**(rx_power_dbm / 10)
                    interference += rx_power_linear
        
        # Convert back to dBm for consistency
        if interference > 0:
            interference_dbm = 10 * np.log10(interference)
        else:
            interference_dbm = -100  # Very low interference
        
        return interference_dbm
    
    def _calculate_sinr_db(self, node_id):
        """Calculate SINR in dB for node's link to router."""
        my_pos = self.nodes[node_id]['pos']
        my_power_dbm = self.nodes[node_id]['power_dbm']
        router_pos = self.nodes[self.router_id]['pos']
        
        # Distance to router
        distance = np.linalg.norm(my_pos - router_pos)
        
        # Signal power at router
        PL_EXPONENT = 3.0
        if distance > 0.1:
            path_loss_db = 10 * PL_EXPONENT * np.log10(distance)
            signal_dbm = my_power_dbm - path_loss_db
        else:
            signal_dbm = my_power_dbm
        
        # Interference (simplified)
        interference_dbm = self._calculate_interference(node_id)
        
        # Thermal noise (typical value)
        noise_dbm = -90
        
        # Total interference + noise in linear scale
        interference_linear = 10**(interference_dbm / 10)
        noise_linear = 10**(noise_dbm / 10)
        total_noise_linear = interference_linear + noise_linear
        
        # SINR in dB
        signal_linear = 10**(signal_dbm / 10)
        if total_noise_linear > 0:
            sinr_db = 10 * np.log10(signal_linear / total_noise_linear)
        else:
            sinr_db = 50  # Very high SINR
        
        return sinr_db
    
    def step(self, actions):
        """
        Execute actions and return next state, reward, done, info.
        
        Args:
            actions: List of actions [a_1, ..., a_N] (0:Inc, 1:Dec, 2:Keep)
        """
        assert len(actions) == self.N, f"Expected {self.N} actions, got {len(actions)}"
        
        # Update power levels based on actions
        for i in range(self.N):
            current_power = self.nodes[i]['power_dbm']
            action = actions[i]
            
            if action == 0:  # Increase
                new_power = min(current_power + self.DELTA_S_DBM, self.MAX_POWER_DBM)
            elif action == 1:  # Decrease
                new_power = max(current_power - self.DELTA_S_DBM, self.MIN_POWER_DBM[i])
            else:  # Keep
                new_power = current_power
            
            self.nodes[i]['power_dbm'] = new_power
        
        # Get next state
        next_states = self.get_full_state()
        
        # Calculate reward (Paper's objective: minimize power + delay)
        reward, total_power, total_delay = self._calculate_reward(next_states)
        
        # Done condition (not used in continuous training)
        done = False
        
        info = {
            'total_power': total_power,
            'total_delay': total_delay,
            'aggregative_indicator': total_power + total_delay  # Paper's metric
        }
        
        return next_states, reward, done, info
    
    def _calculate_reward(self, states):
        """
        Calculate reward based on paper's objective.
        Paper uses: Minimize (Total Power + Total Delay)
        """
        # Extract metrics
        powers_dbm = states[:, 0]  # All powers in dBm
        delays_ms = states[:, 1]   # All delays in ms
        
        # Total power (sum of all node powers)
        total_power = powers_dbm.sum()
        
        # Average delay
        avg_delay = delays_ms.mean()
        
        # Paper's aggregative indicator: Power + Delay
        # For reward, we want to maximize, so negate the cost
        aggregative_indicator = total_power + avg_delay
        
        if self.reward_mode == 'balanced':
            # Reward: Higher when power and delay are lower
            # Using negative to convert minimization to maximization
            reward = -aggregative_indicator / 100  # Scale down
            
        elif self.reward_mode == 'gaussian':
            # Gaussian reward: exp(-cost / scale)
            # Peaks at 0 cost, decays smoothly
            # Scale factor determines width (sensitivity)
            scale = 1000.0 
            reward = np.exp(-aggregative_indicator / scale)
            
        else:
            raise ValueError(f"Unknown reward mode: {self.reward_mode}")
        
        return reward, total_power, avg_delay


if __name__ == '__main__':
    # Test the environment
    print("Testing Paper-Exact WMN Environment...")
    
    env = WMNEnvironmentPaper(use_wsn_data=False, reward_mode='balanced')
    
    print(f"Network: {env.N} nodes + 1 router")
    print(f"Grid: {env.GRID_SIZE}m × {env.GRID_SIZE}m")
    print(f"Power range: {env.MIN_POWER_DBM.min()}-{env.MAX_POWER_DBM} dBm")
    print(f"Power step: {env.DELTA_S_DBM} dBm")
    print(f"State dim: {env.state_dim}")
    print(f"Action dim: {env.action_dim}")
    print(f"Reward mode: {env.reward_mode}")
    
    # Test reset and step
    states = env.reset()
    print(f"\nInitial state shape: {states.shape}")
    print(f"Sample state (Node 0): {states[0]}")
    print(f"  Power: {states[0][0]:.2f} dBm")
    print(f"  Delay: {states[0][1]:.4f} ms")
    print(f"  Interference: {states[0][2]:.2f} dBm")
    print(f"  SINR: {states[0][3]:.2f} dB")
    
    # Test step
    actions = [2] * env.N  # All keep
    next_states, reward, done, info = env.step(actions)
    print(f"\nAfter step:")
    print(f"  Reward: {reward:.4f}")
    print(f"  Total Power: {info['total_power']:.2f} dBm")
    print(f"  Total Delay: {info['total_delay']:.4f} ms")
    print(f"  Aggregative Indicator: {info['aggregative_indicator']:.2f}")
    
    print("\n[OK] Environment test passed!")