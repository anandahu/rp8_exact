import torch
import torch.optim as optim
from .actor_critic import ActorNetwork, CriticNetwork
from utils import ReplayBuffer
import torch.nn.functional as F
import numpy as np

class SelfCoordinatedMADDPG:
    """
    Self-Coordinated Multi-Agent DDPG with Gumbel-Softmax for discrete actions
    and normalized state inputs for stability.
    """

    def __init__(self, env, hidden_dim=128, actor_lr=1e-4, critic_lr=1e-3, gamma=0.99, tau=0.01, sequence_length=10):
        self.env = env
        self.N = env.N
        self.state_dim = env.state_dim
        self.action_dim = env.action_dim
        self.gamma = gamma
        self.tau = tau
        self.sequence_length = sequence_length
        
        # Use RecurrentReplayBuffer for LSTM training
        from utils import RecurrentReplayBuffer
        self.buffer = RecurrentReplayBuffer(100000, sequence_length=self.sequence_length)

        # Running mean/std for state normalization
        self.state_mean = np.zeros(self.state_dim)
        self.state_std = np.ones(self.state_dim)
        self.eps = 1e-8

        # Initialize networks
        self.actors, self.critics = [], []
        self.target_actors, self.target_critics = [], []
        self.actor_optimizers, self.critic_optimizers = [], []

        actor_input_dim = self.state_dim + self.N * self.state_dim
        full_state_dim = self.N * self.state_dim
        full_action_dim = self.N * self.action_dim

        from .actor_critic import ActorNetwork, LSTMCriticNetwork # Import LSTM Critic

        for i in range(self.N):
            actor = ActorNetwork(actor_input_dim, hidden_dim, self.action_dim)
            # Use LSTM Critic
            critic = LSTMCriticNetwork(full_state_dim, full_action_dim, hidden_dim)
            self.actors.append(actor)
            self.critics.append(critic)

            target_actor = ActorNetwork(actor_input_dim, hidden_dim, self.action_dim)
            target_critic = LSTMCriticNetwork(full_state_dim, full_action_dim, hidden_dim)
            target_actor.load_state_dict(actor.state_dict())
            target_critic.load_state_dict(critic.state_dict())
            self.target_actors.append(target_actor)
            self.target_critics.append(target_critic)

            self.actor_optimizers.append(optim.Adam(actor.parameters(), lr=actor_lr))
            self.critic_optimizers.append(optim.Adam(critic.parameters(), lr=critic_lr))

    # --- Normalization utilities ---
    def _update_state_stats(self, states):
        # Handle sequence dimension if present
        if states.ndim == 3: # (batch, seq, features)
            states = states.reshape(-1, states.shape[-1])
        mean = np.mean(states, axis=0)
        std = np.std(states, axis=0)
        self.state_mean = 0.99 * self.state_mean + 0.01 * mean
        self.state_std = 0.99 * self.state_std + 0.01 * std

    def _normalize_states(self, states):
        return (states - self.state_mean) / (self.state_std + self.eps)

    # --- Gumbel-Softmax Sampling ---
    def _gumbel_softmax_sample(self, logits, tau=0.8):
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-20) + 1e-20)
        y = (logits + gumbel_noise) / tau
        return F.softmax(y, dim=-1)

    # --- Self-coordination signal ---
    def _get_coordination_signals(self, states, mode="soft"):
        # states: (batch, N, state_dim) OR (batch, seq, N, state_dim)
        
        if states.dim() == 4: # Sequence data: (batch, seq, N, state_dim)
            batch_size, seq_len, N, _ = states.shape
            # Flatten batch and seq for processing
            states_reshaped = states.view(batch_size * seq_len, N, -1)
            global_state_flat = states_reshaped.flatten(start_dim=1)
            coord_signal = global_state_flat.unsqueeze(1).repeat(1, self.N, 1)
            
            # (Logic for modes omitted for brevity, assuming 'soft' default or simple reshape)
            # For 'soft', we just return the repeated global state
            
            # Reshape back to (batch, seq, N, coord_dim)
            coord_signal = coord_signal.view(batch_size, seq_len, N, -1)
            return coord_signal

        else: # Standard (batch, N, state_dim)
            global_state_flat = states.flatten(start_dim=1)
            coord_signal = global_state_flat.unsqueeze(1).repeat(1, self.N, 1)

            if mode == "diag0":  # Remove self influence
                for i in range(self.N):
                    coord_signal[:, i, i * self.state_dim:(i + 1) * self.state_dim] = 0

            elif mode == "diag1":  # Only self
                new_signal = torch.zeros_like(coord_signal)
                for i in range(self.N):
                    new_signal[:, i, i * self.state_dim:(i + 1) * self.state_dim] = \
                        global_state_flat[:, i * self.state_dim:(i + 1) * self.state_dim]
                coord_signal = new_signal

            elif mode == "binary":  # Example: limited adjacency (ring structure)
                new_signal = torch.zeros_like(coord_signal)
                for i in range(self.N):
                    left = (i - 1) % self.N
                    right = (i + 1) % self.N
                    for neighbor in [left, right]:
                        new_signal[:, i, neighbor * self.state_dim:(neighbor + 1) * self.state_dim] = \
                            global_state_flat[:, neighbor * self.state_dim:(neighbor + 1) * self.state_dim]
                coord_signal = new_signal

            # 'soft' = default (no change)
            return coord_signal


    # --- Choose actions ---
    def choose_actions(self, states):
        actions = []
        self._update_state_stats(states)
        norm_states = self._normalize_states(states)

        states_tensor = torch.tensor(norm_states, dtype=torch.float32).unsqueeze(0)
        coord_signals_batch = self._get_coordination_signals(states_tensor)

        for i in range(self.N):
            local_state = states_tensor[:, i, :]
            coord_signal = coord_signals_batch[:, i, :]
            probs = self.actors[i](local_state, coord_signal)
            action = torch.multinomial(probs, 1).item()
            actions.append(action)
        return actions

    # --- Learning ---
    def learn(self, batch_size):
        if len(self.buffer) < batch_size:
            return

        # Sample SEQUENCES from RecurrentReplayBuffer
        # Shapes: (batch, seq, ...)
        states, actions, rewards, next_states, dones = self.buffer.sample(batch_size)
        
        # Normalize states (handle sequence dim)
        self._update_state_stats(states.reshape(-1, self.N, self.state_dim))
        norm_states = self._normalize_states(states)
        norm_next_states = self._normalize_states(next_states)

        states = torch.tensor(norm_states, dtype=torch.float32)           # (B, T, N, S)
        actions = torch.tensor(actions, dtype=torch.long)                 # (B, T, N)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(-1) # (B, T, 1)
        next_states = torch.tensor(norm_next_states, dtype=torch.float32) # (B, T, N, S)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(-1)    # (B, T, 1)

        # 1. CRITIC UPDATE
        # We process the entire sequence
        
        # Get next actions for target Q (using Target Actor)
        # We need to process each time step for the actor
        next_actions_list = []
        
        # Reshape for efficient batch processing: (B*T, N, S)
        B, T, N, S = next_states.shape
        next_states_flat = next_states.view(B*T, N, S)
        next_coord_signals_flat = self._get_coordination_signals(next_states_flat)
        
        for i in range(self.N):
            local_next_state = next_states_flat[:, i, :]
            coord_signal_next = next_coord_signals_flat[:, i, :]
            logits, _ = self.target_actors[i](local_next_state, coord_signal_next, return_logits=True)
            soft_action = self._gumbel_softmax_sample(logits, tau=0.8)
            next_actions_list.append(soft_action)
            
        # Stack and reshape back to (B, T, N, A_dim)
        A_next_flat = torch.stack(next_actions_list, dim=1) # (B*T, N, A_dim)
        A_next = A_next_flat.view(B, T, N, -1)

        for i in range(self.N):
            # Target Q-value (LSTM)
            # Returns: (B, T, 1), hidden
            target_q_values, _ = self.target_critics[i](next_states, A_next)
            
            # Bellman equation: y = r + gamma * (1-d) * Q_next
            # We apply this at every time step
            y_target = rewards + self.gamma * (1 - dones) * target_q_values

            # Current Q-value (LSTM)
            # One-hot encode actions: (B, T, N) -> (B, T, N, A_dim)
            A_online = F.one_hot(actions, self.action_dim).float()
            
            online_q_values, _ = self.critics[i](states, A_online)

            # MSE Loss over the entire sequence
            critic_loss = F.mse_loss(online_q_values, y_target.detach())
            
            self.critic_optimizers[i].zero_grad()
            critic_loss.backward()
            self.critic_optimizers[i].step()

        # 2. ACTOR UPDATE
        # Actors are updated based on the Critic's assessment of their actions
        # We can update based on the last step or all steps. 
        # Standard practice: Update on all steps for efficiency.
        
        states_flat = states.view(B*T, N, S)
        coord_signals_flat = self._get_coordination_signals(states_flat)
        
        for i in range(self.N):
            # Rebuild joint action graph
            current_actions_list = []
            for j in range(self.N):
                local_state = states_flat[:, j, :]
                coord_signal = coord_signals_flat[:, j, :]
                logits, _ = self.actors[j](local_state, coord_signal, return_logits=True)
                soft_action = self._gumbel_softmax_sample(logits, tau=0.8)
                if j != i:
                    soft_action = soft_action.detach()
                current_actions_list.append(soft_action)
            
            A_online_policy_flat = torch.stack(current_actions_list, dim=1)
            A_online_policy = A_online_policy_flat.view(B, T, N, -1)
            
            # Critic evaluation
            actor_q_values, _ = self.critics[i](states, A_online_policy)
            
            # Maximize Q-value -> Minimize -Q
            actor_loss = -actor_q_values.mean()

            self.actor_optimizers[i].zero_grad()
            actor_loss.backward()
            self.actor_optimizers[i].step()

        # 3. SOFT UPDATE TARGETS
        self._soft_update_targets()

    def _soft_update_targets(self):
        for i in range(self.N):
            for target_param, param in zip(self.target_actors[i].parameters(), self.actors[i].parameters()):
                target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)
            for target_param, param in zip(self.target_critics[i].parameters(), self.critics[i].parameters()):
                target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)

    def _soft_update_targets(self):
        for i in range(self.N):
            for target_param, param in zip(self.target_actors[i].parameters(), self.actors[i].parameters()):
                target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)
            for target_param, param in zip(self.target_critics[i].parameters(), self.critics[i].parameters()):
                target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)
