import torch
import torch.nn as nn
import torch.nn.functional as F

class ActorNetwork(nn.Module):
    """
    Defines the Policy Network (Actor) for a single agent.
    Input: Local State s_i + Self-Coordination Signal g_n^k
    Output: Action probabilities (3 discrete actions)
    """

    def __init__(self, input_dim, hidden_dim, action_dim):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, state, coord_signal, return_logits=False):
        """
        Modified to optionally return logits for Gumbel-Softmax.
        """
        x = torch.cat([state, coord_signal], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)
        probs = F.softmax(logits, dim=-1)
        if return_logits:
            return logits, probs
        return probs


class CriticNetwork(nn.Module):
    """
    Standard MLP Critic (Legacy/Baseline).
    """
    def __init__(self, full_state_dim, full_action_dim, hidden_dim):
        super(CriticNetwork, self).__init__()
        input_dim = full_state_dim + full_action_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, states, actions):
        x = torch.cat([states.flatten(start_dim=1), actions.flatten(start_dim=1)], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class LSTMCriticNetwork(nn.Module):
    """
    LSTM-based Critic Network (Paper-Exact).
    Input: Sequence of (All States + All Actions)
    Output: Q-value for the last step in the sequence
    """
    def __init__(self, full_state_dim, full_action_dim, hidden_dim):
        super(LSTMCriticNetwork, self).__init__()
        self.input_dim = full_state_dim + full_action_dim
        self.hidden_dim = hidden_dim
        
        # LSTM Layer
        # batch_first=True expects input: (batch, seq_len, features)
        self.lstm = nn.LSTM(self.input_dim, hidden_dim, batch_first=True)
        
        # Output layer (maps LSTM output to Q-value)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, states, actions, hidden_state=None):
        """
        states: (batch, seq_len, N, state_dim)
        actions: (batch, seq_len, N, action_dim)
        """
        batch_size = states.size(0)
        seq_len = states.size(1)
        
        # Flatten agents dimension: (batch, seq_len, full_features)
        states_flat = states.view(batch_size, seq_len, -1)
        actions_flat = actions.view(batch_size, seq_len, -1)
        
        x = torch.cat([states_flat, actions_flat], dim=2)
        
        # LSTM Forward
        # out: (batch, seq_len, hidden_dim)
        # hidden: (h_n, c_n)
        lstm_out, hidden = self.lstm(x, hidden_state)
        
        # We typically take the output of the LAST time step for Q-value
        # or we can return Q-values for all steps. 
        # For standard training, we usually optimize based on the last step's prediction
        # or the full sequence. Let's return the full sequence of Q-values 
        # so we can compute loss over the whole sequence if desired, 
        # but usually we just need the last one for the Bellman update 
        # if we sampled valid transitions.
        
        # However, to match standard DDPG updates with sequences, 
        # we often compute loss over all time steps to maximize data efficiency.
        
        q_values = self.fc(lstm_out) # (batch, seq_len, 1)
        
        return q_values, hidden
