from collections import deque
import numpy as np

class RecurrentReplayBuffer:
    def __init__(self, capacity, sequence_length=10):
        self.buffer = deque(maxlen=capacity)
        self.sequence_length = sequence_length

    def push(self, state, action, reward, next_state, done):
        """Stores a transition. Note: We need 'done' to track episodes."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        Samples a batch of SEQUENCES of length `sequence_length`.
        Returns tensors of shape (batch_size, sequence_length, feature_dim).
        """
        # Convert buffer to list for indexing
        buffer_list = list(self.buffer)
        buffer_len = len(buffer_list)
        
        # Valid starting indices (must have enough subsequent steps)
        # We also need to ensure a sequence doesn't cross episode boundaries (done=True)
        # For simplicity in this implementation, we'll just sample valid chunks.
        # A more robust implementation would store episodes separately.
        
        sampled_sequences = []
        
        # Attempt to find valid sequences
        attempts = 0
        while len(sampled_sequences) < batch_size and attempts < batch_size * 10:
            attempts += 1
            # Ensure there's enough space for a full sequence
            if buffer_len < self.sequence_length:
                break # Not enough data to form a sequence
            
            start_idx = np.random.randint(0, buffer_len - self.sequence_length + 1)
            
            # Check if this sequence crosses an episode boundary
            valid = True
            for i in range(self.sequence_length - 1):
                # If done is True at any point BEFORE the last step, it's a boundary crossing
                if buffer_list[start_idx + i][4]: # index 4 is 'done'
                    valid = False
                    break
            
            if valid:
                # Extract sequence
                seq = [buffer_list[start_idx + i] for i in range(self.sequence_length)]
                sampled_sequences.append(seq)

        # Unpack sequences
        # Result shape: (batch_size, sequence_length, ...)
        batch_states, batch_actions, batch_rewards, batch_next_states, batch_dones = [], [], [], [], []
        
        for seq in sampled_sequences:
            s, a, r, ns, d = zip(*seq)
            batch_states.append(np.array(s))
            batch_actions.append(np.array(a))
            batch_rewards.append(np.array(r))
            batch_next_states.append(np.array(ns))
            batch_dones.append(np.array(d))
            
        return (np.array(batch_states, dtype=np.float32), 
                np.array(batch_actions, dtype=np.int32), 
                np.array(batch_rewards, dtype=np.float32), 
                np.array(batch_next_states, dtype=np.float32),
                np.array(batch_dones, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)