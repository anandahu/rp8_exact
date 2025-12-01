# Project Changes and Implementation Details

This document tracks significant changes and implementation details, specifically focusing on the transition from the initial prototype to the paper-exact implementation.

## Environment Implementation

Comparison between the original prototype (`environment/wmn_env.py`) and the paper-exact implementation (`environment/wmn_env_paper.py`).

| Feature | Paper Specification (Table 1) | `wmn_env.py` (Original/Prototype) | `wmn_env_paper.py` (Paper-Exact) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Grid Size** | **50m × 50m** | 500m × 500m ❌ | **50m × 50m** ✅ | **Fixed** |
| **Power Unit** | **dBm** (Logarithmic) | Linear (0-100) ❌ | **dBm** (74-97) ✅ | **Fixed** |
| **Power Step (ΔS)** | **0.2 dBm** | 10.0 (Linear) ❌ | **0.2 dBm** ✅ | **Fixed** |
| **Delay Calculation** | **Equation 4** (Backoff) | `random() * 50` (Placeholder) ❌ | **Full Eq. 4 Implementation** ✅ | **Fixed** |
| **SINR Calculation** | **Signal / (I + N)** | `random() * 20` (Placeholder) ❌ | **Physics-based Calc** ✅ | **Fixed** |
| **Reward Function** | **-(Power + Delay)** | Complex Gaussian weights ❌ | **-(Power + Delay)** ✅ | **Fixed** |
| **Timing Params** | **SIFS, DIFS, ACK** | Not implemented ❌ | **Exact values (28μs, etc.)** ✅ | **Fixed** |

### Analysis

*   **`wmn_env.py`**: This file is a placeholder/prototype. It relies on random values for critical physics calculations (Delay, SINR) and uses incorrect scales (500m grid, linear power). It **cannot** be used to reproduce the paper's results.
*   **`wmn_env_paper.py`**: This file is a rigorous, physics-based implementation. It implements the specific Backoff Mechanism (Equation 4), uses the correct dBm scale and grid size, and hardcodes all parameters from Table 1 of the RP8 paper.

### Recommendation

*   **Primary Environment**: Use `wmn_env_paper.py` for all experiments and paper reproduction.
*   **Legacy/Prototype**: `wmn_env.py` should be considered deprecated. It is retained only for reference to the initial codebase state or for running `main_original.py`.

## MARL Implementation Analysis

Comparison of the Multi-Agent Reinforcement Learning (MARL) agents (`marl_agents/`) against the RP8 paper specifications (Section 4).

### Comparison Summary

| Component | Paper Specification | Current Implementation | Status |
| :--- | :--- | :--- | :--- |
| **Algorithm Logic** | **Self-Coordinated MADDPG** | `self_maddpg.py` | ✅ **100% Match** |
| **Coordination** | **Attention-based** ("Soft") | `_get_coordination_signals` | ✅ **Match** |
| **Actor Network** | **MLP** (Feedforward) | `ActorNetwork` (MLP) | ✅ **Match** |
| **Critic Network** | **LSTM** (Recurrent) | `CriticNetwork` (MLP) | ❌ **MISMATCH** |
| **Action Space** | **Discrete** (Inc/Dec/Keep) | Gumbel-Softmax | ✅ **Match** |

### Detailed Analysis

1.  **Algorithm Correctness (`self_maddpg.py`)**:
    *   **Self-Coordination**: The implementation correctly uses an attention mechanism to derive coordination signals $g_i$ from other agents' states (Section 4.2).
    *   **CTDE Structure**: Centralized Training (Critic sees all) and Decentralized Execution (Actor sees local + signal) is correctly enforced.
    *   **Discrete Actions**: The use of Gumbel-Softmax correctly adapts the continuous DDPG algorithm for discrete power control actions.

2.  **Critical Discrepancy (`actor_critic.py`)**:
    *   **The Issue**: The current `CriticNetwork` is implemented as a standard Multi-Layer Perceptron (MLP).
    *   **The Requirement**: Section 4.3 of the RP8 paper explicitly states: *"Given the dynamic nature of the system, we adopt **LSTM networks**... as the central critic to capture long-term dependencies in sequential data."*
    *   **Impact**: The current implementation lacks the temporal memory required by the paper, which prevents a 100% faithful reproduction.

### Action Plan

To achieve 100% paper fidelity, the following changes are required:
1.  **Modify `actor_critic.py`**: Implement an `LSTMCriticNetwork` class.
2.  **Update `self_maddpg.py`**: Integrate the LSTM critic, ensuring hidden states are managed correctly during the training loop.

## Required Code Changes for 100% Fidelity (LSTM Critic)

To address the critical discrepancy identified above and match Section 4.3 of the RP8 paper, the following specific code changes are required.

### 1. Network Architecture (`marl_agents/actor_critic.py`)
*   **Current State:** `CriticNetwork` uses `nn.Linear` layers (MLP).
*   **Required Change:** Implement `LSTMCriticNetwork`.
    *   **Layer:** Replace main hidden layers with `nn.LSTM`.
    *   **Input:** Change expected input from `(batch, features)` to `(batch, sequence_length, features)`.
    *   **Output:** Process the LSTM output (e.g., take the last time step) to produce the Q-value.

### 2. Data Storage (`utils.py`)
*   **Current State:** `ReplayBuffer` stores individual transitions `(s, a, r, s')` and samples them randomly. This breaks temporal correlations.
*   **Required Change:** Implement `RecurrentReplayBuffer` (or modify existing).
    *   **Storage:** Must store full episodes or maintain the order of transitions.
    *   **Sampling:** Must sample **sequences** (e.g., chunks of 10-20 consecutive steps) instead of isolated points. This is essential for training LSTMs to learn long-term dependencies.

### 3. Learning Algorithm (`marl_agents/self_maddpg.py`)
*   **Current State:** `learn()` function samples random batches and feeds them to the MLP Critic.
*   **Required Change:**
    *   **Initialization:** Instantiate `LSTMCriticNetwork` instead of `CriticNetwork`.
    *   **Data Handling:** Update `learn()` to request sequences from the buffer.
    *   **Training Loop:** Pass these sequences to the critic. Manage hidden states if necessary (though typically stateless training with fixed sequences is sufficient for this type of problem).

## Code Implementation Changes (LSTM Upgrade)

Summary of code modifications executed to achieve 100% paper fidelity by implementing the LSTM Critic architecture.

| File | Component | Change Description | Reason (Paper Section) |
| :--- | :--- | :--- | :--- |
| **`utils.py`** | `ReplayBuffer` | **Replaced** with `RecurrentReplayBuffer`. Added sequence sampling support. | Required for training LSTM networks (Section 4.3). |
| **`marl_agents/actor_critic.py`** | `CriticNetwork` | **Added** `LSTMCriticNetwork` class with `nn.LSTM` layers. | "We adopt LSTM networks... as the central critic" (Section 4.3). |
| **`marl_agents/self_maddpg.py`** | `__init__` | **Updated** to initialize `LSTMCriticNetwork` and `RecurrentReplayBuffer`. | Integration of LSTM components. |
| **`marl_agents/self_maddpg.py`** | `learn()` | **Rewrote** to sample sequences and compute loss over time steps. | Training logic must handle temporal sequences. |
| **`marl_agents/self_maddpg.py`** | `_soft_update_targets` | **Updated** to handle LSTM parameters. | Target network updates for LSTM. |
