# RP8: Self-Coordinated MADDPG for Wireless Mesh Networks

This repository contains the **100% Paper-Exact Implementation** of the RP8 research paper: *"Self-Coordinated Multi-Agent Deep Reinforcement Learning for Power Control in Wireless Mesh Networks"*.

## 📚 Documentation Index

The documentation has been organized into the `explanations/` folder for clarity.

### 🚀 Getting Started
*   **[Environment Guide](explanations/ENVIRONMENT_GUIDE.md)**: Complete setup details, node configuration, and power management.
*   **[Training & Evaluation Guide](explanations/TRAINING_EVALUATION_GUIDE.md)**: How to run experiments, hyperparameters, and evaluation metrics.

### 🧠 Core Concepts
*   **[Technical Documentation](explanations/TECHNICAL_DOCUMENTATION.md)**: Comprehensive theoretical foundations and WSN-DS dataset analysis.
*   **[MARL Algorithm Guide](explanations/MARL_ALGORITHM_GUIDE.md)**: Deep dive into the Self-Coordinated MADDPG algorithm and Actor-Critic architecture.
*   **[Advanced Concepts](explanations/ADVANCED_CONCEPTS.md)**: IEEE 802.11 protocol details, signal propagation, and convergence theory.

### 💻 Code & Implementation
*   **[Function Reference](explanations/FUNCTION_REFERENCE.md)**: Complete API documentation for all functions.
*   **[Changes & Implementation Details](explanations/CHANGES.md)**: Tracked changes, including the critical LSTM Critic upgrade.
*   **[Paper-to-Code Mapping](explanations/PAPER_TO_CODE_MAPPING.md)**: Exact mapping of paper sections to code lines.
*   **[Code Fidelity Analysis](explanations/CODE_FIDELITY_ANALYSIS.md)**: Quantitative compliance report (100% Match).

---

## ⚡ Quick Start

### 1. Run Paper-Exact Training
```bash
python main_paper_exact.py
```
This runs the experiment with **3 random seeds** (100, 200, 300) as specified in the paper.

### 2. Key Hyperparameters (Table 1)
*   **Episodes:** 2000
*   **Steps:** 200
*   **Gamma:** 0.99
*   **Critic LR:** 0.01
*   **Grid:** 50m × 50m (10 nodes)

---

## 🔍 Ablation Studies

### Coordination Modes
In `marl_agents/self_maddpg.py`, modify `_get_coordination_signals(mode=...)`:
*   `"soft"` (Default: Attention-based)
*   `"diag0"` (No self-influence)
*   `"diag1"` (Only self-influence)
*   `"binary"` (Limited adjacency)

### Reward Functions
In `environment/wmn_env_paper.py`, modify `_calculate_reward(mode=...)`:
*   `"balanced"` (Default: Paper's objective)
*   `"gaussian"` (Alternative fitness function)