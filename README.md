```
### Check for Albation
- in marl_agents/self_maddpg.py:
- def _get_coordination_signals(self, states, mode="soft"):
- try for mode : ["soft", "diag0", "diag1", "binary"]

---

## System Environment & Configuration

For comprehensive technical details about the WMN environment setup, see **[`ENVIRONMENT_GUIDE.md`](ENVIRONMENT_GUIDE.md)**.

**Quick Reference:**
- **Network:** 10 mesh nodes + 1 router in 50m × 50m grid
- **Power Range:** 74-97 dBm (per-node minimum varies)
- **Power Step:** 0.2 dBm (115 discrete levels for Node 7)
- **State Dimensions:** 4D per node [Power, Delay, Interference, SINR]
- **Actions:** 3 discrete {Increase, Decrease, Keep}
- **Protocol:** IEEE 802.11a/g (54 Mbps, SIFS=28μs, DIFS=128μs)
- **Delay Model:** Backoff mechanism (Paper Equation 4)

The environment guide includes:
- ✅ Detailed node configuration and placement
- ✅ Complete power management system explanation
- ✅ State space component descriptions
- ✅ IEEE 802.11 protocol parameter justification
- ✅ Function-by-function implementation details
- ✅ Numerical examples and usage demonstrations

---

## Paper-Exact Parameters (Table 1)

### Try for different Rewards
- in environment/wmn_env.py:
- def _calculate_reward(self, states, mode="balanced"):
- try for mode : ["balanced", "gaussian"]
```