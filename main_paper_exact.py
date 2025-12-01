"""
Paper-Exact Training Script
Follows RP8 paper's exact training methodology (Section 5)
All hyperparameters from Table 1
"""

from environment.wmn_env_paper import WMNEnvironmentPaper
from marl_agents.self_maddpg import SelfCoordinatedMADDPG
import matplotlib.pyplot as plt
import numpy as np
import torch
import csv
import os
from pathlib import Path


# ============================================================
# PAPER'S EXACT HYPERPARAMETERS (Table 1)
# ============================================================

PAPER_HYPERPARAMS = {
    # Training parameters 
    'N_EPISODES': 2000,          # Paper: N = 2000
    'T_MAX_STEPS': 200,          # Paper: T = 200
    'GAMMA': 0.99,               # Paper: γ = 0.99
    'TAU': 0.01,                 # Soft update (implied, standard value)
    
    # Learning rates
    'ACTOR_LR': 0.001,           # Paper: Actor learning rate = 0.001
    'CRITIC_LR': 0.01,           # Paper: Critic learning rate = 0.01
    
    # Refresh mechanism
    'REFRESH_THRESHOLD': 200,    # Paper: Refresh when avg reward ≥ 200
    
    # Random seeds (Paper: [100, 200, 300])
    #'RANDOM_SEEDS': [100, 200, 300],
    'RANDOM_SEEDS': [100],
    
    # Training settings
    'BATCH_SIZE': 64,
    'TRAINING_START_STEP': 500,  # Warm-up period
    
    # Environment
    'USE_WSN_DATA': True,        # Use WSN-DS for initialization
    
    # Ablation settings
    'REWARD_MODES': ['balanced', 'gaussian'],
}


def set_seeds(seed):
    """Set all random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def smooth(y, window=10):
    """Smooth curve using moving average."""
    if len(y) < window:
        return y
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode='same')


class PaperExactTrainer:
    """
    Trainer following RP8 paper's exact methodology.
    """
    
    def __init__(self, config, seed=100, reward_mode='balanced'):
        self.config = config
        self.seed = seed
        self.reward_mode = reward_mode
        
        # Output directory: results/mode/seed
        self.output_dir = Path(f'results/{reward_mode}/seed_{seed}')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set seeds
        set_seeds(seed)
        
        # Initialize environment (paper-exact) with specific reward mode
        self.env = WMNEnvironmentPaper(
            use_wsn_data=config['USE_WSN_DATA'],
            reward_mode=reward_mode
        )
        
        # Initialize MARL agent with paper's learning rates
        self.agent = SelfCoordinatedMADDPG(
            self.env,
            actor_lr=config['ACTOR_LR'],
            critic_lr=config['CRITIC_LR'],
            gamma=config['GAMMA'],
            tau=config['TAU']
        )
        
        # Metrics storage
        self.metrics = {
            'train_rewards': [],
            'train_powers': [],
            'train_delays': [],
            'train_aggregative': [],
            'test_rewards': [],
            'test_aggregative': [],
        }
        
        # Refresh tracking
        self.refresh_count = 0
        self.last_refresh_episode = 0
    
    def train(self):
        """
        Main training loop following paper's methodology.
        Paper: 2000 episodes × 200 steps
        """
        print(f"\n{'='*70}")
        print(f" TRAINING | Mode: {self.reward_mode} | Seed: {self.seed}")
        print(f"{'='*70}")
        print(f"Episodes: {self.config['N_EPISODES']}")
        print(f"Steps per episode: {self.config['T_MAX_STEPS']}")
        print(f"Gamma: {self.config['GAMMA']}")
        print(f"Actor LR: {self.config['ACTOR_LR']}")
        print(f"Critic LR: {self.config['CRITIC_LR']}")
        print(f"Refresh threshold: {self.config['REFRESH_THRESHOLD']}")
        print(f"{'='*70}\n")
        
        global_step = 0
        
        for episode in range(1, self.config['N_EPISODES'] + 1):
            states = self.env.reset()
            episode_reward = 0
            episode_powers = []
            episode_delays = []
            
            for  step in range(self.config['T_MAX_STEPS']):
                global_step += 1
                
                # Choose actions
                actions = self.agent.choose_actions(states)
                
                # Environment step
                next_states, reward, done, info = self.env.step(actions)
                
                # Store transition
                self.agent.buffer.push(states, actions, reward, next_states, done)
                
                # Learning (after warm-up)
                if global_step > self.config['TRAINING_START_STEP']:
                    self.agent.learn(self.config['BATCH_SIZE'])
                
                # Update metrics
                states = next_states
                episode_reward += reward
                episode_powers.append(info['total_power'])
                episode_delays.append(info['total_delay'])
                
                if done:
                    break
            
            # Episode statistics
            avg_power = np.mean(episode_powers)
            avg_delay = np.mean(episode_delays)
            aggregative = avg_power + avg_delay
            
            self.metrics['train_rewards'].append(episode_reward)
            self.metrics['train_powers'].append(avg_power)
            self.metrics['train_delays'].append(avg_delay)
            self.metrics['train_aggregative'].append(aggregative)
            
            # Check refresh mechanism (Paper: refresh when avg reward ≥ 200)
            if len(self.metrics['train_rewards']) >= 10:
                avg_reward_10 = np.mean(self.metrics['train_rewards'][-10:])
                
                if avg_reward_10 >= self.config['REFRESH_THRESHOLD']:
                    if episode - self.last_refresh_episode > 50:  # Don't refresh too often
                        self.refresh_count += 1
                        self.last_refresh_episode = episode
                        print(f"  [REFRESH {self.refresh_count}] Episode {episode}: Avg reward (10) = {avg_reward_10:.2f}")
            
            # Print progress
            if episode % 100 == 0 or episode == 1:
                avg_rew_100 = np.mean(self.metrics['train_rewards'][-100:]) if episode >= 100 else episode_reward
                print(f"Episode {episode:4d}/{self.config['N_EPISODES']} | "
                      f"Reward: {episode_reward:7.2f} | "
                      f"Avg(100): {avg_rew_100:7.2f} | "
                      f"Power: {avg_power:6.2f} | "
                      f"Delay: {avg_delay:6.4f} | "
                      f"Agg: {aggregative:6.2f}")
        
        print(f"\n{'='*70}")
        print(f" TRAINING COMPLETE (Mode: {self.reward_mode}, Seed: {self.seed})")
        print(f"{'='*70}")
        print(f"Final avg reward (last 100): {np.mean(self.metrics['train_rewards'][-100:]):.2f}")
        print(f"Total refreshes: {self.refresh_count}")
        print(f"{'='*70}\n")
        
        # Save model
        self.save_model()
    
    def test(self, n_episodes=200):
        """
        Test phase following paper's methodology.
        Deterministic evaluation.
        """
        print(f"\n{'='*70}")
        print(f" TESTING PHASE (Mode: {self.reward_mode}, Seed: {self.seed})")
        print(f"{'='*70}\n")
        
        # Set actors to eval mode
        for actor in self.agent.actors:
            actor.eval()
        
        test_rewards = []
        test_aggregatives = []
        
        for ep in range(1, n_episodes + 1):
            states = self.env.reset()
            episode_reward = 0
            episode_powers = []
            episode_delays = []
            
            for step in range(self.config['T_MAX_STEPS']):
                # Deterministic actions (argmax)
                states_tensor = torch.tensor(states, dtype=torch.float32).unsqueeze(0)
                coord_signals = self.agent._get_coordination_signals(states_tensor)
                actions = []
                
                for i in range(self.agent.N):
                    local_state = states_tensor[:, i, :]
                    coord_signal = coord_signals[:, i, :]
                    probs = self.agent.actors[i](local_state, coord_signal)
                    action = torch.argmax(probs, dim=1).item()
                    actions.append(action)
                
                next_states, reward, done, info = self.env.step(actions)
                
                episode_reward += reward
                episode_powers.append(info['total_power'])
                episode_delays.append(info['total_delay'])
                
                states = next_states
                if done:
                    break
            
            avg_power = np.mean(episode_powers)
            avg_delay = np.mean(episode_delays)
            aggregative = avg_power + avg_delay
            
            test_rewards.append(episode_reward)
            test_aggregatives.append(aggregative)
            
            if ep % 50 == 0 or ep == 1:
                print(f"Test Episode {ep:3d}/{n_episodes} | "
                      f"Reward: {episode_reward:7.2f} | "
                      f"Aggregative: {aggregative:6.2f}")
        
        self.metrics['test_rewards'] = test_rewards
        self.metrics['test_aggregative'] = test_aggregatives
        
        print(f"\n{'='*70}")
        print(f" TEST RESULTS (Mode: {self.reward_mode}, Seed: {self.seed})")
        print(f"{'='*70}")
        print(f"Avg test reward: {np.mean(test_rewards):.2f} ± {np.std(test_rewards):.2f}")
        print(f"Avg aggregative indicator: {np.mean(test_aggregatives):.2f} ± {np.std(test_aggregatives):.2f}")
        print(f"{'='*70}\n")
        
        # Set back to train mode
        for actor in self.agent.actors:
            actor.train()
    
    def save_model(self):
        """Save trained models."""
        model_path = self.output_dir / 'model.pth'
        torch.save({
            'actors': [actor.state_dict() for actor in self.agent.actors],
            'critics': [critic.state_dict() for critic in self.agent.critics],
            'seed': self.seed,
            'reward_mode': self.reward_mode,
        }, model_path)
        print(f"Model saved to: {model_path}")
    
    def save_metrics(self):
        """Save all training/testing metrics."""
        # Training metrics
        train_file = self.output_dir / 'train_metrics.csv'
        with open(train_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Episode', 'Reward', 'Power', 'Delay', 'Aggregative'])
            for i in range(len(self.metrics['train_rewards'])):
                writer.writerow([
                    i + 1,
                    self.metrics['train_rewards'][i],
                    self.metrics['train_powers'][i],
                    self.metrics['train_delays'][i],
                    self.metrics['train_aggregative'][i]
                ])
        
        # Testing metrics
        if self.metrics['test_rewards']:
            test_file = self.output_dir / 'test_metrics.csv'
            with open(test_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Episode', 'Reward', 'Aggregative'])
                for i in range(len(self.metrics['test_rewards'])):
                    writer.writerow([
                        i + 1,
                        self.metrics['test_rewards'][i],
                        self.metrics['test_aggregative'][i]
                    ])
        
        print(f"Metrics saved to: {self.output_dir}")
    
    def plot_results(self):
        """Generate plots following paper's style (Figure 4)."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        episodes_train = np.arange(1, len(self.metrics['train_rewards']) + 1)
        
        # (a) Training Reward
        ax = axes[0, 0]
        ax.plot(episodes_train, smooth(self.metrics['train_rewards'], 100), 
                label='Reward (smoothed)', linewidth=2, color='blue')
        ax.scatter(episodes_train[::50], self.metrics['train_rewards'][::50],
                  s=10, alpha=0.3, color='gray')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title(f'(a) Training Reward (Mode: {self.reward_mode})')
        ax.grid(alpha=0.3)
        ax.legend()
        
        # (b) Training Aggregative Indicator (Power + Delay)
        ax = axes[0, 1]
        ax.plot(episodes_train, smooth(self.metrics['train_aggregative'], 100),
                label='Aggregative Indicator', linewidth=2, color='red')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Power + Delay (Aggregative)')
        ax.set_title(f'(b) Training Aggregative (Mode: {self.reward_mode})')
        ax.grid(alpha=0.3)
        ax.legend()
        
        # (c) Test Reward
        if self.metrics['test_rewards']:
            ax = axes[1, 0]
            episodes_test = np.arange(1, len(self.metrics['test_rewards']) + 1)
            ax.plot(episodes_test, smooth(self.metrics['test_rewards'], 20),
                    label='Test Reward', linewidth=2, color='green')
            ax.set_xlabel('Test Episode')
            ax.set_ylabel('Reward')
            ax.set_title(f'(c) Test Reward (Mode: {self.reward_mode})')
            ax.grid(alpha=0.3)
            ax.legend()
        
        # (d) Test Aggregative Indicator
        if self.metrics['test_aggregative']:
            ax = axes[1, 1]
            ax.plot(episodes_test, smooth(self.metrics['test_aggregative'], 20),
                    label='Test Aggregative', linewidth=2, color='orange')
            ax.set_xlabel('Test Episode')
            ax.set_ylabel('Power + Delay (Aggregative)')
            ax.set_title(f'(d) Test Aggregative (Mode: {self.reward_mode})')
            ax.grid(alpha=0.3)
            ax.legend()
        
        plt.tight_layout()
        plot_file = self.output_dir / 'results.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Plots saved to: {plot_file}")
        plt.close()


def main():
    """
    Main entry point.
    Run experiments with all 3 seeds as per paper.
    """
    print("\n" + "="*70)
    print(" RP8 PAPER-EXACT TRAINING")
    print(" Following Section 5 methodology")
    print("="*70)
    print(f"Random seeds: {PAPER_HYPERPARAMS['RANDOM_SEEDS']}")
    print(f"Episodes: {PAPER_HYPERPARAMS['N_EPISODES']}")
    print(f"Steps: {PAPER_HYPERPARAMS['T_MAX_STEPS']}")
    print(f"Reward Modes: {PAPER_HYPERPARAMS['REWARD_MODES']}")
    print("="*70 + "\n")
    
    all_results = []
    
    # Iterate over reward modes
    for mode in PAPER_HYPERPARAMS['REWARD_MODES']:
        print(f"\n{'*'*70}")
        print(f" STARTING EXPERIMENTS FOR MODE: {mode}")
        print(f"{'*'*70}\n")
        
        # Run with all 3 seeds (Paper: [100, 200, 300])
        for seed in PAPER_HYPERPARAMS['RANDOM_SEEDS']:
            print(f"\n{'#'*70}")
            print(f"# EXPERIMENT: Mode={mode}, Seed={seed}")
            print(f"{'#'*70}\n")
            
            trainer = PaperExactTrainer(PAPER_HYPERPARAMS, seed=seed, reward_mode=mode)
            
            # Training phase
            trainer.train()
            
            # Testing phase
            trainer.test(n_episodes=200)
            
            # Save results
            trainer.save_metrics()
            trainer.plot_results()
            
            # Collect summary
            all_results.append({
                'mode': mode,
                'seed': seed,
                'final_train_reward': np.mean(trainer.metrics['train_rewards'][-100:]),
                'avg_test_reward': np.mean(trainer.metrics['test_rewards']),
                'avg_test_aggregative': np.mean(trainer.metrics['test_aggregative']),
            })
    
    # Summary across all seeds and modes
    print("\n" + "="*70)
    print(" SUMMARY ACROSS ALL EXPERIMENTS")
    print("="*70)
    
    for mode in PAPER_HYPERPARAMS['REWARD_MODES']:
        print(f"\n--- Mode: {mode} ---")
        mode_results = [r for r in all_results if r['mode'] == mode]
        
        for result in mode_results:
            print(f"Seed {result['seed']}: "
                  f"Final Train Reward = {result['final_train_reward']:.2f}, "
                  f"Avg Test Reward = {result['avg_test_reward']:.2f}, "
                  f"Avg Test Aggregative = {result['avg_test_aggregative']:.2f}")
        
        # Overall statistics for this mode
        train_rewards = [r['final_train_reward'] for r in mode_results]
        test_rewards = [r['avg_test_reward'] for r in mode_results]
        test_aggregatives = [r['avg_test_aggregative'] for r in mode_results]
        
        print(f"Average Stats for {mode}:")
        print(f"  Train Reward: {np.mean(train_rewards):.2f} ± {np.std(train_rewards):.2f}")
        print(f"  Test Reward: {np.mean(test_rewards):.2f} ± {np.std(test_rewards):.2f}")
        print(f"  Test Aggregative: {np.mean(test_aggregatives):.2f} ± {np.std(test_aggregatives):.2f}")

    print("="*70 + "\n")
    
    print("[OK] All experiments complete!")
    print(f"Results saved to: results/")


if __name__ == '__main__':
    main()
