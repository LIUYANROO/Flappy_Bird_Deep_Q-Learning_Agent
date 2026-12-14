"""Training and evaluation shared by both notebooks."""
from contextlib import closing
from datetime import datetime
from pathlib import Path
import random
import warnings

import flappy_bird_gymnasium  # Registers FlappyBird-v0
import gymnasium as gym
import pygame
import torch
from torch import nn
import yaml

from dqn import DQN
from experience_replay import ReplayMemory


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"


def load_sounds():
    try:
        pygame.mixer.init()
        return {
            name: pygame.mixer.Sound(str(ROOT / "audio" / f"{name}.wav"))
            for name in ("wing", "point", "swoosh", "hit", "die")
        }
    except (pygame.error, OSError) as error:
        warnings.warn(f"Audio unavailable, continuing silently: {error}")
        return {}


class Agent:
    def __init__(self, hyperparameter_set="flappybird1", *, double=None, dueling=None):
        with (ROOT / "hyperparameters.yml").open(encoding="utf-8") as file:
            params = yaml.safe_load(file)[hyperparameter_set]
        self.hyperparameter_set = hyperparameter_set
        self.env_id = params["env_id"]
        self.env_make_params = params.get("env_make_params", {})
        self.learning_rate_a = params["learning_rate_a"]
        self.discount_factor_g = params["discount_factor_g"]
        self.network_sync_rate = params["network_sync_rate"]
        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]
        self.epsilon_init = params["epsilon_init"]
        self.epsilon_decay = params["epsilon_decay"]
        self.epsilon_min = params["epsilon_min"]
        self.stop_on_reward = params["stop_on_reward"]
        self.fc1_nodes = params["fc1_nodes"]
        self.enable_double_dqn = params["enable_double_dqn"] if double is None else double
        self.enable_dueling_dqn = params["enable_dueling_dqn"] if dueling is None else dueling
        self.loss_fn = nn.MSELoss()
        self.pretrained = RUNS / f"{hyperparameter_set}.pt"

    def network(self, env):
        return DQN(env.observation_space.shape[0], env.action_space.n,
                   self.fc1_nodes, self.enable_dueling_dqn)

    def run(self, is_training=True, render=False, *, episodes=1, max_steps=None,
            checkpoint=None, output_dir=None, sound=False, seed=None):
        """Evaluate the bundled policy or train into a new directory.

        Pass checkpoint explicitly for a training warm start. Optimizer, replay
        and epsilon always start fresh. max_steps is a per-episode limit.
        """
        if episodes < 1 or (max_steps is not None and max_steps < 1):
            raise ValueError("episodes and max_steps must be positive")
        with closing(gym.make(self.env_id, render_mode="human" if render else None,
                              **self.env_make_params)) as env:
            policy = self.network(env)
            if not is_training and checkpoint is None:
                checkpoint = self.pretrained
            if checkpoint is not None:
                weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if ("fc_value.weight" in weights) != self.enable_dueling_dqn:
                    raise ValueError("Checkpoint and dueling setting disagree. "
                                     "Select matching weights or train a fresh policy.")
                policy.load_state_dict(weights)
            policy.train(is_training)
            if is_training:
                target = self.network(env)
                target.load_state_dict(policy.state_dict())
                self.optimizer = torch.optim.Adam(policy.parameters(), lr=self.learning_rate_a)
                memory = ReplayMemory(self.replay_memory_size)
                epsilon = self.epsilon_init
                since_sync = 0
                best = -float("inf")
                # Keep the published model, log and plot immutable.
                folder = Path(output_dir) if output_dir is not None else (
                    RUNS / "experiments" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                )
                folder.mkdir(parents=True, exist_ok=False)
                self.run_dir = folder
                model = folder / f"{self.hyperparameter_set}.pt"
                log = folder / f"{self.hyperparameter_set}.log"
            sounds = load_sounds() if render and sound else {}
            results = []
            if seed is not None:
                env.action_space.seed(seed)
            for episode in range(episodes):
                obs, info = env.reset(seed=seed if episode == 0 else None)
                state = torch.tensor(obs, dtype=torch.float32)
                total = 0.0
                steps = 0
                while total < self.stop_on_reward:
                    if is_training and random.random() < epsilon:
                        action = int(env.action_space.sample())
                    else:
                        with torch.no_grad():
                            action = policy(state).argmax().item()
                    obs, reward, terminated, truncated, info = env.step(action)
                    new_state = torch.tensor(obs, dtype=torch.float32)
                    steps += 1
                    total += float(reward)
                    if sounds:
                        if action == 1:
                            sounds["wing"].play()
                        if reward == 1:
                            sounds["point"].play()
                            sounds["swoosh"].play()
                        if terminated:
                            sounds["hit"].play()
                            sounds["die"].play()
                    if is_training:
                        # Time limits stop the episode but still allow bootstrapping.
                        memory.append((state, action, new_state, reward, terminated))
                        since_sync += 1
                    state = new_state
                    if terminated or truncated or (max_steps is not None and steps >= max_steps):
                        break

                row = dict(episode=episode, reward=total, score=info["score"], steps=steps)
                results.append(row)
                if not is_training:
                    continue
                # Save the policy that actually earned this reward, before updating.
                if total > best:
                    best = total
                    torch.save(policy.state_dict(), model)
                    with log.open("a", encoding="utf-8") as file:
                        print(f"{datetime.now():%m-%d %H:%M:%S}: New best reward "
                              f"{best:.1f} at episode {episode}", file=file)
                if len(memory) > self.mini_batch_size:
                    batch = memory.sample(self.mini_batch_size)
                    row["loss"] = self.optimize(batch, policy, target)
                    epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                    if since_sync > self.network_sync_rate:
                        target.load_state_dict(policy.state_dict())
                        since_sync = 0
            if is_training:
                torch.save(policy.state_dict(), folder / "last.pt")
            return results

    def targets(self, policy, target, new_states, rewards, terminations):
        # Each vector has shape [batch]. Mixing [batch, 1] with [batch]
        # would create a cross-product of different transitions.
        with torch.no_grad():
            next_q = target(new_states)
            if self.enable_double_dqn:
                actions = policy(new_states).argmax(dim=1, keepdim=True)
                next_values = next_q.gather(1, actions).squeeze(1)
            else:
                next_values = next_q.max(dim=1).values
            return rewards + self.discount_factor_g * next_values * (~terminations)

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        states, actions, new_states, rewards, terminations = zip(*mini_batch)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
        current = policy_dqn(torch.stack(states)).gather(1, actions).squeeze(1)
        expected = self.targets(policy_dqn, target_dqn, torch.stack(new_states),
                                torch.tensor(rewards, dtype=torch.float32),
                                torch.tensor(terminations, dtype=torch.bool))
        loss = self.loss_fn(current, expected)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
