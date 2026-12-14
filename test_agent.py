"""Run with python -m unittest -v from the repository root."""
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import torch

from agent import Agent, RUNS, load_sounds, pygame
from dqn import DQN
from experience_replay import ReplayMemory


class AgentTests(unittest.TestCase):
    def test_targets_are_per_transition(self):
        # Policy picks action 1 on row zero. Target would pick action 0.
        states = torch.zeros(3, 12)
        rewards = torch.tensor([1., 2., -1.])
        done = torch.tensor([False, False, True])

        def policy(x):
            return torch.tensor([[1., 4.], [5., 2.], [0., 1.]])

        def target(x):
            return torch.tensor([[8., 3.], [4., 1.], [8., 9.]])

        for double, bootstrap in [(False, 8.), (True, 3.)]:
            agent = Agent(double=double, dueling=False)
            actual = agent.targets(policy, target, states, rewards, done)
            gamma = agent.discount_factor_g
            expected = torch.tensor([1 + gamma * bootstrap, 2 + gamma * 4, -1.])
            torch.testing.assert_close(actual, expected)

    def test_dueling_identity_and_single_observation(self):
        model = DQN(12, 2, enable_dueling_dqn=True)
        x = torch.randn(5, 12)
        features = model.fc1(x).relu()
        value = model.value(model.fc_value(features).relu())
        advantage = model.advantages(model.fc_advantages(features).relu())
        q = model(x)
        torch.testing.assert_close(q.mean(1, keepdim=True), value)
        torch.testing.assert_close(q[:, 0] - q[:, 1], advantage[:, 0] - advantage[:, 1])
        torch.testing.assert_close(model(x[0]), q[0])

    def test_replay_and_gradient_updates(self):
        random.seed(42)
        torch.manual_seed(42)
        memory = ReplayMemory(32)
        for i in range(36):
            memory.append((torch.randn(12), i % 2, torch.randn(12), 1.0, i % 3 == 0))
        self.assertEqual(len(memory), 32)
        for double in (False, True):
            for dueling in (False, True):
                with self.subTest(double=double, dueling=dueling):
                    agent = Agent(double=double, dueling=dueling)
                    policy = DQN(12, 2, agent.fc1_nodes, dueling)
                    target = DQN(12, 2, agent.fc1_nodes, dueling)
                    agent.optimizer = torch.optim.Adam(policy.parameters(), lr=agent.learning_rate_a)
                    before = policy.fc1.weight.detach().clone()
                    loss = agent.optimize(memory.sample(32), policy, target)
                    self.assertTrue(math.isfinite(loss))
                    self.assertFalse(torch.equal(before, policy.fc1.weight))
                    self.assertTrue(all(p.grad is None for p in target.parameters()))

    def test_checkpoint_roundtrip_and_protection(self):
        agent = Agent()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            history = agent.run(episodes=3, checkpoint=agent.pretrained, output_dir=folder, seed=42)
            self.assertTrue(any("loss" in row for row in history))
            for name in ("last.pt", "flappybird1.pt"):
                row = agent.run(False, checkpoint=folder / name, max_steps=4)[0]
                self.assertEqual(row["steps"], 4)
            with self.assertRaises(FileExistsError):
                agent.run(output_dir=folder)
            with self.assertRaises(FileNotFoundError):
                agent.run(False, checkpoint=folder / "absent.pt")
        with self.assertRaises(ValueError):
            Agent(dueling=False).run(False)
        self.assertEqual(agent.pretrained.parent, RUNS)

    def test_truncation(self):
        agent = Agent()
        agent.env_make_params["max_episode_steps"] = 2
        rows = agent.run(False, episodes=2, seed=42)
        self.assertEqual([r["steps"] for r in rows], [2, 2])

    def test_render_and_audio(self):
        self.assertEqual(len(load_sounds()), 5)
        row = Agent().run(False, render=True, sound=True, max_steps=3)[0]
        self.assertEqual(row["steps"], 3)
        self.assertFalse(pygame.display.get_init())
        with patch.object(pygame.mixer, "init", side_effect=pygame.error("no audio")):
            with self.assertWarns(UserWarning):
                self.assertEqual(load_sounds(), {})


if __name__ == "__main__":
    unittest.main()
