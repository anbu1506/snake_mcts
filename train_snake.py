"""Train the SnakeEnv in :mod:`snake` with Proximal Policy Optimization."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from snake import OBSERVATION_ENCODING, SnakeEnv


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LEARNING_RATE = 1e-4
BATCH_SIZE = 2048
MINI_BATCH_SIZE = 256
UPDATE_EPOCHS = 5
GAMMA = 0.99
GAE_LAMBDA = 0.95
ENTROPY_COEF = 0.03
MAX_GRAD_NORM = 0.5
CLIP_COEF = 0.2
FRAME_STACK_SIZE = 1
GRID_SIZE = (20, 20)
CHECKPOINT_PATH = Path("snake_ppo_simple_reward.pth")


class FrameStack:
    """Stack recent channel-map observations without altering their values."""

    def __init__(self, env, count=FRAME_STACK_SIZE):
        self.env = env
        self.count = count
        self.frames = deque(maxlen=count)
        self.observation_space = env.observation_space

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.frames.clear()
        for _ in range(self.count):
            self.frames.append(observation)
        return self._observation(), info

    def step(self, action):
        result = self.env.step(action)
        if len(result) == 5:
            observation, reward, terminated, truncated, info = result
            done = bool(terminated or truncated)
        else:
            observation, reward, done, info = result
            done = bool(done)

        self.frames.append(observation)
        return self._observation(), float(reward), done, info

    def _observation(self):
        return np.concatenate(tuple(self.frames), axis=-1)

    def close(self):
        self.env.close()


class ActorCritic(nn.Module):
    """Actor-critic for a 20x20 grid observation."""

    def __init__(self, num_actions, in_channels):
        super().__init__()
        self.backbone = nn.Sequential(
            self._init(nn.Conv2d(in_channels, 32, 3, padding=1)), nn.ReLU(),  # 20x20
            self._init(nn.Conv2d(32, 64, 3, padding=1)), nn.ReLU(),           # 20x20
            self._init(nn.Conv2d(64, 64, 3, stride=2, padding=1)), nn.ReLU(), # 10x10
            self._init(nn.Conv2d(64, 64, 3, padding=1)), nn.ReLU(),           # 10x10
            self._init(nn.Conv2d(64, 32, 1)), nn.ReLU(),                      # fewer channels
            nn.Flatten(),
            self._init(nn.Linear(32 * 10 * 10, 512)), nn.ReLU(),
        )
        self.actor = self._init(nn.Linear(512, num_actions), gain=0.01)
        self.critic = self._init(nn.Linear(512, 1), gain=1.0)

    @staticmethod
    def _init(layer, gain=2 ** 0.5):
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)
        return layer

    def get_value(self, observations):
        return self.critic(self.backbone(observations.float()))

    def get_action_and_value(self, observations, action=None):
        features = self.backbone(observations.float())
        distribution = torch.distributions.Categorical(logits=self.actor(features))
        if action is None:
            action = distribution.sample()
        return (action, distribution.log_prob(action),
                distribution.entropy(), self.critic(features))


def _as_tensor(observation):
    """Convert an HWC observation into a batched CHW tensor on the device."""
    return (
        torch.as_tensor(observation, dtype=torch.float32, device=DEVICE)
        .permute(2, 0, 1)
        .unsqueeze(0)
    )


def train(total_updates=1000, batch_size=BATCH_SIZE):
    """Train a PPO agent against the channel-map environment in ``snake.py``."""
    if batch_size <= 0 or batch_size % MINI_BATCH_SIZE != 0:
        raise ValueError(
            f"batch_size must be a positive multiple of {MINI_BATCH_SIZE}"
        )

    env = FrameStack(SnakeEnv(grid_size=GRID_SIZE))
    observation, _ = env.reset()
    channels = observation.shape[-1]
    agent = ActorCritic(
        num_actions=env.env.action_space.n,
        in_channels=channels,
    ).to(DEVICE)
    optimizer = torch.optim.Adam(agent.parameters(), lr=LEARNING_RATE, eps=1e-5)

    observations = torch.zeros(
        (batch_size, channels, GRID_SIZE[0], GRID_SIZE[1]), device=DEVICE
    )
    actions = torch.zeros(batch_size, dtype=torch.long, device=DEVICE)
    logprobs = torch.zeros(batch_size, device=DEVICE)
    rewards = torch.zeros(batch_size, device=DEVICE)
    dones = torch.zeros(batch_size, device=DEVICE)
    values = torch.zeros(batch_size, device=DEVICE)

    next_observation = _as_tensor(observation)
    next_done = torch.zeros(1, device=DEVICE)
    episode_return = 0.0
    recent_episode_returns = deque(maxlen=20)
    print(f"Training snake.py environment on {DEVICE}...")

    try:
        for update in range(1, total_updates + 1):
            for step in range(batch_size):
                observations[step] = next_observation
                dones[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(
                        next_observation
                    )
                actions[step] = action
                logprobs[step] = logprob

                next_observation_np, reward, done, _ = env.step(action.item())
                rewards[step] = reward
                episode_return += reward
                next_done = torch.tensor([done], dtype=torch.float32, device=DEVICE)
                next_observation = _as_tensor(next_observation_np)
                values[step] = value.flatten()

                if done:
                    recent_episode_returns.append(episode_return)
                    episode_return = 0.0
                    next_observation_np, _ = env.reset()
                    next_observation = _as_tensor(next_observation_np)

            with torch.no_grad():
                next_value = agent.get_value(next_observation).reshape(1)
                advantages = torch.zeros_like(rewards)
                last_advantage = 0.0
                for step in reversed(range(batch_size)):
                    if step == batch_size - 1:
                        next_nonterminal = 1.0 - next_done
                        following_value = next_value
                    else:
                        next_nonterminal = 1.0 - dones[step + 1]
                        following_value = values[step + 1]
                    delta = (
                        rewards[step]
                        + GAMMA * following_value * next_nonterminal
                        - values[step]
                    )
                    last_advantage = (
                        delta
                        + GAMMA
                        * GAE_LAMBDA
                        * next_nonterminal
                        * last_advantage
                    )
                    advantages[step] = last_advantage
                returns = advantages + values

            indices = np.arange(batch_size)
            loss_totals = {"policy": 0.0, "value": 0.0, "entropy": 0.0}
            minibatch_count = 0
            for _ in range(UPDATE_EPOCHS):
                np.random.shuffle(indices)
                for start in range(0, batch_size, MINI_BATCH_SIZE):
                    batch_indices = indices[start : start + MINI_BATCH_SIZE]
                    _, new_logprob, entropy, new_value = agent.get_action_and_value(
                        observations[batch_indices], actions[batch_indices]
                    )
                    ratio = (new_logprob - logprobs[batch_indices]).exp()
                    batch_advantages = advantages[batch_indices]
                    batch_advantages = (
                        batch_advantages - batch_advantages.mean()
                    ) / (batch_advantages.std(unbiased=False) + 1e-8)

                    policy_loss_unclipped = -batch_advantages * ratio
                    policy_loss_clipped = -batch_advantages * torch.clamp(
                        ratio, 1.0 - CLIP_COEF, 1.0 + CLIP_COEF
                    )
                    policy_loss = torch.maximum(
                        policy_loss_unclipped, policy_loss_clipped
                    ).mean()

                    new_value = new_value.view(-1)
                    clipped_value = values[batch_indices] + torch.clamp(
                        new_value - values[batch_indices],
                        -CLIP_COEF,
                        CLIP_COEF,
                    )
                    value_loss = 0.5 * torch.maximum(
                        (new_value - returns[batch_indices]).square(),
                        (clipped_value - returns[batch_indices]).square(),
                    ).mean()
                    entropy_mean = entropy.mean()
                    loss = (
                        policy_loss
                        - ENTROPY_COEF * entropy_mean
                        + 0.5 * value_loss
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD_NORM)
                    optimizer.step()

                    loss_totals["policy"] += policy_loss.item()
                    loss_totals["value"] += value_loss.item()
                    loss_totals["entropy"] += entropy_mean.item()
                    minibatch_count += 1

            if update % 5 == 0 or update == total_updates:
                average_loss = {
                    name: value / minibatch_count
                    for name, value in loss_totals.items()
                }
                recent_return = (
                    float(np.mean(recent_episode_returns))
                    if recent_episode_returns
                    else float("nan")
                )
                print(
                    f"Update {update}/{total_updates} | "
                    f"batch reward: {rewards.sum().item():.2f} | "
                    f"recent episode return: {recent_return:.2f} | "
                    f"policy loss: {average_loss['policy']:.4f} | "
                    f"value loss: {average_loss['value']:.4f} | "
                    f"entropy: {average_loss['entropy']:.4f}"
                )
                torch.save(
                    {
                        "update": update,
                        "model_state_dict": agent.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "grid_size": GRID_SIZE,
                        "frame_stack_size": FRAME_STACK_SIZE,
                        "observation_encoding": OBSERVATION_ENCODING,
                    },
                    CHECKPOINT_PATH,
                )
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Train Snake with PPO.")
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    train(total_updates=args.updates, batch_size=args.batch_size)


if __name__ == "__main__":
    main()