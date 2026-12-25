"""Compare deterministic and stochastic PPO-guided Snake lookahead side by side.

Both games start from the same random state. For each move, each planner clones
its current environment, simulates legal first actions, and lets the same PPO
policy control each rollout. One planner uses argmax actions; the other samples
actions from the policy. Only the best first action is applied to each real game.

Run ``python test_snake_lookahead.py``. Press R to restart both; Q or Escape quits.
"""

import argparse
import copy
import sys
import warnings

import numpy as np
import torch

from snake import OBSERVATION_ENCODING, SnakeEnv
from train_snake import (
    CHECKPOINT_PATH,
    DEVICE,
    FRAME_STACK_SIZE,
    GRID_SIZE,
    ActorCritic,
    FrameStack,
    _as_tensor,
)

try:
    import pygame
except ImportError as exc:
    raise SystemExit("This script requires pygame: pip install pygame") from exc


CELL_SIZE = 24
MARGIN = 18
HEADER = 82
PANEL_HEIGHT = 156
BACKGROUND = (18, 22, 30)
PANEL_COLOR = (27, 32, 43)
TEXT_COLOR = (230, 235, 245)
CHOSEN_COLOR = (70, 230, 110)
ACTION_NAMES = ("Up", "Down", "Left", "Right")
ACTION_DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))


def load_agent(path, grid_size):
    checkpoint = torch.load(path, map_location=DEVICE)
    if checkpoint.get("observation_encoding") != OBSERVATION_ENCODING:
        warnings.warn(
            "This checkpoint was not marked as trained with the current "
            "neck-to-tail body encoding; retrain it for best results.",
            RuntimeWarning,
            stacklevel=2,
        )
    frame_stack = checkpoint.get("frame_stack_size", FRAME_STACK_SIZE)
    agent = ActorCritic(num_actions=4, in_channels=3 * frame_stack).to(DEVICE)
    agent.load_state_dict(checkpoint["model_state_dict"])
    agent.eval()
    return agent, checkpoint.get("grid_size", grid_size), frame_stack


def policy_output(agent, observation):
    """Return policy logits and critic value for one HWC observation."""
    tensor = _as_tensor(observation)
    features = agent.backbone(tensor)
    logits = agent.actor(features)[0]
    value = float(agent.critic(features).reshape(-1)[0].item())
    return logits, value


def legal_first_actions(env):
    """Return actions that do not request an immediate reversal."""
    reverse_direction = (-env.direction[0], -env.direction[1])
    reverse_action = ACTION_DIRECTIONS.index(reverse_direction)
    return [action for action in range(len(ACTION_NAMES)) if action != reverse_action]


def score_first_action(agent, current_env, first_action, horizon, gamma, mode, rng):
    """Roll out one root action with the selected policy mode and critic bootstrap."""
    simulated_env = copy.deepcopy(current_env)
    sim_seed = int(rng.integers(0, 2**32, dtype=np.uint64))
    simulated_env.env.seed(sim_seed)
    observation, reward, done, _ = simulated_env.step(first_action)
    total_return = float(reward)
    discount = gamma
    steps = 1

    while not done and steps < horizon:
        logits, _ = policy_output(agent, observation)
        if mode == "stochastic":
            probabilities = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            probabilities /= probabilities.sum()
            policy_action = int(rng.choice(len(ACTION_NAMES), p=probabilities))
        else:
            policy_action = int(logits.argmax().item())
        observation, reward, done, _ = simulated_env.step(policy_action)
        total_return += discount * float(reward)
        discount *= gamma
        steps += 1

    if not done:
        _, bootstrap_value = policy_output(agent, observation)
        total_return += discount * bootstrap_value
    return total_return


class LookaheadGame:
    """Real game state and policy-guided simulation planner."""

    def __init__(
        self,
        agent,
        grid_size,
        frame_stack_size,
        horizon,
        gamma,
        mode,
        seed,
        rollout_seed,
        rollouts,
    ):
        self.agent = agent
        self.horizon = horizon
        self.gamma = gamma
        self.mode = mode
        self.rollouts = rollouts if mode == "stochastic" else 1
        self.rollout_rng = np.random.default_rng(rollout_seed)
        self.env = FrameStack(
            SnakeEnv(grid_size=grid_size, cell_size=CELL_SIZE),
            count=frame_stack_size,
        )
        self.reset(seed)

    def reset(self, seed):
        self.observation, _ = self.env.reset(seed=seed)
        self.done = False
        self.total_reward = 0.0
        self.steps = 0
        self.action = None
        self.probs = np.zeros(len(ACTION_NAMES), dtype=np.float32)
        self.action_values = {}

    def step(self):
        if self.done:
            return

        with torch.no_grad():
            logits, _ = policy_output(self.agent, self.observation)
            self.probs = torch.softmax(logits, dim=-1).cpu().numpy()
            candidates = legal_first_actions(self.env.env)
            self.action_values = {
                action: float(
                    np.mean(
                        [
                            score_first_action(
                                self.agent,
                                self.env,
                                action,
                                self.horizon,
                                self.gamma,
                                self.mode,
                                self.rollout_rng,
                            )
                            for _ in range(self.rollouts)
                        ]
                    )
                )
                for action in candidates
            }
            self.action = max(
                candidates,
                key=lambda action: (self.action_values[action], self.probs[action]),
            )

        self.observation, reward, self.done, _ = self.env.step(self.action)
        self.total_reward += reward
        self.steps += 1

    @property
    def score(self):
        return self.env.env.score

    def frame(self):
        return self.env.env.render("rgb_array").swapaxes(0, 1)


def draw_panel(screen, font, small_font, game, x, y, board_width, horizon):
    pygame.draw.rect(
        screen,
        PANEL_COLOR,
        (x, y, board_width, PANEL_HEIGHT),
        border_radius=10,
    )
    title = "Deterministic rollouts" if game.mode == "deterministic" else "Stochastic rollouts"
    screen.blit(font.render(title, True, TEXT_COLOR), (x + 12, y + 9))
    mode_hint = "argmax" if game.mode == "deterministic" else f"sampled policy · {game.rollouts} rollouts/action"
    screen.blit(small_font.render(f"Horizon {horizon} · {mode_hint}", True, TEXT_COLOR), (x + 12, y + 34))

    bar_x = x + 12
    bar_width = board_width - 24
    for index, name in enumerate(ACTION_NAMES):
        row_y = y + 60 + index * 22
        value = game.action_values.get(index)
        label = f"{name}  P {game.probs[index]:.2f}"
        if value is not None:
            label += f"  Q {value:.2f}"
        color = CHOSEN_COLOR if game.action == index else TEXT_COLOR
        screen.blit(small_font.render(label, True, color), (bar_x, row_y))

    selected = "—" if game.action is None else ACTION_NAMES[game.action]
    screen.blit(small_font.render(f"Planned: {selected}", True, CHOSEN_COLOR), (x + board_width - 100, y + 9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH))
    parser.add_argument("--horizon", type=int, default=12, help="simulation steps per candidate action")
    parser.add_argument("--rollouts", type=int, default=4, help="stochastic simulations per first action")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be at least 1")
    if args.rollouts < 1:
        parser.error("--rollouts must be at least 1")
    if not 0.0 <= args.gamma <= 1.0:
        parser.error("--gamma must be between 0 and 1")
    if args.fps < 1:
        parser.error("--fps must be at least 1")

    agent, grid_size, frame_stack_size = load_agent(args.checkpoint, GRID_SIZE)
    grid_size = tuple(grid_size)
    seed_rng = np.random.default_rng(args.seed)
    paired_seed = int(seed_rng.integers(0, 2**32, dtype=np.uint64))
    games = [
        LookaheadGame(
            agent,
            grid_size,
            frame_stack_size,
            args.horizon,
            args.gamma,
            mode,
            paired_seed,
            int(seed_rng.integers(0, 2**32, dtype=np.uint64)),
            args.rollouts,
        )
        for mode in ("deterministic", "stochastic")
    ]

    pygame.init()
    pygame.display.set_caption("Snake PPO lookahead: deterministic vs stochastic")
    board_w = grid_size[0] * CELL_SIZE
    board_h = grid_size[1] * CELL_SIZE
    screen = pygame.display.set_mode(
        (
            3 * MARGIN + 2 * board_w,
            HEADER + board_h + MARGIN + PANEL_HEIGHT + MARGIN,
        )
    )
    font = pygame.font.Font(None, 26)
    small_font = pygame.font.Font(None, 21)
    clock = pygame.time.Clock()

    running = True
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_r:
                        paired_seed = int(seed_rng.integers(0, 2**32, dtype=np.uint64))
                        for game in games:
                            game.reset(paired_seed)

            with torch.no_grad():
                for game in games:
                    game.step()

            screen.fill(BACKGROUND)
            screen.blit(
                font.render(
                    "PPO lookahead comparison — same policy and shared start",
                    True,
                    TEXT_COLOR,
                ),
                (MARGIN, 10),
            )
            for index, game in enumerate(games):
                x = MARGIN + index * (board_w + MARGIN)
                status = "GAME OVER" if game.done else "playing"
                title = "Deterministic (argmax)" if game.mode == "deterministic" else "Stochastic (sampled)"
                screen.blit(font.render(title, True, TEXT_COLOR), (x, 42))
                screen.blit(
                    small_font.render(
                        f"Score {game.score} | steps {game.steps} | reward {game.total_reward:.1f} | {status}",
                        True,
                        TEXT_COLOR,
                    ),
                    (x, 64),
                )
                board_y = HEADER
                screen.blit(pygame.surfarray.make_surface(game.frame()), (x, board_y))
                draw_panel(
                    screen,
                    font,
                    small_font,
                    game,
                    x,
                    board_y + board_h + MARGIN,
                    board_w,
                    args.horizon,
                )
            pygame.display.flip()
            clock.tick(args.fps)
    finally:
        for game in games:
            game.env.close()
        pygame.quit()

    return 0


if __name__ == "__main__":
    sys.exit(main())
