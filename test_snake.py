"""Watch the saved PPO policy play Snake: deterministic vs stochastic, side by side.

Run with ``python test_snake_policy.py``. Press R to restart both games,
Escape/Q to quit.
"""

import argparse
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
BACKGROUND = (18, 22, 30)
TEXT_COLOR = (230, 235, 245)
POLICY_CHANNEL_COLORS = (
    (255, 70, 70),  # head
    (70, 230, 110),  # body
    (70, 150, 255),  # food
)


ACTION_NAMES = ("Up", "Down", "Left", "Right")  # matches SnakeEnv action ids
BAR_ROW = 22
BAR_COLOR = (70, 150, 255)
CHOSEN_COLOR = (70, 230, 110)


def draw_probs(screen, font, game, x, y, width):
    """Draw one horizontal bar per action; the chosen action is highlighted."""
    label_w = 60
    bar_w = width - label_w - 60
    for index, name in enumerate(ACTION_NAMES):
        row_y = y + index * BAR_ROW
        prob = 0.0 if game.probs is None else float(game.probs[index])
        color = CHOSEN_COLOR if game.action == index else BAR_COLOR
        screen.blit(font.render(name, True, TEXT_COLOR), (x, row_y))
        pygame.draw.rect(screen, (45, 52, 66), (x + label_w, row_y + 2, bar_w, BAR_ROW - 6))
        pygame.draw.rect(screen, color, (x + label_w, row_y + 2, int(bar_w * prob), BAR_ROW - 6))
        screen.blit(
            font.render(f"{prob:.2f}", True, TEXT_COLOR), (x + label_w + bar_w + 8, row_y)
        )


class Game:
    """One environment plus the policy action mode used to drive it."""

    def __init__(self, agent, grid_size, frame_stack_size, deterministic, seed):
        self.agent = agent
        self.deterministic = deterministic
        self.frame_stack_size = frame_stack_size
        self.env = FrameStack(
            SnakeEnv(grid_size=grid_size, cell_size=CELL_SIZE),
            count=frame_stack_size,
        )
        self.reset(seed=seed)

    def reset(self, seed=None):
        self.observation, _ = self.env.reset(seed=seed)
        self.done = False
        self.total_reward = 0.0
        self.steps = 0
        self.probs = None
        self.action = None

    def step(self):
        if self.done:
            return
        with torch.no_grad():
            tensor = _as_tensor(self.observation)
            logits = self.agent.actor(self.agent.backbone(tensor))
            probs = torch.softmax(logits, dim=-1)[0]
            if self.deterministic:
                action = int(probs.argmax().item())
            else:
                action = int(torch.multinomial(probs, 1).item())
        self.probs = probs.cpu().numpy()
        self.action = action
        self.observation, reward, self.done, _ = self.env.step(action)
        self.total_reward += reward
        self.steps += 1

    @property
    def score(self):
        return self.env.env.score

    def frame(self):
        # render() returns (height, width, 3); pygame surfaces want (width, height).
        return self.env.env.render("rgb_array").swapaxes(0, 1)

    def policy_frame(self, frame_index):
        """Colorize one exact head/body/food triplet from the model input."""
        channels = self.observation[
            ..., frame_index * 3 : (frame_index + 1) * 3
        ].transpose(1, 0, 2)
        body_color = np.asarray(POLICY_CHANNEL_COLORS[1], dtype=np.float32)
        image = (channels[:, :, 1, None] * body_color).astype(np.uint8)
        image[channels[:, :, 0] > 0] = POLICY_CHANNEL_COLORS[0]
        image[channels[:, :, 2] > 0] = POLICY_CHANNEL_COLORS[2]
        image = np.repeat(np.repeat(image, CELL_SIZE, axis=0), CELL_SIZE, axis=1)
        return image.swapaxes(0, 1)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH))
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    agent, grid_size, frame_stack_size = load_agent(args.checkpoint, GRID_SIZE)
    grid_size = tuple(grid_size)
    seed_rng = np.random.default_rng(args.seed)
    paired_seed = int(seed_rng.integers(0, 2**32, dtype=np.uint64))

    pygame.init()
    pygame.display.set_caption(
        "Snake PPO: V toggles policy input, F cycles stacked frames, Q quits"
    )
    board_w = grid_size[0] * CELL_SIZE
    board_h = grid_size[1] * CELL_SIZE
    screen = pygame.display.set_mode(
        (3 * MARGIN + 2 * board_w, HEADER + board_h + MARGIN + len(ACTION_NAMES) * BAR_ROW)
    )
    font = pygame.font.Font(None, 26)
    small_font = pygame.font.Font(None, 20)
    clock = pygame.time.Clock()

    games = [
        Game(agent, grid_size, frame_stack_size, deterministic=True, seed=paired_seed),
        Game(agent, grid_size, frame_stack_size, deterministic=False, seed=paired_seed),
    ]
    titles = ("Deterministic (argmax)", "Stochastic (sampled)")
    show_policy_input = True
    policy_frame_index = frame_stack_size - 1

    running = True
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
                        game.reset(seed=paired_seed)
                elif event.key == pygame.K_v:
                    show_policy_input = not show_policy_input
                elif event.key == pygame.K_f and frame_stack_size > 1:
                    policy_frame_index = (policy_frame_index + 1) % frame_stack_size

        for game in games:
            game.step()

        screen.fill(BACKGROUND)
        for index, (game, title) in enumerate(zip(games, titles)):
            x = MARGIN + index * (board_w + MARGIN)
            status = "GAME OVER" if game.done else "playing"
            screen.blit(font.render(title, True, TEXT_COLOR), (x, 10))
            screen.blit(
                font.render(
                    f"score {game.score} | steps {game.steps} | "
                    f"reward {game.total_reward:.1f} | {status}",
                    True,
                    TEXT_COLOR,
                ),
                (x, 34),
            )
            if show_policy_input:
                frame_label = f"frame {policy_frame_index + 1}/{frame_stack_size}"
                view = game.policy_frame(policy_frame_index)
                view_label = (
                    f"Policy channels: {frame_label} | head / body gradient / food"
                )
            else:
                view = game.frame()
                view_label = "Game render | V: policy channels, F: stack frame"
            screen.blit(small_font.render(view_label, True, TEXT_COLOR), (x, 58))
            screen.blit(pygame.surfarray.make_surface(view), (x, HEADER))
            draw_probs(screen, font, game, x, HEADER + board_h + 8, board_w)

        pygame.display.flip()
        clock.tick(args.fps)

    for game in games:
        game.env.close()
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
