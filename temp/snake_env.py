import os
import random
from typing import Optional, Tuple

import numpy as np

# Prefer gymnasium (newer fork) when available, otherwise fall back to gym
try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_LIB = "gymnasium"
except Exception:
    try:
        import gym
        from gym import spaces
        GYM_LIB = "gym"
    except Exception:
        raise ImportError("The gym or gymnasium package is required for snake_env. Install with 'pip install gym' or 'pip install gymnasium'")


class SnakeEnv(gym.Env):
    """A simple Snake environment providing pixel observations.

    Action mapping (Discrete(4)):
        0: UP
        1: DOWN
        2: LEFT
        3: RIGHT

    Render modes:
        - None: no rendering (headless)
        - "rgb_array": returns numpy array observations (H, W, 3) in step() when requested
        - "human": opens a pygame window for interactive play
    """

    metadata = {"render_modes": [None, "rgb_array", "human"], "render_fps": 30}

    def __init__(self, render_mode: Optional[str] = None, grid_size: Tuple[int, int] = (30, 20), cell_size: int = 20):
        self.render_mode = render_mode
        self.grid_width, self.grid_height = grid_size
        self.cell_size = cell_size
        self.width = self.grid_width * self.cell_size
        self.height = self.grid_height * self.cell_size

        # Action space and observation space (pixel RGB)
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.grid_height * self.cell_size, self.grid_width * self.cell_size, 3),
            dtype=np.uint8,
        )
        
        self.steps_since_food = 0
        self.max_steps_without_food = 1000  # you can tune this

        # Lazy imports for pygame so headless mode can set SDL_VIDEODRIVER
        self._pygame_inited = False
        self._display_surf = None
        self._surface = None

        # Initialize game state
        self._rng = random.Random()
        self.seed()
        self.reset()

    def seed(self, seed: Optional[int] = None):
        self._rng.seed(seed)

    def _init_pygame(self):
        if self._pygame_inited:
            return
        # For headless (non-human), use dummy video driver to avoid opening a window
        if self.render_mode != "human":
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        pygame.init()
        self.pygame = pygame
        # Surface used for drawing when rgb_array or human
        self._surface = pygame.Surface((self.width, self.height))
        if self.render_mode == "human":
            self._display_surf = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Snake (Gym)")

        self._pygame_inited = True

    def reset(self, *, seed: Optional[int] = None, return_info: bool = False, options=None):
        """Reset environment.

        Returns (obs, info) to be compatible with modern Gym/Gymnasium APIs and
        stable-baselines3's expectations.
        """
        if seed is not None:
            self.seed(seed)

        # snake in center
        sx = self.grid_width // 2
        sy = self.grid_height // 2
        self.snake = [(sx, sy), (sx - 1, sy), (sx - 2, sy)]
        self.direction = (1, 0)
        self.next_direction = self.direction
        self.score = 0
        self.done = False
        self._spawn_food()

        # drawing surface only when needed
        if self.render_mode is not None:
            self._init_pygame()

        obs = self._get_observation()
        
        self.steps_since_food = 0
        
        # Always return (observation, info) for compatibility
        return obs, {}

    def _spawn_food(self):
        margin = 0  # keep food away from walls to make it more likely to be reachable
        while True:
            x = self._rng.randrange(margin, self.grid_width - margin)
            y = self._rng.randrange(margin, self.grid_height - margin)
            # x = self._rng.randrange(self.grid_width)
            # y = self._rng.randrange(self.grid_height)
            if (x, y) not in self.snake:
                self.food = (x, y)
                return
    
    def get_distance(self, pos1, pos2):
        # Manhattan distance: |x1 - x2| + |y1 - y2|
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action: {action}"
        if self.done:
            obs = self._get_observation()
            return self._format_step(obs, 0.0, True, {})

        # --- DISTANCE REWARD: STEP 1 (Before Move) ---
        # old_dist = self.get_distance(self.snake[0], self.food)

        # map action to direction
        if action == 0:
            desired = (0, -1)
        elif action == 1:
            desired = (0, 1)
        elif action == 2:
            desired = (-1, 0)
        else:
            desired = (1, 0)

        # prevent reverse
        if (desired[0] * -1, desired[1] * -1) != self.direction:
            self.next_direction = desired

        self.direction = self.next_direction
        hx, hy = self.snake[0]
        dx, dy = self.direction
        new_head = (hx + dx, hy + dy)

        reward = 0.0
        # check collisions
        if (
            new_head[0] < 0
            or new_head[0] >= self.grid_width
            or new_head[1] < 0
            or new_head[1] >= self.grid_height
        ):
            self.done = True
            reward -= 2
            obs = self._get_observation()
            return self._format_step(obs, reward, True, {})

        if new_head in self.snake:
            self.done = True
            reward -= 2
            obs = self._get_observation()
            return self._format_step(obs, reward, True, {})

        # move
        self.snake.insert(0, new_head)
        self.steps_since_food += 1

        if new_head == self.food:
            reward += 10
            self.score += 1
            self.steps_since_food = 0
            self._spawn_food()
        else:
            self.snake.pop()
            # --- DISTANCE REWARD: STEP 2 (After Move) ---
            # We only calculate this if we didn't eat food (to keep rewards clean)
            # new_dist = self.get_distance(self.snake[0], self.food)
            # if new_dist < old_dist:
            #     reward += 0.1
            # elif new_dist > old_dist:
            #     reward -= 0.1
            
            # new_dist = self.get_distance(self.snake[0], self.food)
            # reward += (old_dist - new_dist) * 0.05
            

        obs = self._get_observation()
        
        if self.steps_since_food > self.max_steps_without_food:
            self.done = True
            reward -= 5  # penalty for stalling
        
        return self._format_step(obs, float(reward), bool(self.done), {})

    def _format_step(self, obs, reward, done, info):
        """Return either 4-tuple (obs, reward, done, info) for gym, or
        5-tuple (obs, reward, terminated, truncated, info) for gymnasium.

        We map 'done' to 'terminated' and set 'truncated' to False by default.
        """
        if GYM_LIB == "gymnasium":
            terminated = bool(done)
            truncated = False
            return obs, reward, terminated, truncated, info
        else:
            return obs, reward, done, info

    def _get_observation(self):
        # Return pixel RGB image as uint8 numpy array (H, W, 3)
        if not self._pygame_inited and self.render_mode is None:
            # Create temporary simple pixel array without pygame for fastest path
            # We'll draw rectangles into a numpy array
            canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

            # background black
            # draw food
            fx, fy = self.food
            x0 = fx * self.cell_size
            y0 = fy * self.cell_size
            canvas[y0 : y0 + self.cell_size, x0 : x0 + self.cell_size] = np.array([200, 0, 0], dtype=np.uint8)

            # draw snake
            for i, (sx, sy) in enumerate(self.snake):
                x0 = sx * self.cell_size
                y0 = sy * self.cell_size
                color = np.array([0, 150, 0], dtype=np.uint8) if i == 0 else np.array([0, 200, 0], dtype=np.uint8)
                canvas[y0 : y0 + self.cell_size, x0 : x0 + self.cell_size] = color

            return canvas

        # use pygame surface drawing path
        self._init_pygame()
        p = self.pygame
        surf = self._surface
        surf.fill((0, 0, 0))

        # draw food
        fx, fy = self.food
        food_rect = p.Rect(fx * self.cell_size, fy * self.cell_size, self.cell_size, self.cell_size)
        p.draw.rect(surf, (200, 0, 0), food_rect)

        # draw snake
        for i, (sx, sy) in enumerate(self.snake):
            seg_rect = p.Rect(sx * self.cell_size, sy * self.cell_size, self.cell_size, self.cell_size)
            color = (0, 150, 0) if i == 0 else (0, 200, 0)
            p.draw.rect(surf, color, seg_rect)

        # Optionally draw grid for debugging (commented out)
        # for x in range(0, self.width, self.cell_size):
        #     p.draw.line(surf, (40, 40, 40), (x, 0), (x, self.height))
        # for y in range(0, self.height, self.cell_size):
        #     p.draw.line(surf, (40, 40, 40), (0, y), (self.width, y))

        # If human mode, blit to display
        if self.render_mode == "human":
            self._display_surf.blit(surf, (0, 0))
            p.display.flip()

        # get array (pygame.surfarray.array3d gives (W,H,3))
        arr = p.surfarray.array3d(surf)
        # transpose to (H,W,3)
        arr = np.transpose(arr, (1, 0, 2)).copy()
        return arr.astype(np.uint8)

    def render(self, mode: Optional[str] = None):
        # For compatibility with older gym, allow passing mode; otherwise use self.render_mode
        render_mode = mode if mode is not None else self.render_mode
        if render_mode is None:
            return None
        obs = self._get_observation()
        if render_mode == "rgb_array":
            return obs
        elif render_mode == "human":
            # _get_observation already updated display if needed
            return None
        else:
            raise ValueError(f"Unsupported render mode: {render_mode}")

    def close(self):
        if self._pygame_inited:
            try:
                self.pygame.quit()
            except Exception:
                pass
            self._pygame_inited = False
