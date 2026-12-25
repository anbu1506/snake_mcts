"""Standalone Gym-compatible Snake environment.

The observation is a ``float32`` array in [0, 1] with shape
``(width, height, 3)``: channel 0 marks the head, channel 1 encodes body
segments from neck (1.0) down to tail, and channel 2 marks the food.
Actions are ``0=up``, ``1=down``, ``2=left``, and ``3=right``.
"""

import os
import random
from importlib import import_module
from typing import Optional, Tuple

import numpy as np

try:
	gym = import_module("gymnasium")
	GYM_LIB = "gymnasium"
except ImportError:
	try:
		gym = import_module("gym")
		GYM_LIB = "gym"
	except ImportError as exc:
		raise ImportError(
			"SnakeEnv requires gymnasium or gym. Install gymnasium or gym."
		) from exc

spaces = gym.spaces
OBSERVATION_ENCODING = "head_body_neck_to_tail_v1"
HEAD_COLOR = (255, 70, 70)
BODY_COLOR = (70, 230, 110)
FOOD_COLOR = (70, 150, 255)


class SnakeEnv(gym.Env):
	"""Grid-based Snake game with one observation channel per entity type."""

	metadata = {"render_modes": [None, "rgb_array", "human"], "render_fps": 30}

	def __init__(
		self,
		render_mode: Optional[str] = None,
		grid_size: Tuple[int, int] = (30, 20),
		cell_size: int = 20,
	):
		if render_mode not in self.metadata["render_modes"]:
			raise ValueError(f"Unsupported render mode: {render_mode}")
		if len(grid_size) != 2 or grid_size[0] < 3 or grid_size[1] < 3:
			raise ValueError("grid_size must contain width and height of at least 3")
		if cell_size <= 0:
			raise ValueError("cell_size must be positive")

		self.render_mode = render_mode
		self.grid_width, self.grid_height = grid_size
		self.cell_size = cell_size
		self.width = self.grid_width * self.cell_size
		self.height = self.grid_height * self.cell_size
		self.action_space = spaces.Discrete(4)
		self.observation_space = spaces.Box(
			low=0,
			high=1,
			shape=(self.grid_width, self.grid_height, 3),
			dtype=np.float32,
		)

		self.max_steps_without_food = 1000  # Will be scaled per episode
		self.steps_since_food = 0
		self._rng = random.Random()
		self._pygame_inited = False
		self._display_surf = None
		self._surface = None
		self.seed()
		self.reset()

	def seed(self, seed: Optional[int] = None):
		"""Seed the environment's food-placement random generator."""
		self._rng.seed(seed)

	def reset(self, *, seed: Optional[int] = None, options=None):
		"""Start a new game and return ``(observation, info)``."""
		if seed is not None:
			self.seed(seed)

		sx = self.grid_width // 2
		sy = self.grid_height // 2
		self.snake = [(sx, sy), (sx - 1, sy), (sx - 2, sy)]
		self.direction = (1, 0)
		self.next_direction = self.direction
		self.score = 0
		self.done = False
		self.steps_since_food = 0
		self.max_steps_without_food = 200 + 2 * len(self.snake)
		self._spawn_food()
		return self._get_observation(), {}

	def _spawn_food(self):
		"""Place food away from the edge when possible, without retry loops."""
		margin = 0
		xs = range(margin, self.grid_width - margin)
		ys = range(margin, self.grid_height - margin)
		candidates = [(x, y) for x in xs for y in ys]
		if not candidates:
			candidates = [
				(x, y)
				for x in range(self.grid_width)
				for y in range(self.grid_height)
			]
		available = [position for position in candidates if position not in self.snake]
		self.food = self._rng.choice(available) if available else None

	@staticmethod
	def get_distance(pos1, pos2):
		"""Return Manhattan distance between two grid coordinates."""
		return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

	def step(self, action: int):
		"""Advance the game by one cell and return the Gym step tuple."""
		if not self.action_space.contains(action):
			raise ValueError(f"Invalid action: {action}")
		if self.done:
			return self._format_step(self._get_observation(), 0.0, True, {}, truncated=False)

		directions = ((0, -1), (0, 1), (-1, 0), (1, 0))
		desired = directions[action]
		if (-desired[0], -desired[1]) != self.direction:
			self.next_direction = desired
		self.direction = self.next_direction

		head_x, head_y = self.snake[0]
		dx, dy = self.direction
		new_head = (head_x + dx, head_y + dy)
		reward = 0.0
		if not (0 <= new_head[0] < self.grid_width and 0 <= new_head[1] < self.grid_height):
			self.done = True
			reward -= 1.0
			return self._format_step(self._get_observation(), reward, True, {}, truncated=False)
		
		self.snake.insert(0, new_head)
		self.steps_since_food += 1
		
		if new_head == self.food:
			reward += 1.0
			self.score += 1
			self.steps_since_food = 0
			self._spawn_food()
			if self.food is None:
				self.done = True
		else:
			tail = self.snake.pop()
			# Check collision against body (without tail, to allow tail-chasing)
			if new_head in self.snake[1:]:
				self.done = True
				reward -= 1.0
				return self._format_step(self._get_observation(), reward, True, {}, truncated=False)

		if self.steps_since_food > self.max_steps_without_food:
			# Timeout: truncated, not terminated
			return self._format_step(self._get_observation(), 0.0, False, {}, truncated=True)

		return self._format_step(
			self._get_observation(), float(reward), bool(self.done), {}, truncated=False
		)

	def _format_step(self, observation, reward, terminated, info, truncated=False):
		if GYM_LIB == "gymnasium":
			return observation, reward, bool(terminated), bool(truncated), info
		return observation, reward, bool(terminated) or bool(truncated), info

	def _get_observation(self):
		"""Create an observation with normalized neck-to-tail body values."""
		observation = np.zeros(
			(self.grid_width, self.grid_height, 3), dtype=np.float32
		)
		head_x, head_y = self.snake[0]
		observation[head_x, head_y, 0] = 1
		body_segment_count = len(self.snake) - 1
		for segment_index, (body_x, body_y) in enumerate(self.snake[1:], start=1):
			observation[body_x, body_y, 1] = (
				body_segment_count - segment_index + 1
			) / body_segment_count
		if self.food is not None:
			food_x, food_y = self.food
			observation[food_x, food_y, 2] = 1
		return observation

	def _init_pygame(self):
		if self._pygame_inited:
			return
		if self.render_mode != "human":
			os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
		import pygame

		pygame.init()
		self.pygame = pygame
		self._surface = pygame.Surface((self.width, self.height))
		if self.render_mode == "human":
			self._display_surf = pygame.display.set_mode((self.width, self.height))
			pygame.display.set_caption("Snake")
		self._pygame_inited = True

	def render(self, mode: Optional[str] = None):
		"""Render the game as an RGB image or in a human display window."""
		render_mode = mode if mode is not None else self.render_mode
		if render_mode is None:
			return None
		if render_mode == "rgb_array":
			image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
			if self.food is not None:
				fx, fy = self.food
				image[
					fy * self.cell_size : (fy + 1) * self.cell_size,
					fx * self.cell_size : (fx + 1) * self.cell_size,
				] = FOOD_COLOR
			for index, (sx, sy) in enumerate(self.snake):
				if index == 0:
					color = HEAD_COLOR
				else:
					intensity = (len(self.snake) - index) / (len(self.snake) - 1)
					color = tuple(int(channel * intensity) for channel in BODY_COLOR)
				image[
					sy * self.cell_size : (sy + 1) * self.cell_size,
					sx * self.cell_size : (sx + 1) * self.cell_size,
				] = color
			return image
		if render_mode != "human":
			raise ValueError(f"Unsupported render mode: {render_mode}")

		self._init_pygame()
		pygame = self.pygame
		self._surface.fill((0, 0, 0))
		if self.food is not None:
			fx, fy = self.food
			pygame.draw.rect(
				self._surface,
				FOOD_COLOR,
				pygame.Rect(
					fx * self.cell_size,
					fy * self.cell_size,
					self.cell_size,
					self.cell_size,
				),
			)
		for index, (sx, sy) in enumerate(self.snake):
			if index == 0:
				color = HEAD_COLOR
			else:
				intensity = (len(self.snake) - index) / (len(self.snake) - 1)
				color = tuple(int(channel * intensity) for channel in BODY_COLOR)
			pygame.draw.rect(
				self._surface,
				color,
				pygame.Rect(
					sx * self.cell_size,
					sy * self.cell_size,
					self.cell_size,
					self.cell_size,
				),
			)
		self._display_surf.blit(self._surface, (0, 0))
		pygame.display.flip()
		return None

	def close(self):
		if self._pygame_inited:
			self.pygame.quit()
			self._pygame_inited = False
