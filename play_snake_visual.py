"""Interactive visual check for SnakeEnv's three observation channels.

Run with ``python test_snake_visual.py``. Use the arrow keys to steer,
R to restart, and Escape/Q to quit.
"""

import sys

import numpy as np

from snake import SnakeEnv

try:
    import pygame
except ImportError as exc:
    raise SystemExit(
        "This visual test requires pygame. Install it in your Python environment "
        "with: pip install pygame"
    ) from exc


GRID_SIZE = (30, 20)
CELL_SIZE = 16
MOVE_INTERVAL_MS = 120
BACKGROUND = (18, 22, 30)
PANEL_BACKGROUND = (29, 35, 46)
TEXT_COLOR = (230, 235, 245)
CHANNEL_COLORS = (
    np.array((255, 70, 70), dtype=np.uint8),   # Head: red
    np.array((70, 230, 110), dtype=np.uint8),  # Body: green
    np.array((70, 150, 255), dtype=np.uint8),  # Food: blue
)


def observation_surface(observation, channels):
    """Convert selected observation channels to an RGB pygame surface."""
    rgb = np.zeros((*observation.shape[:2], 3), dtype=np.float32)
    for channel in channels:
        rgb += observation[:, :, channel, None] * CHANNEL_COLORS[channel]
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return pygame.surfarray.make_surface(rgb)


def draw_panel(screen, font, observation, title, channels, x, y):
    """Draw a titled, enlarged view of one or more observation channels."""
    board_width = GRID_SIZE[0] * CELL_SIZE
    board_height = GRID_SIZE[1] * CELL_SIZE
    title_surface = font.render(title, True, TEXT_COLOR)
    screen.blit(title_surface, (x, y))

    panel_y = y + 28
    pygame.draw.rect(
        screen,
        PANEL_BACKGROUND,
        (x - 2, panel_y - 2, board_width + 4, board_height + 4),
        border_radius=4,
    )
    board = observation_surface(observation, channels)
    board = pygame.transform.scale(board, (board_width, board_height))
    screen.blit(board, (x, panel_y))


def main():
    pygame.init()
    pygame.display.set_caption("Snake observation channels — arrow keys to move")

    board_width = GRID_SIZE[0] * CELL_SIZE
    board_height = GRID_SIZE[1] * CELL_SIZE
    margin = 18
    header_height = 86
    panel_height = board_height + 54
    window_size = (
        3 * margin + 2 * board_width,
        header_height + 3 * margin + 2 * panel_height,
    )
    screen = pygame.display.set_mode(window_size)
    title_font = pygame.font.Font(None, 30)
    panel_font = pygame.font.Font(None, 23)
    detail_font = pygame.font.Font(None, 19)
    clock = pygame.time.Clock()

    env = SnakeEnv(grid_size=GRID_SIZE)
    observation, _ = env.reset()
    action = 3  # Start moving right.
    elapsed_ms = 0
    game_over = False
    running = True

    while running:
        elapsed_ms += clock.tick(60)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_r:
                    observation, _ = env.reset()
                    action = 3
                    elapsed_ms = 0
                    game_over = False
                elif event.key == pygame.K_UP:
                    action = 0
                elif event.key == pygame.K_DOWN:
                    action = 1
                elif event.key == pygame.K_LEFT:
                    action = 2
                elif event.key == pygame.K_RIGHT:
                    action = 3

        while elapsed_ms >= MOVE_INTERVAL_MS and not game_over:
            result = env.step(action)
            observation = result[0]
            if len(result) == 5:
                game_over = bool(result[2] or result[3])
            else:
                game_over = bool(result[2])
            elapsed_ms -= MOVE_INTERVAL_MS

        screen.fill(BACKGROUND)
        screen.blit(
            title_font.render("Snake: inspect the observation channels", True, TEXT_COLOR),
            (margin, 14),
        )
        details = (
            f"Shape: {observation.shape}  |  dtype: {observation.dtype}  |  "
            f"Score: {env.score}  |  Arrows: steer  R: restart  Q/Esc: quit"
        )
        screen.blit(detail_font.render(details, True, TEXT_COLOR), (margin, 51))

        left_x = margin
        right_x = 2 * margin + board_width
        top_y = header_height
        bottom_y = top_y + panel_height + margin
        draw_panel(screen, panel_font, observation, "Head channel (0)", (0,), left_x, top_y)
        draw_panel(
            screen,
            panel_font,
            observation,
            "Body channel (1): neck bright → tail dim",
            (1,),
            right_x,
            top_y,
        )
        draw_panel(screen, panel_font, observation, "Food channel (2)", (2,), left_x, bottom_y)
        draw_panel(
            screen,
            panel_font,
            observation,
            "Combined: head red / body gradient / food blue",
            (0, 1, 2),
            right_x,
            bottom_y,
        )

        if game_over:
            message = "Game over — press R to restart"
            overlay = title_font.render(message, True, (255, 220, 120))
            screen.blit(overlay, (right_x, window_size[1] - margin - 20))

        pygame.display.flip()

    env.close()
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
