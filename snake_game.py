import pygame
import random
from enum import Enum
from collections import namedtuple, deque
import numpy as np

pygame.init()
font = pygame.font.Font('arial.ttf', 25)


# font = pygame.font.SysFont('arial', 25)
# reset
# reward
# play(action) -> direction
# game_iteration
# is_collision

class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


Point = namedtuple('Point', 'x, y')

# rgb colors
WHITE = (255, 255, 255)
RED = (200, 0, 0)
BLUE1 = (0, 0, 255)
BLUE2 = (0, 100, 255)
BLACK = (0, 0, 0)

BLOCK_SIZE = 20
SPEED = 100

CLOCK_WISE = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]


def step_point(pt, direction):
    x, y = pt.x, pt.y
    if direction == Direction.RIGHT:  x += BLOCK_SIZE
    elif direction == Direction.LEFT: x -= BLOCK_SIZE
    elif direction == Direction.UP:   y -= BLOCK_SIZE
    elif direction == Direction.DOWN: y += BLOCK_SIZE
    return Point(x, y)


class SnakeGame:

    def __init__(self, w=640, h=480, render=True):
        self.w = w
        self.h = h
        self.render = render
        # init display
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption('Snake')
        self.clock = pygame.time.Clock()
        self.reset()


    def reset(self):
        # init game state
        self.direction = Direction.RIGHT

        self.head = Point(self.w / 2, self.h / 2)
        self.snake = [self.head,
                      Point(self.head.x - BLOCK_SIZE, self.head.y),
                      Point(self.head.x - (2 * BLOCK_SIZE), self.head.y)]

        self.score = 0
        self.food = None
        self.iteration = 0
        self._place_food()

    def _place_food(self):
        x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        self.food = Point(x, y)
        if self.food in self.snake:
            self._place_food()

    def play_step(self, action):
        self.iteration += 1
        # 1. collect user input
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()

        # 2. move
        dist_before = abs(self.head.x - self.food.x) + abs(self.head.y - self.food.y)
        self._move(action)  # update the head
        self.snake.insert(0, self.head)

        # 3. check if game over
        reward = 0
        game_over = False
        if self.is_collision() or self.iteration > 100*len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score

        # 4. place new food or just move
        if self.head == self.food:
            reward = 10
            self.score += 1
            self._place_food()
        else:
            self.snake.pop()
            dist_after = abs(self.head.x - self.food.x) + abs(self.head.y - self.food.y)
            reward = 1 if dist_after < dist_before else -1
            # Penalize entering a trapped area (accessible space < snake length means the snake will die)
            if self.get_accessible_area(self.head, set(self.snake[1:])) < len(self.snake):
                reward -= 10

        # 5. update ui and clock
        if self.render:
            self._update_ui()
            self.clock.tick(SPEED)
        # 6. return game over and score
        return reward, game_over, self.score

    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        # hits boundary
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True
        # hits itself
        if pt in self.snake[1:]:
            return True

        return False

    def get_accessible_area(self, start_pt, obstacles):
        """BFS flood fill: count grid cells reachable from start_pt, avoiding obstacles and walls."""
        if (start_pt in obstacles or
                start_pt.x < 0 or start_pt.x >= self.w or
                start_pt.y < 0 or start_pt.y >= self.h):
            return 0
        visited = set()
        queue = deque([start_pt])
        visited.add(start_pt)
        while queue:
            pt = queue.popleft()
            for dx, dy in [(BLOCK_SIZE, 0), (-BLOCK_SIZE, 0), (0, BLOCK_SIZE), (0, -BLOCK_SIZE)]:
                npt = Point(pt.x + dx, pt.y + dy)
                if (npt not in visited and npt not in obstacles and
                        0 <= npt.x < self.w and 0 <= npt.y < self.h):
                    visited.add(npt)
                    queue.append(npt)
        return len(visited)

    def _update_ui(self):
        self.display.fill(BLACK)

        for pt in self.snake:
            pygame.draw.rect(self.display, BLUE1, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.display, BLUE2, pygame.Rect(pt.x + 4, pt.y + 4, 12, 12))

        pygame.draw.rect(self.display, RED, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))

        text = font.render("Score: " + str(self.score), True, WHITE)
        self.display.blit(text, [0, 0])
        pygame.display.flip()

    def _move(self, action):
        # action: [straight, right, left]
        idx = CLOCK_WISE.index(self.direction)
        if np.array_equal(action, [0, 1, 0]):
            self.direction = CLOCK_WISE[(idx + 1) % 4]
        elif np.array_equal(action, [0, 0, 1]):
            self.direction = CLOCK_WISE[(idx - 1) % 4]
        # else [1, 0, 0]: straight, direction unchanged

        self.head = step_point(self.head, self.direction)
