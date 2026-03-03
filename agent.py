import random

import torch
import numpy as np
from collections import deque
from model import Linear_QNet, QTrainer
from snake_game import SnakeGame, Direction, Point, BLOCK_SIZE, CLOCK_WISE, step_point
from helper import plot


MAX_MEMORY_SIZE = 100000
BATCH_SIZE = 1000
LR = 0.001


class Agent:

    def __init__(self):
        self.n_games = 0
        self.gamma = 0.9
        self.memory = deque(maxlen=MAX_MEMORY_SIZE)
        self.model = Linear_QNet(17, 256, 3)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)
        self.action_counts = np.zeros(3)
        self.total_count = 0

    def get_state(self, game):
        head = game.snake[0]
        idx = CLOCK_WISE.index(game.direction)

        # Next head positions for each relative action (straight / turn-right / turn-left)
        next_straight = step_point(head, CLOCK_WISE[idx])
        next_right    = step_point(head, CLOCK_WISE[(idx + 1) % 4])
        next_left     = step_point(head, CLOCK_WISE[(idx - 1) % 4])

        # Two-step positions in the same relative directions
        next_straight2 = step_point(next_straight, CLOCK_WISE[idx])
        next_right2    = step_point(next_right,    CLOCK_WISE[(idx + 1) % 4])
        next_left2     = step_point(next_left,     CLOCK_WISE[(idx - 1) % 4])

        # Obstacles = current body minus tail (future body positions after one step without food)
        obstacles = set(game.snake[:-1])
        snake_len = len(game.snake)

        state = [
            game.is_collision(next_straight),   # danger straight
            game.is_collision(next_right),       # danger right
            game.is_collision(next_left),        # danger left

            game.is_collision(next_straight2),   # danger 2 steps straight
            game.is_collision(next_right2),      # danger 2 steps right
            game.is_collision(next_left2),       # danger 2 steps left

            game.direction == Direction.LEFT,
            game.direction == Direction.RIGHT,
            game.direction == Direction.DOWN,
            game.direction == Direction.UP,

            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y,  # food down

            game.get_accessible_area(next_straight, obstacles) < snake_len,  # trapped straight
            game.get_accessible_area(next_right,    obstacles) < snake_len,  # trapped right
            game.get_accessible_area(next_left,     obstacles) < snake_len,  # trapped left
        ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        self.total_count += 1
        final_move = [0, 0, 0]

        state0 = torch.tensor(state, dtype=torch.float)
        q_values = self.model(state0).detach().numpy()

        # UCB1: score(a) = Q(a) + c * sqrt(ln(N) / n(a))
        c = 2.0
        safe_counts = np.where(self.action_counts == 0, 1, self.action_counts)
        ucb_scores = np.where(
            self.action_counts == 0,
            np.inf,
            q_values + c * np.sqrt(np.log(self.total_count) / safe_counts)
        )

        move = int(np.argmax(ucb_scores))
        self.action_counts[move] += 1
        final_move[move] = 1

        return final_move


def train():
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = Agent()
    game = SnakeGame(render=True)

    while True:
        # get state
        state_old = agent.get_state(game)

        move = agent.get_action(state_old)

        reward, done, score = game.play_step(move)
        state_new = agent.get_state(game)
        agent.train_short_memory(state_old, move, reward, state_new, done)

        agent.remember(state_old, move, reward, state_new, done)

        if done:
            # train long memory
            game.reset()
            agent.n_games += 1
            agent.action_counts = np.zeros(3)
            agent.total_count = 0
            agent.train_long_memory()
            agent.trainer.update_target()

            if score > record:
                record = score
                # save the agent model
                agent.model.save()
            print('Game', agent.n_games, 'Score', score, 'Record', record)

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            plot(plot_scores, plot_mean_scores)

if __name__ == '__main__':
    train()