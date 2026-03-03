import random

import torch
import numpy as np
from collections import deque
from model import Linear_QNet
from snake_game import SnakeGame, Direction, Point, BLOCK_SIZE
from helper import plot


MAX_MEMORY_SIZE = 100000
BATCH_SIZE = 1000
LR = 0.001


class Agent:

    def __init__(self):
        self.n_games = 0
        self.gamma = 0.9
        self.memory = deque(maxlen=MAX_MEMORY_SIZE)
        self.model = Linear_QNet(14, 256, 3)
        self.trainer = None
        self.action_counts = np.zeros(3)
        self.total_count = 0

    def get_state(self, game):
        head = game.snake[0]
        l  = Point(head.x - BLOCK_SIZE,     head.y)
        r  = Point(head.x + BLOCK_SIZE,     head.y)
        u  = Point(head.x,               head.y - BLOCK_SIZE)
        d  = Point(head.x,               head.y + BLOCK_SIZE)
        l2 = Point(head.x - 2*BLOCK_SIZE,   head.y)
        r2 = Point(head.x + 2*BLOCK_SIZE,   head.y)
        u2 = Point(head.x,               head.y - 2*BLOCK_SIZE)
        d2 = Point(head.x,               head.y + 2*BLOCK_SIZE)

        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # danger straight
            (dir_r and game.is_collision(r)) or
            (dir_l and game.is_collision(l)) or
            (dir_u and game.is_collision(u)) or
            (dir_d and game.is_collision(d)),

            # danger right
            (dir_u and game.is_collision(r)) or
            (dir_d and game.is_collision(l)) or
            (dir_l and game.is_collision(u)) or
            (dir_r and game.is_collision(d)),

            # danger left
            (dir_d and game.is_collision(r)) or
            (dir_u and game.is_collision(l)) or
            (dir_r and game.is_collision(u)) or
            (dir_l and game.is_collision(d)),

            # danger 2 steps straight
            (dir_r and game.is_collision(r2)) or
            (dir_l and game.is_collision(l2)) or
            (dir_u and game.is_collision(u2)) or
            (dir_d and game.is_collision(d2)),

            # danger 2 steps right
            (dir_u and game.is_collision(r2)) or
            (dir_d and game.is_collision(l2)) or
            (dir_l and game.is_collision(u2)) or
            (dir_r and game.is_collision(d2)),

            # danger 2 steps left
            (dir_d and game.is_collision(r2)) or
            (dir_u and game.is_collision(l2)) or
            (dir_r and game.is_collision(u2)) or
            (dir_l and game.is_collision(d2)),

            dir_l, dir_r, dir_d, dir_u,

            game.food.x < game.head.x, # food left
            game.food.x > game.head.x, # food right
            game.food.y < game.head.y, # food up
            game.food.y > game.head.y, # food down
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

    def train_short_memory(self,  state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        self.total_count += 1
        final_move = [0, 0, 0]

        state0 = torch.tensor(state, dtype=torch.float)
        q_values = self.model.predict(state0).detach().numpy()

        # UCB1: score(a) = Q(a) + c * sqrt(ln(N) / n(a))
        c = 2.0
        ucb_scores = np.where(
            self.action_counts == 0,
            np.inf,
            q_values + c * np.sqrt(np.log(self.total_count) / self.action_counts)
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
    game = SnakeGame()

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