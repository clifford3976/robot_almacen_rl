# Q-Learning con registro de decisiones epsilon-greedy
import numpy as np
from config import ALPHA, GAMMA, EPSILON_INITIAL, EPSILON_MIN, EPSILON_DECAY, ACTIONS


class QLearningAgent:
    def __init__(self, env):
        self.env = env
        self.q_table = {}
        self.alpha = ALPHA
        self.gamma = GAMMA
        self.epsilon = EPSILON_INITIAL
        self.epsilon_min = EPSILON_MIN
        self.epsilon_decay = EPSILON_DECAY
        self.actions = ACTIONS
        self.exploration_count = 0
        self.exploitation_count = 0
        self.q_update_count = 0
        self.real_update_count = 0

    def compact_state(self, state):
        row, col, has_package, battery, obstacles = state
        return row, col, has_package, obstacles

    def get_q_values(self, state):
        key = self.compact_state(state)
        if key not in self.q_table:
            self.q_table[key] = np.zeros(len(self.actions))
        return self.q_table[key]

    def choose_action(self, state):
        valid_actions = self.env.get_valid_actions(state)
        if not valid_actions:
            raise RuntimeError('No existen acciones válidas para este estado.')
        valid_indices = [self.actions.index(a) for a in valid_actions]
        if np.random.random() < self.epsilon:
            action_index = np.random.choice(valid_indices)
            self.exploration_count += 1
        else:
            q_values = self.get_q_values(state)
            max_q = np.max(q_values[valid_indices])
            best_indices = [i for i in valid_indices if q_values[i] == max_q]
            action_index = np.random.choice(best_indices)
            self.exploitation_count += 1
        return self.actions[action_index]

    def update(self, state, action, reward, next_state, done):
        index = self.actions.index(action)
        q = self.get_q_values(state)
        target = reward
        if not done:
            valid = self.env.get_valid_actions(next_state)
            if valid:
                indices = [self.actions.index(a) for a in valid]
                target += self.gamma * np.max(self.get_q_values(next_state)[indices])
        q[index] += self.alpha * (target - q[index])
        self.q_update_count += 1

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
