import numpy as np
from agents.q_learning import QLearningAgent


class DynaQAgent(QLearningAgent):
    def __init__(self, env, planning_steps=10):
        super().__init__(env)
        self.planning_steps = planning_steps
        self.model = {}
        self.experience_keys = []

    def store_experience(self, state, action, reward, next_state, done):
        key = (self.compact_state(state), action)
        if key not in self.model:
            self.experience_keys.append(key)
        self.model[key] = (state, reward, next_state, done)

    def planning(self):
        if not self.experience_keys:
            return
        for _ in range(self.planning_steps):
            key = self.experience_keys[np.random.randint(len(self.experience_keys))]
            state, reward, next_state, done = self.model[key]
            super().update(state, key[1], reward, next_state, done)

    def update(self, state, action, reward, next_state, done):
        super().update(state, action, reward, next_state, done)
        self.store_experience(state, action, reward, next_state, done)
        self.planning()
