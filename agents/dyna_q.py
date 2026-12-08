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
        outcomes = self.model.setdefault(key, {})
        outcome = (state, reward, next_state, done)
        outcomes[outcome] = outcomes.get(outcome, 0) + 1

    def planning(self):
        if not self.experience_keys:
            return
        for _ in range(self.planning_steps):
            key = self.experience_keys[np.random.randint(len(self.experience_keys))]
            outcomes = self.model[key]
            samples = list(outcomes)
            counts = np.asarray(list(outcomes.values()), dtype=float)
            index = np.random.choice(len(samples), p=counts / counts.sum())
            state, reward, next_state, done = samples[index]
            super().update(state, key[1], reward, next_state, done)

    def update(self, state, action, reward, next_state, done):
        super().update(state, action, reward, next_state, done)
        self.store_experience(state, action, reward, next_state, done)
        self.planning()
