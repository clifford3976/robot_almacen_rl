import heapq
import numpy as np
from collections import defaultdict
from agents.q_learning import QLearningAgent


class PrioritizedSweepingAgent(QLearningAgent):
    def __init__(self, env, planning_steps=10, theta=0.001):
        super().__init__(env)
        self.planning_steps = planning_steps
        self.theta = theta
        self.model = {}
        self.predecessors = defaultdict(set)
        self.priority_queue = []
        self.pending = {}
        self.counter = 0

    def store_experience(self, state, action, reward, next_state, done):
        key = (self.compact_state(state), action)
        next_key = self.compact_state(next_state)
        outcomes = self.model.setdefault(key, {})
        outcome = (state, reward, next_state, done)
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        if not done:
            self.predecessors[next_key].add(key)

    def add_priority(self, state, action, priority):
        if priority <= self.theta:
            return
        key = (self.compact_state(state), action)
        previous = self.pending.get(key)
        if previous is not None and priority <= -previous[0]:
            return
        entry = (-priority, self.counter, key[0], action)
        self.counter += 1
        self.pending[key] = entry
        heapq.heappush(self.priority_queue, entry)
        # Compactar entradas obsoletas para limitar el uso de memoria.
        if len(self.priority_queue) > 2 * len(self.pending) + 32:
            self.priority_queue[:] = self.pending.values()
            heapq.heapify(self.priority_queue)

    def _discard_stale(self):
        while self.priority_queue:
            entry = self.priority_queue[0]
            if self.pending.get((entry[2], entry[3])) == entry:
                break
            heapq.heappop(self.priority_queue)

    def max_pending_priority(self):
        self._discard_stale()
        return -self.priority_queue[0][0] if self.priority_queue else None

    def calculate_priority(self, state, action, reward, next_state, done):
        current_q = self.get_q_values(state)[self.actions.index(action)]
        target = reward
        if not done:
            valid = self.env.get_valid_actions(next_state)
            if valid:
                indices = [self.actions.index(a) for a in valid]
                target += self.gamma * np.max(self.get_q_values(next_state)[indices])
        return abs(target - current_q)

    def expected_error(self, key):
        outcomes = self.model[key]
        total = sum(outcomes.values())
        target = 0.0
        for (state, reward, next_state, done), count in outcomes.items():
            value = reward
            if not done:
                valid = self.env.get_valid_actions(next_state)
                if valid:
                    indices = [self.actions.index(a) for a in valid]
                    value += self.gamma * np.max(self.get_q_values(next_state)[indices])
            target += count * value / total
        state = next(iter(outcomes))[0]
        return target - self.get_q_values(state)[self.actions.index(key[1])]

    def planning(self):
        for _ in range(self.planning_steps):
            self._discard_stale()
            if not self.priority_queue:
                break
            _, _, state_key, action = heapq.heappop(self.priority_queue)
            key = (state_key, action)
            del self.pending[key]
            if key not in self.model:
                continue
            error = self.expected_error(key)
            if abs(error) <= self.theta:
                continue
            state = next(iter(self.model[key]))[0]
            self.get_q_values(state)[self.actions.index(action)] += self.alpha * error
            self.q_update_count += 1
            for pred_key in self.predecessors[state_key] | {key}:
                if pred_key in self.model:
                    pred_state = next(iter(self.model[pred_key]))[0]
                    self.add_priority(pred_state, pred_key[1], abs(self.expected_error(pred_key)))
        self._discard_stale()

    def update(self, state, action, reward, next_state, done):
        self.store_experience(state, action, reward, next_state, done)
        super().update(state, action, reward, next_state, done)
        key = (self.compact_state(state), action)
        self.add_priority(state, action, abs(self.expected_error(key)))
        for pred_key in self.predecessors[key[0]]:
            pred_state = next(iter(self.model[pred_key]))[0]
            self.add_priority(pred_state, pred_key[1], abs(self.expected_error(pred_key)))
        self.planning()
