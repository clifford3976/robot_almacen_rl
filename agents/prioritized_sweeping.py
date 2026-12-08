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
        if key in self.model:
            old_key = self.compact_state(self.model[key][2])
            if old_key != next_key:
                self.predecessors[old_key].discard(key)
        self.model[key] = (state, reward, next_state, done)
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
            state, reward, next_state, done = self.model[key]
            if self.calculate_priority(state, action, reward, next_state, done) <= self.theta:
                continue
            super().update(state, action, reward, next_state, done)
            for pred_key, pred_action in self.predecessors[state_key]:
                pred = self.model.get((pred_key, pred_action))
                if pred is None:
                    continue
                s, r, ns, terminal = pred
                self.add_priority(s, pred_action, self.calculate_priority(s, pred_action, r, ns, terminal))
        self._discard_stale()

    def update(self, state, action, reward, next_state, done):
        self.store_experience(state, action, reward, next_state, done)
        priority = self.calculate_priority(state, action, reward, next_state, done)
        super().update(state, action, reward, next_state, done)
        self.add_priority(state, action, priority)
        self.planning()
