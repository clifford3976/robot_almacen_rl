from random import Random
from environment import WarehouseEnv
from config import (GRID_SIZE, DYNAMIC_MAX_OBSTACLES, DYNAMIC_MIN_INTERVAL,
                    DYNAMIC_MAX_INTERVAL, OBSTACLE_BATTERY_MARGIN)
from pathfinding import optimal_mission


def run(seed):
    env = WarehouseEnv(dynamic=True, seed=seed)
    manager = env.dynamic_manager
    rng = Random(123)
    trace = []
    persisted = 0
    for episode in range(60):
        old = set(env.blocked_positions)
        env.reset()
        assert old == env.blocked_positions, 'Persistencia incorrecta'
        persisted += bool(old)
        for _ in range(100):
            actions = env.get_valid_actions()
            if not actions or env.done:
                break
            old = set(env.blocked_positions)
            attempts = manager.attempted_events
            deadline = manager.next_event
            env.step(rng.choice(actions))
            active = set(env.blocked_positions)
            assert len(active) <= DYNAMIC_MAX_OBSTACLES
            assert not active.intersection(env.shelves | {env.start, env.pickup, env.delivery, env.position})
            assert all(0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE for r,c in active)
            assert env.get_state()[-1] == tuple(sorted(active))
            if manager.attempted_events != attempts:
                assert manager.total_steps >= deadline
                assert DYNAMIC_MIN_INTERVAL <= manager.next_event-manager.total_steps <= DYNAMIC_MAX_INTERVAL
            if old != active:
                assert manager.attempted_events == attempts + 1
                for from_start in (True, False):
                    route = optimal_mission(env, from_start=from_start)
                    assert route is not None and route['feasible']
                    assert route['total_actions'] + OBSTACLE_BATTERY_MARGIN <= (100 if from_start else env.battery)
            trace.append((env.get_state(), tuple(env.last_events)))
    assert manager.effective_changes > 0 and manager.appeared > 0 and manager.removed > 0
    assert persisted > 0
    print(f'Semilla {seed}: {manager.total_steps} acciones, {manager.effective_changes} cambios, {manager.appeared} altas, {manager.removed} bajas, {persisted} reinicios con obstaculos')
    return trace

if __name__ == '__main__':
    a = run(42)
    assert a == run(42), 'Fallo de reproducibilidad'
    assert a != run(123), 'Semillas sin variacion'
    print('OK: limites, posiciones, rutas, bateria, persistencia, reloj y reproducibilidad')
