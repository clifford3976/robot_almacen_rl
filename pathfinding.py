# pathfinding.py — rutas exactas con las restricciones del entorno
from collections import deque
from config import INITIAL_BATTERY

MOVEMENTS = {'arriba': (-1, 0), 'abajo': (1, 0),
             'izquierda': (0, -1), 'derecha': (0, 1)}


def _neighbors(env, node, obstacles):
    row, col, package = node
    # Batería positiva ficticia: el límite se verifica al final.
    for action in env.get_valid_actions((row, col, package, 1, obstacles)):
        if action == 'recoger':
            yield (row, col, 1), action
        elif action == 'entregar':
            yield None, action  # misión completada
        elif action in MOVEMENTS:
            dr, dc = MOVEMENTS[action]
            yield (row + dr, col + dc, package), action


def _search(env, start, goal, obstacles, forbidden=frozenset(), excluded=frozenset()):
    queue = deque([start])
    parent = {start: None}
    while queue:
        node = queue.popleft()
        if goal(node):
            nodes, actions = [node], []
            while parent[node] is not None:
                node, action = parent[node]
                nodes.append(node)
                actions.append(action)
            return nodes[::-1], actions[::-1]
        if node is None:
            continue
        for nxt, action in _neighbors(env, node, obstacles):
            if nxt not in parent and nxt not in excluded and (node, nxt) not in forbidden:
                parent[nxt] = (node, action)
                queue.append(nxt)
    return None


def bfs(env, start, goal, has_package=None):
    """Camino entre posiciones, sin cambiar la fase de la misión."""
    if not env.is_valid_position(start) or not env.is_valid_position(goal):
        return None
    if has_package is None:
        has_package = env.has_package
    obstacles = tuple(sorted(env.blocked_positions))
    source = (*start, int(has_package))
    # No recoger ni entregar durante una búsqueda de un solo tramo.
    result = _search(env, source, lambda n: n == (*goal, int(has_package)), obstacles,
                     excluded=frozenset({None, (*env.pickup, 1-int(has_package))}))
    return None if result is None else [n[:2] for n in result[0]]


def _format(nodes, actions, battery):
    positions = [n[:2] if n is not None else nodes[i-1][:2] for i, n in enumerate(nodes)]
    return {'positions': positions, 'actions': actions, 'total_actions': len(actions),
            'feasible': len(actions) <= battery}


def optimal_mission(env, from_start=False):
    """Ruta mínima completa (incluye recoger y entregar), o None si no existe."""
    if env.done and not from_start:
        return None
    position = env.start if from_start else env.position
    package = 0 if from_start else env.has_package
    battery = INITIAL_BATTERY if from_start else env.battery
    result = _search(env, (*position, package), lambda n: n is None,
                     tuple(sorted(env.blocked_positions)))
    return None if result is None else _format(*result, battery)


def check_mission_feasibility(env):
    """Interfaz compatible: (factible, acciones mínimas)."""
    route = optimal_mission(env)
    return (False, None) if route is None else (route['feasible'], route['total_actions'])


def alternative_missions(env, max_routes=3, from_start=False):
    """Hasta k rutas distintas sin ciclos en el estado (algoritmo de Yen + BFS).
    Incluye la óptima; solo devuelve rutas dentro del presupuesto de batería.
    """
    if max_routes <= 0 or (env.done and not from_start):
        return []
    position = env.start if from_start else env.position
    package = 0 if from_start else env.has_package
    battery = INITIAL_BATTERY if from_start else env.battery
    obstacles = tuple(sorted(env.blocked_positions))
    first = _search(env, (*position, package), lambda n: n is None, obstacles)
    if first is None or len(first[1]) > battery:
        return []
    accepted = [first]
    candidates = {}
    while len(accepted) < max_routes:
        nodes, actions = accepted[-1]
        for i in range(len(actions)):
            root = nodes[:i+1]
            forbidden = {(p[i], p[i+1]) for p, a in accepted
                         if len(p) > i+1 and p[:i+1] == root}
            spur = _search(env, root[-1], lambda n: n is None, obstacles,
                           forbidden, set(root[:-1]))
            if spur is None:
                continue
            p = root[:-1] + spur[0]
            a = actions[:i] + spur[1]
            if len(a) <= battery and all(p != old for old, _ in accepted):
                candidates[tuple(p)] = (p, a)
        if not candidates:
            break
        key = min(candidates, key=lambda k: len(candidates[k][1]))
        accepted.append(candidates.pop(key))
    return [_format(p, a, battery) for p, a in accepted]


def optimality_gap(actual_actions, optimal_actions):
    """Brecha porcentual para una misión exitosa bajo el mismo mapa fijo."""
    if optimal_actions <= 0 or actual_actions < optimal_actions:
        raise ValueError('Las acciones deben corresponder a una misión exitosa comparable.')
    return 100.0 * (actual_actions - optimal_actions) / optimal_actions
