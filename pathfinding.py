
# pathfinding.py
# Búsqueda de caminos mediante BFS

from collections import deque


def bfs(env, start, goal):
    """
    Busca el camino más corto entre dos posiciones
    del almacén utilizando BFS.
    """

    # Comprobar que las posiciones sean válidas
    if not env.is_valid_position(start):
        return None

    if not env.is_valid_position(goal):
        return None

    # Cola de posiciones pendientes
    queue = deque([start])

    # Posiciones visitadas
    visited = {start}

    # Guardar los predecesores
    parent = {start: None}

    # Cuatro direcciones posibles
    directions = [
        (-1, 0),   # Arriba
        (1, 0),    # Abajo
        (0, -1),   # Izquierda
        (0, 1),    # Derecha
    ]

    while queue:
        current = queue.popleft()

        if current == goal:
            break

        row, col = current

        for dr, dc in directions:
            neighbor = (row + dr, col + dc)

            if (
                env.is_valid_position(neighbor)
                and neighbor not in visited
            ):
                visited.add(neighbor)
                parent[neighbor] = current
                queue.append(neighbor)

    # No existe camino
    if goal not in visited:
        return None

    # Reconstruir el camino
    path = []
    current = goal

    while current is not None:
        path.append(current)
        current = parent[current]

    path.reverse()

    return path


def check_mission_feasibility(env):
    """
    Comprueba si el robot puede completar la misión
    desde su posición actual, considerando:

    - Obstáculos actuales
    - Si ya recogió el paquete
    - Batería restante

    Devuelve:
    (factible, acciones_minimas)
    """

    # Si la misión ya terminó, no hay acciones pendientes
    if env.done:
        return False, None

    current_position = env.position

    # Caso 1: el robot todavía no tiene el paquete
    if env.has_package == 0:

        # Desde la posición actual hasta A
        path_to_pickup = bfs(
            env,
            current_position,
            env.pickup
        )

        # Desde A hasta B
        path_to_delivery = bfs(
            env,
            env.pickup,
            env.delivery
        )

        if (
            path_to_pickup is None
            or path_to_delivery is None
        ):
            return False, None

        movements = (
            len(path_to_pickup) - 1
            + len(path_to_delivery) - 1
        )

        # Recoger y entregar
        total_actions = movements + 2

    # Caso 2: el robot ya tiene el paquete
    else:

        # Solo necesita llegar hasta B
        path_to_delivery = bfs(
            env,
            current_position,
            env.delivery
        )

        if path_to_delivery is None:
            return False, None

        movements = len(path_to_delivery) - 1

        # Entregar el paquete
        total_actions = movements + 1

    # Comprobar si la batería es suficiente
    feasible = total_actions <= env.battery

    return feasible, total_actions
