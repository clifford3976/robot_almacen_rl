
# environment.py
# Entorno del robot en el almacén

from config import (
    GRID_SIZE,
    START,
    PICKUP,
    DELIVERY,
    INITIAL_BATTERY,
    SHELVES,
    ACTIONS,
)


class WarehouseEnv:

    def __init__(self, dynamic=False, seed=42):
        self.start = START
        self.pickup = PICKUP
        self.delivery = DELIVERY
        self.shelves = set(SHELVES)

        # Obstáculos dinámicos del almacén
        self.blocked_positions = set()

        # Estado inicial del robot
        self.position = self.start
        self.has_package = 0
        self.battery = INITIAL_BATTERY
        self.done = False
        self.dynamic_manager = None
        self.episode = 0
        self.episode_step = 0
        self.last_events = []
        if dynamic:
            from dynamic_obstacles import DynamicObstacleManager
            self.dynamic_manager = DynamicObstacleManager(self, seed=seed)

    def get_state(self):
        """
        Devuelve el estado actual del robot:
        (fila, columna, paquete, batería, obstáculos).
        """
        row, col = self.position
        obstacles = tuple(sorted(self.blocked_positions))

        return (
            row,
            col,
            self.has_package,
            self.battery,
            obstacles,
        )

    def reset(self):
        """
        Reinicia el robot para un nuevo episodio.
        Conserva los obstáculos dinámicos existentes.
        """
        self.position = self.start
        self.has_package = 0
        self.battery = INITIAL_BATTERY
        self.done = False

        self.episode += 1
        self.episode_step = 0
        self.last_events = []
        if self.dynamic_manager is not None:
            self.dynamic_manager.start_episode(self.episode)
        return self.get_state()

    def is_valid_position(self, position):
        """
        Comprueba si una posición está dentro del almacén
        y no está ocupada por estantes u obstáculos.
        """
        row, col = position

        if not (0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE):
            return False

        if position in self.shelves:
            return False

        if position in self.blocked_positions:
            return False

        return True

    def activate_blockage(self, position):
        """
        Agrega un obstáculo dinámico en una posición libre.
        """
        if position in (self.start, self.pickup, self.delivery):
            return False

        if position == self.position:
            return False

        if not self.is_valid_position(position):
            return False

        self.blocked_positions.add(position)
        return True

    def remove_blockage(self, position):
        """
        Elimina un obstáculo dinámico existente.
        """
        if position not in self.blocked_positions:
            return False

        self.blocked_positions.remove(position)
        return True

    def get_valid_actions(self, state=None):
        """
        Devuelve las acciones válidas considerando
        las restricciones de navegación del robot.
        """
        if state is None:
            if self.done:
                return []

            state = self.get_state()

        row, col, has_package, battery, obstacles = state

        if battery <= 0:
            return []

        position = (row, col)

        # Restricción 2:
        # Recoger obligatoriamente el paquete
        if position == self.pickup and has_package == 0:
            return ["recoger"]

        # Restricción 5:
        # Entregar obligatoriamente el paquete
        if position == self.delivery and has_package == 1:
            return ["entregar"]

        movements = {
            "arriba": (-1, 0),
            "abajo": (1, 0),
            "izquierda": (0, -1),
            "derecha": (0, 1),
        }

        valid_actions = []
        blocked = set(obstacles)

        for action, (dr, dc) in movements.items():

            new_position = (row + dr, col + dc)
            nr, nc = new_position

            # Verificar los límites del almacén
            if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
                continue

            # Evitar estanterías
            if new_position in self.shelves:
                continue

            # Evitar obstáculos dinámicos
            if new_position in blocked:
                continue

            # Restricción 1:
            # No regresar al punto inicial
            if new_position == self.start:
                continue

            # Restricción 3:
            # No regresar a la recogida con el paquete
            if new_position == self.pickup and has_package == 1:
                continue

            # Restricción 4:
            # No entrar a la entrega sin el paquete
            if new_position == self.delivery and has_package == 0:
                continue

            valid_actions.append(action)

        return valid_actions

    def move(self, action):
        """
        Ejecuta un movimiento respetando las restricciones.
        """
        movements = {
            "arriba": (-1, 0),
            "abajo": (1, 0),
            "izquierda": (0, -1),
            "derecha": (0, 1),
        }

        if action not in movements:
            raise ValueError(
                f"Movimiento desconocido: {action}"
            )

        # Verificar que el movimiento esté permitido
        if action not in self.get_valid_actions():
            return False

        dr, dc = movements[action]
        row, col = self.position

        new_position = (row + dr, col + dc)

        if self.is_valid_position(new_position):
            self.position = new_position
            return True

        return False

    def collect_package(self):
        """
        Recoge el paquete en A.
        """
        if self.position == self.pickup and self.has_package == 0:
            self.has_package = 1
            return True

        return False

    def deliver_package(self):
        """
        Entrega el paquete en B.
        """
        if self.position == self.delivery and self.has_package == 1:
            self.has_package = 0
            return True

        return False

    def step(self, action):
        """
        Ejecuta una acción del robot.

        Devuelve:
        - Nuevo estado
        - Recompensa
        - Indicador de finalización
        """
        if self.done or self.battery <= 0:
            raise RuntimeError(
                "El episodio terminó. Ejecuta reset()."
            )

        if action not in ACTIONS:
            raise ValueError(
                f"Acción desconocida: {action}"
            )

        # Verificar la acción antes de consumir batería
        valid_actions = self.get_valid_actions()

        success = False

        # Ejecutar únicamente acciones permitidas
        if action in valid_actions:

            if action in (
                "arriba", "abajo", "izquierda", "derecha"
            ):
                success = self.move(action)

            elif action == "recoger":
                success = self.collect_package()

            elif action == "entregar":
                success = self.deliver_package()

        # Cada acción consume una unidad de batería
        self.battery -= 1

        # Recompensa básica
        reward = -1

        # Penalización por acción inválida
        if not success:
            reward -= 5

        # Recompensa por recoger el paquete
        elif action == "recoger":
            reward += 20

        # Recompensa por entregar el paquete
        elif action == "entregar":
            reward += 100
            self.done = True

        # Penalización por agotar la batería
        if self.battery == 0 and not self.done:
            reward -= 50
            self.done = True

        # Actualizar después de ejecutar la acción elegida, antes de devolver s'.
        self.episode_step += 1
        self.last_events = []
        if self.dynamic_manager is not None:
            manager = self.dynamic_manager
            # Contabilizar la configuración usada en esta acción.
            manager.episode_max = max(manager.episode_max, len(manager.active))
            manager.obstacle_step_sum += len(manager.active)
            manager.episode_obstacle_step_sum += len(manager.active)
            manager.episode_steps += 1
            manager.total_steps += 1
            if manager.total_steps >= manager.next_event and not self.done:
                from config import DYNAMIC_MIN_INTERVAL, DYNAMIC_MAX_INTERVAL
                manager.next_event = manager.total_steps + manager.rng.randint(
                    DYNAMIC_MIN_INTERVAL, DYNAMIC_MAX_INTERVAL)
                self.last_events = manager.random_event(self.episode_step)
        return self.get_state(), reward, self.done
