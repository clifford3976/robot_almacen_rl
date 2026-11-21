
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

    def __init__(self):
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
        Reinicia el robot para comenzar un nuevo episodio.
        Conserva los obstáculos dinámicos existentes.
        """
        self.position = self.start
        self.has_package = 0
        self.battery = INITIAL_BATTERY
        self.done = False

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

        No permite bloquear R, A, B ni la posición
        actual del robot.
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

    def move(self, action):
        """
        Ejecuta un movimiento.

        Devuelve True si el robot puede moverse.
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

        dr, dc = movements[action]
        row, col = self.position

        new_position = (row + dr, col + dc)

        if self.is_valid_position(new_position):
            self.position = new_position
            return True

        return False

    def collect_package(self):
        """
        Recoge el paquete en A si todavía no lo lleva.
        """
        if self.position == self.pickup and self.has_package == 0:
            self.has_package = 1
            return True

        return False

    def deliver_package(self):
        """
        Entrega el paquete en B si lo está transportando.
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

        # Cada acción consume una unidad de batería
        self.battery -= 1

        # Recompensa básica
        reward = -1

        # Ejecutar acción
        if action in (
            "arriba", "abajo", "izquierda", "derecha"
        ):
            success = self.move(action)

        elif action == "recoger":
            success = self.collect_package()

        else:
            success = self.deliver_package()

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

        return self.get_state(), reward, self.done
