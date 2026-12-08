# dynamic_obstacles.py
# Gestión manual de obstáculos persistentes.
from collections import deque
from numbers import Integral
from config import (DELIVERY, GRID_SIZE, INITIAL_BATTERY,
                    OBSTACLE_BATTERY_MARGIN, PICKUP, SHELVES, START)

MOVES = {
    "arriba": (-1, 0),
    "abajo": (1, 0),
    "izquierda": (0, -1),
    "derecha": (0, 1),
}

# Batería "grande": el análisis estructural no depende de la batería.
_BIG_BATTERY = 10 ** 6

# Caché del análisis: (posición, paquete, obstáculos) -> (seguro, acciones)
_ANALYSIS_CACHE = {}


# ------------------------------------------------------------------
# Análisis de la misión con las reglas reales del entorno
# ------------------------------------------------------------------
def analyze_mission(env, position, has_package, blocked):
    """
    Analiza la misión desde (posición, paquete) con los obstáculos dados.

    Devuelve (seguro, acciones_minimas):
      - seguro: True si existe ruta hasta entregar Y todos los estados
        alcanzables conservan una ruta hacia la entrega (sin callejones).
      - acciones_minimas: acciones que faltan en la mejor ruta (incluye
        recoger, si aún no hay paquete, y entregar). None si no hay ruta.
    """
    key = (tuple(position), int(has_package), frozenset(blocked))
    cached = _ANALYSIS_CACHE.get(key)

    if cached is not None:
        return cached

    obstacles = tuple(sorted(blocked))
    start_node = (position[0], position[1], int(has_package))

    distance = {start_node: 0}
    edges = {}
    goal_nodes = set()
    queue = deque([start_node])

    while queue:
        node = queue.popleft()
        row, col, package = node
        successors = []

        for action in env.get_valid_actions(
            (row, col, package, _BIG_BATTERY, obstacles)
        ):
            if action in MOVES:
                dr, dc = MOVES[action]
                successors.append((row + dr, col + dc, package))
            elif action == "recoger":
                successors.append((row, col, 1))
            elif action == "entregar":       # meta de la misión
                goal_nodes.add(node)

        edges[node] = successors

        for nxt in successors:
            if nxt not in distance:
                distance[nxt] = distance[node] + 1
                queue.append(nxt)

    if not goal_nodes:
        result = (False, None)
    else:
        # Estados desde los que todavía se puede llegar a la meta
        reverse = {}
        for origin, successors in edges.items():
            for nxt in successors:
                reverse.setdefault(nxt, []).append(origin)

        alive = set(goal_nodes)
        queue = deque(goal_nodes)

        while queue:
            node = queue.popleft()
            for origin in reverse.get(node, ()):
                if origin not in alive:
                    alive.add(origin)
                    queue.append(origin)

        needed = min(distance[g] for g in goal_nodes) + 1   # + "entregar"
        no_dead_ends = all(node in alive for node in distance)
        result = (no_dead_ends, needed)

    if len(_ANALYSIS_CACHE) >= 4096:
        _ANALYSIS_CACHE.clear()
    _ANALYSIS_CACHE[key] = result
    return result


def find_candidates(env, count=None):
    """Todas las celdas libres, excepto inicio, recogida y entrega.

    La seguridad se verifica al intentar colocar cada obstáculo, según
    la posición, batería y obstáculos activos del episodio. count se
    conserva por compatibilidad con la configuración anterior.
    """
    return [(row, col) for row in range(GRID_SIZE)
            for col in range(GRID_SIZE)
            if (row, col) not in SHELVES
            and (row, col) not in (START, PICKUP, DELIVERY)]


class ObstacleManager:
    def __init__(self, env):
        self.env = env
        self.candidates = find_candidates(env)
        self.episode = 0
        self.applied_in_episode = 0
        self.appeared = self.removed = self.skipped = self.rescued = 0
        self.dynamic_episodes = 0
        self.changes = []
        self.used_cells = set(env.blocked_positions)
        self.max_observed = len(env.blocked_positions)

    @property
    def active(self):
        return tuple(sorted(self.env.blocked_positions))

    @property
    def enabled(self):
        return bool(self.active)

    def phase(self, episode=None):
        return "manual" if self.active else "desactivado"

    def _mark_presence(self):
        if self.active and not self.applied_in_episode:
            self.applied_in_episode = 1
            self.dynamic_episodes += 1

    def start_episode(self, episode):
        self.episode = int(episode)
        self.applied_in_episode = 0
        self._mark_presence()

    def before_action(self, step):
        self._mark_presence()
        return []  # No hay eventos automáticos ni retiradas automáticas.

    def _reject(self, message):
        self.skipped += 1
        return False, message, []

    def _validate_layout(self, blocked, mission_active):
        safe, needed = analyze_mission(self.env, START, 0, blocked)
        if not safe or needed is None:
            return "La configuración impediría una misión segura desde el inicio."
        if needed + OBSTACLE_BATTERY_MARGIN > INITIAL_BATTERY:
            return "La ruta supera la batería inicial disponible."
        if mission_active:
            safe, needed = analyze_mission(self.env, self.env.position,
                                           self.env.has_package, blocked)
            if not safe or needed is None:
                return "El robot podría quedar atrapado o sin ruta de entrega."
            if needed + OBSTACLE_BATTERY_MARGIN > self.env.battery:
                return "Batería restante insuficiente para una ruta segura."
        return None

    def _record(self, kind, cell, step):
        self.changes.append(dict(episode=self.episode, step=int(step),
                                 kind=kind, cell=list(cell),
                                 active=[list(c) for c in self.active]))

    def add(self, cell, step=0, *, reserved=(), mission_active=True):
        """Devuelve (aceptado, mensaje, eventos). reserved incluye celdas de animación."""
        if not isinstance(cell, (tuple, list)) or len(cell) != 2 or any(
                not isinstance(x, Integral) or isinstance(x, bool) for x in cell):
            return self._reject("Coordenadas inválidas.")
        cell = tuple(map(int, cell))
        if not all(0 <= x < GRID_SIZE for x in cell):
            return self._reject("Celda fuera del almacén.")
        if cell in SHELVES or cell in (START, PICKUP, DELIVERY):
            return self._reject("Celda protegida: estante, inicio, recogida o entrega.")
        if cell == self.env.position or cell in reserved:
            return self._reject("Celda ocupada por el robot o su desplazamiento.")
        if cell in self.env.blocked_positions:
            return self._reject("Ya existe un obstáculo en esta celda.")
        error = self._validate_layout(set(self.active) | {cell}, mission_active)
        if error:
            return self._reject(error)
        if not self.env.activate_blockage(cell):
            return self._reject("El entorno rechazó la colocación.")
        self.appeared += 1
        self.used_cells.add(cell)
        self.max_observed = max(self.max_observed, len(self.active))
        self._mark_presence()
        self._record("add", cell, step)
        return True, "Obstáculo agregado.", [("add", cell)]

    def remove(self, cell, step=0, *, mission_active=True):
        cell = tuple(cell)
        if cell not in self.env.blocked_positions:
            return self._reject("No hay obstáculo en esta celda.")
        # Abrir una celda puede crear un callejón bajo las reglas de movimiento.
        # Validar estructura; retirar no alarga la ruta mínima existente.
        blocked = set(self.active) - {cell}
        for pos, package in [(START, 0)] + ([(self.env.position, self.env.has_package)] if mission_active else []):
            safe, needed = analyze_mission(self.env, pos, package, blocked)
            if not safe or needed is None:
                return self._reject("Retirar esta celda abriría una ruta sin salida.")
        if not self.env.remove_blockage(cell):
            return self._reject("El entorno rechazó la retirada.")
        self.removed += 1
        self._record("remove", cell, step)
        return True, "Obstáculo retirado.", [("remove", cell)]

    def toggle(self, cell, step=0, *, reserved=(), mission_active=True):
        if isinstance(cell, (tuple, list)) and tuple(cell) in self.env.blocked_positions:
            return self.remove(cell, step, mission_active=mission_active)
        return self.add(cell, step, reserved=reserved, mission_active=mission_active)

    def info(self):
        return dict(enabled=self.enabled, phase=self.phase(), warmup=0,
                    active=self.active, appeared=self.appeared, removed=self.removed,
                    skipped=self.skipped, rescued=self.rescued,
                    dynamic_episodes=self.dynamic_episodes)

    def summary(self, successes, episode_events):
        with_obs = [s for s, n in zip(successes, episode_events) if n > 0]
        without = [s for s, n in zip(successes, episode_events) if n == 0]
        def pct(values):
            return 100.0 * sum(values) / len(values) if values else None
        return dict(modo_obstaculos="mixto" if with_obs and without else
                    ("manual" if with_obs else "estático"),
                    obstaculos_aparecidos=self.appeared, obstaculos_retirados=self.removed,
                    eventos_omitidos=self.skipped, rescates_de_seguridad=self.rescued,
                    episodios_con_obstaculos=len(with_obs),
                    tasa_exito_con_obstaculos_pct=pct(with_obs),
                    tasa_exito_sin_obstaculos_pct=pct(without),
                    maximo_simultaneo=self.max_observed, posiciones_utilizadas=len(self.used_cells))

    def config(self):
        return dict(seleccion_celdas="manual", battery_margin=OBSTACLE_BATTERY_MARGIN,
                    cambios=list(self.changes), obstaculos_finales=[list(c) for c in self.active])


# Gestor automático independiente; conserva la interfaz manual anterior.
from random import Random
from config import (DYNAMIC_MAX_OBSTACLES, DYNAMIC_MIN_INTERVAL,
                    DYNAMIC_MAX_INTERVAL, DYNAMIC_EVENT_PROBABILITIES)


class DynamicObstacleManager(ObstacleManager):
    """Un reloj de acciones acumuladas, persistente entre episodios."""
    def __init__(self, env, seed=42):
        super().__init__(env)
        self.rng = Random(seed)
        self.total_steps = 0
        self.next_event = self.rng.randint(DYNAMIC_MIN_INTERVAL, DYNAMIC_MAX_INTERVAL)
        self.effective_changes = 0
        self.attempted_events = 0
        self.episode_max = len(self.active)
        self.obstacle_step_sum = 0
        self.episode_obstacle_step_sum = 0
        self.episode_steps = 0

    @property
    def enabled(self):
        return True

    def phase(self, episode=None):
        return "dinámico"

    def start_episode(self, episode):
        super().start_episode(episode)
        self.episode_max = len(self.active)
        self.episode_obstacle_step_sum = 0
        self.episode_steps = 0

    def before_action(self, step):
        """Llamar exactamente una vez antes de cada acción real, no de planificación."""
        events = []
        if self.total_steps >= self.next_event:
            self.next_event = self.total_steps + self.rng.randint(
                DYNAMIC_MIN_INTERVAL, DYNAMIC_MAX_INTERVAL)
            events = self.random_event(step)
        self._mark_presence()
        self.episode_max = max(self.episode_max, len(self.active))
        self.obstacle_step_sum += len(self.active)
        self.episode_obstacle_step_sum += len(self.active)
        self.episode_steps += 1
        self.total_steps += 1
        return events

    def random_event(self, step):
        self.attempted_events += 1
        old = set(self.active)
        kinds = tuple(DYNAMIC_EVENT_PROBABILITIES)
        kind = self.rng.choices(kinds, weights=list(DYNAMIC_EVENT_PROBABILITIES.values()))[0]
        if kind == "keep":
            return []
        removed = set()
        added = set()
        if kind in ("remove", "replace"):
            if not old:
                self.skipped += 1
                return []
            removed = set(self.rng.sample(sorted(old), self.rng.randint(1, len(old))))
        if kind in ("add", "replace"):
            free = [c for c in self.candidates if c not in old and c != self.env.position]
            capacity = min(len(free), DYNAMIC_MAX_OBSTACLES - len(old - removed))
            if capacity <= 0:
                self.skipped += 1
                return []
            added = set(self.rng.sample(free, self.rng.randint(1, capacity)))
        proposed = (old - removed) | added
        if self._validate_layout(proposed, True):
            self.skipped += 1
            return []
        # Aplicar el lote completo solo después de validar su configuración final.
        self.env.blocked_positions.clear()
        self.env.blocked_positions.update(proposed)
        self.effective_changes += 1
        self.appeared += len(added)
        self.removed += len(removed)
        self.used_cells.update(added)
        self.max_observed = max(self.max_observed, len(proposed))
        self.episode_max = max(self.episode_max, len(proposed))
        self._mark_presence()
        events = [("remove", c) for c in sorted(removed)] + [("add", c) for c in sorted(added)]
        for event, cell in events:
            self._record(event, cell, step)
        return events
