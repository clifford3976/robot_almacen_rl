# config.py
# Configuración general del proyecto

GRID_SIZE = 10
START = (0, 0)
PICKUP = (9, 0)
DELIVERY = (0, 9)
INITIAL_BATTERY = 100

# Parámetros de aprendizaje
ALPHA = 0.1
GAMMA = 0.99
EPSILON_INITIAL = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.9995

# Parámetros de planificación
PLANNING_STEPS = 10
PRIORITY_THRESHOLD = 0.01

# Entrenamiento y evaluación
TOTAL_EPISODES = 20000
EVALUATION_EPISODES = 100

# Acciones disponibles
ACTIONS = (
    "arriba", "abajo", "izquierda", "derecha", "recoger", "entregar",
)

# R = Robot, A = Recogida, B = Entrega
# # = Estantería, . = Pasillo libre
WAREHOUSE_MAP = [
    "R...#....B",
    ".##...##..",
    "....#.....",
    "##..#..##.",
    "...#......",
    ".#...##.#.",
    "...#......",
    "##...#..#.",
    "...#......",
    "A...#.....",
]

SHELVES = {
    (row, col)
    for row, line in enumerate(WAREHOUSE_MAP)
    for col, cell in enumerate(line)
    if cell == "#"
}

# Validación de obstáculos: margen de seguridad de batería.
# Margen de seguridad adicional sobre las acciones mínimas necesarias.
OBSTACLE_BATTERY_MARGIN = 2

# Entorno dinámico: cambios automáticos durante el entrenamiento
DYNAMIC_MAX_OBSTACLES = 5
DYNAMIC_MIN_INTERVAL = 5
DYNAMIC_MAX_INTERVAL = 15
DYNAMIC_EVENT_PROBABILITIES = {
    "add": 0.30,
    "remove": 0.30,
    "replace": 0.30,
    "keep": 0.10,
}
