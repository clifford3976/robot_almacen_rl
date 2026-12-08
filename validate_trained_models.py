
"""Validación de los 45 modelos definitivos sin modificar los resultados."""

import pickle
import hashlib
import gc
from collections import defaultdict

import numpy as np

from environment import WarehouseEnv
from trained_models import AGENTS, SEEDS, official_run, restore_agent


EPISODES = 20000
SCENARIOS = (1, 2, 3)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    sha = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha.update(block)

    return sha.hexdigest()


def validate(path, algorithm, scenario, seed):

    original_hash = file_hash(path)

    with path.open("rb") as file:
        data = pickle.load(file)

    # 1. Validar metadatos
    expected = {
        "version_experimento": 2,
        "algoritmo": algorithm,
        "escenario": scenario,
        "semilla": seed,
        "episodios_entrenamiento": EPISODES,
    }

    for key, value in expected.items():
        require(
            data.get(key) == value,
            f"Metadato incorrecto: {key}"
        )

    # 2. Reconstruir el entorno y el agente
    env = WarehouseEnv(
        dynamic=(scenario == 3),
        seed=seed
    )

    agent = restore_agent(
        env,
        data,
        algorithm,
        scenario,
        EPISODES,
        seed=seed
    )

    require(
        type(agent) is AGENTS[algorithm][1],
        "Clase incorrecta"
    )

    # 3. Validar la tabla Q
    require(bool(agent.q_table), "Tabla Q vacía")

    require(
        agent.q_table.keys() == data["q_table"].keys(),
        "Estados Q incorrectos"
    )

    for key, values in data["q_table"].items():

        restored = agent.q_table[key]

        require(
            np.array_equal(restored, values),
            f"Valores Q incorrectos: {key}"
        )

        require(
            np.isfinite(restored).all(),
            "Valores Q no finitos"
        )

        require(
            restored.shape == (len(agent.actions),),
            "Dimensión incorrecta"
        )

        require(
            not np.shares_memory(
                restored, np.asarray(values)
            ),
            "Memoria Q compartida"
        )

    # 4. Validar parámetros de aprendizaje
    parameters = {
        "alpha": 0.1,
        "gamma": 0.99,
        "epsilon_min": 0.05,
        "epsilon_decay": 0.9995,
    }

    for key, value in parameters.items():

        require(
            np.isclose(getattr(agent, key), float(data[key])),
            f"Parámetro recuperado incorrecto: {key}"
        )

        require(
            np.isclose(getattr(agent, key), value),
            f"Configuración incorrecta: {key}"
        )

    require(
        np.isclose(agent.epsilon, data["epsilon_final"]),
        "Epsilon recuperado incorrecto"
    )

    require(
        np.isclose(agent.epsilon, 0.05),
        "Epsilon final incorrecto"
    )

    # 5. Validar el modelo de transiciones
    if hasattr(agent, "model"):

        require(bool(agent.model), "Modelo vacío")

        require(
            agent.model == data["model"],
            "Modelo de transiciones incorrecto"
        )

        require(
            agent.model is not data["model"],
            "Modelo compartido"
        )

        require(
            agent.planning_steps == data["planning_steps"] == 10,
            "Planning steps incorrecto"
        )

        for key, outcomes in agent.model.items():

            require(bool(outcomes), "Transiciones vacías")

            require(
                agent.model[key] is not data["model"][key],
                "Transiciones compartidas"
            )

            for count in outcomes.values():
                require(
                    isinstance(count, (int, np.integer))
                    and count > 0,
                    "Frecuencia de transición incorrecta"
                )

    # 6. Validaciones específicas de Dyna-Q
    if algorithm == "Dyna-Q":

        require(
            agent.experience_keys == list(agent.model),
            "Experiencias incorrectas"
        )

    # 7. Validaciones específicas de Prioritized Sweeping
    if algorithm == "Prioritized Sweeping":

        expected_predecessors = defaultdict(set)

        for key, outcomes in agent.model.items():

            for (_, _, next_state, done), count in outcomes.items():

                if not done:
                    compact = agent.compact_state(next_state)
                    expected_predecessors[compact].add(key)

        require(
            dict(agent.predecessors) == dict(expected_predecessors),
            "Predecesores incorrectos"
        )

        require(
            np.isclose(agent.theta, data["theta"])
            and np.isclose(agent.theta, 0.001),
            "Theta incorrecto"
        )

    # 8. Confirmar que el PKL original no fue modificado
    require(
        file_hash(path) == original_hash,
        "Archivo PKL modificado"
    )

    print(
        f"OK | {algorithm} | escenario {scenario} "
        f"| semilla {seed} | episodios={EPISODES} "
        f"| estados Q={len(agent.q_table)} "
        f"| epsilon={agent.epsilon:.6f}"
    )


def main():

    run = official_run()

    print("=" * 70)
    print("VALIDACIÓN DE MODELOS DEFINITIVOS")
    print("=" * 70)
    print(f"Ejecución: {run.name}\n")

    count = 0
    errors = []

    for seed in SEEDS:

        for scenario in SCENARIOS:

            for algorithm, (slug, _) in AGENTS.items():

                path = (
                    run
                    / f"semilla_{seed}"
                    / slug
                    / f"escenario_{scenario}"
                    / f"{slug}.pkl"
                )

                try:

                    validate(
                        path,
                        algorithm,
                        scenario,
                        seed
                    )

                    count += 1

                except Exception as exc:

                    message = (
                        f"{algorithm} | escenario {scenario} "
                        f"| semilla {seed}: {exc}"
                    )

                    errors.append(message)
                    print(f"ERROR | {message}")

                finally:
                    gc.collect()

    print("\n" + "=" * 70)
    print(f"RESUMEN: {count}/45 modelos recuperados y validados")
    print(f"Errores: {len(errors)}")

    if errors:
        for error in errors:
            print(f"- {error}")
    else:
        print("Todos los modelos fueron recuperados correctamente.")
        print("Los archivos PKL originales permanecen intactos.")

    print("=" * 70)

    return 0 if count == 45 else 1


if __name__ == "__main__":
    raise SystemExit(main())
