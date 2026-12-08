
"""Validación independiente de los resultados definitivos."""

import csv
import math
from statistics import mean

from trained_models import AGENTS, SEEDS, official_run

EPISODES = 20000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(summary, key, expected):

    if expected is None:
        require(
            summary[key].strip() == "",
            f"{key}: debería estar vacío"
        )
        return

    actual = float(summary[key])

    require(
        math.isclose(
            actual, expected,
            rel_tol=1e-8,
            abs_tol=1e-8
        ),
        f"{key}: guardado={actual}, calculado={expected}"
    )


def validate(folder, algorithm, slug, scenario, seed):

    history = read_csv(folder / f"{slug}_historial.csv")
    summaries = read_csv(folder / "comparacion_algoritmos.csv")

    require(len(summaries) == 1, "Resumen incorrecto")
    summary = summaries[0]

    # 1. Validar cantidad de episodios y metadatos
    require(len(history) == EPISODES, "Historial incompleto")

    require(
        int(summary["episodios"]) == EPISODES,
        "Número de episodios incorrecto"
    )

    for row in [summary] + history:
        require(row["algoritmo"] == algorithm, "Algoritmo incorrecto")
        require(int(row["escenario"]) == scenario, "Escenario incorrecto")
        require(int(row["semilla"]) == seed, "Semilla incorrecta")

    require(
        [int(r["episodio"]) for r in history]
        == list(range(1, EPISODES + 1)),
        "Secuencia de episodios incorrecta"
    )

    # 2. Extraer indicadores del historial
    success = [int(r["exito"]) for r in history]
    steps = [int(r["pasos"]) for r in history]
    rewards = [float(r["recompensa"]) for r in history]
    battery = [int(r["bateria"]) for r in history]
    epsilon = [float(r["epsilon"]) for r in history]
    obstacles = [int(r["max_obstaculos"]) for r in history]

    require(all(x in (0, 1) for x in success), "Éxito inválido")
    require(all(1 <= x <= 100 for x in steps), "Pasos inválidos")
    require(all(math.isfinite(x) for x in rewards), "Recompensa inválida")

    for i in range(EPISODES):
        require(battery[i] == 100 - steps[i], "Batería incorrecta")

        if success[i] == 0:
            require(battery[i] == 0, "Episodio fallido incorrecto")

        expected_epsilon = max(0.05, 0.9995 ** (i + 1))

        require(
            math.isclose(epsilon[i], expected_epsilon, rel_tol=1e-8),
            "Decaimiento de epsilon incorrecto"
        )

    # 3. Recalcular indicadores generales
    deliveries = sum(success)

    first_delivery = next(
        (i + 1 for i, x in enumerate(success) if x == 1),
        None
    )

    compare(summary, "entregas_exitosas", deliveries)
    compare(summary, "episodios_fallidos", EPISODES - deliveries)
    compare(summary, "primera_entrega", first_delivery)
    compare(summary, "tasa_exito_pct", 100 * deliveries / EPISODES)
    compare(summary, "pasos_promedio", mean(steps))
    compare(summary, "recompensa_promedio", mean(rewards))
    compare(summary, "epsilon_final", epsilon[-1])

    time = float(summary["tiempo_calculo_s"])
    require(math.isfinite(time) and time > 0, "Tiempo inválido")

    require(
        int(summary["estados_aprendidos"]) > 0,
        "Estados aprendidos inválidos"
    )

    # 4. Validar escenarios estáticos
    if scenario in (1, 2):

        optimal = 33 if scenario == 1 else 43
        expected_obstacles = 0 if scenario == 1 else 5

        require(
            all(x == expected_obstacles for x in obstacles),
            "Obstáculos estáticos incorrectos"
        )

        gaps = []

        for row in history:

            require(
                int(row["acciones_optimas"]) == optimal,
                "Referencia óptima incorrecta"
            )

            if int(row["exito"]) == 1:

                gap = 100 * (int(row["pasos"]) - optimal) / optimal

                require(gap >= 0, "Brecha negativa")

                compare(row, "brecha_optimalidad_pct", gap)
                gaps.append(gap)

            else:
                compare(row, "brecha_optimalidad_pct", None)

        compare(summary, "episodios_comparables", len(gaps))

        compare(
            summary,
            "brecha_promedio_optimalidad_pct",
            mean(gaps) if gaps else None
        )

    # 5. Validar escenario dinámico
    else:

        require(
            all(0 <= x <= 5 for x in obstacles),
            "Cantidad de obstáculos incorrecta"
        )

        changes = sum(int(r["cambios_efectivos"]) for r in history)

        obstacle_steps = sum(
            int(r["suma_obstaculos_pasos"]) for r in history
        )

        compare(summary, "cambios_efectivos", changes)

        compare(
            summary,
            "obstaculos_activos_promedio",
            obstacle_steps / sum(steps)
        )

        compare(
            summary,
            "tasa_exito_ultimos_1000_pct",
            100 * mean(success[-1000:])
        )

        compare(summary, "brecha_promedio_optimalidad_pct", None)

        for k in range(6):

            group = [
                s for s, o in zip(success, obstacles)
                if o == k
            ]

            compare(summary, f"episodios_max_{k}", len(group))

            compare(
                summary,
                f"tasa_exito_max_{k}_pct",
                100 * mean(group) if group else None
            )

    print(
        f"OK | {algorithm} | escenario {scenario} "
        f"| semilla {seed} | {len(history)} episodios "
        f"| éxito={100 * mean(success):.2f}%"
    )

    return len(history), time


def main():

    run = official_run()

    print("=" * 70)
    print("VALIDACIÓN ESTADÍSTICA DEFINITIVA")
    print("=" * 70)
    print(f"Ejecución: {run.name}\n")

    validated = 0
    total_episodes = 0
    total_time = 0
    errors = []

    for seed in SEEDS:

        for scenario in (1, 2, 3):

            for algorithm, (slug, _) in AGENTS.items():

                folder = (
                    run / f"semilla_{seed}"
                    / slug / f"escenario_{scenario}"
                )

                try:

                    episodes, elapsed = validate(
                        folder, algorithm, slug, scenario, seed
                    )

                    validated += 1
                    total_episodes += episodes
                    total_time += elapsed

                except Exception as exc:

                    message = (
                        f"{algorithm} | escenario {scenario} "
                        f"| semilla {seed}: {exc}"
                    )

                    errors.append(message)
                    print(f"ERROR | {message}")

    print("\n" + "=" * 70)
    print(f"Entrenamientos validados: {validated}/45")
    print(f"Episodios validados: {total_episodes}/900000")
    print(f"Tiempo acumulado: {total_time:.2f} segundos")
    print(f"Errores: {len(errors)}")

    for error in errors:
        print(f"- {error}")

    print("=" * 70)

    return 0 if validated == 45 else 1


if __name__ == "__main__":
    raise SystemExit(main())