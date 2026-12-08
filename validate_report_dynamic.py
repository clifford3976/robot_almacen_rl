"""Pruebas del reporte real con datos sintéticos en una carpeta temporal."""
import os
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import trained_models as tm
import run_visualization as rv


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    sim = object.__new__(rv.Simulator)
    select = tm.official_run
    with TemporaryDirectory(prefix='rl_report_test_') as tmp:
        root = Path(tmp) / 'resultados_dinamicos'
        run = root / 'ejecucion_001'
        incomplete = root / 'ejecucion_002'
        incomplete.mkdir(parents=True)
        marker = '45 entrenamientos validados; 900000 episodios\n'
        (incomplete / 'COMPLETADO.txt').write_text(marker, encoding='utf-8')
        experimental = Path(tmp) / 'resultados_experimentales' / 'ejecucion_999'
        experimental.mkdir(parents=True)
        (experimental / 'COMPLETADO.txt').write_text(marker, encoding='utf-8')
        for ai, (name, slug) in enumerate(rv.SLUGS.items()):
            for scenario in (1, 2, 3):
                for i, seed in enumerate(tm.SEEDS):
                    folder = run / f'semilla_{seed}' / slug / f'escenario_{scenario}'
                    folder.mkdir(parents=True)
                    row = dict(algoritmo=name, semilla=seed, escenario=scenario, episodios=20000,
                               primera_entrega=10+i, tasa_exito_pct=90+2*i-ai*5-(scenario-1)*3,
                               pasos_promedio=20+i, recompensa_promedio=-10+i,
                               tiempo_calculo_s=100+i, brecha_promedio_optimalidad_pct=2+i)
                    if scenario == 3:
                        row.update(cambios_efectivos=100+i, obstaculos_activos_promedio=1+i/2,
                                   tasa_exito_ultimos_1000_pct=90+i, brecha_promedio_optimalidad_pct='')
                        for k in range(6):
                            row[f'tasa_exito_max_{k}_pct'] = 70+k+i if k != 5 else ''
                    with (folder/'comparacion_algoritmos.csv').open('w', newline='', encoding='utf-8-sig') as f:
                        writer=csv.DictWriter(f, fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
                    # Marcadores de existencia, NO modelos ni historiales reales.
                    for filename in [f'{slug}.pkl', f'{slug}_historial.csv']:
                        (folder/filename).write_text('SOLO PRUEBA SINTETICA', encoding='utf-8')
        (run/'COMPLETADO.txt').write_text(marker, encoding='utf-8')
        check(select(root)==run, 'Selección de ejecución completa')
        print('OK | Ejecución completa seleccionada; incompleta excluida')
        with patch.object(tm, 'official_run', side_effect=lambda: select(root)):
            data=sim.report_rows()
            check(sum(len(rows) for group in data.values() for rows in group.values())==45, '45 registros')
            for s in (1,2,3):
                for ai,name in enumerate(rv.SLUGS):
                    rows=data[s][name]
                    check([int(r['semilla']) for r in rows]==list(tm.SEEDS), 'Semillas')
                    check(sim.report_value(rows,'tasa_exito_pct',2)==f'{94-ai*5-(s-1)*3:.2f} ± 3.16', 'Media/DE o separación')
            print('OK | 45 registros; cinco semillas; separación de algoritmos y escenarios')
            rows=data[1]['Q-Learning']
            for key, expected in [('primera_entrega','12.0 ± 1.6'),('pasos_promedio','22.00 ± 1.58'),('recompensa_promedio','-8.00 ± 1.58'),('tiempo_calculo_s','102.00 ± 1.58'),('brecha_promedio_optimalidad_pct','4.00 ± 1.58')]:
                check(sim.report_value(rows,key,1 if key=='primera_entrega' else 2)==expected,key)
            print('OK | Seis indicadores generales; media 94.00 y DE muestral 3.16')
            for key,expected,dec in [('cambios_efectivos','102.0 ± 1.6',1),('obstaculos_activos_promedio','2.00 ± 0.79',2),('tasa_exito_ultimos_1000_pct','92.00 ± 1.58',2),('brecha_promedio_optimalidad_pct','—',2)]:
                check(sim.report_value(data[3]['Q-Learning'],key,dec)==expected,key)
            for k in range(6):
                expected = f'{72+k:.2f} ± 1.58' if k != 5 else '—'
                check(sim.report_value(data[3]['Q-Learning'],f'tasa_exito_max_{k}_pct',2)==expected, f'max {k}')
            print('OK | Indicadores dinámicos y brecha no aplicable')
            for values,expected in [([90,92,94,96,''],'93.00 ± 2.58 (4/5)'),([90,'','','',''],'90.00 ± — (1/5)'),(['']*5,'—'),([0,0,0,0,0],'0.00 ± 0.00'),(['nan'],'Inválido'),(['abc'],'Inválido')]:
                check(sim.report_value([{'x':v} for v in values],'x',2)==expected,'Valores faltantes o inválidos')
            print('OK | Valores faltantes, cero real y datos inválidos')
            path=run/'semilla_42'/'q_learning'/'escenario_1'/'comparacion_algoritmos.csv'
            original=path.read_text(encoding='utf-8-sig')
            path.write_text(original.replace('Q-Learning,42,1,20000','Q-Learning,43,1,20000'),encoding='utf-8-sig')
            try:
                sim.report_rows()
            except ValueError:
                pass
            else:
                raise AssertionError('Metadatos incorrectos no detectados')
            print('OK | Metadatos incorrectos rechazados')
        (run/'COMPLETADO.txt').unlink()
        try:
            select(root)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('Se aceptó ejecución incompleta')
        print('OK | Sin ejecución completa: resultados no disponibles')
    print('RESUMEN: 7/7 grupos de pruebas estadísticas validados')

if __name__=='__main__':
    main()
