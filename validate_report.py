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
        root = Path(tmp) / 'resultados_definitivos'
        run = root / 'ejecucion_001'
        incomplete = root / 'ejecucion_002'
        incomplete.mkdir(parents=True)
        marker = '45 entrenamientos validados; 450000 episodios\n'
        (incomplete / 'COMPLETADO.txt').write_text(marker, encoding='utf-8')
        experimental = Path(tmp) / 'resultados_experimentales' / 'ejecucion_999'
        experimental.mkdir(parents=True)
        (experimental / 'COMPLETADO.txt').write_text(marker, encoding='utf-8')
        for ai, (name, slug) in enumerate(rv.SLUGS.items()):
            for scenario in (1, 2, 3):
                for i, seed in enumerate(tm.SEEDS):
                    folder = run / f'semilla_{seed}' / slug / f'escenario_{scenario}'
                    folder.mkdir(parents=True)
                    row = dict(algoritmo=name, semilla=seed, escenario=scenario, episodios=10000,
                               primera_entrega=10+i, tasa_exito_pct=90+2*i-ai*5-(scenario-1)*3,
                               pasos_promedio=20+i, recompensa_promedio=-10+i,
                               tiempo_calculo_s=100+i, brecha_promedio_optimalidad_pct=2+i)
                    if scenario == 3:
                        row.update(tasa_exito_antes_pct=80+i, tasa_exito_despues_pct=90+i,
                                   primera_entrega_despues=1+i)
                    with (folder/'comparacion_algoritmos.csv').open('w', newline='', encoding='utf-8-sig') as f:
                        writer=csv.DictWriter(f, fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
                    # Marcadores de existencia, NO modelos ni historiales reales.
                    for filename in [f'{slug}.pkl', f'{slug}_historial.csv'] + ([f'{slug}_episodio_4000.pkl'] if scenario==3 else []):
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
            for key,expected,dec in [('tasa_exito_antes_pct','82.00 ± 1.58',2),('tasa_exito_despues_pct','92.00 ± 1.58',2),('primera_entrega_despues','3.0 ± 1.6',1)]:
                check(sim.report_value(data[3]['Q-Learning'],key,dec)==expected,key)
            print('OK | Tres indicadores de adaptación')
            for values,expected in [([90,92,94,96,''],'93.00 ± 2.58 (4/5)'),([90,'','','',''],'90.00 ± — (1/5)'),(['']*5,'—'),([0,0,0,0,0],'0.00 ± 0.00'),(['nan'],'Inválido'),(['abc'],'Inválido')]:
                check(sim.report_value([{'x':v} for v in values],'x',2)==expected,'Valores faltantes o inválidos')
            print('OK | Valores faltantes, cero real y datos inválidos')
            path=run/'semilla_42'/'q_learning'/'escenario_1'/'comparacion_algoritmos.csv'
            original=path.read_text(encoding='utf-8-sig')
            path.write_text(original.replace('Q-Learning,42,1,10000','Q-Learning,43,1,10000'),encoding='utf-8-sig')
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
