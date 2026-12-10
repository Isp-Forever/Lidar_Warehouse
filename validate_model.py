"""Сравнение двух заранее заданных правил на отдельных синтетических проходах."""
import json

import numpy as np

from analysis import ROOT, CFG, classify, evaluate, save_json, save_table
from simulate import make_scan


def validation_layout(rng, cfg):
    truth, kinds, surfaces = [], [], []
    for _ in range(CFG['cell_count']):
        occupied = bool(rng.random() < cfg['occupied_probability'])
        if occupied:
            kind = str(rng.choice(cfg['occupied_kinds'], p=cfg['occupied_kind_probabilities']))
        else:
            kind = 'post' if rng.random() < cfg['empty_post_probability'] else 'clear'
        if kind in ('standard', 'shallow'):
            front = rng.uniform(.52, .9) if kind == 'standard' else rng.uniform(.08, .31)
            surface = [rng.uniform(.09, .29), rng.uniform(.66, .90), front]
        elif kind in ('edge', 'post'):
            left = rng.uniform(.015, .07)
            width = rng.uniform(.065, .135) if kind == 'edge' else rng.uniform(.025, .09)
            a, b = left, left+width
            if rng.random() < .5:
                a, b = 1-b, 1-a
            surface = [a, b, rng.uniform(.42, .84)]
        else:
            # Груз ниже луча (below_beam) и пустая ячейка (clear) дают фон.
            surface = None
        truth.append(occupied); kinds.append(kind); surfaces.append(surface)
    return truth, kinds, surfaces


def run():
    cfg = json.loads((ROOT / 'validation_config.json').read_text(encoding='utf-8'))
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    rows = []
    totals = {'center':{}, 'center_edge':{}}
    for pass_no in range(cfg['passes']):
        rng = np.random.default_rng(cfg['layout_seed_start'] + pass_no)
        truth, kinds, surfaces = validation_layout(rng, cfg)
        sensor = dict(seed=cfg['sensor_seed_start'] + pass_no,
                      noise_sd_m=rng.uniform(*cfg['range_noise_sd_min_max_m']),
                      drop_probability=rng.uniform(*cfg['drop_probability_min_max']),
                      outlier_probability=cfg['outlier_probability'], outlier_size_m=cfg['outlier_size_m'])
        if rng.random() < cfg['gap_probability_per_pass']:
            center = rng.integers(0, CFG['cell_count']) * 2 + 1
            sensor['gap_s'] = [center-.48, center+.48]
        _, x, scan, _ = make_scan(CFG, surfaces, sensor)
        base, extended = (classify(x, scan, check_edges=choice) for choice in (False, True))
        for name, decisions in (('center',base), ('center_edge',extended)):
            counts = evaluate(decisions, truth)
            for k, count in counts.items():
                totals[name][k] = totals[name].get(k, 0) + count
        for i, (baseline, checked) in enumerate(zip(base, extended)):
            rows.append(dict(scan=f'V{pass_no+1:02d}', cell=i+1, kind=kinds[i], occupied=int(truth[i]),
                             center=baseline['state'], center_edge=checked['state'], reason=checked['reason'],
                             coverage=checked['coverage'], edge_run=checked['edge_run']))
    save_table(out / 'validation_cells.csv', rows)
    save_json(out / 'validation_metrics.json', totals)
    return rows, totals


if __name__ == '__main__':
    _, totals = run()
    print(totals)
