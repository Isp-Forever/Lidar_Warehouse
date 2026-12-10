"""Воспроизводимый генератор синтетических профилей дальности и эталонных кривых."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def make_scan(cfg, boxes, settings):
    fs = cfg['samples_per_s']
    samples_in_cell = cfg['cell_pitch_m'] / cfg['speed_m_s'] * fs
    if not np.isclose(samples_in_cell, round(samples_in_cell)):
        raise ValueError('Генератор ожидает целое число отсчётов на ячейку')
    samples_in_cell = round(samples_in_cell)
    n = np.arange(samples_in_cell * len(boxes))
    time = n / fs
    position = time * cfg['speed_m_s']
    phase = (n % samples_in_cell) / samples_in_cell
    cell = n // samples_in_cell
    clean = np.full(len(time), cfg['back_wall_m'], dtype=float)
    for i, box in enumerate(boxes):
        if box is None:
            continue
        start, stop, depth = box
        hits = (cell == i) & (phase >= start) & (phase < stop)
        clean[hits] -= depth

    rng = np.random.default_rng(settings['seed'])
    measured = clean + rng.normal(0.0, settings['noise_sd_m'], len(time))
    spikes = rng.random(len(time)) < settings['outlier_probability']
    measured[spikes] += settings['outlier_size_m'] * rng.choice([-1, 1], spikes.sum())
    step = cfg['range_step_m']
    measured = np.round(measured / step) * step
    missing = rng.random(len(time)) < settings['drop_probability']
    if 'gap_s' in settings:
        start, stop = settings['gap_s']
        missing |= (time >= start) & (time < stop)
    measured[missing] = np.nan
    return time, position, measured, clean


def run():
    cfg = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    ref_dir = ROOT / 'input' / 'reference'
    layouts = json.loads((ref_dir / 'layouts.json').read_text(encoding='utf-8'))
    for case, settings in cfg['scenarios'].items():
        t, pos, scan, clean = make_scan(cfg, layouts[case], settings)
        np.savetxt(ROOT / 'input' / f'{case}.csv', np.c_[t, pos, scan], delimiter=',',
                   fmt='%.8f', comments='', header='time_s,x_m,range_m')
        np.savetxt(ref_dir / f'{case}_clean.csv', np.c_[t, clean], delimiter=',',
                   fmt='%.8f', comments='', header='time_s,clean_range_m')


if __name__ == '__main__':
    run()
