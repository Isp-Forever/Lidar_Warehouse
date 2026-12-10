"""Анализ дальности LiDAR. По умолчанию обрабатывает три учебных файла из input/."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save_table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_scan(path):
    a = np.atleast_1d(np.genfromtxt(path, names=True, delimiter=',', invalid_raise=True))
    if not a.dtype.names or not {'time_s', 'x_m', 'range_m'}.issubset(a.dtype.names):
        raise ValueError('Нужны столбцы time_s,x_m,range_m')
    t, x, r = (np.array(a[k], dtype=float) for k in ('time_s', 'x_m', 'range_m'))
    if len(t) < 2 or not (np.isfinite(t).all() and np.isfinite(x).all()):
        raise ValueError('Нужны конечные время и координата минимум двух отсчётов')
    if (np.diff(t) <= 0).any() or (np.diff(x) < 0).any():
        raise ValueError('Время должно возрастать, координата прохода — не убывать')
    # Нулевой или отрицательный возврат дальномера также считается пропуском.
    r[(r <= 0) | ~np.isfinite(r)] = np.nan
    return t, x, r


def edge_run_length(x, depths, qualifies, max_step):
    longest = 0
    streak = 0
    previous = None
    for pos, hit in zip(x, qualifies & np.isfinite(depths)):
        if hit:
            streak = streak + 1 if previous is not None and 0 < pos - previous <= max_step else 1
            longest = max(longest, streak)
            previous = pos
        else:
            streak = 0
            previous = None
    return longest


def classify(x, ranges, cfg=CFG, check_edges=True):
    """Использует только координату, дальность, калибровку стены и заданную сетку адресов."""
    opt = cfg['decision']
    left, right = opt['central_fraction']
    pitch = cfg['cell_pitch_m']
    # Число ожидаемых отсчётов учитывает и строки, совсем потерянные при записи.
    nominal_step = cfg['speed_m_s'] / cfg['samples_per_s']
    expected_center = round((right - left) * pitch / nominal_step)
    cells = []
    for i in range(cfg['cell_count']):
        fraction = np.round(x / pitch - i, 10)
        middle = (fraction >= left) & (fraction < right)
        # Одинаковое сравнение десятичных порогов для CSV и значений генератора.
        depths = np.round(cfg['back_wall_m'] - ranges[middle & np.isfinite(ranges)], 10)
        count = len(depths)
        coverage = count / max(1, expected_center, int(middle.sum()))
        strong = float(np.mean(depths >= opt['strong_depth_m'])) if count else None
        weak = float(np.mean(depths >= opt['weak_depth_m'])) if count else None
        edges = ((fraction >= 0) & (fraction < left)) | ((fraction >= right) & (fraction < 1))
        edge_depths = np.round(cfg['back_wall_m'] - ranges[edges], 10)
        edge_run = edge_run_length(x[edges], edge_depths, edge_depths >= opt['strong_depth_m'],
                                   nominal_step * opt['max_step_ratio'])
        if coverage < opt['min_coverage'] or not count:
            state, reason = 'review', 'coverage'
        elif strong >= opt['occupied_fraction']:
            state, reason = 'occupied', 'near_returns'
        elif weak <= opt['empty_fraction']:
            state, reason = 'empty', 'background'
        else:
            state, reason = 'review', 'ambiguous_depth'
        if check_edges and state == 'empty' and edge_run >= opt['min_edge_run']:
            state, reason = 'review', 'edge_returns'
        cells.append(dict(cell=i+1, x_start_m=round(i*pitch, 5), x_end_m=round((i+1)*pitch, 5),
                          edge_run=edge_run, valid=count, coverage=coverage, fraction_strong=strong, fraction_weak=weak,
                          state=state, reason=reason))
    return cells


def reconcile(cells, ledger):
    if len(ledger) != len(cells) or any(v not in (0, 1) for v in ledger):
        raise ValueError('Ведомость должна содержать по одному значению 0/1 на ячейку')
    for row, booked in zip(cells, ledger):
        row['booked'] = int(booked)
        row['action'] = ('rescan' if row['state'] == 'review' else
                         'reconcile' if (row['state'] == 'occupied') != bool(booked) else 'accept')
    return cells


def get_frames(t, ranges, clean, cfg=CFG):
    """ОСШ относительно пустой стенки, на общей маске валидных наблюдений."""
    rows = []
    length = cfg['frame_s']
    block = np.floor((t - t[0]) / length).astype(int)
    for j in np.unique(block):
        inside = block == j
        valid = inside & np.isfinite(ranges)
        signal_energy = float(np.sum((cfg['back_wall_m'] - clean[valid])**2))
        error_energy = float(np.sum((ranges[valid] - clean[valid])**2))
        snr = float(10*np.log10(signal_energy/error_energy)) if signal_energy > 0 and error_energy > 0 else None
        rows.append(dict(start_s=float(t[0] + j*length), end_s=float(t[0]+(j+1)*length),
                         valid=int(valid.sum()), total=int(inside.sum()), snr_db=snr))
    return rows


def spectrum(x, fs, window='hann'):
    n = len(x)
    w = (0.5 - 0.5*np.cos(2*np.pi*np.arange(n)/n)) if window == 'hann' else np.ones(n)
    c = np.fft.rfft((x - np.mean(x)) * w)
    scale = np.full(len(c), 2.)
    scale[0] = 1.
    if n % 2 == 0:
        scale[-1] = 1.
    return np.fft.rfftfreq(n, 1/fs), np.abs(c)*scale/w.sum(), np.angle(c), scale*np.abs(c)**2


def spectral_study(t, ranges, cfg=CFG):
    fs = cfg['samples_per_s']
    if np.any(~np.isfinite(ranges)) or not np.allclose(np.diff(t), 1/fs):
        raise ValueError('Для спектра A нужен непрерывный равномерный интервал')
    x = cfg['back_wall_m'] - ranges
    n = len(x)
    f, a, phase, power = spectrum(x, fs)
    maxima = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:])) + 1
    best = maxima[np.argsort(a[maxima])[::-1][:3]]
    cumulative = np.cumsum(power[1:]); edge = np.searchsorted(cumulative, .95*cumulative[-1]) + 1
    centered = x - x.mean()
    coeff = np.fft.fft(centered)
    k = np.arange(n)
    direct = np.exp((-2j*np.pi/n) * np.outer(k, k)) @ centered
    energy = float(np.sum(centered**2))
    stats = dict(samples=n, duration_s=n/fs, df_hz=fs/n, nyquist_hz=fs/2,
                 base_hz=cfg['speed_m_s']/cfg['cell_pitch_m'], bandwidth95_hz=float(f[edge]),
                 symmetry_abs=float(np.max(np.abs(coeff[1:] - coeff[:0:-1].conj()))),
                 direct_fft_rel=float(np.max(abs(direct-coeff))/max(abs(coeff))),
                 inverse_max_m=float(np.max(np.abs(np.fft.ifft(coeff).real-centered))),
                 parseval_rel=float(abs(energy - np.sum(np.abs(coeff)**2)/n) / energy),
                 peaks=[dict(frequency_hz=float(f[i]), amplitude_m=float(a[i]), phase_rad=float(phase[i])) for i in best])
    return stats, [dict(frequency_hz=float(fi), amplitude_m=float(ai), phase_rad=float(ph),
                        power_fraction=float(pi / np.sum(power[1:])))
                   for fi, ai, ph, pi in zip(f[1:], a[1:], phase[1:], power[1:])]


def leakage_study(cfg=CFG):
    fs = cfg['samples_per_s']; tone = cfg['speed_m_s']/cfg['cell_pitch_m']
    rows = []
    for seconds, window in ((16,'rect'), (15,'rect'), (15,'hann')):
        n = round(seconds*fs)
        sample_t = np.arange(n)/fs
        f, _, _, power = spectrum(np.cos(2*np.pi*tone*sample_t), fs, window)
        outside = abs(f-tone) > 2*(fs/n) + 1e-12
        rows.append(dict(duration_s=seconds, window=window, df_hz=fs/n, periods=seconds*tone,
                         outside_percent=float(100*power[outside].sum()/power.sum())))
    return rows


def evaluate(cells, truth):
    result = dict(tp=0, tn=0, fp=0, fn=0, review_occupied=0, review_empty=0)
    for cell, positive in zip(cells, truth):
        state = cell['state']
        if state == 'review':
            category = 'review_occupied' if positive else 'review_empty'
        elif state == 'occupied':
            category = 'tp' if positive else 'fp'
        else:
            category = 'fn' if positive else 'tn'
        result[category] += 1
    return result


def run():
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    ref = ROOT / 'input' / 'reference'
    ledger = json.loads((ROOT / 'input/ledger.json').read_text(encoding='utf-8'))
    layouts = json.loads((ref / 'layouts.json').read_text(encoding='utf-8'))
    summary = {'data_origin':'synthetic', 'scenarios':{}}
    events = {}
    for case in CFG['scenarios']:
        t, x, ranges = read_scan(ROOT / 'input' / f'{case}.csv')
        cells = reconcile(classify(x, ranges), ledger[case])
        events[case] = cells
        reference = np.genfromtxt(ref / f'{case}_clean.csv', names=True, delimiter=',')
        if not np.array_equal(t, reference['time_s']):
            raise ValueError('Время сигнала и эталона не совпало')
        frame_rows = get_frames(t, ranges, reference['clean_range_m'])
        save_table(out / f'{case}_frames.csv', frame_rows)
        snrs = [r['snr_db'] for r in frame_rows if r['snr_db'] is not None]
        summary['scenarios'][case] = dict(valid_samples=int(np.isfinite(ranges).sum()), n=len(ranges),
            frames_with_snr=len(snrs), median_frame_snr_db=float(np.median(snrs)) if snrs else None,
            **evaluate(cells, [box is not None for box in layouts[case]]))
        if case == 'A':
            summary['spectrum_A'], spectrum_rows = spectral_study(t, ranges)
            save_table(out / 'A_spectrum.csv', spectrum_rows)
    summary['test_BC'] = {k:sum(summary['scenarios'][s][k] for s in ('B','C')) for k in ('tp','tn','fp','fn','review_occupied','review_empty')}
    t, x, ranges = read_scan(ROOT / 'input/C.csv')
    summary['central_only_C'] = evaluate(classify(x, ranges, check_edges=False),
                                         [box is not None for box in layouts['C']])
    summary['leakage'] = leakage_study()
    save_json(out / 'events.json', events)
    save_json(out / 'metrics.json', summary)
    save_table(out / 'inventory.csv', [dict(scenario=s, **c) for s, cells in events.items() for c in cells])
    return events, summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--scan', type=Path, help='CSV для отдельного прохода без эталона и ведомости')
    cli.add_argument('--out', type=Path, help='путь к JSON с оценками ячеек для --scan')
    cli.add_argument('--config', type=Path, help='геометрия и пороги отдельного прохода')
    args = cli.parse_args()
    if args.scan and args.out:
        local_cfg = json.loads(args.config.read_text(encoding='utf-8')) if args.config else CFG
        _, x, scan = read_scan(args.scan)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.out, classify(x, scan, local_cfg))
        print(args.out)
    elif args.scan or args.out or args.config:
        cli.error('Для отдельного прохода задайте --scan и --out')
    else:
        _, metrics = run()
        print('B + C:', metrics['test_BC'])
