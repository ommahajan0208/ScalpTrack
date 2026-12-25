"""Export aggregate tables and a standalone figure from saved robustness scores."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['Original', 'Horizontal flip', 'Rotate -10 deg', 'Rotate +10 deg',
          'Brightness -10%', 'Brightness +10%', 'Contrast -10%', 'Contrast +10%',
          'Gaussian blur (sigma 1)', 'Gaussian noise (sigma 5)', 'Center crop 90%', 'Center crop 75%']


def run(artifacts, figure, table):
    interval_table = table.with_name(table.stem + '_intervals.csv')
    if any(path.exists() for path in [figure, figure.with_suffix('.svg'), table, interval_table]):
        raise FileExistsError('Export destinations must be new')
    report = json.loads((artifacts / 'report.json').read_text())
    left = [row for row in report['summaries'] if row['cohort'] == 'historical_test']
    right = [row for row in report['summaries'] if row['cohort'] == 'scin_exposed_holdout']
    if len(left) != len(LABELS) or [row['transformation'] for row in left] != [row['transformation'] for row in right]:
        raise ValueError('Aligned complete transformation tables required')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.8), sharey=True)
    for ax, rows, key, title, color, limits in [
        (axes[0], left, 'head_label_agreement', 'Historical label agreement\n128 images / 127 copy groups', '#0072B2', (0, 100)),
        (axes[1], right, 'non_scalp_false_reports', 'SCIN non-scalp false reports\n101 source-case groups', '#D55E00', (0, 40)),
    ]:
        values = np.array([row[key]['rate'] * 100 for row in rows])
        intervals = [row[key] if key == 'head_label_agreement' else row['negative_group_wilson_interval'] for row in rows]
        lower = np.array([item['lower'] * 100 for item in intervals])
        upper = np.array([item['upper'] * 100 for item in intervals])
        ax.barh(np.arange(len(rows)), values, color=['#374151'] + [color] * (len(rows) - 1), alpha=.88,
                xerr=np.maximum(0, np.vstack([values - lower, upper - values])),
                error_kw={'ecolor': '#111827', 'capsize': 3, 'linewidth': 1})
        ax.axvline(values[0], color='#64748B', linestyle='--', linewidth=1)
        ax.set_title(title, pad=14)
        ax.set_xlim(*limits)
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis='x', color='#E2E8F0', linewidth=.7)
        ax.set_axisbelow(True)
        ax.set_xlabel('Equal-group-weighted rate')
    axes[0].set_yticks(np.arange(len(LABELS)), LABELS)
    axes[0].invert_yaxis()
    fig.suptitle('Augmentation robustness: frozen legacy model', fontsize=16, y=.98)
    fig.text(.02, .025, 'Error bars: whole-group bootstrap 95% (left), Wilson 95% (right). Dashed lines: original rates.\n'
             'Every row reuses the same originals; augmented copies do not add independent cases. Source labels are experimental references.', fontsize=9)
    fig.tight_layout(rect=(0, .075, 1, .94))
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=180)
    fig.savefig(figure.with_suffix('.svg'))
    plt.close(fig)
    table.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(artifacts / 'summary.csv', table)
    expanded = []
    for row in report['summaries']:
        item = {name: row[name] for name in ['cohort', 'transformation', 'images', 'groups', 'eligible']}
        for name in ['head_label_agreement', 'head_stability', 'non_scalp_false_reports']:
            item.update({f'{name}_{key}': value for key, value in row[name].items()})
        item.update({f'negative_wilson_{key}': value for key, value in row['negative_group_wilson_interval'].items()
                     if key != 'assumption'})
        expanded.append(item)
    pd.DataFrame(expanded).to_csv(interval_table, index=False)
    print(f'Exported {figure}, {table} and {interval_table}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=ROOT / 'outputs/results/reliability/augmentation/external_benchmark_20261221')
    parser.add_argument('--figure', type=Path, default=ROOT / 'outputs/figures/reliability/augmentation_benchmark_20261221.png')
    parser.add_argument('--table', type=Path, default=ROOT / 'reports/augmentation_benchmark_20261221.csv')
    args = parser.parse_args()
    run(args.artifacts, args.figure, args.table)
