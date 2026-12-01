"""Figure QC par centre au format du rapport (largeur de texte A4, texte >= 8 pt).

Relit uniquement analysis/reports/qc_by_center/qc_by_center.csv, produit par qc_by_center.py.
La figure est dessinée à sa taille d'insertion (16 cm de large) : insérée avec
width=\\linewidth, ses polices gardent leur taille nominale.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/avc-mpl')
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LARGEUR_TEXTE_POUCES = 16 / 2.54  # A4, marges de 2,5 cm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table', type=Path, default=ROOT/'analysis/reports/qc_by_center/qc_by_center.csv')
    parser.add_argument('--output', type=Path, default=ROOT/'figures/qc_by_center.png')
    args = parser.parse_args()

    table = pd.read_csv(args.table).set_index('site').sort_index()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8,
                         'ytick.labelsize': 8, 'legend.fontsize': 8})

    fig, axes = plt.subplots(1, 3, figsize=(LARGEUR_TEXTE_POUCES, 8.4), sharey=True,
                             gridspec_kw={'width_ratios': [1.6, 1.2, 0.8]})
    positions = np.arange(len(table))
    bottom = np.zeros(len(table))
    for column, color, label in zip(['retained', 'excluded', 'errors'], ['#0f766e', '#c2410c', '#991b1b'],
                                    ['Retenus', 'Exclus', 'Erreurs']):
        axes[0].barh(positions, table[column], left=bottom, color=color, label=label, height=0.75)
        bottom += table[column].to_numpy()
    axes[0].set_yticks(positions, table.index)
    axes[0].set_ylim(len(table) - 0.5, -0.5)
    axes[0].legend(loc='upper right', frameon=False)
    axes[0].set_xlim(0, table.inventoried.max() * 1.05)
    axes[0].set_xlabel('Sujets inventoriés')
    axes[1].barh(positions, table.delay_missing_or_invalid_percent.fillna(0), color='#c2410c', height=0.75)
    axes[1].set(xlim=(0, 105), xlabel='Délai absent ou invalide\n(% des retenus)')
    axes[2].barh(positions, table.empty_masks, color='#0f766e', height=0.75)
    axes[2].set(xlim=(0, max(2, table.empty_masks.max() + 1)), xlabel='Masques vides\nparmi les retenus')
    for i, (_, row) in enumerate(table.iterrows()):
        if not row.retained:
            for ax in axes[1:]:
                ax.text(0.3, i, 'N/A', va='center', color='gray')
    for ax in axes:
        ax.grid(axis='x', alpha=.2)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0, pad=2)
    fig.tight_layout(w_pad=0.6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)
    print(args.output)


if __name__ == '__main__':
    main()
