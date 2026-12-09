"""Redraw saved BERT Figure-3 results; no model loading or inference.

Position counts expand the actual position-shared masks over non-PAD positions.
They do not turn the existing feature selection into a position-specific circuit.
"""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


METHODS = ('selected', 'random', 'activation_matched')
ERRORS = ('default', 'keep')
COLORS = {'selected': '#B6582B', 'random': '#3568A5', 'activation_matched': '#288575'}
MARKERS = {'selected': 'o', 'random': 's', 'activation_matched': '^'}
LABELS = {'selected': 'Selected', 'random': 'Random', 'activation_matched': 'Activation-matched'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_reviewed_data(source, official):
    source, official = Path(source), Path(official)
    summary = _bert_paths().loads_result_json((source/'summary.json').read_text())
    identity = _bert_paths().loads_result_json((source/'identity.json').read_text())
    alignment = _bert_paths().loads_result_json((official/'sample_alignment.json').read_text())
    if not summary.get('complete'):
        raise ValueError('Figure-3 experiment is incomplete; do not label it as a full result.')
    if len(set(identity['evaluation_ids'])) != len(identity['evaluation_ids']):
        raise ValueError('Duplicate Figure-3 evaluation IDs.')
    by_id = {r['sample_id']: r for r in alignment['included']}
    if len(by_id) != len(alignment['included']):
        raise ValueError('Duplicate cached token-count IDs.')
    lengths, classes = [], []
    # Verify sample hashes/model and lengths against original saved input_ids.
    # Only derived aggregate counts are exported; no texts or sample IDs.
    for sid, expected_hash in zip(identity['evaluation_ids'], identity['evaluation_hashes'], strict=True):
        row = by_id[sid]
        saved = _bert_paths().loads_result_json((official/'attributions'/f"sample_{row['dataset_index']:05d}.json").read_text())
        if saved['sample_id'] != sid or saved['text_hash'] != expected_hash:
            raise ValueError('Figure-3/token-length sample alignment mismatch.')
        if saved['model_fingerprint'] != identity['model']:
            raise ValueError('Figure-3/token-length model mismatch.')
        length = len(saved['input_ids'])
        if length != row['token_count'] or not 3 <= length <= 200:
            raise ValueError('Invalid non-PAD token count, including CLS/SEP.')
        lengths.append(length)
        classes.append(saved['target_class'])
    lengths = np.asarray(lengths, dtype=int)
    classes = np.asarray(classes, dtype=int)
    raw = pd.read_csv(source/'results.csv')
    frame = raw[(raw.group == 'overall') & raw.error_mode.isin(ERRORS)].copy()
    key = ['start_layer', 'method', 'error_mode', 'top_k_per_layer']
    if frame.duplicated(key).any() or set(frame.method) != set(METHODS):
        raise ValueError('Duplicate or missing method conditions.')
    starts = sorted(frame.start_layer.unique(), reverse=True)
    ks = sorted(frame.top_k_per_layer.unique())
    expected = {(s, m, e, k) for s in starts for m in METHODS for e in ERRORS for k in ks}
    if set(frame[key].itertuples(index=False, name=None)) != expected:
        raise ValueError('Missing measured conditions; no interpolation/fill is allowed.')
    if not (frame.n == len(lengths)).all():
        raise ValueError('Metric and node-count populations differ.')
    for name, target in [('negative', 0), ('positive', 1)]:
        if not (raw.loc[raw.group == name, 'n'] == int((classes == target).sum())).all():
            raise ValueError('Original-class strata do not match cached evaluation inputs.')
    denominator = frame.fm - frame.fempty
    if (denominator.abs() < 1e-6).any():
        raise ValueError('Unstable denominator; inspect raw results before plotting.')
    for metric, numerator in [('faithfulness', frame.fc-frame.fempty),
                              ('completeness', frame.fccomp-frame.fempty)]:
        if not np.isfinite(frame[metric]).all() or not np.allclose(frame[metric], numerator/denominator, atol=1e-10, rtol=1e-10):
            raise ValueError('Saved metric does not match its original margin definition.')
    n_layers = 12-frame.start_layer
    expected_features = n_layers*frame.top_k_per_layer
    expected_errors = np.where(frame.error_mode == 'keep', n_layers, 0)
    if not ((frame.feature_node_count == expected_features).all()
            and (frame.error_node_count == expected_errors).all()
            and (frame.node_count == frame.feature_node_count+frame.error_node_count).all()):
        raise ValueError('Saved mask counts do not match position-shared Top-K semantics.')
    frame['aggregate_nodes'] = frame.node_count.astype(int)
    # Every selected mask coordinate applies at every valid token position.
    # Error is one vector node per layer/position, not 768 separate neurons.
    frame['position_nodes_mean'] = frame.aggregate_nodes*float(lengths.mean())
    frame['position_nodes_min'] = frame.aggregate_nodes*int(lengths.min())
    frame['position_nodes_max'] = frame.aggregate_nodes*int(lengths.max())
    frame['token_count_mean_including_CLS_SEP'] = float(lengths.mean())
    metadata = dict(
        samples=len(lengths), token_count_mean=float(lengths.mean()),
        token_count_min=int(lengths.min()), token_count_max=int(lengths.max()),
        measured_k_per_layer=[int(k) for k in ks], source_results=str(source/'results.csv'),
        source_identity=str(source/'identity.json'), token_count_source=str(official/'sample_alignment.json'),
        node_count_definition='mean over examples of retained mask coordinates (layer, position, feature/error)',
        selection_definition='existing layer/feature IDs shared across all valid positions; not position-thresholded selection',
        counts_include_CLS_SEP=True, counts_include_padding=False,
        counts_are_mask_coordinates_not_number_of_nonzero_activations=True,
        metrics_unchanged=True, model_inference_performed=False,
        error_modes={'default': 'errors outside C', 'keep': 'errors in C'},
        remove_mode='exact default alias, excluded to avoid duplicate curves',
        uncertainty='point estimates only; no new confidence intervals are calculated',
    )
    return frame.sort_values(key), metadata


def draw(frame, metadata, output, count='position', detail=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'semibold', 'pdf.fonttype': 42})
    xkey = 'position_nodes_mean' if count == 'position' else 'aggregate_nodes'
    starts = sorted(frame.start_layer.unique(), reverse=True)
    fig, axes = plt.subplots(2, len(starts), figsize=(13.4, 9.3), squeeze=False)
    handles = []
    for col, start in enumerate(starts):
        subset = frame[frame.start_layer == start]
        for row, metric in enumerate(['faithfulness', 'completeness']):
            ax = axes[row, col]
            for method in METHODS:
                if detail and row == 1 and method != 'selected':
                    continue
                for error in ERRORS:
                    points = subset[(subset.method == method) & (subset.error_mode == error)].sort_values(xkey)
                    label = LABELS[method]+' / '+('errors in C' if error == 'keep' else 'errors outside C')
                    line, = ax.plot(points[xkey], points[metric], color=COLORS[method],
                        ls='--' if error == 'keep' else '-', lw=1.6,
                        marker=MARKERS[method], ms=6.5, mew=1.2,
                        mfc='white' if error == 'keep' else COLORS[method],
                        label=label, zorder=4 if method == 'selected' else 3)
                    if col == 0 and row == 0:
                        handles.append(line)
                    if detail and row == 1:
                        for x, y in zip(points[xkey], points[metric]):
                            ax.annotate(f'{y:.4f}', (x, y), xytext=(0, 8), textcoords='offset points',
                                        ha='center', fontsize=8, color=COLORS[method])
            ideal = 1 if row == 0 else 0
            ax.axhline(0, color='#A7ADB4', lw=.8, zorder=0)
            if not detail:
                ax.axhline(ideal, color='#707780', lw=1, ls=':', zorder=0)
                low = min(-.045, float(frame[metric].min())-.015)
                high = max(1.065, float(frame[metric].max())+.035)
            else:
                values = frame[metric] if row == 0 else frame.loc[frame.method == 'selected', metric]
                spread = float(values.max()-values.min())
                pad = max(.004 if row == 0 else .008, spread*.22)
                low, high = float(values.min())-pad, float(values.max())+pad
            ax.set_ylim(low, high)
            ax.set_xlim(0, float(subset[xkey].max())*1.075)
            ax.set_title(f'Layers {start}\N{EN DASH}11 | '+(
                'Faithfulness'+(' (zoom)' if detail else '') if row == 0 else
                'Completeness'+(' (selected only, zoom)' if detail else '')))
            ax.set_ylabel(metric.capitalize())
            ax.set_xlabel('Mean retained position-specific nodes per example' if count == 'position'
                          else 'Retained aggregate nodes (layer, feature/error)')
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:,.0f}'))
            ax.grid(axis='y', color='#E1E5E9', lw=.7)
            ax.set_axisbelow(True)
    fig.suptitle(f"BERT-SST2 node-set evaluation | N={metadata['samples']:,}"+
                 (' | DETAIL VIEW' if detail else ' | FULL SCALE'), fontsize=15, y=.985)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .935),
               ncol=3, fontsize=9, frameon=False, handlelength=2.5)
    if count == 'position':
        footer = ('x counts the position-expanded retained mask, averaged over all examples; CLS/SEP included, PAD excluded.\n'
                  'Feature IDs remain tied across positions: this is the existing aggregate-selected experiment, not a position-thresholded circuit.\n')
    else:
        footer = ('x counts layer/feature masks shared across all valid positions; one error-vector mask per evaluated layer.\n'
                  'Aggregate counts are not comparable to position-specific node budgets in the original paper.\n')
    footer += ('Only measured K='+', '.join(str(k) for k in metadata['measured_k_per_layer'])+
               ' per layer are shown; connecting lines are guides. '+
               ('Zoomed bottom panels show SELECTED only; use the full-scale figure for all controls.' if detail
                else 'Original normalization and negative values are preserved.'))
    fig.text(.08, .055, footer, fontsize=8.3, va='bottom', color='#46515D', linespacing=1.55)
    fig.subplots_adjust(left=.08, right=.98, top=.80, bottom=.185, hspace=.55, wspace=.23)
    stem = f'figure3_{count}_nodes'+('_detail' if detail else '')
    for suffix in ['png', 'pdf']:
        fig.savefig(output/(stem+'.'+suffix), dpi=190, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return output/(stem+'.png')


def generate(source, official, output=None):
    source, official = Path(source).resolve(), Path(official).resolve()
    protected = [p for p in source.iterdir() if p.is_file()]
    before = {str(p): digest(p) for p in protected}
    frame, metadata = load_reviewed_data(source, official)
    provenance = {str(p): digest(p) for p in [source/'results.csv', source/'identity.json',
                  source/'summary.json', official/'sample_alignment.json', Path(__file__)]}
    key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    output = Path(output).resolve() if output else source.parent.parent/'figure3_validation_replots'/key
    if output == source or source in output.parents:
        raise ValueError('Write plots to a separate directory; preserve all original Figure-3 files.')
    output.mkdir(parents=True, exist_ok=True)
    metadata['source_sha256'] = provenance
    frame.to_csv(output/'plot_data.csv', index=False)
    images = [draw(frame, metadata, output, 'position'),
              draw(frame, metadata, output, 'position', detail=True),
              draw(frame, metadata, output, 'aggregate')]
    metadata['old_files_changed'] = [p for p, h in before.items() if digest(p) != h]
    if metadata['old_files_changed']:
        raise AssertionError('An original Figure-3 file changed while plotting.')
    (output/'plot_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (output/'README.md').write_text(
        '# Figure-3 redraw from existing BERT-SST2 results\n\n'
        'No training, inference, feature selection, or metric recomputation experiment is run. '
        'Saved normalized scores are checked against their saved raw margin means.\n\n'
        'Main figure: mean number of retained position-specific mask coordinates per example. '
        'For this position-shared mask, N_position(s) = N_aggregate * token_count(s). '
        'Counts include CLS/SEP and all selected coordinates, including inactive coordinates; padding is excluded. '
        'An SAE reconstruction error is one vector node at each layer/position.\n\n'
        'Because examples have different lengths, x is explicitly an average, not one fixed circuit size. '
        'Selection still ties feature IDs across positions; this redraw is not a strict replication '
        'of the paper\'s position-specific thresholded circuits. Recounting changes x only, not the measured intervention or y values.\n\n'
        'The detail figure preserves the full-scale companion and labels its restricted y domains; '
        'bottom detail panels show only selected features. No confidence intervals are invented.\n\n'
        f"N={metadata['samples']}; mean valid token count={metadata['token_count_mean']:.6f}; "
        f"range={metadata['token_count_min']}..{metadata['token_count_max']}.\n\n"
        'plot_data.csv is the exact aggregate table underlying every plotted point; '
        'plot_metadata.json records source hashes and definitions.\n', encoding='utf-8')
    return output, images, frame, metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('/root/autodl-tmp/SFC-ALTI/results/bert/bert_sst2/figure3_validation/42267c56667ab3d7'))
    parser.add_argument('--official', type=Path, default=Path('/root/autodl-tmp/SFC-ALTI/results/bert/bert_sst2/official_protocol/first_1000_test/all'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output, images, frame, metadata = generate(args.source, args.official, args.output)
    print('OUTPUT='+str(output))
    print(json.dumps({k: metadata[k] for k in ['samples', 'token_count_mean', 'token_count_min', 'token_count_max', 'metrics_unchanged', 'old_files_changed']}))
    for p in images:
        print('FIGURE='+str(p))
