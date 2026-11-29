import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
import torch


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def curve_metrics(prediction, truth, days, tracer):
    error = prediction - truth
    result = dict(mae=float(np.abs(error).mean()), mse=float(np.square(error).mean()),
                  bias=float(error.mean()),
                  temporal_rate_mae_per_day=float(np.abs(np.diff(error) / np.diff(days)).mean()))
    if tracer:
        prominence = max(.001, .05 * np.ptp(truth))
        true_peaks = find_peaks(truth, prominence=prominence)[0]
        predicted_peaks = find_peaks(prediction, prominence=prominence)[0]
        remaining = list(predicted_peaks)
        matched = []
        for peak in true_peaks:
            if remaining:
                nearest = min(remaining, key=lambda other: abs(days[peak] - days[other]))
                if abs(days[peak] - days[nearest]) <= 30:
                    matched.append((peak, nearest))
                    remaining.remove(nearest)
        result.update(true_peak_count=len(true_peaks), predicted_peak_count=len(predicted_peaks),
                      matched_peaks=len(matched),
                      matched_peak_time_mae_days=float(np.mean([abs(days[a] - days[b]) for a, b in matched])) if matched else float('nan'),
                      matched_peak_height_mae=float(np.mean([abs(truth[a] - prediction[b]) for a, b in matched])) if matched else float('nan'),
                      first_peak_error_at_true_time=float(prediction[true_peaks[0]] - truth[true_peaks[0]]) if len(true_peaks) else float('nan'),
                      second_peak_error_at_true_time=float(prediction[true_peaks[1]] - truth[true_peaks[1]]) if len(true_peaks) > 1 else float('nan'))
    return result


@torch.inference_mode()
def predict_case(model, data, case):
    packed, times, _ = data.collate_fn([
        (data.geometries[case], data.val_dataset.times, data.fields[case].unsqueeze(1))
    ])
    packed = {name: value.to(model.device) for name, value in packed.items()}
    prediction = model.denormalize(model(packed, times.to(model.device)))
    return prediction[0, :, 0].float().cpu().numpy()


def plot_wells(data, case, split, prediction, folder):
    import matplotlib.pyplot as plt

    cols, rows = np.asarray(data.report_well_cells).T
    count = len(cols)
    fig, axes = plt.subplots((count + 1) // 2, 2, figsize=(11, 3.2 * ((count + 1) // 2)), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= count:
            ax.axis('off')
            continue
        truth = data.fields[case, :, rows[i], cols[i]].numpy()
        ax.plot(data.times_days, truth, color='black', label='Truth')
        ax.plot(data.times_days, prediction[:, rows[i], cols[i]], color='#d55e00', label='Prediction')
        ax.set(title=data.report_well_names[i], xlabel='Time (days)', ylabel=data.target)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f'Case {case} ({split})')
    fig.tight_layout()
    fig.savefig(folder / f'case_{case}_wells.png', dpi=150)
    plt.close(fig)


def plot_fields(data, case, split, prediction, folder):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    truth = data.fields[case].numpy()
    error = prediction - truth
    indices = list(dict.fromkeys(int(np.argmin(np.abs(data.times_days - day)))
                                 for day in (60, 180, 360, 720)))
    units = {'tracer_mgkg': 'mg/kg', 'temperature_C': '°C', 'pressure_MPa': 'MPa'}
    unit = units[data.target]
    fig, axes = plt.subplots(3, len(indices), figsize=(4.2 * len(indices), 10),
                             squeeze=False, constrained_layout=True)
    for column, index in enumerate(indices):
        field_min = min(float(truth[index].min()), float(prediction[index].min()))
        field_max = max(float(truth[index].max()), float(prediction[index].max()))
        field_norm = Normalize(field_min, field_max)
        error_max = max(float(np.abs(error[index]).max()), 1e-12)
        error_norm = Normalize(-error_max, error_max)
        for row, (values, label) in enumerate(((truth, 'Truth'),
                                                (prediction, 'Prediction'),
                                                (error, 'Prediction − truth'))):
            image = axes[row, column].imshow(values[index], origin='lower', extent=(0, 1, 0, 1),
                                             cmap='RdBu_r' if row == 2 else 'viridis',
                                             norm=error_norm if row == 2 else field_norm)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            axes[row, column].set_title(f'{label} · {data.times_days[index]:g} days')
            if row in (1, 2):
                colorbar_axes = axes[:2, column].tolist() if row == 1 else axes[row, column]
                fig.colorbar(image, ax=colorbar_axes, fraction=.045, pad=.025, label=unit)
    fig.suptitle(f'Case {case} ({split}): field comparison')
    fig.savefig(folder / f'case_{case}_fields.png', dpi=150)
    plt.close(fig)


@torch.inference_mode()
def write_report(model, data, folder, fixed_case=1490, first_cases=10, full_validation=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    selected = {split: ids[:first_cases] for split, ids in data.multipeak_cases.items()}
    plotted = set(selected['train'] + selected['validation'] + [fixed_case])
    cases = list(dict.fromkeys(selected['train'] + selected['validation'] + [fixed_case]))
    if full_validation:
        cases = list(dict.fromkeys(cases + data.split_case_indices['validation']))
    case_split = {case: split for split, cases_in_split in data.split_case_indices.items()
                  for case in cases_in_split}
    cols, rows = np.asarray(data.report_well_cells).T
    fields, field_times, wells, predictions, truths = [], [], [], [], []
    model.eval()
    for position, case in enumerate(cases):
        prediction = predict_case(model, data, case)
        truth = data.fields[case].numpy()
        error = prediction - truth
        split = case_split[case]
        fields.append(dict(case_row=case, split=split, mae=float(np.abs(error).mean()),
                           mse=float(np.square(error).mean()), bias=float(error.mean()),
                           max_abs_error=float(np.abs(error).max())))
        for t, day in enumerate(data.times_days):
            field_times.append(dict(case_row=case, split=split, day=float(day),
                                    mae=float(np.abs(error[t]).mean()),
                                    mse=float(np.square(error[t]).mean()),
                                    bias=float(error[t].mean())))
        for i, name in enumerate(data.report_well_names):
            values = curve_metrics(prediction[:, rows[i], cols[i]], truth[:, rows[i], cols[i]],
                                   data.times_days, data.target == 'tracer_mgkg')
            wells.append(dict(case_row=case, split=split, well=name, **values))
        predictions.append(prediction[:, rows, cols])
        truths.append(truth[:, rows, cols])
        if case in plotted:
            plot_wells(data, case, split, prediction, folder)
        if case == fixed_case:
            plot_fields(data, case, split, prediction, folder)
        if (position + 1) % 50 == 0:
            print(f'Report: {position + 1}/{len(cases)} cases', flush=True)

    write_csv(folder / 'field_metrics.csv', fields)
    write_csv(folder / 'field_time_metrics.csv', field_times)
    write_csv(folder / 'well_metrics.csv', wells)
    summaries = []
    for split in ('train', 'validation'):
        for name in data.report_well_names:
            group = [row for row in wells if row['split'] == split and row['well'] == name]
            if not group:
                continue
            summary = dict(split=split, well=name, cases=len(group),
                           mae=float(np.mean([row['mae'] for row in group])),
                           mse=float(np.mean([row['mse'] for row in group])),
                           bias=float(np.mean([row['bias'] for row in group])))
            summary['rmse'] = summary['mse'] ** .5
            if data.target == 'tracer_mgkg':
                for key in ('true_peak_count', 'predicted_peak_count', 'matched_peaks'):
                    summary[key] = sum(row[key] for row in group)
            summaries.append(summary)
    write_csv(folder / 'well_summary.csv', summaries)
    np.savez_compressed(folder / 'well_curves.npz', case_rows=cases, days=data.times_days,
                        well_names=data.report_well_names, col_row=data.report_well_cells,
                        prediction=np.stack(predictions), truth=np.stack(truths),
                        reference_days=data.reference_days, reference_truth=data.reference_well_curves[cases])
    metadata = dict(model=model.model_name, target=data.target, evaluation_cases=cases,
                    selected_multipeak_cases=selected, full_validation=full_validation,
                    peak_definition='Same truth-based prominence max(0.001, 0.05 * truth range); nearest unmatched peak within 30 days, in truth-peak order.',
                    peak_errors='Matched peak height MAE compares matched extrema; signed first/second peak errors are evaluated at truth peak times.',
                    metrics='Unweighted physical-unit errors at selected prediction times.')
    (folder / 'report.json').write_text(json.dumps(metadata, indent=2) + '\n')
    if full_validation:
        group = [row for row in fields if row['split'] == 'validation']
        summary = dict(model=model.model_name, validation_cases=len(group),
                       validation_samples=len(group) * len(data.times_days),
                       mae=float(np.mean([row['mae'] for row in group])),
                       mse=float(np.mean([row['mse'] for row in group])),
                       bias=float(np.mean([row['bias'] for row in group])),
                       max_abs_error=max(row['max_abs_error'] for row in group))
        summary['rmse'] = summary['mse'] ** .5
        (folder / 'validation_metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Saved diagnostics: {folder}', flush=True)
