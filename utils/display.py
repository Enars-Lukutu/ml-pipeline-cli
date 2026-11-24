from typing import List, Dict, Any
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()


def print_banner(text: str):
    console.print(Panel.fit(f"[bold green]{text}[/bold green]"))


def print_results_table(title: str, results: List[Dict[str, Any]], style_color: str = "cyan"):
    if not results:
        console.print("[yellow]No results to display.[/yellow]")
        return

    table = Table(title=title)
    headers = list(results[0].keys())

    for col in headers:
        table.add_column(col, justify="center", style=style_color, overflow="fold")

    for row in results:
        table.add_row(*[str(val) for val in row.values()])

    console.print(table)

def print_anomalies(model_name, df, mask, max_rows=10, max_cols=8):
    idx = [i for i, flag in enumerate(mask) if flag]
    if df.shape[1] > max_cols:  # tableau lisible sur un terminal standard
        console.print(f'[red]({max_cols}/{df.shape[1]} colonnes affichées)[/red]')
        df = df.iloc[:, :max_cols]
    table = Table(title=f'Anomalies détectées - {model_name} ({len(idx)})',
                  title_style='bold red', border_style='red')
    table.add_column('index', style='red', justify='right')
    for col in df.columns:
        table.add_column(str(col), style='bold red', overflow='fold')
    for i in idx[:max_rows]:
        table.add_row(str(i), *[str(v) for v in df.iloc[i].tolist()])
    console.print(table)
    if len(idx) > max_rows:
        console.print(f'[red]... {len(idx) - max_rows} autre(s) anomalie(s) non affichée(s).[/red]')


def plot_anomalies(projection, model_detections):
    import matplotlib.pyplot as plt

    columns = min(2, len(model_detections))
    rows = (len(model_detections) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows, columns, figsize=(7 * columns, 5 * rows), squeeze=False,
        sharex=True, sharey=True
    )
    for axis, (model_name, model_mask) in zip(axes.flat, model_detections):
        mask = np.asarray(model_mask, dtype=bool)
        anomaly_count = int(np.count_nonzero(mask))
        axis.scatter(
            projection[~mask, 0], projection[~mask, 1],
            color='blue', label='Normaux', alpha=0.7
        )
        axis.scatter(
            projection[mask, 0], projection[mask, 1],
            color='red', label='Anomalies', alpha=0.8
        )
        axis.set_title(
            f'{model_name}\nAnomalies : {anomaly_count}/{len(mask)} '
            f'({anomaly_count / len(mask):.1%})'
        )
        axis.set_xlabel('Composante principale 1')
        axis.set_ylabel('Composante principale 2')
        axis.legend()
    for axis in axes.flat[len(model_detections):]:
        axis.set_visible(False)
    figure.suptitle('Détection d’anomalies — projection PCA', fontsize=14)
    figure.tight_layout()
    plt.show()
