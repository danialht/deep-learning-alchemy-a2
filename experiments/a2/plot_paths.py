"""Shared output locations for assignment figures, grouped by problem."""
from pathlib import Path

PLOTS_ROOT = Path(__file__).resolve().parent / 'plots'


def plot_path(problem: int, filename: str) -> Path:
    """Return a figure path, creating its problem directory when needed."""
    if problem < 1:
        raise ValueError('Problem number must be positive')
    if Path(filename).name != filename:
        raise ValueError('Expected a filename without directory components')
    directory = PLOTS_ROOT / f'p{problem}'
    directory.mkdir(parents=True, exist_ok=True)
    return directory / filename
