"""Collect and validate nominal training budgets before creating output files."""
import json
from pathlib import Path


def budget_for(environment):
    path = Path(__file__).resolve().parent / 'configs' / 'training_budgets.json'
    return json.loads(path.read_text(encoding='utf-8'))['environments'][environment]


def collect(parser, labels, supplied, *, expected_total=None):
    if supplied is None:
        try:
            supplied = [int(input(f'{label} (environment interactions): ')) for label in labels]
        except (EOFError, ValueError):
            parser.error('Enter a positive integer for each stage or pass the values at launch.')
    if len(supplied) != len(labels) or any(value <= 0 for value in supplied):
        parser.error('Expected one positive integer per stage: ' + ', '.join(labels))
    if expected_total is not None and sum(supplied) != expected_total:
        parser.error(f'Training budgets must sum to {expected_total:,} environment interactions; '
                     f'received {sum(supplied):,}.')
    return supplied
