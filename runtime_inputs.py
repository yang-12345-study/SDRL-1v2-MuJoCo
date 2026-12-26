"""Collect and validate nominal training budgets before creating output files."""
import json
from pathlib import Path


def budget_for(environment):
    path = Path(__file__).resolve().parent / 'configs' / 'training_budgets.json'
    budget = json.loads(path.read_text(encoding='utf-8'))['environments'][environment]
    stages = [budget[key] for key in ('pure_rl', 'residual_rl', 'sdrl_nn')]
    if (any(type(n) is not int or n <= 0 for n in stages)
            or sum(stages) != budget['sdrl_total'] or budget['standalone_each'] != budget['sdrl_total']):
        raise ValueError(f'Invalid training budget for {environment}')
    return budget


def collect(parser, labels, supplied, *, defaults, expected_total=None):
    if supplied is None:
        supplied = defaults
    if len(supplied) != len(labels) or any(value <= 0 for value in supplied):
        parser.error('Expected one positive integer per stage: ' + ', '.join(labels))
    if expected_total is not None and sum(supplied) != expected_total:
        parser.error(f'Training budgets must sum to {expected_total:,} environment interactions; '
                     f'received {sum(supplied):,}.')
    return supplied
