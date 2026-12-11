"""Collect training inputs before creating output files."""


def collect(parser, labels, supplied):
    if supplied is None:
        try:
            supplied = [int(input(f'{label} (environment interactions): ')) for label in labels]
        except (EOFError, ValueError):
            parser.error('Enter a positive integer for each stage or pass the values at launch.')
    if len(supplied) != len(labels) or any(value <= 0 for value in supplied):
        parser.error('Expected one positive integer per stage: ' + ', '.join(labels))
    return supplied
