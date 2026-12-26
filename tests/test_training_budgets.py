"""Check the paper plans without launching simulator or optimizer processes."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import run_paper
import train


class BudgetTests(unittest.TestCase):
    def test_paper_plan(self):
        output = io.StringIO()
        args = ['run_paper.py', '--dry-run', '--out', 'preview']
        with patch.object(sys, 'argv', args), contextlib.redirect_stdout(output):
            run_paper.main()
        lines = output.getvalue().splitlines()
        for line, method, limit in zip(lines, run_paper.METHODS, (4000000, 4000000, 3000000)):
            self.assertIn(f'--method {method} --limit {limit} ', line)
        self.assertEqual(len(lines), 6)

    def test_single_stages(self):
        for method, target in [('pure', 4000000), ('residual', 4000000), ('sdrl', 3000000)]:
            args = ['train.py', '--method', method, '--out', 'preview']
            if method == 'sdrl':
                args += ['--pure', 'p.zip', '--residual', 'r.zip']
            self.check_limit(args, target)
            if method != 'sdrl':
                self.check_limit(args + ['--standalone'], 11000000)

    def check_limit(self, args, target):
        with patch.object(sys, 'argv', args), patch('train.subprocess.call', return_value=0) as run:
            with self.assertRaises(SystemExit) as result:
                train.main()
            self.assertEqual(result.exception.code, 0)
            command = run.call_args.args[0]
            self.assertEqual(command[command.index('--limit') + 1], str(target))

    def test_invalid_allocations(self):
        for main, args in [
            (run_paper.main, ['--dry-run', '--limits', '1', '2', '3']),
            (train.main, ['--method', 'sdrl', '--standalone']),
            (train.main, ['--method', 'pure', '--standalone', '--limit', '4000000']),
        ]:
            with patch.object(sys, 'argv', ['run', '--out', 'preview', *args]), patch('sys.stderr'):
                with self.assertRaises(SystemExit) as result:
                    main()
                self.assertEqual(result.exception.code, 2)
