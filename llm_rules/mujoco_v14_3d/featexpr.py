"""Safe, deterministic evaluation of LLM-authored feature formulas (shared by local lab and server).

Grammar: numbers, feature names (raw / built-in derived), + - * / **, unary -, comparisons inside where(),
and functions abs sqrt minimum maximum hypot arctan2 clip sign where exp log1p tanh. Constant: pi.
Non-finite results are mapped to 0 (nan) / +-1e6 (inf) so comparisons are deterministic.
"""
from __future__ import annotations
import ast
import numpy as np

FUNCS = {'abs': np.abs, 'sqrt': lambda x: np.sqrt(np.maximum(x, 0)), 'minimum': np.minimum, 'maximum': np.maximum,
         'hypot': np.hypot, 'arctan2': np.arctan2, 'clip': np.clip, 'sign': np.sign, 'where': np.where,
         'exp': lambda x: np.exp(np.clip(x, -50, 50)), 'log1p': lambda x: np.log1p(np.maximum(x, -0.999999)),
         'tanh': np.tanh, 'sin': np.sin, 'cos': np.cos,
         'arcsin': lambda x: np.arcsin(np.clip(x, -1, 1)), 'arccos': lambda x: np.arccos(np.clip(x, -1, 1))}
_BIN = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
_CMP = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal}


def names_in(expr):
    tree = ast.parse(expr, mode='eval')
    return sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id not in FUNCS and n.id != 'pi'})


def check(expr, allowed_names):
    if not isinstance(expr, str) or not 1 <= len(expr) <= 400:
        raise ValueError('formula must be a string of 1..400 chars')
    tree = ast.parse(expr, mode='eval')
    for n in ast.walk(tree):
        if isinstance(n, (ast.Expression, ast.Load, ast.operator, ast.unaryop, ast.cmpop)):
            continue
        if isinstance(n, ast.BinOp):
            if type(n.op) not in _BIN:
                raise ValueError('operator not allowed')
        elif isinstance(n, ast.UnaryOp):
            if not isinstance(n.op, (ast.USub, ast.UAdd)):
                raise ValueError('unary operator not allowed')
        elif isinstance(n, ast.Compare):
            if len(n.ops) != 1 or type(n.ops[0]) not in _CMP:
                raise ValueError('only single < <= > >= comparisons')
        elif isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in FUNCS or n.keywords:
                raise ValueError('function not allowed')
        elif isinstance(n, ast.Name):
            if n.id not in FUNCS and n.id != 'pi' and n.id not in allowed_names:
                raise ValueError('unknown name in formula: ' + n.id)
        elif isinstance(n, ast.Constant):
            if not isinstance(n.value, (int, float)) or isinstance(n.value, bool):
                raise ValueError('only numeric constants')
        else:
            raise ValueError('syntax not allowed: ' + type(n).__name__)
    return expr


def check_program(steps, base_names):
    """steps = [[var, expr], ...]; each expr may use base names and earlier vars; value = last var."""
    if not isinstance(steps, list) or not 1 <= len(steps) <= 80:
        raise ValueError('program must be a list of 1..80 [variable, formula] steps')
    known = set(base_names); seen = []
    for st in steps:
        if not isinstance(st, list) or len(st) != 2 or not isinstance(st[0], str) or not st[0].isidentifier():
            raise ValueError('each step is [variable_name, formula]')
        if st[0] in FUNCS or st[0] == 'pi' or st[0] in base_names:
            raise ValueError('variable name clashes with a feature or function: ' + st[0])
        check(st[1], known | set(seen))
        seen.append(st[0])
    return steps


def evaluate_program(steps, getter):
    env = {}

    def g(n):
        return env[n] if n in env else getter(n)
    for var, expr in steps:
        env[var] = evaluate(expr, g)
    return env[steps[-1][0]]


import functools


@functools.lru_cache(maxsize=4096)
def _parsed(expr):
    return ast.parse(expr, mode='eval')


def evaluate(expr, getter):
    tree = _parsed(expr)

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return np.float64(n.value)
        if isinstance(n, ast.Name):
            return np.float64(np.pi) if n.id == 'pi' else getter(n.id)
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand); return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.Compare):
            return _CMP[type(n.ops[0])](ev(n.left), ev(n.comparators[0]))
        if isinstance(n, ast.Call):
            return FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError('bad node')
    with np.errstate(all='ignore'):
        v = np.asarray(ev(tree), dtype=np.float64)
    return np.nan_to_num(v, nan=0.0, posinf=1e6, neginf=-1e6)
