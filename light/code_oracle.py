"""Evaluate a small, side-effect-free expression subset for the batch_sizes coding task."""

import ast
import operator
import re


def expression(node, variables):
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10000:
        return node.value
    if isinstance(node, ast.Name):
        return variables[node.id]
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
    if isinstance(node, ast.BinOp) and type(node.op) in binary:
        left, right = expression(node.left, variables), expression(node.right, variables)
        if type(left) is not int or type(right) is not int:
            raise ValueError("Expected integer operands")
        result = binary[type(node.op)](left, right)
        if abs(result) < 1000000:
            return result
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        funcs = {"range": range, "min": min, "max": max}
        args = [expression(arg, variables) for arg in node.args]
        if not all(type(value) is int for value in args):
            raise ValueError("Expected integer function arguments")
        return funcs[node.func.id](*args)
    if isinstance(node, ast.ListComp) and len(node.generators) == 1:
        g = node.generators[0]
        seq = expression(g.iter, variables)
        if type(seq) is range and len(seq) <= 4096 and isinstance(g.target, ast.Name) and not g.ifs:
            return [expression(node.elt, {**variables, g.target.id: x}) for x in seq]
    raise ValueError("Expression outside the task's specified subset")


def passes(text):
    text = re.sub(r"^\x60\x60\x60python\s*|\s*\x60\x60\x60$", "", text.strip())
    try:
        tree = ast.parse(text)
        fn, = tree.body
        if not isinstance(fn, ast.FunctionDef) or fn.name != "batch_sizes" or fn.decorator_list:
            return False
        if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.defaults:
            return False
        ret, = fn.body
        arg, = fn.args.posonlyargs + fn.args.args
        if not isinstance(ret, ast.Return) or not isinstance(ret.value, ast.ListComp):
            return False
        for n in (0, 1, 63, 64, 65, 127, 128, 129, 193, 1001):
            want = [min(64, n - i) for i in range(0, n, 64)]
            if expression(ret.value, {arg.arg: n}) != want:
                return False
        return True
    except (AttributeError, ValueError, TypeError, KeyError, SyntaxError, ArithmeticError):
        return False
