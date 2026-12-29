"""Persistent motion cells interpreted as a small, bounded subset of Python."""

import ast
import copy
import math
import operator

_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_RESERVED = {"robo", "range", "print"}
_VALUE_UNITS = 4096
# Keep enough persistent storage for one full 32-call cell of bounded returns.
_EPISODE_UNITS = 32 * _VALUE_UNITS


def _check_data(value):
    """Bound traversal even when repeated references form a large nested value."""
    remaining = _VALUE_UNITS

    def visit(item, depth):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 16:
            raise ValueError("Cell data too large or deep")
        if type(item) is list:
            for child in item:
                visit(child, depth + 1)
        elif type(item) is dict:
            for key, child in item.items():
                if type(key) is not str:
                    raise ValueError("Expected string keys")
                visit(key, depth + 1)
                visit(child, depth + 1)
        elif type(item) is str:
            remaining -= len(item)
            if remaining < 0:
                raise ValueError("Cell text too large")
            item.encode()
        elif item is None or type(item) is bool:
            return
        elif type(item) is int and item.bit_length() <= 256:
            return
        elif type(item) is float and math.isfinite(item):
            return
        else:
            raise ValueError("Expected bounded finite JSON data")

    visit(value, 0)
    return _VALUE_UNITS - remaining


def _target(node):
    if isinstance(node, ast.Tuple | ast.List):
        raise ValueError("Assign one name per statement. Use indexing for sequence elements.")
    if not isinstance(node, ast.Name) or node.id in _RESERVED:
        raise ValueError("Expected a local variable")
    return node.id


def _statement_call(node):
    """A call may stand alone or be the only operand of print."""
    expr = node.value
    if not isinstance(expr, ast.Call):
        raise ValueError("Expected a robo call")
    if isinstance(expr.func, ast.Name) and expr.func.id == "print":
        if expr.keywords or not expr.args:
            raise ValueError("Expected print(robo.method(...)) or print(value, ...)")
        if len(expr.args) == 1 and isinstance(expr.args[0], ast.Call):
            return expr.args[0], True
        return expr.args, True
    return expr, False


def _validate(tree, tools):
    """Charge both branches and every loop iteration before calling any tool."""
    calls = steps = 0

    def visit(node, weight=1, depth=0, allow_call=False):
        nonlocal calls, steps
        steps += weight
        if depth > 24 or steps > 4096:
            raise ValueError("Cell too deep or too many instructions")

        def child(expr, call=False):
            visit(expr, weight, depth + 1, call)

        if isinstance(node, ast.Expr):
            call, _ = _statement_call(node)
            if isinstance(call, list):
                for value in call:
                    child(value)
            else:
                child(call, True)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            _target(node.targets[0])
            child(node.value, True)
        elif isinstance(node, ast.If):
            child(node.test)
            for statement in node.body + node.orelse:
                child(statement)
        elif isinstance(node, ast.For):
            _target(node.target)
            it = node.iter
            if not (
                isinstance(it, ast.Call)
                and isinstance(it.func, ast.Name)
                and it.func.id == "range"
                and not it.keywords
                and len(it.args) == 1
                and not node.orelse
            ):
                raise ValueError("Expected range(count)")
            limit = it.args[0]
            child(limit)
            # A data-dependent bound is charged for the full three-deep shelf.
            bound = limit.value if isinstance(limit, ast.Constant) else 3
            if type(bound) is not int or not 0 <= bound <= 32:
                raise ValueError("Expected integer literal from 0 to 32")
            for statement in node.body:
                visit(statement, weight * bound, depth + 1)
        elif isinstance(node, ast.Call) and allow_call:
            calls += weight
            if not (
                calls <= 32
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "robo"
                and node.func.attr in tools
                and not node.args
            ):
                raise ValueError("Expected at most 32 registered robo calls with named arguments")
            keys = set()
            for kw in node.keywords:
                if kw.arg is None or kw.arg in keys:
                    raise ValueError("Invalid keyword")
                keys.add(kw.arg)
                child(kw.value)
        elif isinstance(node, ast.Constant):
            _check_data(node.value)
        elif isinstance(node, ast.Name):
            _target(node)
        elif isinstance(node, ast.List):
            for item in node.elts:
                child(item)
        elif isinstance(node, ast.Dict):
            keys = set()
            for key, value in zip(node.keys, node.values):
                if not isinstance(key, ast.Constant) or type(key.value) is not str or key.value in keys:
                    raise ValueError("Expected unique string keys")
                keys.add(key.value)
                child(key)
                child(value)
        elif isinstance(node, ast.Attribute):
            raise ValueError(
                f"Line {node.lineno}: input JSON fields are not Python variables. "
                'Use literal values from the observation or result["key"] on a saved tool result.'
            )
        elif isinstance(node, ast.Subscript):
            child(node.value)
            child(node.slice)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            child(node.operand)
        elif isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            child(node.left)
            child(node.right)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            if isinstance(node.ops[0], ast.Is | ast.IsNot) and not any(
                isinstance(item, ast.Constant) and item.value is None for item in (node.left, node.comparators[0])
            ):
                raise ValueError("Identity comparisons require None")
            child(node.left)
            child(node.comparators[0])
        elif isinstance(node, ast.BoolOp):
            for item in node.values:
                child(item)
        else:
            raise ValueError(f"Unsupported cell syntax: {type(node).__name__}")

    if not tree.body or sum(1 for _ in ast.walk(tree)) > 512:
        raise ValueError("Expected a nonempty cell of at most 512 AST nodes")
    for statement in tree.body:
        visit(statement)


class Cells:
    """One session per episode. A failed call stops the cell, preserving earlier assignments."""

    def __init__(self, tools: tuple[str, ...]):
        self.tools = tools
        self._locals = {}
        self._sizes = {}
        self._stored_units = 0
        self.stdout = ""

    def execute(self, source, dispatch, *, stop_on_finish=False):
        self.stdout = ""
        self.calls = []
        self._stop_on_finish = stop_on_finish
        self._printed_chars = 0
        if not isinstance(source, str) or len(source.encode()) > 4096:
            raise ValueError("Expected up to 4096 bytes of code")
        try:
            tree = ast.parse(source)
            if not tree.body and r"\n" in source:
                raise ValueError(r"Only comments received. Use JSON newlines (\n), not literal backslash-n (\\n).")
            _validate(tree, self.tools)
            self._run(tree.body, dispatch)
        except (SyntaxError, RecursionError, ArithmeticError, LookupError, TypeError) as exc:
            raise ValueError(f"Invalid cell: {exc}") from exc

    def _store(self, name, value):
        # Values are copied on assignment. No statement can mutate a saved value in place.
        size = _check_data({name: value})
        total = self._stored_units - self._sizes.get(name, 0) + size
        if total > _EPISODE_UNITS:
            raise ValueError("Episode variable storage full. Reassign unused names before storing more data.")
        self._locals[name] = value
        self._sizes[name] = size
        self._stored_units = total

    def _run(self, body, dispatch):
        for stmt in body:
            if isinstance(stmt, ast.If):
                if not self._run(stmt.body if self._value(stmt.test) else stmt.orelse, dispatch):
                    return False
            elif isinstance(stmt, ast.For):
                limit = stmt.iter.args[0]
                count = self._value(limit)
                if not isinstance(limit, ast.Constant) and (type(count) is not int or not 0 <= count <= 3):
                    raise ValueError("Dynamic range requires an integer from 0 to 3")
                for i in range(count):
                    self._store(stmt.target.id, i)
                    if not self._run(stmt.body, dispatch):
                        return False
            else:
                expr, printing = _statement_call(stmt) if isinstance(stmt, ast.Expr) else (stmt.value, False)
                if isinstance(expr, list):
                    line = " ".join(str(self._value(item)) for item in expr) + "\n"
                    # Direct ARI echoes are bounded by the call and return budgets, and deduplicated in prior.
                    self._printed_chars += len(line)
                    if self._printed_chars > 4096:
                        raise ValueError("Cell print output too large")
                    self.stdout += line
                    continue
                if isinstance(expr, ast.Call):
                    kwargs = {kw.arg: self._value(kw.value) for kw in expr.keywords}
                    _check_data(kwargs)
                    name = expr.func.attr
                    result = dispatch(name, copy.deepcopy(kwargs))
                    if result is not None and type(result) is not dict:
                        raise ValueError("Tool must return a dict or None")
                    _check_data(result)
                    # Only archive validated returns. The prefix survives an exception in a later tool.
                    self.calls.append(dict(call=len(self.calls) + 1, tool=name, arguments=kwargs, result=result))
                    if (self._stop_on_finish and name == "finish") or (result is None and name != "recall"):
                        return False
                    if printing:
                        self.stdout += f"{result}\n"
                else:
                    result = self._value(expr)
                if isinstance(stmt, ast.Assign):
                    self._store(stmt.targets[0].id, copy.deepcopy(result))
                # A failed call still returned a receipt. Do not leave an older success bound to this name.
                if isinstance(expr, ast.Call) and result is not None and result.get("status") == "execution_failed":
                    return False
        return True

    @classmethod
    def constant_value(cls, node, bindings, unknown):
        """Evaluate a validated Cell expression using only proven constants. Never dispatch tools."""
        cell = cls(())
        cell._locals = bindings
        try:
            return cell._value(node)
        except (ValueError, TypeError, ArithmeticError, LookupError):
            return unknown

    def _number(self, node):
        value = self._value(node)
        if type(value) not in (int, float):
            raise ValueError("Arithmetic requires numbers")
        return value

    def _value(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in self._locals:
                raise ValueError(
                    f"Undefined name {node.id!r}. Only names you assigned exist. Read observation values directly from JSON."
                )
            return self._locals[node.id]
        if isinstance(node, ast.Subscript):
            return self._value(node.value)[self._value(node.slice)]
        if isinstance(node, ast.UnaryOp):
            operand = self._number(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.Compare):
            return _COMPARE[type(node.ops[0])](self._value(node.left), self._value(node.comparators[0]))
        if isinstance(node, ast.BoolOp):
            for operand in node.values:
                value = self._value(operand)
                if bool(value) == isinstance(node.op, ast.Or):
                    break
            return value
        if isinstance(node, ast.List):
            value = [self._value(item) for item in node.elts]
        elif isinstance(node, ast.Dict):
            value = {key.value: self._value(item) for key, item in zip(node.keys, node.values)}
        elif isinstance(node, ast.BinOp):
            value = _ARITHMETIC[type(node.op)](self._number(node.left), self._number(node.right))
        else:
            raise ValueError("Invalid expression")
        _check_data(value)
        return value
