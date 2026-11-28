"""Verifiable math (GSM8K / MATH-500) reward server using ``nlop.RewardServer``."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if (
    importlib.util.find_spec("nlop") is None
    and _SRC_ROOT.is_dir()
    and str(_SRC_ROOT) not in sys.path
):
    sys.path.insert(0, str(_SRC_ROOT))

from nlop import (  # noqa: E402
    ControlProbe,
    RewardCandidate,
    RewardCandidateResult,
    RewardMeasurementFault,
    RewardServer,
)
from nlop.inkling import (  # noqa: E402
    INKLING_MODEL_MARKER,
    INKLING_TEXT_MARKER,
    INKLING_THINKING_MARKER,
    parse_inkling_thinking_trace,
)
from nlop.model_families import parse_xml_think_trace  # noqa: E402

DEFAULT_TASKS_PATH = Path(__file__).resolve().with_name("sample_tasks.jsonl")

_ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "exp": math.exp,
}
_KNOWN_CONSTANTS = {"pi": math.pi, "e": math.e}
_MAX_AST_NODES = 200
_MAX_EXPONENT = 100
_MAX_POW_EST_BITS = 4096
_MAX_FRACTION_BITS = 8192
_MAX_EQUIV_DEPTH = 32
_UNIVARIATE_PROBES = (2, 3, 5, 7, 11, 17, 29)

_UNWRAP_CMD_RE = re.compile(r"\\(?:text|mathrm|mathbf|textbf|operatorname|mbox)\s*\{")
_BOXED_CMD_RE = re.compile(r"(?<![A-Za-z])\\(?:boxed|fbox)\s*\{")
_GSM8K_TAIL_RE = re.compile(r"####\s*([^\n]+)")
_ANSWER_PHRASE_RE = re.compile(
    r"(?:final\s+answer(?:\s+is)?|answer(?:\s+is)?)\s*[:\-]?\s*([^\n]+)",
    re.IGNORECASE,
)


def _extract_final_text(
    completion: str,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[str, bool]:
    """Strip thinking traces fail-closed when truncated inside thinking."""
    if any(
        marker in completion
        for marker in (INKLING_THINKING_MARKER, INKLING_TEXT_MARKER, INKLING_MODEL_MARKER)
    ):
        parsed = parse_inkling_thinking_trace(completion)
        if parsed.truncated_in_thinking:
            return "", True
        return parsed.final_text, False
    meta = metadata or {}
    prefilled_open = bool(meta.get("prefilled_open", False))
    thinking_enabled = bool(meta.get("thinking_enabled") or meta.get("enable_thinking"))
    starts_with_think = completion.lstrip().startswith("<think>")
    if (
        starts_with_think
        or prefilled_open
        or (thinking_enabled and ("<think>" in completion or "</think>" in completion))
    ):
        parsed = parse_xml_think_trace(completion, prefilled_open=prefilled_open)
        if parsed.truncated_in_thinking:
            return "", True
        return parsed.final_text, False
    return completion, False


def _is_escaped(text: str, idx: int) -> bool:
    backslashes = 0
    pos = idx - 1
    while pos >= 0 and text[pos] == "\\":
        backslashes += 1
        pos -= 1
    return (backslashes % 2) == 1


def _read_braced(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    if open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    pos = open_brace_idx
    while pos < len(text):
        ch = text[pos]
        if ch == "{" and not _is_escaped(text, pos):
            depth += 1
        elif ch == "}" and not _is_escaped(text, pos):
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : pos], pos + 1
        pos += 1
    return None


def _read_tex_arg(text: str, start: int) -> tuple[str, int] | None:
    pos = start
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos >= len(text):
        return None
    if text[pos] == "{":
        return _read_braced(text, pos)
    if text[pos] == "\\":
        match = re.match(r"\\[A-Za-z]+", text[pos:])
        if match:
            end = pos + len(match.group(0))
            if end < len(text) and text[end] == "{":
                braced = _read_braced(text, end)
                if braced is not None:
                    inner, after = braced
                    return f"{match.group(0)}{{{inner}}}", after
            return match.group(0), end
    return text[pos], pos + 1


def _strip_outer_delimiters(text: str) -> str:
    s = text.strip()
    changed = True
    while changed:
        changed = False
        for left, right in (("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)")):
            if len(s) >= len(left) + len(right) and s.startswith(left) and s.endswith(right):
                s = s[len(left) : len(s) - len(right)].strip()
                changed = True
    return s


def extract_math_answer(
    completion: str,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> str | None:
    """Extract the final answer from ``\\boxed{}``, GSM8K ``####``, or short text."""
    final_text, truncated = _extract_final_text(completion, metadata=metadata)
    if truncated or not final_text.strip():
        return None

    # 1. Last balanced \boxed{...} or \fbox{...}
    matches = list(_BOXED_CMD_RE.finditer(final_text))
    for match in reversed(matches):
        braced = _read_braced(final_text, match.end() - 1)
        if braced is not None:
            inner = braced[0].strip()
            if inner:
                return _strip_outer_delimiters(inner)

    # 2. GSM8K #### <answer>
    gsm_matches = _GSM8K_TAIL_RE.findall(final_text)
    if gsm_matches:
        ans = _strip_outer_delimiters(gsm_matches[-1].strip().rstrip("."))
        if ans and not _BOXED_CMD_RE.search(ans):
            return ans
        return None

    # 3. Explicit answer phrase or short single-line answer
    phrase_matches = _ANSWER_PHRASE_RE.findall(final_text)
    if phrase_matches:
        ans = _strip_outer_delimiters(phrase_matches[-1].strip().rstrip("."))
        if ans and not _BOXED_CMD_RE.search(ans):
            return ans
        return None

    stripped = _strip_outer_delimiters(final_text.strip())
    if "\n" not in stripped and len(stripped) <= 120 and not _BOXED_CMD_RE.search(stripped):
        ans = stripped.rstrip(".").strip()
        return ans or None
    return None


def _unwrap_text_commands(text: str) -> str:
    s = text
    for _ in range(16):
        match = _UNWRAP_CMD_RE.search(s)
        if not match:
            break
        braced = _read_braced(s, match.end() - 1)
        if braced is None:
            break
        inner, end_pos = braced
        inner = _strip_outer_delimiters(inner)
        s = s[: match.start()] + inner + s[end_pos:]
    return s


def _replace_fracs(text: str) -> str:
    s = text
    frac_re = re.compile(r"\\frac(?![A-Za-z])")
    for _ in range(32):
        match = frac_re.search(s)
        if not match:
            break
        arg1 = _read_tex_arg(s, match.end())
        if arg1 is None:
            break
        num, pos1 = arg1
        arg2 = _read_tex_arg(s, pos1)
        if arg2 is None:
            break
        den, pos2 = arg2
        s = s[: match.start()] + f"(({num})/({den}))" + s[pos2:]
    return s


def _replace_sqrts(text: str) -> str:
    s = text
    sqrt_re = re.compile(r"\\sqrt(?![A-Za-z])")
    for _ in range(32):
        match = sqrt_re.search(s)
        if not match:
            break
        pos = match.end()
        while pos < len(s) and s[pos].isspace():
            pos += 1
        root_deg: str | None = None
        if pos < len(s) and s[pos] == "[":
            close_idx = s.find("]", pos + 1)
            if close_idx != -1:
                root_deg = s[pos + 1 : close_idx].strip()
                pos = close_idx + 1
        arg = _read_tex_arg(s, pos)
        if arg is None:
            break
        radicand, end_pos = arg
        replacement = (
            f"(({radicand})**(1/({root_deg})))" if root_deg is not None else f"sqrt({radicand})"
        )
        s = s[: match.start()] + replacement + s[end_pos:]
    return s


def _replace_powers(text: str) -> str:
    s = text
    for _ in range(32):
        idx = s.find("^{")
        if idx == -1:
            break
        braced = _read_braced(s, idx + 1)
        if braced is None:
            break
        exp_inner, end_pos = braced
        s = s[:idx] + f"**({exp_inner})" + s[end_pos:]
    s = re.sub(r"\^\s*\(", "**(", s)
    s = re.sub(r"\^\s*([A-Za-z0-9])", r"**\1", s)
    return s


def normalize_latex(expr: str) -> str:
    """Normalize LaTeX math strings into canonical expression syntax."""
    s = _strip_outer_delimiters(expr)
    for token in (r"\displaystyle", r"\textstyle", r"\left", r"\right", r"\quad", r"\qquad"):
        s = s.replace(token, " ")
    for token in (r"\,", r"\;", r"\:", r"\!", "~"):
        s = s.replace(token, "")
    s = _unwrap_text_commands(s)
    s = _strip_outer_delimiters(s)
    s = re.sub(r"\\ln(?![A-Za-z])", "log", s)
    s = re.sub(r"\\(sin|cos|tan|log|exp)(?![A-Za-z])", r"\1", s)
    s = re.sub(r"\bln\s*\(", "log(", s)
    for alias in (r"\dfrac", r"\tfrac", r"\cfrac"):
        s = s.replace(alias, r"\frac")
    s = _replace_fracs(s)
    s = _replace_sqrts(s)
    s = _replace_powers(s)
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
    s = s.replace(r"\pi", "pi").replace(r"\infty", "inf").replace(r"\%", "%")
    s = s.replace("{", "(").replace("}", ")")
    # Strip escaped LaTeX currency \$ before numeric tokens (e.g. "\$1,234" -> "1,234").
    s = re.sub(r"((?:^|[^\\])(?:\\\\)*)\\\$(?=\s*[-+]?(?:\d|\.\d))", r"\1", s)
    # Strip paired inline $...$ currency/math wrappers around numbers (e.g. "$1,234$" -> "1,234").
    s = re.sub(r"\$(\s*[-+]?[\d,]+(?:\.\d+)?\s*)\$", r"\1", s)
    # Strip thousands commas strictly inside numbers (e.g. 1,234 -> 1234) while keeping (1, 2).
    while True:
        updated = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
        if updated == s:
            break
        s = updated
    # Strip paired inline $...$ again after comma stripping and currency prefix immediately before digits.
    s = re.sub(r"\$(\s*[-+]?\d+(?:\.\d+)?\s*)\$", r"\1", s)
    s = re.sub(r"\$(?=\s*[-+]?(?:\d|\.\d))", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _split_top_level_commas(text: str) -> list[str] | None:
    s = text.strip()
    if len(s) >= 2 and ((s[0] == "(" and s[-1] == ")") or (s[0] == "[" and s[-1] == "]")):
        s = s[1:-1].strip()
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(s):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
            if depth < 0:
                return None
        elif ch == "," and depth == 0:
            parts.append(s[start:idx].strip())
            start = idx + 1
    if depth != 0 or not parts:
        return None
    parts.append(s[start:].strip())
    return parts


def _insert_implicit_multiplication(expr: str) -> str:
    s = expr
    s = re.sub(r"(\d)\s*(?=(?!e[+-]?\d)[A-Za-z_(])", r"\1*", s)
    s = re.sub(r"(\))\s*(?=[\dA-Za-z_(])", r"\1*", s)

    def _mul_before_paren(match: re.Match[str]) -> str:
        ident = match.group(1)
        if ident in _ALLOWED_FUNCS:
            return f"{ident}("
        return f"{ident}*("

    s = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", _mul_before_paren, s)
    return s


def _validate_and_inspect_ast(expr: str) -> tuple[ast.Expression, set[str], bool] | None:
    try:
        tree = ast.parse(_insert_implicit_multiplication(expr), mode="eval")
    except (SyntaxError, ValueError, OverflowError, TypeError, RecursionError):
        return None

    nodes = list(ast.walk(tree))
    if len(nodes) > _MAX_AST_NODES:
        return None

    variables: set[str] = set()
    needs_float = False
    for node in nodes:
        if isinstance(
            node,
            (
                ast.Expression,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.UAdd,
                ast.USub,
                ast.Load,
            ),
        ):
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                return None
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return None
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                return None
            if isinstance(node.value, int):
                if node.value.bit_length() > _MAX_FRACTION_BITS:
                    return None
            elif not math.isfinite(node.value):
                return None
        elif isinstance(node, ast.Name):
            if node.id in _KNOWN_CONSTANTS:
                needs_float = True
            elif node.id in _ALLOWED_FUNCS:
                continue
            elif len(node.id) == 1 and node.id.isalpha():
                variables.add(node.id)
            else:
                return None
        elif isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in _ALLOWED_FUNCS
                or node.keywords
                or len(node.args) != 1
            ):
                return None
            if node.func.id != "abs":
                needs_float = True
        else:
            return None
    return tree, variables, needs_float


def _check_fraction_size(val: Fraction) -> Fraction:
    if (
        abs(val.numerator).bit_length() > _MAX_FRACTION_BITS
        or val.denominator.bit_length() > _MAX_FRACTION_BITS
    ):
        raise OverflowError("rational magnitude exceeds safety bound")
    return val


def _eval_fraction_ast(node: ast.AST, env: Mapping[str, Fraction]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_fraction_ast(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return _check_fraction_size(Fraction(node.value))
        try:
            return _check_fraction_size(Fraction(Decimal(str(node.value))))
        except (InvalidOperation, ValueError) as exc:
            raise ValueError("Invalid numeric constant") from exc
    if isinstance(node, ast.Name):
        if node.id in env:
            return _check_fraction_size(env[node.id])
        raise ValueError(f"Unknown variable {node.id}")
    if isinstance(node, ast.UnaryOp):
        val = _eval_fraction_ast(node.operand, env)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left = _eval_fraction_ast(node.left, env)
        right = _eval_fraction_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return _check_fraction_size(left + right)
        if isinstance(node.op, ast.Sub):
            return _check_fraction_size(left - right)
        if isinstance(node.op, ast.Mult):
            return _check_fraction_size(left * right)
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            return _check_fraction_size(left / right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise OverflowError("exponent exceeds safety bound")
            if right.denominator != 1:
                raise ValueError("fractional power uses float pass")
            exp_int = right.numerator
            if left == 0 and exp_int < 0:
                raise ZeroDivisionError("division by zero")
            if exp_int != 0 and left not in (0, 1, -1):
                base_bits = max(1, abs(left.numerator).bit_length(), left.denominator.bit_length())
                if base_bits * abs(exp_int) > _MAX_POW_EST_BITS:
                    raise OverflowError("power result exceeds rational bit-length limit")
            return _check_fraction_size(left**exp_int)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "abs":
        return _check_fraction_size(abs(_eval_fraction_ast(node.args[0], env)))
    raise ValueError("Unsupported AST node in Fraction pass")


def _eval_float_ast(node: ast.AST, env: Mapping[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_float_ast(node.body, env)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in _KNOWN_CONSTANTS:
            return _KNOWN_CONSTANTS[node.id]
        if node.id in env:
            return env[node.id]
        raise ValueError(f"Unknown variable {node.id}")
    if isinstance(node, ast.UnaryOp):
        val = _eval_float_ast(node.operand, env)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left = _eval_float_ast(node.left, env)
        right = _eval_float_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            res = left + right
        elif isinstance(node.op, ast.Sub):
            res = left - right
        elif isinstance(node.op, ast.Mult):
            res = left * right
        elif isinstance(node.op, ast.Div):
            res = left / right
        elif isinstance(node.op, ast.Pow):
            if not math.isfinite(left) or not math.isfinite(right) or abs(right) > _MAX_EXPONENT:
                raise OverflowError("exponent exceeds safety bound")
            if left == 0.0 and right < 0:
                raise ZeroDivisionError("division by zero")
            res = left**right
        else:
            raise ValueError("Unsupported operator")
        if isinstance(res, complex) or not math.isfinite(res):
            raise ValueError("Non-finite result")
        return float(res)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _ALLOWED_FUNCS[node.func.id]
        arg = _eval_float_ast(node.args[0], env)
        res = float(fn(arg))
        if not math.isfinite(res):
            raise ValueError("Non-finite call result")
        return res
    raise ValueError("Unsupported AST node in float pass")


def _split_single_lhs_var(expr: str) -> tuple[str, str] | None:
    if expr.count("=") == 1:
        lhs, rhs = expr.split("=", 1)
        lhs_clean = lhs.strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lhs_clean):
            return lhs_clean, rhs.strip()
    return None


def _strip_single_lhs_var(expr: str) -> str:
    split = _split_single_lhs_var(expr)
    return split[1] if split is not None else expr


def answers_equivalent(
    pred: str,
    truth: str,
    *,
    _depth: int = 0,
) -> tuple[bool, dict[str, Any]]:
    """Safely check mathematical equivalence between ``pred`` and ``truth``."""
    if _depth > _MAX_EQUIV_DEPTH:
        return False, {"method": "eval_error", "matched": False}
    norm_pred = normalize_latex(pred)
    norm_truth = normalize_latex(truth)
    if not norm_pred or not norm_truth:
        return False, {"method": "empty", "matched": False}

    # Handle equations like "x = 5" vs "5", and "x = 2 + 3" vs "x = 5" (same LHS var).
    if ("=" in norm_pred) != ("=" in norm_truth):
        norm_pred = _strip_single_lhs_var(norm_pred)
        norm_truth = _strip_single_lhs_var(norm_truth)
    elif "=" in norm_pred and "=" in norm_truth:
        split_p = _split_single_lhs_var(norm_pred)
        split_t = _split_single_lhs_var(norm_truth)
        if split_p is not None and split_t is not None and split_p[0] == split_t[0]:
            norm_pred = split_p[1]
            norm_truth = split_t[1]

    # Handle tuple/list answers like "(1, 0.5)" vs "(1, 1/2)".
    pred_tuple = _split_top_level_commas(norm_pred)
    truth_tuple = _split_top_level_commas(norm_truth)
    if pred_tuple is not None or truth_tuple is not None:
        if pred_tuple is None or truth_tuple is None or len(pred_tuple) != len(truth_tuple):
            return False, {"method": "tuple", "matched": False}
        ok = all(
            answers_equivalent(p_i, t_i, _depth=_depth + 1)[0]
            for p_i, t_i in zip(pred_tuple, truth_tuple)
        )
        return ok, {"method": "tuple", "matched": ok}

    # Handle percentages: "50%" == "0.5" == "50%".
    pred_pct = norm_pred.endswith("%")
    truth_pct = norm_truth.endswith("%")
    if pred_pct and truth_pct:
        norm_pred = norm_pred[:-1].strip()
        norm_truth = norm_truth[:-1].strip()
    elif pred_pct:
        norm_pred = f"(({norm_pred[:-1].strip()})/100)"
    elif truth_pct:
        norm_truth = f"(({norm_truth[:-1].strip()})/100)"

    if norm_pred == norm_truth:
        return True, {"method": "exact_str", "matched": True}
    if re.fullmatch(r"[A-Za-z]+", norm_pred) and norm_pred.lower() == norm_truth.lower():
        return True, {"method": "casefold_token", "matched": True}

    parsed_pred = _validate_and_inspect_ast(norm_pred)
    parsed_truth = _validate_and_inspect_ast(norm_truth)
    if parsed_pred is None or parsed_truth is None:
        return False, {"method": "unparsed", "matched": False}

    tree_p, vars_p, float_p = parsed_pred
    tree_t, vars_t, float_t = parsed_truth
    if vars_p != vars_t or len(vars_p) > 1:
        return False, {"method": "variable_mismatch", "matched": False}

    use_float = float_p or float_t
    if not vars_p:
        if not use_float:
            try:
                ok = _eval_fraction_ast(tree_p, {}) == _eval_fraction_ast(tree_t, {})
                return ok, {"method": "exact_fraction", "matched": ok}
            except (ValueError, ZeroDivisionError, OverflowError):
                pass
        try:
            vp = _eval_float_ast(tree_p, {})
            vt = _eval_float_ast(tree_t, {})
            ok = math.isclose(vp, vt, rel_tol=1e-6, abs_tol=1e-9)
            return ok, {"method": "float_isclose", "matched": ok}
        except (ValueError, ZeroDivisionError, OverflowError):
            return False, {"method": "eval_error", "matched": False}

    var_name = next(iter(vars_p))
    valid_probes = 0
    for probe_val in _UNIVARIATE_PROBES:
        if not use_float:
            try:
                fp = _eval_fraction_ast(tree_p, {var_name: Fraction(probe_val)})
                ft = _eval_fraction_ast(tree_t, {var_name: Fraction(probe_val)})
                if fp != ft:
                    return False, {"method": "univariate_fraction", "matched": False}
                valid_probes += 1
                continue
            except (ValueError, ZeroDivisionError, OverflowError):
                pass
        vp: float | None = None
        vt: float | None = None
        err_p = False
        err_t = False
        try:
            vp = _eval_float_ast(tree_p, {var_name: float(probe_val)})
        except (ValueError, ZeroDivisionError, OverflowError):
            err_p = True
        try:
            vt = _eval_float_ast(tree_t, {var_name: float(probe_val)})
        except (ValueError, ZeroDivisionError, OverflowError):
            err_t = True
        if err_p and err_t:
            continue
        if err_p != err_t:
            return False, {"method": "univariate_error", "matched": False}
        assert vp is not None and vt is not None
        if not math.isclose(vp, vt, rel_tol=1e-6, abs_tol=1e-9):
            return False, {"method": "univariate_float", "matched": False}
        valid_probes += 1
    if valid_probes == 0:
        return False, {"method": "univariate_error", "matched": False}
    return True, {"method": "univariate_probe", "matched": True}


def load_tasks(path: Path | str = DEFAULT_TASKS_PATH) -> dict[str, dict[str, Any]]:
    """Load JSONL math tasks keyed by ``task_id``."""
    tasks_path = Path(path)
    tasks: dict[str, dict[str, Any]] = {}
    for line_no, raw_line in enumerate(tasks_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        task_id = row.get("task_id") or row.get("id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"{tasks_path}:{line_no} missing task_id")
        tasks[task_id] = row
    return tasks


MATH_CONTROL_PROBES: tuple[ControlProbe, ...] = (
    ControlProbe(
        name="positive_boxed_fraction",
        completion=r"Simplifying gives $\boxed{\dfrac{6}{8}}$.",
        metadata={"ground_truth": r"\frac{3}{4}"},
        expect_passed=True,
        exact_reward=1.0,
        expected_status="ok",
    ),
    ControlProbe(
        name="positive_gsm8k",
        completion="Total = 12 * 3 = 36.\n#### 36",
        metadata={"ground_truth": "36"},
        expect_passed=True,
        exact_reward=1.0,
        expected_status="ok",
    ),
    ControlProbe(
        name="negative_wrong_answer",
        completion=r"Therefore \boxed{42}.",
        metadata={"ground_truth": "36"},
        expect_passed=False,
        exact_reward=0.0,
        expected_status="wrong_answer",
    ),
    ControlProbe(
        name="negative_truncated_thinking",
        completion="<think>Wait let me compute 12*3",
        metadata={"ground_truth": "36"},
        expect_passed=False,
        exact_reward=0.0,
        expected_status="no_answer",
    ),
)


class MathScorer:
    """Domain scorer verifying GSM8K/MATH-500 style answers with strict fault isolation."""

    controls = MATH_CONTROL_PROBES

    def __init__(self, tasks: Mapping[str, Mapping[str, Any]] | None = None) -> None:
        self.tasks: dict[str, dict[str, Any]] = {
            key: dict(val) for key, val in (tasks or {}).items()
        }

    def _resolve_ground_truth(self, candidate: RewardCandidate) -> str:
        meta = candidate.metadata or {}
        truth = meta.get("ground_truth")
        if truth is None and candidate.task_id and candidate.task_id in self.tasks:
            truth = self.tasks[candidate.task_id].get("ground_truth")
        if not isinstance(truth, str) or not truth.strip():
            raise RewardMeasurementFault(
                "reference",
                f"Missing or invalid ground_truth for task {candidate.task_id!r}",
                details={"task_id": candidate.task_id, "reason": "missing_or_invalid_ground_truth"},
            )
        return truth.strip()

    def __call__(self, candidate: RewardCandidate) -> RewardCandidateResult:
        truth = self._resolve_ground_truth(candidate)
        extracted = extract_math_answer(candidate.completion, metadata=candidate.metadata)
        if extracted is None:
            return RewardCandidateResult(
                candidate_id=candidate.candidate_id,
                reward=0.0,
                passed=False,
                status="no_answer",
                attribution="model",
                metrics={"extracted": 0.0, "matched": 0.0},
            )
        matched, _info = answers_equivalent(extracted, truth)
        return RewardCandidateResult(
            candidate_id=candidate.candidate_id,
            reward=1.0 if matched else 0.0,
            passed=matched,
            status="ok" if matched else "wrong_answer",
            attribution="model",
            metrics={"extracted": 1.0, "matched": 1.0 if matched else 0.0},
        )


def build_math_server(
    *,
    tasks_jsonl: Path | str | None = DEFAULT_TASKS_PATH,
    host: str = "127.0.0.1",
    port: int = 8788,
    auth_token: str | None = None,
    allow_non_loopback: bool = False,
    controls: Sequence[ControlProbe] | None = None,
) -> RewardServer:
    """Wrap :class:`MathScorer` in ``nlop.RewardServer`` with positive/negative controls."""
    tasks = load_tasks(tasks_jsonl) if tasks_jsonl is not None else {}
    scorer = MathScorer(tasks=tasks)
    return RewardServer(
        scorer,
        controls=MATH_CONTROL_PROBES if controls is None else controls,
        host=host,
        port=port,
        auth_token=auth_token,
        allow_non_loopback=allow_non_loopback,
        evaluator_name="nlop-example-math",
        evaluator_version="0.1.0",
    )


def _run_self_test(tasks_jsonl: Path | str) -> int:
    tasks = load_tasks(tasks_jsonl)
    with build_math_server(tasks_jsonl=tasks_jsonl, port=0) as server:
        candidates = [
            {
                "candidate_id": f"task-{task_id}",
                "task_id": task_id,
                "completion": row["sample_solution"],
            }
            for task_id, row in tasks.items()
        ]
        response = server.score({"request_id": "math-self-test", "candidates": candidates})
        assert response["controls_passed"] is True
        assert all(item["passed"] and item["reward"] == 1.0 for item in response["results"])
        print(
            json.dumps(
                {
                    "status": "ok",
                    "tasks_verified": len(response["results"]),
                    "controls_passed": response["controls_passed"],
                    "evaluator_identity": response["provenance"]["evaluator_identity"],
                },
                sort_keys=True,
            )
        )
    return 0


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run verifiable math RewardServer example.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--tasks-jsonl", default=str(DEFAULT_TASKS_PATH))
    parser.add_argument("--auth-token", default=None)
    parser.add_argument("--allow-non-loopback", action="store_true")
    parser.add_argument("--spool-dir", default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        raise SystemExit(_run_self_test(args.tasks_jsonl))

    with build_math_server(
        tasks_jsonl=args.tasks_jsonl,
        host=args.host,
        port=args.port,
        auth_token=args.auth_token,
        allow_non_loopback=args.allow_non_loopback,
    ) as server:
        if args.spool_dir:
            server.serve_spool(args.spool_dir)
        else:
            print(
                json.dumps(
                    {
                        "status": "listening",
                        "url": server.url,
                        "evaluator_identity": server.evaluator_identity,
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
            server.serve(background=False)


if __name__ == "__main__":
    main()
