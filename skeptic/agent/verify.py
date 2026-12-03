"""Evidence verifier: every number in a final answer must appear in a tool result (or in
the question). An LLM that 'remembers' a plausible value instead of measuring it is
caught here, before the answer is accepted.

Matching rule: a stated number may be a ROUNDED tool value but not a changed one, i.e.
it must lie within half a unit of its own last written digit of some tool value
('12.3' matches 12.348; '5,110' does not match 5,113). Derived numbers (differences,
ratios) must come from the calculate tool so they too appear in a tool result."""
import re

# A number not glued to a word (so c12, H2 and T00031 are skipped); group 1 = its decimal digits.
NUMBER = re.compile(r"(?<![A-Za-z0-9_])-?\d[\d,]*(?:\.(\d+))?")
# Dates and clock times are removed first: they are not measurements.
DATE_OR_TIME = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?|\d{1,2}:\d{2}|\d{1,2}/\d{1,2}/\d{2,4}")


def numbers(text, with_decimals=False):
    """Numbers in free text, ignoring dates, clock times and ids like c12 / H2 / T00031."""
    text = DATE_OR_TIME.sub(" ", str(text))
    found = []
    for match in NUMBER.finditer(text):
        try:
            value = float(match.group(0).replace(",", ""))
        except ValueError:
            continue
        found.append((value, len(match.group(1) or "")) if with_decimals else value)
    return found


def matches_rounded(value, decimals, tool_values):
    """True if `value`, written with `decimals` decimal places, is a rounding of some tool value
    (within half a unit of its last digit; the tiny extra margin absorbs float error)."""
    tolerance = 0.5 * 10 ** (-decimals) * 1.0001 + 1e-9
    return any(abs(value - t) <= tolerance for t in tool_values)


def unverified_numbers(answer, tool_texts, question=""):
    """Numbers in the answer (explanation, value, wrong_value) not found in any tool output.
    Small integers (0-10) are allowed: they are counts ('two sources'), not measurements."""
    tool_values = set()                             # every number any tool printed in this run, plus the question's
    for text in list(tool_texts) + [question]:
        tool_values.update(numbers(text))
    claimed = numbers(answer.get("explanation", ""), with_decimals=True)     # (value, decimals) pairs
    for field in ("value", "wrong_value"):
        v = answer.get(field)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            # write the number as the model gave it (0.35 -> "0.35", 380.0 -> "380") to count its decimals
            claimed += numbers(repr(float(v)).rstrip("0").rstrip(".") if float(v) != int(v) else str(int(v)), with_decimals=True)
    return sorted({x for x, decimals in claimed
                   if not (x.is_integer() and 0 <= x <= 10) and not matches_rounded(x, decimals, tool_values)})
