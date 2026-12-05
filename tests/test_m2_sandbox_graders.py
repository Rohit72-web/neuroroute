from __future__ import annotations

from app.sandbox import check_ast_safety, run_in_sandbox
from eval.graders import grade_code_tests, grade_doc_answer, grade_exact, grade_numeric, grade_regex


def test_sandbox_blocks() -> None:
    assert check_ast_safety("import os\nos.listdir('.')") is not None
    assert check_ast_safety("import socket\nsocket.socket()") is not None

    res_os = run_in_sandbox("import os\nprint(os.getcwd())")
    assert not res_os.ok

    res_loop = run_in_sandbox("while True:\n    pass", timeout_s=1.0)
    assert not res_loop.ok
    assert "Timeout" in (res_loop.error or "")


def test_sandbox_pass() -> None:
    code = "def add(a, b):\n    return a + b\nassert add(2, 3) == 5\nprint('OK')"
    res = run_in_sandbox(code)
    assert res.ok
    assert "OK" in res.stdout


def test_grader_numeric() -> None:
    assert grade_numeric("The answer is 42.0", 42).correct
    assert not grade_numeric("about 41", 42).correct
    assert grade_numeric("Total: 9,528.13 rupees", 9528.13).correct


def test_grader_exact_and_regex() -> None:
    assert grade_exact("The capital is Paris.", "paris").correct
    assert grade_regex("Signed in 1648.", "1648").correct


def test_grader_code_tests() -> None:
    ans = "```python\ndef is_palindrome(s):\n    return s.lower() == s.lower()[::-1]\n```"
    tests = "assert is_palindrome('Racecar')\nassert not is_palindrome('hello')"
    assert grade_code_tests(ans, tests).correct


def test_grader_doc_answer() -> None:
    cits = [{"doc": "report.txt", "page": "2", "chunk_id": "p2-c1", "text_snippet": "Revenue was 42M."}]
    assert grade_doc_answer("Total revenue was 42M [p2-c1].", "42M || 2", cits).correct
    assert not grade_doc_answer("Total revenue was 42M [p2-c1].", "42M || 5", cits).correct
    assert grade_doc_answer("Not found in the provided document.", "NOT_FOUND", []).correct
