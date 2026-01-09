"""Python基础练习参考答案"""
from __future__ import annotations

from pathlib import Path
from typing import List, Dict


def ex1_sum_of_squares(n: int) -> int:
    total = 0
    for i in range(1, n + 1):
        total += i * i
    return total


def ex2_word_count(text: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for w in text.lower().split():
        counts[w] = counts.get(w, 0) + 1
    return counts


def ex3_read_write_demo() -> None:
    p = Path("data")
    p.mkdir(parents=True, exist_ok=True)
    f = p / "hello.txt"
    lines = ["Hello", "AI", "From zero to one"]
    f.write_text("\n".join(lines), encoding="utf-8")
    print("wrote:", f.resolve())

    content = f.read_text(encoding="utf-8")
    print("read:\n" + content)


def ex4_fizzbuzz(n: int = 30) -> List[str]:
    out: List[str] = []
    for i in range(1, n + 1):
        if i % 15 == 0:
            out.append("FizzBuzz")
        elif i % 3 == 0:
            out.append("Fizz")
        elif i % 5 == 0:
            out.append("Buzz")
        else:
            out.append(str(i))
    return out


def _run():
    print("ex1:", ex1_sum_of_squares(5), "(expect 55)")
    print("ex2:", ex2_word_count("Hello hello AI ai ai"), "(expect {'hello':2,'ai':3})")
    ex3_read_write_demo()
    print("ex4:", ex4_fizzbuzz(16))


if __name__ == "__main__":
    _run()
