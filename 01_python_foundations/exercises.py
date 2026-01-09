"""Python基础练习（建议：先自己写，再看solutions.py）
运行：
    python 01_python_foundations/exercises.py
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Dict, Tuple


def ex1_sum_of_squares(n: int) -> int:
    """返回 1^2 + 2^2 + ... + n^2
    要求：使用循环实现。
    """
    # TODO
    raise NotImplementedError


def ex2_word_count(text: str) -> Dict[str, int]:
    """统计字符串中每个单词出现次数（不区分大小写）。
    提示：先 lower()，再 split()。
    """
    # TODO
    raise NotImplementedError


def ex3_read_write_demo() -> None:
    """创建 data/hello.txt，写入几行文本，再读出来打印。
    要求：使用 pathlib.Path。
    """
    # TODO
    raise NotImplementedError


def ex4_fizzbuzz(n: int = 30) -> List[str]:
    """返回长度为n的FizzBuzz列表。
    - 3的倍数：Fizz
    - 5的倍数：Buzz
    - 15的倍数：FizzBuzz
    - 否则：数字字符串
    """
    # TODO
    raise NotImplementedError


def _run():
    print("ex1:", ex1_sum_of_squares(5), "(expect 55)")
    print("ex2:", ex2_word_count("Hello hello AI ai ai"), "(expect {'hello':2,'ai':3})")
    ex3_read_write_demo()
    print("ex4:", ex4_fizzbuzz(16))


if __name__ == "__main__":
    _run()
