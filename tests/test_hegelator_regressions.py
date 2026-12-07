"""Regression tests for bugs reported by Hegelator against the Python API.

Each test names the Hegelator bug it reproduces
(https://hegelator.com/bugs/<id>).
"""

import ast
import math
import subprocess
import sys
import time
from collections.abc import Callable, MutableMapping
from types import MappingProxyType
from typing import Any

import pytest

from dynamic_random_sampler import (
    SamplerDict,
    SamplerList,
    _likelihood_test,  # pyright: ignore[reportPrivateUsage]
)


def test_large_weight_lookup() -> None:
    """Bug 1002273: a stored weight is found by in, count() and index()."""
    for w in [0.3, 1e4, 1e5, 1e6, 1e20]:
        s: Any = SamplerList([w])
        assert w in s
        assert s.count(w) == 1
        assert s.index(w) == 0
        s.remove(w)
        assert len(s) == 0


_SEEDED_DICT_PROGRAM = """
from dynamic_random_sampler import SamplerDict
d = SamplerDict({k: 1.0 for k in "abcdefgh"}, seed=42)
print(d.keys(), "".join(d.sample() for _ in range(20)))
"""


def test_dict_seed_reproducible_across_processes() -> None:
    """Bug 1002274: a seeded SamplerDict samples the same keys in every process."""
    outputs = {
        subprocess.run(
            [sys.executable, "-c", _SEEDED_DICT_PROGRAM],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for _ in range(4)
    }
    assert len(outputs) == 1
    assert outputs.pop().startswith(str(list("abcdefgh")))


def test_dict_keeps_insertion_order() -> None:
    """Bug 1002274: keys keep the order of the mapping they came from."""
    keys = [f"key{i}" for i in range(50)]
    d: Any = SamplerDict(dict.fromkeys(keys, 1.0))
    assert d.keys() == keys
    d.update({"zz": 2.0, "aa": 3.0})
    assert d.keys() == [*keys, "zz", "aa"]


def test_list_seed_reproducible() -> None:
    """Bug 1002277: a seeded SamplerList gives the same sequence every time."""
    for weights in ([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], [1.0, 2.0, 4.0, 8.0]):
        sequences: set[tuple[int, ...]] = set()
        for _ in range(10):
            s: Any = SamplerList(weights, seed=42)
            sequences.add(tuple(s.sample() for _ in range(20)))
        assert len(sequences) == 1
    s = SamplerList([1.0, 2.0, 4.0, 8.0], seed=42)
    s.seed(123)
    first = [s.sample() for _ in range(20)]
    s.seed(123)
    assert [s.sample() for _ in range(20)] == first


def test_dict_reseed_reproducible() -> None:
    """Bug 1002277: re-seeding a SamplerDict repeats its sequence."""
    d: Any = SamplerDict({"a": 1.0, "b": 2.0, "c": 4.0, "d": 8.0})
    d.seed(5)
    first = [d.sample() for _ in range(20)]
    d.seed(5)
    assert [d.sample() for _ in range(20)] == first


_REBUILDING_OPERATIONS: list[Callable[[Any], None]] = [
    lambda s: s.reverse(),
    lambda s: s.insert(0, 1.0),
    lambda s: s.sort(),
    lambda s: s.__delitem__(1),
    lambda s: s.remove(1.0),
]


@pytest.mark.parametrize("w", [2.0**1023, sys.float_info.max])
def test_max_float_weight(w: float) -> None:
    """Bug 1002278: the largest finite float is a usable weight."""
    s: Any = SamplerList([w, 1.0])
    assert s[0] == w
    assert SamplerDict({"a": w})["a"] == w
    for operation in _REBUILDING_OPERATIONS:
        s = SamplerList([w, 1.0], seed=1)
        operation(s)
        assert all(math.isfinite(x) for x in s)
        assert w in s
        assert list(s)[s.sample()] == w


def test_empty_slice_assign() -> None:
    """Bug 1002279: s[a:b] = ws with b < a inserts at a, as a list does."""
    for a, b in [(1, 1), (1, 0), (2, 1), (7, 2), (-1, -3)]:
        model = [1.0, 3.0, 5.0]
        model[a:b] = [2.0, 4.0]
        s: Any = SamplerList([1.0, 3.0, 5.0])
        s[a:b] = [2.0, 4.0]
        assert list(s) == model


def _best_time(operation: Callable[[], object], reps: int, rounds: int = 5) -> float:
    best = float("inf")
    for _ in range(rounds):
        start = time.perf_counter()
        for _ in range(reps):
            operation()
        best = min(best, (time.perf_counter() - start) / reps)
    return best


def _cycling_weights(n: int) -> list[float]:
    return [1.0 + (i % 7) for i in range(n)]


def test_sample_cost_independent_of_n() -> None:
    """Bug 1002280: sample() does not cost time linear in the element count.

    The cost was about 400 times higher at 300,000 elements than at 1,000;
    the bound of 20 leaves room for timer noise.
    """
    small, large = 1_000, 300_000
    lists: list[Any] = [
        SamplerList(_cycling_weights(n), seed=1) for n in (small, large)
    ]
    assert _best_time(lists[1].sample, 2000) < 20 * _best_time(lists[0].sample, 2000)
    dicts: list[Any] = [
        SamplerDict({str(i): w for i, w in enumerate(_cycling_weights(n))}, seed=1)
        for n in (small, large)
    ]
    assert _best_time(dicts[1].sample, 2000) < 20 * _best_time(dicts[0].sample, 2000)


def _toggle(s: Any, w1: float, w2: float) -> Callable[[], None]:
    state = [False]

    def step() -> None:
        state[0] = not state[0]
        s[0] = w1 if state[0] else w2

    return step


@pytest.mark.parametrize(
    ("first", "w1", "w2"),
    [(1.1e6, 1.2e6, 1.1e6), (1.0, 1.5, 1.0), (1.1e6, 1.0, 1.1e6)],
    ids=["lone", "shared", "across"],
)
def test_update_cost_independent_of_n(first: float, w1: float, w2: float) -> None:
    """Bug 1002291: s[i] = w does not cost time linear in the element count.

    The cost was about 330 times higher at 300,000 elements than at 1,000;
    the bound of 20 leaves room for timer noise.
    """
    small, large = 1_000, 300_000
    times = [
        _best_time(_toggle(SamplerList([first] + [1.0] * (n - 1)), w1, w2), 2000)
        for n in (small, large)
    ]
    assert times[1] < 20 * times[0]


def test_sampling_follows_updates() -> None:
    """Bugs 1002280 and 1002291: samples follow weights changed in place."""
    s: Any = SamplerList([1.0] * 100, seed=3)
    for i in range(100):
        s[i] = 0.0 if i % 2 else 1.0 + i
    for _ in range(50):
        for i in range(0, 100, 2):
            s[i] = s[i] * 1.01
    counts = [0] * 100
    for _ in range(20_000):
        counts[s.sample()] += 1
    assert all(counts[i] == 0 for i in range(1, 100, 2))
    assert sum(counts[50:]) > 2 * sum(counts[:50])


def test_likelihood_p_value_at_most_one() -> None:
    """Bug 1002288: the likelihood test's p-value is a probability."""
    for weights in [[1.0, 2.0, 3.0, 4.0], [1.0], [1.0, 1.0, 1.0, 1.0]]:
        result: Any = _likelihood_test(weights, 1000, [], seed=0)
        assert 0.0 <= result.p_value <= 1.0
        assert not result.passes(1.0)


@pytest.mark.parametrize(
    "key", ["a", "tab\there", 'quote"', "it's", "\x00", "k\x1f", "\x7f", "​"]
)
def test_dict_repr_evaluates(key: str) -> None:
    """Bug 1002289: SamplerDict's repr is a valid Python expression."""
    text = repr(SamplerDict({key: 1.5, "other": 2.0}))
    assert text.startswith("SamplerDict(")
    assert text.endswith(")")
    assert ast.literal_eval(text[len("SamplerDict(") : -1]) == {key: 1.5, "other": 2.0}


def test_slice_with_huge_step() -> None:
    """Bug 1002293: a slice step of sys.maxsize selects what it does on a list."""
    weights = [1.0, 2.0, 3.0, 4.0, 5.0]
    s: Any = SamplerList(weights)
    for step in [sys.maxsize - 1, sys.maxsize, 2**100, -sys.maxsize, -(2**100)]:
        assert s[1::step] == weights[1::step]
        assert s[3::step] == weights[3::step]
    s[1 :: sys.maxsize] = [9.0]
    assert list(s) == [1.0, 9.0, 3.0, 4.0, 5.0]


def test_dict_update_is_atomic() -> None:
    """Bug 1002294: an update() that raises leaves the dict unchanged."""
    d: Any = SamplerDict({"a": 1.0})
    with pytest.raises(ValueError, match="non-negative"):
        d.update({"b": 1.0, "c": -1.0, "a": 2.0, "f": 3.0})
    assert d.items() == [("a", 1.0)]
    with pytest.raises(TypeError):
        d.update({"b": 1.0, "c": "heavy"})
    assert d.items() == [("a", 1.0)]


def test_dict_rejects_non_mappings() -> None:
    """A SamplerDict is built and updated from mappings only."""
    with pytest.raises(TypeError):
        SamplerDict([("a", 1.0)])  # pyright: ignore[reportArgumentType]
    d: Any = SamplerDict()
    with pytest.raises(TypeError):
        d.update(3)


def test_extend_with_self() -> None:
    """Bug 1002295: a sampler can be extended with, or assigned from, itself."""
    s: Any = SamplerList([1.0, 2.0])
    s.extend(s)
    assert list(s) == [1.0, 2.0, 1.0, 2.0]
    s = SamplerList([1.0, 2.0])
    s[0:0] = s
    assert list(s) == [1.0, 2.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "i", [2**62, 2**63, -(2**63) + 1, -(2**63), -(2**63) - 1, 2**200]
)
def test_big_int_index(i: int) -> None:
    """Bugs 1002296, 1002816: a huge index, of either sign, is out of bounds."""
    s: Any = SamplerList([1.0, 2.0])
    with pytest.raises(IndexError):
        s[i]
    with pytest.raises(IndexError):
        s[i] = 1.0
    with pytest.raises(IndexError):
        del s[i]


def test_non_integer_index_is_type_error() -> None:
    """Bug 1002296: only integers and slices index a SamplerList."""
    s: Any = SamplerList([1.0, 2.0])
    with pytest.raises(TypeError):
        s["0"]
    with pytest.raises(TypeError):
        s[0.0] = 1.0
    with pytest.raises(TypeError):
        del s["0"]


def test_weight_readback_is_exact() -> None:
    """Bug 1002297: a weight reads back exactly as it was set."""
    weights = [1.0, 2.0, 4.0, 5.0, 15.0, 3.0, 0.1, 1e-300, 1e300, 123456.789]
    s: Any = SamplerList(weights)
    assert list(s) == weights
    assert s[-1] == 123456.789
    s.append(0.7)
    s[0] = 0.3
    assert s[0] == 0.3
    assert s.pop() == 0.7
    assert s.copy() == [0.3, *weights[1:]]

    d: Any = SamplerDict({"apple": 5.0})
    d["pear"] = 0.1
    assert d["apple"] == 5.0
    assert d.values() == [5.0, 0.1]
    assert d.items() == [("apple", 5.0), ("pear", 0.1)]
    assert d.get("pear") == 0.1
    assert d.setdefault("pear", 9.0) == 0.1
    del d["apple"]
    assert d.items() == [("pear", 0.1)]
    assert d.pop("pear") == 0.1


def test_iterator_sees_later_changes() -> None:
    """Bug 1002812: an iterator reads the sampler as it goes, as list's does."""
    for make in (list, SamplerList):
        s: Any = make([1.0, 2.0, 3.0])
        it = iter(s)
        assert next(it) == 1.0
        s[1] = 0.0
        assert next(it) == 0.0

        s = make([1.0, 2.0, 3.0])
        it = iter(s)
        s.append(4.0)
        assert list(it) == [1.0, 2.0, 3.0, 4.0]

        s = make([1.0, 2.0, 3.0])
        it = iter(s)
        s.pop()
        assert list(it) == [1.0, 2.0]

        # Once exhausted, an iterator stays exhausted.
        s = make([1.0])
        it = iter(s)
        assert list(it) == [1.0]
        s.append(2.0)
        assert list(it) == []
        assert iter(it) is it


def test_iterating_while_appending_terminates_like_list() -> None:
    """Bug 1002812: a loop that changes the sampler sees current weights."""
    s: Any = SamplerList([1.0, 2.0, 3.0])
    seen: list[float] = []
    for i, w in enumerate(s):
        seen.append(w)
        if i + 1 < len(s):
            s[i + 1] = 0.0
    assert seen == [1.0, 0.0, 0.0]


def test_dict_pop_with_default() -> None:
    """Bug 1002813: pop(key, default) returns the default for a missing key."""
    s: Any = SamplerDict({"a": 1.0, "b": 2.0})
    assert s.pop("x", 0.0) == 0.0
    assert s.pop("x", None) is None
    assert s.pop("x", "missing") == "missing"
    assert s.pop("a", 0.0) == 1.0
    assert list(s) == ["b"]
    with pytest.raises(KeyError):
        s.pop("a")
    with pytest.raises(TypeError):
        s.pop("b", 1.0, 2.0)
    with pytest.raises(TypeError):
        s.pop()
    assert s.pop("b") == 2.0
    assert len(s) == 0


def test_dict_update_from_any_mapping() -> None:
    """Bug 1002814: update() and the constructor take any mapping."""
    d: Any = SamplerDict({"a": 1.0})
    other: Any = SamplerDict({"b": 2.0, "a": 3.0})
    assert isinstance(d, MutableMapping)
    d.update(other)
    assert d.items() == [("a", 3.0), ("b", 2.0)]
    d.update(MappingProxyType({"c": 4.0}))
    assert d.items() == [("a", 3.0), ("b", 2.0), ("c", 4.0)]

    # Updating from itself changes nothing.
    d.update(d)
    assert d.items() == [("a", 3.0), ("b", 2.0), ("c", 4.0)]

    copy: Any = SamplerDict(d, seed=1)
    assert copy.items() == d.items()
    assert SamplerDict(MappingProxyType({"z": 1.0})).items() == [("z", 1.0)]

    # A mapping with an invalid weight is refused whole.
    with pytest.raises(ValueError, match="non-negative"):
        d.update(MappingProxyType({"q": 1.0, "r": -1.0}))
    with pytest.raises(TypeError):
        d.update(MappingProxyType({"q": "heavy"}))
    with pytest.raises(TypeError):
        d.update(MappingProxyType({1: 1.0}))
    assert d.keys() == ["a", "b", "c"]


@pytest.mark.parametrize("weights", [[0.0, -0.0], [-0.0, 0.0], [2.0, 0.0, -0.0, 2.0]])
def test_sort_reverse_is_stable(weights: list[float]) -> None:
    """Bug 1002815: sort(reverse=True) keeps equal weights in order, as list's does."""
    for reverse in (False, True):
        expected = sorted(weights, reverse=reverse)
        s: Any = SamplerList(weights)
        s.sort(reverse=reverse)
        assert [(w, math.copysign(1.0, w)) for w in s] == [
            (w, math.copysign(1.0, w)) for w in expected
        ]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), -1.0])
def test_likelihood_test_rejects_invalid_initial_weight(bad: float) -> None:
    """Bug 1002824: an invalid initial weight is a ValueError, not a panic."""
    with pytest.raises(ValueError, match="initial weight"):
        _likelihood_test([1.0, bad], 1000, [], seed=1)
