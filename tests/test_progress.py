from __future__ import annotations

import benchmarks.benchmark_backends as benchmark_backends
import numpy as np
from benchmarks.backend_runtime import BackendSpec

from scprism.progress import iter_progress
from scprism.sampler.numpy_backend import NumpyGibbsBackend
from scprism.types import Prism, RefPhi


def test_iter_progress_disabled_yields_unchanged(monkeypatch):
    def fail_tqdm(*args, **kwargs):
        raise AssertionError("tqdm must not be constructed when disabled")

    monkeypatch.setattr("tqdm.auto.tqdm", fail_tqdm)
    assert list(iter_progress([1, 2, 3], enabled=False, total=3, desc="step")) == [1, 2, 3]


def test_iter_progress_enabled_wraps_and_closes_on_completion(monkeypatch):
    events: list[object] = []

    class FakeTqdm:
        def __init__(self, iterable, *, total=None, desc=None):
            events.append(("init", total, desc))
            self._iterable = iterable

        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append("exit")
            return False

        def __iter__(self):
            return iter(self._iterable)

    monkeypatch.setattr("tqdm.auto.tqdm", FakeTqdm)

    result = list(iter_progress([10, 20], enabled=True, total=2, desc="work"))
    assert result == [10, 20]
    assert events == [("init", 2, "work"), "enter", "exit"]


def test_iter_progress_closes_tqdm_on_early_close(monkeypatch):
    closed: list[bool] = []

    class FakeTqdm:
        def __init__(self, iterable, *, total=None, desc=None):
            self._iterable = iterable

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            closed.append(True)
            return False

        def __iter__(self):
            return iter(self._iterable)

    monkeypatch.setattr("tqdm.auto.tqdm", FakeTqdm)

    gen = iter_progress([1, 2, 3, 4], enabled=True, total=4, desc="early")
    assert next(gen) == 1
    assert closed == []
    gen.close()
    assert closed == [True]


def test_numpy_backend_progress_is_disabled_by_default(monkeypatch):
    calls: list[bool] = []

    def spy(iterable, *, enabled, total=None, desc=None):
        calls.append(enabled)
        yield from iterable

    monkeypatch.setattr("scprism.sampler.numpy_backend.progress_mod.iter_progress", spy)

    phi = np.array([[0.7, 0.3], [0.2, 0.8]])
    X = np.array([[5.0, 7.0], [6.0, 4.0]])
    ctrl = dict(chain_length=6, burn_in=3, thinning=1, seed=1)
    NumpyGibbsBackend().run_all_joint(X, phi, ctrl, n_jobs=1)

    assert calls == [False]


def test_numpy_backend_progress_can_be_enabled(monkeypatch):
    calls: list[tuple[bool, str | None]] = []

    def spy(iterable, *, enabled, total=None, desc=None):
        calls.append((enabled, desc))
        yield from iterable

    monkeypatch.setattr("scprism.sampler.numpy_backend.progress_mod.iter_progress", spy)

    phi = np.array([[0.7, 0.3], [0.2, 0.8]])
    X = np.array([[5.0, 7.0], [6.0, 4.0]])
    ctrl = dict(chain_length=6, burn_in=3, thinning=1, seed=1)
    NumpyGibbsBackend().run_all_joint(X, phi, ctrl, n_jobs=1, progress=True)

    assert calls == [(True, "Gibbs samples")]


def test_backend_benchmark_progress_wraps_task_loop(monkeypatch):
    calls: list[tuple[bool, str | None]] = []

    def spy(iterable, *, enabled, total=None, desc=None):
        calls.append((enabled, desc))
        yield from iterable

    class FakeBackend:
        def run_all_joint(self, X, phi, options, n_jobs=1, progress=False):
            return (
                np.zeros((X.shape[0], X.shape[1], phi.shape[0])),
                np.full((X.shape[0], phi.shape[0]), 0.5),
                np.zeros((X.shape[0], phi.shape[0])),
                0.0,
            )

    prism = Prism(
        phi_cell_state=RefPhi(
            phi=np.array([[0.7, 0.3], [0.2, 0.8]]),
            cell_names=("A", "B"),
            gene_names=("g1", "g2"),
            pseudo_min=1e-8,
        ),
        phi_cell_type=RefPhi(
            phi=np.array([[0.7, 0.3], [0.2, 0.8]]),
            cell_names=("A", "B"),
            gene_names=("g1", "g2"),
            pseudo_min=1e-8,
        ),
        map={"A": ("A",), "B": ("B",)},
        key=None,
        mixture=np.array([[5.0, 7.0]]),
        sample_names=("s1",),
    )

    monkeypatch.setattr(benchmark_backends.progress_mod, "iter_progress", spy)
    monkeypatch.setattr(
        benchmark_backends,
        "_build_prism_and_options",
        lambda **kwargs: (prism, dict(chain_length=6, burn_in=3), dict()),
    )
    monkeypatch.setattr(
        benchmark_backends,
        "available_deconvolution_backends",
        lambda: ([BackendSpec("numpy", "n/a", FakeBackend, ("exact",))], []),
    )

    benchmark_backends.run_benchmarks(["sampler"], variants=["exact"], progress=False)
    benchmark_backends.run_benchmarks(["sampler"], variants=["exact"], progress=True)

    assert calls == [(False, "backend benchmarks"), (True, "backend benchmarks")]
