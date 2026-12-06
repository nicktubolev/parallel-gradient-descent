from __future__ import annotations

import numpy as np
from multiprocessing import Pool, cpu_count
from typing import Any, Callable, Dict, List, Optional, Tuple

GradFn = Callable[..., np.ndarray]


def finite_sum_mean_squared_grad(
    x: np.ndarray,
    c: Optional[np.ndarray] = None,
    indices: Optional[np.ndarray] = None,
    n_total: Optional[int] = None,
) -> np.ndarray:
    """
    Gradient of f(x) = (1/N) * sum_i ||x - c_i||^2 (same shape as x).
    """
    if c is None:
        raise ValueError("finite_sum_mean_squared_grad requires c")
    c = np.asarray(c, dtype=float)
    n = c.shape[0]
    x = np.asarray(x, dtype=float)
    if indices is None:
        iter_idx = range(n)
        inv_n = 1.0 / n
    else:
        iter_idx = np.asarray(indices, dtype=int)
        if len(iter_idx) == 0:
            return np.zeros_like(x, dtype=float)
        if n_total is None:
            raise ValueError("n_total is required when indices is provided")
        inv_n = 1.0 / float(n_total)
    grad = np.zeros_like(x, dtype=float)
    for i in iter_idx:
        grad += inv_n * 2.0 * (x - c[i])
    return grad


def finite_sum_linear_least_squares_grad(
    x: np.ndarray,
    c: Optional[np.ndarray] = None,
    indices: Optional[np.ndarray] = None,
    n_total: Optional[int] = None,
) -> np.ndarray:
    """
       Gradient of f(x) = (1/N) * sum_i (a_i^T x - b_i)^2
    """
    if c is None:
        raise ValueError("finite_sum_linear_least_squares_grad requires c")
    c = np.asarray(c, dtype=float)
    if c.ndim != 2 or c.shape[1] < 2:
        raise ValueError("c must be 2D with shape (N, d+1) including target b in last column")
    n = c.shape[0]
    d = c.shape[1] - 1
    x = np.asarray(x, dtype=float)
    if x.shape != (d,):
        raise ValueError(f"x must have shape ({d},) for this c")

    a = c[:, :d]
    b = c[:, d]
    if indices is None:
        iter_idx = range(n)
        inv_n = 1.0 / n
    else:
        iter_idx = np.asarray(indices, dtype=int)
        if len(iter_idx) == 0:
            return np.zeros_like(x, dtype=float)
        if n_total is None:
            raise ValueError("n_total is required when indices is provided")
        inv_n = 1.0 / float(n_total)
    grad = np.zeros_like(x, dtype=float)
    for i in iter_idx:
        r = float(np.dot(a[i], x) - b[i])
        grad += inv_n * 2.0 * r * a[i]
    return grad


def _partial_grad_call(args: Tuple) -> np.ndarray:
    x, indices, c, n_total, grad_fn = args
    idx = np.asarray(indices, dtype=int)
    x_arr = np.asarray(x, dtype=float)
    if grad_fn is None:
        raise ValueError("grad_fn must be provided")
    return grad_fn(x_arr, c, idx, n_total)


class _AsyncPairSum:

    def __init__(self, left: Any, right: Any):
        self.left = left
        self.right = right

    def get(self) -> np.ndarray:
        return np.asarray(self.left.get(), dtype=float) + np.asarray(
            self.right.get(), dtype=float
        )


def _recursive_async_sum(pool: Pool, tasks: List[Tuple]) -> Any:
    if not tasks:
        raise ValueError("tasks must not be empty")
    if len(tasks) == 1:  # обрано мінімальний поріг, щоб перевірити еталонну реалізацію рекурсії
        return pool.apply_async(_partial_grad_call, (tasks[0],))
    mid = len(tasks) // 2
    left = _recursive_async_sum(pool, tasks[:mid])
    right = _recursive_async_sum(pool, tasks[mid:])
    return _AsyncPairSum(left, right)


class SequentialGradientDescent:
    def __init__(
        self,
        learning_rate: float,
        max_iterations: int,
        tolerance: float,
    ):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def fit(
        self,
        x0: np.ndarray,
        grad_fn: GradFn,
        c: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        x = np.array(x0, dtype=float, copy=True)
        converged = False
        iterations = 0
        final_grad_norm = 0.0

        for iteration in range(self.max_iterations):
            grad = grad_fn(x, c)
            grad = np.asarray(grad, dtype=float)
            final_grad_norm = float(np.linalg.norm(grad))
            if final_grad_norm < self.tolerance:
                converged = True
                iterations = iteration + 1
                break
            x = x - self.learning_rate * grad
        else:
            iterations = self.max_iterations

        info: Dict[str, Any] = {
            "converged": converged,
            "iterations": iterations,
            "final_gradient_norm": final_grad_norm,
        }
        if c is not None:
            info["n_terms"] = int(np.asarray(c).shape[0])
        return x, info


class DataParallelGradientDescent:
    def __init__(
        self,
        learning_rate: float,
        max_iterations: int,
        tolerance: float,
        n_workers: Optional[int] = None,
        parallel_impl: str = "map",
    ):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.n_workers = n_workers if n_workers is not None else cpu_count()
        self.parallel_impl = parallel_impl

    def fit(
        self,
        x0: np.ndarray,
        *,
        grad_fn: Optional[GradFn] = None,
        c: Optional[np.ndarray] = None,
        n_terms: Optional[int] = None,
        parallel_impl: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        x = np.array(x0, dtype=float, copy=True)
        impl = self.parallel_impl if parallel_impl is None else parallel_impl
        if impl not in {"map", "recursive"}:
            raise ValueError("parallel_impl must be 'map' or 'recursive'")

        use_parallel = grad_fn is not None and (c is not None or n_terms is not None)
        if use_parallel:
            if c is not None:
                c_arr = np.asarray(c, dtype=float)
                n = int(c_arr.shape[0])
                if n_terms is not None and n != int(n_terms):
                    raise ValueError("n_terms must match len(c) when both are given")
            else:
                c_arr = None
                if n_terms is None:
                    raise ValueError("parallel mode requires c or n_terms")
                n = int(n_terms)
            if n < 1:
                raise ValueError("n_terms must be at least 1")

            n_proc = min(self.n_workers, max(1, n))
            chunks = [ch for ch in np.array_split(np.arange(n), n_proc) if len(ch) > 0]

            converged = False
            iterations = 0
            final_grad_norm = 0.0

            with Pool(processes=len(chunks)) as pool:
                for iteration in range(self.max_iterations):
                    tasks = [
                        (x, ch.tolist(), c_arr, n, grad_fn)
                        for ch in chunks
                    ]
                    if impl == "map":
                        parts = pool.map(_partial_grad_call, tasks)
                        grad = sum(parts)
                    else:
                        grad = _recursive_async_sum(pool, tasks).get()
                    final_grad_norm = float(np.linalg.norm(grad))
                    if final_grad_norm < self.tolerance:
                        converged = True
                        iterations = iteration + 1
                        break
                    x = x - self.learning_rate * grad
                else:
                    iterations = self.max_iterations
                    tasks = [
                        (x, ch.tolist(), c_arr, n, grad_fn)
                        for ch in chunks
                    ]
                    if impl == "map":
                        parts = pool.map(_partial_grad_call, tasks)
                        grad = sum(parts)
                    else:
                        grad = _recursive_async_sum(pool, tasks).get()
                    final_grad_norm = float(np.linalg.norm(grad))

            info: Dict[str, Any] = {
                "converged": converged,
                "iterations": iterations,
                "final_gradient_norm": final_grad_norm,
                "n_terms": n,
                "n_workers_used": len(chunks),
                "parallel": True,
                "parallel_impl": impl,
            }
            return x, info

        if grad_fn is None:
            raise ValueError(
                "Provide grad_fn for both sequential and parallel steps."
            )

        converged = False
        iterations = 0
        final_grad_norm = 0.0

        for iteration in range(self.max_iterations):
            grad = grad_fn(x, c)
            grad = np.asarray(grad, dtype=float)
            final_grad_norm = float(np.linalg.norm(grad))
            if final_grad_norm < self.tolerance:
                converged = True
                iterations = iteration + 1
                break
            x = x - self.learning_rate * grad
        else:
            iterations = self.max_iterations

        info = {
            "converged": converged,
            "iterations": iterations,
            "final_gradient_norm": final_grad_norm,
            "parallel": False,
        }
        if c is not None:
            info["n_terms"] = int(np.asarray(c).shape[0])
        return x, info
