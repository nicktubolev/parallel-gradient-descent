# Parallel Gradient Descent

Course project for the parallel computing course at Igor Sikorsky Kyiv Polytechnic Institute: data-parallel gradient descent for finite-sum objectives in Python, measured against a sequential baseline.

## What it does

The objective is an average over N terms, f(x) = (1/N) Σ fᵢ(x), so its gradient is a sum that splits cleanly across workers. Each iteration of `DataParallelGradientDescent`:

1. splits the N indices into one chunk per worker (`np.array_split`);
2. has each process in a `multiprocessing.Pool` compute the partial gradient over its chunk;
3. adds the partial gradients and takes a step, stopping when the gradient norm drops below the tolerance.

Partial gradients are combined in one of two ways, selected by `parallel_impl`:

- `map`: `pool.map` over the chunks, then a plain sum.
- `recursive`: tasks split in half recursively and launched with `apply_async`, then summed pairwise as the tree unwinds.

Two objectives ship with the project, mean squared distance to N points and linear least squares, and any gradient function with the same signature can be plugged in.

## Correctness

[`2/test_validity.py`](2/test_validity.py) runs the sequential and both parallel versions on cases with a known minimum: analytic 1D functions, small finite sums, and stress cases with N = 20,000 (least squares checked against the normal-equation solution). Every case converges to the expected point within 1e-5, and `map` and `recursive` produce identical results.

## Performance

[`5/main_benchmark.py`](5/main_benchmark.py) times both versions for N from 1,000 to 20,000 and 2 to 12 processes, writing the tables in [`5/`](5) and these charts:

![Execution time by N and number of processes](5/benchmark_5.png)

The parallel version only pays off on large inputs. At N = 1,000 it is about 10 times slower than sequential, it reaches 0.9× at N = 10,000, and it is 1.41× faster at N = 20,000. Every iteration sends the current point and the data to the worker processes, and that transfer costs more than the arithmetic until N is large. The two combining strategies perform about the same ([comparison](5/benchmark_5_impl_compare.png)).

## Running

```sh
pip install -r requirements.txt
python 2/test_validity.py
python 5/main_benchmark.py
```
