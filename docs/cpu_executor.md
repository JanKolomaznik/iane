# Reusing CPU traversal workers

```cpp
iane::cpu_executor workers(4);
iane::cpu_policy policy{.threads = 4, .grain_size = 1024, .executor = &workers};
auto context = iane::make_execution_context(policy);

iane::transform(source, destination, operation, policy).wait();
iane::transform_position(destination, output, positioned_operation, policy).wait();
```

The executor owns three background threads. The calling thread also works on
each traversal. Policies and execution contexts borrow the executor, which
must outlive every call using it. A traversal uses at most the smaller of the
policy's thread limit, the executor's capacity and the number of grains.
Concurrent callers can share an executor and each contributes its own calling
thread. A policy with no executor retains per-call thread creation.

Calls complete synchronously. A parallel traversal gives each worker its own
callback copy and can visit coordinates in any order. A single-worker
traversal visits in storage order, with the first coordinate changing
fastest. Reentrant traversal with the same executor runs in this order on the
thread that invoked it. If a callback throws, its worker stops and the
exception reaches the caller once all other workers have finished. Output
may be partial.
