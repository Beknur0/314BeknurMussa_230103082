import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor

from task1_mc import simulate


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "user_s": r.ru_utime,
        "system_s": r.ru_stime,
        "maxrss_kib": r.ru_maxrss,
        "voluntary_context_switches": r.ru_nvcsw,
        "involuntary_context_switches": r.ru_nivcsw,
    }


def run_worker(worker_id, count):
    before = usage()
    start_ns = time.perf_counter_ns()
    result = simulate(worker_id, count)
    elapsed_ns = time.perf_counter_ns() - start_ns
    after = usage()

    return {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "samples": count,
        "elapsed_ns": elapsed_ns,
        "sum": result,
        "usage_before": before,
        "usage_after": after,
    }


def main():
    workers = 2
    samples_per_worker = 10_000

    start_ns = time.perf_counter_ns()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(run_worker, worker_id, samples_per_worker)
            for worker_id in range(workers)
        ]
        results = [future.result() for future in futures]

    elapsed_ns = time.perf_counter_ns() - start_ns

    print(json.dumps({
        "parent_pid": os.getpid(),
        "parent_usage": usage(),
        "wall_seconds": elapsed_ns / 1_000_000_000,
        "workers": results,
    }, indent=2))


if __name__ == "__main__":
    main()
