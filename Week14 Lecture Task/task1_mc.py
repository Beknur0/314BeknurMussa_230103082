import getpass
import hashlib
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor


# Разные основания для 16 координат квазислучайной точки.
PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19,
    23, 29, 31, 37, 41, 43, 47, 53,
)


def machine_login():
    try:
        return os.getlogin()
    except OSError:
        # os.getlogin() может не работать в WSL.
        return getpass.getuser()


def worker_seed(worker_id):
    identity = f"{os.uname().nodename}:{machine_login()}:{worker_id}"
    return int(hashlib.sha256(identity.encode()).hexdigest(), 16)


def radical_inverse(index, base):
    """Координата последовательности Халтона в заданном основании."""
    inverse = 1.0 / base
    factor = inverse
    value = 0.0

    while index:
        index, digit = divmod(index, base)
        value += digit * factor
        factor *= inverse

    return value


def simulate(worker_id, count):
    """
    Оценка среднего exp(-integral(x(t)^2 dt)) по 16 шагам пути.

    Детерминированный сдвиг, зависящий от машины и worker_id,
    задаёт последовательность каждого рабочего процесса.
    """
    rng = random.Random(worker_seed(worker_id))
    shifts = [rng.random() for _ in PRIMES]

    # fsum по частичным суммам уменьшает ошибку накопления float.
    partials = []
    block_total = 0.0

    for index in range(1, count + 1):
        x = 0.0
        integral = 0.0

        for dimension, base in enumerate(PRIMES):
            u = (radical_inverse(index, base) + shifts[dimension]) % 1.0
            x += u - 0.5
            integral += x * x

        block_total += math.exp(-integral / len(PRIMES))

        if index % 10_000 == 0:
            partials.append(block_total)
            block_total = 0.0

    partials.append(block_total)
    return math.fsum(partials)


def timed_single_worker(count):
    """Полное время запуска одного процесса и получения результата."""
    start_ns = time.perf_counter_ns()

    with ProcessPoolExecutor(max_workers=1) as pool:
        result = pool.submit(simulate, 0, count).result()

    elapsed = (time.perf_counter_ns() - start_ns) / 1_000_000_000
    return elapsed, result


def calibrate():
    target = 195.0

    # Пробная нагрузка: её время используется только для первой оценки.
    pilot_count = 10_000
    print("Пробное измерение quasi-Monte Carlo...", flush=True)
    pilot_seconds, _ = timed_single_worker(pilot_count)

    estimated = max(1, round(pilot_count * target / pilot_seconds))

    print(f"Пробное время: {pilot_seconds:.3f} с")
    print(f"Первая оценка N1: {estimated}", flush=True)

    for attempt in range(1, 5):
        print(
            f"\nКонтрольный запуск {attempt}/4: N1={estimated}. "
            "Ожидайте около 3 минут...",
            flush=True,
        )

        seconds, result = timed_single_worker(estimated)

        print(f"Измеренное время: {seconds:.3f} с")
        print(f"Оценка интеграла: {result / estimated:.12f}", flush=True)

        if 180.0 <= seconds <= 210.0:
            print("\nКалибровка прошла успешно.")
            print(f"N1={estimated}")
            print(f"T1={seconds:.3f} с")
            return

        estimated = max(1, round(estimated * target / seconds))
        print(f"Время вне диапазона 180–210 с; новый N1={estimated}")

    print("\nЗа 4 попытки попасть в диапазон не удалось.")
    print("Пришлите вывод, прежде чем продолжать.")



import json
import resource


N1 = 8_503_678
WORKER_COUNTS = (1, 2, 4, 8)
REPEATS = 3
LOG_PATH = "logs/task1.jsonl"


def resource_snapshot():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "user_s": r.ru_utime,
        "system_s": r.ru_stime,
        "maxrss_kib": r.ru_maxrss,
        "nvcsw": r.ru_nvcsw,
        "nivcsw": r.ru_nivcsw,
    }


def measured_worker(worker_id, count):
    before = resource_snapshot()
    start_ns = time.perf_counter_ns()

    value = simulate(worker_id, count)

    end_ns = time.perf_counter_ns()
    after = resource_snapshot()

    return {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "samples": count,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "sum_hex": value.hex(),
        "usage_before": before,
        "usage_after": after,
    }


def run_trial(p, trial, baseline_s):
    parent_before = resource_snapshot()
    start_ns = time.perf_counter_ns()

    # Setup: создание executor и отправка задач.
    pool = ProcessPoolExecutor(max_workers=p)
    futures = [
        pool.submit(measured_worker, worker_id, N1)
        for worker_id in range(p)
    ]
    setup_end_ns = time.perf_counter_ns()

    try:
        # Parallel: ожидание результатов всех рабочих процессов.
        results = [future.result() for future in futures]
        pool.shutdown(wait=True)
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise

    parallel_end_ns = time.perf_counter_ns()

    # Reduce: детерминированное объединение результатов по worker_id.
    results.sort(key=lambda item: item["worker_id"])
    total = math.fsum(float.fromhex(item["sum_hex"]) for item in results)
    estimate = total / (p * N1)

    # Хешируем представление состояния с фиксированным порядком.
    final_state = {
        "p": p,
        "n1": N1,
        "worker_sums": [item["sum_hex"] for item in results],
        "estimate_hex": estimate.hex(),
    }
    encoded = json.dumps(
        final_state, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()

    end_ns = time.perf_counter_ns()
    parent_after = resource_snapshot()

    setup_s = (setup_end_ns - start_ns) / 1e9
    parallel_s = (parallel_end_ns - setup_end_ns) / 1e9
    reduce_s = (end_ns - parallel_end_ns) / 1e9
    total_s = (end_ns - start_ns) / 1e9

    alpha = (setup_s + reduce_s) / total_s

    return {
        "task": 1,
        "trial": trial,
        "p": p,
        "n1": N1,
        "work": p * N1,
        "work_ratio": p,
        "parent_pid": os.getpid(),
        "worker_pids": [item["pid"] for item in results],
        "start_ns": start_ns,
        "end_ns": end_ns,
        "setup_s": setup_s,
        "parallel_s": parallel_s,
        "reduce_s": reduce_s,
        "total_s": total_s,
        "alpha": alpha,
        "baseline_s": baseline_s,
        "eweak": baseline_s / total_s if baseline_s is not None else None,
        "scaled_speedup": p - alpha * (p - 1),
        "estimate": estimate,
        "sha256": digest,
        "parent_usage_before": parent_before,
        "parent_usage_after": parent_after,
        "workers": results,
    }


def main():
    os.makedirs("logs", exist_ok=True)

    # Не перезаписываем случайно результаты уже начатого запуска.
    if os.path.exists(LOG_PATH):
        raise SystemExit(
            f"{LOG_PATH} уже существует. Проверьте его перед новым запуском."
        )

    baseline_times = []

    with open(LOG_PATH, "x", encoding="utf-8") as log:
        for p in WORKER_COUNTS:
            for trial in range(1, REPEATS + 1):
                baseline = (
                    math.fsum(baseline_times) / len(baseline_times)
                    if baseline_times else None
                )

                print(f"Начало: p={p}, повтор={trial}/{REPEATS}", flush=True)
                record = run_trial(p, trial, baseline)

                if p == 1:
                    baseline_times.append(record["total_s"])
                    # Для первых p=1 испытаний общий baseline ещё не известен.
                    record["baseline_s"] = None
                    record["eweak"] = None

                log.write(json.dumps(record, sort_keys=True) + "\n")
                log.flush()
                os.fsync(log.fileno())

                print(
                    f"Готово: p={p}, повтор={trial}, "
                    f"T={record['total_s']:.3f} с, "
                    f"SHA-256={record['sha256']}",
                    flush=True,
                )

    print("\nTask 1 завершён. Сырые данные: logs/task1.jsonl")


if __name__ == "__main__":
    main()
