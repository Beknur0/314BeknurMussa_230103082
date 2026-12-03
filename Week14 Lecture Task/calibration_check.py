from task1_mc import timed_single_worker


def main():
    n = 12_162_000
    print(
        f"Контрольный запуск: N1={n}. Ожидайте около 3 минут...",
        flush=True,
    )
    seconds, result = timed_single_worker(n)

    print(f"N1={n}")
    print(f"T1={seconds:.3f} с")
    print(f"Оценка интеграла={result / n:.12f}")


if __name__ == "__main__":
    main()
