'''import threading
import time
import random

ARRAY_SIZE = 2_000_000
NUM_THREADS = 8

arr = [random.randint(1, 100) for _ in range(ARRAY_SIZE)]
expected_sum = sum(arr)


def sequential_sum(data):
    total = 0
    for x in data:
        total += x
    return total


def chunkify(data, n):
    size = len(data) // n
    return [data[i:i + size] for i in range(0, len(data), size)]


shared_sum = 0


def parallel_worker(chunk):
    global shared_sum
    for x in chunk:
        shared_sum += x  # no lock -> race condition


def run_sequential():
    start = time.perf_counter()
    result = sequential_sum(arr)
    elapsed = time.perf_counter() - start
    return result, elapsed


def run_parallel():
    global shared_sum
    shared_sum = 0
    chunks = chunkify(arr, NUM_THREADS)
    threads = [threading.Thread(target=parallel_worker, args=(c,)) for c in chunks]

    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - start

    return shared_sum, elapsed


if __name__ == "__main__":
    seq_result, seq_time = run_sequential()
    par_result, par_time = run_parallel()

    print(f"Array size        : {ARRAY_SIZE:,}")
    print(f"Expected sum      : {expected_sum:,}")
    print()
    print(f"Sequential result : {seq_result:,}  | time: {seq_time:.4f}s | correct: {seq_result == expected_sum}")
    print(f"Parallel result   : {par_result:,}  | time: {par_time:.4f}s | correct: {par_result == expected_sum}")'''


import threading
import time
import random

arr = [random.randint(1, 500) for _ in range(50)]


def merge(left, right):
    result = []
    while left and right:
        if left[0] <= right[0]:
            result.append(left[0])
            left = left[1:]
        else:
            result.append(right[0])
            right = right[1:]
    result += left
    result += right
    return result


def merge_sort_sequential(data):
    if len(data) <= 1:
        return data
    mid = len(data) // 2
    left = merge_sort_sequential(data[:mid])
    right = merge_sort_sequential(data[mid:])
    return merge(left, right)


def merge_sort_threaded(data, depth=0):
    if len(data) <= 1:
        return data

    mid = len(data) // 2
    left_part = data[:mid]
    right_part = data[mid:]

    result = {}

    def sort_left():
        result["left"] = merge_sort_threaded(left_part, depth + 1)

    def sort_right():
        result["right"] = merge_sort_threaded(right_part, depth + 1)

    if depth < 3:  # limit thread creation to avoid overhead explosion
        t1 = threading.Thread(target=sort_left)
        t2 = threading.Thread(target=sort_right)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
    else:
        sort_left()
        sort_right()

    return merge(result["left"], result["right"])


if __name__ == "__main__":
    start = time.perf_counter()
    sorted_sequential = merge_sort_sequential(arr)
    time_sequential = time.perf_counter() - start

    start = time.perf_counter()
    sorted_threaded = merge_sort_threaded(arr)
    time_threaded = time.perf_counter() - start

    print("Sequential sorted array:")
    print(sorted_sequential)
    print(f"Sequential time: {time_sequential:.6f}s")

    print()

    print("Threaded sorted array:")
    print(sorted_threaded)
    print(f"Threaded time: {time_threaded:.6f}s")