import logging
import threading
import time
from functools import wraps
from typing import Any, Callable, TypeVar, cast

# 関数の戻り値の型を表す型変数
T = TypeVar("T")


class GlobalRateLimiter:
    def __init__(self, calls: int, period: float):
        self.calls: int = calls
        self.period: float = period
        self.lock: threading.Lock = threading.Lock()
        self.last_reset: float = time.time()
        self.num_calls: int = 0

    def __call__(self, func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            self._wait_if_limited()

            try:
                return func(*args, **kwargs)
            except Exception as e:
                logging.exception(f"Error occurred in {func.__name__}: {e}")
                raise  # エラーを再発生させ、呼び出し元で処理できるようにする

        return cast(Callable[..., T], wrapper)

    def _wait_if_limited(self) -> None:
        with self.lock:
            current_time = time.time()
            if current_time - self.last_reset >= self.period:
                self.num_calls = 0
                self.last_reset = current_time

            if self.num_calls >= self.calls:
                sleep_time = self.period - (current_time - self.last_reset)
                time.sleep(max(0, sleep_time))
                self._wait_if_limited()  # 再帰呼び出しの代わりに、ループで処理
            else:
                self.num_calls += 1


# グローバルなレート制限インスタンスを作成（1秒に1回のAPI呼び出しを許可）
global_limiter = GlobalRateLimiter(calls=1, period=1.0)


# APIコールを行う関数の例
@global_limiter
def api_call_1() -> None:
    logging.info(f"API call 1 at {time.time()}")
    # ここに実際のAPI呼び出しのコードを記述


@global_limiter
def api_call_2() -> None:
    logging.info(f"API call 2 at {time.time()}")
    # ここに実際のAPI呼び出しのコードを記述


# テスト用の関数
def test_rate_limiting() -> None:
    for _ in range(5):
        try:
            api_call_1()
            api_call_2()
        except Exception as e:
            logging.error(f"Error during API call: {e}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    test_rate_limiting()
