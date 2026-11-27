
from __future__ import annotations


class _ProgressFallback:

    def __init__(self, iterable):

        self._iterable = iterable

    def __iter__(self):

        return iter(self._iterable)

    def set_postfix(self, **kwargs) -> None:

        return None

    def close(self) -> None:

        return None


def progress(iterable, **kwargs):

    try:
        from tqdm import tqdm

        return tqdm(iterable, **kwargs)
    except ModuleNotFoundError:
        return _ProgressFallback(iterable)
