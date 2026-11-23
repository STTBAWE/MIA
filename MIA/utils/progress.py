"""可选tqdm进度条；环境未安装tqdm时保持训练逻辑可运行。"""

from __future__ import annotations


class _ProgressFallback:
    """实现训练代码所需最小接口的无显示进度包装器。"""

    def __init__(self, iterable):
        """包装原始可迭代对象，不缓存也不改变元素顺序。"""

        self._iterable = iterable

    def __iter__(self):
        """返回原始迭代器。"""

        return iter(self._iterable)

    def set_postfix(self, **kwargs) -> None:
        """兼容 tqdm 的状态更新接口；降级模式下不显示内容。"""

        return None

    def close(self) -> None:
        """兼容 tqdm 的关闭接口；降级模式无需释放资源。"""

        return None


def progress(iterable, **kwargs):
    """优先返回tqdm，否则返回透明迭代器。"""

    try:
        from tqdm import tqdm

        return tqdm(iterable, **kwargs)
    except ModuleNotFoundError:
        return _ProgressFallback(iterable)
