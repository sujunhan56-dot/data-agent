"""请求限流与查询并发控制（纯标准库，无外部依赖）。

两道闸，针对审计指出的「交叉连接等慢查询占满线程池、无限流」：
1. RateLimiter：每客户端 IP 滑动窗口限流，超限返回 429 + Retry-After。
2. 查询并发信号量（main 中）：/ask、/query 同时执行的重查询数封顶，
   等待超时返回 503，避免慢查询把 FastAPI 线程池占满拖死 /health。

均为进程内状态：多实例部署时每实例独立计数，全局限流需网关/反代层
再做一层（README 已注明）。limit<=0 表示禁用限流（本地调试）。
"""
from __future__ import annotations

import threading
import time
from collections import deque


class RateLimiter:
    """滑动窗口限流：window_seconds 内每 key 最多 limit 次。

    clock 可注入，便于单测用假时钟确定性验证窗口滑动，不靠真实 sleep。
    """

    def __init__(self, limit: int, window_seconds: float = 60.0,
                 clock=time.monotonic):
        self.limit = limit
        self.window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        """返回 (是否放行, 需等待秒数)。放行时等待为 0。"""
        if self.limit <= 0:
            return True, 0.0
        now = self._clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            cutoff = now - self.window
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.limit:
                return False, max(0.0, q[0] + self.window - now)
            q.append(now)
            # 顺手清理空队列，防止 key 无限累积（IP 扫描场景）
            if len(self._hits) > 10000:
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return True, 0.0
