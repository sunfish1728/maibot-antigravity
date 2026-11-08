"""插件錯誤類型。所有訊息都會直接顯示給使用者，因此一律使用中文並附上下一步。"""

from __future__ import annotations


class AgyError(RuntimeError):
    """一般可讀錯誤。"""


class AgyAuthError(AgyError):
    """未登入或憑證失效。"""


class AgyQuotaError(AgyError):
    """額度用完或被限流（HTTP 429）。"""


class AgyUnsupportedError(AgyError):
    """MaiBot 要求了 Antigravity 不支援的操作。"""
