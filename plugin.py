from __future__ import annotations

from .agy_provider.core import AgyPlugin


def create_plugin() -> AgyPlugin:
    """建立 MaiBot Agy（Antigravity 額度）插件。"""

    return AgyPlugin()
