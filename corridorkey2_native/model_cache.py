"""One reusable checkpoint shared by V3 clones, owned by cached node instances."""
from __future__ import annotations
import weakref


class ModelCache:
    def __init__(self):
        self.key = None
        self.entry = None
        self._owners = 0

    def attach(self, owner):
        # V3 executes a locked, shallow class clone; never assign state on it.
        # The real node instance lives in ComfyUI's object cache. Once the last
        # instance is evicted/reset, drop our strong model/patcher references too.
        self._owners += 1
        weakref.finalize(owner, self._release_owner)

    def _release_owner(self):
        self._owners -= 1
        if self._owners == 0:
            self.clear()

    def clear(self):
        self.key = None
        self.entry = None
