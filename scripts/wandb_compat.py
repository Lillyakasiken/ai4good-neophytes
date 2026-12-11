"""This wandb build crashes in wandb.init when the server sends flags: null.

.viewer.get("flags", "{}") returns None when the key is present, and json.loads
rejects that. Newer accounts do this. The account also has no default entity, so
runs must name the team that owns the project. Call install() before wandb.init.
"""
import json
import os

ENTITY = 'max-zehnder-university-of-z-rich'


def install():
    os.environ.setdefault('WANDB_ENTITY', ENTITY)
    from wandb.sdk.lib import server as server_mod
    from wandb import util

    def query_with_timeout(self, timeout=5):
        if self._settings.x_disable_viewer:
            return
        async_viewer = util.async_call(self._api.viewer_server_info, timeout=timeout)
        try:
            viewer_tuple, viewer_thread = async_viewer()
        except Exception:
            return
        if viewer_thread.is_alive():
            return
        self._viewer, self._serverinfo = viewer_tuple
        flags = self._viewer.get('flags') if isinstance(self._viewer, dict) else None
        self._flags = json.loads(flags if isinstance(flags, str) else '{}')

    server_mod.Server.query_with_timeout = query_with_timeout
