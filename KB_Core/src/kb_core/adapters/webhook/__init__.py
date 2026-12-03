"""Deprecated: the built-in push decoder is `kb_core.connectors.RecordDecoder`.

`WebhookDecoder` is that class under its old name, re-exported for one release. The
warning is raised by the `decoder` module this imports.
"""

from kb_core.adapters.webhook.decoder import WebhookDecoder

__all__ = ["WebhookDecoder"]
