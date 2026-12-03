"""Deprecated: `WebhookDecoder` is `kb_core.connectors.RecordDecoder` under its old name.

The class was renamed because it is not particular to webhooks: it decodes the wire form
of the contract's own record, under whatever name its source is configured. The old name
is the same class, kept importable from here for one release.
"""

import warnings

warnings.warn(
    "kb_core.adapters.webhook.decoder is deprecated and will be removed in the next "
    "release; import RecordDecoder from kb_core.connectors",
    DeprecationWarning, stacklevel=2)

from kb_core.connectors.record import RecordDecoder  # noqa: E402  (the warning comes first)

WebhookDecoder = RecordDecoder

__all__ = ["WebhookDecoder"]
