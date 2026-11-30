"""Local workaround (user-approved, 2026-11-14): the AIST Prisma TLS-inspection
certificates lack the Authority/Subject Key Identifier extensions, which Python
3.13 rejects in its default VERIFY_X509_STRICT mode. Only that flag is cleared;
chain and hostname verification stay on. Also trust the system CA store (which
holds the AIST root) instead of certifi's bundle."""

import os
import ssl

_SYSTEM_CA = "/etc/ssl/certs/ca-certificates.crt"
if os.path.exists(_SYSTEM_CA):
  os.environ.setdefault("SSL_CERT_FILE", _SYSTEM_CA)
  os.environ.setdefault("REQUESTS_CA_BUNDLE", _SYSTEM_CA)

_create_default_context = ssl.create_default_context


def _non_strict_default_context(*args, **kwargs):
  ctx = _create_default_context(*args, **kwargs)
  ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
  return ctx


ssl.create_default_context = _non_strict_default_context

# urllib3 builds its own SSLContext.
try:
  import urllib3.util.ssl_ as _u

  _create_urllib3_context = _u.create_urllib3_context

  def _non_strict_urllib3_context(*args, **kwargs):
    ctx = _create_urllib3_context(*args, **kwargs)
    ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
    return ctx

  _u.create_urllib3_context = _non_strict_urllib3_context
  import urllib3.connection as _uc

  _uc.create_urllib3_context = _non_strict_urllib3_context
except Exception:
  pass
