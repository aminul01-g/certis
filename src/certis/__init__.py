"""CERTIS: certified selective question answering.

The package exposes a retrieval-QA pipeline whose abstention threshold is chosen
by conformal risk control, so the error rate of committed answers carries a
finite-sample guarantee.
"""

from certis.config import Settings, settings

__all__ = ["Settings", "settings"]
__version__ = "0.1.0"
