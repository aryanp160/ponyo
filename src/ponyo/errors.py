class PonyoError(Exception):
    """Base exception for codec failures."""

class FormatError(PonyoError):
    """Malformed or unsupported Ponyo bitstream."""

class IntegrityError(PonyoError):
    """Decoded pixels failed integrity verification."""
