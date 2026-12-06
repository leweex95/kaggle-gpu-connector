class KaggleConnectorError(RuntimeError):
    """Base exception for Kaggle connector failures."""


class KaggleJobError(KaggleConnectorError):
    """Raised when a Kaggle job cannot be completed."""


class KernelQueuedTimeout(KaggleJobError):
    """Raised when a kernel remains queued for too long."""


class KernelBusyError(KaggleJobError):
    """Raised when no kernel is available for deployment."""


class KaggleConfigurationError(KaggleConnectorError):
    """Raised when required Kaggle configuration is missing."""
