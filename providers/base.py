from abc import ABC, abstractmethod
from typing import Optional


class ProviderConfigError(Exception):
    """Configuration issue that prevents using a provider (e.g. missing API key)."""


class ProviderRuntimeError(Exception):
    """
    Runtime failure when calling a provider (rate limits, timeouts, service errors).

    Attributes:
        message: Concise human-readable description.
        retryable: Whether the error is likely transient.
        status_code: Optional HTTP status code, when applicable.
    """

    def __init__(
        self,
        message: str,
        retryable: bool = True,
        status_code: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable
        self.status_code = status_code


class Provider(ABC):
    """
    Provider interface shared by all backends.
    """

    name: str

    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate raw text given the task prompt.
        Implementations should be pure-text and may ignore extra kwargs.
        """
        raise NotImplementedError

