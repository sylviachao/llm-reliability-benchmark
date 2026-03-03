from .base import Provider, ProviderConfigError, ProviderRuntimeError

__all__ = ["Provider", "ProviderConfigError", "ProviderRuntimeError", "load_provider"]

import importlib


def load_provider(name: str) -> Provider:
    """
    Dynamically load a provider by name.

    Individual provider implementations are responsible for validating
    configuration (API keys, base URLs, etc.) and should raise
    ProviderConfigError with a clear message when unusable.
    """
    name = name.lower()

    if name == "mock":
        module = importlib.import_module("providers.mock")
        return module.MockProvider()

    try:
        module = importlib.import_module(f"providers.{name}")
    except ImportError as exc:
        raise ProviderConfigError("implementation not available") from exc

    provider_cls = getattr(module, f"{name.capitalize()}Provider", None)
    if provider_cls is None:
        raise ProviderConfigError("Provider class not found")

    return provider_cls()

