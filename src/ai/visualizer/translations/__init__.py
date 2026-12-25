from __future__ import annotations

from importlib import import_module

DEFAULT_LOCALE = "pt_BR"
_SUPPORTED_LOCALES = {
    "pt_br": "pt_BR",
    "pt-br": "pt_BR",
    "pt-br-br": "pt_BR",
}


def normalize_locale(locale: str | None) -> str:
    if locale is None:
        return DEFAULT_LOCALE
    if not isinstance(locale, str) or not locale.strip():
        raise ValueError("locale must be a non-empty string")
    key = locale.strip().lower().replace("_", "-")
    if key in _SUPPORTED_LOCALES:
        return _SUPPORTED_LOCALES[key]
    raise ValueError(f"unsupported dashboard locale: {locale!r}")


def get_translations(locale: str | None = None):
    normalized = normalize_locale(locale)
    return import_module(f"ai.visualizer.translations.{normalized.lower()}")


__all__ = ["DEFAULT_LOCALE", "get_translations", "normalize_locale"]
