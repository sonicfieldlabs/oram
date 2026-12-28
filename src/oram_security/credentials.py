"""Provider-agnostic credential storage for ORAM.

Packaged macOS builds use Keychain. Environment variables remain a developer
fallback for local terminal work and CI.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import platform
import threading
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)

_CTYPES_LOCK = threading.Lock()
_SECURITY_LIB: Any = None
_SECURITY_CHECKED = False
_CORE_FOUNDATION_LIB: Any = None
_CORE_FOUNDATION_CHECKED = False


def _load_security_lib():
    global _SECURITY_LIB, _SECURITY_CHECKED
    if _SECURITY_CHECKED:
        return _SECURITY_LIB
    with _CTYPES_LOCK:
        if _SECURITY_CHECKED:
            return _SECURITY_LIB
        if platform.system() == "Darwin":
            security_path = ctypes.util.find_library("Security")
            if security_path:
                sec = ctypes.cdll.LoadLibrary(security_path)
                sec.SecKeychainFindGenericPassword.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                sec.SecKeychainFindGenericPassword.restype = ctypes.c_int32
                sec.SecKeychainItemFreeContent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                sec.SecKeychainItemFreeContent.restype = ctypes.c_int32
                sec.SecKeychainItemModifyAttributesAndData.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                ]
                sec.SecKeychainItemModifyAttributesAndData.restype = ctypes.c_int32
                sec.SecKeychainAddGenericPassword.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                sec.SecKeychainAddGenericPassword.restype = ctypes.c_int32
                sec.SecKeychainItemDelete.argtypes = [ctypes.c_void_p]
                sec.SecKeychainItemDelete.restype = ctypes.c_int32
                _SECURITY_LIB = sec
        _SECURITY_CHECKED = True
        return _SECURITY_LIB


def _load_core_foundation_lib():
    global _CORE_FOUNDATION_LIB, _CORE_FOUNDATION_CHECKED
    if _CORE_FOUNDATION_CHECKED:
        return _CORE_FOUNDATION_LIB
    with _CTYPES_LOCK:
        if _CORE_FOUNDATION_CHECKED:
            return _CORE_FOUNDATION_LIB
        if platform.system() == "Darwin":
            core_path = ctypes.util.find_library("CoreFoundation")
            if core_path:
                core = ctypes.cdll.LoadLibrary(core_path)
                core.CFRelease.argtypes = [ctypes.c_void_p]
                core.CFRelease.restype = None
                _CORE_FOUNDATION_LIB = core
        _CORE_FOUNDATION_CHECKED = True
        return _CORE_FOUNDATION_LIB

DEFAULT_KEYCHAIN_SERVICE = "com.sonicfieldlabs.oram"

PROVIDER_ENV_KEYS = {
    "elevenlabs": "ELEVENLABS_API_KEY",
    "stability": "STABILITY_API_KEY",
    "huggingface": "HF_TOKEN",
    "fal": "FAL_KEY",
    "replicate": "REPLICATE_API_TOKEN",
}


@dataclass(frozen=True)
class CredentialStatus:
    """Safe credential status payload. Never includes a secret value."""

    provider: str
    configured: bool
    source: str
    last_test_status: str = "not_tested"

    def as_dict(self) -> dict[str, str | bool]:
        return {
            "configured": self.configured,
            "source": self.source,
            "last_test_status": self.last_test_status,
        }


class CredentialStore(Protocol):
    """Provider-agnostic credential store interface."""

    source_name: str

    def set_secret(self, provider: str, value: str) -> None:
        ...

    def get_secret(self, provider: str) -> str | None:
        ...

    def delete_secret(self, provider: str) -> None:
        ...

    def has_secret(self, provider: str) -> bool:
        ...

    def status(self, provider: str) -> CredentialStatus:
        configured = self.has_secret(provider)
        return CredentialStatus(
            provider=provider,
            configured=configured,
            source=self.source_name if configured else "none",
        )


def provider_account(provider: str) -> str:
    return f"provider:{provider.strip().lower()}"


class MacOSKeychainCredentialStore:
    """Credential store backed by macOS Keychain Services."""

    source_name = "macos_keychain"

    def __init__(self, service: str = DEFAULT_KEYCHAIN_SERVICE):
        self.service = service

    @property
    def is_supported(self) -> bool:
        return _load_security_lib() is not None

    def _security(self):
        sec = _load_security_lib()
        if sec is None:
            raise RuntimeError("macOS Keychain is not available on this platform")
        return sec

    def _core_foundation(self):
        return _load_core_foundation_lib()

    def _find_item(self, provider: str, *, include_password: bool) -> tuple[int, bytes | None, ctypes.c_void_p | None]:
        sec = self._security()
        service = self.service.encode("utf-8")
        account = provider_account(provider).encode("utf-8")
        password_len = ctypes.c_uint32()
        password_data = ctypes.c_void_p()
        item_ref = ctypes.c_void_p()

        status = sec.SecKeychainFindGenericPassword(
            None,
            len(service),
            service,
            len(account),
            account,
            ctypes.byref(password_len) if include_password else None,
            ctypes.byref(password_data) if include_password else None,
            ctypes.byref(item_ref),
        )

        password = None
        if status == 0 and include_password and password_data.value:
            try:
                password = ctypes.string_at(password_data, password_len.value)
            finally:
                sec.SecKeychainItemFreeContent(None, password_data)

        return status, password, item_ref if item_ref.value else None

    def _release_item(self, item_ref: ctypes.c_void_p | None) -> None:
        if not item_ref:
            return
        core = self._core_foundation()
        if core is None:
            return
        core.CFRelease(item_ref)

    def set_secret(self, provider: str, value: str) -> None:
        if not value:
            raise ValueError("credential value cannot be empty")
        sec = self._security()
        service = self.service.encode("utf-8")
        account = provider_account(provider).encode("utf-8")
        secret = value.encode("utf-8")
        status, _, item_ref = self._find_item(provider, include_password=False)

        try:
            if status == 0 and item_ref is not None:
                update_status = sec.SecKeychainItemModifyAttributesAndData(
                    item_ref,
                    None,
                    len(secret),
                    ctypes.c_char_p(secret),
                )
                if update_status != 0:
                    raise RuntimeError("failed to update credential in macOS Keychain")
                return

            # errSecItemNotFound = -25300
            if status != -25300:
                raise RuntimeError("failed to query macOS Keychain")
        finally:
            self._release_item(item_ref)

        add_status = sec.SecKeychainAddGenericPassword(
            None,
            len(service),
            service,
            len(account),
            account,
            len(secret),
            ctypes.c_char_p(secret),
            None,
        )
        if add_status != 0:
            raise RuntimeError("failed to write credential to macOS Keychain")

    def get_secret(self, provider: str) -> str | None:
        status, password, item_ref = self._find_item(provider, include_password=True)
        try:
            if status != 0 or password is None:
                return None
            value = password.decode("utf-8").strip()
            return value or None
        finally:
            self._release_item(item_ref)

    def delete_secret(self, provider: str) -> None:
        sec = self._security()
        status, _, item_ref = self._find_item(provider, include_password=False)
        try:
            if status == -25300:
                return
            if status != 0 or item_ref is None:
                raise RuntimeError("failed to query macOS Keychain")
            delete_status = sec.SecKeychainItemDelete(item_ref)
            if delete_status != 0:
                raise RuntimeError("failed to delete credential from macOS Keychain")
        finally:
            self._release_item(item_ref)

    def has_secret(self, provider: str) -> bool:
        status, _, item_ref = self._find_item(provider, include_password=False)
        try:
            return status == 0
        finally:
            self._release_item(item_ref)

    def status(self, provider: str) -> CredentialStatus:
        configured = self.has_secret(provider)
        return CredentialStatus(
            provider=provider,
            configured=configured,
            source=self.source_name if configured else "none",
        )


class EnvCredentialStore:
    """Developer fallback backed by process environment variables."""

    source_name = "env"

    def env_key(self, provider: str) -> str:
        normalized = provider.strip().lower()
        return PROVIDER_ENV_KEYS.get(normalized, f"{normalized.upper()}_API_KEY")

    def set_secret(self, provider: str, value: str) -> None:
        os.environ[self.env_key(provider)] = value

    def get_secret(self, provider: str) -> str | None:
        value = os.environ.get(self.env_key(provider), "")
        return value or None

    def delete_secret(self, provider: str) -> None:
        os.environ.pop(self.env_key(provider), None)

    def has_secret(self, provider: str) -> bool:
        return self.get_secret(provider) is not None

    def status(self, provider: str) -> CredentialStatus:
        configured = self.has_secret(provider)
        return CredentialStatus(
            provider=provider,
            configured=configured,
            source=self.source_name if configured else "none",
        )


class MemoryCredentialStore:
    """In-memory credential store for tests."""

    source_name = "memory"

    def __init__(self, initial: dict[str, str] | None = None):
        self._values = {k.lower(): v for k, v in (initial or {}).items()}

    def set_secret(self, provider: str, value: str) -> None:
        self._values[provider.strip().lower()] = value

    def get_secret(self, provider: str) -> str | None:
        return self._values.get(provider.strip().lower()) or None

    def delete_secret(self, provider: str) -> None:
        self._values.pop(provider.strip().lower(), None)

    def has_secret(self, provider: str) -> bool:
        return self.get_secret(provider) is not None

    def status(self, provider: str) -> CredentialStatus:
        configured = self.has_secret(provider)
        return CredentialStatus(
            provider=provider,
            configured=configured,
            source=self.source_name if configured else "none",
        )


class ChainedCredentialStore:
    """Layered store: reads walk primary then fallbacks; writes go to the
    persistent write_store (so `oram credentials set` actually survives the
    process); deletes sweep every layer."""

    source_name = "chained"

    def __init__(
        self,
        primary: CredentialStore,
        fallbacks: list[CredentialStore] | None = None,
        write_store: CredentialStore | None = None,
    ):
        self.primary = primary
        self.fallbacks = fallbacks or []
        self.write_store = write_store or primary

    def _stores(self) -> list[CredentialStore]:
        return [self.primary, *self.fallbacks]

    def set_secret(self, provider: str, value: str) -> None:
        self.write_store.set_secret(provider, value)

    def get_secret(self, provider: str) -> str | None:
        for store in self._stores():
            try:
                value = store.get_secret(provider)
            except Exception:
                continue
            if value:
                return value
        return None

    def delete_secret(self, provider: str) -> None:
        errors: list[Exception] = []
        for store in {id(s): s for s in [*self._stores(), self.write_store]}.values():
            try:
                store.delete_secret(provider)
            except Exception as exc:  # keep sweeping the other layers
                errors.append(exc)
        if errors:
            raise errors[0]

    def has_secret(self, provider: str) -> bool:
        return self.get_secret(provider) is not None

    def status(self, provider: str) -> CredentialStatus:
        for store in self._stores():
            try:
                if store.has_secret(provider):
                    return CredentialStatus(provider=provider, configured=True, source=store.source_name)
            except Exception:
                continue
        return CredentialStatus(provider=provider, configured=False, source="none")


def default_credential_store() -> CredentialStore:
    """Return the default local credential store.

    Environment variables override Keychain values so tests, CI, and explicit
    terminal sessions can force a provider key without mutating stored app
    credentials.
    """

    env_store = EnvCredentialStore()
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return env_store

    requested = os.environ.get("ORAM_CREDENTIAL_STORE", "").strip().lower()
    if requested == "env":
        return env_store
    if requested == "memory":
        return MemoryCredentialStore()

    keychain = MacOSKeychainCredentialStore()
    if keychain.is_supported:
        # env vars override reads (CI / explicit terminal sessions), but
        # writes persist to the Keychain so stored keys survive the process
        return ChainedCredentialStore(env_store, [keychain], write_store=keychain)
    return env_store


def resolve_provider_secret(provider: str, store: CredentialStore | None = None) -> str | None:
    """Resolve a provider secret without exposing where it was stored."""

    active_store = store or default_credential_store()
    return active_store.get_secret(provider)


def test_provider_credential(provider: str, store: CredentialStore | None = None) -> dict[str, Any]:
    """Test whether a provider credential is configured and usable without booting the runtime."""

    active_store = store or default_credential_store()
    status = active_store.status(provider)
    if not status.configured:
        return {"provider": provider, "configured": False, "status": "missing"}
    try:
        import httpx

        key = active_store.get_secret(provider)
        normalized = provider.strip().lower()
        if normalized == "elevenlabs":
            resp = httpx.get(
                "https://api.elevenlabs.io/v1/models",
                headers={"xi-api-key": key or ""},
                timeout=10.0,
            )
        elif normalized == "stability":
            resp = httpx.get(
                "https://api.stability.ai/v1/user/balance",
                headers={"Authorization": f"Bearer {key or ''}"},
                timeout=10.0,
            )
        else:
            return {"provider": provider, "configured": True, "status": "not_supported"}
        return {"provider": provider, "configured": True, "status": "ok" if resp.status_code < 400 else "failed"}
    except Exception:
        logger.warning("credential test failed", exc_info=True)
        return {
            "provider": provider,
            "configured": True,
            "status": "failed",
            "message": "credential test failed",
        }


test_provider_credential.__test__ = False  # type: ignore[attr-defined]
