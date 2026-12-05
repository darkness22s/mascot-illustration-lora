"""License policy for collected images.

Strict by design: a file is kept only if Wikimedia Commons reports a
machine-readable license code on the allowlist below AND reports no
restrictions (e.g. "trademarked", "personality rights" templates).
Anything unknown, non-commercial (NC), no-derivatives (ND), GFDL-only or
fair-use is rejected.
"""

from __future__ import annotations

from dataclasses import dataclass

# Public domain / CC0 / CC BY (attribution) — always allowed.
PERMISSIVE_CODES: frozenset[str] = frozenset(
    {
        "cc0",
        "pd",
        "pd-old",
        "pd-old-70",
        "pd-old-100",
        "pd-old-auto",
        "pd-art",
        "pd-self",
        "pd-user",
        "pd-us",
        "cc-by-1.0",
        "cc-by-2.0",
        "cc-by-2.5",
        "cc-by-3.0",
        "cc-by-4.0",
    }
)

# Share-alike variants. Allowed by default; disable with --no-share-alike
# if you want to avoid any share-alike obligation on the trained weights.
SHARE_ALIKE_CODES: frozenset[str] = frozenset(
    {
        "cc-by-sa-1.0",
        "cc-by-sa-2.0",
        "cc-by-sa-2.5",
        "cc-by-sa-3.0",
        "cc-by-sa-4.0",
    }
)


@dataclass(frozen=True)
class LicenseDecision:
    allowed: bool
    reason: str
    code: str


def normalize_code(raw: str | None) -> str:
    return (raw or "").strip().lower().replace("_", "-").replace(" ", "-")


def check_license(
    license_code: str | None,
    restrictions: str | None = "",
    allow_share_alike: bool = True,
) -> LicenseDecision:
    code = normalize_code(license_code)
    if not code:
        return LicenseDecision(False, "missing-license", "")
    allowed_codes = PERMISSIVE_CODES | (SHARE_ALIKE_CODES if allow_share_alike else frozenset())
    if code not in allowed_codes:
        return LicenseDecision(False, "license-not-allowlisted", code)
    if (restrictions or "").strip():
        return LicenseDecision(False, "has-restrictions", code)
    return LicenseDecision(True, "ok", code)
