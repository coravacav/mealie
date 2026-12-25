"""Decides when two shared links are the same link."""

import hashlib
from urllib.parse import unquote_plus, urlsplit, urlunsplit

DEFAULT_PORTS = {"http": 80, "https": 443}

TRACKING_PREFIXES = ("utm_", "hsa_", "mtm_", "pk_", "matomo_")

TRACKING_PARAMETERS = frozenset(
    {
        "__hsfp",
        "__hssc",
        "__hstc",
        "__s",
        "_branch_match_id",
        "_branch_referrer",
        "_ga",
        "_gl",
        "_hsenc",
        "_hsmi",
        "dclid",
        "epik",
        "fbclid",
        "gad_source",
        "gbraid",
        "gclid",
        "gclsrc",
        "igsh",
        "igshid",
        "li_fat_id",
        "mc_cid",
        "mc_eid",
        "mibextid",
        "mkt_tok",
        "msclkid",
        "oly_anon_id",
        "oly_enc_id",
        "rdt_cid",
        "srsltid",
        "ttclid",
        "twclid",
        "vero_id",
        "wbraid",
        "wickedid",
        "yclid",
    }
)
"""Parameters that mean tracking on any site"""

SITE_TRACKING_PARAMETERS = {
    "facebook.com": frozenset(
        {"__cft__", "__tn__", "eav", "extid", "fs", "paipv", "rdid", "ref", "refsrc", "sfnsn", "share_url"}
    ),
    "pinterest.com": frozenset({"invite_code", "sender", "sfo"}),
    "reddit.com": frozenset({"rdt", "share_id"}),
    "tiktok.com": frozenset(
        {
            "_d",
            "_r",
            "_t",
            "_svg",
            "checksum",
            "enable_checksum",
            "is_copy_url",
            "is_from_webapp",
            "preview_pb",
            "refer",
            "referer_url",
            "referer_video_id",
            "sec_uid",
            "sec_user_id",
            "sender_device",
            "sender_web_id",
            "share_app_id",
            "share_author_id",
            "share_iid",
            "share_item_id",
            "share_link_id",
            "sharer_language",
            "social_share_type",
            "social_sharing",
            "source",
            "timestamp",
            "tt_from",
            "u_code",
            "ug_btm",
            "ug_source",
            "ugbiz_name",
            "user_id",
            "web_id",
        }
    ),
    "twitter.com": frozenset({"ref_src", "ref_url", "s", "t"}),
    "x.com": frozenset({"ref_src", "ref_url", "s", "t"}),
    "youtu.be": frozenset({"feature", "pp", "si"}),
    "youtube.com": frozenset({"ab_channel", "feature", "pp", "si"}),
}
"""Parameters that mean tracking on one site, but can matter on another"""


def _is_tracking(parameter: str, host: str) -> bool:
    # Facebook sends `__cft__[0]=...`
    name = unquote_plus(parameter.split("=", 1)[0]).split("[", 1)[0].lower()
    if name in TRACKING_PARAMETERS or name.startswith(TRACKING_PREFIXES):
        return True

    return any(
        name in names for site, names in SITE_TRACKING_PARAMETERS.items() if host == site or host.endswith(f".{site}")
    )


def normalize_url(url: str) -> str:
    """
    Removes what does not change where an http(s) URL leads: the fragment, known tracking parameters,
    the case of the host, and a default port. Everything else stays as it is.
    """
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").rstrip(".")

    netloc = f"[{host}]" if ":" in host else host
    if parts.port is not None and parts.port != DEFAULT_PORTS.get(scheme):
        netloc = f"{netloc}:{parts.port}"
    if "@" in parts.netloc:
        netloc = f"{parts.netloc.rpartition('@')[0]}@{netloc}"

    query = "&".join(
        parameter for parameter in parts.query.split("&") if parameter and not _is_tracking(parameter, host)
    )
    return urlunsplit((scheme, netloc, parts.path or "/", query, ""))


def hash_url(url: str) -> str:
    """Equal for two URLs that are the same link."""
    return hashlib.sha256(normalize_url(url).encode("utf-8", errors="surrogatepass")).hexdigest()
