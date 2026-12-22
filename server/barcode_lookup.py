from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

USER_AGENT = "XRSpatialScanner/1.0 (DeterministicBarcodeLookup)"
CACHE_TTL_SEC = 7 * 24 * 3600

KNOWN_OFFICIAL_MANUALS: dict[str, dict[str, str]] = {
    "711719541080": {
        "title": "Sony PS5 DualSense Wireless Controller (CFI-ZCT1W)",
        "brand": "Sony PlayStation",
        "model": "CFI-ZCT1W",
        "manualUrl": "https://www.playstation.com/en-us/support/hardware/dualsense-wireless-controller/",
        "modelId": "dualsense",
    },
    "0711719541080": {
        "title": "Sony PS5 DualSense Wireless Controller (CFI-ZCT1W)",
        "brand": "Sony PlayStation",
        "model": "CFI-ZCT1W",
        "manualUrl": "https://www.playstation.com/en-us/support/hardware/dualsense-wireless-controller/",
        "modelId": "dualsense",
    },
}


def validate_gtin_check_digit(code: str) -> bool:
    """Validate Mod-10 check digit for EAN-8, UPC-A (12), EAN-13, and GTIN-14."""
    if not code.isdigit() or len(code) not in (8, 12, 13, 14):
        return False
    digits = [int(ch) for ch in code]
    check = digits[-1]
    body = digits[:-1]
    total = 0
    for idx, d in enumerate(reversed(body)):
        total += d * (3 if idx % 2 == 0 else 1)
    expected = (10 - (total % 10)) % 10
    return check == expected


def normalize_barcode(raw_code: str) -> tuple[str, str | None]:
    cleaned = raw_code.strip()
    if re.match(r"^https?://", cleaned, re.IGNORECASE):
        # Extract GTIN from GS1 Digital Link URLs like https://id.gs1.org/01/0711719541080
        m = re.search(r"/01/(\d{8,14})(?:[/?#]|$)", cleaned)
        if m and validate_gtin_check_digit(m.group(1)):
            return m.group(1), cleaned
        return cleaned, cleaned
    digits_only = re.sub(r"[\s-]+", "", cleaned)
    if digits_only.isdigit():
        return digits_only, None
    return cleaned, None


def _http_get_json(url: str, timeout: float = 5.0) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _lookup_upcitemdb(code: str) -> dict[str, Any] | None:
    data = _http_get_json(f"https://api.upcitemdb.com/prod/trial/lookup?upc={urllib.parse.quote(code)}")
    if not data:
        return None
    items = data.get("items") or []
    if not items:
        return None
    it = items[0]
    title = (it.get("title") or "").strip()
    if not title:
        return None
    images = [u for u in (it.get("images") or []) if isinstance(u, str) and u.startswith("http")]
    return {
        "found": True,
        "source": "upcitemdb",
        "title": title,
        "brand": (it.get("brand") or "").strip() or None,
        "model": (it.get("model") or it.get("mpn") or "").strip() or None,
        "category": (it.get("category") or "").strip() or None,
        "description": (it.get("description") or "").strip()[:280] or None,
        "imageUrl": images[0] if images else None,
        "upc": it.get("upc") or None,
        "ean": it.get("ean") or None,
    }


def _lookup_openlibrary(code: str) -> dict[str, Any] | None:
    if not (code.isdigit() and len(code) == 13 and code.startswith(("978", "979"))):
        return None
    key = f"ISBN:{code}"
    url = f"https://openlibrary.org/api/books?bibkeys={key}&format=json&jscmd=data"
    data = _http_get_json(url)
    if not data or key not in data:
        return None
    book = data[key]
    title = (book.get("title") or "").strip()
    if not title:
        return None
    authors = [a.get("name") for a in (book.get("authors") or []) if isinstance(a, dict) and a.get("name")]
    publishers = [p.get("name") for p in (book.get("publishers") or []) if isinstance(p, dict) and p.get("name")]
    cover = book.get("cover") or {}
    return {
        "found": True,
        "source": "openlibrary",
        "title": title,
        "brand": ", ".join(authors or publishers) or None,
        "model": f"ISBN {code}",
        "category": "Book",
        "description": (book.get("subtitle") or "").strip() or None,
        "imageUrl": cover.get("medium") or cover.get("large") or None,
        "productUrl": book.get("url") or None,
    }


def _lookup_openfacts(code: str, domain: str, source_name: str) -> dict[str, Any] | None:
    data = _http_get_json(f"https://{domain}/api/v2/product/{urllib.parse.quote(code)}.json")
    if not data or data.get("status") != 1:
        return None
    prod = data.get("product") or {}
    title = (prod.get("product_name") or prod.get("generic_name") or "").strip()
    if not title:
        return None
    return {
        "found": True,
        "source": source_name,
        "title": title,
        "brand": (prod.get("brands") or "").strip() or None,
        "model": (prod.get("quantity") or "").strip() or None,
        "category": (prod.get("categories") or "").split(",")[0].strip() or None,
        "description": None,
        "imageUrl": prod.get("image_front_small_url") or prod.get("image_url") or None,
        "productUrl": f"https://{domain}/product/{code}",
    }


def _fetch_qr_url_title(url: str) -> str | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" not in ctype:
                return None
            chunk = resp.read(32768).decode("utf-8", errors="replace")
        m = re.search(r"<title[^>]*>(.*?)</title>", chunk, re.IGNORECASE | re.DOTALL)
        if not m:
            return None
        title = re.sub(r"\s+", " ", m.group(1)).strip()
        return title[:120] if title else None
    except Exception:
        return None


def _build_manual_search_url(title: str | None, brand: str | None, model: str | None, code: str) -> str:
    parts = [p for p in (brand, model, title) if p]
    query_core = " ".join(parts[:2]) if parts else code
    q = f"{query_core} official manual OR datasheet filetype:pdf"
    return f"https://www.google.com/search?q={urllib.parse.quote_plus(q)}"


def _load_cache(cache_path: Path) -> dict[str, Any]:
    if not cache_path.is_file():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache_path: Path, data: dict[str, Any]) -> None:
    try:
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(cache_path)
    except Exception:
        pass


def lookup_barcode_deterministic(
    raw_code: str,
    barcode_format: str = "unknown",
    catalog_items: list[dict[str, Any]] | None = None,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    code, qr_url = normalize_barcode(raw_code)
    if not code:
        return {"found": False, "code": "", "format": barcode_format, "error": "Empty barcode"}

    is_gtin = code.isdigit() and len(code) in (8, 12, 13, 14)
    gtin_valid = validate_gtin_check_digit(code) if is_gtin else None

    # 1. Exact local catalog match (instant, deterministic)
    catalog_match: dict[str, Any] | None = None
    if catalog_items:
        code_variants = {code}
        if code.isdigit() and len(code) == 12:
            code_variants.add("0" + code)
        elif code.isdigit() and len(code) == 13 and code.startswith("0"):
            code_variants.add(code[1:])
        for item in reversed(catalog_items):
            item_code = str(item.get("barcode") or "").strip()
            if item_code and item_code in code_variants:
                catalog_match = {
                    "id": item.get("id"),
                    "name": item.get("name"),
                    "modelId": item.get("modelId"),
                    "hasGlb": bool(item.get("modelGlbFile") or item.get("previewGlbFile")),
                }
                break

    # 2. QR direct URL (not a GTIN)
    if qr_url and not is_gtin:
        page_title = _fetch_qr_url_title(qr_url)
        host = urllib.parse.urlparse(qr_url).netloc or "QR Link"
        return {
            "found": True,
            "source": "qr_url",
            "code": code,
            "format": barcode_format or "qr_code",
            "gtinValid": None,
            "title": page_title or host,
            "brand": host,
            "model": None,
            "category": "QR Product / Manual Link",
            "description": qr_url,
            "manualUrl": qr_url,
            "productUrl": qr_url,
            "catalogMatch": catalog_match,
        }

    # 3. Local disk cache hit
    cache = _load_cache(cache_path) if cache_path else {}
    now = int(time.time())
    cached = cache.get(code)
    if isinstance(cached, dict) and (now - int(cached.get("cachedAt", 0))) < CACHE_TTL_SEC:
        res = dict(cached)
        res["format"] = barcode_format or res.get("format", "unknown")
        res["catalogMatch"] = catalog_match
        res["fromCache"] = True
        return res

    # 4. Deterministic external lookup cascade in parallel
    hit: dict[str, Any] | None = None
    if is_gtin and gtin_valid is False:
        return {
            "found": False,
            "source": "invalid_checksum",
            "code": code,
            "format": barcode_format,
            "gtinValid": False,
            "title": None,
            "manualUrl": _build_manual_search_url(None, None, None, code),
            "catalogMatch": catalog_match,
            "error": "GTIN check digit mismatch (likely partial/blurry scan)",
        }

    if code.isdigit():
        with ThreadPoolExecutor(max_workers=4) as pool:
            f_isbn = pool.submit(_lookup_openlibrary, code)
            f_upc = pool.submit(_lookup_upcitemdb, code)
            f_opf = pool.submit(_lookup_openfacts, code, "world.openproductsfacts.org", "openproductsfacts")
            f_off = pool.submit(_lookup_openfacts, code, "world.openfoodfacts.org", "openfoodfacts")
            for fut in (f_isbn, f_upc, f_opf, f_off):
                cand = fut.result()
                if cand and cand.get("found"):
                    hit = cand
                    break

    known = KNOWN_OFFICIAL_MANUALS.get(code)
    if hit is None and known is not None:
        hit = {
            "found": True,
            "source": "known_oem_registry",
            "title": known["title"],
            "brand": known["brand"],
            "model": known["model"],
            "category": "Hardware",
            "manualUrl": known["manualUrl"],
            "modelId": known.get("modelId"),
        }
    elif hit is not None and known is not None:
        hit.setdefault("manualUrl", known["manualUrl"])
        hit.setdefault("modelId", known.get("modelId"))
        if known.get("model"):
            hit["model"] = known["model"]

    if hit is None:
        result = {
            "found": False,
            "source": "none",
            "code": code,
            "format": barcode_format,
            "gtinValid": gtin_valid,
            "title": None,
            "brand": None,
            "model": None,
            "category": None,
            "manualUrl": qr_url or _build_manual_search_url(None, None, None, code),
            "productUrl": qr_url,
            "catalogMatch": catalog_match,
        }
        return result

    manual_url = (
        hit.get("manualUrl")
        or qr_url
        or _build_manual_search_url(hit.get("title"), hit.get("brand"), hit.get("model"), code)
    )
    result = {
        **hit,
        "code": code,
        "format": barcode_format,
        "gtinValid": gtin_valid,
        "manualUrl": manual_url,
        "productUrl": hit.get("productUrl") or qr_url,
        "catalogMatch": catalog_match,
        "cachedAt": now,
    }
    if cache_path:
        cache[code] = result
        _save_cache(cache_path, cache)
    return result
