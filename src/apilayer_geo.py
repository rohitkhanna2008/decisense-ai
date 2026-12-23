"""
DeciSense AI - APILayer Geolocation & Country Context Integration
Combines schemas and datasets from:
  - apilayer/geolocationapi (data/countries.json + /api/countries & /api/geolocate schema)
  - apilayer/freegeoip (responseRecord JSON/CSV schema)
"""

from functools import lru_cache
import json
import ipaddress
import csv
import io
import math
import os
import urllib.error
import urllib.parse
import urllib.request

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
)
APILAYER_COUNTRIES_PATH = os.path.join(DATA_DIR, "apilayer_countries.json")

@lru_cache(maxsize=2)
def load_apilayer_countries(filepath=APILAYER_COUNTRIES_PATH):
    """Load the bundled APILayer geolocationapi country snapshot."""
    if not os.path.exists(filepath):
        return {}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def list_country_codes(filepath=APILAYER_COUNTRIES_PATH):
    """Returns sorted ISO alpha-2 country codes from apilayer/geolocationapi."""
    countries = load_apilayer_countries(filepath)
    return sorted(countries.keys())


def get_country_metadata(country_code="IN", filepath=APILAYER_COUNTRIES_PATH):
    """
    Returns country metadata matching apilayer/geolocationapi /api/countries/{country_code}.
    Returns an empty mapping for unknown or unavailable country codes.
    """
    code = str(country_code or "IN").strip().upper()
    countries = load_apilayer_countries(filepath)
    if code in countries:
        return countries[code]
    return {}


def validate_within_country_bounds(lat, lon, country_code="IN"):
    """
    Validates coordinates against apilayer/geolocationapi country geo.bounds.
    """
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return False, "Coordinates must be numeric."

    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        return False, "Coordinates must be finite."

    meta = get_country_metadata(country_code)
    if not meta:
        return False, f"Unknown country code: {country_code}."
    bounds = (meta.get("geo") or {}).get("bounds") or {}
    sw = bounds.get("southwest") or {}
    ne = bounds.get("northeast") or {}

    if not all(k in sw and k in ne for k in ("lat", "lng")):
        return False, f"No bounding box defined for {meta.get('alpha2', country_code)}."

    min_lat, max_lat = float(sw["lat"]), float(ne["lat"])
    min_lon, max_lon = float(sw["lng"]), float(ne["lng"])
    inside = (min_lat <= lat_f <= max_lat) and (min_lon <= lon_f <= max_lon)
    name = meta.get("name", country_code)
    if inside:
        return True, f"Within {name} bounds ([{min_lat:.2f}, {max_lat:.2f}], [{min_lon:.2f}, {max_lon:.2f}])."
    return False, f"Outside {name} bounds ([{min_lat:.2f}, {max_lat:.2f}], [{min_lon:.2f}, {max_lon:.2f}])."


def build_freegeoip_record(
    ip="",
    country_code="IN",
    country_name=None,
    region_code="",
    region_name="",
    city="",
    zip_code="",
    time_zone="",
    latitude=None,
    longitude=None,
    metro_code=0,
):
    """
    Builds a dict conforming to apilayer/freegeoip's responseRecord JSON schema.
    """
    meta = get_country_metadata(country_code)
    geo = meta.get("geo") or {}
    resolved_code = str(meta.get("alpha2") or country_code or "IN").upper()
    resolved_name = country_name or meta.get("name", "")

    def coordinate(value):
        try:
            value = float(value)
            return value if math.isfinite(value) else None
        except (ValueError, TypeError):
            return None

    lat_val = coordinate(latitude)
    lon_val = coordinate(longitude)
    return {
        "ip": str(ip or ""),
        "country_code": resolved_code,
        "country_name": resolved_name,
        "region_code": str(region_code or ""),
        "region_name": str(region_name or ""),
        "city": str(city or ""),
        "zip_code": str(zip_code or ""),
        "time_zone": str(time_zone or ""),
        "latitude": lat_val,
        "longitude": lon_val,
        "metro_code": int(metro_code or 0),
    }


def format_freegeoip_csv(record):
    """Formats a responseRecord in apilayer/freegeoip CSV field order."""
    cols = [
        "ip",
        "country_code",
        "country_name",
        "region_code",
        "region_name",
        "city",
        "zip_code",
        "time_zone",
        "latitude",
        "longitude",
        "metro_code",
    ]
    output = io.StringIO()
    csv.writer(output, lineterminator="").writerow([record.get(c, "") for c in cols])
    return output.getvalue()


def lookup_apilayer_geolocation(
    ip_or_host="",
    country_code="IN",
    allow_network=False,
    timeout=2.0,
):
    """
    Resolves geolocation using an optional configured apilayer/freegeoip server
    (DECISENSE_FREEGEOIP_URL) and enriches with apilayer/geolocationapi country values.
    Always falls back cleanly to local apilayer/geolocationapi data.
    """
    freegeoip_record = None
    source = "APILayer country snapshot; no IP lookup"

    host = str(ip_or_host or "").strip()
    endpoint_base = os.environ.get("DECISENSE_FREEGEOIP_URL", "").strip().rstrip("/")

    if allow_network and host and endpoint_base:
        safe_host = urllib.parse.quote(host, safe=".:")
        url = f"{endpoint_base}/json/{safe_host}"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if isinstance(payload, dict) and payload.get("country_code"):
                freegeoip_record = build_freegeoip_record(
                    ip=payload.get("ip", host),
                    country_code=payload.get("country_code", country_code),
                    country_name=payload.get("country_name"),
                    region_code=payload.get("region_code", ""),
                    region_name=payload.get("region_name", ""),
                    city=payload.get("city", ""),
                    zip_code=payload.get("zip_code", ""),
                    time_zone=payload.get("time_zone", ""),
                    latitude=payload.get("latitude"),
                    longitude=payload.get("longitude"),
                    metro_code=payload.get("metro_code", 0),
                )
                source = f"apilayer/freegeoip ({endpoint_base})"
        except Exception:
            freegeoip_record = None

    if freegeoip_record is None:
        freegeoip_record = build_freegeoip_record(
            ip="",
            country_code=country_code,
        )

    return _context_for_record(freegeoip_record, source)


def _context_for_record(freegeoip_record, source):
    country_meta = get_country_metadata(freegeoip_record["country_code"])
    geo = country_meta.get("geo") or {}
    bounds = geo.get("bounds") or {}
    within_bounds, bounds_msg = validate_within_country_bounds(
        freegeoip_record["latitude"],
        freegeoip_record["longitude"],
        freegeoip_record["country_code"],
    )

    return {
        "source": source,
        "freegeoip": freegeoip_record,
        "freegeoip_csv": format_freegeoip_csv(freegeoip_record),
        "country": {
            "alpha2": country_meta.get("alpha2", freegeoip_record["country_code"]),
            "alpha3": country_meta.get("alpha3", ""),
            "name": country_meta.get("name", freegeoip_record["country_name"]),
            "continent": country_meta.get("continent", ""),
            "region": country_meta.get("region", ""),
            "subregion": country_meta.get("subregion", ""),
            "world_region": country_meta.get("world_region", ""),
            "calling_code": f"+{country_meta['country_code']}" if country_meta.get("country_code") else "",
            "currency_code": country_meta.get("currency_code", ""),
            "languages_official": country_meta.get("languages_official", []),
            "start_of_week": country_meta.get("start_of_week", ""),
            "centroid_lat": geo.get("latitude"),
            "centroid_lon": geo.get("longitude"),
            "bounds": bounds,
        },
        "within_country_bounds": within_bounds,
        "bounds_message": bounds_msg,
    }

def lookup_ipstack_geolocation(ip_address, access_key, timeout=5.0):
    """Look up an explicitly supplied public IP using the APILayer IPstack gateway."""
    try:
        address = ipaddress.ip_address(str(ip_address).strip())
    except ValueError:
        raise ValueError("Enter a valid public IPv4 or IPv6 address.") from None
    if not address.is_global:
        raise ValueError("IPstack lookup requires a public IP address.")
    if not access_key:
        raise ValueError("APILAYER_IPAPI_KEY is not configured.")
    query = urllib.parse.urlencode({"access_key": access_key})
    url = f"https://api.apilayer.net/ipstack/{address}?{query}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        reason = {401: "Check the API key.", 403: "Check IPstack plan access.",
                  429: "The request limit was reached."}.get(exc.code, "Try again later.")
        raise ValueError(f"IPstack returned HTTP {exc.code}. {reason}") from None
    except Exception:
        # Avoid exposing request URLs, which contain the access key.
        raise ValueError("IPstack request failed. Check the key, quota and network.") from None
    if not isinstance(payload, dict) or payload.get("error") or payload.get("success") is False:
        error = payload.get("error") if isinstance(payload, dict) else None
        code = error.get("code") if isinstance(error, dict) else None
        reason = {101: "Check the API key.", 104: "The request limit was reached."}.get(code, "Check the key and quota.")
        raise ValueError(f"IPstack returned an error. {reason}")
    code = str(payload.get("country_code") or "").upper()
    if code not in load_apilayer_countries():
        raise ValueError("IPstack returned no supported country code.")
    tz = payload.get("time_zone") or {}
    record = build_freegeoip_record(
        ip=payload.get("ip") or str(address), country_code=code,
        country_name=payload.get("country_name"),
        region_code=payload.get("region_code"), region_name=payload.get("region_name"),
        city=payload.get("city"), zip_code=payload.get("zip"),
        time_zone=tz.get("id", "") if isinstance(tz, dict) else str(tz),
        latitude=payload.get("latitude"), longitude=payload.get("longitude"),
    )
    return _context_for_record(record, "APILayer IPstack (IP estimate)")
