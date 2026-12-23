import io
import json
import unittest
from unittest.mock import patch

from src.apilayer_geo import (
    get_country_metadata,
    lookup_apilayer_geolocation,
    lookup_ipstack_geolocation,
    validate_within_country_bounds,
)


class GeoSourceTests(unittest.TestCase):
    def test_offline_profile_has_no_invented_ip_location(self):
        context = lookup_apilayer_geolocation("8.8.8.8", country_code="IN")
        record = context["freegeoip"]
        self.assertEqual(record["ip"], "")
        self.assertEqual(record["city"], "")
        self.assertIsNone(record["latitude"])
        self.assertIsNone(record["longitude"])
        self.assertFalse(context["within_country_bounds"])
        self.assertIn("no IP lookup", context["source"])

    def test_unknown_country_does_not_fall_back_to_india(self):
        self.assertEqual(get_country_metadata("ZZ"), {})
        self.assertFalse(validate_within_country_bounds(13, 80, "ZZ")[0])

    @patch("src.apilayer_geo.urllib.request.urlopen")
    def test_ipstack_maps_provider_fields(self, open_url):
        fixture = {
            "ip": "8.8.8.8", "country_code": "US", "country_name": "United States",
            "city": "Example city", "region_code": "CA", "region_name": "California",
            "zip": "00000", "latitude": 37.0, "longitude": -122.0,
            "time_zone": {"id": "America/Los_Angeles"},
        }
        open_url.return_value = io.BytesIO(json.dumps(fixture).encode())
        context = lookup_ipstack_geolocation("8.8.8.8", "test-key")
        self.assertEqual(context["freegeoip"]["city"], "Example city")
        self.assertEqual(context["freegeoip"]["time_zone"], "America/Los_Angeles")
        self.assertEqual(context["country"]["alpha2"], "US")
        self.assertIn("IPstack", context["source"])
        self.assertTrue(open_url.call_args.args[0].startswith("https://api.apilayer.net/ipstack/8.8.8.8?"))

    @patch("src.apilayer_geo.urllib.request.urlopen")
    def test_provider_error_never_becomes_a_location(self, open_url):
        open_url.return_value = io.BytesIO(b'{"error":{"code":104}}')
        with self.assertRaisesRegex(ValueError, "IPstack returned an error"):
            lookup_ipstack_geolocation("8.8.8.8", "test-key")
        with self.assertRaisesRegex(ValueError, "public IP"):
            lookup_ipstack_geolocation("127.0.0.1", "test-key")
        with self.assertRaisesRegex(ValueError, "not configured"):
            lookup_ipstack_geolocation("8.8.8.8", "")


if __name__ == "__main__":
    unittest.main()
