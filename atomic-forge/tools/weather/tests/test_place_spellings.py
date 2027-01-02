from unittest.mock import MagicMock

import pytest

from tool.weather import WeatherTool, WeatherToolInputSchema

PLACE = {"name": "Somewhere", "country": "Some Country", "latitude": 1.0, "longitude": 2.0}


def tool_with_places(known):
    """Serve the forecast, and a place only for the (name, countryCode) pairs in `known`."""
    tool = WeatherTool()
    lookups = []

    def get(url, params, timeout):
        response = MagicMock()
        if url == tool.forecast_url:
            response.json.return_value = {"timezone": "UTC", "current": {"time": "2026-01-01T00:00"}, "daily": {}}
        else:
            lookups.append((params["name"], params.get("countryCode")))
            response.json.return_value = {"results": [PLACE]} if lookups[-1] in known else {}
        return response

    tool._session = MagicMock()
    tool._session.get.side_effect = get
    return tool, lookups


@pytest.mark.parametrize(
    ("location", "country_code", "respelled"),
    [
        ("London, UK", None, ("London", "GB")),
        ("London,u.k.", None, ("London", "GB")),
        ("London, UK", "gb", ("London", "GB")),
        ("Austin, USA", None, ("Austin", "US")),
        ("Paris, Texas, U.S.A.", None, ("Paris, Texas", "US")),
        ("Amsterdam, Netherlands", None, ("Amsterdam", "NL")),
        ("Washington, DC", None, ("Washington, D.C.", None)),
        ("washington dc", None, ("Washington, D.C.", None)),
        ("Washington, DC, USA", None, ("Washington, D.C.", "US")),
    ],
)
def test_unmatched_spelling_is_looked_up_again(location, country_code, respelled):
    tool, lookups = tool_with_places({respelled})

    result = tool.run(WeatherToolInputSchema(location=location, country_code=country_code))

    assert result.error is None
    assert result.location_name == "Somewhere"
    assert lookups == [(location, country_code and country_code.upper()), respelled]


def test_matched_spelling_is_looked_up_once():
    tool, lookups = tool_with_places({("London, UK", None), ("London", "GB")})

    assert tool.run(WeatherToolInputSchema(location="London, UK")).error is None
    assert lookups == [("London, UK", None)]


@pytest.mark.parametrize(
    ("location", "country_code"),
    [
        ("Atlantis", None),
        ("UK", None),
        (", UK", None),
        ("London, UK", "CA"),
        ("Springfield, Nowhere", None),
        ("Lima, America", None),
    ],
)
def test_other_unknown_places_are_not_looked_up_again(location, country_code):
    tool, lookups = tool_with_places(set())

    result = tool.run(WeatherToolInputSchema(location=location, country_code=country_code))

    assert result.error == f"Location '{location}' not found."
    assert lookups == [(location, country_code)]


def test_error_names_the_original_location():
    tool, lookups = tool_with_places(set())

    assert tool.run(WeatherToolInputSchema(location="Atlantis, UK")).error == "Location 'Atlantis, UK' not found."
    assert lookups == [("Atlantis, UK", None), ("Atlantis", "GB")]
