import asyncio
import copy
import errno
import json
import logging
import os
import socket
import sys
import traceback
from contextlib import asynccontextmanager
from typing import AsyncIterator, Awaitable, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union
from unittest.mock import AsyncMock, patch

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from pydantic import SecretStr, ValidationError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tool.serpapi_search import (  # noqa: E402
    SIGNUP_URL,
    SerpApiJob,
    SerpApiPlace,
    SerpApiProduct,
    SerpApiSearchTool,
    SerpApiSearchToolConfig,
    SerpApiSearchToolInputSchema,
    SerpApiSearchToolOutputSchema,
)

Query = Dict[str, str]
Responder = Callable[[Query], Union[web.Response, Awaitable[web.Response]]]

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DUMMY_KEY = "custom0dummy0secret0key0123456789"  # a configured key in a custom format
CANONICAL_KEY = "0123456789abcdef" * 4  # a key in SerpApi's own format (64 hex characters)
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


def load(engine: str) -> Dict[str, object]:
    with open(os.path.join(DATA_DIR, f"{engine}.json"), encoding="utf-8") as handle:
        return json.load(handle)


MAPS = load("google_maps")
SHOPPING = load("google_shopping")
JOBS = load("google_jobs")
PLACE = load("google_maps_place")
NO_RESULTS = {"search_metadata": {"status": "Success"}, "error": "Google hasn't returned any results for this query."}


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> Iterator[List[str]]:
    """Keep the suite offline: resolving or connecting to anything but loopback fails, and the test fails with it."""
    attempts: List[str] = []
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def resolve_loopback_only(host: Union[bytes, str, None], port: object, *args: int, **kwargs: int) -> Sequence[Tuple]:
        if host not in LOOPBACK_HOSTS:
            attempts.append(str(host))
            raise socket.gaierror("network access is disabled in these tests")
        return real_getaddrinfo(host, port, *args, **kwargs)

    def blocked(address: object) -> bool:
        if isinstance(address, tuple) and address[0] not in LOOPBACK_HOSTS:
            attempts.append(str(address[0]))
            return True
        return False

    def connect_loopback_only(sock: socket.socket, address: object) -> None:
        if blocked(address):
            raise OSError("network access is disabled in these tests")
        real_connect(sock, address)

    def connect_ex_loopback_only(sock: socket.socket, address: object) -> int:
        return errno.ECONNREFUSED if blocked(address) else real_connect_ex(sock, address)

    monkeypatch.setattr(socket, "getaddrinfo", resolve_loopback_only)
    monkeypatch.setattr(socket.socket, "connect", connect_loopback_only)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex_loopback_only)
    yield attempts
    assert attempts == []


#####################
# FAKE SERPAPI HOST #
#####################
def json_response(payload: object, status: int = 200, headers: Optional[Dict[str, str]] = None) -> web.Response:
    return web.json_response(payload, status=status, headers=headers)


@asynccontextmanager
async def fake_serpapi(responder: Responder) -> AsyncIterator[Tuple[str, List[Query]]]:
    """Serve /search.json locally; yield the base URL and the query parameters of every request received."""
    seen: List[Query] = []

    async def handler(request: web.Request) -> web.Response:
        query = dict(request.query)
        seen.append(query)
        response = responder(query)
        return await response if asyncio.iscoroutine(response) else response  # type: ignore[return-value]

    app = web.Application()
    app.router.add_get("/search.json", handler)
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        yield str(server.make_url("")).rstrip("/"), seen
    finally:
        await server.close()


def make_tool(base_url: str = "http://127.0.0.1:9", api_key: str = DUMMY_KEY, **config: object) -> SerpApiSearchTool:
    return SerpApiSearchTool(SerpApiSearchToolConfig(api_key=SecretStr(api_key), base_url=base_url, **config))


def params(engine: str = "google_maps", queries: Optional[List[str]] = None, **extra: object) -> SerpApiSearchToolInputSchema:
    return SerpApiSearchToolInputSchema(queries=queries or ["coffee"], engine=engine, **extra)


async def search(responder: Responder, engine: str = "google_maps", **kwargs: object) -> Tuple[object, List[Query]]:
    config = kwargs.pop("config", {})
    async with fake_serpapi(responder) as (base_url, seen):
        output = await make_tool(base_url, **config).run_async(params(engine, **kwargs))  # type: ignore[arg-type]
    return output, seen


async def failure(responder: Responder, engine: str = "google_maps", **kwargs: object) -> str:
    with pytest.raises(Exception) as info:
        await search(responder, engine, **kwargs)
    return str(info.value)


###########
# PARSING #
###########
def test_place_from_real_response() -> None:
    hit = MAPS["local_results"][0]
    place = make_tool()._to_item("google_maps", hit, "coffee")
    assert isinstance(place, SerpApiPlace)
    assert place.title == hit["title"]
    assert place.address == hit["address"]
    assert place.rating == hit["rating"] and place.reviews == hit["reviews"]
    assert place.latitude == hit["gps_coordinates"]["latitude"]
    assert place.longitude == hit["gps_coordinates"]["longitude"]
    assert place.opening_hours == hit["operating_hours"]
    assert place.type == hit["type"] and place.place_id == hit["place_id"]
    assert place.phone == hit.get("phone") and place.website == hit.get("website")


def test_product_from_real_response() -> None:
    hit = SHOPPING["shopping_results"][0]
    product = make_tool()._to_item("google_shopping", hit, "standing desk")
    assert isinstance(product, SerpApiProduct)
    assert product.title == hit["title"]
    assert product.price == hit["price"] and product.extracted_price == hit["extracted_price"]
    assert product.seller == hit["source"]
    assert product.link is not None and " " not in product.link and product.link.startswith("https://www.google.com/")


def test_job_from_real_response() -> None:
    hit = JOBS["jobs_results"][0]
    job = make_tool()._to_item("google_jobs", hit, "python developer")
    assert isinstance(job, SerpApiJob)
    assert job.title == hit["title"] and job.company == hit["company_name"]
    assert job.location == hit["location"] and job.via == hit["via"]
    assert job.posted_at == hit["detected_extensions"]["posted_at"]
    assert job.salary == hit["detected_extensions"].get("salary")
    assert [option.link for option in job.apply_options] == [option["link"] for option in hit["apply_options"]]


def test_max_description_chars_truncates_job_descriptions() -> None:
    hit = {"title": "Dev", "description": "Python and Go"}
    assert make_tool()._to_item("google_jobs", hit, "q").description == "Python and Go"
    assert make_tool(max_description_chars=6)._to_item("google_jobs", hit, "q").description == "Python"
    assert (
        make_tool(max_description_chars=2)._to_item("google_jobs", {"title": "Dev", "description": "  Go"}, "q").description
        is None
    )
    with pytest.raises(ValidationError):
        SerpApiSearchToolConfig(max_description_chars=0)


def test_work_from_home_flag() -> None:
    job = make_tool()._to_item("google_jobs", {"title": "Dev", "detected_extensions": {"work_from_home": True}}, "q")
    assert isinstance(job, SerpApiJob) and job.work_from_home is True
    job = make_tool()._to_item("google_jobs", {"title": "Dev", "detected_extensions": {"work_from_home": "yes"}}, "q")
    assert isinstance(job, SerpApiJob) and job.work_from_home is False


@pytest.mark.parametrize("engine", ["google_maps", "google_shopping", "google_jobs"])
@pytest.mark.parametrize("hit", [None, "text", 3, [], {}, {"title": ""}, {"title": 5}])
def test_results_without_a_title_are_skipped(engine: str, hit: object) -> None:
    assert make_tool()._to_item(engine, hit, "q") is None


def test_badly_typed_place_fields_are_left_empty() -> None:
    hit = {
        "title": "Cafe",
        "address": 5,
        "rating": "4.5",
        "reviews": True,
        "website": "javascript:alert(1)",
        "operating_hours": ["monday"],
        "gps_coordinates": "40,-74",
    }
    place = make_tool()._to_item("google_maps", hit, "q")
    assert isinstance(place, SerpApiPlace)
    assert (place.address, place.rating, place.reviews, place.website, place.opening_hours, place.latitude) == (
        None,
        None,
        None,
        None,
        None,
        None,
    )


def test_badly_typed_product_and_job_fields_are_left_empty() -> None:
    product = make_tool()._to_item("google_shopping", {"title": "Desk", "price": 10, "product_link": "ftp://x"}, "q")
    assert isinstance(product, SerpApiProduct) and product.price is None and product.link is None
    job = make_tool()._to_item(
        "google_jobs",
        {"title": "Dev", "detected_extensions": "x", "apply_options": ["x", {"title": "Bad"}, {"link": "https://a.com/j"}]},
        "q",
    )
    assert isinstance(job, SerpApiJob) and job.posted_at is None
    assert [(option.title, option.link) for option in job.apply_options] == [("https://a.com/j", "https://a.com/j")]


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://example.com/a b", "https://example.com/a%20b"),
        ("https://a@@example.org/a", None),
        ("https://a.com\\@b.com/a", None),
        ("https://user@example.org/a", "https://user@example.org/a"),
        ("https://example.com/100% off", "https://example.com/100%25%20off"),
        ("https://example.org/a%zz?q=%E2%82%AC", "https://example.org/a%25zz?q=%E2%82%AC"),
        ('https://example.org/a<b>"\\?rds=a|b', "https://example.org/a%3Cb%3E%22%5C?rds=a|b"),
        ("http://example.com", "http://example.com"),
        ("https://", None),
        ("mailto:a@b.com", None),
        ("https://exa\nmple.com", None),
        ("https://[::1", None),
        ("https://bad%20host/path", None),
        ("https://bad host/path", None),
        ("https://example.com:99999/a", None),
        ("https://example.com:no/a", None),
        ("https://example.com:0/a", None),
        ("https://example..com/a", None),
        ("https://[::1]:8080/a", "https://[::1]:8080/a"),
        ("https://münchen.de/a", "https://münchen.de/a"),
        ("https://192.0.2.1/job", "https://192.0.2.1/job"),
        ("https://www.google.com/search?q=👩‍💻", "https://www.google.com/search?q=👩‍💻"),
        ("https://example.com/a\x7fb", None),
        ("https://256.0.0.1/job", None),
        ("https://example.123/job", None),
        ("https://example.\u0661\u0662\u0663/job", None),
        ("https://" + "a." * 127 + "com/job", None),
        ("   ", None),
        ("", None),
        (None, None),
    ],
)
def test_url_check(url: object, expected: Optional[str]) -> None:
    assert SerpApiSearchTool._url(url) == expected


@pytest.mark.asyncio
async def test_query_text_cannot_override_request_parameters() -> None:
    _, seen = await search(lambda query: json_response(MAPS), queries=["coffee&api_key=other&engine=google"])
    assert seen[0]["q"] == "coffee&api_key=other&engine=google"
    assert seen[0]["api_key"] == DUMMY_KEY and seen[0]["engine"] == "google_maps"


def test_limits_at_the_edges_are_accepted() -> None:
    assert params(max_results_per_query=1).max_results_per_query == 1
    assert params(max_results_per_query=20).max_results_per_query == 20
    assert params(queries=["x" * 400], location="y" * 200).queries == ["x" * 400]


def test_input_schema_works_as_an_agent_tool() -> None:
    schema = SerpApiSearchToolInputSchema.model_json_schema()
    assert set(schema["required"]) == {"queries", "engine"}
    assert schema["properties"]["engine"]["enum"] == ["google_maps", "google_shopping", "google_jobs"]
    tool = make_tool()
    assert tool.tool_name and tool.tool_description


def test_build_params_for_each_engine() -> None:
    tool = make_tool(hl="de", gl="de", maps_zoom=12)
    assert tool._build_params("coffee", params("google_maps")) == {
        "engine": "google_maps",
        "q": "coffee",
        "hl": "de",
        "gl": "de",
        "type": "search",
        "source": "atomic-agents",
    }
    maps = tool._build_params("coffee", params("google_maps", location="Austin, Texas, United States"))
    assert maps["location"] == "Austin, Texas, United States" and maps["z"] == "12"
    jobs = tool._build_params("dev", params("google_jobs", location="Berlin, Germany"))
    assert jobs["location"] == "Berlin, Germany" and "z" not in jobs and "type" not in jobs
    assert "api_key" not in jobs


@pytest.mark.parametrize("engine", ["google_maps", "google_shopping", "google_jobs"])
def test_default_country_does_not_override_the_location(engine: str) -> None:
    assert "gl" not in make_tool()._build_params("dev", params(engine, location="Berlin, Germany"))
    assert make_tool()._build_params("dev", params(engine))["gl"] == "us"
    assert make_tool(gl="at")._build_params("dev", params(engine, location="Berlin, Germany"))["gl"] == "at"


@pytest.mark.parametrize(
    "fields",
    [
        {"queries": []},
        {"engine": "google"},
        {"max_results_per_query": 0},
        {"max_results_per_query": 21},
        {"queries": [""]},
        {"queries": ["   "]},
        {"location": "  "},
        {"queries": ["x" * 401]},
        {"location": "x" * 201},
    ],
)
def test_invalid_input_rejected(fields: Dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SerpApiSearchToolInputSchema(**{"queries": ["coffee"], "engine": "google_maps", **fields})


###############
# ROUND TRIPS #
###############
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine, payload, field, result_key",
    [
        ("google_maps", MAPS, "places", "local_results"),
        ("google_shopping", SHOPPING, "products", "shopping_results"),
        ("google_jobs", JOBS, "jobs", "jobs_results"),
    ],
)
async def test_round_trip_fills_only_the_engine_list(engine: str, payload: Dict, field: str, result_key: str) -> None:
    output, seen = await search(lambda query: json_response(payload), engine)
    assert isinstance(output, SerpApiSearchToolOutputSchema)
    assert [item.title for item in getattr(output, field)] == [hit["title"] for hit in payload[result_key]]
    for other in {"places", "products", "jobs"} - {field}:
        assert getattr(output, other) == []
    assert output.failures == []
    assert seen[0]["engine"] == engine and seen[0]["api_key"] == DUMMY_KEY


@pytest.mark.asyncio
async def test_location_and_language_are_sent() -> None:
    _, seen = await search(
        lambda query: json_response(MAPS),
        location="Austin, Texas, United States",
        config={"hl": "es", "gl": "mx"},
    )
    assert seen[0] == {
        "engine": "google_maps",
        "q": "coffee",
        "hl": "es",
        "gl": "mx",
        "source": "atomic-agents",
        "type": "search",
        "location": "Austin, Texas, United States",
        "z": "14",
        "api_key": DUMMY_KEY,
    }


@pytest.mark.asyncio
async def test_results_trimmed_to_max_results() -> None:
    output, _ = await search(lambda query: json_response(MAPS), max_results_per_query=2)
    assert len(output.places) == 2


@pytest.mark.asyncio
async def test_no_results_is_an_empty_search() -> None:
    output, _ = await search(lambda query: json_response(NO_RESULTS), "google_jobs")
    assert output.jobs == [] and output.failures == []


@pytest.mark.asyncio
async def test_single_place_response_is_read() -> None:
    output, _ = await search(lambda query: json_response(PLACE), queries=["Dear Diary Coffee 1212 Chicon St Austin TX"])
    place = PLACE["place_results"]
    assert len(output.places) == 1
    assert output.places[0].title == place["title"] and output.places[0].type == place["type"][0]
    assert output.places[0].opening_hours == {day: text for entry in place["hours"] for day, text in entry.items()}
    assert output.places[0].website == place["website"] and output.places[0].latitude == place["gps_coordinates"]["latitude"]


@pytest.mark.asyncio
async def test_single_place_is_read_next_to_an_empty_list() -> None:
    output, _ = await search(lambda query: json_response({**PLACE, "local_results": []}))
    assert [place.title for place in output.places] == [PLACE["place_results"]["title"]]


@pytest.mark.asyncio
async def test_broken_unicode_is_left_empty_and_output_serializes() -> None:
    payload = (
        '{"shopping_results": [{"title": "Desk", "source": "\\ud800", "price": "$5"}, {"title": "Chair", "price": "$9"}]}'
    )
    output, _ = await search(lambda query: web.Response(text=payload, content_type="application/json"), "google_shopping")
    assert output.products[0].seller is None and output.products[0].price == "$5"
    output.model_dump_json()


def test_opening_hours_skip_unusable_entries() -> None:
    hours = [{"monday": "9 AM-5 PM"}, {"tuesday": "\ud800"}, {"": "x"}, "closed", {"wednesday": 5}]
    place = make_tool()._to_item("google_maps", {"title": "Cafe", "hours": hours}, "q")
    assert isinstance(place, SerpApiPlace) and place.opening_hours == {"monday": "9 AM-5 PM"}


@pytest.mark.parametrize("rating", [10**400, float("inf"), float("nan")])
def test_unusable_numbers_are_left_empty(rating: object) -> None:
    place = make_tool()._to_item("google_maps", {"title": "Cafe", "rating": rating}, "q")
    assert isinstance(place, SerpApiPlace) and place.rating is None


@pytest.mark.asyncio
async def test_parsing_stops_at_the_limit() -> None:
    payload = {"local_results": [{"title": ""}, {"title": "Cafe"}, {"title": "Bar"}]}
    with patch.object(SerpApiSearchTool, "_to_item", autospec=True, side_effect=SerpApiSearchTool._to_item) as spy:
        output, _ = await search(lambda query: json_response(payload), max_results_per_query=1)
    assert [place.title for place in output.places] == ["Cafe"]
    assert [call.args[2]["title"] for call in spy.call_args_list] == ["", "Cafe"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"inline_shopping_results": SHOPPING["shopping_results"]},
        {"shopping_results": [], "inline_shopping_results": SHOPPING["shopping_results"]},
        {"categorized_shopping_results": [{"title": "Desks", "shopping_results": SHOPPING["shopping_results"]}, "junk"]},
        {
            "inline_shopping_results": SHOPPING["shopping_results"][:1] + [{}],
            "categorized_shopping_results": [{"shopping_results": SHOPPING["shopping_results"][1:]}],
        },
    ],
)
async def test_shopping_falls_back_to_inline_and_categorized_results(payload: Dict[str, object]) -> None:
    output, _ = await search(lambda query: json_response(payload), "google_shopping")
    expected = [(hit["title"], hit["price"], hit["product_link"].replace(" ", "%20")) for hit in SHOPPING["shopping_results"]]
    assert [(item.title, item.price, item.link) for item in output.products] == expected


def product(name: str) -> Dict[str, object]:
    return {"title": name, "price": f"${len(name)}"}


@pytest.mark.asyncio
async def test_shopping_fallbacks_keep_order_and_limit() -> None:
    payload = {
        "shopping_results": [],
        "inline_shopping_results": [product("Inline A"), {}, product("Inline B")],
        "categorized_shopping_results": [
            {"title": "Related desks", "shopping_results": "broken"},
            {"title": "Desks", "shopping_results": [product("Category C"), product("Category D")]},
        ],
    }
    output, _ = await search(lambda query: json_response(payload), "google_shopping", max_results_per_query=3)
    assert [(item.title, item.price) for item in output.products] == [
        ("Inline A", "$8"),
        ("Inline B", "$8"),
        ("Category C", "$10"),
    ]


@pytest.mark.asyncio
async def test_malformed_category_title_is_not_a_product() -> None:
    payload = {"categorized_shopping_results": [{"title": "Related desks"}, {"shopping_results": [product("Desk")]}]}
    output, _ = await search(lambda query: json_response(payload), "google_shopping", max_results_per_query=1)
    assert [item.title for item in output.products] == ["Desk"]


@pytest.mark.asyncio
@pytest.mark.parametrize("main", [{}, False, "x", 0])
async def test_malformed_main_shopping_list_is_a_failure(main: object) -> None:
    message = await failure(lambda query: json_response({"shopping_results": main}), "google_shopping")
    assert "results are not a list" in message


@pytest.mark.asyncio
async def test_broken_unicode_in_an_error_keeps_output_serializable() -> None:
    def responder(query: Query) -> web.Response:
        if query["q"] == "coffee":
            return json_response(MAPS)
        return web.Response(text='{"error": "slow down \\ud800"}', status=429, content_type="application/json")

    output, _ = await search(responder, queries=["coffee", "tea"])
    assert output.places and "429 slow down" in output.failures[0].error
    output.model_dump_json()


@pytest.mark.asyncio
async def test_empty_inline_shopping_list_is_an_empty_search() -> None:
    output, _ = await search(lambda query: json_response({"inline_shopping_results": []}), "google_shopping")
    assert output.products == [] and output.failures == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"shopping_results": [], "categorized_shopping_results": [{"shopping_results": "broken"}]},
        {"inline_shopping_results": "broken"},
        {"categorized_shopping_results": "broken"},
        {"categorized_shopping_results": {"shopping_results": []}},
        {"categorized_shopping_results": {"shopping_results": [{"title": "Desk"}]}},
    ],
)
async def test_malformed_shopping_fallbacks_are_a_failure(payload: Dict[str, object]) -> None:
    assert "could be read" in await failure(lambda query: json_response(payload), "google_shopping")


def test_job_keeps_the_posting_link_without_apply_options() -> None:
    hit = {key: value for key, value in JOBS["jobs_results"][0].items() if key != "apply_options"}
    job = make_tool()._to_item("google_jobs", hit, "python developer")
    assert isinstance(job, SerpApiJob) and job.apply_options == [] and job.link == hit["source_link"]


@pytest.mark.asyncio
async def test_concurrent_requests_are_capped_without_eating_the_timeout() -> None:
    in_flight = {"now": 0, "peak": 0}

    async def slow(query: Query) -> web.Response:
        in_flight["now"] += 1
        in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
        await asyncio.sleep(0.3)
        in_flight["now"] -= 1
        return json_response(MAPS)

    # Ten 0.3 s requests two at a time take about 1.5 s, longer than the 1 s timeout each request gets.
    queries = [f"coffee {n}" for n in range(10)]
    with patch.object(SerpApiSearchTool, "MAX_CONCURRENT_REQUESTS", 2):
        output, _ = await search(slow, queries=queries, config={"timeout": 1.0})
    assert in_flight["peak"] == 2
    assert output.failures == [] and {place.query for place in output.places} == set(queries)


@pytest.mark.asyncio
async def test_longest_inputs_fit_in_one_request() -> None:
    _, seen = await search(lambda query: json_response(MAPS), queries=["🙂" * 400], location="🙂" * 200)
    assert seen[0]["q"] == "🙂" * 400 and seen[0]["location"] == "🙂" * 200


@pytest.mark.asyncio
@pytest.mark.parametrize("place", [[{"title": "Cafe"}], "Cafe"])
async def test_malformed_single_place_is_a_failure(place: object) -> None:
    message = await failure(lambda query: json_response({"local_results": [], "place_results": place}))
    assert "could be read" in message


@pytest.mark.asyncio
async def test_untitled_results_do_not_use_up_the_limit() -> None:
    payload = {"local_results": [{"title": "   "}, {"title": "Cafe"}]}
    output, _ = await search(lambda query: json_response(payload), max_results_per_query=1)
    assert [place.title for place in output.places] == ["Cafe"]


@pytest.mark.asyncio
async def test_empty_error_field_is_not_an_error() -> None:
    output, _ = await search(lambda query: json_response({**MAPS, "error": ""}))
    assert len(output.places) == len(MAPS["local_results"]) and output.failures == []


@pytest.mark.asyncio
async def test_duplicate_queries_sent_once() -> None:
    output, seen = await search(lambda query: json_response(MAPS), queries=["coffee", " coffee ", "tea"])
    assert sorted(query["q"] for query in seen) == ["coffee", "tea"]
    assert {place.query for place in output.places} == {"coffee", "tea"}


##########
# ERRORS #
##########
@pytest.mark.asyncio
async def test_invalid_key_message_is_reported() -> None:
    message = await failure(
        lambda query: json_response(
            {"error": "Invalid API key. Your API key should be here: https://serpapi.com/manage-api-key"}, 401
        )
    )
    assert "SerpApi search failed for 'coffee': 401 Invalid API key." in message


@pytest.mark.asyncio
async def test_rate_limit_reports_retry_after() -> None:
    message = await failure(
        lambda query: json_response({"error": "Your account has run out of searches."}, 429, {"Retry-After": "30"})
    )
    assert "429 Your account has run out of searches. (retry after 30s)" in message


@pytest.mark.asyncio
async def test_rate_limit_keeps_a_retry_after_date() -> None:
    date = "Wed, 21 Oct 2026 07:28:00 GMT"
    message = await failure(lambda query: json_response({"error": "Too many requests."}, 429, {"Retry-After": date}))
    assert f"(retry after {date})" in message


@pytest.mark.asyncio
async def test_error_on_a_200_is_a_failure() -> None:
    message = await failure(lambda query: json_response({"error": "Unsupported `foo` parameter."}))
    assert "200 Unsupported `foo` parameter." in message


@pytest.mark.asyncio
@pytest.mark.parametrize("body, status, expected", [("oops", 200, "200 response was not a JSON object"), ("", 502, "502")])
async def test_non_json_bodies_raise_with_status(body: str, status: int, expected: str) -> None:
    message = await failure(lambda query: web.Response(text=body, status=status))
    assert expected in message


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["google_maps", "google_shopping", "google_jobs"])
async def test_missing_results_list_is_a_failure(engine: str) -> None:
    message = await failure(lambda query: json_response({"search_metadata": {"status": "Success"}}), engine)
    assert "200 unexpected response shape: no results list" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["google_maps", "google_shopping", "google_jobs"])
@pytest.mark.parametrize("status", ["Error", "Processing"])
async def test_unfinished_search_status_is_a_failure(engine: str, status: str) -> None:
    payload = {"search_metadata": {"status": status}, "local_results": [], "shopping_results": [], "jobs_results": []}
    message = await failure(lambda query: json_response(payload), engine)
    assert f"200 search status is {status}" in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload, expected",
    [
        ({"error": {"message": "bad request"}, "local_results": []}, "200 error: {'message': 'bad request'}"),
        ({"search_metadata": {"status": None}, "local_results": []}, "200 search status is None"),
        ({"search_metadata": "Error", "local_results": []}, "200 search status is Error"),
        ({"search_metadata": [], "local_results": []}, "200 search status is []"),
        ({"error": {}, "local_results": []}, "200 error: {}"),
        ({"error": [], "local_results": []}, "200 error: []"),
    ],
)
async def test_malformed_error_or_status_is_a_failure(payload: Dict[str, object], expected: str) -> None:
    assert expected in await failure(lambda query: json_response(payload))


@pytest.mark.asyncio
async def test_unreadable_results_are_a_failure() -> None:
    message = await failure(lambda query: json_response({"local_results": [{}, {"title": " "}]}))
    assert "200 none of the 2 results could be read" in message


@pytest.mark.asyncio
async def test_results_that_are_not_a_list_raise() -> None:
    message = await failure(lambda query: json_response({"local_results": {"title": "x"}}))
    assert "unexpected response shape" in message


@pytest.mark.asyncio
async def test_redirect_is_not_followed() -> None:
    message = await failure(lambda query: web.Response(status=302, headers={"Location": "https://elsewhere.example/"}))
    assert "302" in message


@pytest.mark.asyncio
async def test_partial_failure_reports_failures(caplog: pytest.LogCaptureFixture) -> None:
    def responder(query: Query) -> web.Response:
        return json_response(MAPS) if query["q"] == "coffee" else json_response({"error": "Server error"}, 500)

    with caplog.at_level(logging.WARNING):
        output, _ = await search(responder, queries=["coffee", "tea"])
    assert output.places and output.failures[0].query == "tea"
    assert "500 Server error" in output.failures[0].error
    assert "500 Server error" in caplog.text


@pytest.mark.asyncio
async def test_empty_plus_failed_query_raises() -> None:
    def responder(query: Query) -> web.Response:
        return json_response(NO_RESULTS) if query["q"] == "coffee" else json_response({"error": "Invalid API key."}, 401)

    message = await failure(responder, queries=["coffee", "tea"])
    assert "'tea': 401 Invalid API key." in message


@pytest.mark.asyncio
async def test_connection_error_is_wrapped_and_redacted() -> None:
    error = aiohttp.ClientConnectionError(f"Cannot connect to https://serpapi.com/search.json?api_key={DUMMY_KEY}&q=coffee")
    with patch.object(aiohttp.ClientSession, "get", side_effect=error):
        with pytest.raises(Exception) as info:
            await make_tool().run_async(params())
    assert "SerpApi search failed for 'coffee': request failed: ClientConnectionError" in str(info.value)
    assert DUMMY_KEY not in str(info.value) and "api_key=[redacted]" in str(info.value)


@pytest.mark.asyncio
async def test_timeout_is_wrapped() -> None:
    async def slow(query: Query) -> web.Response:
        await asyncio.sleep(2)
        return json_response(MAPS)

    message = await failure(slow, config={"timeout": 1.0})
    assert "request failed: TimeoutError" in message or "request failed: ServerTimeoutError" in message


@pytest.mark.asyncio
async def test_invalid_base_url_is_wrapped() -> None:
    with pytest.raises(Exception) as info:
        await make_tool("not a url").run_async(params())
    assert "request failed" in str(info.value)
    assert DUMMY_KEY not in str(info.value)


#######
# KEY #
#######
@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", [DUMMY_KEY, CANONICAL_KEY])
async def test_echoed_key_kept_out_of_errors_logs_and_tracebacks(caplog: pytest.LogCaptureFixture, api_key: str) -> None:
    def responder(query: Query) -> web.Response:
        if query["q"] == "coffee":
            return json_response(MAPS)
        echoed = f"https://serpapi.com/search.json?api_key={query['api_key']}&q=x"
        if query["q"] == "malformed":
            return json_response({"search_metadata": {"status": "Success", "json_endpoint": echoed}})
        return json_response({"error": f"bad request {echoed}"}, 400)

    with caplog.at_level(logging.WARNING):
        output, _ = await search(responder, queries=["coffee", "tea"], config={"api_key": api_key})
    assert api_key not in output.failures[0].error and "[redacted]" in output.failures[0].error
    assert api_key not in caplog.text

    for query in ("tea", "malformed"):
        await assert_key_not_in_traceback(responder, query, api_key)


async def assert_key_not_in_traceback(responder: Responder, query: str, api_key: str) -> None:
    with pytest.raises(Exception) as info:
        await search(responder, queries=[query], config={"api_key": api_key})
    rendered = "".join(traceback.format_exception(info.value))
    assert api_key not in rendered
    # The tool's own frames hold neither the key nor anything derived from the response.
    tool_frames = [
        frame
        for frame, _ in traceback.walk_tb(info.value.__traceback__)
        if frame.f_code.co_filename.endswith(os.path.join("tool", "serpapi_search.py"))
    ]
    assert tool_frames
    for frame in tool_frames:
        for name, value in frame.f_locals.items():
            assert api_key not in repr(value), name


@pytest.mark.asyncio
async def test_bogus_charset_is_read_as_utf8_and_keeps_key_out_of_tracebacks() -> None:
    def responder(query: Query) -> web.Response:
        body = json.dumps(MAPS if query["q"] == "coffee" else {"error": "nope"}).encode()
        return web.Response(
            body=body,
            status=200 if query["q"] == "coffee" else 400,
            headers={"Content-Type": "application/json; charset=base64"},
        )

    output, _ = await search(responder)
    assert output.places
    await assert_key_not_in_traceback(responder, "tea", DUMMY_KEY)


@pytest.mark.asyncio
async def test_key_in_query_text_is_redacted() -> None:
    message = await failure(lambda query: json_response({"error": "nope"}, 400), queries=[f"leak {DUMMY_KEY}"])
    assert DUMMY_KEY not in message and "leak [redacted]" in message


def test_key_kept_out_of_tool_and_config_repr() -> None:
    tool = make_tool()
    assert DUMMY_KEY not in repr(tool.config) and DUMMY_KEY not in repr(vars(tool))


def test_redaction_does_not_mangle_ordinary_text() -> None:
    tool = make_tool(api_key="short")
    assert tool._redact("a short note about 404 errors") == "a short note about 404 errors"
    assert tool._redact(f"key {CANONICAL_KEY} and api_key=abc&q=1") == "key [redacted] and api_key=[redacted]&q=1"


@pytest.mark.asyncio
async def test_missing_key_raises_with_signup_link(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    with pytest.raises(ValueError) as info:
        await make_tool(api_key="").run_async(params())
    assert "SERPAPI_API_KEY" in str(info.value) and SIGNUP_URL in str(info.value)


def test_api_key_falls_back_to_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERPAPI_API_KEY", DUMMY_KEY)
    assert make_tool(api_key="")._api_key.get_secret_value() == DUMMY_KEY


def test_run_invokes_run_async() -> None:
    expected = SerpApiSearchToolOutputSchema()
    with patch.object(SerpApiSearchTool, "run_async", new=AsyncMock(return_value=expected)) as mocked:
        assert make_tool().run(params()) is expected
    mocked.assert_awaited_once()


def test_fixtures_are_not_mutated() -> None:
    before = copy.deepcopy(MAPS)
    make_tool()._to_item("google_maps", MAPS["local_results"][0], "coffee")
    assert MAPS == before
