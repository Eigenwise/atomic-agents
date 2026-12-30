import asyncio
import contextvars
import ipaddress
import logging
import math
import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Dict, List, Literal, Optional, Tuple, Union
from urllib.parse import urlsplit

import aiohttp
from pydantic import Field, SecretStr, StringConstraints

from atomic_agents import BaseIOSchema, BaseTool, BaseToolConfig


logger = logging.getLogger(__name__)

Engine = Literal["google_maps", "google_shopping", "google_jobs"]
# Short enough that a query and a location, percent-encoded, fit in one request line.
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
Location = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]

SIGNUP_URL = "https://serpapi.com/atomic-agents"


################
# INPUT SCHEMA #
################
class SerpApiSearchToolInputSchema(BaseIOSchema):
    """
    Search Google Maps, Google Shopping or Google Jobs through SerpApi and get structured results.
    Use google_maps to find businesses and places (address, rating, phone, website, opening hours, coordinates),
    google_shopping to compare products (price, seller, rating, link), and google_jobs to find job postings
    (company, location, where it was posted, posting date, apply links). Requires a SerpApi API key.
    """

    queries: List[Query] = Field(
        ...,
        min_length=1,
        description="Search queries to run, e.g. 'coffee shops', 'standing desk' or 'python developer'.",
    )
    engine: Engine = Field(
        ...,
        description=(
            "Which results to return. 'google_maps' = businesses and places; 'google_shopping' = product listings;"
            " 'google_jobs' = job postings."
        ),
    )
    location: Optional[Location] = Field(
        default=None,
        description="Where to search from, e.g. 'Austin, Texas, United States'. Useful for maps and jobs.",
    )
    max_results_per_query: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Maximum results per query, from the first results page. Google Jobs usually returns up to 10.",
    )


####################
# OUTPUT SCHEMA(S) #
####################
class SerpApiPlace(BaseIOSchema):
    """A business or place from Google Maps."""

    query: str = Field(..., description="The query that produced this result.")
    title: str = Field(..., description="Name of the place.")
    address: Optional[str] = Field(default=None, description="Street address.")
    type: Optional[str] = Field(default=None, description="Main category, e.g. 'Coffee shop'.")
    rating: Optional[float] = Field(default=None, description="Average Google rating, 1-5.")
    reviews: Optional[int] = Field(default=None, description="Number of Google reviews.")
    phone: Optional[str] = Field(default=None, description="Phone number.")
    website: Optional[str] = Field(default=None, description="The place's own website.")
    opening_hours: Optional[Dict[str, str]] = Field(default=None, description="Opening hours by weekday.")
    latitude: Optional[float] = Field(default=None, description="Latitude of the place.")
    longitude: Optional[float] = Field(default=None, description="Longitude of the place.")
    place_id: Optional[str] = Field(default=None, description="Google place ID.")


class SerpApiProduct(BaseIOSchema):
    """A product listing from Google Shopping."""

    query: str = Field(..., description="The query that produced this result.")
    title: str = Field(..., description="Product title.")
    price: Optional[str] = Field(default=None, description="Price as shown, e.g. '$249.99'.")
    extracted_price: Optional[float] = Field(default=None, description="Price as a number.")
    old_price: Optional[str] = Field(default=None, description="Previous price as shown, when the product is on sale.")
    seller: Optional[str] = Field(default=None, description="Store selling the product.")
    rating: Optional[float] = Field(default=None, description="Average product rating, 1-5.")
    reviews: Optional[int] = Field(default=None, description="Number of product reviews.")
    delivery: Optional[str] = Field(default=None, description="Delivery information, e.g. 'Free delivery'.")
    link: Optional[str] = Field(default=None, description="Link to the product on Google Shopping.")


class SerpApiApplyOption(BaseIOSchema):
    """A place where a job can be applied for."""

    title: str = Field(..., description="Name of the site, e.g. 'LinkedIn'.")
    link: str = Field(..., description="Link to the application page.")


class SerpApiJob(BaseIOSchema):
    """A job posting from Google Jobs."""

    query: str = Field(..., description="The query that produced this result.")
    title: str = Field(..., description="Job title.")
    company: Optional[str] = Field(default=None, description="Hiring company.")
    location: Optional[str] = Field(default=None, description="Job location as shown, e.g. 'Austin, TX' or 'Anywhere'.")
    via: Optional[str] = Field(default=None, description="Where the job was posted, e.g. 'LinkedIn'.")
    link: Optional[str] = Field(default=None, description="Link to the posting on the site it came from.")
    posted_at: Optional[str] = Field(default=None, description="When it was posted, as shown, e.g. '6 days ago'.")
    schedule_type: Optional[str] = Field(default=None, description="E.g. 'Full-time' or 'Contractor'.")
    salary: Optional[str] = Field(default=None, description="Salary as shown, when listed.")
    work_from_home: bool = Field(default=False, description="True when the posting is marked as work from home.")
    description: Optional[str] = Field(default=None, description="Job description.")
    apply_options: List[SerpApiApplyOption] = Field(default_factory=list, description="Where to apply.")


class SerpApiSearchFailure(BaseIOSchema):
    """A query that failed while other queries returned results."""

    query: str = Field(..., description="The query that failed.")
    error: str = Field(..., description="Why it failed, e.g. an HTTP status and SerpApi's error message.")


class SerpApiSearchToolOutputSchema(BaseIOSchema):
    """Output of the SerpApi search tool. Only the list for the requested engine is filled."""

    places: List[SerpApiPlace] = Field(default_factory=list, description="Google Maps results.")
    products: List[SerpApiProduct] = Field(default_factory=list, description="Google Shopping results.")
    jobs: List[SerpApiJob] = Field(default_factory=list, description="Google Jobs results.")
    failures: List[SerpApiSearchFailure] = Field(
        default_factory=list, description="Queries that failed while others returned results, with the reason."
    )


#################
# CONFIGURATION #
#################
class SerpApiSearchToolConfig(BaseToolConfig):
    """Configuration for the SerpApiSearchTool."""

    api_key: SecretStr = Field(
        default=SecretStr(""),
        description="SerpApi API key. Falls back to the SERPAPI_API_KEY environment variable. Hidden in repr.",
    )
    base_url: str = Field(default="https://serpapi.com", description="SerpApi base URL.")
    hl: str = Field(default="en", description="Language code for the results, e.g. 'en' or 'de'.")
    gl: Optional[str] = Field(
        default=None,
        description=(
            "Country code for the search, e.g. 'us' or 'de'. Overrides the country of a location. When unset, the location"
            " decides, or 'us' without a location."
        ),
    )
    maps_zoom: int = Field(
        default=14, ge=3, le=21, description="Map zoom used with a location on Google Maps (3 = continent, 21 = street)."
    )
    max_description_chars: Optional[int] = Field(
        default=None, ge=1, description="Truncate each job description to this many characters. No limit when unset."
    )
    timeout: float = Field(default=30.0, ge=1.0, le=120.0, description="HTTP request timeout in seconds.")


#####################
# MAIN TOOL & LOGIC #
#####################
Item = Union[SerpApiPlace, SerpApiProduct, SerpApiJob]


class SerpApiSearchTool(BaseTool[SerpApiSearchToolInputSchema, SerpApiSearchToolOutputSchema]):
    """Tool for searching Google Maps, Google Shopping and Google Jobs via SerpApi."""

    RESULT_KEYS: Dict[str, str] = {
        "google_maps": "local_results",
        "google_jobs": "jobs_results",
    }
    OUTPUT_FIELDS: Dict[str, str] = {"google_maps": "places", "google_shopping": "products", "google_jobs": "jobs"}
    DEFAULT_COUNTRY = "us"
    # A 200 with this error means Google found nothing: an empty search, not a failure.
    NO_RESULTS_PREFIX = "Google hasn't returned any results"
    # The key travels in the query string, so error text is scrubbed of api_key values and 64-hex SerpApi keys.
    KEY_PATTERN = re.compile(r"(?:(?<=api_key=)[^&\s\"']+|\b[0-9a-f]{64}\b)", re.IGNORECASE)
    MIN_REDACTED_KEY_LENGTH = 8
    HOST_PATTERN = re.compile(r"[a-z0-9](?:[a-z0-9_-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9_-]*[a-z0-9])?)*", re.IGNORECASE)
    MAX_HOST_LENGTH = 253
    # Characters browsers percent-encode in a link: a % that doesn't start an escape, spaces, quotes, <, > and \.
    UNSAFE_URL_CHARS = re.compile(r'%(?![0-9a-f]{2})|[ "<>\\]', re.IGNORECASE)
    # How many of one call's queries are sent at once; the rest wait their turn.
    MAX_CONCURRENT_REQUESTS = 5

    def __init__(self, config: SerpApiSearchToolConfig = SerpApiSearchToolConfig()):
        super().__init__(config)
        self._api_key = SecretStr(config.api_key.get_secret_value() or os.getenv("SERPAPI_API_KEY", ""))
        self.base_url = config.base_url.rstrip("/")
        self.hl = config.hl
        self.gl = config.gl
        self.maps_zoom = config.maps_zoom
        self.max_description_chars = config.max_description_chars
        self.timeout = config.timeout

    @staticmethod
    def _text(value: object) -> Optional[str]:
        """A string with visible text that can be encoded as UTF-8, or None."""
        if not isinstance(value, str) or not value.strip():
            return None
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return None
        return value

    @staticmethod
    def _number(value: object) -> Optional[float]:
        """A finite number, or None."""
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except OverflowError:
            return None
        return number if math.isfinite(number) else None

    @staticmethod
    def _count(value: object) -> Optional[int]:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @classmethod
    def _url(cls, value: object) -> Optional[str]:
        """An http(s) URL with a valid host and port and no control characters, or None. Google Shopping links have
        spaces in the query string, so spaces, stray % signs and other unsafe characters are percent-encoded."""
        text = cls._text(value)
        if text is None or any(unicodedata.category(char) == "Cc" for char in text.strip()):
            return None
        try:
            parts = urlsplit(text.strip())
            port = parts.port
        except ValueError:
            return None
        if parts.scheme not in ("http", "https") or not parts.hostname or port == 0:
            return None
        # Parsers disagree on the host of "a@@b.com" or "a.com\\@b.com", so such links are dropped.
        if parts.netloc.count("@") > 1 or "\\" in parts.netloc:
            return None
        if not cls._valid_host(parts.hostname):
            return None
        return cls.UNSAFE_URL_CHARS.sub(lambda match: f"%{ord(match.group()):02X}", parts.geturl())

    @classmethod
    def _valid_host(cls, host: str) -> bool:
        """True for an IPv6 literal (urlsplit has validated it), an IPv4 address, or a host name of letters, digits,
        hyphens and dots of at most 253 characters once IDNA-encoded. A numeric last label is never a TLD."""
        if ":" in host:
            return True
        try:
            name = host.encode("idna").decode("ascii").removesuffix(".")
        except UnicodeError:
            return False
        if len(name) > cls.MAX_HOST_LENGTH:
            return False
        if any(label.rsplit(".", 1)[-1].isdigit() for label in (host.removesuffix("."), name)):
            try:
                ipaddress.IPv4Address(name)
            except ValueError:
                return False
            return True
        return cls.HOST_PATTERN.fullmatch(name) is not None

    @classmethod
    def _opening_hours(cls, value: object) -> Optional[Dict[str, str]]:
        """Opening hours by weekday. Search results give one mapping; a single place gives a list of one-day mappings."""
        days = value if isinstance(value, list) else [value]
        hours: Dict[str, str] = {}
        for entry in days:
            for day, text in entry.items() if isinstance(entry, dict) else []:
                if cls._text(day) and cls._text(text):
                    hours[day] = text
        return hours or None

    @classmethod
    def _to_place(cls, hit: Dict[str, object], query: str) -> Optional[SerpApiPlace]:
        title = cls._text(hit.get("title"))
        if title is None:
            return None
        coordinates = hit.get("gps_coordinates")
        coordinates = coordinates if isinstance(coordinates, dict) else {}
        types = hit.get("type")
        place_type = cls._text(types[0] if isinstance(types, list) and types else types)
        return SerpApiPlace(
            query=query,
            title=title,
            address=cls._text(hit.get("address")),
            type=place_type,
            rating=cls._number(hit.get("rating")),
            reviews=cls._count(hit.get("reviews")),
            phone=cls._text(hit.get("phone")),
            website=cls._url(hit.get("website")),
            opening_hours=cls._opening_hours(hit.get("operating_hours") or hit.get("hours")),
            latitude=cls._number(coordinates.get("latitude")),
            longitude=cls._number(coordinates.get("longitude")),
            place_id=cls._text(hit.get("place_id")),
        )

    @classmethod
    def _to_product(cls, hit: Dict[str, object], query: str) -> Optional[SerpApiProduct]:
        title = cls._text(hit.get("title"))
        if title is None:
            return None
        return SerpApiProduct(
            query=query,
            title=title,
            price=cls._text(hit.get("price")),
            extracted_price=cls._number(hit.get("extracted_price")),
            old_price=cls._text(hit.get("old_price")),
            seller=cls._text(hit.get("source")),
            rating=cls._number(hit.get("rating")),
            reviews=cls._count(hit.get("reviews")),
            delivery=cls._text(hit.get("delivery")),
            link=cls._url(hit.get("product_link")) or cls._url(hit.get("link")),
        )

    @classmethod
    def _to_job(cls, hit: Dict[str, object], query: str, max_description_chars: Optional[int] = None) -> Optional[SerpApiJob]:
        title = cls._text(hit.get("title"))
        if title is None:
            return None
        extensions = hit.get("detected_extensions")
        extensions = extensions if isinstance(extensions, dict) else {}
        description = cls._text(hit.get("description"))
        options = hit.get("apply_options")
        apply_options = []
        for option in options if isinstance(options, list) else []:
            if not isinstance(option, dict):
                continue
            link = cls._url(option.get("link"))
            if link:
                apply_options.append(SerpApiApplyOption(title=cls._text(option.get("title")) or link, link=link))
        return SerpApiJob(
            query=query,
            title=title,
            company=cls._text(hit.get("company_name")),
            location=cls._text(hit.get("location")),
            via=cls._text(hit.get("via")),
            link=cls._url(hit.get("source_link")),
            posted_at=cls._text(extensions.get("posted_at")),
            schedule_type=cls._text(extensions.get("schedule_type")),
            salary=cls._text(extensions.get("salary")),
            work_from_home=extensions.get("work_from_home") is True,
            description=cls._text(description[:max_description_chars]) if description else None,
            apply_options=apply_options,
        )

    def _to_item(self, engine: Engine, hit: object, query: str) -> Optional[Item]:
        """Normalise one result, or return None when it has no title."""
        if not isinstance(hit, dict):
            return None
        if engine == "google_maps":
            return self._to_place(hit, query)
        if engine == "google_shopping":
            return self._to_product(hit, query)
        return self._to_job(hit, query, self.max_description_chars)

    def _build_params(self, query: str, params: SerpApiSearchToolInputSchema) -> Dict[str, str]:
        """Request parameters, without the key."""
        request: Dict[str, str] = {
            "engine": params.engine,
            "q": query,
            "hl": self.hl,
            "source": "atomic-agents",
        }
        # SerpApi lets gl override the country of the location, so a default must not be sent next to one.
        country = self.gl or (None if params.location else self.DEFAULT_COUNTRY)
        if country:
            request["gl"] = country
        if params.engine == "google_maps":
            request["type"] = "search"
        if params.location:
            request["location"] = params.location
            if params.engine == "google_maps":
                request["z"] = str(self.maps_zoom)
        return request

    def _redact(self, text: str) -> str:
        """Remove the key from text and replace anything that is not valid UTF-8, since the text ends up in output."""
        text = text.encode("utf-8", "replace").decode("utf-8")
        key = self._api_key.get_secret_value()
        if len(key) >= self.MIN_REDACTED_KEY_LENGTH:
            text = re.sub(re.escape(key), "[redacted]", text, flags=re.IGNORECASE)
        return self.KEY_PATTERN.sub("[redacted]", text)

    def _error(self, query: str, detail: str) -> Exception:
        # Redacted after the query is interpolated, since the query text can contain a key too.
        return Exception(self._redact(f"SerpApi search failed for '{query}': {detail}"))

    @staticmethod
    async def _read_json(resp: aiohttp.ClientResponse) -> object:
        try:
            # SerpApi sends UTF-8 JSON; a wrong charset header must not break decoding.
            return await resp.json(encoding="utf-8", content_type=None)
        except (ValueError, RecursionError):
            return None

    def _check_response(
        self, status: int, reason: Optional[str], data: object, retry_after: Optional[str] = None
    ) -> Union[Dict[str, object], str]:
        """Return the body of a finished search (which may have no results), or a redacted reason it failed."""
        payload: Dict[str, object] = data if isinstance(data, dict) else {}
        error = payload.get("error")
        if error == "":
            error = None
        metadata = payload.get("search_metadata")
        if isinstance(metadata, dict):
            search_status = metadata.get("status", "Success")
        else:
            search_status = "Success" if metadata is None else metadata
        if status == 200 and payload and search_status == "Success" and (error is None or self._is_no_results(error)):
            return payload

        if isinstance(error, str):
            detail = error
        elif error is not None:
            detail = f"error: {error}"
        elif search_status != "Success":
            detail = f"search status is {search_status}"
        elif status != 200:
            detail = reason or "unknown error"
        else:
            detail = "response was not a JSON object"
        if retry_after:
            detail += f" (retry after {retry_after}s)" if retry_after.isdigit() else f" (retry after {retry_after})"
        return self._redact(f"{status} {detail}")

    @classmethod
    def _is_no_results(cls, error: object) -> bool:
        return isinstance(error, str) and error.startswith(cls.NO_RESULTS_PREFIX)

    async def _exchange(
        self, session: aiohttp.ClientSession, slots: asyncio.Semaphore, query: str, params: SerpApiSearchToolInputSchema
    ) -> Union[List[Item], str]:
        """Send one search and return its results, or a redacted reason it failed. Nothing is raised here, because
        aiohttp errors and response bodies can hold the request URL, and with it the key."""
        try:
            # Waiting for a slot happens before the request starts, so it does not use up the request timeout.
            async with (
                slots,
                session.get(
                    f"{self.base_url}/search.json",
                    params={**self._build_params(query, params), "api_key": self._api_key.get_secret_value()},
                    allow_redirects=False,
                ) as resp,
            ):
                payload = await self._read_json(resp)
                outcome = self._check_response(resp.status, resp.reason, payload, resp.headers.get("Retry-After"))
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as error:
            return self._redact(f"request failed: {type(error).__name__} {str(error) or f'after {self.timeout:g}s'}")
        if isinstance(outcome, str):
            return outcome
        items, problem = self._parse(outcome, params.engine, query, params.max_results_per_query)
        return self._redact(problem) if problem else items

    async def _fetch(
        self, session: aiohttp.ClientSession, slots: asyncio.Semaphore, query: str, params: SerpApiSearchToolInputSchema
    ) -> List[Item]:
        outcome = await self._exchange(session, slots, query, params)
        if isinstance(outcome, str):
            raise self._error(query, outcome)
        return outcome

    def _parse(self, payload: Dict[str, object], engine: Engine, query: str, limit: int) -> Tuple[List[Item], Optional[str]]:
        """Turn a successful response into at most `limit` result items, or say why it cannot be used."""
        hits = self._hits(payload, engine)
        if hits is None:
            if self._is_no_results(payload.get("error")):
                return [], None
            return [], "200 unexpected response shape: no results list"
        if not isinstance(hits, list):
            return [], "200 unexpected response shape: results are not a list"
        items: List[Item] = []
        for hit in hits:
            item = self._to_item(engine, hit, query)
            if item is not None:
                items.append(item)
                if len(items) == limit:
                    break
        if hits and not items:
            return [], f"200 none of the {len(hits)} results could be read"
        return items, None

    def _hits(self, payload: Dict[str, object], engine: Engine) -> object:
        """The engine's result list, including the other places SerpApi puts results for some queries."""
        if engine == "google_shopping":
            return self._shopping_hits(payload)
        hits = payload.get(self.RESULT_KEYS[engine])
        place = payload.get("place_results")
        if not hits and engine == "google_maps" and place is not None:
            # A query that names one specific place returns that place on its own.
            return [place if isinstance(place, dict) else None]
        return hits

    @staticmethod
    def _shopping_hits(payload: Dict[str, object]) -> object:
        """The main product list or, when it is empty or missing, the inline and categorized lists together. None when
        the response has none of them. A malformed list or category becomes a None hit, which counts as unreadable."""
        main = payload.get("shopping_results")
        if main or (main is not None and not isinstance(main, list)):
            return main
        inline = payload.get("inline_shopping_results")
        categories = payload.get("categorized_shopping_results")
        if main is None and inline is None and categories is None:
            return None
        hits: List[object] = []
        if inline is not None:
            hits.extend(inline if isinstance(inline, list) else [None])
        if categories is not None:
            if not isinstance(categories, list):
                return hits + [None]
            for category in categories:
                products = category.get("shopping_results") if isinstance(category, dict) else None
                hits.extend(products if isinstance(products, list) else [None])
        return hits

    def _collect(
        self, engine: Engine, queries: List[str], grouped: List[Union[List[Item], BaseException]]
    ) -> SerpApiSearchToolOutputSchema:
        """Merge per-query results. Raise when nothing came back and a query failed, so a bad key never looks like an
        empty search."""
        results: List[Item] = []
        failures: List[SerpApiSearchFailure] = []
        errors: List[BaseException] = []
        for query, group in zip(queries, grouped):
            if isinstance(group, BaseException):
                errors.append(group)
                failures.append(SerpApiSearchFailure(query=self._redact(query), error=self._redact(str(group))))
                logger.warning("%s", failures[-1].error)
                continue
            results.extend(group)

        if errors and not results:
            raise errors[0]
        return SerpApiSearchToolOutputSchema(**{self.OUTPUT_FIELDS[engine]: results}, failures=failures)

    async def run_async(self, params: SerpApiSearchToolInputSchema) -> SerpApiSearchToolOutputSchema:
        if not self._api_key.get_secret_value():
            raise ValueError(
                "SerpApi API key is missing. Set SerpApiSearchToolConfig.api_key or the SERPAPI_API_KEY environment"
                f" variable. Get a key at {SIGNUP_URL}"
            )

        # Duplicate queries would be billed twice and return the same results.
        queries = list(dict.fromkeys(params.queries))
        slots = asyncio.Semaphore(self.MAX_CONCURRENT_REQUESTS)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
            grouped: List[Union[List[Item], BaseException]] = await asyncio.gather(
                *(self._fetch(session, slots, q, params) for q in queries), return_exceptions=True
            )

        return self._collect(params.engine, queries, grouped)

    def run(self, params: SerpApiSearchToolInputSchema) -> SerpApiSearchToolOutputSchema:
        with ThreadPoolExecutor() as executor:
            return executor.submit(contextvars.copy_context().run, asyncio.run, self.run_async(params)).result()


#################
# EXAMPLE USAGE #
#################
if __name__ == "__main__":  # pragma: no cover
    from dotenv import load_dotenv
    from rich.console import Console
    from rich.markup import escape

    load_dotenv()
    console = Console()
    tool = SerpApiSearchTool()

    examples: List[Tuple[Engine, str, Optional[str]]] = [
        ("google_maps", "coffee", "Austin, Texas, United States"),
        ("google_shopping", "standing desk", None),
        ("google_jobs", "python developer", "Austin, Texas, United States"),
    ]
    for engine, query, location in examples:
        output = tool.run(
            SerpApiSearchToolInputSchema(queries=[query], engine=engine, location=location, max_results_per_query=3)
        )
        console.rule(f"[bold cyan]{engine}: {query}")
        for place in output.places:
            console.print(
                f"[bold]{escape(place.title)}[/bold] "
                + escape(f"{place.rating} ({place.reviews}) {place.address} {place.website}")
            )
        for product in output.products:
            console.print(f"[bold]{escape(product.title)}[/bold] " + escape(f"{product.price} at {product.seller}"))
        for job in output.jobs:
            console.print(
                f"[bold]{escape(job.title)}[/bold] "
                + escape(f"at {job.company}, {job.location} (via {job.via}, {job.posted_at})")
            )
