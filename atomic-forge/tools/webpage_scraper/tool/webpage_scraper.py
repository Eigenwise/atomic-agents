from email.message import Message
from typing import Optional
from urllib.parse import urljoin, urlparse
import re

import requests
from bs4 import BeautifulSoup, UnicodeDammit
from markdownify import markdownify
from pydantic import Field, HttpUrl
from readability import Document

from atomic_agents import BaseIOSchema, BaseTool, BaseToolConfig

MINIMUM_SHARE_OF_PAGE_TEXT = 0.25


################
# INPUT SCHEMA #
################
class WebpageScraperToolInputSchema(BaseIOSchema):
    """
    Input schema for the WebpageScraperTool.
    """

    url: HttpUrl = Field(
        ...,
        description="URL of the webpage to scrape.",
    )
    include_links: bool = Field(
        default=True,
        description="Whether to preserve hyperlinks in the markdown output.",
    )


#################
# OUTPUT SCHEMA #
#################
class WebpageMetadata(BaseIOSchema):
    """Schema for webpage metadata."""

    title: str = Field(..., description="The title of the webpage.")
    author: Optional[str] = Field(None, description="The author of the webpage content.")
    description: Optional[str] = Field(None, description="Meta description of the webpage.")
    site_name: Optional[str] = Field(None, description="Name of the website.")
    domain: str = Field(..., description="Domain name of the website.")


class WebpageScraperToolOutputSchema(BaseIOSchema):
    """Schema for the output of the WebpageScraperTool."""

    content: str = Field(..., description="The scraped content in markdown format.")
    metadata: WebpageMetadata = Field(..., description="Metadata about the scraped webpage.")
    error: Optional[str] = Field(None, description="Error message if the scraping failed.")


#################
# CONFIGURATION #
#################
class WebpageScraperToolConfig(BaseToolConfig):
    """Configuration for the WebpageScraperTool."""

    user_agent: str = Field(
        default=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        ),
        description="User agent string to use for requests.",
    )
    timeout: int = Field(
        default=30,
        description="Timeout in seconds for HTTP requests.",
    )
    max_content_length: int = Field(
        default=1_000_000,
        description="Maximum content length in bytes to process.",
    )


#####################
# MAIN TOOL & LOGIC #
#####################
class WebpageScraperTool(BaseTool[WebpageScraperToolInputSchema, WebpageScraperToolOutputSchema]):
    """
    Tool for scraping webpage content and converting it to markdown format.
    """

    def __init__(self, config: WebpageScraperToolConfig = WebpageScraperToolConfig()):
        """
        Initializes the WebpageScraperTool.

        Args:
            config (WebpageScraperToolConfig): Configuration for the tool.
        """
        super().__init__(config)
        self.config = config

    def _fetch_webpage(self, url: str) -> tuple[str, str]:
        """
        Fetches the webpage content with custom headers.

        Args:
            url (str): The URL to fetch.

        Returns:
            tuple[str, str]: The HTML content and final response URL after redirects.
        """
        headers = {
            "User-Agent": self.config.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;" "q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Connection": "keep-alive",
        }

        response = requests.get(url, headers=headers, timeout=self.config.timeout, stream=True)
        try:
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_content(chunk_size=8192):
                if len(body) + len(chunk) > self.config.max_content_length:
                    raise ValueError(f"Content length exceeds maximum of {self.config.max_content_length} bytes")
                body.extend(chunk)

            content_type = Message()
            content_type["Content-Type"] = response.headers.get("Content-Type", "")
            charset = content_type.get_content_charset()
            # Decode the bounded body using the same BOM, HTTP charset, HTML
            # declaration, and heuristic precedence as a complete response.
            content = bytes(body)
            decoded = UnicodeDammit(content, is_html=True, user_encodings=[charset] if charset else []).unicode_markup
            return (decoded if decoded is not None else content.decode("utf-8", errors="replace")), response.url
        finally:
            response.close()

    @staticmethod
    def _resolve_content_urls(soup: BeautifulSoup, document_url: str) -> None:
        """Keep links and images usable when the Markdown leaves its source document."""
        base_url = document_url
        base = soup.find("base", href=True)
        if base:
            try:
                candidate = urljoin(document_url, base["href"].strip())
                if urlparse(candidate).scheme not in {"data", "javascript"}:
                    base_url = candidate
            except ValueError:
                pass

        for tag, attribute in (("a", "href"), ("img", "src")):
            for element in soup.find_all(tag, attrs={attribute: True}):
                try:
                    element[attribute] = urljoin(base_url, element[attribute].strip())
                except ValueError:
                    # One malformed URL must not discard the rest of the page.
                    pass

    def _extract_metadata(self, soup: BeautifulSoup, doc: Document, url: str) -> WebpageMetadata:
        """
        Extracts metadata from the webpage.

        Args:
            soup (BeautifulSoup): The parsed HTML content.
            doc (Document): The readability document.
            url (str): The URL of the webpage.

        Returns:
            WebpageMetadata: The extracted metadata.
        """
        domain = urlparse(url).netloc

        # Extract metadata from meta tags
        metadata = {
            "title": doc.title(),
            "domain": domain,
            "author": None,
            "description": None,
            "site_name": None,
        }

        author_tag = soup.find("meta", attrs={"name": "author"})
        if author_tag:
            metadata["author"] = author_tag.get("content")

        description_tag = soup.find("meta", attrs={"name": "description"})
        if description_tag:
            metadata["description"] = description_tag.get("content")

        site_name_tag = soup.find("meta", attrs={"property": "og:site_name"})
        if site_name_tag:
            metadata["site_name"] = site_name_tag.get("content")

        return WebpageMetadata(**metadata)

    def _clean_markdown(self, markdown: str) -> str:
        """
        Cleans up the markdown content by removing excessive whitespace and normalizing formatting.

        Args:
            markdown (str): Raw markdown content.

        Returns:
            str: Cleaned markdown content.
        """
        if not markdown.strip():
            return "\n"

        # Collapse runs of blank lines, including lines containing only spaces or tabs.
        content = re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", markdown)

        # Ensure final content has a single trailing newline
        return content.strip() + "\n"

    def _extract_main_content(self, soup: BeautifulSoup) -> str:
        """
        Extracts the main content from the webpage using custom heuristics.

        Args:
            soup (BeautifulSoup): Parsed HTML content.

        Returns:
            str: Main content HTML.
        """
        # Remove unwanted elements
        for element in soup.find_all(["script", "style", "nav"]):
            element.decompose()

        # Section headers and footers contain headings, authors, and attribution.
        # Unwrap them so their IDs/classes cannot become the main-content candidate.
        for element in soup.find_all(["header", "footer"]):
            if element.find_parent(["main", "article", "section"]) is not None:
                element.unwrap()
            else:
                element.decompose()

        # Try to find main content container
        content_candidates = [
            *soup.find_all("main"),
            *soup.find_all(id=re.compile(r"content|main", re.I)),
            *soup.find_all(class_=re.compile(r"content|main", re.I)),
            *soup.find_all("article"),
        ]

        media_tags = {"img", "audio", "video", "iframe", "object", "embed", "svg", "canvas"}
        page_text_length = len((soup.find("body") or soup).get_text(strip=True))

        def holds_main_content(candidate) -> bool:
            text_length = len(candidate.get_text(strip=True))
            if not text_length:
                # Empty skip targets and placeholders are not article containers.
                # Media-only containers still carry content even without text.
                return candidate.name in media_tags or candidate.find(media_tags) is not None
            # Menus, banners, skip links and tables of contents match "main" or "content"
            # too, but hold little of the page's text. <main> is explicit, so trust it.
            return candidate.name == "main" or text_length >= page_text_length * MINIMUM_SHARE_OF_PAGE_TEXT

        main_content = next(filter(holds_main_content, content_candidates), None)

        if not main_content:
            main_content = soup.find("body")

        return str(main_content) if main_content else str(soup)

    def run(self, params: WebpageScraperToolInputSchema) -> WebpageScraperToolOutputSchema:
        """
        Runs the WebpageScraperTool with the given parameters.

        Args:
            params (WebpageScraperToolInputSchema): The input parameters for the tool.

        Returns:
            WebpageScraperToolOutputSchema: The output containing the markdown content and metadata.
        """
        try:
            # Fetch webpage content
            html_content, document_url = self._fetch_webpage(str(params.url))

            # Parse HTML with BeautifulSoup
            soup = BeautifulSoup(html_content, "html.parser")
            self._resolve_content_urls(soup, document_url)

            # Extract main content using custom extraction
            main_content = self._extract_main_content(soup)

            # Convert to markdown
            markdown_options = {
                "strip": ["script", "style"],
                "heading_style": "ATX",
                "bullets": "-",
                "wrap": True,
            }

            if not params.include_links:
                markdown_options["strip"].append("a")

            markdown_content = markdownify(main_content, **markdown_options)

            # Clean up the markdown
            markdown_content = self._clean_markdown(markdown_content)

            # Extract metadata
            metadata = self._extract_metadata(soup, Document(html_content), document_url)

            return WebpageScraperToolOutputSchema(
                content=markdown_content,
                metadata=metadata,
            )
        except Exception as e:
            # Create empty/minimal metadata with at least the domain
            domain = urlparse(str(params.url)).netloc
            minimal_metadata = WebpageMetadata(title="Error retrieving page", domain=domain)

            # Return with error message in the error field
            return WebpageScraperToolOutputSchema(content="", metadata=minimal_metadata, error=str(e))


#################
# EXAMPLE USAGE #
#################
if __name__ == "__main__":  # pragma: no cover
    from rich.console import Console
    from rich.panel import Panel
    from rich.markdown import Markdown

    console = Console()
    scraper = WebpageScraperTool()

    result = scraper.run(
        WebpageScraperToolInputSchema(
            url="https://github.com/eigenwise/atomic-agents",
            include_links=True,
        )
    )

    # Check if there was an error during scraping
    if result.error:
        console.print(Panel.fit("Error", style="bold red"))
        console.print(f"[red]{result.error}[/red]")
    else:
        console.print(Panel.fit("Metadata", style="bold green"))
        console.print(result.metadata.model_dump_json(indent=2))

        console.print(Panel.fit("Content", style="bold green"))
        md = Markdown(result.content)
        console.print(md, markup=True)
