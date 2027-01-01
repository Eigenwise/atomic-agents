# Atomic Forge
Atomic Forge is a collection of tools that can be used with Atomic Agents to extend its functionality and integrate with other services.

**Note:** Atomic Forge is NOT a package, but a folder of downloadable tools. This may seem strange at first, but it improves the developer experience in several ways:

1. **Full Control:** You have full ownership and control over each tool that you download. Do you like the Search tool, but wish it would sort results in a specific way? You can change it without impacting other users! Though if your change is useful for others, feel free to submit a pull request to the Atomic Forge repository.
2. **Dependency Management:** Because the tool resides in your own codebase once downloaded, you have better control over dependencies.
3. **Lightweight:** Because each tool is a standalone component, you can download only the tools that you need, rather than bloating your project with many unnecessary dependencies. After all, you don't need dependencies such as Sympy if you are not using the Calculator tool!

## Using the Atomic Assembler CLI
Please use the [Atomic Assembler CLI](../README.md) as mentioned in the main [README.md](/README.md) for managing and downloading Tools.

## Tools
The Atomic Forge project includes the following tools:

- [arXiv Search](/atomic-forge/tools/arxiv_search/README.md) — search the free arXiv public API for academic papers.
- [BoCha Search](/atomic-forge/tools/bocha_search/README.md)
- [Calculator](/atomic-forge/tools/calculator/README.md)
- [Claude-Mem](/atomic-forge/tools/claude_mem/README.md) — project-isolated persistent memory via Claude-Mem (progressive disclosure recall + opt-in save).
- [Datacircle](/atomic-forge/tools/datacircle/README.md) — Datacircle's GTM API rankings and prices, via the Datacircle API (no API key).
- [DateTime](/atomic-forge/tools/datetime_tool/README.md) — timezone-aware now/parse/convert/shift/diff.
- [deed.page Publisher](/atomic-forge/tools/deed_page/README.md) — publish HTML files to a public URL (no account or key required).
- [Fía Signals](/atomic-forge/tools/fia_signals/README.md)
- [Firecrawl Search](/atomic-forge/tools/firecrawl_search/README.md) — web and news search via the Firecrawl API, with optional page content as Markdown.
- [FXMacroData](/atomic-forge/tools/fxmacrodata/README.md)
- [Hacker News Search](/atomic-forge/tools/hackernews_search/README.md) — search HN stories, comments, Show HN, Ask HN via the free Algolia API.
- [Keenable Search](/atomic-forge/tools/keenable_search/README.md)
- [Outcrawl Search](/atomic-forge/tools/outcrawl_search/README.md)
- [PDF Reader](/atomic-forge/tools/pdf_reader/README.md) — extract text and metadata from a local or remote PDF, with page-range filtering.
- [SearXNG Search](/atomic-forge/tools/searxng_search/README.md)
- [SerpApi Search](/atomic-forge/tools/serpapi_search/README.md) — Google Maps places, Google Shopping products and Google Jobs postings via SerpApi.
- [Serply Search](/atomic-forge/tools/serply_search/README.md)
- [Sofya Search](/atomic-forge/tools/sofya_search/README.md)
- [Tavily Search](/atomic-forge/tools/tavily_search/README.md)
- [Webpage Scraper](/atomic-forge/tools/webpage_scraper/README.md)
- [Weather](/atomic-forge/tools/weather/README.md) — current conditions and forecast via the free Open-Meteo API.
- [Wikipedia Search](/atomic-forge/tools/wikipedia_search/README.md) — search Wikipedia in any language edition (no API key).
- [YouTube Transcript Scraper](/atomic-forge/tools/youtube_transcript_scraper/README.md)

## Creating Custom Tools
Creating your own tools is easy! See the [Creating Tools](/atomic-forge/guides/tool_structure.md) guide for more information.
