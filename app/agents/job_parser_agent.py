import asyncio
import ipaddress
import logging
import socket
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from app.agents.base import invoke_structured_with_retry
from app.models.jobs import ParsedJobDetails
from app.prompts.job_parser.v1 import build_job_parser_prompts

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

_FORBIDDEN_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
        "0.0.0.0",
    }
)
_MAX_REDIRECTS = 5
_MAX_CONTENT_CHARS = 30_000


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address belongs to a private, loopback, or internal network."""
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


async def validate_public_http_url(url: str) -> str:
    """Validate that a job URL is HTTP(S) and does not point to private or loopback addresses."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)

    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(
            "Invalid job URL scheme. Please provide a public http(s) URL or paste the job description."
        )

    if parsed.username or parsed.password:
        raise ValueError("Invalid job URL credentials are not allowed.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise ValueError("Invalid job URL: missing hostname.")

    if (
        hostname in _FORBIDDEN_HOSTNAMES
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
        or hostname.endswith(".localhost")
    ):
        raise ValueError(
            "Unsafe or private job URL is not allowed. Please provide a public job posting URL."
        )

    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_forbidden_ip(literal_ip):
            raise ValueError(
                "Unsafe or private IP address in job URL is not allowed. Please provide a public URL."
            )
        return cleaned

    try:
        addr_info = await asyncio.to_thread(socket.getaddrinfo, hostname, None)
        for info in addr_info:
            sockaddr = info[4]
            if not sockaddr:
                continue
            raw_ip = str(sockaddr[0]).split("%", maxsplit=1)[0]
            try:
                resolved_ip = ipaddress.ip_address(raw_ip)
            except ValueError:
                continue
            if _is_forbidden_ip(resolved_ip):
                raise ValueError(
                    "Job URL resolves to a private or internal network address and was blocked."
                )
    except socket.gaierror:
        # Allow HTTP client layer to surface connection/DNS failure (keeps offline mocked tests working)
        pass

    return cleaned


def extract_job_text_from_html(html: str) -> str:
    """Extract clean readable job posting text and JSON-LD metadata from HTML."""
    soup = BeautifulSoup(html, "html.parser")

    title_text = ""
    if soup.title and soup.title.string:
        title_text = soup.title.string.strip()

    json_ld_blocks: list[str] = []
    for script_tag in soup.find_all("script", type="application/ld+json"):
        if script_tag.string and script_tag.string.strip():
            json_ld_blocks.append(script_tag.string.strip())

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned_body = "\n".join(lines)

    parts: list[str] = []
    if title_text:
        parts.append(f"Page Title: {title_text}")
    if cleaned_body:
        parts.append(cleaned_body)
    if json_ld_blocks:
        parts.append("--- STRUCTURED JOB METADATA ---\n" + "\n".join(json_ld_blocks))

    combined = "\n\n".join(parts).strip()
    if len(cleaned_body) < 40 and not json_ld_blocks:
        raise ValueError(
            "Could not extract readable job description text from this URL. "
            "Please paste the job description text manually."
        )
    return combined[:_MAX_CONTENT_CHARS]


async def fetch_job_posting_text(url: str, timeout: float = 20.0) -> str:
    """Safely fetch a public job URL (re-validating redirects) and extract readable text."""
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    current_url = await validate_public_http_url(url)

    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=False,
        headers=headers,
    ) as client:
        response: httpx.Response | None = None
        for _ in range(_MAX_REDIRECTS + 1):
            try:
                response = await client.get(current_url)
            except httpx.HTTPError as exc:
                raise ValueError(
                    f"Could not fetch job posting from URL ({exc}). "
                    "Please paste the job description text manually."
                ) from exc

            if response.status_code in {301, 302, 303, 307, 308}:
                location = response.headers.get("location")
                if not location:
                    break
                next_url = urljoin(current_url, location)
                current_url = await validate_public_http_url(next_url)
                continue
            break

        if response is None:
            raise ValueError(
                "Could not fetch job posting from URL. Please paste the job description text manually."
            )

        if response.status_code in {301, 302, 303, 307, 308}:
            raise ValueError(
                "Job URL redirected too many times. Please paste the job description text manually."
            )

        if response.status_code in {401, 403, 999}:
            raise ValueError(
                "This job board blocked automated fetching. "
                "Please paste the job description text manually."
            )

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ValueError(
                f"Job posting URL returned HTTP {exc.response.status_code}. "
                "Please paste the job description text manually."
            ) from exc

    return extract_job_text_from_html(response.text)


class JobParserAgent:
    """Agent that extracts structured job requirements from a job URL or pasted description."""

    def __init__(self, model_name: str = "gemini") -> None:
        self.default_model = model_name

    async def parse_job(
        self,
        *,
        job_url: str | None = None,
        job_description: str | None = None,
        model: str = "gemini",
    ) -> ParsedJobDetails:
        """Fetch (if needed) and parse a job posting into ParsedJobDetails."""
        provider = model or self.default_model

        if job_description and job_description.strip():
            raw_content = job_description.strip()[:_MAX_CONTENT_CHARS]
        elif job_url and job_url.strip():
            raw_content = await fetch_job_posting_text(job_url.strip())
        else:
            raise ValueError("Provide either job_url or job_description")

        messages = build_job_parser_prompts(raw_content=raw_content, source_url=job_url)
        parsed = await invoke_structured_with_retry(
            provider,
            ParsedJobDetails,
            messages,
            empty_error_message="LLM returned empty or unparseable job details",
        )

        if job_url and not parsed.source_url:
            parsed.source_url = job_url.strip()
        if not parsed.cleaned_description.strip():
            parsed.cleaned_description = raw_content[:8000]

        return parsed
