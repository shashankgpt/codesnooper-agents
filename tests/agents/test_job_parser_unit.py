from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.agents.job_parser_agent import JobParserAgent, validate_public_http_url
from app.config import Settings
from app.controllers.job_parser_controller import JobParserController
from app.models.jobs import JobParseJobRequest, ParsedJobDetails


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://127.0.0.1:8000/secret",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.12/internal",
        "http://192.168.1.50/jobs",
        "http://metadata.google.internal/computeMetadata/v1/",
        "file:///etc/passwd",
        "ftp://example.com/job.txt",
        "https://user:pass@example.com/job",
    ],
)
async def test_validate_public_http_url_blocks_ssrf_targets(unsafe_url: str) -> None:
    """SSRF guard rejects loopback, link-local, RFC1918, metadata, and non-http(s) URLs."""
    with pytest.raises(ValueError):
        await validate_public_http_url(unsafe_url)


@pytest.mark.asyncio
async def test_job_parser_agent_scrapes_html_and_parses_structured_details() -> None:
    """Verify URL fetch extracts BeautifulSoup + JSON-LD content and returns ParsedJobDetails."""
    html = """
    <html>
      <head>
        <title>Senior Backend Engineer - Acme Corp</title>
        <script type="application/ld+json">{"@type":"JobPosting","title":"Senior Backend Engineer"}</script>
      </head>
      <body>
        <nav>Skip nav</nav>
        <main>
          <h1>Senior Backend Engineer</h1>
          <p>Acme Corp is hiring a Senior Backend Engineer to scale Go and Kafka pipelines.</p>
          <ul>
            <li>Required: Go, Kafka, PostgreSQL</li>
            <li>Nice to have: Kubernetes</li>
          </ul>
        </main>
        <footer>Copyright Acme</footer>
      </body>
    </html>
    """
    fake_response = httpx.Response(
        status_code=200,
        text=html,
        request=httpx.Request("GET", "https://jobs.example.com/123"),
    )

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=fake_response)

    llm_details = ParsedJobDetails(
        job_title="Senior Backend Engineer",
        company="Acme Corp",
        required_skills=["Go", "Kafka", "PostgreSQL"],
        nice_to_have_skills=["Kubernetes"],
        experience_level="senior",
        keywords=["Distributed Systems", "Pipelines"],
        technologies=["Go", "Kafka", "PostgreSQL", "Kubernetes"],
        summary="Build and scale Go and Kafka payment pipelines at Acme Corp.",
        cleaned_description="Acme Corp is hiring a Senior Backend Engineer to scale Go and Kafka pipelines.",
    )
    mock_structured = AsyncMock()
    mock_structured.ainvoke = AsyncMock(return_value=llm_details)
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured

    agent = JobParserAgent(model_name="gemini")
    with (
        patch("app.agents.job_parser_agent.httpx.AsyncClient", return_value=mock_client),
        patch("app.agents.base.create_llm_for_provider", return_value=mock_llm),
    ):
        parsed = await agent.parse_job(job_url="https://jobs.example.com/123")

    assert parsed.job_title == "Senior Backend Engineer"
    assert parsed.company == "Acme Corp"
    assert parsed.required_skills == ["Go", "Kafka", "PostgreSQL"]
    assert parsed.source_url == "https://jobs.example.com/123"
    human_prompt = str(mock_structured.ainvoke.call_args[0][0][1].content)
    assert "Skip nav" not in human_prompt
    assert "STRUCTURED JOB METADATA" in human_prompt


@pytest.mark.asyncio
async def test_job_parser_agent_blocks_redirect_to_loopback() -> None:
    """Redirect from a public URL to 127.0.0.1 is rejected by SSRF validation."""
    redirect_response = httpx.Response(
        status_code=302,
        headers={"location": "http://127.0.0.1/internal-secret"},
        request=httpx.Request("GET", "https://jobs.example.com/redirect"),
    )
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=redirect_response)

    agent = JobParserAgent()
    with (
        patch("app.agents.job_parser_agent.httpx.AsyncClient", return_value=mock_client),
        pytest.raises(ValueError, match="Unsafe or private"),
    ):
        await agent.parse_job(job_url="https://jobs.example.com/redirect")


@pytest.mark.asyncio
async def test_job_parser_agent_raises_actionable_error_on_blocked_board() -> None:
    """HTTP 403/999 returns clear fallback ValueError asking user to paste JD."""
    blocked_response = httpx.Response(
        status_code=999,
        text="Blocked",
        request=httpx.Request("GET", "https://www.linkedin.com/jobs/view/123"),
    )
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.get = AsyncMock(return_value=blocked_response)

    agent = JobParserAgent()
    with (
        patch("app.agents.job_parser_agent.httpx.AsyncClient", return_value=mock_client),
        pytest.raises(ValueError, match="blocked automated fetching"),
    ):
        await agent.parse_job(job_url="https://www.linkedin.com/jobs/view/123")


@pytest.mark.asyncio
async def test_job_parser_controller_parses_raw_description_and_completes_job() -> None:
    """Providing job_description bypasses HTTP fetch and completes resume_parse_jobs/{job_id}."""
    controller = JobParserController(Settings())
    parsed = ParsedJobDetails(
        job_title="AI Engineer",
        company="StartupAI",
        required_skills=["Python", "LangGraph"],
        technologies=["Python", "LangGraph", "FastAPI"],
        summary="Build multi-agent LLM pipelines.",
        cleaned_description="Hiring an AI Engineer fluent in Python and LangGraph.",
    )

    with (
        patch.object(controller.agent, "parse_job", new_callable=AsyncMock, return_value=parsed),
        patch(
            "app.controllers.job_parser_controller.firebase_service.async_merge",
            new_callable=AsyncMock,
        ) as mock_merge,
    ):
        req = JobParseJobRequest(
            uid="uid-123",
            job_description="Hiring an AI Engineer fluent in Python and LangGraph.",
        )
        result = await controller.parse_job(req, "job-parse-1")

    assert result["success"] is True
    assert result["job"]["jobTitle"] == "AI Engineer"
    assert result["job"]["requiredSkills"] == ["Python", "LangGraph"]
    mock_merge.assert_awaited_once()
    job_path, job_doc = mock_merge.call_args[0]
    assert job_path == "resume_parse_jobs/job-parse-1"
    assert job_doc["status"] == "completed"
