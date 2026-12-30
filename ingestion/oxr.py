"""Client for SoMarkAI/OXR-1.0's synchronous parsing service."""
import os

import httpx


def recognize(image: bytes, page: int) -> str:
    base = os.getenv("OXR_BASE_URL", "http://127.0.0.1:8001/v1").rstrip("/")
    try:
        response = httpx.post(
            f"{base}/parse/sync",
            files={"file": ("page.png", image, "image/png")},
            data={"api_key": os.getenv("OXR_API_KEY", "dummy"),
                  "output_formats": "markdown",
                  "element_formats": '{"table":"markdown"}'},
            timeout=httpx.Timeout(180, connect=5),
            trust_env=os.getenv("OXR_TRUST_ENV") == "1",
        )
        response.raise_for_status()
        payload = response.json()
        if payload["code"] != 0:
            raise RuntimeError(f"OXR failed on page {page} (code {payload['code']}).")
        markdown = payload["data"]["result"]["outputs"]["markdown"]
        if not isinstance(markdown, str):
            raise TypeError("Expected Markdown text")
        return markdown.strip()
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"OXR returned HTTP {exc.response.status_code} on page {page}.") from exc
    except httpx.TimeoutException as exc:
        raise RuntimeError(f"OXR timed out on page {page}. Check service load and connectivity.") from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"OXR unavailable on page {page}. Check OXR_BASE_URL and the OXR service."
        ) from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid OXR response on page {page}.") from exc
