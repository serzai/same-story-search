"""Fetches small TMDB posters on demand, independently of movie ranking."""

import contextlib
import functools
import http.client
import re

import fastapi

MAX_BYTES = 1024 * 1024


def valid_path(value: object) -> str | None:
    """Keeps a single TMDB filename and rejects missing values and URLs."""
    if isinstance(value, str) and re.fullmatch(
        r"/[A-Za-z0-9]{1,64}\.jpg", value
    ):
        return value
    return None


@functools.lru_cache(maxsize=128)
def fetch(path: str) -> bytes:
    """Caches successful JPEG responses only, without following redirects.

    Args:
        path: Poster path from a row in the local catalog.

    Returns:
        The JPEG bytes for the 342-pixel version.

    Raises:
        fastapi.HTTPException: The file is absent or TMDB did not serve a JPEG.
    """
    if not valid_path(path):
        raise fastapi.HTTPException(404, "Poster not found")
    try:
        connection = http.client.HTTPSConnection("image.tmdb.org", timeout=5)
        with contextlib.closing(connection):
            connection.request("GET", "/t/p/w342" + path)
            response = connection.getresponse()
            if response.status == 404:
                raise fastapi.HTTPException(404, "Poster not found")
            if (
                response.status == 200
                and response.headers.get_content_type() == "image/jpeg"
            ):
                body = response.read(MAX_BYTES + 1)
                if len(body) <= MAX_BYTES and body.startswith(b"\xff\xd8\xff"):
                    return body
    except (OSError, http.client.HTTPException) as error:
        raise fastapi.HTTPException(502, "Poster unavailable") from error
    raise fastapi.HTTPException(502, "Poster unavailable")
