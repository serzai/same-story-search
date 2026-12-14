"""Offline tests for TMDB image validation and caching."""

import email.message
import http.client
from unittest import mock

import fastapi
import pytest

from samestory import posters

PATH = "/oYuLEt3zVCKq57qu2F8dT7NIa6f.jpg"
JPEG = b"\xff\xd8\xffimage"


@pytest.fixture
def origin():
    posters.fetch.cache_clear()
    with mock.patch.object(http.client, "HTTPSConnection") as connect:
        response = connect.return_value.getresponse.return_value
        response.headers = email.message.Message()
        response.headers["Content-Type"] = "image/jpeg"
        response.status = 200
        response.read.return_value = JPEG
        yield connect
    posters.fetch.cache_clear()


def test_cache_avoids_repeated_requests(origin):
    assert posters.fetch(PATH) == posters.fetch(PATH) == JPEG
    origin.assert_called_once_with("image.tmdb.org", timeout=5)
    origin.return_value.request.assert_called_once_with(
        "GET", "/t/p/w342" + PATH
    )


@pytest.mark.parametrize(
    "value", [None, "", "None", "//example.org/x.jpg", "/../x.jpg"]
)
def test_unusable_catalog_paths_are_ignored(value):
    assert posters.valid_path(value) is None


@pytest.mark.parametrize(
    "status,expected", [(404, 404), (302, 502), (500, 502)]
)
def test_errors_are_not_cached_or_redirected(origin, status, expected):
    response = origin.return_value.getresponse.return_value
    response.status = status
    with pytest.raises(fastapi.HTTPException) as error:
        posters.fetch(PATH)
    assert error.value.status_code == expected
    response.status = 200
    assert posters.fetch(PATH) == JPEG
    assert origin.call_count == 2


@pytest.mark.parametrize("body", [b"<html>", JPEG + bytes(posters.MAX_BYTES)])
def test_invalid_or_oversized_images_are_rejected(origin, body):
    origin.return_value.getresponse.return_value.read.return_value = body
    with pytest.raises(fastapi.HTTPException) as error:
        posters.fetch(PATH)
    assert error.value.status_code == 502
