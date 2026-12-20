"""CoralNet client tests against hand-written HTML that mimics CoralNet's pages. No network."""

from types import SimpleNamespace

import pytest

from reefwatch.data.coralnet import (
    CoralNetClient,
    FetchError,
    SourcePrivate,
    load_env,
    match_image,
    name_stem,
    parse_page,
)

SEARCH = """<html><body>Showing 1-2 of 2
<a href="/image/101/view/"><img class="thumb" src="t1.jpg" alt="P8280226.JPG"></a>
<a href="/image/102/view/"><img class="thumb" src="t2.jpg" alt="P8280226_b.JPG"></a>
</body></html>"""
VIEW = """<html><body><div id="original_image_container" style="display:none;">
<img src="https://s3.example/media/images/abc.JPG?sig=1"></div>
<img src="https://s3.example/media/images/abc.JPG.800x0_q85.jpg"></body></html>"""
# As CoralNet sends it: the apostrophe arrives as an HTML entity.
PRIVATE = "<p>Sorry, you don&#x27;t have permission to view this page.</p>"


class FakeSession:
    """Returns canned responses by URL substring; records every call."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        for key, resp in self.routes.items():
            if key in url:
                r = resp.pop(0) if isinstance(resp, list) else resp
                return SimpleNamespace(
                    status_code=r[0], text=r[1], content=r[1].encode(), headers={}
                )
        return SimpleNamespace(status_code=404, text="", content=b"", headers={})


def make_client(routes):
    sleeps = []
    t = [0.0]

    def sleep(s):
        sleeps.append(s)
        t[0] += s

    client = CoralNetClient(
        session=FakeSession(routes), sleep=sleep, clock=lambda: t[0], min_interval_s=1.5
    )
    return client, sleeps


def test_name_stem_ignores_extension_and_case():
    # ReefNet stores "P8280226.png" for CoralNet's "P8280226.JPG".
    assert name_stem("P8280226.png") == name_stem("P8280226.JPG") == "p8280226"
    assert name_stem("SD_20230310_25 (8) cropped.png") == "sd_20230310_25 (8) cropped"


def test_parse_search_and_exact_stem_match():
    page = parse_page(SEARCH)
    assert page.results == [(101, "P8280226.JPG"), (102, "P8280226_b.JPG")]
    # CoralNet's search is "name contains", so only the exact stem counts as a match.
    assert match_image("p8280226", page.results) == [(101, "P8280226.JPG")]


def test_parse_view_picks_original_not_thumbnail():
    assert parse_page(VIEW).original_url == "https://s3.example/media/images/abc.JPG?sig=1"


def test_find_and_download_flow_is_rate_limited():
    client, sleeps = make_client(
        {
            "/browse/images/": (200, SEARCH),
            "/image/101/view/": (200, VIEW),
            "s3.example": (200, "IMG"),
        }
    )
    found = client.find_image(3412, "P8280226.png")
    assert found == [(101, "P8280226.JPG")]
    assert client.download(client.original_url(101)) == b"IMG"
    # Two CoralNet page requests -> one pause of min_interval_s between them; S3 is not spaced.
    assert sleeps == [1.5]
    assert client.session.calls[0][1] == {"image_name": "p8280226"}


def test_private_source_is_detected():
    client, _ = make_client({"/browse/images/": (200, PRIVATE)})
    with pytest.raises(SourcePrivate):
        client.find_image(1713, "x.png")


def test_server_errors_are_retried_then_fail():
    client, sleeps = make_client({"/browse/images/": (503, "busy")})
    client.max_retries = 2
    with pytest.raises(FetchError):
        client.find_image(1, "x.png")
    assert len(client.session.calls) == 3  # first try + 2 retries
    assert sleeps[-1] > sleeps[0]  # pauses grow


def test_retry_succeeds_after_one_error():
    client, _ = make_client({"/browse/images/": [(503, ""), (200, SEARCH)]})
    assert client.find_image(1, "P8280226.png") == [(101, "P8280226.JPG")]


def test_load_env(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nCORALNET_USERNAME=someone\nCORALNET_PASSWORD="p=w"\n\n')
    monkeypatch.delenv("CORALNET_USERNAME", raising=False)
    monkeypatch.delenv("CORALNET_PASSWORD", raising=False)
    assert load_env(env) == {"CORALNET_USERNAME": "someone", "CORALNET_PASSWORD": "p=w"}
    assert load_env(tmp_path / "missing") == {}


def test_signed_url_query_is_kept_out_of_errors():
    client, _ = make_client({"s3.example": (503, "")})
    client.max_retries = 0
    with pytest.raises(FetchError) as e:
        client.download("https://s3.example/a.JPG?Signature=SECRET&x-amz-security-token=T")
    assert "SECRET" not in str(e.value) and "s3.example/a.JPG" in str(e.value)
