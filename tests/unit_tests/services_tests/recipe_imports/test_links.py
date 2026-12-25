import pytest

from mealie.services.recipe_imports.links import hash_url, normalize_url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://example.com/soup", "https://example.com/soup"),
        ("  https://example.com/soup\n", "https://example.com/soup"),
        ("HTTPS://Example.COM/Soup", "https://example.com/Soup"),
        ("https://example.com", "https://example.com/"),
        ("https://example.com:443/soup", "https://example.com/soup"),
        ("http://example.com:80/soup", "http://example.com/soup"),
        ("https://example.com:8443/soup", "https://example.com:8443/soup"),
        ("http://[2001:DB8::1]:8080/soup", "http://[2001:db8::1]:8080/soup"),
        ("https://User:Pass@Example.com/soup", "https://User:Pass@example.com/soup"),
        ("https://example.com/soup#comments", "https://example.com/soup"),
        ("https://example.com/soup?", "https://example.com/soup"),
        ("https://example.com/soup?utm_source=a&UTM_Medium=b&fbclid=c&gclid=d#e", "https://example.com/soup"),
        ("https://example.com/?p=12&utm_campaign=x&page=2", "https://example.com/?p=12&page=2"),
        # what stays is not encoded again
        ("https://example.com/s%C3%BCp?q=a%20b+c&igsh=1", "https://example.com/s%C3%BCp?q=a%20b+c"),
        ("https://vm.tiktok.com/ZMabc123/?_t=8abc&_r=1", "https://vm.tiktok.com/ZMabc123/"),
        (
            "https://www.tiktok.com/@cook/video/123?is_from_webapp=1&sender_device=pc&web_id=9",
            "https://www.tiktok.com/@cook/video/123",
        ),
        ("https://www.instagram.com/reel/AbC/?igsh=MTIz&utm_source=qr", "https://www.instagram.com/reel/AbC/"),
        ("https://youtu.be/dQw4w9WgXcQ?si=abc", "https://youtu.be/dQw4w9WgXcQ"),
        ("https://www.youtube.com/watch?v=dQw4&feature=share&si=x", "https://www.youtube.com/watch?v=dQw4"),
        ("https://www.facebook.com/reel/1/?__cft__%5B0%5D=x&__tn__=y&mibextid=z", "https://www.facebook.com/reel/1/"),
    ],
)
def test_normalize_url(url: str, expected: str):
    assert normalize_url(url) == expected
    assert normalize_url(expected) == expected
    assert hash_url(url) == hash_url(expected)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("https://example.com/soup", "https://example.com/Soup"),
        ("https://example.com/soup", "https://example.com/soup/"),
        ("https://example.com/soup", "http://example.com/soup"),
        ("https://example.com/soup", "https://www.example.com/soup"),
        ("https://example.com/?p=1", "https://example.com/?p=2"),
        ("https://www.youtube.com/watch?v=a", "https://www.youtube.com/watch?v=b"),
        # these only mean tracking on the site that uses them for it
        ("https://example.com/?s=soup", "https://example.com/?s=stew"),
        ("https://example.com/?source=a", "https://example.com/"),
        ("https://nottiktok.com/?_t=a", "https://nottiktok.com/"),
    ],
)
def test_different_links_stay_different(first: str, second: str):
    assert hash_url(first) != hash_url(second)
