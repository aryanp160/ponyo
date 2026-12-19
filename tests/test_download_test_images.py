from scripts.download_test_images import allowed_license, clean_text, image_candidate


def test_allowed_license_accepts_only_suitable_common_free_licenses():
    assert allowed_license("CC0", "https://creativecommons.org/publicdomain/zero/1.0/")
    assert allowed_license("Public domain", "")
    assert allowed_license("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
    assert allowed_license("CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/")
    assert not allowed_license("CC BY-NC 4.0", "https://creativecommons.org/licenses/by-nc/4.0/")
    assert not allowed_license("CC BY-ND 4.0", "https://creativecommons.org/licenses/by-nd/4.0/")
    assert not allowed_license("", "")


def test_clean_text_removes_html():
    assert clean_text("<span>Photo &amp; landscape</span><br>Author") == "Photo & landscape Author"


def test_image_candidate_requires_license_and_raster_format():
    page = {
        "title": "File:Example.jpg",
        "imageinfo": [{
            "mime": "image/jpeg",
            "thumburl": "https://upload.wikimedia.org/thumb/example.jpg",
            "url": "https://upload.wikimedia.org/example.jpg",
            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Example.jpg",
            "extmetadata": {
                "LicenseShortName": {"value": "CC BY 4.0"},
                "LicenseUrl": {"value": "https://creativecommons.org/licenses/by/4.0/"},
                "Artist": {"value": "<a>Photographer</a>"},
            },
        }],
    }
    candidate = image_candidate(page)
    assert candidate is not None
    assert candidate["author"] == "Photographer"
    assert candidate["extension"] == ".jpg"

    page["imageinfo"][0]["extmetadata"]["LicenseShortName"]["value"] = "CC BY-NC 4.0"
    assert image_candidate(page) is None

def test_category_pages_uses_direct_category_members_api(monkeypatch):
    from scripts import download_test_images as downloader

    calls = []

    def fake_request(params, delay):
        calls.append((params, delay))
        if "gcmcontinue" not in params:
            return {
                "query": {"pages": [{"title": "File:A.jpg"}]},
                "continue": {"gcmcontinue": "next-page"},
            }
        return {"query": {"pages": [{"title": "File:B.jpg"}]}}

    monkeypatch.setattr(downloader, "request_json", fake_request)
    pages = downloader.category_pages("Category:Cars", delay=0.1)

    assert [page["title"] for page in pages] == ["File:A.jpg", "File:B.jpg"]
    assert all(call[0]["generator"] == "categorymembers" for call in calls)
    assert all(call[0]["gcmtitle"] == "Category:Cars" for call in calls)


def test_download_defaults_to_category_browsing_without_text_search(monkeypatch, tmp_path):
    from scripts import download_test_images as downloader

    monkeypatch.setattr(downloader, "category_pages", lambda category, delay: [])

    def forbidden_search(term, delay):
        raise AssertionError("CirrusSearch should be opt-in only")

    monkeypatch.setattr(downloader, "search_pages", forbidden_search)
    counts = downloader.populate_dataset(tmp_path, per_genre=1, delay=0.1)
    assert set(counts) == set(downloader.GENRES)
    assert all(count == 0 for count in counts.values())
