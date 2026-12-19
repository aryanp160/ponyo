from scripts import download_random_images as downloader


def test_clean_text_strips_markup_and_collapses_whitespace():
    assert downloader.clean_text("<span>Photo &amp; landscape</span><br> Author") == (
        "Photo & landscape Author"
    )


def test_random_file_titles_requests_file_namespace(monkeypatch):
    calls = []

    def fake_request(params, delay):
        calls.append(params)
        return {
            "query": {
                "random": [
                    {"title": "File:one.jpg"},
                    {"title": "File:two.png"},
                    {"title": "Category:Not a file"},
                ]
            }
        }

    monkeypatch.setattr(downloader, "request_json", fake_request)
    assert downloader.random_file_titles(0.1) == ["File:one.jpg", "File:two.png"]
    assert calls[0]["list"] == "random"
    assert calls[0]["rnnamespace"] == "6"


def test_image_candidate_accepts_raster_and_rejects_svg_or_small_images():
    page = {
        "title": "File:Example.jpg",
        "imageinfo": [{
            "mime": "image/jpeg",
            "thumburl": "https://upload.wikimedia.org/thumb/example.jpg",
            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Example.jpg",
            "width": 1920,
            "height": 1280,
            "extmetadata": {
                "LicenseShortName": {"value": "CC BY 4.0"},
                "Artist": {"value": "<a>Photographer</a>"},
            },
        }],
    }
    candidate = downloader.image_candidate(page)
    assert candidate is not None
    assert candidate["author"] == "Photographer"
    assert candidate["license"] == "CC BY 4.0"

    page["imageinfo"][0]["mime"] = "image/svg+xml"
    assert downloader.image_candidate(page) is None

    page["imageinfo"][0]["mime"] = "image/jpeg"
    page["imageinfo"][0]["width"] = 64
    assert downloader.image_candidate(page) is None


def test_image_info_batch_failure_falls_back_to_individual_files(monkeypatch):
    calls = []

    def fake_request(params, delay):
        titles = params["titles"].split("|")
        calls.append(titles)
        if len(titles) > 1:
            raise RuntimeError("thumbnail error for one SVG")
        return {
            "query": {
                "pages": [{
                    "title": titles[0],
                    "imageinfo": [{"mime": "image/jpeg"}],
                }]
            }
        }

    monkeypatch.setattr(downloader, "request_json", fake_request)
    pages = downloader.image_info_for_titles(
        ["File:a.jpg", "File:b.jpg"], delay=0.1
    )
    assert [page["title"] for page in pages] == ["File:a.jpg", "File:b.jpg"]
    assert calls == [
        ["File:a.jpg", "File:b.jpg"],
        ["File:a.jpg"],
        ["File:b.jpg"],
    ]
