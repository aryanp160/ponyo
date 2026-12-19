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


def test_category_pages_walks_subcategories_and_fetches_file_metadata(monkeypatch):
    from scripts import download_test_images as downloader

    calls = []

    def fake_request(params, delay):
        calls.append(params.copy())
        if params.get("list") == "categorymembers":
            title = params["cmtitle"]
            if title == "Category:Root" and "cmcontinue" not in params:
                return {
                    "query": {"categorymembers": [
                        {"title": "File:Root.jpg"},
                        {"title": "Category:Nested"},
                    ]},
                    "continue": {"cmcontinue": "page-two"},
                }
            if title == "Category:Root":
                return {"query": {"categorymembers": [{"title": "File:Page2.png"}]}}
            return {"query": {"categorymembers": [{"title": "File:Nested.webp"}]}}
        titles = params["titles"].split("|")
        return {"query": {"pages": [{"title": title, "imageinfo": [{"mime": "image/jpeg"}]} for title in titles]}}

    monkeypatch.setattr(downloader, "request_json", fake_request)
    pages = downloader.category_pages("Category:Root", delay=0.1)

    assert {page["title"] for page in pages} == {
        "File:Root.jpg", "File:Page2.png", "File:Nested.webp"
    }
    category_calls = [call for call in calls if call.get("list") == "categorymembers"]
    assert len(category_calls) == 3
    assert all(call.get("cmtype") == "file|subcat" for call in category_calls)
    assert any(call.get("cmcontinue") == "page-two" for call in category_calls)


def test_metadata_batch_failure_isolated_to_individual_files(monkeypatch):
    from scripts import download_test_images as downloader

    def fake_request(params, delay):
        titles = params["titles"].split("|")
        if len(titles) > 1:
            raise RuntimeError("bad SVG metadata")
        if titles[0] == "File:bad.svg":
            raise RuntimeError("bad SVG")
        return {"query": {"pages": [{"title": titles[0], "imageinfo": [{"mime": "image/jpeg"}]}]}}

    monkeypatch.setattr(downloader, "request_json", fake_request)
    pages = downloader._image_info_pages(["File:good.jpg", "File:bad.svg"], delay=0.1)
    assert [page["title"] for page in pages] == ["File:good.jpg"]
