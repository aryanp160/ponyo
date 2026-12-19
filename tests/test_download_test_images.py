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
