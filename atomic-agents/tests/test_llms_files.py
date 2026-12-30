"""The files made for language models, from the built docs, the framework and the examples."""

import pytest

# Docs tooling: in the development dependencies, absent where only the runtime floors are installed.
pytest.importorskip("markdownify")

import generate_llms_files  # noqa: E402


def test_a_missing_docs_build_stops_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(generate_llms_files, "SINGLEHTML_DIR", tmp_path)

    with pytest.raises(SystemExit, match="make singlehtml"):
        generate_llms_files.extract_documentation_from_html()


def test_a_docs_build_without_a_main_part_stops_the_run(monkeypatch, tmp_path):
    (tmp_path / "index.html").write_text("<html><body>moved</body></html>", encoding="utf-8")
    monkeypatch.setattr(generate_llms_files, "SINGLEHTML_DIR", tmp_path)

    with pytest.raises(SystemExit, match='role="main"'):
        generate_llms_files.extract_documentation_from_html()


@pytest.mark.parametrize(
    ("directory", "make_the_part"),
    [("FRAMEWORK_DIR", "framework_source"), ("ATOMIC_EXAMPLES_DIR", "all_examples")],
)
def test_an_empty_input_folder_stops_the_run(directory, make_the_part, monkeypatch, tmp_path):
    monkeypatch.setattr(generate_llms_files, directory, tmp_path)

    with pytest.raises(SystemExit, match="Nothing to read"):
        getattr(generate_llms_files, make_the_part)()
