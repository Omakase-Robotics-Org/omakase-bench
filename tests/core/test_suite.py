"""Suites: published hashes, open suites, publishing a new one."""
import pytest
import yaml

from omakase_bench.core import suite as suites
from omakase_bench.core.suite import SUITES_DIR, find_task, freeze, list_suites, load_suite, published_hashes

PUBLISHED = {"core@1", "core@2", "manip@1", "manip@2", "grip@1", "grip@2", "team@1", "team@2", "games@1", "drafts@0"}


def test_published_suites_have_the_hashes_they_were_published_with():
    recorded = published_hashes()
    assert set(recorded) == PUBLISHED
    for ref in recorded:
        s = load_suite(ref)
        assert s.published and s.intact and s.content_hash == recorded[ref], ref


def test_every_suite_directory_is_published_with_one_version():
    assert {load_suite(str(d)).ref for d in list_suites()} == PUBLISHED
    games = load_suite("games@1")
    assert games.intact and [t.id for t in games.tasks] == ["games/chess"]
    assert (games.path / "chess.yaml").exists()


def test_freeze_publishes_a_suite_and_a_change_to_it_is_noticed(tmp_path):
    s = freeze("starter@1", ["core/cube_to_tray", "core/press_button"], [0, 1, 2], "two tasks", root=tmp_path)
    d = tmp_path / "starter/v1"
    assert s.path == d and sorted(f.name for f in d.iterdir()) == ["cube_to_tray.yaml", "press_button.yaml", "suite.yaml"]
    assert yaml.safe_load((d / "suite.yaml").read_text()) == {
        "id": "starter", "version": 1, "description": "two tasks", "tasks": ["cube_to_tray", "press_button"], "seeds": [0, 1, 2]}
    assert published_hashes(tmp_path) == {"starter@1": s.content_hash} and s.published and s.intact
    assert [t.id for t in s.tasks] == ["core/cube_to_tray", "core/press_button"] and s.seeds == (0, 1, 2)
    with pytest.raises(FileExistsError, match="publish starter@2"):
        freeze("starter@1", ["core/cube_to_tray"], [0], root=tmp_path)
    freeze("starter@2", ["core/cube_to_tray"], [0], root=tmp_path)
    assert list(published_hashes(tmp_path)) == ["starter@1", "starter@2"]
    task = d / "cube_to_tray.yaml"
    task.write_text(task.read_text().replace("sim_seconds: 90", "sim_seconds: 91"))
    changed = load_suite(str(d))
    assert changed.published and not changed.intact
    with pytest.raises(ValueError, match="expected <id>@<version number>"):
        freeze("starter", ["core/cube_to_tray"], [0], root=tmp_path)


def test_a_suite_hash_covers_the_package_definition_of_a_task_it_lists_by_id(tmp_path, monkeypatch):
    d = tmp_path / "open/v0"
    d.mkdir(parents=True)
    (d / "suite.yaml").write_text("id: open\nversion: 0\ntasks: [games/chess]\nseeds: [0]\n")
    definition = tmp_path / "task.yaml"                     # a package's working definition
    definition.write_text(suites.find_task("games/chess").source.read_text())
    monkeypatch.setattr(suites, "_definition", lambda task_id: definition)
    before = load_suite(str(d)).content_hash
    definition.write_text(definition.read_text().replace("max_illegal: 3", "max_illegal: 4"))
    assert load_suite(str(d)).content_hash != before


@pytest.mark.parametrize("name", ["core", "manip", "grip", "team"])
def test_a_reference_without_a_version_names_version_1_and_at_2_names_version_2(name):
    assert load_suite(name).ref == f"{name}@1" and load_suite(f"{name}@2").ref == f"{name}@2"
    for task in load_suite(f"{name}@2").tasks:
        stem = task.id.partition("/")[2]
        assert find_task(task.id).source == SUITES_DIR / name / "v1" / f"{stem}.yaml"
        assert find_task(f"{name}@1/{stem}").source == SUITES_DIR / name / "v1" / f"{stem}.yaml"
        assert find_task(f"{name}@2/{stem}").source == SUITES_DIR / name / "v2" / f"{stem}.yaml"


def test_games_has_version_1_only():
    assert load_suite("games").ref == "games@1"
    assert find_task("games/chess").source == SUITES_DIR / "games/v1/chess.yaml"
    with pytest.raises(KeyError):
        find_task("games@2/chess")


def test_an_unknown_version_or_task_is_an_error():
    for missing in ("core@1/chess_move", "core@9/touch_cube", "core@1/"):
        with pytest.raises(KeyError):
            find_task(missing)


def test_every_published_suite_states_its_default_version():
    names = {r.partition("@")[0] for r in published_hashes()}
    stated = yaml.safe_load((SUITES_DIR / "frozen.yaml").read_text())["defaults"]
    assert set(stated) == names and all(f"{n}@{v}" in published_hashes() for n, v in stated.items())


def test_publishing_a_version_does_not_move_the_default_and_stating_one_does(tmp_path):
    source = str(SUITES_DIR / "core/v1/touch_cube.yaml")
    for version in (1, 2):
        freeze(f"starter@{version}", [source], [0], root=tmp_path)
    assert suites.default_version("starter", tmp_path) == "1"
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text("defaults:\n  starter: 2\n" + frozen.read_text())
    assert suites.default_version("starter", tmp_path) == "2"
    assert suites.default_version("absent", tmp_path) is None


def test_the_home_suite_of_an_id_comes_before_another_suite_that_lists_the_task(tmp_path, monkeypatch):
    monkeypatch.setattr(suites, "SUITES_DIR", tmp_path)
    freeze("core@1", [str(SUITES_DIR / "core/v1/touch_cube.yaml")], [0], root=tmp_path)
    freeze("starter@3", [str(SUITES_DIR / "core/v2/touch_cube.yaml")], [0], root=tmp_path)
    assert suites.find_task("core/touch_cube").source.parent == tmp_path / "core/v1"


def test_a_package_definition_is_published_under_its_tasks_name_and_keeps_the_default(tmp_path, monkeypatch):
    for version in (1, 2):
        package = tmp_path / f"package{version}"
        package.mkdir()
        (package / "task.yaml").write_text((SUITES_DIR / f"core/v{version}/touch_cube.yaml").read_text())
        freeze(f"core@{version}", [str(package / "task.yaml")], [0], root=tmp_path / "suites")
    monkeypatch.setattr(suites, "SUITES_DIR", tmp_path / "suites")
    assert (tmp_path / "suites/core/v2/touch_cube.yaml").is_file()
    assert suites.find_task("core/touch_cube").version == "1.0.0"
    assert suites.find_task("core@2/touch_cube").version == "2.0.0"
