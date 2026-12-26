"""Settings files are read as 1.x's read_settings_file reads them, whichever file it is."""

import pandas as pd
import pytest

from asim_core.spec.legacy import left_out, load_global_constants, load_top_settings, read_settings


def write(folder, name, text):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text)


def test_inherit_settings_fills_in_from_the_next_folder(tmp_path):
    region, base = tmp_path / "region", tmp_path / "base"
    write(region, "constants.yaml", "inherit_settings: True\nTRANSIT_SCALE_FACTOR: 1\n")
    write(base, "constants.yaml", "TRANSIT_SCALE_FACTOR: 100\nPTYPE_FULL: 1\n")
    assert load_global_constants([region, base]) == {"TRANSIT_SCALE_FACTOR": 1, "PTYPE_FULL": 1}
    # without the directive, the first file is the whole of it (as before)
    write(region, "constants.yaml", "TRANSIT_SCALE_FACTOR: 1\n")
    assert load_global_constants([region, base]) == {"TRANSIT_SCALE_FACTOR": 1}


def test_a_chain_of_three_and_inheriting_a_named_file(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    write(a, "m.yaml", "inherit_settings: True\nX: a\n")
    write(b, "m.yaml", "inherit_settings: True\nX: b\nY: b\n")
    write(c, "m.yaml", "X: c\nY: c\nZ: c\n")
    assert read_settings([a, b, c], "m.yaml") == {"X": "a", "Y": "b", "Z": "c"}
    write(a, "settings_mp.yaml", "inherit_settings: m.yaml\nmultiprocess: True\n")  # 1.x's settings_mp.yaml
    assert read_settings([a, b, c], "settings_mp") == {"multiprocess": True, "X": "a", "Y": "b", "Z": "c"}


def test_include_settings_and_missing_files(tmp_path):
    a = tmp_path / "a"
    write(a, "joint_tour_destination.yaml", "include_settings: non_mandatory_tour_destination.yaml\n")
    write(a, "non_mandatory_tour_destination.yaml", "SAMPLE_SIZE: 30\n")
    assert read_settings([a], "joint_tour_destination.yaml") == {"SAMPLE_SIZE": 30}
    write(a, "bad.yaml", "include_settings: x.yaml\nSAMPLE_SIZE: 3\n")
    with pytest.raises(ValueError, match="alone"):
        read_settings([a], "bad.yaml")
    write(a, "loop.yaml", "include_settings: loop.yaml\n")
    with pytest.raises(ValueError, match="each other"):
        read_settings([a], "loop.yaml")
    with pytest.raises(FileNotFoundError):
        read_settings([a], "nothing.yaml")
    assert read_settings([a], "nothing.yaml", mandatory=False) == {}


def test_settings_files_read_as_utf8_or_the_system_encoding(tmp_path, monkeypatch):
    """UTF-8 (YAML's encoding) whatever the system; a file that isn't UTF-8 (Windows Notepad's "ANSI")
    falls back to the system's encoding, as 1.x opens settings files (here Windows' usual cp1252)."""
    import locale

    from asim_core.files import read_text
    from asim_core.spec.legacy import read_yaml

    (tmp_path / "utf8.yaml").write_bytes("label: Zürich – downtown  # a comment with → and µ\n".encode("utf-8"))
    assert read_yaml(tmp_path / "utf8.yaml") == {"label": "Zürich – downtown"}
    (tmp_path / "ansi.yaml").write_bytes("label: café\n".encode("cp1252"))  # not valid UTF-8
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "cp1252")
    assert read_text(tmp_path / "ansi.yaml") == "label: café\n"
    assert read_yaml(tmp_path / "ansi.yaml") == {"label": "café"}


def test_settings_asim_core_doesnt_have_are_named(tmp_path):
    """What the model's settings ask of 1.x that a run leaves out; not what is off, tunes 1.x or is supported."""
    write(tmp_path, "settings.yaml", "trace_hh_id: 12\nwrite_raw_tables: False\nchunk_size: 5\nresume_after: _\n"
                                     "use_explicit_error_terms: True\n")
    assert left_out(load_top_settings([tmp_path])) == [
        "trace_hh_id: no trace files are written for the household"]


def test_tables_without_a_file_are_in_the_input_store(tmp_path):
    """1.x's input_store: an HDF5 file with the tables whose input_table_list entries name no file."""
    pytest.importorskip("tables")
    from asim_core.inputs import input_tables_from_settings, read_table

    write(tmp_path, "settings.yaml", "input_store: all.h5\ninput_table_list:\n"
                                     "  - {tablename: households, h5_tablename: hh}\n"
                                     "  - {tablename: persons, filename: persons.csv}\n")
    pd.DataFrame({"household_id": [3, 5], "income": [10.5, 20.0]}).to_hdf(tmp_path / "all.h5", key="hh")
    households, persons = input_tables_from_settings([tmp_path])
    assert (households.filename, persons.filename) == ("all.h5", "persons.csv")
    assert read_table(households, [tmp_path])[0].to_pydict() == {"household_id": [3, 5], "income": [10.5, 20.0]}
