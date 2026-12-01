"""
Unit tests for the save_dft_inputs_from_xyz.py input YAML resolution and the ORCA
``%basis`` block it writes into the generated input files.

These cover the ``method`` dispatch (ORCA / VASP), the per-method required fields, the
``input_fpath`` / ``out_dir`` path handling and the optional ``basis`` field.

Nothing here needs a DFT code, the MACE stack or any model files.

Run from the repository root:

    pytest testing/test_dft_inputs.py
"""

from pathlib import Path

import pytest

from react_ml_test_public.helpers import inputs as rmlt_inputs
from react_ml_test_public.helpers.io import (
    format_orca_basis_block,
    format_orca_geom_block,
    format_orca_irc_block,
    insert_orca_input_block,
)
from react_ml_test_public.helpers.settings import DFT_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]

# a single H2 config, as a stand-in for the .xyz being converted
CONFIG = """2
Properties=species:S:1:pos:R:3
H 0.0 0.0 0.0
H 0.0 0.0 0.7
"""

# the minimum an ORCA input YAML needs
BASE_ORCA_BODY = """
method: "orca"
charge: 0
mult: 1
"""


@pytest.fixture(autouse=True)
def _run_from_repo_root(monkeypatch):
    """Resolve the repo-root-relative paths used in the YAML inputs."""
    monkeypatch.chdir(REPO_ROOT)


@pytest.fixture
def config_fpath(tmp_path):
    """A two-config .xyz file to point input_fpath at."""
    fpath = tmp_path / "config.xyz"
    fpath.write_text(CONFIG + CONFIG)
    return fpath


@pytest.fixture
def second_config_fpath(tmp_path):
    """A second, distinctly-named .xyz file, for input_fpaths list tests."""
    fpath = tmp_path / "second_config.xyz"
    fpath.write_text(CONFIG)
    return fpath


def _write_yaml(tmp_path, body):
    fpath = tmp_path / "dft.yaml"
    fpath.write_text(body)
    return str(fpath)


class TestSaveDftInputsYaml:

    def test_orca_defaults(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
""" + BASE_ORCA_BODY)
        resolved = rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

        assert resolved["input_fpath"] == str(config_fpath)
        assert resolved["input_fpaths"] == [str(config_fpath)]
        assert resolved["method"] == "orca"
        assert resolved["charge"] == 0
        assert resolved["mult"] == 1
        # unset: the output root defaults to settings and the config values are left alone
        assert resolved["out_dir"] == DFT_DIR
        assert resolved["n_cores"] is None
        assert resolved["orca_keywords"] is None
        assert resolved["irc"] is None
        assert resolved["geom"] is None
        assert resolved["max_core"] is None
        assert resolved["extra_name_tag"] is None
        # VASP-only settings are not resolved for ORCA
        assert resolved["box_size"] is None
        assert resolved["incar_settings"] is None

    def test_orca_settings_and_out_dir(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
out_dir: "somewhere/else"
n_cores: 16
orca_keywords: ["WB97M-D3BJ", "def2-TZVPPD", "TightSCF", "EnGrad"]
max_core: 4000
extra_name_tag: "wB97M_TZVPPD"
""" + BASE_ORCA_BODY)
        resolved = rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

        assert resolved["out_dir"] == "somewhere/else"
        assert resolved["n_cores"] == 16
        assert resolved["orca_keywords"] == ["WB97M-D3BJ", "def2-TZVPPD", "TightSCF", "EnGrad"]
        assert resolved["max_core"] == 4000.0
        assert resolved["extra_name_tag"] == "wB97M_TZVPPD"

    def test_vasp_settings(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
method: "vasp"
box_size: 50.0
incar_settings:
  ENCUT: 550
  EDIFF: "1E-5"
  SIGMA: 0.1
  ISPIN: 1
""")
        resolved = rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

        assert resolved["method"] == "vasp"
        assert resolved["box_size"] == 50.0
        assert resolved["incar_settings"] == {"ENCUT": 550, "EDIFF": "1E-5", "SIGMA": 0.1, "ISPIN": 1}
        # VASP inputs carry no charge / multiplicity, so neither is required or resolved
        assert resolved["charge"] is None
        assert resolved["mult"] is None

    def test_vasp_incar_settings_are_optional(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
method: "vasp"
box_size: 40.0
""")
        resolved = rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

        assert resolved["incar_settings"] == {}

    def test_input_fpath_relative_to_data_dir(self, tmp_path):
        yaml_fpath = _write_yaml(tmp_path, f"""
data_dir: "{tmp_path}/data"
input_fpath: "test/config.xyz"
""" + BASE_ORCA_BODY)

        # the config lives under <data_dir>/test, not in the cwd, so it is found via data_dir
        (tmp_path / "data" / "test").mkdir(parents=True)
        (tmp_path / "data" / "test" / "config.xyz").write_text(CONFIG)

        resolved = rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

        assert resolved["input_fpath"] == f"{tmp_path}/data/test/config.xyz"

    def test_missing_input_fpath_is_reported(self, tmp_path):
        yaml_fpath = _write_yaml(tmp_path, f"""
data_dir: "{tmp_path}/data"
input_fpath: "test/nope.xyz"
""" + BASE_ORCA_BODY)

        with pytest.raises(ValueError, match="input_fpath not found"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_input_fpaths_list_is_resolved(self, tmp_path, config_fpath, second_config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpaths: ["{config_fpath}", "{second_config_fpath}"]
""" + BASE_ORCA_BODY)
        resolved = rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

        # input_fpath is left unset: input_fpaths is the one list the script loops over
        assert resolved["input_fpath"] is None
        assert resolved["input_fpaths"] == [str(config_fpath), str(second_config_fpath)]

    def test_input_fpath_and_input_fpaths_are_mutually_exclusive(self, tmp_path, config_fpath,
                                                                  second_config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
input_fpaths: ["{second_config_fpath}"]
""" + BASE_ORCA_BODY)

        with pytest.raises(ValueError, match="mutually exclusive"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_missing_input_fpath_and_input_fpaths_is_reported(self, tmp_path):
        yaml_fpath = _write_yaml(tmp_path, BASE_ORCA_BODY)

        with pytest.raises(ValueError, match="Missing required field 'input_fpath'"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_input_fpaths_must_be_a_list(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpaths: "{config_fpath}"
""" + BASE_ORCA_BODY)

        with pytest.raises(ValueError, match="'input_fpaths' must be a non-empty list"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_input_fpaths_must_not_be_empty(self, tmp_path):
        yaml_fpath = _write_yaml(tmp_path, "input_fpaths: []\n" + BASE_ORCA_BODY)

        with pytest.raises(ValueError, match="'input_fpaths' must be a non-empty list"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_input_fpaths_entry_not_found_is_reported(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpaths: ["{config_fpath}", "nope.xyz"]
""" + BASE_ORCA_BODY)

        with pytest.raises(ValueError, match="input_fpath not found: 'nope.xyz'"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_missing_method_is_reported(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
charge: 0
mult: 1
""")

        with pytest.raises(ValueError, match="Missing required field 'method'"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_unknown_method_is_reported(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
method: "gaussian"
""")

        with pytest.raises(ValueError, match="Unrecognised method"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_missing_charge_is_reported_for_orca(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
method: "orca"
mult: 1
""")

        with pytest.raises(ValueError, match="Missing required field 'charge'"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_missing_box_size_is_reported_for_vasp(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
method: "vasp"
""")

        with pytest.raises(ValueError, match="Missing required field 'box_size'"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_orca_keywords_must_be_a_list(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
orca_keywords: "WB97M-D3BJ def2-TZVPPD"
""" + BASE_ORCA_BODY)

        with pytest.raises(ValueError, match="'orca_keywords' must be a list"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_incar_settings_must_be_a_mapping(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
method: "vasp"
box_size: 50.0
incar_settings: ["ENCUT", 550]
""")

        with pytest.raises(ValueError, match="'incar_settings' must be a mapping"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_non_yaml_input_is_reported(self, tmp_path):
        with pytest.raises(ValueError, match="must be a YAML file"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(str(tmp_path / "dft.txt"))

    def test_basis_defaults_to_none(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
""" + BASE_ORCA_BODY)
        resolved = rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

        # unset: no %basis block is written into the generated input
        assert resolved["basis"] is None


class TestSaveDftInputsBasis:
    """The optional ``basis`` field, written into each input as an ORCA %basis block."""

    def _basis_of(self, tmp_path, config_fpath, basis_yaml):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
{basis_yaml}
""" + BASE_ORCA_BODY)
        return rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)["basis"]

    def test_block_key_and_value(self, tmp_path, config_fpath):
        # the spelling used in the mf_mat_react GO_cluster_test_profiles.yaml
        basis = self._basis_of(tmp_path, config_fpath, 'basis: AuxJ "aug-cc-pVTZ/JK"')

        assert basis == [("AuxJ", "aug-cc-pVTZ/JK")]

    def test_value_quoted_as_a_whole(self, tmp_path, config_fpath):
        basis = self._basis_of(tmp_path, config_fpath, 'basis: "AuxJ aug-cc-pVTZ/JK"')

        assert basis == [("AuxJ", "aug-cc-pVTZ/JK")]

    def test_unquoted_value(self, tmp_path, config_fpath):
        basis = self._basis_of(tmp_path, config_fpath, "basis: AuxJ aug-cc-pVTZ/JK")

        assert basis == [("AuxJ", "aug-cc-pVTZ/JK")]

    def test_bare_basis_set_name_is_the_orbital_basis(self, tmp_path, config_fpath):
        basis = self._basis_of(tmp_path, config_fpath, "basis: def2-TZVPPD")

        assert basis == [("Basis", "def2-TZVPPD")]

    def test_key_case_is_normalised(self, tmp_path, config_fpath):
        basis = self._basis_of(tmp_path, config_fpath, 'basis: auxjk "aug-cc-pVTZ/JK"')

        assert basis == [("AuxJK", "aug-cc-pVTZ/JK")]

    def test_mapping(self, tmp_path, config_fpath):
        basis = self._basis_of(tmp_path, config_fpath, """
basis:
  Basis: def2-TZVPPD
  AuxJ: "aug-cc-pVTZ/JK"
  DecontractAuxJ: false
""")

        assert basis == [("Basis", "def2-TZVPPD"),
                         ("AuxJ", "aug-cc-pVTZ/JK"),
                         ("DecontractAuxJ", "False")]

    def test_list(self, tmp_path, config_fpath):
        basis = self._basis_of(tmp_path, config_fpath, """
basis:
  - 'Basis "def2-TZVPPD"'
  - 'AuxJ "aug-cc-pVTZ/JK"'
""")

        assert basis == [("Basis", "def2-TZVPPD"), ("AuxJ", "aug-cc-pVTZ/JK")]

    def test_basis_is_reported_for_vasp(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
method: "vasp"
box_size: 40.0
basis: AuxJ "aug-cc-pVTZ/JK"
""")

        with pytest.raises(ValueError, match="'basis' is only used by the ORCA method"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_empty_value_is_reported(self, tmp_path, config_fpath):
        with pytest.raises(ValueError, match="Missing value for the 'basis' block key"):
            self._basis_of(tmp_path, config_fpath, 'basis: AuxJ ""')

    def test_unknown_entry_type_is_reported(self, tmp_path, config_fpath):
        with pytest.raises(ValueError, match="'basis' entries must be strings or mappings"):
            self._basis_of(tmp_path, config_fpath, "basis: [1, 2]")


class TestSaveDftInputsCalcType:
    """The optional ``calc_type`` field, appending the ORCA job-type keyword."""

    def _resolve(self, tmp_path, config_fpath, extra_yaml):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
{extra_yaml}
""" + BASE_ORCA_BODY)
        return rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_defaults_to_sp_and_leaves_orca_keywords_untouched(self, tmp_path, config_fpath):
        resolved = self._resolve(tmp_path, config_fpath,
                                 'orca_keywords: ["WB97M-D3BJ", "def2-TZVP"]')

        assert resolved["orca_keywords"] == ["WB97M-D3BJ", "def2-TZVP"]
        assert resolved["irc"] is None
        assert resolved["geom"] is None

    def test_opt_appends_opt_keyword(self, tmp_path, config_fpath):
        resolved = self._resolve(tmp_path, config_fpath, """
calc_type: "opt"
orca_keywords: ["WB97M-D3BJ", "def2-TZVP"]
""")

        assert resolved["orca_keywords"] == ["WB97M-D3BJ", "def2-TZVP", "Opt"]

    def test_opt_does_not_duplicate_an_existing_keyword(self, tmp_path, config_fpath):
        resolved = self._resolve(tmp_path, config_fpath, """
calc_type: "opt"
orca_keywords: ["WB97M-D3BJ", "def2-TZVP", "Opt"]
""")

        assert resolved["orca_keywords"] == ["WB97M-D3BJ", "def2-TZVP", "Opt"]

    def test_opt_requires_orca_keywords(self, tmp_path, config_fpath):
        with pytest.raises(ValueError, match="'orca_keywords' must be set explicitly"):
            self._resolve(tmp_path, config_fpath, 'calc_type: "opt"')

    def test_irc_appends_irc_keyword_and_defaults_inithess(self, tmp_path, config_fpath):
        resolved = self._resolve(tmp_path, config_fpath, """
calc_type: "irc"
orca_keywords: ["WB97M-D3BJ", "def2-TZVP"]
irc:
  Hess_Filename: "guajadial_TS_opt_wB97M.hess"
  MaxIter: 250
""")

        assert resolved["orca_keywords"] == ["WB97M-D3BJ", "def2-TZVP", "IRC"]
        assert resolved["irc"] == [("InitHess", "read"),
                                   ("Hess_Filename", "guajadial_TS_opt_wB97M.hess"),
                                   ("MaxIter", "250")]

    def test_irc_inithess_is_not_overridden_if_set(self, tmp_path, config_fpath):
        resolved = self._resolve(tmp_path, config_fpath, """
calc_type: "irc"
orca_keywords: ["WB97M-D3BJ", "def2-TZVP"]
irc:
  InitHess: "calc_numfreq"
  Hess_Filename: "guajadial_TS_opt_wB97M.hess"
""")

        assert resolved["irc"] == [("InitHess", "calc_numfreq"),
                                   ("Hess_Filename", "guajadial_TS_opt_wB97M.hess")]

    def test_irc_hess_filename_is_optional(self, tmp_path, config_fpath):
        # left for save_orca_inputs_from_xyz to fill in per generated config, since one
        # literal filename could not be right for every config in an input_fpaths list
        resolved = self._resolve(tmp_path, config_fpath, """
calc_type: "irc"
orca_keywords: ["WB97M-D3BJ", "def2-TZVP"]
irc:
  MaxIter: 250
""")

        assert resolved["irc"] == [("InitHess", "read"), ("MaxIter", "250")]

    def test_irc_field_requires_calc_type_irc(self, tmp_path, config_fpath):
        with pytest.raises(ValueError, match="'irc' is only used with calc_type: 'irc'"):
            self._resolve(tmp_path, config_fpath, """
orca_keywords: ["WB97M-D3BJ", "def2-TZVP"]
irc:
  Hess_Filename: "guajadial_TS_opt_wB97M.hess"
""")

    def test_ts_opt_appends_optts_keyword(self, tmp_path, config_fpath):
        resolved = self._resolve(tmp_path, config_fpath, """
calc_type: "ts_opt"
orca_keywords: ["WB97M-D3BJ", "def2-TZVP", "TightSCF", "Freq"]
""")

        assert resolved["orca_keywords"] == ["WB97M-D3BJ", "def2-TZVP", "TightSCF",
                                             "Freq", "OptTS"]
        assert resolved["geom"] is None

    def test_ts_opt_does_not_duplicate_an_existing_keyword(self, tmp_path, config_fpath):
        resolved = self._resolve(tmp_path, config_fpath, """
calc_type: "ts_opt"
orca_keywords: ["WB97M-D3BJ", "def2-TZVP", "OptTS"]
""")

        assert resolved["orca_keywords"] == ["WB97M-D3BJ", "def2-TZVP", "OptTS"]

    def test_ts_opt_requires_orca_keywords(self, tmp_path, config_fpath):
        with pytest.raises(ValueError, match="'orca_keywords' must be set explicitly"):
            self._resolve(tmp_path, config_fpath, 'calc_type: "ts_opt"')

    def test_ts_opt_geom_is_optional(self, tmp_path, config_fpath):
        resolved = self._resolve(tmp_path, config_fpath, """
calc_type: "ts_opt"
orca_keywords: ["WB97M-D3BJ", "def2-TZVP"]
""")

        assert resolved["geom"] is None

    def test_ts_opt_geom_without_inhessname_has_no_inhess_line(self, tmp_path, config_fpath):
        resolved = self._resolve(tmp_path, config_fpath, """
calc_type: "ts_opt"
orca_keywords: ["WB97M-D3BJ", "def2-TZVP"]
geom:
  Recalc_Hess: 5
""")

        assert resolved["geom"] == [("Recalc_Hess", "5")]

    def test_ts_opt_geom_inhessname_defaults_inhess_to_read(self, tmp_path, config_fpath):
        resolved = self._resolve(tmp_path, config_fpath, """
calc_type: "ts_opt"
orca_keywords: ["WB97M-D3BJ", "def2-TZVP"]
geom:
  InHessName: "guajadial_constrain_opt_wB97M.hess"
  Recalc_Hess: 5
""")

        assert resolved["geom"] == [("InHess", "Read"),
                                    ("InHessName", "guajadial_constrain_opt_wB97M.hess"),
                                    ("Recalc_Hess", "5")]

    def test_ts_opt_geom_inhess_is_not_overridden_if_set(self, tmp_path, config_fpath):
        resolved = self._resolve(tmp_path, config_fpath, """
calc_type: "ts_opt"
orca_keywords: ["WB97M-D3BJ", "def2-TZVP"]
geom:
  InHess: "calc_anfreq"
  InHessName: "guajadial_constrain_opt_wB97M.hess"
""")

        assert resolved["geom"] == [("InHess", "calc_anfreq"),
                                    ("InHessName", "guajadial_constrain_opt_wB97M.hess")]

    def test_geom_field_requires_calc_type_ts_opt(self, tmp_path, config_fpath):
        with pytest.raises(ValueError, match="'geom' is only used with calc_type: 'ts_opt'"):
            self._resolve(tmp_path, config_fpath, """
orca_keywords: ["WB97M-D3BJ", "def2-TZVP"]
geom:
  Recalc_Hess: 5
""")

    def test_unknown_calc_type_is_reported(self, tmp_path, config_fpath):
        with pytest.raises(ValueError, match="Unrecognised calc_type"):
            self._resolve(tmp_path, config_fpath, 'calc_type: "freq"')

    def test_calc_type_is_reported_for_vasp(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
method: "vasp"
box_size: 40.0
calc_type: "opt"
""")

        with pytest.raises(ValueError, match="'calc_type' is only used by the ORCA method"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_irc_field_is_reported_for_vasp(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
method: "vasp"
box_size: 40.0
irc:
  Hess_Filename: "guajadial_TS_opt_wB97M.hess"
""")

        with pytest.raises(ValueError, match="'irc' is only used by the ORCA method"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)

    def test_geom_field_is_reported_for_vasp(self, tmp_path, config_fpath):
        yaml_fpath = _write_yaml(tmp_path, f"""
input_fpath: "{config_fpath}"
method: "vasp"
box_size: 40.0
geom:
  Recalc_Hess: 5
""")

        with pytest.raises(ValueError, match="'geom' is only used by the ORCA method"):
            rmlt_inputs.resolve_save_dft_inputs_yaml(yaml_fpath)


class TestOrcaGeomBlock:

    def test_block_lines(self):
        block = format_orca_geom_block([("InHess", "Read"),
                                        ("InHessName", "guajadial_constrain_opt_wB97M.hess"),
                                        ("Recalc_Hess", "5")])

        assert block == ('%geom\n'
                         '  InHess Read\n'
                         '  InHessName "guajadial_constrain_opt_wB97M.hess"\n'
                         '  Recalc_Hess 5\n'
                         'end\n')

    def test_block_is_inserted_after_the_simple_input_line(self, tmp_path):
        inp_fpath = tmp_path / "config_0_orca.inp"
        inp_fpath.write_text("! WB97M-D3BJ def2-TZVP OptTS\n"
                             "%pal\nnprocs 16\nend\n"
                             "*xyz 0 1\nH 0.0 0.0 0.0\n*\n")

        insert_orca_input_block(str(inp_fpath),
                                format_orca_geom_block([("Recalc_Hess", "5")]))

        assert inp_fpath.read_text() == (
            "! WB97M-D3BJ def2-TZVP OptTS\n"
            "%geom\n"
            "  Recalc_Hess 5\n"
            "end\n"
            "%pal\nnprocs 16\nend\n"
            "*xyz 0 1\nH 0.0 0.0 0.0\n*\n")


class TestOrcaIrcBlock:

    def test_block_lines(self):
        block = format_orca_irc_block([("InitHess", "read"),
                                       ("Hess_Filename", "guajadial_TS_opt_wB97M.hess"),
                                       ("MaxIter", "250")])

        assert block == ('%irc\n'
                         '  InitHess read\n'
                         '  Hess_Filename "guajadial_TS_opt_wB97M.hess"\n'
                         '  MaxIter 250\n'
                         'end\n')

    def test_block_is_inserted_after_the_simple_input_line(self, tmp_path):
        inp_fpath = tmp_path / "config_0_orca.inp"
        inp_fpath.write_text("! WB97M-D3BJ def2-TZVP IRC\n"
                             "%pal\nnprocs 16\nend\n"
                             "*xyz 0 1\nH 0.0 0.0 0.0\n*\n")

        insert_orca_input_block(str(inp_fpath),
                                format_orca_irc_block([("InitHess", "read"),
                                                       ("Hess_Filename", "name.hess")]))

        assert inp_fpath.read_text() == (
            "! WB97M-D3BJ def2-TZVP IRC\n"
            "%irc\n"
            "  InitHess read\n"
            '  Hess_Filename "name.hess"\n'
            "end\n"
            "%pal\nnprocs 16\nend\n"
            "*xyz 0 1\nH 0.0 0.0 0.0\n*\n")


class TestOrcaBasisBlock:

    def test_block_lines(self):
        block = format_orca_basis_block([("Basis", "def2-TZVPPD"),
                                         ("AuxJ", "aug-cc-pVTZ/JK")])

        assert block == ('%basis\n'
                         '  Basis "def2-TZVPPD"\n'
                         '  AuxJ "aug-cc-pVTZ/JK"\n'
                         'end\n')

    def test_booleans_are_left_unquoted(self):
        # ORCA takes the Decontract* switches as bare booleans, not quoted strings
        block = format_orca_basis_block([("DecontractAuxJ", False),
                                         ("DecontractBas", "false")])

        assert block == '%basis\n  DecontractAuxJ false\n  DecontractBas false\nend\n'

    def test_block_is_inserted_after_the_simple_input_line(self, tmp_path):
        # the shape of the file autode's ORCA wrapper generates: the ! line, blocks, coords
        inp_fpath = tmp_path / "config_0_orca.inp"
        inp_fpath.write_text("! WB97M-D3BJ def2-TZVPPD TightSCF EnGrad\n"
                             "%scf \nmaxiter 250 \nend\n"
                             "*xyz 0 1\nH 0.0 0.0 0.0\n*\n")

        insert_orca_input_block(str(inp_fpath),
                                format_orca_basis_block([("AuxJ", "aug-cc-pVTZ/JK")]))

        assert inp_fpath.read_text() == (
            "! WB97M-D3BJ def2-TZVPPD TightSCF EnGrad\n"
            "%basis\n"
            '  AuxJ "aug-cc-pVTZ/JK"\n'
            "end\n"
            "%scf \nmaxiter 250 \nend\n"
            "*xyz 0 1\nH 0.0 0.0 0.0\n*\n")
