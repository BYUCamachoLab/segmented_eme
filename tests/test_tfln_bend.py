"""Tests for tfln_bend: the published material data and the bend geometry."""
import numpy as np

from tfln_bend import geometry, materials


def test_indices_at_1550():
    """Zelmon's congruent LN and Malitson's fused silica at 1.55 um."""
    n = materials.constant_indices(1.55)
    assert abs(n["ln_o"] - 2.21111) < 1e-5 and abs(n["ln_e"] - 2.13756) < 1e-5
    assert abs(n["box"] - 1.44402) < 1e-5 and n["cvd"] == n["box"]


def test_band_fit_reproduces_the_sellmeier_curves():
    fit = materials.band_fit(1.5, 1.6)
    assert all(fit[film][3] < 1e-5 for film in materials.FILMS)
    lor = materials.index_models("fit", (1.5, 1.6))
    exact = materials.index_models("table")
    wl = np.linspace(1.5, 1.6, 11)
    for film in materials.FILMS:
        assert np.abs(lor[film](wl) - exact[film](wl)).max() < 1e-5


def test_bend_cells_turn_exactly_and_cover_the_path():
    for turn, total in ((False, np.pi / 2), (True, np.pi)):
        cells = geometry.bend_cells(100.0, 120, turn=turn)
        assert np.isclose(sum(c.curvature * c.length for c in cells), total)
        assert np.isclose(sum(c.length for c in cells), geometry.path_length(100.0, turn))
    assert np.isclose(geometry.bend_length(100.0), 196.3495, atol=1e-4)


def test_rotated_tensor_off_diagonal():
    """eps_su = (eps_y - eps_x) sin(theta) cos(theta) for x-cut LN at heading theta."""
    n = materials.ln_xcut(materials.constant_indices(1.55))
    t = geometry.rotated_ln_tensor(np.pi / 4, n)
    assert np.isclose(t[0, 1], (n[1] ** 2 - n[0] ** 2) / 2)


def test_biaxial_film_tensor_keeps_its_principal_values_and_fills_every_element():
    from tfln_bend import biaxial
    chip = biaxial.chip_tensor()
    for heading in np.radians([0, 40, 100]):
        t = geometry.rotated_ln_tensor(heading, chip)
        assert np.allclose(t, t.T) and np.abs(t[np.triu_indices(3, 1)]).min() > 1e-3
        assert np.allclose(np.sqrt(np.linalg.eigvalsh(t)), sorted(biaxial.principal_indices()))
    # Three indices and the diagonal tensor they stand for are the same input.
    idx = (2.2, 2.1, 2.3)
    assert np.allclose(geometry.rotated_ln_tensor(0.7, idx), geometry.rotated_ln_tensor(0.7, np.diag(np.square(idx))))
