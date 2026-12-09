import numpy as np
import pytest

from bris import projections

MEPS = "+proj=lcc +lat_0=63.3 +lon_0=15 +lat_1=63.3 +lat_2=63.3 +x_0=0 +y_0=0 +R=6371000 +units=m +no_defs +type=crs"
POLAR = "+proj=stere +lat_0=90 +lat_ts=90 +lon_0=-30 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs +type=crs"


def get_points(num_points=500):
    """Points spread over the Nordic domains"""
    rng = np.random.default_rng(0)
    lats = 50 + 30 * rng.random(num_points)
    lons = -20 + 75 * rng.random(num_points)
    return lons, lats


@pytest.mark.parametrize(
    "proj_str",
    [
        projections.get_proj4_str("meps"),
        projections.get_proj4_str("arome_arctic"),
        projections.get_proj4_str("norkyst_v3"),
        projections.get_proj4_str("nordic_analysis"),
        POLAR,
    ],
)
def test_wind_mapping_is_a_rotation(proj_str):
    """The mapping from east/north to x/y turns the wind and keeps its speed, wherever the
    point is in the projection"""
    lons, lats = get_points()
    e_x, n_x, e_y, n_y = projections.compute_local_mapping_from_lonlat(
        lons, lats, proj_str
    )

    # East and north are perpendicular unit vectors, with north to the left of east
    np.testing.assert_allclose(np.hypot(e_x, e_y), 1, atol=1e-12)
    np.testing.assert_allclose(np.hypot(n_x, n_y), 1, atol=1e-12)
    np.testing.assert_allclose(e_x * n_x + e_y * n_y, 0, atol=1e-6)
    np.testing.assert_allclose(e_x * n_y - n_x * e_y, 1, atol=1e-6)

    rng = np.random.default_rng(1)
    u, v = 30 * rng.standard_normal((2, len(lons)))
    x_wind = e_x * u + n_x * v
    y_wind = e_y * u + n_y * v
    np.testing.assert_allclose(np.hypot(x_wind, y_wind), np.hypot(u, v), rtol=1e-6)


def test_wind_mapping_lambert_angle():
    """On a Lambert conformal grid, true north is turned by sin(lat_0) * (lon - lon_0) against
    the y axis: the angle that MEPS x_wind/y_wind are turned by against east/north"""
    lons, lats = get_points()
    angle = np.radians(np.sin(np.radians(63.3)) * (lons - 15.0))
    e_x, n_x, e_y, n_y = projections.compute_local_mapping_from_lonlat(lons, lats, MEPS)
    np.testing.assert_allclose(e_x, np.cos(angle), atol=1e-6)
    np.testing.assert_allclose(e_y, np.sin(angle), atol=1e-6)
    np.testing.assert_allclose(n_x, -np.sin(angle), atol=1e-6)
    np.testing.assert_allclose(n_y, np.cos(angle), atol=1e-6)


def test_wind_mapping_polar_stereographic_angle():
    """On a polar stereographic grid the angle is lon - lon_0"""
    lons, lats = get_points()
    angle = np.radians(lons + 30.0)
    M = projections.compute_local_mapping_from_lonlat(
        lons, lats, POLAR, return_matrix=True
    )
    assert M.shape == (len(lons), 2, 2)
    np.testing.assert_allclose(M[:, 0, 0], np.cos(angle), atol=1e-6)
    np.testing.assert_allclose(M[:, 1, 0], np.sin(angle), atol=1e-6)
    np.testing.assert_allclose(M[:, 0, 1], -np.sin(angle), atol=1e-6)
    np.testing.assert_allclose(M[:, 1, 1], np.cos(angle), atol=1e-6)


def test_displacement_mapping_has_the_map_scale_factor():
    """Without normalize the mapping is that of displacements, which are stretched by the map
    scale factor of the projection: not what a wind is to be turned with"""
    lons = np.array([15.0, 15.0, 15.0])
    lats = np.array([50.0, 63.3, 75.0])
    e_x, n_x, e_y, n_y = projections.compute_local_mapping_from_lonlat(
        lons, lats, MEPS, normalize=False
    )
    # Lambert conformal: true at the standard parallel, stretched away from it. The steps are
    # taken on the WGS84 ellipsoid, the projection is on a slightly smaller sphere.
    np.testing.assert_allclose(np.hypot(e_x, e_y), [1.0211, 0.9962, 1.0212], atol=5e-4)
    np.testing.assert_allclose(np.hypot(n_x, n_y), [1.0240, 0.9976, 1.0217], atol=5e-4)

    # The directions are those of the normalized mapping
    u_x, _, u_y, _ = projections.compute_local_mapping_from_lonlat(lons, lats, MEPS)
    np.testing.assert_allclose(e_x / np.hypot(e_x, e_y), u_x, atol=1e-12)
    np.testing.assert_allclose(e_y / np.hypot(e_x, e_y), u_y, atol=1e-12)
