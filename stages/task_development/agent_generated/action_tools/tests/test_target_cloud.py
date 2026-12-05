"""Target-only topology correction; no robot commands or model inference."""

from types import SimpleNamespace

import numpy as np
import pytest

from roboeden_action_tools.perception import masked_object_points
from roboeden_action_tools.box_perception import acquire_target
from roboeden_action_tools.target_cloud import TargetCloudOptions, refine_target_cloud
from roboeden_action_tools.timing import Timings


def line(start, count, step=.004):
    return np.column_stack((start + np.arange(count)*step, np.zeros(count), np.ones(count)))


def refine(cloud, count, radius=.01, cap=3, **kwargs):
    return refine_target_cloud(cloud, np.arange(count),
                               options=TargetCloudOptions(radius, cap), **kwargs)


def test_recover_whole_small_near_component_and_remove_far_mask_cluster():
    main, outlier, missed = line(0, 8), line(.2, 2), line(.032, 2)
    cloud = np.concatenate((main, outlier, missed))
    saved = cloud.copy()
    result = refine(cloud, 10)
    assert result.added_indices.tolist() == [10, 11]
    assert result.removed_indices.tolist() == [8, 9]
    assert result.diagnostics["added_clusters"] == result.diagnostics["removed_clusters"] == 1
    np.testing.assert_array_equal(cloud, saved)


def test_residual_table_is_not_cropped_into_a_small_fragment():
    # The table touches the seed, but continues far beyond the local radius.
    cloud = np.concatenate((line(0, 8), line(.032, 200)))
    assert not refine(cloud, 8).added_indices.size
    # Even a generous size budget must not admit a component extending outside.
    assert not refine(cloud, 8, cap=1000).added_indices.size


def test_large_near_component_is_not_recovered():
    main = line(0, 8)
    patch = main.copy(); patch[:, 1] = .006
    result = refine(np.concatenate((main, patch)), 8, cap=3)
    assert not result.added_indices.size


def test_far_unmasked_fragment_is_not_recovered():
    assert not refine(np.concatenate((line(0, 8), line(.2, 2))), 8).added_indices.size


def test_twenty_millimeter_default_preserves_nearby_mask_points():
    cloud = np.concatenate((line(0, 8, step=.001), line(.022, 1)))
    assert TargetCloudOptions().radius_m == .02
    result = refine_target_cloud(cloud, np.arange(len(cloud)))
    assert not result.removed_indices.size
    # Raising the connectivity radius can preserve a false positive as well as
    # a real fragment. The original 1 cm behavior remains available explicitly.
    assert refine(cloud, len(cloud), radius=.01).removed_indices.tolist() == [8]


def test_large_disconnected_surface_and_tied_largest_are_preserved():
    cloud = np.concatenate((line(0, 8), line(.2, 4), line(.4, 2)))
    assert refine(cloud, len(cloud), cap=3).removed_indices.tolist() == [12, 13]
    tied = np.concatenate((line(0, 2), line(.2, 2)))
    result = refine(tied, len(tied), cap=20)
    assert not result.removed_indices.size
    assert result.diagnostics["tied_largest_clusters"] == 2


def test_removed_mask_outlier_does_not_seed_recovery():
    cloud = np.concatenate((line(0, 8), line(.2, 1), line(.204, 2)))
    result = refine(cloud, 9)
    assert result.removed_indices.tolist() == [8]
    assert not result.added_indices.size


def test_radius_and_budget_boundaries_and_disable():
    cloud = np.array([[0., 0., 1.], [0., .004, 1.], [.01, 0., 1.]])
    assert refine(cloud, 2, cap=1).added_indices.tolist() == [2]
    cloud[2, 0] += 1e-8
    assert not refine(cloud, 2, cap=1).added_indices.size
    for radius, cap in [(0, 3), (.01, 0)]:
        result = refine(cloud, 2, radius, cap)
        assert result.keep_indices.tolist() == [0, 1]
        assert result.diagnostics["reason"] == "disabled"


def test_empty_target_never_acquires_an_object():
    result = refine(line(0, 8), 0)
    assert not result.keep_indices.size
    assert result.diagnostics["reason"] == "empty_target"
    assert not refine(np.empty((0, 3)), 0).keep_indices.size


def test_duplicates_do_not_inflate_cluster_budget_and_order_is_stable():
    cloud = np.concatenate((line(0, 8), np.repeat(line(.032, 1), 8, axis=0)))
    result = refine(cloud, 8, cap=1)
    assert result.added_indices.tolist() == list(range(8, 16))
    assert result.keep_indices.tolist() == list(range(16))


def test_rigid_transform_preserves_membership():
    cloud = np.concatenate((line(0, 8), line(.2, 2), line(.032, 2)))
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    a, b = refine(cloud, 10), refine(cloud @ rotation.T + [1.2, -.4, 3], 10)
    np.testing.assert_array_equal(a.keep_indices, b.keep_indices)


def test_ineligible_geometry_does_not_get_cropped_or_recovered():
    cloud = np.concatenate((line(0, 8), line(.032, 2)))
    # One disallowed point rejects the whole residual component, not just that row.
    assert not refine(cloud, 8, eligible_indices=np.arange(9)).added_indices.size


@pytest.mark.parametrize("radius,cap", [(-1, 2), (True, 2), (np.nan, 2),
                                      (np.inf, 2), (.01, -1), (.01, 2.), (.01, True)])
def test_invalid_options(radius, cap):
    with pytest.raises(ValueError):
        TargetCloudOptions(radius, cap)


@pytest.mark.parametrize("indices", [[-1], [9], [1.2], [[0]]])
def test_invalid_indices(indices):
    with pytest.raises(ValueError):
        refine_target_cloud(line(0, 8), indices)


def test_config_and_explicit_override_precedence(tmp_path):
    config = tmp_path/"config.toml"
    config.write_text("schema_version=1\n[pointcloud.target_postprocess]\nradius_m=0.02\nmax_isolated_points=7\n")
    assert TargetCloudOptions.from_config(config) == TargetCloudOptions(.02, 7)
    assert TargetCloudOptions.from_config(config, radius_m=0) == TargetCloudOptions(0, 7)
    assert TargetCloudOptions.from_config(config, max_isolated_points=2) == TargetCloudOptions(.02, 2)
    # Existing deployment configs without the new table retain defined defaults.
    config.write_text("schema_version=1\n")
    assert TargetCloudOptions.from_config(config) == TargetCloudOptions()
    assert TargetCloudOptions.from_config() == TargetCloudOptions()


def frame_and_cloud():
    depth = np.ones((1, 14), dtype=np.float32)
    frame = SimpleNamespace(rgb=np.zeros((1, 14, 3), np.uint8), depth=depth,
                            K=np.diag([250., 250., 1.]), T_world_camera=np.eye(4),
                            pixel_center_offset=0.)
    cloud = line(0, 14)
    mask = np.zeros(depth.shape, bool); mask[0, :8] = True; mask[0, 11:] = True
    return frame, cloud, mask




def test_depth_consistency_and_invalid_depth_still_apply():
    frame, cloud, mask = frame_and_cloud()
    frame.depth[0, 0] = np.nan
    frame.depth[0, 1] = 0
    frame.depth[0, 2] = -1
    frame.depth[0, 3] = 2
    snapshot = SimpleNamespace(images={"camera": frame}, T_world_root=np.eye(4))
    indices = masked_object_points(cloud, snapshot, {"camera": mask}, return_indices=True)
    assert not set(range(4)) & set(indices)






def test_invalid_override_fails_before_inference():
    def forbidden(*args):
        raise AssertionError("Inference must not run")
    with pytest.raises(ValueError, match="radius_m"):
        acquire_target(None, "object", forbidden, Timings(), hints={"camera":(0,0,1,1)}, target_radius_m=-1)


def reference_components(points, radius):
    """Independent all-pairs radius graph used only as a correctness oracle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    edges = cKDTree(points).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges), bool), (edges[:, 0], edges[:, 1])),
                       shape=(len(points), len(points))).tocsr()
    count, labels = connected_components(graph, directed=False)
    return labels, np.bincount(labels, minlength=count)


def assert_same_partition(points, radius):
    from roboeden_action_tools.target_cloud import _components
    labels, sizes = _components(points, radius)
    expected, expected_sizes = reference_components(points, radius)
    # Component identifiers may differ; membership and sizes must not.
    np.testing.assert_array_equal(labels[:, None] == labels, expected[:, None] == expected)
    np.testing.assert_array_equal(np.sort(sizes), np.sort(expected_sizes))


@pytest.mark.parametrize("seed", range(12))
def test_exact_components_match_full_graph_on_dense_sparse_and_transformed_clouds(seed):
    rng = np.random.default_rng(seed)
    cloud = np.concatenate([rng.normal(size=(180, 3)) * .03 + offset for offset in
                            ([0, 0, 0], [.21, 0, 0], [.8, .2, 0])])
    cloud = np.concatenate((cloud, rng.uniform(-1, 1, size=(90, 3))))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    cloud = cloud @ rotation + rng.uniform(-20, 20, size=3)
    rng.shuffle(cloud)
    for radius in (.01, .05, .20):
        assert_same_partition(cloud, radius)


def test_exact_components_find_bridge_missed_by_cell_representatives():
    # Representatives are 1.4 radii apart; non-representatives bridge the cells.
    # Dense occupancy forces the contracted path, not the sparse fallback.
    a = np.column_stack((np.linspace(0, .49, 140), np.zeros(140), np.zeros(140)))
    b = np.column_stack((np.linspace(1.4, 1.01, 140), np.zeros(140), np.zeros(140)))
    assert_same_partition(np.concatenate((a, b)), 1.)


@pytest.mark.parametrize("distance", [np.nextafter(1., 0), 1., np.nextafter(1., np.inf)])
def test_contracted_components_preserve_exact_radius_boundary(distance):
    # Dense first cell, distant representative, and a bridge exactly at radius.
    a = np.column_stack((np.linspace(0, .25, 140), np.zeros(140), np.zeros(140)))
    b = np.column_stack((np.linspace(.25 + distance + .24, .25 + distance, 140),
                         np.zeros(140), np.zeros(140)))
    assert_same_partition(np.concatenate((a, b)), 1.)


def test_dense_components_with_duplicate_coordinates_and_large_offsets():
    cloud = np.concatenate((line(0, 140, .0001), line(.4, 140, .0001)))
    for offset in (0, 1e12):
        assert_same_partition(np.repeat(cloud, 2, axis=0) + offset, .2)


@pytest.mark.parametrize("seed", range(8))
def test_refinement_matches_reference_graph_with_caps_eligibility_and_duplicates(seed, monkeypatch):
    import roboeden_action_tools.target_cloud as target_cloud
    rng = np.random.default_rng(seed)
    cloud = np.concatenate((rng.normal(0, .02, (200, 3)),
                            rng.normal(.3, .02, (200, 3)),
                            rng.uniform(-.2, .8, (40, 3))))
    cloud = np.concatenate((cloud, cloud[:6]))
    selected = rng.choice(len(cloud), size=180, replace=False)
    eligible = np.flatnonzero(rng.random(len(cloud)) > .1)
    options = TargetCloudOptions(.2, [1, 8, 64, 1000][seed % 4])
    actual = refine_target_cloud(cloud, selected, options=options, eligible_indices=eligible)
    monkeypatch.setattr(target_cloud, "_components", reference_components)
    expected = refine_target_cloud(cloud, selected, options=options, eligible_indices=eligible)
    for key in ("keep_indices", "added_indices", "removed_indices"):
        np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))
    assert actual.diagnostics == expected.diagnostics


def test_dense_graph_contracts_without_materializing_original_pair_graph(monkeypatch):
    import roboeden_action_tools.target_cloud as target_cloud
    rng = np.random.default_rng(91)
    cloud = rng.uniform(0, .4, size=(3000, 3))
    original = target_cloud._sparse_components
    graph_sizes = []
    def record(points, radius):
        graph_sizes.append(len(points))
        return original(points, radius)
    monkeypatch.setattr(target_cloud, "_sparse_components", record)
    labels, sizes = target_cloud._components(cloud, .2)
    assert len(sizes) == 1 and sizes[0] == len(cloud)
    assert graph_sizes and max(graph_sizes) <= 64
    assert len(labels) == len(cloud)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_contraction_preserves_supported_coordinate_dtypes(dtype):
    rng = np.random.default_rng(102)
    cloud = (rng.uniform(-10, 10, (900, 3))).astype(dtype)
    assert_same_partition(cloud, 8.)
