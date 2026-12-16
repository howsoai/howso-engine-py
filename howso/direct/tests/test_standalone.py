from pathlib import Path

import pytest
from pytest_mock import MockFixture

from amalgam.api import Amalgam
from howso.engine import Trainee
from howso.client.base import AbstractHowsoClient
from howso.client.exceptions import HowsoError, UnsupportedArgumentWarning
from howso.direct import HowsoDirectClient
from howso.direct.client import GARBAGE_COLLECTION_KEY
from howso.utilities.testing import get_configurationless_test_client


@pytest.fixture
def client(tmp_path: Path):
    """Direct client instance using latest binaries."""
    # Get the Amalgam library type set by the user config if it exists
    return get_configurationless_test_client(client_class=HowsoDirectClient,
                                             verbose=True, trace=True, default_persist_path=tmp_path)


def test_direct_client(client: HowsoDirectClient):
    """Sanity check client instantiation."""
    assert isinstance(client.amlg, Amalgam)
    version = client.get_version()
    assert version.get('client') is not None


@pytest.mark.parametrize(('filename', 'truthiness'), (
    ('./banana.txt', True),
    ('./ba\nana.txt', True),
    ('./bañän🤣a.txt', True),
    ('./banana\0.txt', False),
))
def test_check_name_valid_for_save(client, filename, truthiness):
    """Ensure that the internal function `check_name_valid_for_save` works."""
    assert client.check_name_valid_for_save(filename, clobber=True)[0] == truthiness


@pytest.mark.parametrize(
    ("trainee_id", "trainee_name", "truthiness"),
    (
        (None, "banana", True),
        (None, "ba\nana", True),
        (None, "bañän🤣a", True),
        (None, "abc/test", False),
        (None, "abc:test", False),
        (None, "abc\0test", False),
        ("foo", "abc/test", True),
        ("foo", "abc:test", True),
        ("foo", "abc", True),
        ("abc:test", "foo", False),
        ("abc/test", "foo", False),
    ),
)
def test_trainee_valid_for_save(client, trainee_id, trainee_name, truthiness):
    """Ensure trainee filename validation applies to id or name as expected."""
    if truthiness:
        try:
            trainee = client.create_trainee(id=trainee_id, name=trainee_name)
            assert trainee is not None
        finally:
            client.delete_trainee(trainee_id or trainee_name)
    else:
        with pytest.raises(HowsoError, match="Trainee file name"):
            trainee = client.create_trainee(id=trainee_id, name=trainee_name)


def test_persistence_always(client: HowsoDirectClient, tmp_path: Path):
    """Test that persist-always mode creates a file on disk."""
    trainee = client.create_trainee(persistence='always')
    trainee_path = tmp_path / f"{trainee.id}.caml"
    client.set_feature_attributes(trainee.id, {"x": {"type": "continuous"}})
    assert trainee_path.exists()


def test_persistence_always_file_size(client: HowsoDirectClient, tmp_path: Path):
    """Test the file size in persist-always mode."""
    # More specifically: since this now runs in transactional mode, we expect
    # each action to make the file incrementally larger, until the library
    # chooses to compact.  But it should never reach 2x the original file
    # size.
    trainee = client.create_trainee(persistence='always')
    trainee_path = tmp_path / f"{trainee.id}.caml"
    client.set_feature_attributes(trainee.id, {"x": {"type": "continuous"}})
    assert trainee_path.exists()
    base_size = trainee_path.stat().st_size
    old_size = base_size
    while True:
        client.train(trainee.id, [[0.0]], ['x'])
        new_size = trainee_path.stat().st_size
        assert new_size < 2 * base_size
        if new_size < old_size:
            break  # the library has compacted
        old_size = new_size


def test_load_subtrainee_from_memory(client: HowsoDirectClient, tmp_path: Path) -> None:
    """Test loading a parent and child trainee both from memory."""
    # Regression test for #24706
    features = { "x": { "type": "continuous" }}

    t1 = client.create_trainee(features=features)
    client.train(t1.id, cases=[[1]], features=["x"])
    client.persist_trainee(t1.id)
    caml1 = (tmp_path / f"{t1.id}.caml").read_bytes()
    client.delete_trainee(t1.id)

    t2 = client.create_trainee(features=features)
    client.train(t2.id, cases=[[2]], features=["x"], start_index=1)
    client.persist_trainee(t2.id)
    caml2 = (tmp_path / f"{t2.id}.caml").read_bytes()
    client.delete_trainee(t2.id)

    client.create_trainee_from_memory("test", caml1, file_type="caml")
    try:
        client.create_trainee_from_memory("test", caml2, file_type="caml", path=[])
        client.combine_trainee_with_subtrainees("test")

        df = client.get_cases("test")
        assert df["features"] == ["x"]
        assert df["cases"] == [[1], [2]]
    finally:
        client.delete_trainee("test")


def test_resolve_feature_attributes_uncached(client: HowsoDirectClient) -> None:
    """Test resolving feature attributes of a Trainee that is not in the cache."""
    features = {"x": {"type": "continuous"}}
    trainee = client.create_trainee(features=features)
    try:
        client.release_trainee_resources(trainee.id)
        assert trainee.id not in client.trainee_cache

        assert client.resolve_feature_attributes(trainee.id)["x"]["type"] == "continuous"
        assert trainee.id in client.trainee_cache
    finally:
        client.delete_trainee(trainee.id)


def test_persistence_fails(mocker: MockFixture, client: HowsoDirectClient) -> None:
    """Test persist raises when unable to write file."""
    features = {"x": {"type": "continuous"}}
    t1 = client.create_trainee(features=features)
    client.train(t1.id, cases=[[1]], features=["x"])

    def mock_store_entity(*args, **kwargs):
        return False

    mocker.patch.object(client.amlg, "store_entity", side_effect=mock_store_entity)

    resolved_path = client.resolve_trainee_filepath(t1.id)

    with pytest.raises(HowsoError) as error_info:
        client.persist_trainee(t1.id)
    assert error_info.value.code == "persist_failed"
    assert error_info.value.message == f'Failed to write Trainee "{t1.id}" to file path: {resolved_path}'

    with pytest.raises(HowsoError) as error_info:
        client.release_trainee_resources(t1.id)
    assert error_info.value.code == "persist_failed"
    assert error_info.value.message == (
        f'Failed to release resources for Trainee "{t1.id}", could not write Trainee to file path: {resolved_path}'
    )

    assert t1.persistence == "allow"
    t1_new = t1.to_dict()
    t1_new["persistence"] = "always"
    with pytest.raises(HowsoError) as error_info:
        client.update_trainee(t1_new)
    assert error_info.value.code == "persist_failed"


def test_get_num_active_threads(client: HowsoDirectClient):
    """Test the active thread count is reported from the Amalgam library."""
    active_threads = client.get_num_active_threads()
    assert isinstance(active_threads, int)
    assert active_threads >= 1


def test_garbage_collection_params(client: HowsoDirectClient):
    """Test getting and partially updating garbage-collection parameters."""
    original_params = client.get_garbage_collection_params()
    assert "min_gc_nodes_threshold" in original_params
    assert client._garbage_collection_param_names == set(original_params)

    updated_threshold = original_params["min_gc_nodes_threshold"] + 1
    try:
        with pytest.warns(UnsupportedArgumentWarning, match="banana"):
            client.set_garbage_collection_params({
                "min_gc_nodes_threshold": updated_threshold,
                "banana": 1,
            })
        assert client.get_garbage_collection_params() == {
            **original_params,
            "min_gc_nodes_threshold": updated_threshold,
        }
    finally:
        client.set_garbage_collection_params(original_params)
    assert client.get_garbage_collection_params() == original_params


def test_garbage_collection_params_invalid_type(client: HowsoDirectClient):
    """Test that non-mapping garbage-collection parameters are rejected."""
    with pytest.raises(TypeError):
        client.set_garbage_collection_params([("min_gc_nodes_threshold", 1)])  # type: ignore


def test_garbage_collection_params_from_config(client: HowsoDirectClient, tmp_path: Path):
    """Test garbage-collection parameters in the Amalgam options are applied on init."""
    original_params = client.get_garbage_collection_params()
    updated_threshold = original_params["min_gc_nodes_threshold"] + 1
    try:
        # Reuse the fixture's library: loading a second Amalgam library variant
        # into the same process is unsupported.
        configured_client = HowsoDirectClient(
            version_check=False,
            default_persist_path=tmp_path,
            amalgam={
                "library_path": client.amlg.library_path,
                GARBAGE_COLLECTION_KEY: {"min_gc_nodes_threshold": updated_threshold},
            },
        )
        assert configured_client.get_garbage_collection_params()["min_gc_nodes_threshold"] == updated_threshold
    finally:
        client.set_garbage_collection_params(original_params)


def test_resolve_persist_path(client: HowsoDirectClient, tmp_path: Path) -> None:
    """The direct client persists to the requested file; the base implementation ignores it with a warning."""
    persist_path = tmp_path / "trainee.caml"
    assert client.resolve_persist_path(str(persist_path)) == persist_path
    with pytest.warns(UnsupportedArgumentWarning, match="`persist_path` is ignored"):
        assert AbstractHowsoClient.resolve_persist_path(client, persist_path) is None


@pytest.mark.parametrize("method", ("create", "copy"))
def test_runtime_matching_library_type_no_warning(client: HowsoDirectClient, method: str):
    """A ``library_type`` matching the loaded library is accepted silently."""
    import warnings
    runtime = {"library_type": "mt" if client.is_multithreaded("") else "st"}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnsupportedArgumentWarning)
        trainee = client.create_trainee(runtime=runtime if method == "create" else None)
        if method == "copy":
            client.copy_trainee(trainee.id, runtime=runtime)


@pytest.mark.parametrize("method", ("create", "copy"))
def test_runtime_mismatched_library_type_warns(client: HowsoDirectClient, method: str):
    """A ``library_type`` that differs from the loaded library warns."""
    runtime = {"library_type": "st" if client.is_multithreaded("") else "mt"}
    with pytest.warns(UnsupportedArgumentWarning, match="does not match the loaded Amalgam library"):
        trainee = client.create_trainee(runtime=runtime if method == "create" else None)
        if method == "copy":
            client.copy_trainee(trainee.id, runtime=runtime)


def test_runtime_unsupported_option_warns(client: HowsoDirectClient):
    """Runtime options other than ``library_type`` warn."""
    runtime = {"scaling": {"resources": {"cpu": {"maximum": 2000}}}}
    with pytest.warns(UnsupportedArgumentWarning, match=r"\['scaling'\] are not implemented"):
        client.create_trainee(runtime=runtime)
