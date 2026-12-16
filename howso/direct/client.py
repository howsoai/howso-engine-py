from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping, MutableMapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from copy import deepcopy
from datetime import datetime, UTC
from functools import cached_property
from http import HTTPStatus
import importlib.metadata
import inspect
import json
import logging
import operator
import os
from pathlib import Path
import platform
from typing import Any, cast, Literal
import uuid
import warnings

from amalgam.api import Amalgam
import certifi
from packaging.version import parse as parse_version
from typing_extensions import override
import urllib3
from urllib3.util import Retry, Timeout

from howso import utilities as util
from howso.client import get_configuration_path
from howso.client.api import DEFAULT_ENGINE_PATH
from howso.client.base import AbstractHowsoClient
from howso.client.cache import TraineeCache
from howso.client.configuration import HowsoConfiguration
from howso.client.exceptions import (
    HowsoError,
    HowsoValidationError,
    HowsoWarning,
    NoOngoingTaskError,
    UnsupportedArgumentWarning,
)
from howso.client.schemas import (
    HowsoVersion,
    Project,
    Session,
    Trainee,
    TraineeRuntime,
    TraineeRuntimeOptions,
    TraineeVersion,
)
from howso.client.typing import LibraryType, Persistence, TaskProgress
from howso.direct.schemas import CombineTraineesResult, DirectTrainee
from howso.utilities import HowsoTokenizer, internals, TokenizerProtocol
from howso.utilities.progress import auto_progress
from howso.utilities.random import get_random_seed

# Client version
CLIENT_VERSION = importlib.metadata.version("howso-engine")

# Configure howso base logger
logger = logging.getLogger("howso.direct")

_VERSION_CHECKED = False
DT_FORMAT_KEY = "date_time_format"
DATA_PARAMETERS_KEY = "data_parameters_map"
VERSION_CHECK_HOST = "https://version-check.howso.com"

SUBTRAINEE_CONTAINER = ".trainee_container"
"""The name of the Amalgam entity that contains sub-Trainees in hierarchy."""

GARBAGE_COLLECTION_KEY = "garbage_collection"
"""The key within the Amalgam options that holds garbage-collection parameters."""

# Cache of trainee information shared across client instances
_trainee_cache = TraineeCache()


@contextmanager
def squelch_logs(log_level: int) -> Generator[None, None, None]:
    """Temporarily disable logging at or below the given level."""
    _old_level = logging.root.manager.disable
    logging.disable(log_level)
    try:
        yield
    finally:
        logging.disable(_old_level)


def _is_multithreaded_concurrency(concurrency: bytes | str) -> bool:
    """Report whether an Amalgam concurrency type string names a multi-threaded build."""
    if isinstance(concurrency, bytes):
        concurrency = concurrency.decode("utf-8", errors="replace")
    return concurrency.strip().startswith("MultiThreaded")


class HowsoDirectClient(AbstractHowsoClient):
    """
    The direct Howso client.

    A client which provides access to the Howso Engine endpoints
    via a direct interface using dynamic libraries.

    Parameters
    ----------
    amalgam : Mapping, optional
        Keyword-argument overrides to the underlying Amalgam instance. The
        optional ``garbage_collection`` key is not passed to the Amalgam
        constructor; its value is a mapping of native garbage-collection
        parameters applied via :meth:`set_garbage_collection_params` once
        the Amalgam library is loaded.
    config_path : str or Path or None, optional
        A configuration file in yaml format that specifies Howso engine
        settings.

        If not set, the client will also check in order of precedence:
            - HOWSO_CONFIG environment variable
            - The current directory for howso.yml, howso.yaml, config.yml
            - ~/.howso for howso.yml, howso.yaml, config.yml.
    debug : bool, default False
        Enable debug output.
    default_persist_path : str or Path, optional
        Override the default save location for created Trainees. If not specified the current working
        directory will be used.
    howso_path : str or Path, optional
        Directory path to the Howso caml files. Defaults to the built-in package location.
    howso_fname : str, default "howso.caml"
        Name of the Howso caml file with file extension.
    react_initial_batch_size: int, default 10
        The default number of cases to react to in the first batch
        for calls to :meth:`HowsoDirectClient.react`.
    tokenizer : TokenizerProtocol, default None
        An object that satisfies :class:`howso.client.protocols.TokenizerProtocol`. Provides a tokenizer and
        `detokenize` method for processing tokenizable strings. If not specified, defaults to using
        :class:`howso.utilities.HowsoTokenizer`.
    trace : bool, default False
        When true, enables tracing of Amalgam operations. This will generate an
        execution trace file useful in debugging, the filename will use the
        standard name of `howso_[random 6 byte hex]_execution.trace`.
    train_initial_batch_size: int, default 100
        The default number of cases to train to in the first batch
        for calls to :meth:`HowsoDirectClient.train`.
    verbose : bool, default False
        Set verbose output.
    version_check : bool, default True
        Check if the latest version of Howso engine is installed.
    """

    #: The characters which are disallowed from being a part of a Trainee name or ID.
    BAD_TRAINEE_NAME_CHARS = frozenset(["..", "\\", "/", ":", "\0"])

    #: The supported values of precision for methods that accept it
    SUPPORTED_PRECISION_VALUES = ("exact", "similar")
    INCORRECT_PRECISION_VALUE_WARNING = (
        "Supported values for 'precision' are \"exact\" and \"similar\". The "
        "operation will be completed as if the value of 'precision' is "
        '"exact".'
    )

    def __init__(
        self, *,
        amalgam: Mapping[str, Any] | None = None,
        config_path: Path | str | None = None,
        debug: bool = False,
        default_persist_path: Path | str | None = None,
        howso_path: Path | str = DEFAULT_ENGINE_PATH,
        howso_fname: str = "howso.caml",
        react_initial_batch_size: int = 10,
        tokenizer: TokenizerProtocol | None = None,
        trace: bool = False,
        train_initial_batch_size: int = 100,
        verbose: bool = False,
        version_check: bool = True,
        **kwargs: Mapping[Any, Any]
    ) -> None:
        global _VERSION_CHECKED  # noqa: PLW0603

        # Set the 'howso' logger level to debug
        # Don't alter if level already below debug
        if debug and (logger.level > logging.DEBUG or logger.level == 0):
            logger.setLevel(logging.DEBUG)

        with ThreadPoolExecutor(max_workers=1) as executor:
            if version_check and not _VERSION_CHECKED:
                _VERSION_CHECKED = True  # pyright: ignore[reportConstantRedefinition]
                self.version_check_task = executor.submit(self.check_version)
                self.version_check_task.add_done_callback(self.report_version)

        super().__init__()

        # Show deprecation warnings to the user.
        warnings.filterwarnings("default", category=DeprecationWarning)

        # Load configuration
        config_path = get_configuration_path(config_path, verbose)
        self.configuration = HowsoConfiguration(config_path, verbose=verbose)
        self.debug = debug
        self._trace_enabled = bool(trace)
        self._trace_filename = f"howso_{internals.random_handle()}_execution.trace"
        self._howso_dir = Path(howso_path).expanduser()
        self._howso_filename = howso_fname
        self._howso_ext = Path(self._howso_filename).suffix or ".caml"
        self._react_generative_batch_threshold = 1
        self._react_discriminative_batch_threshold = 10
        self._react_initial_batch_size = react_initial_batch_size
        self._train_initial_batch_size = train_initial_batch_size
        self._tokenizer = tokenizer or HowsoTokenizer()

        if not self._howso_dir.is_dir():
            raise HowsoError(f"The provided 'howso_path' is not a directory: {self._howso_dir}")

        # Determine the default save directory
        if default_persist_path:
            self.default_persist_path = Path(default_persist_path).expanduser()
            logger.debug(f"The Trainee default save directory has been overridden to: {self.default_persist_path}")  # noqa: G004
        else:
            # If no specific location provided, use current working directory.
            self.default_persist_path = Path.cwd()

        if not self.default_persist_path.exists():
            # Make sure persist path exists
            self.default_persist_path.mkdir(parents=True)

        # Resolve path to engine caml
        self._howso_absolute_path = Path(self._howso_dir, self._howso_filename)
        if not self._howso_absolute_path.exists():
            raise HowsoError(f"Howso Engine file does not exist at: {self._howso_absolute_path}")
        logger.debug(f"Using Howso Engine file: {self._howso_absolute_path}")  # noqa: G004

        self.__init_amalgam(amalgam)

        self.begin_session()

    def __init_amalgam(self, options: Mapping[str, Any] | None = None) -> None:
        """Initialize the Amalgam instance."""
        gc_params = None
        if options and GARBAGE_COLLECTION_KEY in options:
            options = dict(options)
            gc_params = options.pop(GARBAGE_COLLECTION_KEY)
        # The parameters to pass to the Amalgam instance
        amlg_params = {
            "library_path": None,
            "gc_interval": 100,
            "sbf_datastore_enabled": None,
            "max_num_threads": None,
            "trace": self._trace_enabled,
            "execution_trace_file": self._trace_filename,
        }
        if options:
            # Merge Amalgam override parameters - favoring the configured params
            if amlg_params_intersection := amlg_params.keys() & options.keys():
                # Warn that there are changes
                logger.warning(
                    f"The following parameters from your configuration will "  # noqa: G004
                    f"override the default Amalgam parameters: {amlg_params_intersection}"
                )
            amlg_params.update(options)
        # Filter out invalid amlg_params, and instantiate
        allowed_amlg_params = inspect.signature(Amalgam).parameters.keys()
        if unknown_amlg_params := set(amlg_params) - set(allowed_amlg_params):
            warnings.warn(
                f"Unknown Amalgam() parameters were specified and ignored: {unknown_amlg_params}",
                UnsupportedArgumentWarning, stacklevel=2)
        amlg_params = {k: v for k, v in amlg_params.items() if k in allowed_amlg_params}
        self.amlg = Amalgam(**amlg_params)  # pyright: ignore[reportArgumentType]
        self._multithreaded = _is_multithreaded_concurrency(self.amlg.get_concurrency_type_string())
        if gc_params:
            self.set_garbage_collection_params(gc_params)

    def _warn_unsupported_runtime(self, runtime: TraineeRuntimeOptions | None) -> None:
        """
        Warn about Trainee runtime options this client cannot honor.

        The Amalgam library is loaded once per client, so ``library_type`` is
        accepted only when it matches the loaded library. Any other runtime
        option is not supported by this client.

        Parameters
        ----------
        runtime : TraineeRuntimeOptions, optional
            The runtime options passed by the caller.
        """
        if not runtime:
            return
        library_type = runtime.get("library_type")
        if library_type is not None:
            loaded_type = "mt" if self._multithreaded else "st"
            if library_type != loaded_type:
                warnings.warn(
                    f'The requested `runtime` library type "{library_type}" does not match the '
                    f'loaded Amalgam library type "{loaded_type}". The `HowsoDirectClient` cannot '
                    'change the library per Trainee. Modify the configuration '
                    '`howso > client_extra_params > amalgam > library_postfix` in "howso.yml" instead.',
                    UnsupportedArgumentWarning,
                    stacklevel=3
                )
        if unsupported := sorted(k for k, v in runtime.items() if k != "library_type" and v is not None):
            warnings.warn(
                f"The `runtime` option(s) {unsupported} are not implemented for the `HowsoDirectClient`.",
                UnsupportedArgumentWarning,
                stacklevel=3
            )

    def check_version(self) -> str | None:
        """Check if there is a more recent version."""
        http = urllib3.PoolManager(cert_reqs="CERT_REQUIRED",
                                   ca_certs=certifi.where(),
                                   retries=Retry(total=1),
                                   timeout=Timeout(total=3),
                                   maxsize=10)
        url = f"{VERSION_CHECK_HOST}/v1/howso-engine?version={CLIENT_VERSION}"
        with squelch_logs(logging.WARNING + 1):
            response = http.request(method="GET", url=url)
        if HTTPStatus.OK <= response.status < HTTPStatus.MULTIPLE_CHOICES:
            payload = json.loads(response.data.decode("utf-8"))
            return payload.get("version")
        raise AssertionError("Not OK response.")

    def report_version(self, task: Future[str | None]) -> None:
        """Report to end-user that there is a newer version available."""
        latest_version = None
        with suppress(Exception):
            latest_version = task.result()
        if latest_version and latest_version != CLIENT_VERSION:
            if parse_version(latest_version) > parse_version(CLIENT_VERSION):
                logger.warning(
                    f"Version {latest_version} of Howso Engine™ is "  # noqa: G004
                    f"available. You are using version {CLIENT_VERSION}.")
            elif parse_version(latest_version) < parse_version(CLIENT_VERSION):
                logger.debug(
                    f"Version {latest_version} of Howso Engine™ is "  # noqa: G004
                    f"available. You are using version {CLIENT_VERSION}. "
                    f"This is a pre-release version.")

    @property
    def react_initial_batch_size(self) -> int:
        """
        The default number of cases in the first react batch.

        Returns
        -------
        int
            The default number of cases to react to in the first batch.
        """
        return self._react_initial_batch_size

    @react_initial_batch_size.setter
    def react_initial_batch_size(self, initial_batch_size: int) -> None:
        """
        Set the default number of cases in the first react batch.

        Parameters
        ----------
        initial_batch_size : int
            The number of cases to react to in the first batch of
            :meth:`HowsoDirectClient.react`.
        """
        if isinstance(initial_batch_size, bool) or not isinstance(initial_batch_size, int):
            raise TypeError("The initial batch size must be an integer.")
        self._react_initial_batch_size = initial_batch_size

    @property
    def train_initial_batch_size(self) -> int:
        """
        The default number of cases in the first train batch.

        Returns
        -------
        int
            The default number of cases to train in the first batch.
        """
        return self._train_initial_batch_size

    @train_initial_batch_size.setter
    def train_initial_batch_size(self, initial_batch_size: int) -> None:
        """
        Set the default number of cases in the first train batch.

        Parameters
        ----------
        initial_batch_size : int
            The number of cases to train in the first batch of
            :meth:`HowsoDirectClient.train`.
        """
        # bool is a subclass of int, but True/False are not valid batch sizes
        if isinstance(initial_batch_size, bool) or not isinstance(initial_batch_size, int):
            raise TypeError("The initial batch size must be an integer.")
        self._train_initial_batch_size = initial_batch_size

    @property
    def active_session(self) -> Session:
        """
        Return the active session.

        Returns
        -------
        howso.client.schemas.Session
            The active session instance.
        """
        return deepcopy(self._active_session)

    @property
    def trainee_cache(self) -> TraineeCache:
        """
        Return the trainee cache.

        Returns
        -------
        howso.client.cache.TraineeCache
            The trainee cache.
        """
        return _trainee_cache

    def _deserialize(self, label: str, payload: str | bytes | None) -> Any:
        """Deserialize engine response."""
        if payload is None or len(payload) == 0:
            return None
        try:
            data = json.loads(payload)
            if isinstance(data, list):
                status = data[0]
                data = data[1]
                if status != 1:
                    # If result is an error, raise it
                    # Error detail can be either a string or a list of strings
                    detail = data.get("detail") or []
                    if detail:
                        if isinstance(detail, list):
                            # Use first error only
                            detail = detail[0]
                        code = data.get("code")
                        errors = data.get("errors")
                        if errors or code == "invalid":
                            ex = HowsoValidationError(detail, code=code, errors=errors)
                            if self.verbose and errors:
                                # Print all the validation errors in verbose mode
                                errors = "\n  - ".join(ex.messages())
                                print(f"The following validation errors occurred in {label}:\n  - {errors}")
                            raise ex  # noqa: TRY301
                        raise HowsoError(detail, code=code)  # noqa: TRY301
                    # Unknown error occurred
                    raise HowsoError(f"An unknown error occurred during {label}.")  # noqa: TRY301

                warning_list = data.get("warnings") or []
                for w in warning_list:
                    warnings.warn(w, category=HowsoWarning, stacklevel=3)

                return data.get("payload")
            return data  # noqa: TRY300
        except HowsoError:
            raise
        except Exception as e:
            raise HowsoError("Failed to deserialize the Howso Engine response.") from e

    def _resolve_trainee(self, trainee_id: str, **kwargs: Mapping[Any, Any]) -> DirectTrainee:
        """
        Resolve a Trainee and acquire its resources.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee to resolve.

        Returns
        -------
        str
            The normalized Trainee unique identifier.
        """
        if trainee_id not in self.trainee_cache:
            self.acquire_trainee_resources(trainee_id)
        trainee = self._cached_trainee(trainee_id)
        if trainee is None:
            # Unreachable: acquire_trainee_resources always inserts one
            raise AssertionError(f'Trainee "{trainee_id}" is missing from the cache after acquiring its resources.')
        return trainee

    def _cached_trainee(self, trainee_id: str) -> DirectTrainee | None:
        """
        Get a Trainee from the cache, if it exists.

        If the trainee isn't already a DirectTrainee then it is promoted,
        getting default values for the additional fields.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee to look up.

        Returns
        -------
        DirectTrainee | None
            If the Trainee exists, its cached record, promoted to a
            DirectTrainee if needed.

        """
        if trainee_id not in self.trainee_cache:
            return None
        trainee = self.trainee_cache.get(trainee_id)
        if isinstance(trainee, DirectTrainee):
            return trainee
        direct_trainee = DirectTrainee.from_dict(trainee.to_dict())
        self.trainee_cache.set(direct_trainee)
        return direct_trainee

    def _auto_persist_trainee(self, trainee_id: str) -> None:
        """
        Automatically persists the Trainee if it has persistence set to True.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to persist.
        """
        trainee = self._cached_trainee(trainee_id)
        if trainee is None:
            return
        if trainee.persistence != "always":
            return
        # always-persist trainees are opened in Amalgam transactional mode, so
        # the engine will append to the file on its own.  This causes the file
        # to grow quite quickly, though.  Rewrite the file (and compact it) if
        # either its size has doubled or it has increased by 10 MiB.
        new_file_size = self._trainee_size(trainee_id)
        if new_file_size is None:
            return
        if new_file_size <= trainee.file_size * 2 and new_file_size <= trainee.file_size + 10485760:
            return

        resolved_path = self.resolve_trainee_filepath(trainee_id)
        is_persisted = self.amlg.store_entity(
            handle=trainee_id,
            file_path=resolved_path,
            persist=True,
            json_file_params='{"transactional":true,"flatten":true}'
        )
        if not is_persisted:
            warnings.warn(
                f'Failed to auto persist Trainee "{trainee_id}" to file path: {resolved_path}',
                UserWarning,
                stacklevel=2
            )
        trainee.file_size = self._trainee_size(trainee_id)

    def _store_session(self, trainee_id: str, session: Session) -> None:
        """Store session details in a Trainee."""
        self.execute(trainee_id, "set_session_metadata", {
            "session": session.id,
            "metadata": session.to_dict(),
        })

    def _initialize_trainee(self, trainee_id: str) -> None:
        """Create a new Amalgam entity."""
        json_file_params = ""
        if self._howso_ext == ".amlg":
            json_file_params = """{"escape_contained_resource_names": false}"""
        status = self.amlg.load_entity(
            handle=trainee_id,
            file_path=str(self._howso_absolute_path),
            json_file_params=json_file_params
        )
        if not status.loaded:
            status_msg = status.message or "An unknown error occurred"
            raise HowsoError(
                f'Failed to initialize the Trainee "{trainee_id}": {status_msg}')

        self.amlg.set_entity_permissions(trainee_id, json_permissions='{"load":true,"store":true}')

        self.execute(trainee_id, "initialize", {
            "trainee_id": trainee_id,
            "filepath": str(self._howso_dir) + "/",
        })
        if self.is_tracing_enabled(trainee_id):
            # If tracing is enabled, log the trainee version
            self.execute(trainee_id, "get_trainee_version", {})

    def _initialize_transactional_trainee(self, trainee_id: str) -> None:
        # Create a temporary trainee and initialize it in the normal way, then clone it with transactional mode on.
        tmp_id = str(uuid.uuid4())
        self._initialize_trainee(tmp_id)
        try:
            cloned = self.amlg.clone_entity(tmp_id, trainee_id,
                                            file_path=self.resolve_trainee_filepath(trainee_id),
                                            persist=True,
                                            json_file_params='{"transactional":true,"flatten":true}')
            if not cloned:
                raise HowsoError(f'Failed to initialize the Trainee "{trainee_id}"')
        finally:
            self.amlg.destroy_entity(handle=tmp_id)

    def _get_trainee_from_engine(self, trainee_id: str) -> DirectTrainee:
        """
        Retrieve the Howso Engine representation of a Trainee object.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to retrieve.

        Returns
        -------
        Trainee
            The requested Trainee.

        Raises
        ------
        HowsoError
            If no Trainee with the requested ID can be found.
        """
        metadata = self.execute(trainee_id, "get_metadata", {})
        if metadata is None:
            raise HowsoError(f"Trainee '{trainee_id}' not found.")

        persistence = metadata.get("persistence", "allow")
        trainee_meta = metadata.get("metadata")
        trainee_name = metadata.get("name")
        file_size: int | None = None
        if persistence == "always":
            file_size = self._trainee_size(trainee_id)

        return DirectTrainee(
            name=trainee_name,
            id=trainee_id,
            persistence=persistence,
            metadata=trainee_meta,
            file_size=file_size
        )

    def _get_trainee_thread_count(self, trainee_id: str) -> int:  # noqa: ARG002
        """
        Get the number of available cpu threads a Trainee has access to.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee.

        Returns
        -------
        int
            The allocated number of cpu threads for a Trainee.
        """
        return self.amlg.get_max_num_threads()

    def _should_react_batch(self, params: Mapping[str, Any], total_size: int) -> bool:
        """
        Determine if given react should be batched.

        Parameters
        ----------
        params : dict
            The react request parameters.
        total_size : int
            The size of the cases being reacted to.

        Returns
        -------
        bool
            Whether a react should be batched.
        """
        if params.get("desired_conviction") is not None:
            if total_size > self._react_generative_batch_threshold:
                return True
        elif total_size > self._react_discriminative_batch_threshold:
            return True
        return False

    def resolve_trainee_filepath(
        self,
        filename: str,
        *,
        filepath: str | Path | None = None
    ) -> str:
        """
        Resolve the path to a persisted Trainee file.

        Parameters
        ----------
        filename : str
            The name of the Trainee file.
        filepath : str or Path, optional
            The directory of the file. If not provided, uses default persist path.

        Returns
        -------
        str
            The resolved path to the the Trainee file.
        """
        if not filename.endswith(self._howso_ext):
            filename += self._howso_ext
        if filepath is None:
            filepath = self.default_persist_path
        return str(Path(filepath, filename).expanduser())

    def _trainee_size(self, filename: str) -> int | None:
        """Get the size on disk of a trainee file, if it exists."""
        path = Path(self.resolve_trainee_filepath(filename))
        if not path.exists():
            return None
        return path.stat().st_size

    def get_progress(self, trainee_id: str, task_id: str) -> TaskProgress:
        """
        Get concurrent progress feedback for a long running task.

        Given a ``task_id`` that matches the same provided at the start of a
        long-running operation, for example: ``analyze()``. This method will
        make a request to the Howso Engine about the progress.

        Parameters
        ----------
        trainee_id : str
            The id of the trainee.
        task_id : str
            A unique identifier originally provided when starting a long-
            running operation such as ``analyze()``.

        Returns
        -------
        TaskProgress
            A mapping of the current ``step``, the ``total`` number of steps,
            and a ``details`` description, as reported by the Howso Engine.

        Raises
        ------
        NoOngoingTaskError
            When no task matching ``task_id`` is currently running (for
            example, between batches or before the engine has registered the
            task).

        json.decoder.JSONDecodeError
            When the value of the progress map in the Trainee cannot be decoded
            into valid JSON.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        data = self.amlg.get_json_from_label(trainee_id, "progressMap")
        if data == b"null":
            raise HowsoError("The progress map could not be read from the Trainee.")
        progress_map = json.loads(data) if data else {}

        if not isinstance(progress_map, Mapping) or task_id not in progress_map:
            raise NoOngoingTaskError(NoOngoingTaskError.MESSAGE)
        return progress_map[task_id]

    def execute(
        self,
        trainee_id: str,
        label: str,
        payload: Any,
        *,
        path: Iterable[str] | None = None,
        **kwargs: Mapping[Any, Any],
    ) -> Any:
        """
        Execute a label in Howso engine.

        Parameters
        ----------
        trainee_id : str
            The entity handle of the Trainee.
        label : str
            The label to execute.
        payload : Any
            The payload to send to label.
        path : Iterable of str, optional
            The hierarchy path to a sub-Trainee from the root Trainee specified by `trainee_id`. When specified,
            the label execution will operate on this sub-Trainee.

        Returns
        -------
        Any
            The label's response.
        """
        payload = self.sanitize_for_json(payload, exclude_null=True)
        try:
            if path is None:
                json_payload = json.dumps(payload)
                result = self.amlg.execute_entity_json(trainee_id, label, json_payload)
            else:
                json_payload = json.dumps({"payload": payload, "method": label, "path": list(path)})
                result = self.amlg.execute_entity_json(trainee_id, "execute_on_subtrainee", json_payload)
        except ValueError as err:
            raise HowsoError("Invalid payload - please check for infinity or NaN values") from err
        return self._deserialize(label, result)

    def execute_sized(
        self, trainee_id: str, label: str, payload: Any, **kwargs: Mapping[Any, Any]
    ) -> tuple[Any, int, int]:
        """
        Execute a label in Howso engine and return the request and response sizes.

        Parameters
        ----------
        trainee_id : str
            The entity handle of the Trainee.
        label : str
            The label to execute.
        payload : Any
            The payload to send to label.

        Returns
        -------
        Any
            The label's response.
        int
            The request payload size.
        int
            The response payload size.
        """
        payload = self.sanitize_for_json(payload, exclude_null=True)
        try:
            json_payload = json.dumps(payload)
            result = self.amlg.execute_entity_json(trainee_id, label, json_payload)
        except ValueError as err:
            raise HowsoError("Invalid payload - please check for infinity or NaN values") from err
        return self._deserialize(label, result), len(json_payload), len(result)

    def is_tracing_enabled(self, trainee_id: str) -> bool:  # noqa: ARG002
        """
        Get if tracing is enabled for Trainee.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee.

        Returns
        -------
        bool
            True, if tracing is enabled for provided Trainee.
        """
        return self._trace_enabled

    def get_num_active_threads(self) -> int:
        """
        Return the number of threads the Amalgam library is actively executing.

        This is an instantaneous measurement that may change very rapidly as
        tasks are dispatched and decomposed, so it is most useful when many
        samples are aggregated over a time period. OpenMP threads are not
        included in the count.

        Returns
        -------
        int
            The current number of active threads.
        """
        return self.amlg.get_num_active_threads()

    @cached_property
    def _garbage_collection_param_names(self) -> frozenset[str]:
        """
        The names of the garbage-collection parameters the Amalgam library supports.

        The library reports every parameter it supports, so these are the
        names returned by :meth:`get_garbage_collection_params`. They are
        fixed for the loaded library and read from it once per client.

        Returns
        -------
        frozenset of str
            The supported garbage-collection parameter names.
        """
        return frozenset(self.get_garbage_collection_params())

    def get_garbage_collection_params(self) -> dict[str, Any]:
        """
        Get the native garbage-collection parameters of the Amalgam library.

        These parameters are global to the loaded Amalgam library and are
        therefore shared by every client and Trainee in the process.

        Returns
        -------
        dict
            A mapping of each garbage-collection parameter name to its
            current value.
        """
        return json.loads(self.amlg.get_garbage_collection_params())

    def set_garbage_collection_params(self, params: Mapping[str, Any]) -> None:
        """
        Update the native garbage-collection parameters of the Amalgam library.

        These parameters are global to the loaded Amalgam library and are
        therefore shared by every client and Trainee in the process. Omitted
        parameters keep their current values. A value outside its allowed
        range resets that parameter to its default.

        Parameters
        ----------
        params : Mapping
            Any subset of the parameters named by
            :attr:`_garbage_collection_param_names`. Unrecognized parameters
            are ignored with a warning.
        """
        if not isinstance(params, Mapping):
            raise TypeError(
                "Garbage-collection parameters must be a mapping of parameter "
                f"names to values, got: {type(params).__name__}"
            )
        supported_params = self._garbage_collection_param_names
        if unknown_params := params.keys() - supported_params:
            warnings.warn(
                f"Unknown garbage-collection parameters were specified and ignored: {unknown_params}",
                UnsupportedArgumentWarning, stacklevel=2)
        known_params = {k: v for k, v in params.items() if k in supported_params}
        if known_params:
            self.amlg.set_garbage_collection_params(json.dumps(known_params))

    def get_version(self) -> HowsoVersion:
        """
        Return the Howso version.

        Returns
        -------
        HowsoVersion
           A version response that contains the version data for the current
           instance of Howso.
        """
        return HowsoVersion(client=CLIENT_VERSION)

    def check_name_valid_for_save(
        self,
        file_path: Path | str,
        clobber: bool = False,
    ) -> tuple[bool, str]:
        """
        Ensure that the given filename is a valid name for the host OS.

        Parameters
        ----------
        file_path : Path or str
            The full path of the desired Trainee.
        clobber : bool, default False
            If True, checks will pass if the file is writable even if it
            already exists.

        Returns
        -------
        bool
            Return True if the file has a valid filename, is a filepath (not a
            directory path), that the process (user) has sufficient permissions
            and, if `clobber` is False, also that the file does not already
            exist (optional check).
        str
            The reason. If the return is True, this will be 'OK'.

        """
        try:
            # Check for invalid chars in the whole path.
            if any(c for c in ["\0"] if c in str(file_path)):
                return False, "Bad symbols"

            # Ensure file_path is a Path.
            if not isinstance(file_path, Path):
                file_path = Path(file_path)

            # Ensure that it resolves to an absolute path
            if not file_path.resolve(strict=False).is_absolute():
                return False, "Not an absolute path"

            # Ensure that the parent directory exists and appears writable for
            # the /effective/ user on non-Windows.
            if platform.system().lower() != "windows":
                path = file_path.parent
                if not clobber and (
                    not path.exists() or
                    not os.access(path, os.W_OK, effective_ids=True,
                                  follow_symlinks=True)
                ):
                    return False, "Cannot write to this path"

        except Exception as e:  # noqa: BLE001
            return False, f"Exception {e} while checking file"
        else:
            return True, "OK"

    def create_trainee(  # noqa: PLR0912, PLR0915
        self,
        name: str | None = None,
        features: Mapping[str, Mapping[Any, Any]] | None = None,
        *,
        id: str | uuid.UUID | None = None,  # noqa: A002
        library_type: LibraryType | None = None,
        max_wait_time: float | None = None,
        metadata: MutableMapping[str, Any] | None = None,
        overwrite_trainee: bool = False,
        persistence: Persistence = "allow",
        project: str | Project | None = None,  # noqa: ARG002
        random_seed: str | float | None = None,
        resources: Mapping[str, Any] | None = None,
        runtime: TraineeRuntimeOptions | None = None,
    ) -> Trainee:
        """
        Create a Trainee on the Howso service.

        A Trainee can be thought of as "model" in traditional ML sense.

        Parameters
        ----------
        name : str, optional
            A name to use for the Trainee.
        features : dict, optional
            The Trainee feature attributes.
        id : str or UUID, optional
            A custom unique identifier to use with the Trainee. If not specified
            the name will be used, or a new UUID if no name was provided.
        library_type : {"st", "mt"}, optional
            (Not implemented in this client)

            .. deprecated:: 31.0
                Pass via `runtime` instead.
        max_wait_time : int or float, optional
            (Not implemented in this client)
        metadata : dict, optional
            Arbitrary jsonifiable data to store along with the Trainee.
        overwrite_trainee : bool, default False
            If True, and if a trainee with the provided id already exists, the
            existing trainee will be deleted and a new trainee created.
        persistence : {"allow", "always", "never"}, default "allow"
            The requested persistence state of the Trainee.
        project : str or dict, optional
            (Not implemented in this client)
        random_seed : str or int, optional
            The initial random seed to set on the Trainee.
        resources : dict, optional
            (Not implemented in this client)

            .. deprecated:: 31.0
                Pass via `runtime` instead.
        runtime : TraineeRuntimeOptions, optional
            Runtime options for the Trainee. Only ``library_type`` is
            supported, and it must match the loaded Amalgam library; a
            mismatch or any other option raises an
            :class:`UnsupportedArgumentWarning`.

        Returns
        -------
        Trainee
            The `Trainee` object that was created.
        """
        if not id:
            # Default id to trainee name, or new uuid if no name
            id = name or uuid.uuid4()  # noqa: A001

        trainee_id = str(id)

        if features is None:
            features = {}

        if library_type is not None:
            warnings.warn(
                "The create trainee parameter `library_type` is deprecated and will be removed in "
                "a future release. Please use `runtime` instead.", DeprecationWarning, stacklevel=2)
        if resources is not None:
            warnings.warn(
                "The create trainee parameter `resources` is deprecated and will be removed in "
                "a future release. Please use `runtime` instead.", DeprecationWarning, stacklevel=2)

        if max_wait_time is not None:
            warnings.warn(
                "`max_wait_time` is not implemented for the `HowsoDirectClient`.",
                UnsupportedArgumentWarning,
                stacklevel=2
            )

        self._warn_unsupported_runtime(runtime)

        if trainee_id:
            # Ensure there are no invalid characters in the ID
            for sequence in self.BAD_TRAINEE_NAME_CHARS:
                if sequence in trainee_id:
                    success = False
                    if trainee_id == name:
                        reason = f'"{sequence}" is not permitted in trainee names when no id is specified'
                    else:
                        reason = f'"{sequence}" is not permitted in trainee ids'
                    break
            else:
                success, reason = True, "OK"

            proposed_path: Path = self.default_persist_path.joinpath(trainee_id)
            if success:
                # Check that the id is usable for saving later.
                can_save, reason = self.check_name_valid_for_save(
                    proposed_path, clobber=overwrite_trainee)
                if not can_save:
                    warnings.warn(f'Trainee file name "{proposed_path}" cannot be saved to the '
                                  f'filesystem (reason: {reason})', stacklevel=2)
            else:
                raise HowsoError(
                    f'Trainee file name "{proposed_path}" is not valid (reason: {reason}).')

        # If overwriting the trainee, attempt to delete it first.
        if overwrite_trainee:
            try:
                util.dprint(
                    self.configuration.verbose,
                    f'Deleting existing Trainee "{trainee_id}" before creating.')
                self.amlg.destroy_entity(trainee_id)
            except Exception:  # noqa: BLE001
                util.dprint(
                    self.configuration.verbose,
                    f'Unable to delete Trainee "{trainee_id}". Continuing.')
        elif trainee_id in self.trainee_cache:
            raise HowsoError(
                f'A Trainee already exists using the name "{trainee_id}".')

        if self.configuration.verbose:
            print("Creating new Trainee")
        # Initialize Amalgam entity
        if persistence == "always":
            self._initialize_transactional_trainee(trainee_id)
        else:
            self._initialize_trainee(trainee_id)

        # Set the random seed; make sure we don't reuse a value embedded in howso.caml.
        self.execute(trainee_id, "set_random_seed", {"seed": random_seed or get_random_seed()})

        # Store the metadata
        trainee_metadata = dict(
            name=name,
            persistence=persistence,
            metadata=metadata
        )
        self.execute(trainee_id, "set_metadata", {"metadata": trainee_metadata})

        # Set the feature attributes
        features = self.execute(trainee_id, "set_feature_attributes", {
            "feature_attributes": internals.preprocess_feature_attributes(features)
        })
        features = internals.postprocess_feature_attributes(features)

        file_size = self._trainee_size(trainee_id) if persistence == "always" else None

        # Cache and return the trainee
        new_trainee = DirectTrainee(
            name=name,
            persistence=persistence,
            id=trainee_id,
            metadata=metadata,
            file_size=file_size
        )
        self.trainee_cache.set(new_trainee, feature_attributes=features)
        return new_trainee

    def create_trainee_from_memory(
        self,
        id: str | uuid.UUID,  # noqa: A002
        content: bytes,
        *,
        file_type: Literal["amlg", "caml"] = "amlg",
        path: Iterable[str] | None = None,
        child_id: str | uuid.UUID | None = None,
    ) -> Trainee:
        """
        Create a new Trainee given the Trainee file data as bytes.

        Parameters
        ----------
        id : str or UUID
            The Trainee id to use. If `path` is specified, this is the ID of the root Trainee in the hierarchy.
        content : bytes
            The Trainee data as bytes.
        file_type : {"amlg", "caml"}, default "amlg"
            The type of byte data provided in content.
        path : Iterable of str, optional
            If specified, creates the Trainee as a sub-Trainee at the provided hierarchy path. An empty list will
            create the sub-Trainee as a direct child of the root at a new random path.
        child_id : str or UUID, optional
            The ID to use for the sub-Trainee when `path` is specified. Defaults to a new UUID.

        Returns
        -------
        Trainee
            The `Trainee` object that was created.
        """
        trainee_id = str(id)
        entity_path = None
        if path is not None:
            path = list(path)
            # Each entity child must be preceded by the container name
            if path:
                entity_path = [p for item in path for p in (SUBTRAINEE_CONTAINER, item)]
            else:
                entity_path = [SUBTRAINEE_CONTAINER]
            self._resolve_trainee(trainee_id)

        status = self.amlg.load_entity_from_memory(
            trainee_id,
            content,
            file_type=file_type,
            json_file_params='{"execute_on_load": true}',
            entity_path=entity_path,
        )
        if not status.loaded:
            status_msg = status.message or "An unknown error occurred"
            raise HowsoError(f'Failed to load Trainee "{trainee_id}" from bytes: {status_msg}')

        if path is not None:
            root_trainee = self.trainee_cache.get(trainee_id)
            sub_trainee_id = str(child_id or uuid.uuid4())
            parent_path = path[:-1] if len(path) > 1 else None
            self.execute(
                trainee_id,
                "add_hierarchy_relationship",
                {"id": sub_trainee_id, "entity_path_id": status.entity_path[-1]},
                path=parent_path,
            )
            if len(path) == 0:
                # An empty path list will have autocreated the child 1-level deep, capture its generated path
                path = [cast(str, status.entity_path[-1])]
            self.execute(trainee_id, "set_trainee_id", {"trainee_id": sub_trainee_id}, path=path)

            # Build the trainee object from the sub-trainee metadata
            metadata = self.execute(trainee_id, "get_metadata", {}, path=path)
            if metadata is None:
                metadata = {}
            persistence = metadata.get("persistence", root_trainee.persistence)
            file_size = None
            if persistence == "always":
                file_size = self._trainee_size(trainee_id)

            return DirectTrainee(
                id=sub_trainee_id,
                name=metadata.get("name"),
                persistence=persistence,
                metadata=metadata.get("metadata"),
                file_size=file_size,
            )
        self.execute(trainee_id, "set_trainee_id", {"trainee_id": trainee_id})
        self.amlg.set_entity_permissions(trainee_id, json_permissions='{"load":true,"store":true}')
        new_trainee = self._get_trainee_from_engine(trainee_id)
        self.trainee_cache.set(new_trainee)
        self.resolve_feature_attributes(trainee_id)
        return new_trainee

    def trainee_to_memory(
        self,
        trainee_id: str,
        *,
        file_type: Literal["amlg", "caml"] = "amlg",
        trainee_path: Iterable[str] | None = None,
    ) -> bytes | None:
        """
        Get the Trainee file data as bytes.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee being retrieved. If `path` is specified, the ID of the root Trainee in the hierarchy.
        file_type : {"amlg", "caml"}, default "amlg"
            The type of byte data to return.
        trainee_path : Iterable of str, optional
            The hierarchy path to a sub-Trainee from the root Trainee specified by `trainee_id`.

        Returns
        -------
        bytes or None
            The Trainee file data as bytes. Or None if the `trainee_id` and/or `trainee_path` does not refer to
            a valid Trainee.
        """
        if trainee_path is not None:
            # Each entity child must be preceded by the container name
            trainee_path = [p for item in trainee_path for p in (SUBTRAINEE_CONTAINER, item)]
        content = self.amlg.store_entity_to_memory(
            handle=trainee_id,
            file_type=file_type,
            entity_path=trainee_path,
        )
        if content == b"":
            return None
        return content

    def update_trainee(self, trainee: Mapping[Any, Any] | Trainee) -> Trainee:
        """
        Update an existing Trainee in the Howso service.

        Parameters
        ----------
        trainee : Mapping or Trainee
            A `Trainee` object defining the Trainee.

        Returns
        -------
        Trainee
            The `Trainee` object that was updated.
        """
        mapping = trainee if isinstance(trainee, Mapping) else trainee.to_dict()
        instance = DirectTrainee.from_dict(mapping)

        if not instance.id:
            raise ValueError("A Trainee id is required.")

        old_trainee = self._resolve_trainee(instance.id)
        if self.configuration.verbose:
            print(f"Updating Trainee with id: {instance.id}")

        if old_trainee.persistence == "always" and instance.persistence != "always":
            # Manually persist the trainee now, turning off transactional mode.
            resolved_path = self.resolve_trainee_filepath(instance.id)
            is_persisted = self.amlg.store_entity(handle=instance.id, file_path=resolved_path)
            if not is_persisted:
                raise HowsoError(
                    f'Failed to update persistence of Trainee "{instance.id}", '
                    f"could not write Trainee to file path: {resolved_path}",
                    code="persist_failed",
                )
        elif instance.persistence == "always" and old_trainee.persistence != "always":
            # Manually persist the trainee, turning on transactional mode.
            resolved_path = self.resolve_trainee_filepath(instance.id)
            is_persisted = self.amlg.store_entity(
                handle=instance.id,
                file_path=resolved_path,
                persist=True,
                json_file_params='{"transactional":true,"flatten":true}',
            )
            if not is_persisted:
                raise HowsoError(
                    f'Failed to update persistence of Trainee "{instance.id}", '
                    f"could not write Trainee to file path: {resolved_path}",
                    code="persist_failed",
                )
            instance.file_size = self._trainee_size(instance.id)

        metadata = {
            "name": instance.name,
            "metadata": instance.metadata,
            "persistence": instance.persistence,
        }
        self.execute(instance.id, "set_metadata", {"metadata": metadata})

        self.trainee_cache.set(instance)
        return instance

    def export_trainee(
        self,
        trainee_id: str,
        *,
        decode_cases: bool = False,
        filepath: Path | str | None = None,
        path_to_trainee: Path | str | None = None,
    ) -> None:
        """
        Export a saved Trainee's data to json files for migration.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee.
        decode_cases : bool, default False.
            When True, decode (e.g., convert from epoch to datetime) any encoded
            feature values. When False, case feature values will be exported
            as is from the Trainee.
        filepath : Path or str, optional
            The directory to write the exported Trainee json files to.
        path_to_trainee : Path or str, optional
            Deprecated, use `filepath` instead.
        """
        if path_to_trainee is not None:
            warnings.warn(
                "The export trainee parameter `path_to_trainee` is deprecated and will be removed in "
                "a future release. Please use `filepath` instead.", DeprecationWarning, stacklevel=2)
            if filepath is None:
                filepath = path_to_trainee

        if filepath is None:
            filepath = self.default_persist_path
        filepath = Path(filepath).expanduser()

        if not filepath.exists():
            filepath.mkdir(parents=True, exist_ok=True)
        elif not filepath.is_dir():
            raise ValueError(f'The export filepath "{filepath}" must be a directory.')

        if self.configuration.verbose:
            print(f"Exporting Trainee with id: {trainee_id}")

        self.execute(trainee_id, "export_trainee", {
            "trainee_filepath": f"{filepath}/",
            "trainee": str(trainee_id),
            "root_filepath": f"{self._howso_dir}/",
            "decode_cases": decode_cases,
        })

    def upgrade_trainee(self, filepath: Path | str) -> Trainee:
        """
        Upgrade a saved Trainee to current version.

        Parameters
        ----------
        filepath : str
            The filepath of the saved Trainee to upgrade.

        Returns
        -------
        Trainee
            The Trainee that was upgraded.
        """
        if not filepath:
            filepath = self.default_persist_path
        filepath = Path(filepath).expanduser()

        extension = filepath.suffix
        trainee_id = filepath.stem
        directory = filepath.parent

        if not filepath.exists():
            raise ValueError(f'The upgrade filepath "{filepath}" does not exist.')

        if self.configuration.verbose:
            print(f"Upgrading Trainee with id: {trainee_id}")

        self._initialize_trainee(trainee_id)

        upgrade_params = {
            "trainee": trainee_id,
            "root_filepath": f"{self._howso_dir}/",
        }
        if extension == ".json":
            upgrade_params["trainee_json_filepath"] = f"{directory}/"
        elif extension == ".caml":
            upgrade_params["trainee_amlg_filepath"] = f"{directory}/"
        else:
            raise ValueError(f"Extension of provided filepath must be 'json' or 'caml' (received: {extension})")
        self.execute(trainee_id, "upgrade_trainee", upgrade_params)
        trainee = self._get_trainee_from_engine(trainee_id)
        self.trainee_cache.set(trainee)
        self.resolve_feature_attributes(trainee_id)
        return trainee

    def get_trainee(self, trainee_id: str) -> Trainee:
        """
        Get a trainee loaded in the Howso service.

        Parameters
        ----------
        trainee_id : str
            The id of the trainee.

        Returns
        -------
        Trainee
            A `Trainee` object representing the Trainee.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Getting Trainee with id: {trainee_id}")
        return self._get_trainee_from_engine(trainee_id)

    def get_trainee_runtime(self, trainee_id: str) -> TraineeRuntime:
        """
        Get information about the trainee.

        Including trainee version and configuration parameters.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee.

        Returns
        -------
        TraineeRuntime
            The Trainee runtime details. Including Trainee version and
            configuration parameters.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        trainee_version = self.execute(trainee_id, "get_trainee_version", {})
        amlg_version = self.amlg.get_version_string().decode()
        library_type = "mt"
        if self.amlg.library_postfix:
            library_type = self.amlg.library_postfix[1:]

        return TraineeRuntime(
            library_type=cast(LibraryType, library_type),
            tracing_enabled=self._trace_enabled,
            versions=TraineeVersion(trainee=trainee_version, amalgam=amlg_version)
        )

    @override
    def is_multithreaded(self, trainee_id: str) -> bool:
        """
        Report whether this client's Amalgam library is a multi-threaded build.

        The in-process library reports its own concurrency type, which this
        client reads once when it loads the library. That is a property of the
        process, so every Trainee on this client gets the same answer and
        ``trainee_id`` is not consulted. ``library_type`` from
        :meth:`get_trainee_runtime` is derived from the library filename and
        reports ``mt`` for a path carrying no postfix, so it is not used here.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee. Not consulted.

        Returns
        -------
        bool
            True when the loaded library is a multi-threaded build.
        """
        return self._multithreaded

    @override
    def resolve_persist_path(self, persist_path: Path | str) -> Path | None:
        """
        Resolve the local file a caller asks this client to persist a Trainee to.

        This client keeps its Trainees in this process and saves them to local
        files, so the requested file is used as given.

        Parameters
        ----------
        persist_path : Path or str
            The requested file.

        Returns
        -------
        Path
            The requested file.
        """
        return Path(persist_path)

    def query_trainees(self, search_terms: str | None = None) -> list[dict[str, str]]:
        """
        Query accessible Trainees.

        Parameters
        ----------
        search_terms : str
            Keywords to filter Trainees by.

        Returns
        -------
        list of dict
            A list of the Trainee identities with schema {"name": TRAINEE_NAME, "id": TRAINEE_ID}
        """
        trainees = list()
        filter_terms = []
        if search_terms:
            filter_terms = search_terms.replace(",", " ").split(" ")

        def is_match(name: str | None) -> bool:
            # Check if name matches filter terms
            if filter_terms:
                # An unnamed Trainee cannot match any search term
                return name is not None and any(
                    str(term).lower() in name.lower()
                    for term in filter_terms
                )
            return True

        # Collect in memory trainees
        for _, instance in self.trainee_cache.trainees():
            if is_match(instance.name):
                trainees.append(
                    {
                        "name": instance.name,
                        "id": instance.id
                    }
                )

        # Collect persisted trainees
        for path in self.default_persist_path.iterdir():
            if path.suffix != self._howso_ext:
                continue
            trainee_name = path.stem
            if (
                trainee_name not in self.trainee_cache and
                is_match(trainee_name)
            ):
                trainees.append(
                    {
                        "name": trainee_name,
                        "id": trainee_name
                    })

        return trainees

    def delete_trainee(  # noqa: PLR0912
        self,
        trainee_id: str | None = None,
        *,
        file_path: Path | str | None = None
    ) -> None:
        """
        Delete a Trainee from the Howso service and filesystem.

        Includes all cases, model metadata, session data, persisted files, etc.

        Parameters
        ----------
        trainee_id : str, optional
            The ID of the Trainee. If full filepath with is provided, `trainee_id` will only be used
            to delete from memory.

        file_path : Path or str, optional
            The path of the file used to load the Trainee from. Used for deleting trainees from disk.

            The file path must end with a filename, but file path can be either an absolute path, a
            relative path or just the file name.

            If `trainee_id` is not provided, in addition to deleting from disk, will attempt to
            delete a Trainee from memory assuming the Trainee has the same name as the filename.

            If `file_path` is a relative path the absolute path will be computed
            appending the `file_path` to the CWD.

            If `file_path` is an absolute path, this is the absolute path that
            will be used.

            If `file_path` is just a filename, then the absolute path will be computed
            appending the filename to the CWD.
        """
        if file_path:
            if not isinstance(file_path, Path):
                file_path = Path(file_path)
            file_path = file_path.expanduser().resolve()

        if trainee_id:
            for sub in self.BAD_TRAINEE_NAME_CHARS:
                if sub in trainee_id:
                    raise ValueError(
                        f'"{sub}" is not permitted in trainee names for deletion.')
        elif file_path:
            trainee_id = file_path.stem
        else:
            raise ValueError("One of `trainee_id` or `file_path` must be provided.")

        if self.configuration.verbose:
            print(f"Deleting Trainee with id {trainee_id}")

        # Unload the trainee from engine
        self.amlg.destroy_entity(trainee_id)
        self.trainee_cache.discard(trainee_id)

        if file_path:
            # Either full filepath or filename
            if file_path.suffix:
                save_path = f"{file_path.parents[0]}/"
                trainee_id = file_path.stem
            # Just Directory
            else:
                raise ValueError("Filepath must end with a '.caml' filename.")
            if not file_path.is_absolute():
                file_path = self.default_persist_path.joinpath(file_path)

        else:
            save_path = self.default_persist_path

        trainee_path = Path(save_path, f"{trainee_id}{self._howso_ext}")

        # Delete Trainee
        if trainee_path.exists():
            trainee_path.unlink()

    def copy_trainee(
        self,
        trainee_id: str,
        new_trainee_name: str | None = None,
        new_trainee_id: str | None = None,
        *,
        library_type: LibraryType | None = None,
        resources: Mapping[str, Any] | None = None,
        runtime: TraineeRuntimeOptions | None = None
    ) -> Trainee:
        """
        Copy a trainee to a new trainee id in the Howso service.

        Parameters
        ----------
        trainee_id : str
            The trainee id of the trainee to be copied.
        new_trainee_name: str, optional
            The name of the new Trainee.
        new_trainee_id: str, optional
            The id of the new Trainee.

            If not provided, the id will be set to new_trainee_name
            (if provided), otherwise a new uuid4.
        library_type : str, optional
            (Not Implemented) The library type of the Trainee. If not specified,
            the new trainee will inherit the value from the original.

            .. deprecated:: 31.0
                Pass via `runtime` instead.
        resources : dict, optional
            (Not Implemented) Customize the resources provisioned for the
            Trainee instance. If not specified, the new trainee will inherit
            the value from the original.

            .. deprecated:: 31.0
                Pass via `runtime` instead.
        runtime : TraineeRuntimeOptions, optional
            Library type, resource requirements, and other runtime settings
            for the new Trainee instance.  If not specified, the new trainee
            will inherit the values from the original.  Only ``library_type``
            is supported, and it must match the loaded Amalgam library.

        Returns
        -------
        Trainee
            The `Trainee` object that was created.

        Raises
        ------
        ValueError
            If the Trainee could not be copied.
        """
        original_trainee = self._resolve_trainee(trainee_id)
        trainee_id = original_trainee.id
        new_trainee_id = new_trainee_id or new_trainee_name or str(uuid.uuid4())

        if self.configuration.verbose:
            print(f"Copying Trainee {trainee_id} to {new_trainee_id}")

        if library_type is not None:
            warnings.warn(
                "The copy trainee parameter `library_type` is deprecated and will be removed in "
                "a future release. Please use `runtime` instead.", DeprecationWarning, stacklevel=2)
        if resources is not None:
            warnings.warn(
                "The copy trainee parameter `resources` is deprecated and will be removed in "
                "a future release. Please use `runtime` instead.", DeprecationWarning, stacklevel=2)

        self._warn_unsupported_runtime(runtime)

        if original_trainee.persistence == "always":
            persist = True
            json_file_params = '{"transactional":true,"flatten":true}'
        else:
            persist = False
            json_file_params = ""

        is_cloned = self.amlg.clone_entity(
            handle=trainee_id,
            clone_handle=new_trainee_id,
            persist=persist,
            json_file_params=json_file_params
        )
        if not is_cloned:
            raise HowsoError(
                f'Failed to copy the Trainee "{trainee_id}". '
                f"This may be due to incorrect filepaths to the Howso "
                f'binaries or camls, or a Trainee "{new_trainee_name}" already exists.')

        # Create the copy trainee
        new_trainee = deepcopy(original_trainee)
        new_trainee.name = new_trainee_name
        new_trainee._id = new_trainee_id
        metadata = {
            "name": new_trainee.name,
            "metadata": new_trainee.metadata,
            "persistence": new_trainee.persistence,
        }
        self.execute(new_trainee_id, "set_metadata", {"metadata": metadata})
        # Add new trainee to cache
        feature_attributes = self.execute(new_trainee_id, "get_feature_attributes", {})
        feature_attributes = internals.postprocess_feature_attributes(feature_attributes)
        if new_trainee.persistence == "always":
            new_trainee.file_size = self._trainee_size(new_trainee_id)
        self.trainee_cache.set(new_trainee, feature_attributes=feature_attributes)

        return new_trainee

    def acquire_trainee_resources(
        self,
        trainee_id: str,
        *,
        max_wait_time: float | None = None  # noqa: ARG002
    ) -> None:
        """
        Acquire resources for a trainee in the Howso service.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to acquire resources for.
        max_wait_time : int or float, optional
            (Not implemented) The number of seconds to wait to acquire trainee
            resources before aborting gracefully.

        Raises
        ------
        HowsoError
            If no Trainee with the requested ID can be found or loaded.
        """
        if not trainee_id:
            raise HowsoError("A Trainee id is required.")
        if self.configuration.verbose:
            print(f"Acquiring resources for Trainee with id: {trainee_id}")

        if trainee_id in self.trainee_cache:
            # Trainee is already loaded
            return

        filepath = self.resolve_trainee_filepath(trainee_id)
        if not Path(filepath).exists():
            raise HowsoError(
                f'Trainee not found. No Trainee file exists at: "{filepath}"', code="not_found")
        status = self.amlg.load_entity(
            handle=trainee_id,
            file_path=filepath
        )
        if not status.loaded:
            status_msg = status.message or "An unknown error occurred"
            raise HowsoError(
                f'Failed to acquire Trainee "{trainee_id}": {status_msg}')

        self.amlg.set_entity_permissions(trainee_id, json_permissions='{"load":true,"store":true}')

        # Cache the trainee details
        trainee = self._get_trainee_from_engine(trainee_id)
        feature_attributes = self.execute(trainee_id, "get_feature_attributes", {})
        feature_attributes = internals.postprocess_feature_attributes(feature_attributes)
        self.trainee_cache.set(trainee, feature_attributes=feature_attributes)

    def release_trainee_resources(self, trainee_id: str) -> None:
        """
        Release a trainee's resources from the Howso service.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to release resources for.

        Raises
        ------
        HowsoError
            If the requested Trainee has a persistence of "never".
        """
        if self.configuration.verbose:
            print(f"Releasing resources for Trainee with id: {trainee_id}")
        try:
            trainee = self.trainee_cache.get(trainee_id)

            if trainee.persistence in ["allow", "always"]:
                # Persist on unload
                resolved_path = self.resolve_trainee_filepath(trainee_id)
                is_persisted = self.amlg.store_entity(
                    handle=trainee_id,
                    file_path=resolved_path,
                )
                if not is_persisted:
                    # If persist fails, do not proceed to delete the trainee from memory
                    raise HowsoError(
                        f'Failed to release resources for Trainee "{trainee_id}", '
                        f'could not write Trainee to file path: {resolved_path}',
                        code="persist_failed",
                    )
            elif trainee.persistence == "never":
                raise HowsoError(
                    "Trainees set to never persist may not have their "
                    "resources released. Delete the Trainee instead.")
            self.trainee_cache.discard(trainee_id)
        except KeyError:
            # Trainee not cached, ignore
            pass
        self.amlg.destroy_entity(trainee_id)

    def persist_trainee(self, trainee_id: str) -> None:
        """
        Persist a Trainee in the Howso service storage.

        After persisting, the Trainee resources can be
        :func:`released <client.HowsoClient.release_trainee_resources>`.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to persist.

        Raises
        ------
        AssertionError
            If the requested Trainee's persistence is set to "never".
        """
        if self.configuration.verbose:
            print(f"Saving Trainee with id: {trainee_id}")

        trainee = self._cached_trainee(trainee_id)
        if trainee is not None and trainee.persistence == "never":
            raise AssertionError(
                "Trainee is set to never persist. Update the trainee "
                "persistence option to enable persistence.")
        transactional = (trainee is not None and trainee.persistence == "always")

        resolved_path = self.resolve_trainee_filepath(trainee_id)
        is_persisted = self.amlg.store_entity(
            handle=trainee_id,
            file_path=resolved_path,
            persist=transactional,
            json_file_params='{"transactional":true,"flatten":true}' if transactional else ""
        )
        if not is_persisted:
            raise HowsoError(
                f'Failed to write Trainee "{trainee_id}" to file path: {resolved_path}', code="persist_failed"
            )

        if transactional:
            if trainee is None:
                # Unreachable: transactional is only True for a cached Trainee
                raise AssertionError(f'Trainee "{trainee_id}" is missing from the cache after persisting it.')
            trainee.file_size = self._trainee_size(trainee_id)

    def begin_session(self, name: str | None = "default", metadata: Mapping[Any, Any] | None = None) -> Session:
        """
        Begin a new session.

        Parameters
        ----------
        name : str or None, default "default"
            The name of the session.
        metadata : Mapping, optional
            Any key-value pair to store as custom metadata for the session.

        Returns
        -------
        howso.client.schemas.Session
            The new session instance.

        Raises
        ------
        TypeError
            If `name` is non-None and not a string or `metadata` is non-None
            and not a dictionary.
        """
        if not isinstance(name, str):
            raise TypeError("`name` must be a str")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("`metadata` must be a Mapping")

        if self.configuration.verbose:
            print("Starting new session")
        self._active_session = Session(
            id=str(uuid.uuid4()),
            name=name,
            metadata=metadata or dict(),
            created_date=datetime.now(UTC),
            modified_date=datetime.now(UTC),
        )
        return self._active_session

    def query_sessions(
        self,
        search_terms: str | None = None,
        *,
        trainee: str | Trainee | None = None,
        **kwargs: Mapping[Any, Any]
    ) -> list[Session]:
        """
        Return a list of all accessible sessions.

        .. NOTE::
            Returns sessions from across all loaded trainees. (The metadata will
            include the `trainee_id` from which the session was retrieved from)

        Parameters
        ----------
        search_terms : str, optional
            Space or comma delimited search terms to filter results by.
        trainee : str or Trainee, optional
            A Trainee to filter by.

        Returns
        -------
        list of Session
            The listing of session instances.
        """
        if self.configuration.verbose:
            print("Querying accessible sessions")
        filter_terms = []
        filtered_sessions = []
        if search_terms:
            filter_terms = search_terms.replace(",", " ").split(" ")

        # Normalize trainee id filter
        if isinstance(trainee, Trainee):
            filter_trainee_id = str(trainee.id)
        else:
            filter_trainee_id = trainee

        for trainee_id in self.trainee_cache.ids():
            if filter_trainee_id and trainee_id != filter_trainee_id:
                continue
            sessions = self.execute(trainee_id, "get_sessions", {"attributes": list(Session.attribute_map)})
            if not sessions:
                continue

            for session in sessions:
                if filter_terms:
                    # Filter by search terms
                    for term in filter_terms:
                        if term.lower() in session.get("name", "").lower():
                            instance = Session.from_dict(session)
                            metadata = dict(instance.metadata) if instance.metadata else dict()
                            metadata["trainee_id"] = trainee_id
                            instance.metadata = metadata
                            filtered_sessions.append(instance)
                            break
                else:
                    instance = Session.from_dict(session)
                    metadata = dict(instance.metadata) if instance.metadata else dict()
                    metadata["trainee_id"] = trainee_id
                    instance.metadata = metadata
                    filtered_sessions.append(instance)
        return sorted(filtered_sessions,
                      key=operator.attrgetter("created_date"),
                      reverse=True)

    def get_session(self, session_id: str) -> Session:
        """
        Retrieve a session.

        .. NOTE::
            If multiple trainees are loaded, the session will be retrieved
            from the most recently loaded trainee that contains the requested
            session. (The metadata will include the `trainee_id` from which
            the session was retrieved from)

        Parameters
        ----------
        session_id : str
            The id of the session to retrieve.

        Returns
        -------
        Session
            The session instance.
        """
        if self.configuration.verbose:
            print(f"Getting session with id: {session_id}")

        if session_id == self.active_session.id:
            return self.active_session

        # Find session from most recently loaded trainee first
        loaded_trainees = list(self.trainee_cache.ids())
        loaded_trainees.reverse()

        session = None
        for trainee_id in loaded_trainees:
            try:
                session_data = self.execute(trainee_id, "get_session_metadata", {"session": session_id})
                if session_data is None:
                    continue  # Not found
            except HowsoError:
                # When session is not found, continue
                continue
            session = Session.from_dict(session_data)
            # Include trainee_id in the metadata
            metadata = dict(session.metadata) if session.metadata else dict()
            metadata["trainee_id"] = trainee_id
            session.metadata = metadata
            break
        if session is None:
            raise HowsoError("Session not found")
        return session

    def update_session(self, session_id: str, *, metadata: Mapping[Any, Any] | None = None) -> Session:
        """
        Update a session.

        .. NOTE::
            Updates the session across all loaded trainees.

        Parameters
        ----------
        session_id : str
            The id of the session to update metadata for.
        metadata : Mapping, optional
            Any key-value pair to store as custom metadata for the session.

        Returns
        -------
        howso.client.schemas.Session
            The updated session instance.

        Raises
        ------
        TypeError
            If `metadata` is non-None and not a dictionary.
        HowsoError
            If `session_id` is not found for the active session or any of
            the session(s) of a loaded Trainees.
        """
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("`metadata` must be a Mapping")
        if self.configuration.verbose:
            print(f"Updating session for session with id: {session_id}")

        updated_session = None
        modified_date = datetime.now(UTC)
        # We remove the trainee_id since this may have been set by the
        # get_session(s) methods and is not needed to be stored in the model.
        if metadata is not None and "trainee_id" in metadata:
            metadata = dict(metadata)
            metadata.pop("trainee_id", None)

        # Update session across all loaded trainees
        for trainee_id in self.trainee_cache.ids():
            try:
                session_data = self.execute(trainee_id, "get_session_metadata", {"session": session_id})
                if session_data is None:
                    continue  # Not found
            except HowsoError:
                # When session is not found, continue
                continue
            session_data["metadata"] = metadata
            session_data["modified_date"] = modified_date
            self.execute(trainee_id, "set_session_metadata", {
                "session": session_id,
                "metadata": session_data,
            })
            updated_session = Session.from_dict(session_data)

        if self.active_session.id == session_id:
            # Update active session
            self._active_session.metadata = metadata
            self._active_session._modified_date = modified_date
            if updated_session is None:
                updated_session = self.active_session
        elif updated_session is None:
            # If session_id was not for the active session or any session
            # of loaded trainees, raise error
            raise HowsoError("Session not found")
        return updated_session

    def get_hierarchy(self, trainee_id: str, *, trainee_path: Iterable[str] | None = None) -> dict[str, Any]:
        """
        Get the hierarchy schema of a Trainee.

        Parameters
        ----------
        trainee_id : str
            The root Trainee id.
        trainee_path : Iterable of str, optional
            The path of a sub-Trainee to filter the hierarchy schema to.

        Returns
        -------
        dict
            The hierarchy schema of the Trainee.
        """
        if trainee_path is not None:
            trainee_path = list(trainee_path)
        return self.execute(trainee_id, "get_hierarchy", {"path_list": trainee_path})

    @auto_progress("Merge trainees", indeterminate=True)
    def combine_trainee_with_subtrainees(
        self,
        trainee_id: str,
        child_ids: Iterable[str] | None = None,
        *,
        skip_auto_analyze: bool = False,
        trainee_path: Iterable[str] | None = None,
    ) -> CombineTraineesResult:
        """
        Combine cases from child Trainees into the parent Trainee and delete the child Trainees.

        Parameters
        ----------
        trainee_id : str
            The ID of a parent Trainee to combine any child Trainees into. When `trainee_path` is specified, this
            is instead the root Trainee of the hierarchy.
        child_ids : Iterable of str, optional
            The IDs of child Trainees to combine. If not specified, all immediate child Trainees will be combined.
        skip_auto_analyze : bool, default False
            When enabled, will not auto_analyze and will instead return the status "analyze" which indicates that
            an analyze call is recommended.
        trainee_path : Iterable of str, optional
            The path of a sub-Trainee to combine any child Trainees into.

        Returns
        -------
        CombineTraineesResult
            The resulting status of the combined Trainee data.
        """
        if child_ids is not None:
            child_ids = list(child_ids)
        if trainee_path is not None:
            trainee_path = list(trainee_path)
        response = self.execute(
            trainee_id,
            "combine_with_subtrainees",
            {
                "child_ids": child_ids,
                "skip_auto_analyze": skip_auto_analyze,
            },
            path=trainee_path,
        )
        return CombineTraineesResult(status=response.get("status"))
