from __future__ import annotations

from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Mapping,
    MutableMapping,
    Sized,
)
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TYPE_CHECKING
from uuid import UUID
import warnings

import numpy as np
from pandas import DataFrame

from howso.client.exceptions import (
    HowsoError,
    UnsupportedArgumentWarning,
)
from howso.client.schemas import (
    GroupReaction,
    HowsoVersion,
    Project,
    Reaction,
    Session,
    Trainee,
    TraineeRuntime,
    TraineeRuntimeOptions,
)
from howso.client.typing import (
    AblationThresholdMap,
    CaseIndices,
    Cases,
    Distances,
    Evaluation,
    GenerateNewCases,
    LibraryType,
    Mode,
    NewCaseThreshold,
    Persistence,
    Precision,
    SeriesIDTracking,
    SeriesStopMap,
    SortByFeature,
    TabularData2D,
    TabularData3D,
    TargetedModel,
    TaskProgress,
    TrainStatus,
)
from howso.utilities import internals, utilities as util
from howso.utilities.feature_attributes.base import (
    FeatureAttributesBase,
    MultiTableFeatureAttributes,
    SingleTableFeatureAttributes,
)
from howso.utilities.features import serialize_cases
from howso.utilities.monitors import ProgressTimer
from howso.utilities.progress import auto_progress

if TYPE_CHECKING:
    from .cache import TraineeCache
    from .configuration import HowsoConfiguration


def _is_multithreaded_library_type(library_type: str | None) -> bool:
    """Report whether a Trainee runtime ``library_type`` names a multi-threaded build."""
    if not isinstance(library_type, str):
        return False
    return "mt" in library_type.strip().split("-")


class AbstractHowsoClient(ABC):
    """The base definition of the Howso client interface."""

    configuration: "HowsoConfiguration"  # pyright: ignore[reportMissingTypeArgument]  # noqa: UP037
    """The client configuration options."""

    _tokenizer: util.TokenizerProtocol
    """Tokenizer to use with tokenized string features."""

    ERROR_MESSAGES: Mapping[str, str] = MappingProxyType({
        "missing_session": "There is currently no active session. Begin a new session to continue.",
        "train_series_generator": (
            "When training from a series, the provided cases cannot come from "
            "a generator.  Use a list or DataFrame instead."
        ),
    })
    """Mapping of error code to default error message."""

    WARNING_MESSAGES: Mapping[str, str] = MappingProxyType({
        "invalid_precision": (
            'Supported values for `precision` are "exact" and "similar". The operation will be completed as '
            'if the value of `%s` is "exact".')
    })
    """Mapping of warning type to default warning message."""

    SUPPORTED_PRECISION_VALUES = ("exact", "similar")
    """Allowed values for precision."""

    @property
    def verbose(self) -> bool:
        """Get verbose flag."""
        # Backwards compatible reference to the verbose flag
        return self.configuration.verbose

    @property
    @abstractmethod
    def trainee_cache(self) -> TraineeCache:
        """Return the Trainee cache."""

    @property
    @abstractmethod
    def active_session(self) -> Session:
        """Return the active Session."""

    @property
    @abstractmethod
    def train_initial_batch_size(self) -> int:
        """The default number of cases in the first train batch."""

    @property
    @abstractmethod
    def react_initial_batch_size(self) -> int:
        """The default number of cases in the first react batch."""

    @staticmethod
    def sanitize_for_json(payload: Any, *, exclude_null: bool = False) -> Any:
        """
        Prepare payload for json serialization.

        Parameters
        ----------
        payload : Any
            The payload to sanitize.
        exclude_null : bool, default False
            If top level Mapping keys should be filtered out if they are null.

        Returns
        -------
        Any
            The sanitized payload.
        """
        payload = internals.sanitize_for_json(payload)
        if exclude_null and isinstance(payload, Mapping):
            payload = dict((k, v) for k, v in payload.items() if v is not None)
        return payload

    def resolve_feature_attributes(self, trainee_id: str) -> dict[str, dict]:
        """
        Resolve a Trainee's feature attributes.

        Returns cached feature attributes if available. Otherwise
        resolves the Trainee and cache's its feature attributes.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee.

        Returns
        -------
        dict
            The Trainee feature attributes.
        """
        cached = self.trainee_cache.get_item(trainee_id, None)
        if cached is None:
            # Trainee not yet cached, resolve it first
            trainee_id = self._resolve_trainee(trainee_id).id
            cached = self.trainee_cache.get_item(trainee_id)

        feature_attributes = cached.get("feature_attributes")
        if feature_attributes is None:
            # Feature attributes not yet cached, get them
            feature_attributes = self.get_feature_attributes(trainee_id)
            cached["feature_attributes"] = feature_attributes
        return feature_attributes

    @abstractmethod
    def _resolve_trainee(self, trainee_id: str, **kwargs) -> Trainee:
        """
        Resolve a Trainee resource.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee to resolve.

        Returns
        -------
        Trainee
            The Trainee object.
        """

    @abstractmethod
    def _auto_persist_trainee(self, trainee_id: str):
        """
        Automatically persists the Trainee if the persistence state allows.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee to persist.
        """

    @abstractmethod
    def _store_session(self, trainee_id: str, session: Session):
        """
        Store a session for a Trainee.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee.
        session : Session
            The session to store.
        """

    @abstractmethod
    def _should_react_batch(self, params: dict, total_size: int) -> bool:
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

    @abstractmethod
    def _get_trainee_thread_count(self, trainee_id: str) -> int:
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

    @abstractmethod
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
        """

    @abstractmethod
    def execute(self, trainee_id: str, label: str, payload: Any, **kwargs) -> Any:
        """
        Execute a label in Howso engine.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee.
        label : str
            The label to execute.
        payload : Any
            The payload to send to label.

        Returns
        -------
        Any
            The label's response.
        """

    @abstractmethod
    def execute_sized(self, trainee_id: str, label: str, payload: Any, **kwargs) -> tuple[Any, int, int]:
        """
        Execute a label in Howso engine and return the request and response sizes.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee.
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

    @abstractmethod
    def is_tracing_enabled(self, trainee_id: str) -> bool:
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

    @abstractmethod
    def get_version(self) -> HowsoVersion:
        """Get Howso version."""

    @abstractmethod
    def create_trainee(
        self,
        name: str | None = None,
        features: Mapping[str, Mapping] | None = None,
        *,
        id: str | UUID | None = None,
        library_type: LibraryType | None = None,
        max_wait_time: int | float | None = None,
        metadata: MutableMapping[str, Any] | None = None,
        overwrite_trainee: bool = False,
        persistence: Persistence = "allow",
        project: str | Project | None = None,
        random_seed: str | int | None = None,
        resources: Mapping[str, Any] | None = None,
        runtime: TraineeRuntimeOptions | None = None
    ) -> Trainee:
        """
        Create a trainee on the Howso service.

        A trainee can be thought of as "model" in traditional ML sense.

        Implementations of the client may honor different subsets of these
        parameters.

        Parameters
        ----------
        name : str, optional
            A name to use for the Trainee.
        features : dict, optional
            The Trainee feature attributes.
        id : str or UUID, optional
            A custom unique identifier to use with the Trainee, if the client
            implementation supports manually assigning the name.
        library_type : str, optional
            The library type of the Trainee, if the client implementation
            supports dynamically selecting this.

            .. deprecated:: 31.0
                Pass via `runtime` instead.
        max_wait_time : int or float, default 30
            The number of seconds to wait for a trainee to be created
            and become available before aborting gracefully, if the client
            supports this.

            Set to `0` (or None) to wait as long as the system-configured maximum for
            sufficient resources to become available, which is typically 20 minutes.
        metadata : MutableMapping, optional
            Arbitrary jsonifiable data to store along with the Trainee.
        overwrite_trainee : bool, default False
            If True, and if a trainee with name `trainee.name` already exists,
            the given trainee will delete the old trainee and create the new
            trainee.
        persistence : {"allow", "always", "never"}, default "allow"
            The requested persistence state of the Trainee.
        project : str or Project, optional
            The project to create this Trainee under, if the client
            implementation supports this project.
        random_seed : str | int, optional
            The initial random seed to set on the Trainee.
        resources : Mapping, optional
            Customize the resources provisioned for the Trainee instance.

            .. deprecated:: 80.0
                Pass via `runtime` instead.
        runtime : TraineeRuntimeOptions, optional
            Runtime options used by the Trainee, including the library type
            and resource and scaling options, if the client implementation
            supports setting these.  Takes precedence over `library_type` and
            `resources` if these options are set.

        Returns
        -------
        Trainee
            The trainee object that was created.
        """

    @abstractmethod
    def update_trainee(self, trainee: Mapping | Trainee) -> Trainee:
        """Update an existing trainee in the Howso service."""

    @abstractmethod
    def get_trainee(self, trainee_id: str) -> Trainee:
        """Get an existing trainee from the Howso service."""

    @abstractmethod
    def get_trainee_runtime(self, trainee_id: str) -> TraineeRuntime:
        """
        Get runtime details of a Trainee.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee.

        Returns
        -------
        TraineeRuntime
            The Trainee runtime details. Including Trainee version and
            configuration parameters.
        """

    def get_trainee_concurrency(self, trainee_id: str) -> int | None:
        """
        Get the number of read requests a Trainee can usefully run in parallel.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee.

        Returns
        -------
        int | None
            The current number of possible parallel requests, or None if the
            Trainee can never usefully run multiple concurrent requests.
        """
        return None

    def is_multithreaded(self, trainee_id: str) -> bool:
        """
        Report whether a Trainee's engine runs on a multi-threaded Amalgam build.

        A multi-threaded build tolerates concurrent calls into one engine: it
        can be polled for progress while it works and can serve requests from
        several threads at once. A single-threaded build, including the OpenMP
        build, does neither safely.

        The answer is a snapshot. A client whose Trainees can change library
        type may answer differently on a later call.

        This implementation reads ``library_type`` from
        :meth:`get_trainee_runtime` and reports True only for the ``mt``
        library type. Clients that can identify their build more directly
        override it.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee.

        Returns
        -------
        bool
            True when the build is confirmed multi-threaded; False for a
            single-threaded build or an unrecognized library type.
        """
        runtime = self.get_trainee_runtime(trainee_id)
        return _is_multithreaded_library_type(runtime.get("library_type"))

    @abstractmethod
    def query_trainees(self, search_terms: str | None = None) -> list[dict]:
        """Query accessible Trainees."""

    @abstractmethod
    def delete_trainee(self, trainee_id: str, *, file_path: Path | str | None = None):
        """Delete a Trainee from the Howso service."""

    @abstractmethod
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
        """Copy a trainee in the Howso service."""

    @abstractmethod
    def acquire_trainee_resources(self, trainee_id: str, *, max_wait_time: int | float | None = None):
        """Acquire resources for a Trainee in the Howso service."""

    @abstractmethod
    def release_trainee_resources(self, trainee_id: str):
        """Release a Trainee's resources from the Howso service."""

    @abstractmethod
    def persist_trainee(self, trainee_id: str):
        """Persist a trainee in the Howso service."""

    @abstractmethod
    def begin_session(self, name: str | None = "default", metadata: Mapping | None = None) -> Session:
        """Begin a new session."""

    @abstractmethod
    def query_sessions(
        self,
        search_terms: str | None = None,
        *,
        trainee: str | Trainee | None = None,
        **kwargs
    ) -> list[Session]:
        """Query all accessible sessions."""

    @abstractmethod
    def get_session(self, session_id: str) -> Session:
        """Get session details."""

    @abstractmethod
    def update_session(self, session_id: str, *, metadata: Mapping | None = None) -> Session:
        """Update a session."""

    def set_random_seed(self, trainee_id: str, seed: str | int):
        """
        Set the random seed for the Trainee.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to set the random seed for.
        seed : str or int
            The random seed.
            Ex: ``7998``, ``"myrandomseed"``
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Setting random seed for Trainee with id: {trainee_id}")
        self.execute(trainee_id, "set_random_seed", {"seed": seed})
        self._auto_persist_trainee(trainee_id)

    def get_random_state(self, trainee_id: str) -> str:
        """
        Get the random state for the Trainee.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to get the random state for.

        Returns
        -------
        str
            The string representation of the random state in base64.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Getting random state for Trainee with id: {trainee_id}")
        ret = self.execute(trainee_id, "get_random_state", "")

        if isinstance(ret, dict):
            return ret.get("state", "")
        return ""

    @auto_progress("Train")
    def train(  # noqa: C901
        self,
        trainee_id: str,
        cases: TabularData2D | Generator[DataFrame, int],
        features: Collection[str] | None = None,
        *,
        accumulate_weight_feature: str | None = None,
        batch_size: int | None = None,
        derived_features: Collection[str] | None = None,
        initial_batch_size: int | None = None,
        input_is_substituted: bool = False,
        num_cases: int | None = None,
        progress_callback: Callable | None = None,
        series: str | None = None,
        skip_auto_analyze: bool = False,
        skip_reduce_data: bool = False,
        start_index: int | None = None,
        train_weights_only: bool = False,
        validate: bool = True,
    ) -> TrainStatus:
        """
        Train one or more cases into a Trainee.

        Parameters
        ----------
        trainee_id : str
            The ID of the target Trainee.
        cases : list of list of object or pandas.DataFrame or generator
                yielding DataFrame and accepting int
            One or more cases to train into the model.  If this is a
            generator, this method will send back a desired length for the
            next DataFrame to be yielded.
        features : Collection of str, optional
            The feature names corresponding to the case values.
            This parameter should be provided in the following scenarios:

                a. When cases are not in the format of a DataFrame, or
                   the DataFrame does not define named columns.
                b. You want to train only a subset of columns defined in your
                   cases DataFrame.
                c. You want to re-order the columns that are trained.

        accumulate_weight_feature : str, optional
            Name of feature into which to accumulate neighbors'
            influences as weight for ablated cases. If unspecified, will not
            accumulate weights.
        batch_size : int, optional
            Define the number of cases to train at once. If left unspecified,
            the batch size will be determined automatically.
        derived_features : Collection of str, optional
            Feature names for which values should be derived in the specified
            order. If this list is not provided, features with the
            'auto_derive_on_train' feature attribute set to True will be
            auto-derived. If provided an empty list, no features are derived.
            Any derived_features that are already in the 'features' list will
            not be derived since their values are being explicitly provided.
        initial_batch_size : int, optional
            Define the number of cases to train in the first batch. If
            unspecified, the value of the ``train_initial_batch_size`` property
            is used. The number of cases in following batches will be
            automatically adjusted. This value is ignored if ``batch_size`` is
            specified.
        input_is_substituted : bool, default False
            if True assumes provided nominal feature values have
            already been substituted.
        num_cases : int, optional
            Number of cases, used only for progress reporting and only when
            `cases` is a generator.
        progress_callback : callable, optional
            A callback method that will be called before each
            batched call to train and at the end of training. The method is
            given a ProgressTimer containing metrics on the progress and timing
            of the train operation.
        series : str, optional
            Name of the series to pull features and case values
            from internal series storage. If specified, trains on all cases
            that are stored in the internal series store for the specified
            series. The trained feature set is the combined features from
            storage and the passed in features. If cases is of length one,
            the value(s) of this case are appended to all cases in the series.
            If cases is the same length as the series, the value of each case
            in cases is applied in order to each of the cases in the series.
            cases must not be a generator if this option is provided.
        skip_auto_analyze : bool, default False
            When true, the Trainee will not auto-analyze when appropriate.
            Instead, the return dict will have a "needs_analyze" flag if an
            `analyze` is needed.
        skip_reduce_data : bool, default False
            When true, the Trainee will not call `reduce_data` when
            appropriate. Instead, the return dict will have a
            "needs_data_reduction" flag if a call to `reduce_data` is
            recommended.
        start_index : int, optional
            When specified, the indices of trained cases will start at this
            value. This value must be greater than the latest index trained
            in the active session.
        train_weights_only : bool, default False
            When true, and accumulate_weight_feature is provided,
            will accumulate all of the cases' neighbor weights instead of
            training the cases into the model.
        validate : bool, default True
            Whether to validate the data against the provided feature
            attributes. Issues warnings if there are any discrepancies between
            the data and the features dictionary.

        Returns
        -------
        dict
            A dict containing variable keys if there are important messages to
            share from the Engine, such as 'needs_analyze` and
            'needs_data_reduction'. Otherwise, an empty dict.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        feature_attributes = self.resolve_feature_attributes(trainee_id)

        if not self.active_session:
            raise HowsoError(self.ERROR_MESSAGES["missing_session"], code="missing_session")

        if series and not isinstance(cases, (list, DataFrame)):
            raise HowsoError(self.ERROR_MESSAGES["train_series_generator"], code="train_series_generator")

        # Make sure single table dicts are wrapped by SingleTableFeatureAttributes
        if (
            isinstance(feature_attributes, Mapping) and
            not isinstance(feature_attributes, FeatureAttributesBase)
        ):
            feature_attributes = SingleTableFeatureAttributes(feature_attributes, {})

        # See if any features were inferred to have data that is unsupported by the OS.
        # Issue a warning and drop the feature before training, if so.
        unsupported_features = self._get_unsupported_features(feature_attributes)
        if not isinstance(cases, list):
            for feature in unsupported_features:
                warnings.warn(
                    f"Ignoring feature {feature} as it contains values that are too "
                    "large or small for your operating system. Please evaluate the "
                    "bounds for this feature.")
            if isinstance(cases, DataFrame):
                cases, features = self._drop_unsupported_features(cases, features, unsupported_features)

        util.validate_list_shape(features, 1, "features", "str")

        # Create the batch scaler.
        batch_scaler: internals.BaseBatchScalingManager
        if series is not None:
            # If training series, always send full size
            # (We have already checked that we do not have a generator)
            assert isinstance(cases, (list, DataFrame))
            batch_scaler = internals.FixedBatchScalingManager(len(cases))
        elif batch_size and isinstance(cases, (list, DataFrame)):
            # Caller requested a fixed batch size
            batch_scaler = internals.FixedBatchScalingManager(batch_size)
        else:
            # Scale the batch size automatically
            start_batch_size = initial_batch_size or self.train_initial_batch_size
            batch_scaler = internals.BatchScalingManager(start_batch_size,
                                                         max(self._get_trainee_thread_count(trainee_id), 1))

        # If we weren't given a case generator, wrap the cases we have in one.
        gen: Generator[TabularData2D, int]
        if isinstance(cases, (list, DataFrame)):
            # Validate the data up front.
            self._train_validate_cases(cases, feature_attributes, validate)
            if features is None:
                features = internals.get_features_from_data(cases)
            serialized_cases = serialize_cases(cases, features, feature_attributes, warn=True,
                                               tokenizer=self._tokenizer) or []
            gen = internals.batch_lists(serialized_cases, batch_scaler.batch_size)
        else:
            gen = cases

        # We need to know (or guess at) a number of cases to create a progress
        # timer.
        if isinstance(cases, (list, DataFrame)):
            # Use the actual number of cases, ignore the parameter if given.
            num_cases = len(cases)
        elif num_cases is None:  # and cases is a generator
            # Start at 0, and we'll need to dynamically update as we go along.
            num_cases = 0

        status: TrainStatus = {}

        if self.configuration.verbose:
            print(f"Training session(s) on Trainee with id: {trainee_id}")

        with ProgressTimer(num_cases) as progress:
            # TODO: this could fail if the generator produces nothing at all,
            # in which case we should do something useful.
            batch = next(gen)

            while True:
                if isinstance(batch, DataFrame):
                    # Remove the unsupported features from each batch before validating it.
                    batch, features = self._drop_unsupported_features(batch, features, unsupported_features)
                    # Validate each batch of cases separately.
                    self._train_validate_cases(batch, feature_attributes, validate)
                    # Come up with the feature list, if this is the first batch we've ever seen.
                    if features is None:
                        features = internals.get_features_from_data(batch)
                    # Turn the batch into data primitives to pass off to the engine.
                    batch_cases = serialize_cases(batch, features, feature_attributes, warn=True,
                                                  tokenizer=self._tokenizer) or []
                else:
                    # We've already validated and serialized the data, so use this batch as-is.
                    batch_cases = batch
                num_batch_cases = len(batch_cases)

                # If the batch scaler allows setting the number of cases, set it to the actual number we got.
                if isinstance(batch_scaler,
                              internals.BatchScalingManager) and num_batch_cases != batch_scaler.batch_size:
                    batch_scaler.batch_size = num_batch_cases

                # It's possible we've had to guess at the total count, so make
                # sure the total count at least includes this batch.
                progress.total_ticks = max(progress.total_ticks, progress.current_tick + num_batch_cases)
                if callable(progress_callback):
                    progress_callback(progress)
                start_time = datetime.now(timezone.utc)
                response, in_size, out_size = self.execute_sized(trainee_id, "train", {
                    "accumulate_weight_feature": accumulate_weight_feature,
                    "cases": batch_cases,
                    "derived_features": derived_features,
                    "features": features,
                    "input_is_substituted": input_is_substituted,
                    "series": series,
                    "session": self.active_session.id,
                    "skip_auto_analyze": skip_auto_analyze,
                    "skip_reduce_data": skip_reduce_data,
                    "start_index": start_index,
                    "train_weights_only": train_weights_only,
                })
                end_time = datetime.now(timezone.utc)
                start_index = None

                if response and response.get("status") == "analyze":
                    status["needs_analyze"] = True
                if response and response.get("status") == "reduce_data":
                    status["needs_data_reduction"] = True

                progress.update(num_batch_cases)
                batch_scaler.update(end_time - start_time, (in_size, out_size))

                try:
                    batch = gen.send(batch_scaler.batch_size)
                except StopIteration:
                    break

        # Final call to batch callback on completion
        if callable(progress_callback):
            progress_callback(progress)

        self._store_session(trainee_id, self.active_session)
        self._auto_persist_trainee(trainee_id)

        return status

    @staticmethod
    def _get_unsupported_features(feature_attributes: FeatureAttributesBase) -> list[str]:
        """
        Get the names of features that contain data unsupported by the Engine.

        Parameters
        ----------
        feature_attributes : FeatureAttributesBase
            Single table feature attributes, or multi-table feature attributes
            whose tables are each checked.

        Returns
        -------
        list of str
            The unsupported feature names, without duplicates, in the order
            first seen.
        """
        if isinstance(feature_attributes, MultiTableFeatureAttributes):
            tables = list(feature_attributes.values())
        else:
            tables = [feature_attributes]
        unsupported_features: list[str] = []
        for table in tables:
            if isinstance(table, SingleTableFeatureAttributes):
                unsupported_features.extend(feat for feat in table.keys() if table.has_unsupported_data(feat))
        return list(dict.fromkeys(unsupported_features))

    @staticmethod
    def _drop_unsupported_features(
        cases: DataFrame,
        features: Collection[str] | None,
        unsupported_features: Collection[str],
    ) -> tuple[DataFrame, Collection[str] | None]:
        """
        Remove unsupported features from cases to train and from their feature list.

        `cases` itself is not modified. Unsupported features absent from
        `cases` or `features` are ignored.

        Parameters
        ----------
        cases : DataFrame
            The cases to train.
        features : Collection of str, optional
            The features to train, if given explicitly.
        unsupported_features : Collection of str
            The names of the features to remove.

        Returns
        -------
        DataFrame
            The cases without the unsupported features.
        Collection of str or None
            The features without the unsupported features, in their original
            order, or None if `features` is None.
        """
        if not unsupported_features:
            return cases, features
        cases = cases.drop(columns=unsupported_features, errors="ignore")
        if features is not None:
            features = [feature for feature in features if feature not in unsupported_features]
        return cases, features

    def _train_validate_cases(self, cases: TabularData2D, feature_attributes: FeatureAttributesBase, validate: bool):
        """
        Validate a batch of cases as passed to `train()`.

        If `train()` was passed a `pd.DataFrame` or a list of cases, this
        expects the entire set of cases passed up front.  If it was passed a
        generator, then it expects a single batch out of the generator.

        Other parameters are generally passed through from `train()`.
        """
        # Check to see if the feature attributes still generally describe
        # the data, and warn the user if they do not
        if isinstance(cases, DataFrame) and validate:
            # MultiTableFeatureAttributes does not yet support DataFrame validation
            with suppress(NotImplementedError):
                feature_attributes.validate(cases)

    @auto_progress("Impute", indeterminate=True)
    def impute(
        self,
        trainee_id: str,
        features: Collection[str] | str | None = None,
        features_to_impute: Collection[str] | None = None,
        batch_size: int = 1,
        task_id: str | None = None,
    ):
        """
        Impute, or fill in the missing values, for the specified features.

        If no 'features' are specified, will use all features in the trainee
        for imputation. If no 'features_to_impute' are specified, will impute
        all features specified by 'features'.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to impute.
        features : Collection of str or str, optional
            A list of feature names to use for imputation.
            If not specified, all features will be used imputed.
            A single string will be wrapped in a list.
        features_to_impute : Collection of str, optional
            A list of feature names to impute.
            If not specified, features will be used (see above)
        batch_size : int, default 1
            Smaller batch size will increase accuracy and decrease speed.
            Batch size indicates how many rows to fill before recomputing
            conviction.

            The default value (which is 1) should return the best accuracy but
            might be slower. Higher values should improve performance but may
            decrease accuracy of results.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        """
        # Since Collection[str] is indistinguishable from str, let's just
        # convert a single string to a list of the one string.
        if isinstance(features, str):
            features = [features]
        trainee_id = self._resolve_trainee(trainee_id).id
        if not self.active_session:
            raise HowsoError(self.ERROR_MESSAGES["missing_session"], code="missing_session")
        util.validate_list_shape(features, 1, "features", "str")
        util.validate_list_shape(features_to_impute, 1, "features_to_impute", "str")

        if self.configuration.verbose:
            print(f"Imputing Trainee with id: {trainee_id}")
        self.execute(trainee_id, "impute", {
            "batch_size": batch_size,
            "features": features,
            "features_to_impute": features_to_impute,
            "session": self.active_session.id,
            "task_id": task_id,
        })
        self._auto_persist_trainee(trainee_id)

    def remove_cases(
        self,
        trainee_id: str,
        num_cases: int | None = None,
        *,
        case_indices: CaseIndices | None = None,
        condition: Mapping | None = None,
        condition_session: str | None = None,
        distribute_weight_feature: str | None = None,
        precision: Precision | None = None,
    ) -> int:
        """
        Remove training cases from a Trainee.

        The training cases will be completely purged from the model and
        the model will behave as if it had never been trained with them.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to remove cases from.
        num_cases : int, optional
            The limit on the number of cases to remove. If ``num_cases`` is
            unspecified and ``case_indices`` is unspecified, then up to
            :math:``k`` cases will be removed if ``precision`` is "similar" or
            no limit if ``precision`` is "exact".
            Ignored if case_indices is specified.
        case_indices : Sequence of tuple of {str, int}, optional
            A list of tuples containing session ID and session training index
            for each case to be removed.
        condition : Mapping of str to object, optional
            The condition map to select the cases to remove that meet all the
            provided conditions. Ignored if case_indices is specified.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.

            .. TIP::
                Example 1 - Remove all cases with missing values for `feature_name`::

                    condition = {"feature_name": None}

                Example 2 - Remove cases that have the value 10::

                    condition = {"feature_name": 10}

                Example 3 - Remove cases that have a value in range [10, 20]::

                    condition = {"feature_name": [10, 20]}

                Example 4 - Remove cases that have a value greater or equal to 10::

                    condition = {"feature_name": [10, None]}

                Example 5 - Remove cases that match one of ['a', 'c', 'e']::

                    condition = {"feature_name": ['a', 'c', 'e']}

        condition_session : str, optional
            If specified, ignores the condition and operates on cases for
            the specified session id. Ignored if case_indices is specified.
        distribute_weight_feature : str, optional
            When specified, will distribute the removed cases' weights
            from this feature into their neighbors.
        precision : {"exact", "similar"}, optional
            The precision to use when removing the cases, defaults to "exact".
            Ignored if case_indices is specified.

        Returns
        -------
        int
            The number of cases removed.

        Raises
        ------
        ValueError
            If `num_cases` is not at least 1.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if num_cases is not None and num_cases < 1:
            raise ValueError("`num_cases` must be a value greater than 0 if specified.")

        if precision is not None and precision not in self.SUPPORTED_PRECISION_VALUES:
            warnings.warn(self.WARNING_MESSAGES["invalid_precision"].format("precision"))

        # Convert session instance to id
        if (
            isinstance(condition, MutableMapping) and
            isinstance(condition.get(".session"), Session)
        ):
            condition[".session"] = condition[".session"].id

        if self.configuration.verbose:
            print(f"Removing case(s) from Trainee with id: {trainee_id}")

        result = self.execute(trainee_id, "remove_cases", {
            "case_indices": case_indices,
            "condition": condition,
            "condition_session": condition_session,
            "distribute_weight_feature": distribute_weight_feature,
            "num_cases": num_cases,
            "precision": precision,
        })
        self._auto_persist_trainee(trainee_id)
        if not result:
            return 0
        return result.get("count", 0)

    def move_cases(
        self,
        trainee_id: str,
        num_cases: int,
        *,
        case_indices: CaseIndices | None = None,
        condition: Mapping | None = None,
        condition_session: str | None = None,
        precision: Precision | None = None,
        preserve_session_data: bool = False,
        source_id: str | None = None,
        source_path: Collection[str] | None = None,
        target_id: str | None = None,
        target_path: Collection[str] | None = None,
    ) -> int:
        """
        Move training cases from one Trainee to another in the hierarchy.

        Parameters
        ----------
        trainee_id : str
            The identifier of the Trainee doing the moving.
        num_cases : int
            The number of cases to move; minimum 1 case must be moved.
            Ignored if case_indices is specified.
        case_indices : Sequence of tuple of {str, int}, optional
            A list of tuples containing session ID and session training index
            for each case to be removed.
        condition : Mapping, optional
            The condition map to select the cases to move that meet all the
            provided conditions. Ignored if case_indices is specified.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.

            .. TIP::
                Example 1 - Move all cases with missing values for `feature_name`::

                    condition = {"feature_name": None}

                Example 2 - Move cases that have the value 10::

                    condition = {"feature_name": 10}

                Example 3 - Move cases that have a value in range [10, 20]::

                    condition = {"feature_name": [10, 20]}

                Example 4 - Move cases that have a value greater or equal to 10::

                    condition = {"feature_name": [10, None]}

                Example 5 - Move cases that match one of ['a', 'c', 'e']::

                    condition = {"feature_name": ['a', 'c', 'e']}

                Example 5 - Move cases using session name and index::

                    condition = {'.session':'your_session_name',
                                '.session_index': 1}

        condition_session : str, optional
            If specified, ignores the condition and operates on cases for
            the specified session id. Ignored if case_indices is specified.
        precision : {"exact", "similar"}, optional
            The precision to use when moving the cases. Options are 'exact'
            or 'similar'. If not specified, "exact" will be used.
            Ignored if case_indices is specified.
        preserve_session_data : bool, default False
            When True, will move cases without cleaning up session data.
        source_id : str, optional
            The source trainee unique id from which to move cases. Ignored
            if source_path is specified. If neither source_path nor
            source_id are specified, moves cases from the trainee itself.
        source_path : list of str, optional
            List of strings specifying the user-friendly path of the child
            subtrainee from which to move cases.
        target_id : str, optional
            The target trainee id to move the cases to. Ignored if
            target_path is specified. If neither target_path nor
            target_id are specified, moves cases to the trainee itself.
        target_path : list of str, optional
            List of strings specifying the user-friendly path of the child
            subtrainee to move cases to.

        Returns
        -------
        int
            The number of cases moved.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if not self.active_session:
            raise HowsoError(self.ERROR_MESSAGES["missing_session"], code="missing_session")

        if num_cases < 1:
            raise ValueError("num_cases must be a value greater than 0")

        if precision is not None and precision not in self.SUPPORTED_PRECISION_VALUES:
            warnings.warn(self.WARNING_MESSAGES["invalid_precision"].format("precision"))

        # Convert session instance to id
        if (
            isinstance(condition, MutableMapping) and
            isinstance(condition.get(".session"), Session)
        ):
            condition[".session"] = condition[".session"].id

        if self.configuration.verbose:
            print(f"Moving case(s) from Trainee with id: {trainee_id}")

        result = self.execute(trainee_id, "move_cases", {
            "case_indices": case_indices,
            "condition": condition,
            "condition_session": condition_session,
            "num_cases": num_cases,
            "precision": precision,
            "preserve_session_data": preserve_session_data,
            "session": self.active_session.id,
            "source_id": source_id,
            "source_path": source_path,
            "target_id": target_id,
            "target_path": target_path,
        })
        self._auto_persist_trainee(trainee_id)
        if not result:
            return 0
        return result.get("count", 0)

    def edit_cases(
        self,
        trainee_id: str,
        feature_values: Collection[Any] | DataFrame,
        *,
        case_indices: CaseIndices | None = None,
        condition: Mapping | None = None,
        condition_session: str | None = None,
        features: Collection[str] | None = None,
        num_cases: int | None = None,
        precision: Precision | None = None,
    ) -> int:
        """
        Edit feature values for the specified cases.

        Updates the accumulated data mass for the model proportional to the
        number of cases and features modified.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to edit the cases of.
        feature_values : list of object or pandas.DataFrame
            The feature values to edit the case(s) with. If specified as a list,
            the order corresponds with the order of the `features` parameter.
            If specified as a DataFrame, only the first row will be used.
        case_indices : Sequence of tuple of {str, int}, optional
            Sequence of tuples containing the session id and index, where index
            is the original 0-based index of the case as it was trained into
            the session. This explicitly specifies the cases to edit. When
            specified, `condition` and `condition_session` are ignored.
        condition : Mapping, optional
            A condition map to select which cases to edit. Ignored when
            `case_indices` are specified.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.

        condition_session : str, optional
            If specified, ignores the condition and operates on all cases for
            the specified session.
        features : Collection of str, optional
            The names of the features to edit. Required when `feature_values`
            is not specified as a DataFrame.
        num_cases : int, default None
            The maximum amount of cases to edit. If not specified, the limit
            will be k cases if precision is "similar", or no limit if precision
            is "exact".
        precision : {"exact", "similar"}, optional
            The precision to use when moving the cases, defaults to "exact".

        Returns
        -------
        int
            The number of cases modified.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if not self.active_session:
            raise HowsoError(self.ERROR_MESSAGES["missing_session"], code="missing_session")

        if precision is not None and precision not in self.SUPPORTED_PRECISION_VALUES:
            warnings.warn(self.WARNING_MESSAGES["invalid_precision"].format("precision"))

        if case_indices is not None:
            util.validate_case_indices(case_indices)

        # Serialize feature_values
        serialized_feature_values = None
        if isinstance(feature_values, Collection | DataFrame):
            feature_attributes = self.resolve_feature_attributes(trainee_id)
            if features is None:
                features = internals.get_features_from_data(feature_values, data_parameter="feature_values")
            serialized_feature_values = serialize_cases(feature_values, features, feature_attributes,
                                                        tokenizer=self._tokenizer)
            if serialized_feature_values:
                # Only a single case should be provided
                serialized_feature_values = serialized_feature_values[0]

        # Convert session instance to id
        if (
            isinstance(condition, MutableMapping) and
            isinstance(condition.get(".session"), Session)
        ):
            condition[".session"] = condition[".session"].id

        if self.configuration.verbose:
            print(f"Editing case(s) in Trainee with id: {trainee_id}")

        result = self.execute(trainee_id, "edit_cases", {
            "case_indices": case_indices,
            "condition": condition,
            "condition_session": condition_session,
            "feature_values": serialized_feature_values,
            "features": features,
            "num_cases": num_cases,
            "precision": precision,
            "session": self.active_session.id,
        })
        self._auto_persist_trainee(trainee_id)
        if not result:
            return 0
        return result.get("count", 0)

    def adjust_case_weights(
        self,
        trainee_id: str,
        factor: float,
        *,
        case_indices: CaseIndices | None = None,
        condition: Mapping | None = None,
        weight_feature: str | None = None,
    ) -> None:
        """
        Multiply the weights of the specified cases by a factor.

        If neither `case_indices` nor `condition` is specified, the weights of
        all cases are adjusted. Cases without a value for the weight feature
        are initialized with a weight of 1 before being adjusted.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to adjust the case weights of.
        factor : float
            The factor to multiply the specified cases' weights by.
        case_indices : CaseIndices or Sequence of tuple of {str, int}, optional
            Sequence of tuples containing the session id and index, where index
            is the original 0-based index of the case as it was trained into
            the session. This explicitly specifies the cases to adjust. May
            not be specified with `condition`.
        condition : Mapping, optional
            A condition map to select which cases to adjust. May not be
            specified with `case_indices`.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.

        weight_feature : str, optional
            The name of the weight feature whose values should be adjusted.
            Defaults to ".case_weight".
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if not self.active_session:
            raise HowsoError(self.ERROR_MESSAGES["missing_session"], code="missing_session")

        if case_indices is not None:
            util.validate_case_indices(case_indices)

        # Convert session instance to id
        if (
            isinstance(condition, MutableMapping) and
            isinstance(condition.get(".session"), Session)
        ):
            condition[".session"] = condition[".session"].id

        if self.configuration.verbose:
            print(f"Adjusting case weights in Trainee with id: {trainee_id}")

        self.execute(trainee_id, "adjust_case_weights", {
            "case_indices": case_indices,
            "condition": condition,
            "factor": factor,
            "session": self.active_session.id,
            "weight_feature": weight_feature,
        })
        self._auto_persist_trainee(trainee_id)

    def remove_series_store(self, trainee_id: str, series: str | None = None):
        """
        Clear any stored series from the Trainee.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to remove the series store from.
        series : str, optional
            The ID of the series to clear.
            If None, the Trainee's entire series store will be cleared.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Removing stored series from Trainee with id: {trainee_id} and series: {series}")
        self.execute(trainee_id, "remove_series_store", {"series": series})

    def append_to_series_store(
        self,
        trainee_id: str,
        series: str,
        contexts: TabularData2D,
        *,
        context_features: Collection[str] | None = None
    ):
        """
        Append the specified contexts to a series store.

        For use with train series.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to append to.
        series : str
            The name of the series store to append to.
        contexts : list of list of object or pandas.DataFrame
            The list of list of context values to append to the series.
            When the value is a DataFrame, the value will be used to populate
            both `context_values` and `context_features` parameters of the Engine.
            When the value is a list, `context_features` must also be specified.
        context_features : Collection of str, optional
            The feature names corresponding to context values. If `contexts`
            is a DataFrame, overrides what columns will be used in `context_values`
            supplied to the Engine.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        feature_attributes = self.resolve_feature_attributes(trainee_id)

        if context_features is None:
            context_features = internals.get_features_from_data(
                contexts,
                data_parameter="contexts",
                features_parameter="context_features"
            )

        # Preprocess contexts
        serialized_contexts = serialize_cases(contexts, context_features, feature_attributes,
                                              tokenizer=self._tokenizer)

        if self.configuration.verbose:
            print(f"Appending to series store for Trainee with id: {trainee_id}, and series: {series}")

        self.execute(trainee_id, "append_to_series_store", {
            "context_features": context_features,
            "context_values": serialized_contexts,
            "series": series,
        })

    def set_substitute_feature_values(self, trainee_id: str, substitution_value_map: Mapping):
        """
        Set a Trainee's substitution map for use in extended nominal generation.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to set substitute feature values for.
        substitution_value_map : Mapping
            A dictionary of feature name to a dictionary of feature value to
            substitute feature value.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Setting substitute feature values for Trainee with id: {trainee_id}")
        self.execute(trainee_id, "set_substitute_feature_values", {
            "substitution_value_map": substitution_value_map
        })
        self._auto_persist_trainee(trainee_id)

    def get_substitute_feature_values(self, trainee_id: str, clear_on_get: bool = True) -> dict:
        """
        Get a substitution map for use in extended nominal generation.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to get the substitution feature values from.
        clear_on_get : bool, default True
            Clears the substitution values map in the Trainee upon retrieving
            them. This is done if it is desired to prevent the substitution map
            from being persisted. If set to False the model will not be cleared
            which preserves substitution mappings if the model is saved;
            representing a potential privacy leak should the substitution map
            be made public.

        Returns
        -------
        dict of dict
            A dictionary of feature name to a dictionary of feature value to
            substitute feature value.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Getting substitute feature values from Trainee with id: {trainee_id}")
        result = self.execute(trainee_id, "get_substitute_feature_values", {})
        if clear_on_get:
            self.execute(trainee_id, "set_substitute_feature_values", {
                "substitution_value_map": {}
            })
            self._auto_persist_trainee(trainee_id)
        if result is None:
            return dict()
        return result

    def set_feature_attributes(
        self,
        trainee_id: str,
        feature_attributes: Mapping[str, Mapping]
    ) -> dict[str, dict]:
        """
        Set feature attributes for a Trainee.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee.
        feature_attributes : Mapping of str to Mapping
            A dict of dicts of feature attributes. Each key is the feature
            'name' and each value is a dict of feature-specific parameters.

            Example::

                {
                    "length": { "type" : "continuous", "decimal_places": 1 },
                    "width": { "type" : "continuous", "significant_digits": 4 },
                    "degrees": { "type" : "continuous", "cycle_length": 360 },
                    "class": { "type" : "nominal" }
                }

        Returns
        -------
        dict
            The updated dictionary of feature name to dictionary of feature attributes.
        """
        trainee_id = self._resolve_trainee(trainee_id).id

        if not isinstance(feature_attributes, Mapping):
            raise ValueError("`feature_attributes` must be a dict")
        if self.configuration.verbose:
            print(f"Setting feature attributes for Trainee with id: {trainee_id}")

        updated_feature_attributes = self.execute(trainee_id, "set_feature_attributes", {
            "feature_attributes": internals.preprocess_feature_attributes(feature_attributes),
        })
        updated_feature_attributes = internals.postprocess_feature_attributes(updated_feature_attributes)
        self._auto_persist_trainee(trainee_id)

        # Update trainee in cache
        cached_trainee = self.trainee_cache.get_item(trainee_id)
        cached_trainee["feature_attributes"] = updated_feature_attributes
        return updated_feature_attributes

    def get_feature_attributes(self, trainee_id: str) -> dict[str, dict]:
        """
        Get stored feature attributes.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee.

        Returns
        -------
        dict
            A dictionary of feature name to dictionary of feature attributes.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Getting feature attributes from Trainee with id: {trainee_id}")
        feature_attributes = self.execute(trainee_id, "get_feature_attributes", {})
        return internals.postprocess_feature_attributes(feature_attributes)

    def get_sessions(self, trainee_id: str) -> list[dict[str, str]]:
        """
        Get all sessions in a Trainee.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to get the list of sessions from.

        Returns
        -------
        list of dict of str to str
            A list of dicts with keys "id" and "name" for each session
            in the Trainee.

        Examples
        --------
        >>> print(cl.get_sessions(trainee.id))
        [{'id': '6c35e481-fb49-4178-a96f-fe4b5afe7af4', 'name': 'default'}]
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Getting sessions from Trainee with id: {trainee_id}")
        result = self.execute(trainee_id, "get_sessions", {"attributes": ["name", ]})
        if not result:
            return []
        return result

    def delete_session(self, trainee_id: str, target_session: str | Session):
        """
        Delete a session from a Trainee.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to delete the session from.
        target_session : str
            The session or session identifier to delete.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if isinstance(target_session, Session):
            target_session = target_session.id
        if self.configuration.verbose:
            print(f"Deleting session {target_session} from Trainee with id: {trainee_id}")
        self.execute(trainee_id, "delete_session", {"target_session": target_session})
        self._auto_persist_trainee(trainee_id)

    def get_session_indices(self, trainee_id: str, session: str | Session) -> list[int]:
        """
        Get list of all session indices for a specified session.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee get parameters from.
        session : str
            The session or session identifier to retrieve indices of.

        Returns
        -------
        list of int
            A list of the session indices for the session.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if isinstance(session, Session):
            session = session.id
        if self.configuration.verbose:
            print(f"Getting session {session} indices from Trainee with id: {trainee_id}")
        result = self.execute(trainee_id, "get_session_indices", {"session": session})
        if result is None:
            return []
        return result

    def get_session_training_indices(self, trainee_id: str, session: str | Session) -> list[int]:
        """
        Get list of all session training indices for a specified session.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee get parameters from.
        session : str or Session
            The session or session identifier to retrieve indices of.

        Returns
        -------
        list of int
            A list of the session training indices for the session.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if isinstance(session, Session):
            session = session.id
        if self.configuration.verbose:
            print(f"Getting session {session} training indices from Trainee with id: {trainee_id}")
        result = self.execute(trainee_id, "get_session_training_indices", {"session": session})
        if result is None:
            return []
        return result

    def get_marginal_stats(
        self,
        trainee_id: str,
        *,
        condition: Mapping | None = None,
        features: Collection[str] | None = None,
        num_cases: int | None = None,
        precision: Precision | None = None,
        weight_feature: str | None = None
    ) -> dict[str, dict[str, float]]:
        """
        Get marginal stats of features.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to retrieve marginal stats for.
        condition : Mapping or None, optional
            A condition map to select which cases to compute marginal stats
            for.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.
        features : Collection of str, optional
            The list of features names for which to compute marginal stats.
            If None, then marginal stats are computed for all trained features.
        num_cases : int, default None
            The maximum amount of cases to use to calculate marginal stats.
            If not specified, the limit will be k cases if precision is
            "similar". Only used if `condition` is not None.
        precision : str, default None
            The precision to use when selecting cases with the condition.
            Options are 'exact' or 'similar'. If not specified "exact" will be
            used. Only used if `condition` is not None.
        weight_feature : str, optional
            When specified, will attempt to return stats that were computed
            using this weight_feature.

        Returns
        -------
        dict of str to dict of str to float
            A map of feature names to map of stat type to stat values.
        """
        trainee_id = self._resolve_trainee(trainee_id).id

        if precision is not None and precision not in self.SUPPORTED_PRECISION_VALUES:
            warnings.warn(self.WARNING_MESSAGES["invalid_precision"].format("precision"))

        # Convert session instance to id
        if (
            isinstance(condition, MutableMapping) and
            isinstance(condition.get(".session"), Session)
        ):
            condition[".session"] = condition[".session"].id

        if self.configuration.verbose:
            print(f"Getting feature marginal stats for trainee with id: {trainee_id}")

        stats = self.execute(trainee_id, "get_marginal_stats", {
            "features": features,
            "condition": condition,
            "num_cases": num_cases,
            "precision": precision,
            "weight_feature": weight_feature,
        })
        if stats is None:
            return dict()
        return stats

    def get_value_masses(
        self,
        trainee_id: str,
        features: Collection[str],
        *,
        condition: Mapping | None = None,
        minimum_mass_threshold: float = 0.0,
        precision: Precision | None = "exact",
        weight_feature: str | None = None
    ) -> dict[str, dict[str, list[list[Any]] | float]]:
        """
        Get the unique values and their respective masses for each specified feature.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to retrieve value masses for.
        features : Collection[str]
            The feature names for which to compute unique value masses.
        condition : Mapping or None, optional
            A condition map to select which cases to compute value masses
            for.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.
        minimum_mass_threshold : float, default 0.0
            The minimum mass a feature value must possess to be returned in the
            collection of value masses. If the given value is greater than zero,
            the sum of the omitted feature value masses is returned under a
            "remaining" key for each feature.
        precision : str, default "exact"
            The precision to use when selecting cases with ``condition``.
            Options are 'exact' or 'similar'. Only used if `condition` is not
            None.
        weight_feature : str, optional
            When specified, will return masses based on weights stored
            in this weight_feature.

        Returns
        -------
        dict[str, dict[str, list[list[Any]] | float]]
            A map of each feature name to a dict containing "values" and "remaining"
            keys. "values" maps to a list of lists where each sublist contains
            the feature value and its mass. When ``minimum_mass_threshold`` is
            greater than one, "remaining" maps to a single value that is the sum
            of all omitted feature value masses.
        """
        trainee_id = self._resolve_trainee(trainee_id).id

        if precision is not None and precision not in self.SUPPORTED_PRECISION_VALUES:
            warnings.warn(self.WARNING_MESSAGES["invalid_precision"].format("precision"))

        # Convert session instance to id
        if (
            isinstance(condition, MutableMapping) and
            isinstance(condition.get(".session"), Session)
        ):
            condition[".session"] = condition[".session"].id

        if self.configuration.verbose:
            print(f"Getting value masses for trainee with id: {trainee_id}")

        value_masses = self.execute(trainee_id, "get_value_masses", {
            "condition": condition,
            "features": features,
            "minimum_mass_threshold": minimum_mass_threshold,
            "precision": precision,
            "weight_feature": weight_feature,
        })
        if value_masses is None:
            return dict()
        return value_masses.get("masses", {})

    @auto_progress("React")
    def react(  # noqa: C901
        self,
        trainee_id: str,
        *,
        action_features: Collection[str] | None = None,
        actions: TabularData2D | None = None,
        allow_nulls: bool = False,
        batch_size: int | None = None,
        case_indices: CaseIndices | None = None,
        constraints: Mapping | None = None,
        context_features: Collection[str] | None = None,
        contexts: TabularData2D | None = None,
        derived_action_features: Collection[str] | None = None,
        derived_context_features: Collection[str] | None = None,
        desired_conviction: float | None = None,
        details: Mapping | None = None,
        exclude_novel_nominals_from_uniqueness_check: bool = False,
        feature_bounds_map: Mapping | None = None,
        feature_post_process_code_map: Mapping | None = None,
        feature_pre_process_code_map: Mapping | None = None,
        filter_fanout_values: bool = False,
        generate_new_cases: GenerateNewCases = "no",
        goal_features_map: Mapping | None = None,
        initial_batch_size: int | None = None,
        input_is_substituted: bool = False,
        into_series_store: str | None = None,
        leave_case_out: bool = False,
        mutate_schema_features: Collection[str] | None = None,
        new_case_min_distance_ratio: float | None = None,
        new_case_threshold: NewCaseThreshold = "min",
        num_cases_to_generate: int = 1,
        ordered_by_specified_features: bool = False,
        post_process_features: Collection[str] | None = None,
        post_process_values: TabularData2D | None = None,
        preserve_feature_values: Collection[str] | None = None,
        progress_callback: Callable | None = None,
        return_context_values: bool = False,
        substitute_output: bool = True,
        suppress_warning: bool = False,
        task_id: str | None = None,
        use_aggregation_based_differential_privacy: bool = False,
        use_case_weights: bool | None = None,
        use_differential_privacy: bool = False,
        weight_feature: str | None = None,
    ) -> Reaction:
        r"""
        React to supplied values and cases contained within the Trainee.

        If desired_conviction is not specified, executes a discriminative
        react: provided a list of context values, the trainee reacts to the
        data and produces predictions for the specified actions. If
        desired_conviction is specified, executes a generative react,
        produces action_values for the specified action_features conditioned
        on the optionally provided contexts.

        Large requests are split into batches (see ``batch_size``). When the
        client runs batches concurrently, they do not report engine progress
        under ``task_id``; ``progress_callback`` reports overall progress.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to react to.

        action_features : iterable of str, optional
            Feature names to treat as action features during react.
            If `actions` is a DataFrame, overrides what columns will be used
            in `action_values` supplied to the Engine.
            ".cluster_id" may be listed as an action feature to predict the cluster
            of a case. If listed, "non_clustered_distance_contribution" and
            "non_clustered_similarity_contribution" will be automatically returned as
            a detail.

            >>> action_features = ['rain_chance', 'is_sunny']

        actions : list of list of object or DataFrame, optional
            One or more action values to use for action features. If specified,
            will only return the specified explanation details for the given
            actions (Discriminative reacts only). When the value is a DataFrame,
            the value will be used to populate both `action_values` and
            `action_features` parameters of the Engine. When the value is a
            list, `action_features` must also be specified.

            >>> actions = [[1, 2, 3], [4, 5, 6]]

        allow_nulls : bool, default False
            When true will allow return of null values if there
            are nulls in the local data for the action features, applicable
            only to discriminative reacts.

        batch_size: int, optional
            Define the number of cases to react to at once. If left unspecified,
            the batch size will be determined automatically.

        case_indices : Iterable of Sequence[str | int], defaults to None
            An Iterable of Sequences, of session id and index, where
            index is the original 0-based index of the case as it was trained
            into the session. If this case does not exist, discriminative react
            outputs null, generative react ignores it.
        constraints : Mapping, optional
            A mapping of conditions for features that will be used to constrain
            the queries used to find the most similar trained cases to the given
            contexts.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.
        context_features : iterable of str, optional
            Feature names to treat as context features during react.
            If `contexts` is a DataFrame, overrides what columns will be used
            in `context_values` supplied to the Engine.

            >>> context_features = ['temperature', 'humidity', 'dew_point',
            ...                     'barometric_pressure']
        contexts : list of list of object or DataFrame, optional
            The context values to react to. When the value is a DataFrame, the
            value will be used to populate both `context_values` and
            `context_features` parameters of the Engine. When the value is a
            list, `context_features` must also be specified.

            >>> contexts = [[1, 2, 3], [4, 5, 6]]

        derived_action_features : iterable of str, optional
            An iterable of feature names whose values should be computed
            after generation from the generated case prior to output, in the
            specified order. Must be a subset of action_features.

            .. note::

                Both of these derived feature lists rely on the features'
                "derived_feature_code" attribute to compute the values. If
                'derived_feature_code' attribute is undefined or references
                non-0 feature indices, the derived value will be null.

        derived_context_features : iterable of str, optional
            An iterable of feature names whose values should be computed
            from the provided context in the specified order. Must be different
            than context_features.
        desired_conviction : float
            If specified will execute a generative react. If not
            specified will executed a discriminative react. Conviction is the
            ratio of expected surprisal to generated surprisal for each
            feature generated, valid values are in the range of
            :math:`(0, \infty)`.
        details : dict, optional
            If details are specified, the response will contain the requested
            explanation data along with the reaction. Below are the valid keys
            and data types for the different audit details. Omitted keys,
            values set to None, or False values for Booleans will not be
            included in the audit data returned.

            - boundary_cases : bool, optional
                If True, outputs an automatically determined (when
                'num_boundary_cases' is not specified) relevant number of
                boundary cases. Uses both context and action features of the
                reacted case to determine the counterfactual boundary based on
                action features, which maximize the dissimilarity of action
                features while maximizing the similarity of context features.
                If action features aren't specified, uses familiarity conviction
                to determine the boundary instead.
            - boundary_cases_familiarity_convictions : bool, optional
                If True, outputs familiarity conviction of addition for each of
                the boundary cases.
            - boundary_value_context_features : list of str, optional
                If specified, boundary values will be computed for each
                specified feature and returned under "boundary_values".
                These values indicate values nearest to the given contexts
                that when used as contexts will alter the action values
                significantly. If 'boundary_value_action_outcome' is also
                specified, then the boundary values will indicate the values
                nearest to the given contexts that alter the action values to
                satisfy the conditions defined.
            - boundary_value_action_outcome : dict, optional
                A mapping of action feature names to conditions that will be
                used to determine the boundary where boundary values will be
                searched for. Only used when 'boundary_value_context_features'
                is also used.

                .. NOTE::
                    The dictionary keys are feature names and values are one of:

                        - None
                        - A value, must match exactly.
                        - An array of two numeric values, specifying an inclusive
                          range. Only applicable to continuous and numeric ordinal
                          features.
                        - An array of string values, must match any of these values
                          exactly. Only applicable to nominal and string ordinal
                          features.
            - case_full_accuracy_contributions : bool, optional
                If True, outputs each influential case's accuracy contributions
                of predicting the action feature in the local data area, as if
                each individual case were included versus not included. Uses
                only the context features of the reacted case to determine that
                area. Uses full calculations, which uses leave-one-out for
                cases for  computations.
            - case_full_prediction_contributions : bool, optional
                If true outputs each influential case's differences between the
                predicted action feature value and the predicted action feature
                value if each individual case were not included. Uses only the
                context features of the reacted case to determine that area.
                Uses full calculations, which uses leave-one-out for cases for
                computations.
            - case_robust_accuracy_contributions : bool, optional
                If True, outputs each influential case's accuracy contributions
                of predicting the action feature in the local data
                area, as if each individual case were included versus not
                included. Uses only the context features of the reacted case to
                determine that area. Uses robust calculations, which uses
                uniform sampling from the power set of all combinations of cases.
            - case_robust_prediction_contributions : bool, optional
                If true outputs each influential case's differences between the
                predicted action feature value and the predicted action feature
                value if each individual case were not included. Uses only the
                context features of the reacted case to determine that area.
                Uses robust calculations, which uses uniform sampling from
                the power set of all combinations of cases.
            - categorical_action_probabilities : bool, optional
                If True, outputs probabilities for each class for the action.
                Applicable only to categorical action features.
            - contributions_context_features : list of str, optional
                A list of feature names that specifies which features are to be used as contexts when computing
                contribution related details (distance_contribution, similarity_conviction, and residual_contribution).
                When unspecified, both action and context features are used.
            - derivation_parameters : bool, optional
                If True, outputs a dictionary of the parameters used in the
                react call. These include k, p, distance_transform,
                feature_weights, feature_deviations, nominal_class_counts,
                and use_irw.

                - k: the number of cases used for the local data.
                - p: the parameter for the Lebesgue space.
                - distance_transform: the distance transform used as an
                  exponent to convert distances to raw influence weights.
                - feature_weights: the weight for each feature used in the
                  distance metric.
                - feature_deviations: the deviation for each feature used in
                  the distance metric.
                - nominal_class_counts: the number of unique values for each
                  nominal feature. This is used in the distance metric.
                - use_irw: a flag indicating if feature weights were
                  derived using inverse residual weighting.
            - distance_contribution : bool, optional
                If True, outputs the distance contribution (expected total
                surprisal contribution) for the reacted case. Uses both context
                and action feature values.
            - residual_contribution : bool, optional
                If True, outputs the residual contribution (average feature
                residual surprisal) for the reacted case. Uses both context
                and action feature values.
            - distance_ratio : bool, optional
                If True, outputs the ratio of distance (relative surprisal)
                between this reacted case and its nearest case to the minimum
                distance (relative surprisal) in between the closest two cases
                in the local area. All distances are computed using only the
                specified context features.
            - features : list of str, optional
                A list of feature names that specifies for what features will
                per-feature details be computed (residuals, contributions,
                mda, etc.). This should generally preserve compute, but will
                not when computing details robustly. Details will be computed
                for all context and action features if this value is not
                specified.
            - feature_density_convictions : bool, optional
                If True, outputs the feature density convictions for the local data around the prediction.
                Computed as the average weighted mean absolute deviation of local values / weighted mean absolute deviation of local values.
                Will also return 'feature_average_local_mad' and 'feature_local_mad' as explanation details under each of
                their respective keys.
            - feature_deviations : bool, optional
                If True, outputs computed feature deviations for all (context
                and action) features locally around the prediction.
                Uses only the context features of the reacted case to determine
                that area.
            - feature_full_accuracy_contributions : bool, optional
                If True, outputs each context feature's accuracy contributions
                of predicting the action feature given the context. Uses only
                the context features of the reacted case to determine that
                area. Averages out the result of predictions for all cases in
                this local data area. Uses full calculations, which uses
                leave-one-out for cases for computations.
            - feature_full_accuracy_contributions_ex_post : bool, optional
                If True, outputs each context feature's accuracy contributions
                of predicting the action feature as an explanation detail given
                that the specified prediction was already made as specified by
                the action value. Uses both context and action features of the
                reacted case to determine that area. Averages out the result of
                predictions for all cases in this local data area. Uses full
                calculations, which uses leave-one-out for cases for computations.
            - feature_full_prediction_contributions : bool, optional
                If True outputs each context feature's absolute and directional
                differences between the predicted action feature value and the
                predicted action feature value if each context were not in the
                dataset for all context features. Averages out the result of
                predictions for all cases in this local data area. Uses full
                calculations, which uses leave-one-out for cases for
                computations. Directional feature contributions are returned
                under the key 'feature_full_directional_prediction_contributions'.
            - feature_full_prediction_contributions_for_case: bool, optional
                If True outputs each context feature's absolute and directional
                differences between the predicted action feature value and the
                predicted action feature value if each context feature were not
                in the dataset for all context features. Predicts action feature
                value using only the values from this specific case. Uses
                full calculations, which uses leave-one-out for cases for
                computations. Directional case feature
                contributions are returned under the
                'feature_full_directional_prediction_contributions_for_case' key.
            - feature_full_residuals : bool, optional
                If True, outputs feature residuals (MAE) for all (context and action)
                features locally around the prediction. Uses only the context
                features of the reacted case to determine that area. Uses
                full calculations, which uses leave-one-out for cases for computations.
            - feature_full_residual_convictions_for_case : bool, optional
                If True, outputs this case's feature residual convictions for
                the region around the prediction. Uses only the context
                features of the reacted case to determine that region.
                Computed as: region feature residual divided by case feature
                residual. Uses full calculations, which uses leave-one-out
                for cases for computations. Also outputs the predicted values
                for each feature under the key, "predicted_values_for_case".
            - feature_full_residuals_for_case : bool, optional
                If True, outputs feature residuals (MAE) for all (context and action)
                features for just the specified case. Uses leave-one-out for
                each feature, while using the others to predict the left out
                feature with their corresponding values from this case. Uses
                full calculations, which uses leave-one-out for cases for
                computations. Also outputs the predicted values for each feature
                under the key, "predicted_values_for_case".
            - feature_robust_accuracy_contributions : bool, optional
                If True, outputs each context feature's accuracy contributions
                of predicting the action feature given the context. Uses only
                the context features of the reacted case to determine that
                area. Averages out the result of predictions for all cases in
                this local data area. Uses robust calculations, which uses
                uniform sampling from the power set of features as the contexts
                for predictions.
            - feature_robust_accuracy_contributions_ex_post : bool, optional
                If True, outputs each context feature's accuracy contributions
                of predicting the action feature as an explanation detail given
                that the specified prediction was already made as specified by
                the action value. Uses both context and action features of the
                reacted case to determine that area. Averages out the result of
                predictions for all cases in this local data area. Uses robust
                calculations, which uses uniform sampling from the power set of
                features as the contexts for predictions.
            - feature_robust_prediction_contributions : bool, optional
                If True outputs each context feature's absolute and directional
                differences between the predicted action feature value and the
                predicted action feature value if each context were not in the
                dataset for all context features. Averages out the result of
                predictions for all cases in this local data area. Uses robust
                calculations, which uses uniform sampling from the power set
                of features as the contexts for predictions. Directional
                feature contributions are returned under the key
                'feature_robust_directional_prediction_contributions'.
            - feature_robust_prediction_contributions_for_case: bool, optional
                If True outputs each context feature's absolute and directional
                differences between the predicted action feature value and the
                predicted action feature value if each context feature were not
                in the dataset for all context features. Predicts action feature
                value using only the values from this specific case. Uses
                robust calculations, which uses uniform sampling from the power
                set of features as the contexts for predictions. Directional
                case prediction contributions are returned under the
                'feature_robust_directional_feature_contributions_for_case' key.
            - feature_robust_residuals : bool, optional
                If True, outputs feature residuals for all (context and action)
                features locally around the prediction. Uses only the context
                features of the reacted case to determine that area. Uses robust
                calculations, which uses uniform sampling
                from the power set of features as the contexts for predictions.
            - feature_robust_residuals_for_case : bool, optional
                If True, outputs feature residuals for all (context and action)
                features for just the specified case. Uses leave-one-out for
                each feature, while using the others to predict the left out
                feature with their corresponding values from this case. Uses
                robust calculations, which uses uniform sampling from the power
                set of features as the contexts for predictions.
            - generate_attempts : bool, optional
                If True outputs the number of attempts taken to generate each
                case. Only applicable when 'generate_new_cases' is "always" or
                "attempt".
            - hypothetical_values : dict, optional
                A dictionary of feature name to feature value. If specified,
                shows how a prediction could change in a what-if scenario where
                the influential cases' context feature values are replaced with
                the specified values.  Iterates over all influential cases,
                predicting the action features each one using the updated
                hypothetical values. Outputs the predicted arithmetic over the
                influential cases for each action feature.
            - influential_cases : bool, optional
                If True, outputs the most influential cases and their influence
                weights based on the surprisal of each case relative to the
                context being predicted among the cases. Uses only the context
                features of the reacted case.
            - influential_cases_familiarity_convictions :  bool, optional
                If True, outputs familiarity conviction of addition for each of
                the influential cases.
            - influential_cases_raw_weights : bool, optional
                If True, outputs the surprisal for each of the influential
                cases.
            - most_similar_cases : bool, optional
                If True, outputs an automatically determined (when
                'num_most_similar_cases' is not specified) relevant number of
                similar cases, which will first include the influential cases.
                Uses only the context features of the reacted case.
            - most_similar_cases_features : list of str, optional
                A list of feature names to output values for when outputting
                most similar, influential, or boundary cases. If an empty list,
                only the distance and session information of each case is
                output. If unspecified, outputs all context and action
                features.
            - num_boundary_cases : int, optional
                Outputs this manually specified number of boundary cases.
            - num_most_similar_cases : int, optional
                Outputs this manually specified number of most similar cases,
                which will first include the influential cases.
            - num_most_similar_case_indices : int, optional
                Outputs this specified number of most similar case indices when
                'distance_ratio' is also set to True.
            - num_robust_influence_samples_per_case : int, optional
                Specifies the number of robust samples to use for each case.
                Applicable only for computing robust feature contributions or
                robust case feature contributions. Defaults to 2000. Higher
                values will take longer but provide more stable results.
            - observational_errors : bool, optional
                If True, outputs observational errors for continuous features as
                defined in feature attributes.
            - outlying_feature_values : bool, optional
                If True, outputs the reacted case's context feature values that
                are outside the min or max of the corresponding feature values
                of all the cases in the local data area. Uses only the context
                features of the reacted case to determine that area.
            - prediction_stats : bool, optional
                When true outputs feature prediction stats for all (context
                and action) features locally around the prediction. The stats
                returned  are ("r2", "rmse", "adjusted_smape", "smape", "spearman_coeff", "precision",
                "recall", "accuracy", "mcc", "confusion_matrix", "missing_value_accuracy").
                Uses only the context features of the reacted case to determine that area.
                Uses full calculations, which uses leave-one-out context features for
                computations.
            - relevant_values : bool or list of strings, optional
                When true outputs a map of each context feature name to a list of relevant values for that
                feature given the context. If a list of feature names, will only output relevant values for
                each feature specified.
                If action features are specified, then relevant values returned are centered around computed boundary
                values. The computation of boundary values increases the required runtime for relevant values.
            - selected_prediction_stats : list, optional.
                List of stats to output. When unspecified, returns all except the confusion matrix. Allowed values:

                - all : Returns all the the available prediction stats, including the confusion matrix.
                - accuracy : The number of correct predictions divided by the
                  total number of predictions.
                - confusion_matrix : A sparse map of actual feature value to a map of
                  predicted feature value to counts.
                - mae : Mean absolute error. For continuous features, this is
                  calculated as the mean of absolute values of the difference
                  between the actual and predicted values. For nominal features,
                  this is 1 - the average categorical action probability of each case's
                  correct classes. Categorical action probabilities are the probabilities
                  for each class for the action feature.
                - precision : Precision (positive predictive) value for nominal
                  features only.
                - r2 : The r-squared coefficient of determination, for
                  continuous features only.
                - recall : Recall (sensitivity) value for nominal features only.
                - rmse : Root mean squared error, for continuous features only.
                - spearman_coeff : Spearman's rank correlation coefficient,
                  for continuous features only.
                - mcc : Matthews correlation coefficient, for nominal features only.
                - smape : Symmetric mean absolute percentage error, for continuous features only.
                - adjusted_smape : Adjusted symmetric mean absolute percentage error, for continuous features only.
                    Adjusted SMAPE adds the minimum gap / 2 to each forecasted and
                    actual value. The minimum gap for each feature is the smallest difference between two values
                    in the data. This helps alleviate limitations with smape when the values are 0 or near 0.
            - similarity_conviction : bool, optional
                If True, outputs similarity conviction for the reacted case.
                Uses both context and action feature values as the case values
                for all computations. This is defined as expected (local)
                distance contribution divided by reacted case distance
                contribution.

            >>> details = {'num_most_similar_cases': 5,
            ...            'feature_full_residuals': True}

        desired_conviction : float
            If specified will execute a generative react. If not
            specified will executed a discriminative react. Conviction is the
            ratio of expected surprisal to generated surprisal for each
            feature generated, valid values are in the range of
            :math:`(0, \infty)`.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            `weight_feature` weight. If unspecified, case weights
            will be used if the Trainee has them.
        case_indices : Iterable of Sequence[str | int], defaults to None
            An Iterable of Sequences, of session id and index, where
            index is the original 0-based index of the case as it was trained
            into the session. If this case does not exist, discriminative react
            outputs null, generative react ignores it.
        preserve_feature_values : iterable of str
            List of features that will preserve their values from
            the case specified by case_indices, appending and overwriting the
            specified contexts as necessary.  For generative reacts, if
            case_indices isn't specified will preserve feature values of a
            random case.
        leave_case_out : bool, default False
            If set to True and specified along with case_indices,
            each individual react will respectively ignore the corresponding
            case specified by case_indices by leaving it out. If set to True
            without specified case_indices, then the first trained case
            with matching context values will be ignored.
        mutate_schema_features : iterable of str, optional
            List of semi-structured features whose values will be mutated,
            possibly changing their schema in generative reacts. Ignored in
            discriminative reacts.
        initial_batch_size: int, optional
            Define the number of cases to react to in the first batch. If
            unspecified, the value of the ``react_initial_batch_size`` property
            is used. The number of cases in following batches will be
            automatically adjusted. This value is ignored if ``batch_size`` is
            specified.
        into_series_store : str, optional
            The name of a series store. If specified, will store an internal
            record of all react contexts for this session and series to be used
            later with train series.
        use_differential_privacy : bool, default False
            If True will use differentially private approach to adding noise
            during generative reacts.
        feature_bounds_map : dict of dict
            A mapping of feature names to the bounds for the
            feature values to be generated in. For continuous features this
            should be a numeric value, for datetimes this should be a datetime
            string. Min bounds should be equal to or smaller than max bounds,
            except when setting the bounds around the cycle length of a cyclic
            feature.(e.g., to allow 0 +/- 60 degrees, set min=300 and max=60).

            .. code-block::
                :caption: Example feature bounds map:

                {
                    "feature_a": {"min": 0},
                    "feature_b" : {"min": 1, "max": 5},
                    "feature_c": {"max": 1}
                }

        feature_post_process_code_map : dict of str, optional
            A mapping of feature name to custom code strings that will be
            evaluated to update the value of the feature they are mapped from.
            The custom code is evaluated just after a feature value is predicted
            or synthesized to update the value of the feature, meaning that the
            resulting value will be used as part of the context for following
            action features. The custom code will have access to all context
            feature values and previously generated action feature values.
        feature_pre_process_code_map : dict of str, optional
            A mapping of feature name to custom code strings that will be
            evaluated to update the value of the context feature they are mapped from.
            The custom code will have access to all pre-processed encoded context
            feature values and the resulting value of the code should also be
            in the feature's encoded format.
        filter_fanout_values : bool, default False
            When true, predictions of features with fanned out values will be
            made while holding out other cases that have the same values
            duplicated.
        generate_new_cases : {"always", "attempt", "no"}, default "no"
            (Optional) Whether to generate new cases.

            This parameter takes in a string equal to one of the following:

            a. "attempt"

                `Synthesizer` attempts to generate new cases and
                if its not possible to generate a new case, it might
                generate cases in "no" mode (see point c.)
            b. "always"

                `Synthesizer` always generates new cases and
                if its not possible to generate a new case, it returns
                `None`.
            c. "no"

                `Synthesizer` generates data based on the
                `desired_conviction` specified and the generated data is
                not guaranteed to be a new case (that is, a case not found
                in original dataset.)

        goal_features_map : dict of dict
            A mapping of feature name to the goals for the feature, which will
            cause the react to achieve the goals as appropriate for the context.
            This is useful for conditioning responses when it is challenging or
            impossible to know appropriate values ahead of time, such as
            maximizing the reward or minimizing cost for reinforcement learning,
            or conditioning a based on attempting to achieve some value. Goal
            features will reevaluate the inference for the given context
            optimizing for the specified goals. Valid keys in the map are:

                - "goal": "min" or "max", will make a prediction while minimizing or
                  maximizing the value for the feature.
                - "value" : some value, will make a prediction while approaching the
                  specified value.

            .. NOTE::
                Nominal features only support "value", "goal" is ignored.
                For non-nominals, if both are provided, only "goal" is considered.

            Example::

                {
                    "feature_a" : { "goal": "max" },
                    "feature_b" : { "value": 99 }
                }

        initial_batch_size: int, optional
            Define the number of cases to react to in the first batch. If
            unspecified, the value of the ``react_initial_batch_size`` property
            is used. The number of cases in following batches will be
            automatically adjusted. This value is ignored if ``batch_size`` is
            specified.
        input_is_substituted : bool, default False
            if True assumes provided categorical (nominal or
            ordinal) feature values have already been substituted.
        into_series_store : str, optional
            The name of a series store. If specified, will store an internal
            record of all react contexts for this session and series to be used
            later with train series.
        leave_case_out : bool, default False
            If set to True and specified along with case_indices,
            each individual react will respectively ignore the corresponding
            case specified by case_indices by leaving it out.
        mutate_schema_features : iterable of str, optional
            List of semi-structured features whose values will be mutated,
            possibly changing their schema in generative reacts. Ignored in
            discriminative reacts.
        new_case_min_distance_ratio : float, optional
            Parameter that adjusts the required distance ratio for a newly
            generated case to be considered private. When unspecified, defaults
            to 1.0 and generated cases with a ratio of 1.0 or greater are
            considered private. Larger values will increase strictness of
            privacy check. Smaller values will loosen the privacy check. Must
            be a positive number, since 0 would function same as
            `generate_new_cases='no'`.
        new_case_threshold : str, optional
            Distance to determine the privacy cutoff. If None,
            will default to "min".

            Possible values:

                - min: minimum distance in the original local space.
                - max: maximum distance in the original local space.
                - most_similar: distance between the nearest neighbor to the
                  nearest neighbor in the original space.
        num_cases_to_generate : int, default 1
            The number of cases to generate.
        ordered_by_specified_features : bool, default False
            If True order of generated feature values will match
            the order of specified features.
        post_process_features : iterable of str, optional
            List of feature names that will be made available during the
            execution of post_process feature attributes.
        post_process_values : list of list of object or DataFrame, optional
            A 2d list of values corresponding to post_process_features that
            will be made available during the execution of post_process feature
            attributes.
        preserve_feature_values : iterable of str
            List of features that will preserve their values from
            the case specified by case_indices, appending and overwriting the
            specified contexts as necessary.  For generative reacts, if
            case_indices isn't specified will preserve feature values of a
            random case.
        progress_callback : callable, optional
            A callback method that will be called before each
            batched call to react and at the end of reacting. The method is
            given a ProgressTimer containing metrics on the progress and timing
            of the react operation, and the batch result.
        return_context_values : bool, default False
            When True, context values and features are included in the details
            dict of the response under "context_values" and "context_features"
            keys.
        substitute_output : bool, default True
            If False, will not substitute categorical feature
            values. Only applicable if a substitution value map has been set.
        suppress_warning : bool, defaults to False
            If True, warnings will not be displayed.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        use_aggregation_based_differential_privacy : bool, default False
            If True this changes generative output to use aggregation instead
            of selection (the default approach) before adding noise.
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            `weight_feature` weight. If unspecified, case weights
            will be used if the Trainee has them.
        use_differential_privacy : bool, default False
            If True will use differentially private approach to adding noise
            during generative reacts.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.

        Returns
        -------
        Reaction:
            A MutableMapping (dict-like) with these keys -> values:
                action -> pandas.DataFrame
                    A data frame of action values.

                details -> dict or list
                    An aggregated list of any requested details.

        Raises
        ------
        ValueError
            If `derived_action_features` is not a subset of `action_features`.

            If `new_case_threshold` is not one of {"max", "min", "most_similar"}.

            If the number of context values does not match the number of context features.
        HowsoError
            If `num_cases_to_generate` is not an integer greater than 0.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        feature_attributes = self.resolve_feature_attributes(trainee_id)

        action_features, actions, context_features, contexts = (
            self._preprocess_react_parameters(
                action_features=action_features,
                action_values=actions,
                case_indices=case_indices,
                context_features=context_features,
                context_values=contexts,
                desired_conviction=desired_conviction,
                preserve_feature_values=preserve_feature_values,
                trainee_id=trainee_id
            )
        )

        if post_process_values is not None and post_process_features is None:
            post_process_features = internals.get_features_from_data(
                post_process_values,
                data_parameter="post_process_values",
                features_parameter="post_process_features")
        post_process_values = serialize_cases(post_process_values, post_process_features, feature_attributes,
                                              tokenizer=self._tokenizer)

        if post_process_values is not None and contexts is not None:  # noqa: SIM102
            if (len(contexts) > 1 and len(post_process_values) > 1 and
                    len(contexts) != len(post_process_values)):
                raise ValueError(
                    "If more than one value is provided for 'contexts' "
                    "and 'post_process_values', then they must be of the same "
                    "length."
                )

        if action_features is not None and derived_action_features is not None:  # noqa: SIM102
            if not set(derived_action_features).issubset(set(action_features)):
                raise ValueError(
                    "Specified `derived_action_features` must be a subset of "
                    "`action_features`.")

        if new_case_threshold not in [None, "min", "max", "most_similar"]:
            raise ValueError(
                f"The value '{new_case_threshold}' specified for the parameter "
                "`new_case_threshold` is not valid. It accepts one of the"
                " following values - ['min', 'max', 'most_similar',]"
            )

        if details is not None and "local_case_feature_residual_conviction_robust" in details:
            details = dict(details)
            details["case_feature_residual_conviction_robust"] = details.pop(
                "local_case_feature_residual_conviction_robust")
            warnings.warn(
                'The detail "local_case_feature_residual_conviction_robust" is deprecated and will be '
                'removed in a future release. Please use "case_feature_residual_conviction_robust" instead',
                DeprecationWarning, stacklevel=2)

        if details is not None and "local_case_feature_residual_conviction_full" in details:
            details = dict(details)
            details["case_feature_residual_conviction_full"] = details.pop(
                "local_case_feature_residual_conviction_full")
            warnings.warn(
                'The detail "local_case_feature_residual_conviction_full" is deprecated and will be '
                'removed in a future release. Please use "case_feature_residual_conviction_full" instead',
                DeprecationWarning, stacklevel=2)

        if desired_conviction is None:
            if contexts is not None:
                for context in contexts:
                    if isinstance(context, Collection) and len(context) != len(context_features or []):
                        raise ValueError(
                            "The number of provided context values in "
                            "`contexts` does not match the number of features "
                            "in `context_features`."
                        )
                total_size = len(contexts)
            elif case_indices is not None:
                total_size = len(case_indices)
            else:
                total_size = 1

            # discriminative react parameters
            react_params = {
                "action_features": action_features,
                "action_values": actions,
                "allow_nulls": allow_nulls,
                "case_indices": case_indices,
                "constraints": constraints,
                "context_features": context_features,
                "context_values": contexts,
                "derived_action_features": derived_action_features,
                "derived_context_features": derived_context_features,
                "details": details,
                "feature_post_process_code_map": feature_post_process_code_map,
                "feature_pre_process_code_map": feature_pre_process_code_map,
                "filter_fanout_values": filter_fanout_values,
                "goal_features_map": goal_features_map,
                "input_is_substituted": input_is_substituted,
                "leave_case_out": leave_case_out,
                "new_case_min_distance_ratio": new_case_min_distance_ratio,
                "new_case_threshold": new_case_threshold,
                "post_process_features": post_process_features,
                "post_process_values": post_process_values,
                "preserve_feature_values": preserve_feature_values,
                "return_context_values": return_context_values,
                "substitute_output": substitute_output,
                "task_id": task_id,
                "use_case_weights": use_case_weights,
                "weight_feature": weight_feature,
            }
        else:
            if (
                not isinstance(num_cases_to_generate, int) or
                num_cases_to_generate <= 0
            ):
                raise HowsoError("`num_cases_to_generate` must be an integer greater than 0.")
            total_size = num_cases_to_generate

            context_features, contexts = \
                self._preprocess_generate_parameters(
                    trainee_id,
                    desired_conviction=desired_conviction,
                    num_cases_to_generate=num_cases_to_generate,
                    action_features=action_features,
                    context_features=context_features,
                    context_values=contexts,
                    case_indices=case_indices
                )

            # generative react parameters
            react_params = {
                "action_features": action_features,
                "case_indices": case_indices,
                "constraints": constraints,
                "context_features": context_features,
                "context_values": contexts,
                "derived_action_features": derived_action_features,
                "derived_context_features": derived_context_features,
                "desired_conviction": desired_conviction,
                "details": details,
                "exclude_novel_nominals_from_uniqueness_check": exclude_novel_nominals_from_uniqueness_check,
                "feature_bounds_map": feature_bounds_map,
                "feature_post_process_code_map": feature_post_process_code_map,
                "feature_pre_process_code_map": feature_pre_process_code_map,
                "filter_fanout_values": filter_fanout_values,
                "generate_new_cases": generate_new_cases,
                "goal_features_map": goal_features_map,
                "input_is_substituted": input_is_substituted,
                "into_series_store": into_series_store,
                "leave_case_out": leave_case_out,
                "mutate_schema_features": mutate_schema_features,
                "new_case_min_distance_ratio": new_case_min_distance_ratio,
                "new_case_threshold": new_case_threshold,
                "num_cases_to_generate": num_cases_to_generate,
                "ordered_by_specified_features": ordered_by_specified_features,
                "post_process_features": post_process_features,
                "post_process_values": post_process_values,
                "preserve_feature_values": preserve_feature_values,
                "return_context_values": return_context_values,
                "substitute_output": substitute_output,
                "task_id": task_id,
                "use_aggregation_based_differential_privacy": use_aggregation_based_differential_privacy,
                "use_case_weights": use_case_weights,
                "use_differential_privacy": use_differential_privacy,
                "weight_feature": weight_feature,
            }

        if batch_size or self._should_react_batch(react_params, total_size):
            # Run in batch
            if self.configuration.verbose:
                print(f"Batch reacting to context on Trainee with id: {trainee_id}")
            response = internals.ReactInBatches.run(
                trainee_id=trainee_id,
                params=react_params,
                total_size=total_size,
                batch_size=batch_size,
                initial_batch_size=initial_batch_size,
                get_thread_count=self._get_trainee_thread_count,
                get_concurrency=self.get_trainee_concurrency,
                params_for_batch=internals.ParamsForBatch({"action_values", "context_values", "case_indices",
                                                           "post_process_values"},
                                                          num_to_generate_param="num_cases_to_generate"),
                react_function=self._react,
                progress_callback=progress_callback
            )
        else:
            # Run as a single react request
            if self.configuration.verbose:
                print(f"Reacting to context on Trainee with id: {trainee_id}")
            with ProgressTimer(total_size) as progress:
                if isinstance(progress_callback, Callable):
                    progress_callback(progress, None)
                response, _, _ = self._react(trainee_id, react_params)
                progress.update(total_size)

            if isinstance(progress_callback, Callable):
                progress_callback(progress, response)

        action_values = response.pop("action_values", [])

        if desired_conviction is not None:
            # If the number of cases generated is less then requested, raise
            # warning (only for generative reacts)
            internals.insufficient_generation_check(
                num_cases_to_generate, len(action_values),
                suppress_warning=suppress_warning
            )

        return Reaction(action_values, response, feature_attributes, tokenizer=self._tokenizer)

    def _react(self, trainee_id: str, params: dict) -> tuple[dict, int, int]:
        """
        Make a single react request.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to react to.
        params : dict
            The engine react parameters.

        Returns
        -------
        dict
            The react response.
        int
            The request payload size.
        int
            The response payload size.
        """
        ret, in_size, out_size = self.execute_sized(trainee_id, "react", params)

        ret = util.replace_doublemax_with_infinity(ret)

        # Action values and features should always be defined
        if not ret.get("action_values"):
            ret["action_values"] = []
        if not ret.get("action_features"):
            ret["action_features"] = []

        return ret, in_size, out_size

    def _preprocess_react_parameters(
        self,
        trainee_id: str,
        *,
        action_features: Collection[str] | None,
        action_values: TabularData2D | None,
        case_indices: CaseIndices | None,
        context_features: Collection[str] | None,
        context_values: TabularData2D | None,
        continue_series: bool = False,
        desired_conviction: float | None,
        preserve_feature_values: Collection[str] | None,
    ) -> tuple[Collection[str] | None, list[Any] | None, Collection[str] | None, list[Any] | None]:
        """
        Preprocess parameters for `react_` methods.

        Helper method to pre-process the parameters. Updates the passed-in
        parameters as necessary.

        Parameters
        ----------
        trainee_id : str
            See :meth:`AbstractHowsoClient.react()`.
        action_features : Collection of str, optional
            See :meth:`AbstractHowsoClient.react()`.
        action_values : Collection of object, optional
            See :meth:`AbstractHowsoClient.react()`.
        case_indices : Sequence of tuple of {str, int}, optional
            See :meth:`AbstractHowsoClient.react()`.
        context_features : Collection of str, optional
            See :meth:`AbstractHowsoClient.react()`.
        context_values : Collection of object, optional
            See :meth:`AbstractHowsoClient.react()`.
        continue_series : bool
            See :meth:`AbstractHowsoClient.react_series()`.
        desired_conviction : float, optional
            See :meth:`AbstractHowsoClient.react()`.
        preserve_feature_values : Collection of str, optional
            See :meth:`AbstractHowsoClient.react()`.

        Returns
        -------
        tuple
           Updated action_features, actions, context_features, contexts
        """
        feature_attributes = self.resolve_feature_attributes(trainee_id)

        # Validate case_indices if provided
        if case_indices is not None:
            util.validate_case_indices(case_indices)

        # validate discriminative-react only parameters
        if desired_conviction is None:
            util.validate_list_shape(action_features, 1, "action_features", "str")
            util.validate_list_shape(context_features, 1, "context_features", "str")

            if context_values is None:
                # case_indices/preserve_feature_values are not necessary
                # when using continue_series, as initial_feature/values may be used
                if not continue_series and action_values is None and (
                    case_indices is None or preserve_feature_values is None
                ):
                    raise ValueError(
                        "If `contexts` are not specified, both `case_indices` "
                        "and `preserve_feature_values` must be specified."
                    )

        # Preprocess context values
        if context_values is not None and context_features is None:
            context_features = internals.get_features_from_data(
                context_values,
                data_parameter="contexts",
                features_parameter="context_features")
        serialized_contexts = serialize_cases(context_values, context_features, feature_attributes,
                                              tokenizer=self._tokenizer)

        # Preprocess action values
        if action_values is not None and action_features is None:
            util.validate_list_shape(action_values, 2, "actions", "object")
            action_features = internals.get_features_from_data(
                action_values,
                data_parameter="actions",
                features_parameter="action_features")
        serialized_actions = serialize_cases(action_values, action_features, feature_attributes,
                                             tokenizer=self._tokenizer)

        return action_features, serialized_actions, context_features, serialized_contexts

    def _preprocess_generate_parameters(  # noqa: C901
        self,
        trainee_id: str,
        desired_conviction: float,
        num_cases_to_generate: int,
        *,
        action_features: Collection[str] | None = None,
        case_indices: CaseIndices | None = None,
        context_features: Collection[str] | None = None,
        context_values: TabularData2D | None = None,
    ) -> tuple[Collection[str] | None, TabularData2D | None]:
        """
        Help pre-process generative react parameters.

        Updates the passed-in parameters as necessary.

        Parameters
        ----------
        trainee_id : str
            See :meth:`AbstractHowsoClient.react`.
        desired_conviction : float, optional
            See :meth:`AbstractHowsoClient.react`.
        num_cases_to_generate : int, optional
            See :meth:`AbstractHowsoClient.react`.
        action_features : Collection of str, optional
            See :meth:`AbstractHowsoClient.react`.
        case_indices : Sequence of tuple of {str, int}, optional
            See :meth:`AbstractHowsoClient.react`.
        context_features : Collection of str, optional
            See :meth:`AbstractHowsoClient.react`.
        context_values : list of object, optional
            See :meth:`AbstractHowsoClient.react`.

        Returns
        -------
        tuple
            The prepared context_features and context_values.
        """
        if case_indices is not None:
            if len(case_indices) != 1 and \
                    len(case_indices) != num_cases_to_generate:
                raise HowsoError(
                    "The number of `case_indices` provided does not match "
                    "the number of cases to generate."
                )

        # Validate case_indices if provided
        if case_indices is not None:
            util.validate_case_indices(case_indices)

        util.validate_list_shape(action_features, 1, "action_features", "str")

        if context_values is not None:
            if len(context_values) != 1 and len(context_values) != num_cases_to_generate:
                raise HowsoError(
                    f"The number of case `contexts` provided ({len(context_values)}) does not "
                    f"match the number of cases to generate ({num_cases_to_generate}). You can "
                    "adjust the number of cases to generate with `num_cases_to_generate`."
                )

        if context_features and context_values is None:
            raise HowsoError(
                "For generative reacts, when `context_features` are provided, "
                "`contexts` values must also be provided."
            )

        if context_features is not None or context_values is not None:
            if (
                context_features is None
                or context_values is None
                or not isinstance(context_values[0], Sized)
                or len(context_features) != len(context_values[0])
            ):
                raise HowsoError(
                    "The number of provided context values in `contexts` "
                    "does not match the number of features in "
                    "`context_features`."
                )

        if desired_conviction <= 0:
            raise HowsoError("Desired conviction must be greater than 0.")

        if self.configuration.verbose:
            print(f"Generating case from trainee with id: {trainee_id}")

        for i in range(num_cases_to_generate):
            target_context_values = None
            if context_values is not None:
                if len(context_values) == 1:
                    target_context_values = context_values[0]
                elif len(context_values) == num_cases_to_generate:
                    target_context_values = context_values[i]

            if context_features and (
                target_context_values is None or
                not isinstance(target_context_values, Sized) or
                len(target_context_values) != len(context_features)
            ):
                raise HowsoError(
                    f"The number of provided context values in `contexts[{i}]` "
                    "does not match the number of features in `context_features`."
                )

        return context_features, context_values

    @auto_progress("React Series")
    def react_series(  # noqa: C901
        self,
        trainee_id: str,
        *,
        action_features: Collection[str] | None = None,
        batch_size: int | None = None,
        constraints: Mapping | None = None,
        continue_series: bool = False,
        derived_action_features: Collection[str] | None = None,
        derived_context_features: Collection[str] | None = None,
        desired_conviction: float | None = None,
        details: Mapping | None = None,
        exclude_novel_nominals_from_uniqueness_check: bool = False,
        feature_bounds_map: Mapping[str, Mapping[str, Any]] | None = None,
        feature_post_process_code_map: Mapping | None = None,
        filter_fanout_values: bool = False,
        final_time_steps: list[Any] | None = None,
        generate_new_cases: GenerateNewCases = "no",
        goal_features_map: Mapping | None = None,
        init_time_steps: list[Any] | None = None,
        initial_batch_size: int | None = None,
        input_is_substituted: bool = False,
        leave_series_out: bool = False,
        max_series_lengths: list[int] | None = None,
        mutate_schema_features: Collection[str] | None = None,
        new_case_min_distance_ratio: float | None = None,
        new_case_threshold: NewCaseThreshold = "min",
        num_series_to_generate: int = 1,
        ordered_by_specified_features: bool = False,
        output_new_series_ids: bool = True,
        preserve_feature_values: Collection[str] | None = None,
        progress_callback: Callable | None = None,
        series_context_features: Collection[str] | None = None,
        series_context_values: TabularData3D | None = None,
        series_id_features: Collection[str] | None = None,
        series_id_tracking: SeriesIDTracking = "fixed",
        series_id_values: TabularData2D | None = None,
        series_index: str | None = ".series",
        series_stop_maps: list[SeriesStopMap] | None = None,
        substitute_output: bool = True,
        suppress_warning: bool = False,
        task_id: str | None = None,
        use_aggregation_based_differential_privacy: bool = False,
        use_all_features: bool = True,
        use_case_weights: bool | None = None,
        use_differential_privacy: bool = False,
        weight_feature: str | None = None
    ) -> Reaction:
        """
        React in a series until a series_stop_map condition is met.

        Aggregates rows of data corresponding to the specified context, action,
        derived_context and derived_action features, utilizing previous rows to
        derive values as necessary. Outputs a dict of "action_features" and
        corresponding "action" where "action" is the completed 'matrix' for the
        corresponding `action_features` and `derived_action_features`.

        Large requests are split into batches (see ``batch_size``). When the
        client runs batches concurrently, they do not report engine progress
        under ``task_id``; ``progress_callback`` reports overall progress.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to react to.
        action_features: iterable of str
            See parameter ``action_features`` in :meth:`AbstractHowsoClient.react`.
        batch_size: int, optional
            Define the number of series to react to at once. If left
            unspecified, the batch size will be determined automatically.
        constraints : Mapping, optional
            A mapping of conditions for features that will be used to constrain
            the queries used to find the most similar trained cases to the given
            contexts.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.
        continue_series : bool, default False
            When True will attempt to continue existing series instead of
            starting new series. If true, either ``series_context_values`` or
            ``series_id_values`` must be specified. If ``series_id_values`` are
            specified, then the trained series identified by the given ID
            feature values will be forecasted.
            .. note::

                Terminated series with terminators cannot be continued and
                will result in null output.
        derived_action_features : iterable of str, optional
            List of action features whose values should be computed
            from the resulting last row in series, in the specified order.
            Must be a subset of action_features.

            .. note::

                Both of these derived feature lists rely on the features'
                "derived_feature_code" attribute to compute the values. If
                "derived_feature_code" attribute references non-existing
                feature indices, the derived value will be null.

        derived_context_features : iterable of str, optional
            List of context features whose values should be computed
            from the entire series in the specified order. Must be
            different than context_features.
        desired_conviction: float
            See parameter ``desired_conviction`` in :meth:`AbstractHowsoClient.react`.
        details: dict, optional
            - categorical_action_probabilities : bool, optional
                If True, outputs probabilities for each class for the action.
                Applicable only to categorical action features.
            - generate_attempts : bool, optional
                If True outputs the number of attempts taken to generate each
                case per-series. Only applicable when 'generate_new_cases' is "always" or
                "attempt".
            - influential_cases : bool, optional
                If True, outputs the most influential cases per-series and their influence
                weights based on the surprisal of each case relative to the
                context being predicted among the cases.
            - series_residuals : bool, optional
                If True, outputs the mean absolute deviation (MAD) of each continuous
                feature as the estimated uncertainty for each timestep of each
                generated series based on internal generative forecasts.
            - series_residuals_num_samples : int, optional
                If specified, will set the number of generative forecasts used to estimate
                the uncertainty reported by the 'series_residuals' detail. Defaults to 30
                when unspecified.
            - **kwargs
                Additional experimental options, as defined by the ``details`` parameter of
                :meth:`AbstractHowsoClient.react`. NOTE: These options are not officially
                supported, their behavior experimental, and may change without notice.
        exclude_novel_nominals_from_uniqueness_check : bool, default False
            If True, will exclude features which have a subtype defined in their feature
            attributes from the uniqueness check that happens when ``generate_new_cases``
            is True. Only applies to generative reacts.
        feature_bounds_map: dict of dict
            See parameter ``feature_bounds_map`` in :meth:`AbstractHowsoClient.react`.
        feature_post_process_code_map : dict of str, optional
            A mapping of feature name to custom code strings that will be
            evaluated to update the value of the feature they are mapped from.
            The custom code is evaluated just after a feature value is predicted
            or synthesized to update the value of the feature, meaning that the
            resulting value will be used as part of the context for following
            action features. The custom code will have access to all context
            feature values and previously generated action feature values of
            the timestep being generated, as well as the feature values of all
            previously generated timesteps.
        filter_fanout_values : bool, default False
            When true, predictions of features with fanned out values will be
            made while holding out other cases that have the same values
            duplicated.
        final_time_steps : list of object, optional
            The time steps at which to end synthesis. Time-series
            only. Must provide either one for all series, or exactly one per
            series.
        generate_new_cases : {"always", "attempt", "no"}
            See parameter ``generate_new_cases`` in :meth:`AbstractHowsoClient.react`.
        goal_features_map: dict of dict
            See parameter ``goal_features_map`` in :meth:`AbstractHowsoClient.react`,
        init_time_steps : list of object, optional
            The time steps at which to begin synthesis. Time-series
            only. Must provide either one for all series, or exactly one per
            series.
        initial_batch_size: int, optional
            The number of series to react to in the first batch. If unspecified,
            the number will be determined automatically. The number of series
            in following batches will be automatically adjusted. This value is
            ignored if ``batch_size`` is specified.
        input_is_substituted : bool, default False
            See parameter ``input_is_substituted`` in :meth:`AbstractHowsoClient.react`.
        leave_series_out: bool, default False
            If True, the cases of the series specified with ``series_id_values`` are held out
            of queries made during the react_series call.
        max_series_lengths : list of int, optional
            maximum size a series is allowed to be.  Default is
            3 * model_size, a 0 or less is no limit. If forecasting
            with ``continue_series``, this limit includes the continuation
            anchor (the last row of ``series_context_values`` or the last
            trained row of the series selected by ``series_id_values``),
            which is not returned. To allow up to ``H`` returned forecast
            rows, use ``H + 1``; other stopping conditions may end the
            forecast earlier. Must provide either one for all series, or
            exactly one per series.
        mutate_schema_features : iterable of str, optional
            List of semi-structured features whose values will be mutated,
            possibly changing their schema in generative reacts. Ignored in
            discriminative reacts.
        new_case_min_distance_ratio : float, optional
            Parameter that adjusts the required distance ratio for a newly
            generated case to be considered private. When unspecified, defaults
            to 1.0 and generated cases with a ratio of 1.0 or greater are
            considered private. Larger values will increase strictness of
            privacy check. Smaller values will loosen the privacy check. Must
            be a positive number, since 0 would function same as
            `generate_new_cases='no'`.
        new_case_threshold : str
            See parameter ``new_case_threshold`` in :meth:`AbstractHowsoClient.react`.
        num_series_to_generate : int, default 1
            The number of series to generate when desired conviction is specified.
        ordered_by_specified_features : bool
            See parameter ``ordered_by_specified_features`` in :meth:`AbstractHowsoClient.react`.
        output_new_series_ids : bool, default True
            If True, series ids are replaced with unique values on output.
            If False, will maintain or replace ids with existing trained values,
            but also allows output of series with duplicate existing ids.
        preserve_feature_values : iterable of str
            See parameter ``preserve_feature_values`` in :meth:`AbstractHowsoClient.react`.
        progress_callback : callable, optional
            A callback method that will be called before each
            batched call to react series and at the end of reacting. The method
            is given a ProgressTimer containing metrics on the progress and
            timing of the react series operation, and the batch result.
        series_context_features : iterable of str, optional
            List of context features corresponding to ``series_context_values``.
        series_context_values : list of list of list of object or list of DataFrame, optional
            3d-list of context values, one for each feature for each
            row for each series. If ``continue_series`` is True, then this data will be
            forecasted, otherwise this data will condition each row of the generated series.
            If specified and not forecasting, then max_series_lengths are ignored.
        series_id_features: list of str, optional
            The names of the features used to uniquely identify the cases that make up a series
            trained into the Trainee. The order of feature names must correspond to the order
            of values given in the sub-lists of ``series_id_values``.
        series_id_tracking : {"dynamic", "fixed", "no"}, default "fixed"
            Controls how closely generated series should follow existing series (plural).

            Choices are: "fixed" , "dynamic" or "no":

            - If "fixed", tracks the particular relevant series ID.
            - If "dynamic", tracks the particular relevant series ID, but is
              allowed to change the series ID that it tracks based on its
              current context.
            - If "no", does not track any particular series ID.
        series_id_values: list of list of object, optional
            A 2D list of ID feature values that each uniquely identify the cases of a trained
            series. Used in combination with ``continue_series`` to select trained series to
            forecast.
        series_index : str, Optional
            When set to a string, will include the series index as a
            column in the returned DataFrame using the column name given.
            If set to None, no column will be added.
        series_stop_maps : list of dict of dict, optional
            A dictionary of feature name to stop conditions. Must provide either
            one for all series, or exactly one per series.

            .. TIP::
                Stop series when value exceeds max or is smaller than min::

                    {"feature_name":  {"min" : 1, "max": 2}}

                Stop series when feature value matches any of the values
                listed::

                    {"feature_name":  {"values": ["val1", "val2"]}}

        substitute_output : bool
            See parameter ``substitute_output`` in :meth:`AbstractHowsoClient.react`.
        suppress_warning : bool
            See parameter ``suppress_warning`` in :meth:`AbstractHowsoClient.react`.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        use_aggregation_based_differential_privacy : bool, default False
            See parameter ``use_aggregation_based_differential_privacy`` in
            :meth:`AbstractHowsoClient.react`.
        use_all_features: bool, default True
            If True, values are generated for every trained feature and derived feature
            internally during the generation of the series. If False, then values are only
            generated for features specified as action features and the features necessary
            to derive them, reducing the expected runtime but possibly reducing accuracy.
        use_case_weights : bool, optional
            See parameter ``use_case_weights`` in :meth:`AbstractHowsoClient.react`.
        use_differential_privacy : bool
            See parameter ``use_differential_privacy`` in :meth:`AbstractHowsoClient.react`.
        weight_feature : str
            See parameter ``weight_feature`` in :meth:`AbstractHowsoClient.react`.

        Returns
        -------
        Reaction:
            A MutableMapping (dict-like) with these keys -> values:
                action -> pandas.DataFrame
                    A data frame of action values.

                details -> dict or list
                    An aggregated list of any requested details.

        Raises
        ------
        ValueError
            If the number of provided context values does not match the length of
            context features.

            If `series_context_values` is not a 3d list of objects.

            If `derived_action_features` is not a subset of `action_features`.

            If `new_case_threshold` is not one of {"max", "min", "most_similar"}.
        HowsoError
            If `num_series_to_generate` is not an integer greater than 0.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        feature_attributes = self.resolve_feature_attributes(trainee_id)

        util.validate_list_shape(series_id_features, 1, "series_id_features", "str")
        util.validate_list_shape(series_stop_maps, 1, "series_stop_maps", "dict")
        util.validate_list_shape(max_series_lengths, 1, "max_series_lengths", "num")
        util.validate_list_shape(series_context_features, 1, "series_context_features", "str")

        if series_context_values and util.num_list_dimensions(series_context_values) != 3:
            raise ValueError(
                "Improper shape of `series_context_values` values passed. "
                "`series_context_values` must be a 3d list of object.")

        if action_features is not None and derived_action_features is not None:
            if not set(derived_action_features).issubset(set(action_features)):
                raise ValueError(
                    "Specified `derived_action_features` must be a subset of `action_features`.")

        serialized_series_context_values = None
        if series_context_values:
            serialized_series_context_values = []
            for series in series_context_values:
                if series_context_features is None:
                    series_context_features = internals.get_features_from_data(
                        data=series,
                        data_parameter="series_context_values",
                        features_parameter="series_context_features")
                serialized_series_context_values.append(
                    serialize_cases(series, series_context_features, feature_attributes,
                                    tokenizer=self._tokenizer))

        if new_case_threshold not in [None, "min", "max", "most_similar"]:
            raise ValueError(
                f"The value '{new_case_threshold}' specified for the parameter "
                "`new_case_threshold` is not valid. It accepts one of the"
                " following values - ['min', 'max', 'most_similar',]"
            )

        # Ensure that the format of the final_time_steps are consistent with the feature attributes
        if final_time_steps:
            final_time_steps, coerced_values, invalid_values, time_feature_format = internals.coerce_date_time_formats(
                final_time_steps, feature_attributes)
            if invalid_values:
                if not time_feature_format:
                    msg = ("If no `date_time_format` is present in the time feature's attributes, "
                           "all time feature values and provided `final_time_steps` must be integers or floats.")
                else:
                    msg = ("The provided `final_time_steps` contain one or more values that do not match the "
                           "`date_time_format` of the time feature and cannot be coerced "
                           f"(sample: '{invalid_values[0]}'). Please verify the feature attributes or update "
                           "the `final_time_steps`.")
                raise ValueError(msg)
            elif coerced_values:
                # Show up to 3 examples of coerced final_time_steps
                sample_coercions = coerced_values[:3]
                coercion_examples = "\n\t- ".join(
                    [f"{original} -> {coerced}" for original, coerced in sample_coercions]
                )
                total_coerced = len(coerced_values)
                warning_msg = (
                    f"One or more of the provided `final_time_steps` were coerced and stringified to match "
                    f"the `date_time_format` of the time feature. {total_coerced} value(s) coerced. "
                    f"Samples:\n\t- {coercion_examples}"
                )
                if total_coerced > 3:
                    warning_msg += f"\n\t - ... (and {total_coerced - 3} more)"
                warnings.warn(warning_msg)

        # All of these params must be of length 1 or N
        # where N is the length of the largest
        one_or_more_params = [
            series_id_values,
            serialized_series_context_values,
            max_series_lengths,
            series_stop_maps,
        ]
        if any(one_or_more_params):
            param_lengths = set([len(x) for x in one_or_more_params if x])
            if len(param_lengths - {1}) > 1:
                # Raise error if any of the params have different lengths
                # greater than 1
                raise ValueError(
                    "When providing any of "
                    "`series_context_values`, `series_id_values`, "
                    "`max_series_lengths`, "
                    "or `series_stop_maps`, each must be of length 1 or the same "
                    "length as each other.")
        else:
            param_lengths = {1}

        if desired_conviction is None:
            total_size = max(param_lengths)

            react_params = {
                "action_features": action_features,
                "constraints": constraints,
                "continue_series": continue_series,
                "derived_action_features": derived_action_features,
                "derived_context_features": derived_context_features,
                "details": details,
                "exclude_novel_nominals_from_uniqueness_check": exclude_novel_nominals_from_uniqueness_check,
                "feature_post_process_code_map": feature_post_process_code_map,
                "filter_fanout_values": filter_fanout_values,
                "final_time_steps": final_time_steps,
                "goal_features_map": goal_features_map,
                "init_time_steps": init_time_steps,
                "input_is_substituted": input_is_substituted,
                "leave_series_out": leave_series_out,
                "max_series_lengths": max_series_lengths,
                "new_case_min_distance_ratio": new_case_min_distance_ratio,
                "new_case_threshold": new_case_threshold,
                "output_new_series_ids": output_new_series_ids,
                "preserve_feature_values": preserve_feature_values,
                "series_context_features": series_context_features,
                "series_context_values": serialized_series_context_values,
                "series_id_features": series_id_features,
                "series_id_tracking": series_id_tracking,
                "series_id_values": series_id_values,
                "series_stop_maps": series_stop_maps,
                "substitute_output": substitute_output,
                "task_id": task_id,
                "use_all_features": use_all_features,
                "use_case_weights": use_case_weights,
                "weight_feature": weight_feature,
            }

        else:
            if (
                not isinstance(num_series_to_generate, int) or
                num_series_to_generate <= 0
            ):
                raise HowsoError("`num_series_to_generate` must be an integer "
                                 "greater than 0.")
            if max(param_lengths) not in [1, num_series_to_generate]:
                raise ValueError(
                    "For generative reacts, when specifying parameters with "
                    "values for each series they must be of length 1 or the "
                    "value specified by `num_series_to_generate`.")
            total_size = num_series_to_generate

            _ = self._preprocess_generate_parameters(
                trainee_id,
                action_features=action_features,
                desired_conviction=desired_conviction,
                num_cases_to_generate=num_series_to_generate,
            )

            react_params = {
                "action_features": action_features,
                "constraints": constraints,
                "continue_series": continue_series,
                "derived_action_features": derived_action_features,
                "derived_context_features": derived_context_features,
                "desired_conviction": desired_conviction,
                "details": details,
                "exclude_novel_nominals_from_uniqueness_check": exclude_novel_nominals_from_uniqueness_check,
                "feature_bounds_map": feature_bounds_map,
                "feature_post_process_code_map": feature_post_process_code_map,
                "filter_fanout_values": filter_fanout_values,
                "final_time_steps": final_time_steps,
                "generate_new_cases": generate_new_cases,
                "goal_features_map": goal_features_map,
                "init_time_steps": init_time_steps,
                "input_is_substituted": input_is_substituted,
                "leave_series_out": leave_series_out,
                "max_series_lengths": max_series_lengths,
                "mutate_schema_features": mutate_schema_features,
                "new_case_min_distance_ratio": new_case_min_distance_ratio,
                "new_case_threshold": new_case_threshold,
                "num_series_to_generate": num_series_to_generate,
                "ordered_by_specified_features": ordered_by_specified_features,
                "output_new_series_ids": output_new_series_ids,
                "preserve_feature_values": preserve_feature_values,
                "series_context_features": series_context_features,
                "series_context_values": serialized_series_context_values,
                "series_id_features": series_id_features,
                "series_id_tracking": series_id_tracking,
                "series_id_values": series_id_values,
                "series_stop_maps": series_stop_maps,
                "substitute_output": substitute_output,
                "task_id": task_id,
                "use_aggregation_based_differential_privacy": use_aggregation_based_differential_privacy,
                "use_all_features": use_all_features,
                "use_case_weights": use_case_weights,
                "use_differential_privacy": use_differential_privacy,
                "weight_feature": weight_feature,
            }

        if batch_size or self._should_react_batch(react_params, total_size):
            if self.configuration.verbose:
                print(f"Batch series reacting on trainee with id: {trainee_id}")
            response = internals.ReactInBatches.run(
                trainee_id=trainee_id,
                params=react_params,
                total_size=total_size,
                batch_size=batch_size,
                initial_batch_size=initial_batch_size,
                get_thread_count=self._get_trainee_thread_count,
                get_concurrency=self.get_trainee_concurrency,
                params_for_batch=internals.ParamsForBatch(
                    {"max_series_lengths", "series_context_values", "series_stop_maps", "series_id_values"},
                    num_to_generate_param="num_series_to_generate"),
                react_function=self._react_series,
                progress_callback=progress_callback
            )
        else:
            if self.configuration.verbose:
                print(f"Series reacting on trainee with id: {trainee_id}")
            with ProgressTimer(total_size) as progress:
                if isinstance(progress_callback, Callable):
                    progress_callback(progress, None)
                response, _, _ = self._react_series(trainee_id, react_params)
                progress.update(total_size)

            if isinstance(progress_callback, Callable):
                progress_callback(progress, response)

        action_values = response.pop("action_values", [])

        # If the number of series generated is less then requested, raise
        # warning, for generative reacts
        if desired_conviction is not None:
            internals.insufficient_generation_check(
                num_series_to_generate, len(action_values),
                suppress_warning=suppress_warning
            )

        # Flatten the series into case rows, the remainder of the response are the details
        action_values, response["action_features"] = internals.flatten_react_series_action_values(
            action_values, response["action_features"], series_index=series_index)

        return Reaction(action_values, response, feature_attributes, tokenizer=self._tokenizer)

    def _react_series(self, trainee_id: str, params: dict):
        """
        Make a single react series request.

        Parameters
        ----------
        trainee_id : str
            The id of the trainee.
        params : dict
            The engine react series parameters.

        Returns
        -------
        dict
            The react series response.
        int
            The request payload size.
        int
            The response payload size.
        """
        batch_result, in_size, out_size = self.execute_sized(trainee_id, "react_series", params)

        if batch_result is None or batch_result.get("action_values") is None:
            raise ValueError("Invalid parameters passed to react_series.")

        batch_result = util.replace_doublemax_with_infinity(batch_result)

        # Action values, action features and all the details items should always be defined
        ret = {k: [] if v is None else v for k, v in batch_result.items()}
        ret.setdefault("action_features", [])

        return ret, in_size, out_size

    @auto_progress("React Series (stationary)")
    def react_series_stationary(
        self,
        trainee_id: str,
        action_features: Collection[str],
        *,
        batch_size: int | None = None,
        constraints: Mapping | None = None,
        context_features: Collection[str] | None = None,
        desired_conviction: float | None = None,
        goal_features_map: Mapping | None = None,
        initial_batch_size: int | None = None,
        input_is_substituted: bool = False,
        progress_callback: Callable | None = None,
        series_context_features: Collection[str] | None = None,
        series_context_values: TabularData3D | None = None,
        series_id_features: Collection[str] | None = None,
        series_id_values: TabularData2D | None = None,
        task_id: str | None = None,
        use_aggregation_based_differential_privacy: bool = False,
        use_case_weights: bool | None = None,
        use_derived_ts_features: bool = True,
        use_differential_privacy: bool = False,
        weight_feature: str | None = None,
    ) -> Reaction:
        r"""
        React to series data predicting stationary feature values.

        Large requests are split into batches (see ``batch_size``). When the
        client runs batches concurrently, they do not report engine progress
        under ``task_id``; ``progress_callback`` reports overall progress.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee.
        action_features : collection of str
            List of feature names specifying the features whose values to predict
            for each specified series.
        batch_size: int, optional
            Define the number of series to react to at once. If left
            unspecified, the batch size will be determined automatically.
        constraints : Mapping, optional
            A mapping of conditions for features that will be used to constrain
            the queries used to find the most similar trained cases to the given
            contexts.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.
        context_features : collection of str, optional
            List of features names specifying what features will be used as contexts
            to predict the values of the action features.
        desired_conviction : float, optional
            If specified will execute a generative react. If not
            specified will executed a discriminative react. Conviction is the
            ratio of expected surprisal to generated surprisal for each
            feature generated, valid values are in the range of
            :math:`(0, \infty)`.
        goal_features_map : dict of dict, optional
            See parameter ``goal_features_map`` in :meth:`AbstractHowsoClient.react()`.
        initial_batch_size: int, optional
            The number of series to react to in the first batch. If unspecified,
            the number will be determined automatically. The number of series
            in following batches will be automatically adjusted. This value is
            ignored if ``batch_size`` is specified.
        input_is_substituted : bool, default False
            If True, assumes provided nominal feature values have
            already been substituted.
        progress_callback : callable, optional
            A callback method that will be called before each
            batched call to react series stationary and at the end of reacting.
            The method is given a ProgressTimer containing metrics on the
            progress and timing of the react series operation, and the batch result.
        series_context_features : list of str, optional
            The list of feature names corresponding to the values in each row of
            ``series_context_values``. This value is ignored if
            ``series_context_values`` is not specified.
        series_context_values : list of list of list of object, optional
            3d list of feature values defining a list of series, which are lists
            of lists of values. When specified, the values are treated as a
            series whose stationary feature values are to be predicted
        series_id_features : list of str, optional
            List of feature names corresponding to the values in each row of
            ``series_id_values``. This value is ignored if ``series_id_values``
            is not specified. If specified, all series ID features should be
            contained within the given list.
        series_id_values : list of list of object, optional
            2d list of ID feature values. Each sublist should specify ID
            feature values that can uniquely identify the cases making up a
            single series.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        use_aggregation_based_differential_privacy : bool, default False
            If True this changes generative output to use aggregation instead
            of selection (the default approach) before adding noise.
        use_case_weights : bool, optional
            If True, then the Trainee will use case weights identified by the
            name given in ``weight_feature``. If False, case weights will not
            be used. If unspecified, case weights will be used if the Trainee
            has them.
        use_derived_ts_features : bool, default True
            If True, then time-series features derived from features specified
            as contexts will additionally be added as context features.
        use_differential_privacy : bool, default False
            If True will use differentially private approach to adding noise
            during generative reacts.
        weight_feature : str, optional
            The name of the weight feature to be used. Should be used in
            combination with ``use_case_weights``.

        Returns
        -------
        Reaction
            A MutableMapping (dict-like) with these keys -> values:
                action -> pandas.DataFrame
                    A DataFrame of action values.
                details -> dict or list
                    A dict containing details.

        Raises
        ------
        ValueError
            If `action_features` is not a list of strings.
            If `context_features` is not a list of strings.
            If `series_context_features` is not a list of strings.
            If `series_id_features` is not a list of strings.

            If both `series_id_values` and `series_context_values` are
            specified.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        feature_attributes = self.resolve_feature_attributes(trainee_id)
        util.validate_list_shape(action_features, 1, "action_features", "str")
        util.validate_list_shape(context_features, 1, "context_features", "str")
        util.validate_list_shape(series_context_features, 1, "series_context_features", "str")
        util.validate_list_shape(series_id_features, 1, "series_id_features", "str")

        if (series_id_values is not None and series_context_values is not None):
            raise ValueError((
                "`series_id_values` and `series_context_values` cannot both be "
                "specified."
            ))

        if series_id_values is not None:
            total_size = len(series_id_values)
        elif series_context_values is not None:
            total_size = len(series_context_values)
        else:
            raise ValueError((
                "Either `series_id_values` or `series_context_values` must be specified."
            ))

        serialized_series_context_values = None
        if series_context_values is not None:
            serialized_series_context_values = []
            for series in series_context_values:
                if series_context_features is None:
                    series_context_features = internals.get_features_from_data(
                        data=series,
                        data_parameter="series_context_values",
                        features_parameter="series_context_features")
                serialized_series_context_values.append(
                    serialize_cases(series, series_context_features, feature_attributes,
                                    tokenizer=self._tokenizer))

        if series_id_values is not None and series_id_features is None:
            series_id_features = internals.get_features_from_data(
                series_id_values,
                data_parameter="series_id_values",
                features_parameter="series_id_features")
        serialized_series_id_values = serialize_cases(series_id_values, series_id_features, feature_attributes,
                                                      tokenizer=self._tokenizer)

        react_stationary_params = {
            "action_features": action_features,
            "constraints": constraints,
            "context_features": context_features,
            "desired_conviction": desired_conviction,
            "goal_features_map": goal_features_map,
            "input_is_substituted": input_is_substituted,
            "series_context_features": series_context_features,
            "series_context_values": serialized_series_context_values,
            "series_id_features": series_id_features,
            "series_id_values": serialized_series_id_values,
            "task_id": task_id,
            "use_aggregation_based_differential_privacy": use_aggregation_based_differential_privacy,
            "use_case_weights": use_case_weights,
            "use_derived_ts_features": use_derived_ts_features,
            "use_differential_privacy": use_differential_privacy,
            "weight_feature": weight_feature,
        }

        if self._should_react_batch(react_stationary_params, total_size):
            if self.configuration.verbose:
                print(f"Batch stationary series reacting on trainee with id: {trainee_id}")
            response = internals.ReactInBatches.run(
                trainee_id=trainee_id,
                params=react_stationary_params,
                total_size=total_size,
                batch_size=batch_size,
                initial_batch_size=initial_batch_size,
                get_thread_count=self._get_trainee_thread_count,
                get_concurrency=self.get_trainee_concurrency,
                params_for_batch=internals.ParamsForBatch({"series_id_values", "series_context_values"}),
                react_function=self._react_series_stationary,
                progress_callback=progress_callback
            )
        else:
            if self.configuration.verbose:
                print(f"Stationary series reacting on trainee with id: {trainee_id}")
            with ProgressTimer(total_size) as progress:
                if isinstance(progress_callback, Callable):
                    progress_callback(progress, None)
                response, _, _ = self._react_series_stationary(trainee_id, react_stationary_params)
                progress.update(total_size)

            if isinstance(progress_callback, Callable):
                progress_callback(progress, response)

        self._auto_persist_trainee(trainee_id)

        action_values = response.pop("action_values", [])
        return Reaction(action_values, response, feature_attributes, tokenizer=self._tokenizer)

    def _react_series_stationary(self, trainee_id: str, params: dict):
        """
        Make a single react series stationary request.

        Parameters
        ----------
        trainee_id : str
            The id of the trainee.
        params : dict
            The engine react series stationary parameters.

        Returns
        -------
        dict
            The react series stationary response.
        int
            The request payload size.
        int
            The response payload size.
        """
        batch_result, in_size, out_size = self.execute_sized(trainee_id, "react_series_stationary", params)

        if batch_result is None or batch_result.get("action_values") is None:
            raise ValueError("Invalid parameters passed to react_series_stationary.")

        batch_result = util.replace_doublemax_with_infinity(batch_result)

        # Action values, action features and all the details items should always be defined
        ret = {k: [] if v is None else v for k, v in batch_result.items()}
        ret.setdefault("action_features", [])

        return ret, in_size, out_size

    @auto_progress("React into features", indeterminate=True)
    def react_into_features(
        self,
        trainee_id: str,
        *,
        analyze: bool | None = None,
        clustering_min_cluster_mass: float | None = None,
        clustering: bool | None = None,
        distance_contribution: bool | str = False,
        familiarity_conviction_addition: bool | str = False,
        familiarity_conviction_removal: bool | str = False,
        features: Collection[str] | None = None,
        filter_fanout_values: bool = False,
        influence_weight_entropy: bool | str = False,
        overwrite: bool = False,
        p_value_of_addition: bool | str = False,
        p_value_of_removal: bool | str = False,
        residual_contribution: bool | str = False,
        similarity_conviction: bool | str = False,
        task_id: str | None = None,
        use_case_weights: bool | None = None,
        weight_feature: str | None = None,
    ):
        """
        Calculate and cache conviction and other statistics.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to calculate and store conviction for.
        analyze : bool, optional
            When set to True, will enable auto_analyze, and run analyze with
            these specified features computing their values.
        clustering : bool, optional
            If True, will cluster and store cluster ids into ".cluster_id".
        clustering_min_cluster_mass : float, optional
            Smallest mass (number) of cases needed that can be considered an individual cluster.
            When unspecified defaults to 5.
        distance_contribution : bool or str, default False
            The name of the feature to store distance contribution.
            If set to True the values will be stored to the
            feature '.distance_contribution'.
        features : iterable of str, optional
            An iterable of features to calculate convictions.
        filter_fanout_values : bool, default False
            When true, predictions of features with fanned out values will be
            made while holding out other cases that have the same values
            duplicated. Only used within the computation of residual
            contributions.
        familiarity_conviction_addition : bool or str, default False
            The name of the feature to store conviction of addition
            values. If set to True the values will be stored to the feature
            '.familiarity_conviction_addition'.
        familiarity_conviction_removal : bool or str, default False
            The name of the feature to store conviction of removal
            values. If set to True the values will be stored to the feature
            '.familiarity_conviction_removal'.
        influence_weight_entropy : bool or str, default False
            The name of the feature to store influence weight entropy values in.
            If set to True, the values will be stored in the feature
            '.influence_weight_entropy'.
        overwrite: bool, default False
            When true will forcibly overwrite previously stored values.
            Default is false, will error out if trying to
            react_into_features for a feature that already exists.
        p_value_of_addition : bool or str, default False
            The name of the feature to store p value of addition
            values. If set to True the values will be stored to the feature
            '.p_value_of_addition'.
        p_value_of_removal : bool or str, default False
            The name of the feature to store p value of removal
            values. If set to True the values will be stored to the feature
            '.p_value_of_removal'.
        similarity_conviction : bool or str, default False
            The name of the feature to store similarity conviction
            values. If set to True the values will be stored to the feature
            '.similarity_conviction'.
        residual_contribution : bool or str, default False
            The name of the feature to store residual contribution.
            If set to True the values will be stored to the
            feature '.residual_contribution'.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            `weight_feature` weight. If unspecified, case weights
            will be used if the Trainee has them.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        util.validate_list_shape(features, 1, "features", "str")
        if self.configuration.verbose:
            print(f"Reacting into features on Trainee with id: {trainee_id}")
        self.execute(trainee_id, "react_into_features", {
            "analyze": analyze,
            "clustering_min_cluster_mass": clustering_min_cluster_mass,
            "clustering": clustering,
            "distance_contribution": distance_contribution,
            "familiarity_conviction_addition": familiarity_conviction_addition,
            "familiarity_conviction_removal": familiarity_conviction_removal,
            "features": features,
            "filter_fanout_values": filter_fanout_values,
            "influence_weight_entropy": influence_weight_entropy,
            "overwrite": overwrite,
            "p_value_of_addition": p_value_of_addition,
            "p_value_of_removal": p_value_of_removal,
            "residual_contribution": residual_contribution,
            "similarity_conviction": similarity_conviction,
            "task_id": task_id,
            "use_case_weights": use_case_weights,
            "weight_feature": weight_feature,
        })
        self._auto_persist_trainee(trainee_id)

        # Update trainee in cache
        cached_trainee = self.trainee_cache.get_item(trainee_id)
        cached_trainee["feature_attributes"] = self.get_feature_attributes(trainee_id)

    def react_aggregate(  # noqa: C901
        self,
        trainee_id: str,
        *,
        action_features: Collection[str] | None = None,
        confusion_matrix_min_count: int | None = None,
        context_features: Collection[str] | None = None,
        convergence_min_size: int | None = None,
        convergence_samples_growth_rate: float | None = None,
        convergence_threshold: float | None = None,
        dataparameters_param_path: Collection[str] | None = None,
        details: dict | None = None,
        feature_influences_action_feature: str | None = None,
        features_to_derive: Collection[str] | None = None,
        filter_fanout_values: bool = False,
        forecast_window_length: float | None = None,
        goal_dependent_features: Collection[str] | None = None,
        goal_features_map: Mapping | None = None,
        num_robust_accuracy_contributions_permutation_samples: int | None = None,
        num_robust_accuracy_contributions_samples: int | None = None,
        num_robust_influence_samples_per_case: int | None = None,
        num_robust_influence_samples: int | None = None,
        num_robust_prediction_contributions_samples_per_case: int | None = None,
        num_robust_prediction_contributions_samples: int | None = None,
        num_robust_residual_samples: int | None = None,
        num_samples: int | None = None,
        prediction_stats_action_feature: str | None = None,
        sample_with_replacement: bool | None = None,
        sub_model_size: int | None = None,
        task_id: str | None = None,
        use_case_weights: bool | None = None,
        value_robust_contributions_action_feature: str | None = None,
        value_robust_contributions_buckets: dict[str, list[tuple[float, float]]] | None = None,
        value_robust_contributions_features: Collection[str] | None = None,
        value_robust_contributions_min_cases: int | dict[str, int] = 15,
        value_robust_contributions_min_samples: int = 15,
        value_robust_contributions_num_buckets: int = 30,
        weight_feature: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """
        Reacts into the aggregate trained cases in the Trainee.

        Calculates, caches, and/or returns the requested influences and prediction stats.

        Parameters
        ----------
        action_features : iterable of str, optional
            List of feature names to compute any requested residuals or prediction statistics for. If unspecified,
            the value used for context features will be used.
        confusion_matrix_min_count : int, optional
            The number of predictions a class should have (value of a cell in the
            matrix) for it to remain in the confusion matrix. If the count is
            less than this value, it will be accumulated into a single value of
            all insignificant predictions for the class and removed from the
            confusion matrix. Defaults to 10, applicable only to confusion
            matrices when computing residuals.
        context_features : iterable of str, optional
            List of features names to use as contexts for
            computations. Default is all trained non-unique features if
            unspecified.
        convergence_min_size: int, optional
            The minimum size of the first batch of cases used when dynamically sampling robust
            residuals used to determine feature accuracy contributions. Defaults to 5000 when unspecified.
        convergence_samples_growth_rate: float, optional
            Rate of increasing the size of each subsequent sample used to dynamically limit the total number of
            samples used to determine robust feature accuracy contributions. Defaults to 1.05 when unspecified,
            increasing samples by 5% until the delta between residuals is less than ``convergence_threshold``.
        convergence_threshold: float, optional
            Percent threshold used to dynamically limit the number of samples used to determine robust
            accuracy contributions. Defaults to 0.005 (0.5%) when unspecified. When set to 0 will use
            all ``num_robust_accuracy_contributions_samples`` instead of converging.
        dataparameters_param_path : iterable of str, optional.
            Full path for data parameters to use for computation. If specified
            for any residual computations, takes precedence over
            ``prediction_stats_action_feature`` and ``feature_influences_action_feature``
            parameters.  Can be set to a 'paramPath' value from the results of
            'get_params()' for a specific set of data parameters.
        details : map of str -> object, optional
            If details are specified, the response will contain the requested
            explanation data.. Below are the valid keys and data types for the
            different audit details. Omitted keys, values set to None, or False
            values for Booleans will not be included in the data returned.

            - prediction_stats : bool, optional
                If True outputs full feature prediction stats for all features in
                ``action_features``. The prediction stats returned are set by the
                "selected_prediction_stats" parameter in the `details` parameter.
                Uses full calculations, which uses leave-one-out for features for
                computations.
            - feature_full_residuals : bool, optional
                For each feature in ``action_features``, use the context_features to predict
                the feature and return the mean absolute error. When ``prediction_stats`` in
                the ``details`` parameter is true, the Trainee will also calculate
                the full feature residuals. Residuals returned are a list where the first entry
                is the value residual and the second entry is the residual of predicting null-ness for
                continuous features.
            - feature_robust_residuals : bool, optional
                For each feature in ``action_features``, use the robust
                (power set/permutations) set of all other context_features to predict
                the feature and return the mean absolute error. Residuals returned are a list where the first entry
                is the value residual and second is the residual of predicting null-ness for continuous features.
            - feature_full_prediction_contributions : bool, optional
                For each context_feature, use the full set of all other
                context_features to compute the mean absolute delta between
                prediction of ``feature_influences_action_feature`` with and without
                the context features in the model. Returns the mean absolute delta
                under the key 'feature_full_prediction_contributions' and returns the mean
                delta under the key 'feature_full_directional_prediction_contributions'.
                Note: not recommended for semi-structured data action features due to weak signal
                caused by its high dimensionality, accuracy contributions should be computed instead.
                Contributions returned are a list where the first entry is the value prediction contribution
                and the second is the prediction contribution for the null probability for continuous features.
            - feature_robust_prediction_contributions : bool, optional
                For each context_feature, use the robust (power set/permutation)
                set of all other context_features to compute the mean absolute
                delta between prediction of the ``feature_influences_action_feature`` with
                and without the context features in the model. Returns the mean absolute delta
                under the key 'feature_robust_prediction_contributions' and returns the mean
                delta under the key 'feature_robust_directional_prediction_contributions'.
                Contributions returned are a list where the first entry is the value prediction contribution
                and the second is the prediction contribution for the null probability for continuous features.
                Note: not recommended for semi-structured data action features due to weak signal
                caused by its high dimensionality, accuracy contributions should be computed instead.
            - feature_deviations : bool, optional
                For each feature in ``action_features``, use the context features
                and the feature being predicted as context to predict the feature
                and return the mean absolute error. Deviations returned are a list where the first entry
                is the value residual and second is the residual of predicting null-ness for continuous features.
            - feature_full_accuracy_contributions : bool, optional
                When True will compute accuracy contributions for each context
                feature at predicting the ``feature_influences_action_feature``.
                Drop each feature and use the full set of remaining context features for
                each prediction. Contributions returned are a list where the first entry is the value accuracy
                contribution, the second entry is the accuracy contribution for the null probability for continuous
                features, and the third entry is the percent of sampled cases that had a null value.
            - feature_robust_accuracy_contributions : bool, optional
                Compute accuracy contributions by dropping each feature and
                using the robust (power set/permutations) set of remaining
                context features for each prediction. Contributions returned are a list where the first entry
                is the value accuracy contribution, the second entry is the accuracy contribution for the null
                probability for continuous features, and the third entry is the percent of sampled cases that
                had a null value.
            - feature_full_accuracy_contributions_permutation : bool, optional
                Compute accuracy contributions by scrambling each feature and
                using the full set of remaining context features for each
                prediction.
            - feature_robust_accuracy_contributions_permutation : bool, optional
                Compute accuracy contributions by scrambling each feature and
                using the robust (power set/permutations) set of remaining
                context features for each prediction.
            - relevant_values : bool or list of strings, optional
                When true outputs a map of each context feature name to a list of relevant values for that
                feature given the context. If a list of feature names, will only output relevant values for
                each feature specified.
            - action_condition : map of str -> any, optional
                A condition map to select the action set, which is the collection of cases
                reacted to while computing the requested metrics.

                .. NOTE::
                    The dictionary keys are feature names and values are one of:

                        - None, must be missing a value
                        - A value, must match exactly.
                        - An array of two numeric values, specifying an inclusive
                            range. Only applicable to continuous and numeric ordinal
                            features. Either the lower bound or upper bound can be
                            None to express an open bound. If both bounds are None,
                            then all cases with non-missing values are selected.
                        - An array of string values, must match any of these values
                            exactly. Only applicable to nominal and string ordinal
                            features.
            - action_num_samples : int, optional
                The maximum number of action cases used in calculating conditional prediction stats.
                If ``action_condition`` is set and no value is specified, will use k if precision is "similar" or
                no limit if precision is "exact". If ``action_condition`` is not set and no value is specified,
                will be set to the default limit of 2000.
            - action_condition_precision : {"exact", "similar"}, optional
                The precision to use when selecting cases with the ``action_condition``.
                If not specified "exact" will be used. Only used if ``action_condition``
                is not None.
            - context_condition : map of str -> any, optional
                A condition map to select the context set, which is the collection of cases
                available to make reactions while computing the requested metrics.

                .. NOTE::
                    The dictionary keys are feature names and values are one of:

                        - None, must be missing a value
                        - A value, must match exactly.
                        - An array of two numeric values, specifying an inclusive
                            range. Only applicable to continuous and numeric ordinal
                            features. Either the lower bound or upper bound can be
                            None to express an open bound. If both bounds are None,
                            then all cases with non-missing values are selected.
                        - An array of string values, must match any of these values
                            exactly. Only applicable to nominal and string ordinal
                            features.
            - context_condition_num_samples : int, optional
                Limit on the number of context cases when ``context_condition_precision`` is set to "similar".
                If None, will be set to k.
            - context_condition_precision : {"exact", "similar"}, optional
                The precision to use when selecting cases with the ``context_condition``.
                If not specified "exact" will be used. Only used if ``context_condition``
                is not None.
            - selected_prediction_stats : list, optional
                List of stats to output. When unspecified, returns all except the confusion matrix. Allowed values:

                - all : Returns all the the available prediction stats, including the confusion matrix.
                - accuracy : The number of correct predictions divided by the
                    total number of predictions.
                - confusion_matrix : A sparse map of actual feature value to a map of
                    predicted feature value to counts.
                - mae : Mean absolute error. For continuous features, this is
                    calculated as the mean of absolute values of the difference
                    between the actual and predicted values. For nominal features,
                    this is 1 - the average categorical action probability of each case's
                    correct classes. Categorical action probabilities are the probabilities
                    for each class for the action feature.
                - precision : Precision (positive predictive) value for nominal
                    features only.
                - r2 : The r-squared coefficient of determination, for
                    continuous features only.
                - recall : Recall (sensitivity) value for nominal features only.
                - rmse : Root mean squared error, for continuous features only.
                - spearman_coeff : Spearman's rank correlation coefficient,
                    for continuous features only.
                - mcc : Matthews correlation coefficient, for nominal features only.
                - smape : Symmetric mean absolute percentage error, for continuous features only.
                - adjusted_smape : Adjusted symmetric mean absolute percentage error, for
                    continuous features only. Adjusted SMAPE adds the minimum gap / 2 to each forecasted and
                    actual value. The minimum gap for each feature is the smallest difference between two values
                    in the data. This helps alleviate limitations with smape when the values are 0 or near 0.
            - estimated_residual_lower_bound : bool, optional
                When True, computes and outputs estimated lower bound of residuals for specified action features.
            - value_robust_accuracy_contributions : bool, optional
                Perform a focused computation to determine how all the individual combinations of specified
                'value_robust_contributions_features' values affect the accuracy of
                'value_robust_contributions_action_feature'.
            - value_robust_prediction_contributions : bool. optional
                Perform a focused computation to determine how all the individual combinations of specified
                'value_robust_contributions_features' values affect the predicted values of
                'value_robust_contributions_action_feature'.
            - value_robust_surprisal_asymmetry : bool. optional
                Perform a focused computation to determine how all the individual values of specified
                'value_robust_contributions_features' relationships with `value_robust_contributions_action_feature"
                vary in terms of AC surprisal asymmetry magnitude.
            - missing_information : bool, optional
                For each feature in ``action_features``, return the average estimated missing information. This is
                computed by measuring the surprisal between the full prediction and the prediction including the true
                value in the context.
        feature_influences_action_feature : str, optional
            When computing feature influences such as accuracy and prediction contributions, use this feature as
            the action feature.  If feature influences ``details`` are selected, this feature must be provided.
        features_to_derive: list of str, optional
            List of feature names whose values should be derived rather than interpolated from influential
            cases when predicted. If unspecified, then the features that have derivation logic defined will
            automatically be chosen to be derived. Specifying an empty list will ensure that all features
            are interpolated rather than derived.
        filter_fanout_values : bool, default False
            When true, predictions of features with fanned out values will be
            made while holding out other cases that have the same values
            duplicated.
        forecast_window_length : float, optional
            A value specifying a length of time over which to measure the accuracy of forecasts. When
            specified, returned prediction statistics and full residuals will be measuring the accuracy
            of forecasts of this specified length. The given value should be on the scale as the Trainee's
            time feature (seconds when the time feature uses datetime strings). When evaluating forecasts,
            the error of the series ID features and time feature will not be evaluated nor returned.
        goal_dependent_features : list of str, optional
            A list of features that will not be ignored in the goal-biased sampling process used when
            ``goal_features_map`` is specified. Specifically, when the similar cases are ranked by
            by their optimization of the goal, the features specified here will be included in the
            function to additionally bias selection towards cases that maintain the values of the
            originally sampled case. Only used when ``goal_features_map`` is specified.
        goal_features_map : dict of dict, optional
            A mapping of feature name to the goals for the feature, which will
            be used to bias the sampling of cases used to compute the desired
            metrics. A collection of cases are sampled, then each case's most
            similar cases are found and the case that optimizes the goal is selected.
            This process builds a collection of cases that are randomly sampled
            from the model that are biased towards the specified goal.

            Valid keys in the map are:

                - "goal": "min" or "max", will make a prediction while minimizing or
                    maximizing the value for the feature.
                - "value" : «some value», will make a prediction while approaching the
                    specified value.

            .. NOTE::
                Nominal features only support "value", "goal" is ignored.
                For non-nominals, if both are provided, only "goal" is considered.

            Example::

                {
                    "feature_a" : { "goal": "max" },
                    "feature_b" : { "value": 99 }
                }
        num_robust_accuracy_contributions_permutation_samples : int, optional
            Total sample size of model to use (using sampling with replacement)
            when computing robust accuracy contributions (with permutation).
            Defaults to 300 when unspecified.
        num_robust_accuracy_contributions_samples : int, optional
            Total sample size of model to use (using sampling with replacement)
            when computing robust accuracy contributions. Defaults to the
            smaller of 150,000 or (6,321 * number of context features).
            Defaults to 100,000 for all value-details.
        num_robust_influence_samples : int, optional
            Total sample size of model to use (using sampling with replacement)
            when computing robust accuracy contributions and robust prediction
            contributions. Will overwrite the values of
            `num_robust_accuracy_contributions_samples`,
            `num_robust_prediction_contributions_samples`, and
            `num_robust_accuracy_contributions_permutation_samples`.

            .. deprecated:: 37.3
                Use one or more of ``num_robust_accuracy_contributions_samples``,
                ``num_robust_prediction_contributions_samples``, and
                ``num_robust_accuracy_contributions_permutation_samples`` instead.
        num_robust_influence_samples_per_case : int, optional
            Specifies the number of robust samples to use for each case for
            robust prediction contribution computations.
            Defaults to 300 + 2 * (number of features).

            .. deprecated:: 37.3
                Use ``num_robust_prediction_contributions_samples_per_case``
                instead.
        num_robust_prediction_contributions_samples : int, optional
            Total sample size of model to use (using sampling with replacement)
            when computing robust prediction contributions. Defaults to 300
            when unspecified.
        num_robust_prediction_contributions_samples_per_case : int, optional
            Specifies the number of robust samples to use for each case for
            robust prediction contribution computations. Defaults to 300 +
            30 * (number of features) with a max of 3000 when unspecified.
        num_robust_residual_samples : int, optional
            Total sample size of model to use (using sampling with replacement)
            for robust mda and residual computation.
            Defaults to 1000 * (1 + log(number of features)).  Note: robust mda
            will be updated to use num_robust_influence_samples in a future release.
        num_samples : int, optional
            Total sample size of model to use for all non-robust computation.
            Defaults to 1000, or all cases if the model has 1000 or fewer cases.
        prediction_stats_action_feature : str, optional
            When calculating residuals and prediction stats, uses this target features's
            data parameters. The trainee should have been analyzed with this feature as the
            action feature first. If not provided, by default residuals and prediction
            stats uses targetless data parameters. Targetless data parameters may
            also be selected using an empty string: "".
        sample_with_replacement : bool, optional
            If True, cases are sampled with replacement for all non-robust
            computation. If False, each case is sampled at most once, so the
            sample size is limited to the number of cases available for
            sampling. Robust computation always samples with replacement.
            Defaults to sampling with replacement when unspecified.
        sub_model_size : int, optional
            Subset of model to use for calculations. Applicable only
            to models > 1000 cases.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            `weight_feature` weight. If unspecified, case weights
            will be used if the Trainee has them.
        value_robust_contributions_action_feature : str, optional
            The name of the feature being predicted when computing the "value_robust_accuracy_contributions",
            "value_robust_prediction_contributions" or "value_robust_surprisal_asymmetry" details.
        value_robust_contributions_buckets : dict of str to list of tuples of float and float, optional
            A mapping of continuous feature names to lists of ranges defined as two float tuples that describe the
            buckets to compute metrics for when computing the "value_robust_accuracy_contributions",
            "value_robust_prediction_contributions" or "value_robust_surprisal_asymmetry" details.
        value_robust_contributions_features: list of str, optional
            The feature names for which to measure the accuracy contributions across combinations of values when
            computing the "value_robust_accuracy_contributions", "value_robust_prediction_contributions" or
            "value_robust_surprisal_asymmetry" details.
        value_robust_contributions_min_cases: int or map of str to int, default 15
            The minimum number of unique cases for a given nominal class or continuous bucket to be
            used as a possible feature value when collecting all combinations of feature values in
            the data to report metrics over. May be specified as a single value or a mapping of feature names to
            values defining individual thresholds for each feature. If defined as a mapping, then any features without
            defined thresholds will use a default value of 15.
        value_robust_contributions_min_samples: int, default 15
            The minimum number of samples required for a combination of feature values for its
            aggregated measure to be returned when computing the "value_robust_accuracy_contributions",
            "value_robust_prediction_contributions" or "value_robust_surprisal_asymmetry" details.
        value_robust_contributions_num_buckets: int, default 30
            The maximum number of buckets to bin continuous values into when computing the
            "value_robust_accuracy_contributions", "value_robust_prediction_contributions" or
            "value_robust_surprisal_asymmetry" details.
        weight_feature : str, optional
            The name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.

        Returns
        -------
        dict[str, dict[str, Any]]
            A mapping of detail names to maps of feature names to metric values.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        feature_attributes = self.resolve_feature_attributes(trainee_id)
        util.validate_list_shape(context_features, 1, "context_features", "str")

        if isinstance(details, dict):
            if action_condition_precision := details.get("action_condition_precision"):
                if action_condition_precision not in self.SUPPORTED_PRECISION_VALUES:
                    warnings.warn(self.WARNING_MESSAGES["invalid_precision"].format("action_condition_precision"))

            if context_condition_precision := details.get("context_condition_precision"):
                if context_condition_precision not in self.SUPPORTED_PRECISION_VALUES:
                    warnings.warn(self.WARNING_MESSAGES["invalid_precision"].format("context_condition_precision"))

        if num_robust_influence_samples is not None:
            num_robust_accuracy_contributions_samples = num_robust_influence_samples
            num_robust_accuracy_contributions_permutation_samples = num_robust_influence_samples
            num_robust_prediction_contributions_samples = num_robust_influence_samples
            # Deprecated on 04/09/2025
            warnings.warn(
                "The parameter `num_robust_influence_samples` is deprecated and will "
                "be removed in a future release. Use `num_robust_accuracy_contributions_samples` "
                "`num_robust_accuracy_contributions_permutation_samples` "
                "or `num_robust_prediction_contributions_samples` instead.",
                DeprecationWarning
            )

        if num_robust_influence_samples_per_case is not None:
            num_robust_prediction_contributions_samples_per_case = num_robust_influence_samples_per_case
            # Deprecated on 04/09/2025
            warnings.warn(
                "The parameter `num_robust_influence_samples_per_case` is deprecated and will "
                "be removed in a future release. Use "
                "`num_robust_prediction_contributions_samples_per_case` instead.",
                DeprecationWarning
            )

        if self.configuration.verbose:
            print(f"Reacting into aggregate trained cases of Trainee with id: {trainee_id}")

        stats = self.execute(trainee_id, "react_aggregate", {
            "action_features": action_features,
            "confusion_matrix_min_count": confusion_matrix_min_count,
            "context_features": context_features,
            "convergence_min_size": convergence_min_size,
            "convergence_samples_growth_rate": convergence_samples_growth_rate,
            "convergence_threshold": convergence_threshold,
            "dataparameters_param_path": dataparameters_param_path,
            "details": details,
            "feature_influences_action_feature": feature_influences_action_feature,
            "features_to_derive": features_to_derive,
            "filter_fanout_values": filter_fanout_values,
            "forecast_window_length": forecast_window_length,
            "goal_dependent_features": goal_dependent_features,
            "goal_features_map": goal_features_map,
            "num_robust_accuracy_contributions_permutation_samples": num_robust_accuracy_contributions_permutation_samples,  # noqa: E501
            "num_robust_accuracy_contributions_samples": num_robust_accuracy_contributions_samples,
            "num_robust_prediction_contributions_samples_per_case": num_robust_prediction_contributions_samples_per_case,  # noqa: E501
            "num_robust_prediction_contributions_samples": num_robust_prediction_contributions_samples,
            "num_robust_residual_samples": num_robust_residual_samples,
            "num_samples": num_samples,
            "prediction_stats_action_feature": prediction_stats_action_feature,
            "sample_with_replacement": sample_with_replacement,
            "sub_model_size": sub_model_size,
            "task_id": task_id,
            "use_case_weights": use_case_weights,
            "value_robust_contributions_action_feature": value_robust_contributions_action_feature,
            "value_robust_contributions_buckets": value_robust_contributions_buckets,
            "value_robust_contributions_features": value_robust_contributions_features,
            "value_robust_contributions_min_cases": value_robust_contributions_min_cases,
            "value_robust_contributions_min_samples": value_robust_contributions_min_samples,
            "value_robust_contributions_num_buckets": value_robust_contributions_num_buckets,
            "weight_feature": weight_feature,
        })
        if stats is None:
            stats = dict()

        elif "confusion_matrix" in stats:
            stats["confusion_matrix"] = internals.update_confusion_matrix(stats["confusion_matrix"],
                                                                          feature_attributes)

        self._auto_persist_trainee(trainee_id)
        return stats

    @auto_progress("React group", indeterminate=True)
    def react_group(
        self,
        trainee_id: str,
        *,
        action_features: Collection[str] | None = None,
        case_indices: Collection[CaseIndices] | None = None,
        conditions: list[Mapping] | None = None,
        context_features: Collection[str] | None = None,
        details: Mapping[str, bool] | None = None,
        distance_contributions: bool = False,
        familiarity_conviction_addition: bool = False,
        familiarity_conviction_removal: bool = False,
        features: Collection[str] | None = None,
        filter_fanout_values: bool = False,
        group_id_features: Collection[str] | None = None,
        isolation_distance_contributions: bool = False,
        kl_divergence_addition: bool = False,
        kl_divergence_removal: bool = False,
        new_cases: TabularData3D | None = None,
        p_value_of_addition: bool = False,
        p_value_of_removal: bool = False,
        residual_contributions: bool = False,
        similarity_conviction: bool = False,
        task_id: str | None = None,
        use_case_weights: bool | None = None,
        weight_feature: str | None = None,
    ) -> GroupReaction:
        """
        Compute specified data for groups of cases.

        Parameters
        ----------
        trainee_id : str
            The trainee id.

        action_features : list of str, optional
            A list of features whose values should be predicted for
            each group. Each group of cases gets a single action value for each
            feature. Predictions are made holding out the rest of the group.
        case_indices : list of lists of lists of tuples of {str, int}, optional
            A list of lists of case indices tuples containing the session ID and
            the session training indices that uniquely identify trained cases.
            Each sublist defines a set of trained cases to react to. Only one of
            ``case_indices``, ``conditions``, or ``new_cases`` may be specified.
        conditions : list of Mapping, optional
            A list of mappings that define conditions which will select sets of
            trained cases to react to. Only one of ``case_indices``,
            ``conditions``, or ``new_cases`` may be specified.

            Each condition mapping will select trained cases that meet all the
            provided conditions.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.
        context_features : Collection of str, optional
            List of features names to use as contexts in queries. If unspecified,
            the default is all trained features when using trained cases and
            all given features and their derived features when using new_cases.
        details : dict of str to bool, optional
            Ignored if action features are not specified.
            If details are specified, the response will contain the requested
            explanation data along with the group reaction. Below are the valid keys
            and data types for the different details.

            - influential_cases : bool, optional
                If true, returns the cases influential to the prediction of the
                action values for each group.
            - categorical_action_probabilities : bool, optional
                If true, returns the categorical action probabilities for the
                nominal action features for each group.
            - feature_full_residuals : bool, optional
                If true, returns the full residuals of the action features
                predicted for each group.
        distance_contributions : bool, default False
            Calculate and output the average distance contribution for each group
            without holding out the rest of the group. Each case is only held out
            of its own query.
        familiarity_conviction_addition : bool, default False
            Calculate and output familiarity conviction of adding the
            specified cases.
        familiarity_conviction_removal : bool, default False
            Calculate and output familiarity conviction of removing
            the specified cases.
        features : Collection of str, optional
            The feature names to consider while calculating convictions.
        filter_fanout_values : bool, default False
            When true, predictions of fanout features will be made while
            holding out other cases that have the same fanned out values
            duplicated. Only used when predicting the given ``action_features``.
        group_id_features : Collection of str, optional
            List of feature names whose values identify trained cases that
            belong to the same group as the given ``new_cases``. These trained
            cases are held out along with the group, but only in computations
            that hold out the group: ``isolation_distance_contributions``,
            ``residual_contributions``, ``similarity_conviction``, and
            predictions of ``action_features``. They are not held out for
            ``distance_contributions``. Each group is assumed to have a single
            value for each of these features. Ignored if ``new_cases`` is not
            specified.
        isolation_distance_contributions : bool, default False
            Calculate and output the average distance contribution for each group
            holding out the rest of the group.
        kl_divergence_addition : bool, default False
            Calculate and output KL divergence of adding the
            specified cases.
        kl_divergence_removal : bool, default False
            Calculate and output KL divergence of removing the
            specified cases.
        new_cases : list of list of list of object or list of DataFrame, optional
            Specify a **set** using a list of cases to compute the conviction of
            groups of cases as shown in the following example. If given as a list,
            feature values in each list representing a case should be ordered
            following the order of feature names given to the "features"
            parameter. Only one of ``case_indices``, ``conditions``, or
            ``new_cases`` may be specified.

            When using a time-series Trainee, derived feature values will be
            computed for the given data for each group if no derived feature
            values are given.

            >>> [ [[1, 2, 3], [4, 5, 6], [7, 8, 9]], # Group 1
            >>>   [[1, 2, 3]] ] # Group 2
        p_value_of_addition : bool, default False
            If true will output p value of addition.
        p_value_of_removal : bool, default False
            If true will output p value of removal.
        residual_contributions : bool, default False
            Calculate and output mean residual contribution for each group's cases
            holding out the rest of the group.
        similarity_conviction : bool, default False
            If true will output the mean similarity conviction of the group's
            cases holding out the rest of the group.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            `weight_feature` weight. If unspecified, case weights
            will be used if the Trainee has them.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.

        Returns
        -------
        dict
            The react group response.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        feature_attributes = self.resolve_feature_attributes(trainee_id)
        serialized_cases = None

        if new_cases is not None:
            if util.num_list_dimensions(new_cases) != 3:
                raise ValueError(
                    "Improper shape of `new_cases` values passed. "
                    "`new_cases` must be a 3d list of object.")

            serialized_cases = []
            for group in new_cases:
                if features is None:
                    features = internals.get_features_from_data(group, data_parameter="new_cases")
                serialized_cases.append(serialize_cases(group, features, feature_attributes,
                                                        tokenizer=self._tokenizer))

            if (
                features is None
                or not isinstance(serialized_cases[0][0], Sized)
                or len(features) != len(serialized_cases[0][0])
            ):
                raise HowsoError(
                    "The number of provided values in `new_cases` "
                    "does not match the number of features in "
                    "`features`."
                )

        if self.configuration.verbose:
            print(f"Reacting to a set of cases on Trainee with id: {trainee_id}")
        result = self.execute(trainee_id, "react_group", {
            "action_features": action_features,
            "case_indices": case_indices,
            "conditions": conditions,
            "context_features": context_features,
            "details": details,
            "distance_contributions": distance_contributions,
            "residual_contributions": residual_contributions,
            "familiarity_conviction_addition": familiarity_conviction_addition,
            "familiarity_conviction_removal": familiarity_conviction_removal,
            "features": features,
            "filter_fanout_values": filter_fanout_values,
            "group_id_features": group_id_features,
            "isolation_distance_contributions": isolation_distance_contributions,
            "kl_divergence_addition": kl_divergence_addition,
            "kl_divergence_removal": kl_divergence_removal,
            "new_cases": serialized_cases,
            "p_value_of_addition": p_value_of_addition,
            "p_value_of_removal": p_value_of_removal,
            "similarity_conviction": similarity_conviction,
            "task_id": task_id,
            "use_case_weights": use_case_weights,
            "weight_feature": weight_feature,
        })
        if result is None:
            result = dict()
        return GroupReaction(result, feature_attributes, tokenizer=self._tokenizer)

    def evaluate(
        self,
        trainee_id: str,
        features_to_code_map: Mapping[str, str],
        *,
        aggregation_code: str | None = None
    ) -> Evaluation:
        r"""
        Evaluate custom code on feature values of all cases in the trainee.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee.
        features_to_code_map : Mapping of str to str
            A dictionary with feature name keys and custom Amalgam code string values.

            The custom code can use "(call value {feature \"feature name\"})"
            to reference the value of that feature for each case.
        aggregation_code : str, optional
            A string of custom Amalgam code that can access the list of values
            derived form the custom code in features_to_code_map.
            The custom code can use "(call value {feature \"feature name\"})"
            to reference the list of values derived from using the custom code
            in features_to_code_map.

        Returns
        -------
        dict
            A dictionary with keys: 'evaluated' and 'aggregated'

            'evaluated' is a dictionary with feature name
            keys and lists of values derived from the features_to_code_map
            custom code.

            'aggregated' is None if no aggregation_code is given, it otherwise
            holds the output of the custom 'aggregation_code'
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Evaluating on Trainee with id: {trainee_id}")
        return self.execute(trainee_id, "evaluate", {
            "aggregation_code": aggregation_code,
            "features_to_code_map": features_to_code_map,
        })

    @auto_progress("Analyze", indeterminate=True)
    def analyze(
        self,
        trainee_id: str,
        context_features: Collection[str] | None = None,
        action_features: Collection[str] | None = None,
        *,
        analysis_sub_model_size: int | None = None,
        convergence_min_size: int | None = None,
        convergence_samples_growth_rate: float | None = None,
        convergence_threshold: float | None = None,
        dt_values: Collection[float] | None = None,
        inverse_residuals_as_weights: bool | None = None,
        k_folds: int | None = None,
        k_values: Collection[int | Collection[int | float]] | None = None,
        num_analysis_samples: int | None = None,
        num_deviation_samples: int | None = None,
        num_feature_probability_samples: int | None = None,
        p_values: Collection[float] | None = None,
        rand_seed: int | str | None = None,
        rebalance_features: Collection[str] | None = None,
        reduce_only: bool = False,
        targeted_model: TargetedModel | None = None,
        task_id: str | None = None,
        use_case_weights: bool | None = None,
        use_deviations: bool | None = None,
        use_sdm: bool = True,
        weight_feature: str | None = None,
        **kwargs
    ):
        r"""
        Analyzes a Trainee.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee.
        context_features : Collection of str, optional
            The context features to analyze for.
        action_features : Collection of str, optional
            The action features to analyze for.
        analysis_sub_model_size : int or Node, optional
            Number of samples to use for analysis. The rest will be randomly
            held-out and not included in calculations.
        convergence_min_size: int, optional
            The minimum size of the first batch of cases used when dynamically
            sampling robust residuals used to determine feature probabilities.
            Defaults to 5000 when unspecified.
        convergence_samples_growth_rate: float, optional
            Rate of increasing the size of each subsequent sample used to
            dynamically limit the total number of samples used to determine
            feature probabilities. Defaults to 1.05 when unspecified,
            increasing samples by 5% until the delta between residuals is less
            than ``convergence_threshold``.
        convergence_threshold: float, optional
            Percent threshold used to dynamically limit the number of
            samples used to determine feature probabilities.
            Defaults to 0.005 (0.5%) when unspecified. When set to 0 will use
            all ``num_feature_probability_samples`` instead of converging.
        dt_values : Collection of float, optional
            The dt value data parameters to analyze with.
        inverse_residuals_as_weights : bool, default is False
            When True, will compute and use inverse of residuals as
            feature weights.
        k_folds : int, default 6
            The number of cross validation folds to do. A value of 1 does
            hold-one-out instead of k-fold.
        k_values : Collection of int or collection of int or float, optional
            The values for k (number of cases making up the local space) to
            grid search during analysis. If a value is a list of values,
            treats that inner list as a tuple of: influence cutoff percentage,
            minimum K, maximum K and extra K.
        num_analysis_samples : int, optional
            If the dataset size to too large, analyze on (randomly sampled)
            subset of data. The `num_analysis_samples` specifies the number of
            samples used for grid search for the targeted flow. Only applies
            for k_folds = 1. Defaults to 1000 if unspecified.
        num_deviation_samples : int, optional
            The number of samples used to approximate deviations and residuals for
            both targetless and targeted flows. Defaults to 1000 if unspecified.
        num_feature_probability_samples : int, optional
            Number of samples to use to compute feature probabilities, only
            applies to targetless flow. Defaults to the number of features
            multiplied by :math:`10000 \\cdot \\left(1 - \\frac{1}{e}\\right)`.
        p_values : Collection of float, optional
            The p value data parameters to analyze with.
        rand_seed : int or str, optional
            A random seed to use for analysis, making the results reproducible.
            When unspecified, the Trainee's current random state is used.
        rebalance_features : Collection[str], optional
            The list of features whose values to use to rebalance case
            weighting of the data and to store into weight_feature.
        reduce_only: bool, default False
            When true, used by reduce_data flow to simplify analyze flow by
            skipping computation of feature weights.
        targeted_model : {"omni_targeted", "single_targeted", "targetless"}, optional
            Type of data parameters targeting.
            Valid options include:

                - **single_targeted**: Analyze data parameters for the
                  specified action_features.
                - **omni_targeted**: Analyze data parameters for each context
                  feature as an action feature, ignores action_features
                  parameter.
                - **targetless**: Analyze data parameters for all context
                  features as possible action features, ignores
                  action_features parameter.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            `weight_feature` weight. If unspecified, case weights
            will be used if the Trainee has them.
        use_deviations : bool, optional
            When True, uses deviations for LK metric in queries.
        use_sdm : bool, default True,
            When True, Howso Engine will compute and use a sparse deviation
            matrix (SDM) for each nominal feature in all similarity queries.
            Enabling SDM will typically incur a small to moderate penalty on
            speed when using nominal features in inference in exchange for
            yielding higher quality inference. The magnitude of the changes are
            dependent on relationships among the data and the task at hand.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.
        kwargs
            Additional experimental analyze parameters.
        """
        trainee_id = self._resolve_trainee(trainee_id).id

        util.validate_list_shape(context_features, 1, "context_features", "str")
        util.validate_list_shape(action_features, 1, "action_features", "str")
        util.validate_list_shape(rebalance_features, 1, "rebalance_features", "str")
        util.validate_list_shape(p_values, 1, "p_values", "int")
        util.validate_list_shape(dt_values, 1, "dt_values", "float")

        if targeted_model not in ["single_targeted", "omni_targeted", "targetless", None]:
            raise ValueError(
                f'Invalid value "{targeted_model}" for targeted_model. '
                'Valid values include single_targeted, omni_targeted, '
                'and targetless.')

        analyze_params = dict(
            action_features=action_features,
            analysis_sub_model_size=analysis_sub_model_size,
            context_features=context_features,
            convergence_min_size=convergence_min_size,
            convergence_samples_growth_rate=convergence_samples_growth_rate,
            convergence_threshold=convergence_threshold,
            dt_values=dt_values,
            inverse_residuals_as_weights=inverse_residuals_as_weights,
            k_folds=k_folds,
            k_values=k_values,
            num_analysis_samples=num_analysis_samples,
            num_deviation_samples=num_deviation_samples,
            num_feature_probability_samples=num_feature_probability_samples,
            p_values=p_values,
            rand_seed=rand_seed,
            rebalance_features=rebalance_features,
            reduce_only=reduce_only,
            targeted_model=targeted_model,
            task_id=task_id,
            use_case_weights=use_case_weights,
            use_deviations=use_deviations,
            use_sdm=use_sdm,
            weight_feature=weight_feature,
        )

        # Add experimental options
        analyze_params.update(kwargs)

        if kwargs:
            warn_params = ", ".join(kwargs)
            warnings.warn(
                "The following parameter(s) are not officially supported by `analyze` and "
                f"may or may not have an effect: {warn_params}",
                UnsupportedArgumentWarning)

        if self.configuration.verbose:
            print(f"Analyzing Trainee with id: {trainee_id}")
            print("Analyzing Trainee with parameters: " + str({
                k: v for k, v in analyze_params.items() if v is not None
            }))

        self.execute(trainee_id, "analyze", analyze_params)
        self._auto_persist_trainee(trainee_id)

    def auto_analyze(self, trainee_id: str):
        """
        Auto-analyze the Trainee model.

        Re-uses all parameters from the previous analyze or
        set_auto_analyze_params call. If analyze or set_auto_analyze_params
        has not been previously called, auto_analyze will default to a robust
        and versatile analysis.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to auto-analyze.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Auto-analyzing Trainee with id: {trainee_id}")

        self.execute(trainee_id, "auto_analyze", {})
        self._auto_persist_trainee(trainee_id)
        if self.is_tracing_enabled(trainee_id):
            # When trace is enabled, output the auto-analyzed parameters into the trace file
            self.execute(trainee_id, "get_params", {})

    def set_auto_analyze_params(
        self,
        trainee_id: str,
        auto_analyze_enabled: bool = False,
        analyze_threshold: int | None = None,
        *,
        action_features: Collection[str] | None = None,
        analysis_sub_model_size: int | None = None,
        analyze_growth_factor: float | None = None,
        context_features: Collection[str] | None = None,
        convergence_min_size: int | None = None,
        convergence_samples_growth_rate: float | None = None,
        convergence_threshold: float | None = None,
        dt_values: Collection[float] | None = None,
        inverse_residuals_as_weights: bool | None = None,
        k_folds: int | None = None,
        k_values: Collection[int | Collection[int | float]] | None = None,
        num_analysis_samples: int | None = None,
        num_deviation_samples: int | None = None,
        num_feature_probability_samples: int | None = None,
        p_values: Collection[float] | None = None,
        rebalance_features: Collection[str] | None = None,
        reduce_only: bool = False,
        targeted_model: TargetedModel | None = None,
        use_case_weights: bool | None = None,
        use_deviations: bool | None = None,
        use_sdm: bool = True,
        weight_feature: str | None = None,
        **kwargs
    ):
        r"""
        Set Trainee parameters for auto analysis.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to set auto analysis parameters for.
        auto_analyze_enabled : bool, default False
            When True, the :func:`train` method will trigger an analyze when
            it's time for the model to be analyzed again.
        analyze_threshold : int, optional
            The threshold for the number of cases at which the model should be
            re-analyzed.
        action_features : Collection of str, optional
            The action features to analyze for.
        analysis_sub_model_size : int, optional
            Number of samples to use for analysis. The rest will be
            randomly held-out and not included in calculations.
        analyze_growth_factor : float, optional
            The factor by which to increase the analyze threshold every time
            the model grows to the current threshold size.
        context_features : Collection of str, optional
            The context features to analyze for.
        convergence_min_size: int, optional
            The minimum size of the first batch of cases used when dynamically
            sampling robust residuals used to determine feature probabilities.
            Defaults to 5000 when unspecified.
        convergence_samples_growth_rate: float, optional
            Rate of increasing the size of each subsequent sample used to
            dynamically limit the total number of samples used to determine
            feature probabilities. Defaults to 1.05 when unspecified,
            increasing samples by 5% until the delta between residuals is less
            than ``convergence_threshold``.
        convergence_threshold: float, optional
            Percent threshold used to dynamically limit the number of
            samples used to determine feature probabilities.
            Defaults to 0.005 (0.5%) when unspecified. When set to 0 will use
            all ``num_feature_probability_samples`` instead of converging.
        dt_values : Collection of float, optional
            The dt value hyperparameters to analyze with.
        inverse_residuals_as_weights : bool, optional
            When True, will compute and use inverse of residuals as feature
            weights.
        k_folds : int, optional
            The number of cross validation folds to do. A value of 1 does
            hold-one-out instead of k-fold.
        dt_values : Collection of float, optional
            The dt value data parameters to analyze with.
        k_values : Collection of int or collection of int or float, optional
            The values for k (number of cases making up the local space) to
            grid search during analysis. If a value is a list of values,
            treats that inner list as a tuple of: influence cutoff percentage,
            minimum K, maximum K and extra K.
        num_analysis_samples : int, optional
            If the dataset size to too large, analyze on (randomly sampled)
            subset of data. The `num_analysis_samples` specifies the number of
            samples used for grid search for the targeted flow. Only applies
            for k_folds = 1. defaults to 1000.
        num_deviation_samples : int, optional
            The number of samples used to approximate deviations and residuals for
            both targetless and targeted flows. Defaults to 1000 if unspecified.
        num_feature_probability_samples : int, optional
            Number of samples to use to compute feature probabilities, only
            applies to targetless flow. Defaults to the number of features
            multiplied by :math:`10000 \\cdot \\left(1 - \\frac{1}{e}\\right)`.
        p_values : Collection of float, optional
            The p value data parameters to analyze with.
        rebalance_features : Collection[str], optional
            The list of features whose values to use to rebalance case
            weighting of the data and to store into weight_feature.
        reduce_only: bool, default False
            When true, used by reduce_data flow to simplify analyze flow by
            skipping computation of feature weights.
        targeted_model : Literal["omni_targeted", "single_targeted", "targetless"], optional
            Type of data parameters targeting.
            Valid options include:

                - **single_targeted**: Analyze data parameters for the
                  specified action_features.
                - **omni_targeted**: Analyze data parameters for each context
                  feature as an action feature, ignores action_features
                  parameter.
                - **targetless**: Analyze data parameters for all context
                  features as possible action features, ignores
                  action_features parameter.
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            `weight_feature` weight. If unspecified, case weights
            will be used if the Trainee has them.
        use_deviations : bool, optional
            When True, uses deviations for LK metric in queries.
        use_sdm : bool, default True,
            When True, Howso Engine will compute and use a sparse deviation
            matrix (SDM) for each nominal feature in all similarity queries.
            Enabling SDM will typically incur a small to moderate penalty on
            speed when using nominal features in inference in exchange for
            yielding higher quality inference. The magnitude of the changes are
            dependent on relationships among the data and the task at hand.
        weight_feature : str
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.
        kwargs : dict, optional
            Parameters specific for analyze() may be passed in via kwargs, and
            will be cached and used during future auto-analysis.
        """
        trainee_id = self._resolve_trainee(trainee_id).id

        if "targeted_model" in kwargs:
            targeted_model = kwargs["targeted_model"]
            if targeted_model not in ["single_targeted", "omni_targeted", "targetless"]:
                raise ValueError(
                    f'Invalid value "{targeted_model}" for targeted_model. '
                    'Valid values include single_targeted, omni_targeted, '
                    'and targetless.')

        # Collect valid parameters
        if kwargs:
            warn_params = ", ".join(kwargs)
            warnings.warn(
                f"The following parameter(s) are not officially supported by `auto_analyze` and "
                f"may or may not have an effect: {warn_params}",
                UnsupportedArgumentWarning)

        if self.configuration.verbose:
            print(f"Setting auto analyze parameters for Trainee with id: {trainee_id}")

        self.execute(trainee_id, "set_auto_analyze_params", {
            "action_features": action_features,
            "analysis_sub_model_size": analysis_sub_model_size,
            "analyze_growth_factor": analyze_growth_factor,
            "analyze_threshold": analyze_threshold,
            "auto_analyze_enabled": auto_analyze_enabled,
            "context_features": context_features,
            "convergence_min_size": convergence_min_size,
            "convergence_samples_growth_rate": convergence_samples_growth_rate,
            "convergence_threshold": convergence_threshold,
            "dt_values": dt_values,
            "inverse_residuals_as_weights": inverse_residuals_as_weights,
            "k_folds": k_folds,
            "k_values": k_values,
            "num_analysis_samples": num_analysis_samples,
            "num_deviation_samples": num_deviation_samples,
            "num_feature_probability_samples": num_feature_probability_samples,
            "p_values": p_values,
            "rebalance_features": rebalance_features,
            "reduce_only": reduce_only,
            "targeted_model": targeted_model,
            "use_case_weights": use_case_weights,
            "use_deviations": use_deviations,
            "use_sdm": use_sdm,
            "weight_feature": weight_feature,
            **kwargs,
        })
        self._auto_persist_trainee(trainee_id)

    def get_rebuild_recommendation(
        self,
        trainee_id: str,
        new_feature_attributes: Mapping[str, Mapping] | None = None,
        new_auto_analyze_params: dict | None = None,
        new_auto_ablation_params: dict | None = None,
    ) -> dict[str, Any]:
        """
        Get a recommendation for rebuilding a Trainee with new parameters.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee.
        new_feature_attributes : Mapping of str to Mapping, optional
            A dict of dicts of feature attributes to consider for the rebuild.
            Each key is the feature name and each value is a dict of
            feature-specific parameters.

            Example::

                {
                    "length": { "type" : "continuous", "decimal_places": 1 },
                    "width": { "type" : "continuous", "significant_digits": 4 },
                    "degrees": { "type" : "continuous", "cycle_length": 360 },
                    "class": { "type" : "nominal" }
                }

        new_auto_analyze_params : dict, optional
            Auto-analyze parameters to consider for the rebuild.
        new_auto_ablation_params : dict, optional
            Auto-ablation parameters to consider for the rebuild.

        Returns
        -------
        dict
            A dictionary with the following keys:

            - ``rebuild`` : bool - Whether the Trainee should be rebuilt.
            - ``analyze`` : bool - Whether the Trainee should be re-analyzed.
            - ``feature_attributes_changes`` : dict - Changes to feature attributes.
            - ``auto_analyze_param_changes`` : dict - Changes to auto-analyze parameters.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Getting rebuild recommendation for Trainee with id: {trainee_id}")
        params: dict[str, Any] = {}
        if new_auto_ablation_params is not None:
            params["new_auto_ablation_params"] = new_auto_ablation_params
        if new_auto_analyze_params is not None:
            params["new_auto_analyze_params"] = new_auto_analyze_params
        if new_feature_attributes is not None:
            params["new_feature_attributes"] = internals.preprocess_feature_attributes(new_feature_attributes)
        return self.execute(trainee_id, "get_rebuild_recommendation", params)

    def get_distillation_params(self, trainee_id: str) -> dict[str, Any]:
        """
        Get the data distillation parameters set by :meth:`set_distillation_params`.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to get data distillation parameters for.

        Returns
        -------
        dict
            The data distillation parameters.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        return self.execute(trainee_id, "get_distillation_params", {})

    def set_distillation_params(
        self,
        trainee_id: str,
        auto_ablation_enabled: bool = False,
        *,
        ablated_cases_distribution_batch_size: int = 100,
        abs_threshold_map: AblationThresholdMap | None = None,
        auto_ablation_influence_weight_entropy_threshold: float = 0.15,
        auto_ablation_weight_feature: str = ".case_weight",
        batch_size: int = 2_000,
        conviction_lower_threshold: float | None = None,
        conviction_upper_threshold: float | None = None,
        delta_threshold_map: AblationThresholdMap | None = None,
        exact_prediction_features: Collection[str] | None = None,
        influence_weight_entropy_sample_size: int = 2_000,
        max_num_cases: int = 200_000,
        min_case_weight: float = 0.05,
        min_num_cases: int = 10_000,
        reduce_max_cases: int = 50_000,
        reservoir_size: int = 10_000,
        rel_threshold_map: AblationThresholdMap | None = None,
        relative_prediction_threshold_map: Mapping[str, float] | None = None,
        residual_prediction_features: Collection[str] | None = None,
        tolerance_prediction_threshold_map: Mapping[str, tuple[float, float]] | None = None,
        **kwargs
    ):
        """
        Set the data distillation parameters, which control auto-ablation and data reduction.

        .. note::
            All data distillation endpoints, including :meth:`set_distillation_params`, are experimental
            and may have their API changed without deprecation.

        .. seealso::
            The param ``auto_ablation_weight_feature`` that is
            set using this endpoint is used as default by :meth:`reduce_data`.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to set data distillation parameters for.
        auto_ablation_enabled : bool, default False
            When True, the :meth:`train` method will ablate cases that meet the set criteria.
        ablated_cases_distribution_batch_size: int, default 100
            Number of cases in a batch to distribute ablated cases' influence weights.
        abs_threshold_map : AblationThresholdMap, optional
            A map of measure names (any of the prediction stats, except for ``confusion_matrix``)
            to a map of feature names to threshold value. Absolute thresholds will cause ablation
            to stop when any of the measure values for any of the features for which a threshold
            is defined go above the threshold (in the case of rmse and mae) or below the threshold
            (otherwise).
        auto_ablation_influence_weight_entropy_threshold : float, default 0.15
            The influence weight entropy quantile that a case must be beneath in order to be trained.
        auto_ablation_weight_feature : str, default ".case_weight"
            The weight feature that should be accumulated to when cases are ablated.
        batch_size: number, default 2,000
            Number of cases in a batch to consider for ablation prior to training and
            to recompute influence weight entropy.
        conviction_lower_threshold : Optional[float], optional
            The conviction value above which cases will be ablated.
        conviction_upper_threshold : Optional[float], optional
            The conviction value below which cases will be ablated.
        delta_threshold_map : AblationThresholdMap, optional
            A map of measure names (any of the prediction stats, except for ``confusion_matrix``)
            to a map of feature names to threshold value. Absolute thresholds will cause ablation
            to stop when any of the measure values for any of the features for which a threshold
            is defined go above the threshold (in the case of rmse and mae) or below the threshold
            (otherwise).
        exact_prediction_features : Optional[List[str]], optional
            For each of the features specified, will ablate a case if the prediction matches exactly.
        influence_weight_entropy_sample_size : int, default 2,000
            Maximum number of cases to sample without replacement for computing the influence
            weight entropy threshold.
        max_num_cases: int, default 200,000
            The threshold of the maximum number of cases at which the model should auto-reduce
        min_case_weight : float, default 0.05
            The minimum weight a case must hold to be kept in the Trainee. Cases with a weight
            less than this threshold will be removed when data reduction is triggered.
        min_num_cases : int, default 10,000
            The threshold of the minimum number of cases at which the model should auto-ablate. This is also
            the minimum number of cases that may remain after data reduction.
        reduce_max_cases: int, default 50,000
            The maximum number of cases that may remain after a call to reduce_data.
        reservoir_size: int, default 10,000
            The number of cases stored in the reservoir, which is used for marginal statistics on a
            reduced Trainee. 0 means no reservoir.
        rel_threshold_map : AblationThresholdMap, optional
            A map of measure names (any of the prediction stats, except for ``confusion_matrix``)
            to a map of feature names to threshold value. Absolute thresholds will cause ablation
            to stop when any of the measure values for any of the features for which a threshold
            is defined go above the threshold (in the case of rmse and mae) or below the threshold
            (otherwise).
        relative_prediction_threshold_map : Optional[dict[str, float]], optional
            For each of the features specified, will ablate a case if
            abs(prediction - case value) / prediction <= relative threshold
        residual_prediction_features : Optional[List[str]], optional
            For each of the features specified, will ablate a case if
            abs(prediction - case value) / prediction <= feature residual.
        tolerance_prediction_threshold_map : Optional[dict[str, tuple[float, float]]], optional
            For each of the features specified, will ablate a case if the prediction >= (case value - MIN)
            and the prediction <= (case value + MAX).
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        params = dict(
            ablated_cases_distribution_batch_size=ablated_cases_distribution_batch_size,
            abs_threshold_map=abs_threshold_map,
            auto_ablation_enabled=auto_ablation_enabled,
            auto_ablation_influence_weight_entropy_threshold=auto_ablation_influence_weight_entropy_threshold,
            auto_ablation_weight_feature=auto_ablation_weight_feature,
            batch_size=batch_size,
            conviction_lower_threshold=conviction_lower_threshold,
            conviction_upper_threshold=conviction_upper_threshold,
            delta_threshold_map=delta_threshold_map,
            exact_prediction_features=exact_prediction_features,
            influence_weight_entropy_sample_size=influence_weight_entropy_sample_size,
            max_num_cases=max_num_cases,
            min_case_weight=min_case_weight,
            min_num_cases=min_num_cases,
            reduce_max_cases=reduce_max_cases,
            reservoir_size=reservoir_size,
            rel_threshold_map=rel_threshold_map,
            relative_prediction_threshold_map=relative_prediction_threshold_map,
            residual_prediction_features=residual_prediction_features,
            tolerance_prediction_threshold_map=tolerance_prediction_threshold_map,
        )
        params.update(kwargs)
        if kwargs:
            warn_params = ", ".join(kwargs)
            warnings.warn(
                f"The following parameter(s) are not officially supported by `set_distillation_params` and "
                f"may or may not have an effect: {warn_params}",
                UnsupportedArgumentWarning)
        if self.configuration.verbose:
            print(f"Setting data distillation parameters for Trainee with id: {trainee_id}")
        self.execute(trainee_id, "set_distillation_params", params)

    def get_hierarchy_params(self, trainee_id: str) -> dict[str, Any]:
        """
        Get the hierarchy parameters set by :meth:`set_hierarchy_params`.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to get hierarchy parameters for.

        Returns
        -------
        dict
            The hierarchy parameters.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        return self.execute(trainee_id, "get_hierarchy_params", {})

    def set_hierarchy_params(
        self,
        trainee_id: str,
        auto_hierarchy_enabled: bool = False,
        *,
        max_breadth: int = 10,
        max_depth: int = 5,
        min_cluster_cases: int = 500,
        min_cluster_mass_ratio: float = 0.05,
        **kwargs,
    ):
        """
        Set the parameters that control automatic hierarchy creation.

        .. note::
            All hierarchy endpoints, including :meth:`set_hierarchy_params`, are experimental and
            may have their API changed without deprecation.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to set hierarchy parameters for.
        auto_hierarchy_enabled : bool, default False
            When True, a Trainee that reaches the ``max_num_cases`` set by
            :meth:`set_distillation_params` reduces its data and then clusters itself, training each
            cluster into a subtrainee.
        max_breadth : int, default 10
            The maximum number of subtrainees allowed at each level of the hierarchy. Must be at
            least 2. When clustering produces more clusters than this, the cases of the smallest
            clusters are redistributed into the larger ones.
        max_depth : int, default 5
            The maximum number of levels of subtrainees allowed in the hierarchy. Must be at least
            1. Once this depth is reached no more subtrainees are created, and cases trained into a
            full subtrainee may be removed by data reduction.
        min_cluster_cases : int, default 500
            The smallest number of cases allowed in a cluster that becomes a subtrainee. Must be
            greater than 0. The smallest cluster size is the larger of this and the size implied by
            ``min_cluster_mass_ratio``.
        min_cluster_mass_ratio : float, default 0.05
            The smallest ratio of a cluster's case mass to the Trainee's total case mass allowed in a
            cluster that becomes a subtrainee. Must be greater than 0. In an unweighted Trainee each
            case has a mass of 1, so this is the fraction of the Trainee's cases.
        **kwargs : dict, optional
            Additional hierarchy parameters to pass to the engine.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        params = dict(
            auto_hierarchy_enabled=auto_hierarchy_enabled,
            max_breadth=max_breadth,
            max_depth=max_depth,
            min_cluster_cases=min_cluster_cases,
            min_cluster_mass_ratio=min_cluster_mass_ratio,
        )
        params.update(kwargs)
        if kwargs:
            warn_params = ", ".join(kwargs)
            warnings.warn(
                f"The following parameter(s) are not officially supported by `set_hierarchy_params` and "
                f"may or may not have an effect: {warn_params}",
                UnsupportedArgumentWarning)
        if self.configuration.verbose:
            print(f"Setting hierarchy parameters for Trainee with id: {trainee_id}")
        self.execute(trainee_id, "set_hierarchy_params", params)

    @auto_progress("Reduce data")
    def reduce_data(
        self,
        trainee_id: str,
        features: Collection[str] | None = None,
        distribute_weight_feature: str | None = None,
        reduce_max_cases: int | None = None,
        skip_auto_analyze: bool = False,
        task_id: str | None = None,
        **kwargs,
    ) -> dict:
        """
        Smartly reduce the amount of trained cases while accumulating case weights.

        .. note::
            All data distillation endpoints, including :meth:`reduce_data`, are experimental and may
            have their API changed without deprecation.

        .. seealso::
            The default ``distribute_weight_feature`` and ``reduce_max_cases`` are
            pulled from the data distillation parameters, which can be set or retrieved with
            :meth:`set_distillation_params` and :meth:`get_distillation_params`, respectively.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee for which to reduce data.
        features : Collection of str, optional
            The features which should be used to determine which cases to remove. This defaults to all of
            the trained features (excluding internal features).
        distribute_weight_feature : str, optional
            The name of the weight feature to accumulate case weights to as cases are removed. This
            defaults to the value of ``auto_ablation_weight_feature`` from :meth:`set_distillation_params`,
            which defaults to ".case_weight".
        reduce_max_cases : int, optional
            The maximum number of cases that may remain after a call to reduce_data.
            Defaults to the value stored within the Trainee via :meth:`set_distillation_params`,
            which defaults to 50,000.
        skip_auto_analyze : bool, default False
            Whether to skip auto-analyzing as cases are removed.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.

        Returns
        -------
        dict
            A dictionary for reporting experimental outputs of reduce data. Currently, the default
            non-experimental output is an empty dictionary.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        params = dict(
            distribute_weight_feature=distribute_weight_feature,
            features=features,
            reduce_max_cases=reduce_max_cases,
            skip_auto_analyze=skip_auto_analyze,
            task_id=task_id,
        )
        params.update(kwargs)
        if kwargs:
            warn_params = ", ".join(kwargs)
            warnings.warn(
                f"The following parameter(s) are not officially supported by `reduce_data` and "
                f"may or may not have an effect: {warn_params}",
                UnsupportedArgumentWarning)
        if self.configuration.verbose:
            print(f"Reducing data on Trainee with id: {trainee_id}")
        result = self.execute(trainee_id, "reduce_data", params)

        if result is None:
            return dict()

        return result

    def get_cases(
        self,
        trainee_id: str,
        session: str | None = None,
        case_indices: CaseIndices | None = None,
        indicate_imputed: bool = False,
        features: Collection[str] | None = None,
        condition: Mapping | None = None,
        num_cases: int | None = None,
        precision: Literal["exact", "similar"] | None = None,
        sort_by: Collection[SortByFeature] | None = None,
    ) -> Cases:
        """
        Retrieve cases from a model given a Trainee id.

        .. NOTE::
            The order of the cases returned by this method is not guaranteed to
            be the same as the order they were trained. However, the ".session"
            and ".session_training_index" features may be requested, which will
            provide the session id and the numeric index (or order) within that
            session the cases were trained (respectively).

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee retrieve cases from.
        session : str, optional
            The session ID to retrieve cases for, in their trained order.
        case_indices : Sequence of tuple of {str, int}, optional
            Sequence of tuples, of session id and index, where index is the
            original 0-based index of the case as it was trained into the
            session. If specified, returns only these cases and ignores the
            session parameter.
        indicate_imputed : bool, default False
            If set, an additional value will be appended to the cases
            indicating if the case was imputed.
        features : Collection of str, optional
            A list of feature names to return values for in leu of all
            default features.

            Built-in features that are available for retrieval:

                | **.session** - The session id the case was trained under.
                | **.session_training_index** - 0-based original index of the
                  case, ordered by training during the session; is never
                  changed.
        condition : Mapping, optional
            The condition map to select the cases to retrieve that meet all the
            provided conditions.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.

            .. TIP::
                Example 1 - Retrieve all values belonging to `feature_name`::

                    condition = {"feature_name": None}

                Example 2 - Retrieve cases that have the value 10::

                    condition = {"feature_name": 10}

                Example 3 - Retrieve cases that have a value in range [10, 20]::

                    condition = {"feature_name": [10, 20]}

                Example 4 - Retrieve cases that match one of ['a', 'c', 'e']::

                    condition = {"feature_name": ['a', 'c', 'e']}

                Example 5 - Retrieve cases using session name and index::

                    condition = {'.session':'your_session_name',
                                '.session_training_index': 1}

        num_cases : int, default None
            The maximum amount of cases to retrieve. If not specified, the limit
            will be k cases if precision is "similar", or no limit if precision
            is "exact".
        precision : {"exact", "similar}, optional
            The precision to use when retrieving the cases via condition.
            Options are "exact" or "similar". If not provided, "exact" will
            be used.
        sort_by : Collection of SortByFeature, optional
            Feature sorting criteria, in order of precedence, to be applied to the resulting cases.

        Returns
        -------
        dict
            A cases object containing the feature names and cases.

        Examples
        --------
        >>> # Get sorted cases by session
        >>> result = client.get_cases(
        >>>    trainee_id="my-trainee",
        >>>    features=[".session", ".session_training_index", "a", "b"]
        >>> )
        >>> cases = sorted(result["cases"], key=lambda x: (x[0], x[1]))
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if case_indices is not None:
            util.validate_case_indices(case_indices)

        if precision is not None and precision not in self.SUPPORTED_PRECISION_VALUES:
            warnings.warn(self.WARNING_MESSAGES["invalid_precision"].format("precision"))

        util.validate_list_shape(features, 1, "features", "str")

        # Convert session instance to id
        if (
            isinstance(condition, MutableMapping) and
            isinstance(condition.get(".session"), Session)
        ):
            condition[".session"] = condition[".session"].id

        if self.configuration.verbose:
            print(f"Retrieving cases for Trainee with id {trainee_id}.")
        result = self.execute(trainee_id, "get_cases", {
            "case_indices": case_indices,
            "condition": condition,
            "features": features,
            "indicate_imputed": indicate_imputed,
            "num_cases": num_cases,
            "precision": precision,
            "session": session,
            "sort_by": sort_by,
        })
        if result is None:
            result = dict()
        return Cases(
            features=result.get("features") or [],
            cases=result.get("cases") or [],
        )

    def get_extreme_cases(
        self,
        trainee_id: str,
        num: int,
        sort_feature: str,
        features: Collection[str] | None = None
    ) -> Cases:
        """
        Get the extreme cases of a Trainee for the given feature(s).

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee to retrieve extreme cases from.
        num : int
            The number of cases to get.
        sort_feature : str
            The feature name by which extreme cases are sorted by.
        features: Collection of str, optional
            The feature names to use when getting extreme cases.

        Returns
        -------
        dict
            A cases object containing the feature names and extreme cases.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        util.validate_list_shape(features, 1, "features", "str")

        if self.configuration.verbose:
            print(f"Getting extreme cases for trainee with id: {trainee_id}")
        result = self.execute(trainee_id, "get_extreme_cases", {
            "features": features,
            "num": num,
            "sort_feature": sort_feature,
        })
        if result is None:
            result = dict()
        return Cases(
            features=result.get("features") or [],
            cases=result.get("cases") or [],
        )

    def get_num_training_cases(self, trainee_id: str) -> int:
        """
        Return the number of trained cases in the Trainee.

        Parameters
        ----------
        trainee_id : str
            The Id of the Trainee to retrieve the number of training cases from.

        Returns
        -------
        int
            The number of cases in the model
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        ret = self.execute(trainee_id, "get_num_training_cases", {})
        if isinstance(ret, dict):
            return ret.get("count", 0)
        return 0

    def get_trainee_mass(self, trainee_id: str) -> float:
        """
        Return the mass as the total of all the summed up case weights of
        all the cases in the Trainee.

        Parameters
        ----------
        trainee_id : str
            The Id of the Trainee to retrieve the mass from.

        Returns
        -------
        float
            The mass of cases in the trainee
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        ret = self.execute(trainee_id, "get_num_training_cases", {})
        if isinstance(ret, dict):
            return ret.get("mass", 0)
        return 0

    def get_num_lags_needed(
        self,
        trainee_id: str,
        *,
        action_features: t.Optional[Collection[str]] = None,
        context_features: t.Optional[Collection[str]] = None,
    ) -> int:
        """
        Return the number of lagged timesteps recommended for a query with the given features.

        Parameters
        ----------
        trainee_id : str
            The Id of the Trainee to retrieve the number of training cases from.
        action_features : collection of str, optional
            The features that are to be predicted or generated in the desired operation.
        context_features : collection of str, optional
            The features that are to be used as contexts in the desired operation.

        Returns
        -------
        int
            The number of lagged timesteps recommended to give as context
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        ret = self.execute(trainee_id, "get_num_lags_needed", {
            "action_features": action_features,
            "context_features": context_features,
        })
        if isinstance(ret, dict):
            return ret.get("num_lags", 1)
        return 1

    def get_feature_conviction(
        self,
        trainee_id: str,
        *,
        action_features: t.Optional[Collection[str]] = None,
        features: t.Optional[Collection[str]] = None,
        familiarity_conviction_addition: bool = True,
        familiarity_conviction_removal: bool = False,
        use_case_weights: bool | None = None,
        weight_feature: str | None = None
    ) -> dict:
        """
        Get familiarity conviction for features in the model.

        Parameters
        ----------
        trainee_id : str
            The id of the trainee.
        action_features : Collection of str, optional
            A collection of feature names to be treated as action features
            during conviction calculation in order to determine the conviction
            of each feature against the set of action_features. If not
            specified, conviction is computed for each feature against the rest
            of the features as a whole.
        features : Collection of str, optional
            A collection of feature names to calculate convictions. At least 2
            features are required to get familiarity conviction. If not
            specified all features will be used.
        familiarity_conviction_addition : bool, default True
            Calculate and output familiarity conviction of adding the
            specified features in the output.
        familiarity_conviction_removal : bool, default False
            Calculate and output familiarity conviction of removing
            the specified features in the output.
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            `weight_feature` weight. If unspecified, case weights
            will be used if the Trainee has them.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.

        Returns
        -------
        dict
            A dict with familiarity_conviction_addition or
            familiarity_conviction_removal
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        util.validate_list_shape(features, 1, "features", "str")
        util.validate_list_shape(action_features, 1, "action_features", "str")
        if self.configuration.verbose:
            print(f"Getting conviction of features for Trainee with id: {trainee_id}")
        return self.execute(trainee_id, "get_feature_conviction", {
            "action_features": action_features,
            "familiarity_conviction_addition": familiarity_conviction_addition,
            "familiarity_conviction_removal": familiarity_conviction_removal,
            "features": features,
            "use_case_weights": use_case_weights,
            "weight_feature": weight_feature,
        })

    def add_feature(
        self,
        trainee_id: str,
        feature_name: str,
        *,
        case_indices: CaseIndices | None = None,
        condition: Mapping[str, Any] | None = None,
        condition_session: str | None = None,
        default_value: Any | None = None,
        feature_attributes: Mapping[str, Any] | None = None,
        overwrite: bool = False,
        values: Collection[Any] | None = None,
    ):
        """
        Add a feature to the Trainee.

        Updates the accumulated data mass for the Trainee proportional to the
        number of cases modified.

        Parameters
        ----------
        feature_name : str
            The name of the new feature.
        case_indices : Sequence of (str, int), optional
            List of tuples, of session id and index, where index is the
            original 0-based index of the case as it was trained into the
            session.
        condition : map of str -> object, optional
            A condition map where feature values will only be added when
            certain criteria is met.

            If None, the feature will be added to all cases in the model
            and feature metadata will be updated to include it. If specified
            as an empty dict, the feature will still be added to all cases in
            the model but the feature metadata will not be updated.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.

            .. TIP::
                For instance to add the ``feature_value`` only when the
                ``length`` and ``width`` features are equal to 10::

                    condition = {"length": 10, "width": 10}

        condition_session : str or Session, optional
            If specified, ignores the condition and operates on cases for the
            specified session id or Session instance.
        default_value : Any, optional
            A single value to assign to each case for the new feature. Either ``default_value``
            or ``values`` must be specified, but not both.
        feature_attributes : map, optional
            The dict of feature specific attributes for this feature. If
            unspecified and conditions are not specified, will assume feature
            type as 'continuous'.
        overwrite : bool, default False
            If True, the feature will be over-written if it exists.
        values : Sequence of Any, optional
            A sequence of values whose elements are assigned to each case specified with ``case_indices``.
            ``values`` cannot be specified without also specifying ``case_indices`` as a sequence of the same
            length. Either ``default_value`` or ``values`` must be specified, but not both.
        """
        trainee_id = self._resolve_trainee(trainee_id).id

        if not self.active_session:
            raise HowsoError(self.ERROR_MESSAGES["missing_session"], code="missing_session")

        if feature_attributes is not None:
            updated_attributes = internals.preprocess_feature_attributes({feature_name: feature_attributes})
            if updated_attributes is None:
                raise AssertionError("Failed to preprocess feature attributes for new feature.")
            feature_attributes = updated_attributes[feature_name]

        # Convert session instance to id
        if (
            isinstance(condition, MutableMapping) and
            isinstance(condition.get(".session"), Session)
        ):
            condition[".session"] = condition[".session"].id

        if self.configuration.verbose:
            print(f'Adding feature "{feature_name}" to Trainee with id {trainee_id}.')
        self.execute(trainee_id, "add_feature", {
            "case_indices": case_indices,
            "condition": condition,
            "condition_session": condition_session,
            "default_value": default_value,
            "feature_attributes": feature_attributes,
            "feature_name": feature_name,
            "overwrite": overwrite,
            "session": self.active_session.id,
            "values": values,
        })
        self._auto_persist_trainee(trainee_id)

        # Update trainee in cache
        cached_trainee = self.trainee_cache.get_item(trainee_id)
        cached_trainee["feature_attributes"] = self.get_feature_attributes(trainee_id)

    def remove_feature(
        self,
        trainee_id: str,
        feature: str,
        *,
        condition: Mapping | None = None,
        condition_session: str | None = None
    ):
        """
        Remove a feature from a Trainee.

        Updates the accumulated data mass for the model proportional to the
        number of cases modified.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee remove the feature from.
        feature : str
            The name of the feature to remove.
        condition : Mapping, optional
            A condition map where features will only be removed when certain
            criteria is met.

            If None, the feature will be removed from all cases in the model
            and feature metadata will be updated to exclude it. If specified
            as an empty dict, the feature will still be removed from all cases
            in the model but the feature metadata will not be updated.

            .. NOTE::
                The dictionary keys are feature names and values are one of:

                    - None, must be missing a value
                    - A value, must match exactly.
                    - An array of two numeric values (or formatted datetimes),
                      specifying an inclusive range. Only applicable to
                      continuous and numeric ordinal features. Either the lower
                      bound or upper bound can be None to express an open bound.
                      If both bounds are None, then all cases with non-missing
                      values are selected.
                    - An array of string values, must match any of these values
                      exactly. Only applicable to nominal and string ordinal
                      features.

            .. TIP::
                For instance to remove the `length` feature only when the
                value is between 1 and 5::

                    condition = {"length": [1, 5]}

        condition_session : str, optional
            If specified, ignores the condition and operates on cases for the
            specified session id.
        """
        trainee_id = self._resolve_trainee(trainee_id).id

        if not self.active_session:
            raise HowsoError(self.ERROR_MESSAGES["missing_session"], code="missing_session")

        # Convert session instance to id
        if (
            isinstance(condition, MutableMapping) and
            isinstance(condition.get(".session"), Session)
        ):
            condition[".session"] = condition[".session"].id

        if self.configuration.verbose:
            print(f'Removing feature "{feature}" from Trainee with id: {trainee_id}')
        self.execute(trainee_id, "remove_feature", {
            "condition": condition,
            "condition_session": condition_session,
            "feature": feature,
            "session": self.active_session.id,
        })
        self._auto_persist_trainee(trainee_id)

        # Update trainee in cache
        cached_trainee = self.trainee_cache.get_item(trainee_id)
        cached_trainee["feature_attributes"] = self.get_feature_attributes(trainee_id)

    def get_pairwise_distances(
        self,
        trainee_id: str,
        features: Collection[str] | None = None,
        *,
        action_feature: str | None = None,
        from_case_indices: CaseIndices | None = None,
        from_values: TabularData2D | None = None,
        to_case_indices: CaseIndices | None = None,
        to_values: TabularData2D | None = None,
        use_case_weights: bool | None = None,
        weight_feature: str | None = None
    ) -> list[float]:
        """
        Compute pairwise distances between specified cases.

        Returns a list of computed distances between each respective pair of
        cases specified in either `from_values` or `from_case_indices` to
        `to_values` or `to_case_indices`. If only one case is specified in any
        of the lists, all respective distances are computed to/from that one
        case.

        .. NOTE::
            - One of `from_values` or `from_case_indices` must be specified,
              not both.
            - One of `to_values` or `to_case_indices` must be specified,
              not both.

        Parameters
        ----------
        trainee_id : str
            The trainee ID.
        features : Collection of str, optional
            List of feature names to use when computing pairwise distances.
            If unspecified uses all features.
        action_feature : str, optional
            The action feature. If specified, uses targeted data parameters
            used to predict this `action_feature`, otherwise uses targetless
            data parameters. Targetless data parameters may also be specified using an
            empty string: "".
        from_case_indices : Sequence of tuple of {str, int}, optional
            A sequence of tuples, of session id and index, where index
            is the original 0-based index of the case as it was trained into
            the session. If specified must be either length of 1 or match
            length of `to_values` or `to_case_indices`.
        from_values : list of list of object or pandas.DataFrame, optional
            A 2d-list of case values. If specified must be either length of
            1 or match length of `to_values` or `to_case_indices`.
        to_case_indices : Sequence of tuple of {str, int}, optional
            A sequence of tuples, of session id and index, where index
            is the original 0-based index of the case as it was trained into
            the session. If specified must be either length of 1 or match
            length of `from_values` or `from_case_indices`.
        to_values : list of list of object or pandas.DataFrame, optional
            A 2d-list of case values. If specified must be either length of
            1 or match length of `from_values` or `from_case_indices`.
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            `weight_feature` weight. If unspecified, case weights
            will be used if the Trainee has them.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.

        Returns
        -------
        list
            A list of computed pairwise distances between each corresponding
            pair of cases in `from_case_indices` and `to_case_indices`.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        feature_attributes = self.resolve_feature_attributes(trainee_id)

        if from_case_indices is None and from_values is None:
            raise ValueError("One of `from_case_indices` or `from_values` "
                             "must be specified.")
        elif from_case_indices is not None and from_values is not None:
            raise ValueError("Only one of `from_case_indices` or `from_values` "
                             "may be specified, not both.")

        if to_case_indices is None and to_values is None:
            raise ValueError("One of `to_case_indices` or `to_values` "
                             "must be specified.")
        elif to_case_indices is not None and to_values is not None:
            raise ValueError("Only one of `to_case_indices` or `to_values` "
                             "may be specified, not both.")

        # Validate case_indices if provided
        if from_case_indices:
            util.validate_case_indices(from_case_indices)
        if to_case_indices:
            util.validate_case_indices(to_case_indices)

        # Serialize values if defined
        if from_values is not None:
            if features is None:
                features = internals.get_features_from_data(
                    from_values, data_parameter="from_values")
            from_values = serialize_cases(from_values, features, feature_attributes, tokenizer=self._tokenizer)
        if to_values is not None:
            if features is None:
                features = internals.get_features_from_data(
                    to_values, data_parameter="to_values")
            to_values = serialize_cases(to_values, features, feature_attributes, tokenizer=self._tokenizer)

        if self.configuration.verbose:
            print(f"Getting pairwise distances for Trainee with id: {trainee_id}")

        result = self.execute(trainee_id, "get_pairwise_distances", {
            "action_feature": action_feature,
            "features": features,
            "from_case_indices": from_case_indices,
            "from_values": from_values,
            "to_case_indices": to_case_indices,
            "to_values": to_values,
            "use_case_weights": use_case_weights,
            "weight_feature": weight_feature,
        })
        if result is None:
            return []
        return result

    def get_distances(  # noqa: C901
        self,
        trainee_id: str,
        features: Collection[str] | None = None,
        *,
        action_feature: str | None = None,
        case_indices: CaseIndices | None = None,
        num_nearest_neighbors: int = 20,
        sparse: bool = True,
        use_case_weights: bool | None = None,
        weight_feature: str | None = None
    ) -> Distances:
        """
        Compute distances matrix for specified cases.

        Returns a dict with computed distances between all cases
        specified in `case_indices` or from all cases in local model as defined
        by `feature_values`. If neither `case_indices` nor `feature_values` is
        specified, returns computed distances for the entire dataset.

        Parameters
        ----------
        trainee_id : str
            The trainee ID.
        features : Collection of str, optional
            List of feature names to use when computing distances. If
            unspecified uses all features.
        action_feature : str, optional
            The action feature. If specified, uses targeted data parameters
            used to predict this `action_feature`, otherwise uses targetless
            data parameters. Targetless data parameters may also be specified using an
            empty string: "".
        case_indices : Sequence of tuple of {str, int}, optional
            A sequence of tuples, of session id and index, where index is
            the original 0-based index of the case as it was trained into the
            session. If specified, returns distances for all of these
            cases. Ignored if `feature_values` is provided. If neither
            `feature_values` nor `case_indices` is specified, uses full dataset.
        num_nearest_neighbors : int, default 20
            The number of nearest neighbors to compute distances of for each case when returning sparse distance
            matrices. If ``sparse`` is False, then this parameter is ignored.
        sparse : bool, default True
            If true, then the returned distance matrix is sparse and only filled in with the ``num_nearest_neighbors``
            distances for the closest cases for each row. If false, the full distance matrix is returned for all
            specified cases (or all cases if no cases are specified.)
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            `weight_feature` weight. If unspecified, case weights
            will be used if the Trainee has them.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.

        Returns
        -------
        dict
            A dict containing a matrix of computed distances and the list of
            corresponding case indices in the following format::

                {
                    'case_indices': [ session-indices ],
                    'distances': DataFrame[ distances ]
                }
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        feature_attributes = self.resolve_feature_attributes(trainee_id)

        # Validate case_indices if provided
        if case_indices is not None:
            util.validate_case_indices(case_indices)

        if case_indices is not None and len(case_indices) < 2:
            raise ValueError("If providing `case_indices`, must provide at "
                             "least 2 cases for computation.")

        if self.configuration.verbose:
            print(f"Getting distances between cases for Trainee with id: {trainee_id}")

        matrix_ndarray = None  # Used when preallocating
        page_size = 2000
        indices = []
        total_rows = 0
        total_cols = 0
        mismatch_msg = (
            "Received mismatched distance value pairs. It is likely some "
            "cases were either deleted or trained during the computation of "
            "get_distances. Rerunning this operation may resolve this error."
        )

        if case_indices is not None:
            num_cases = len(case_indices)
        else:
            num_cases = self.get_num_training_cases(trainee_id)

        # Cannot find more neighbors than there are cases in the matrix
        num_nearest_neighbors = min(num_nearest_neighbors, num_cases-1)

        if sparse:
            try:
                from scipy.sparse import csr_matrix # noqa
            except ImportError as e:
                raise ImportError(
                    "scipy is required for using `get_distances` with `sparse=True`. "
                    "Install it with: pip install scipy"
                ) from e

            # Data structs to accumulate for sparse representation
            total = num_cases * num_nearest_neighbors
            rows = np.arange(num_cases, dtype="int64").repeat(num_nearest_neighbors)
            cols = np.zeros(total, dtype="int64")
            vals = np.zeros(total, dtype="float64")

            for row_offset in range(0, num_cases, page_size):
                result = self.execute(trainee_id, "get_distances", {
                    "features": features,
                    "action_feature": action_feature,
                    "case_indices": case_indices,
                    "weight_feature": weight_feature,
                    "use_case_weights": use_case_weights,
                    "row_offset": row_offset,
                    "row_count": page_size,
                    "sparse": True,
                    "num_nearest_neighbors": num_nearest_neighbors
                })

                column_indices = result["column_numeric_indices"]
                row_case_indices = result["row_case_indices"]
                distances = result["distances"]

                indices += row_case_indices
                try:
                    start = row_offset * num_nearest_neighbors
                    end = start + len(row_case_indices) * num_nearest_neighbors
                    cols[start:end] = np.asarray(column_indices, dtype="int64").ravel()
                    vals[start:end] = np.asarray(distances, dtype="float64").ravel()
                except ValueError as err:
                    # Unexpected shape when populating array
                    raise HowsoError(mismatch_msg) from err

            sparse_dists = csr_matrix((vals, (rows, cols)), shape=(num_cases, num_cases))
            total_rows, total_cols = sparse_dists.shape
            out_df = DataFrame.sparse.from_spmatrix(sparse_dists)
        else:
            # sparse = False
            # Preallocate matrix (This will raise a numpy MemoryError if too large)
            matrix_ndarray = np.zeros((num_cases, num_cases), dtype="float64")

            for row_offset in range(0, num_cases, page_size):
                for column_offset in range(0, num_cases, page_size):
                    result = self.execute(trainee_id, "get_distances", {
                        "features": features,
                        "action_feature": action_feature,
                        "case_indices": case_indices,
                        "weight_feature": weight_feature,
                        "use_case_weights": use_case_weights,
                        "row_offset": row_offset,
                        "row_count": page_size,
                        "column_offset": column_offset,
                        "column_count": page_size,
                        "sparse": False,
                    })

                    column_case_indices = result["column_case_indices"]
                    row_case_indices = result["row_case_indices"]
                    distances = result["distances"]

                    try:
                        matrix_ndarray[
                            row_offset:row_offset + len(row_case_indices),
                            column_offset:column_offset + len(column_case_indices)
                        ] = distances
                    except ValueError as err:
                        # Unexpected shape when populating array
                        raise HowsoError(mismatch_msg) from err

                    if column_offset == 0:
                        total_rows += len(row_case_indices)
                    if row_offset == 0:
                        total_cols += len(column_case_indices)
                        # Collect the axis indices. Both axis will be the same,
                        # so we only need to collect them the first time we page
                        # through the columns when row offset is 0.
                        indices += column_case_indices

            distances_matrix = matrix_ndarray if matrix_ndarray is not None else np.ndarray(0, dtype="float64")
            out_df = internals.deserialize_to_dataframe(distances_matrix)

        if total_cols != num_cases or total_rows != num_cases:
            # Received unexpected number of distances
            raise HowsoError(mismatch_msg)

        return {
            "case_indices": indices,
            "distances": out_df # Could be sparse or not sparse
        }

    def get_params(
        self,
        trainee_id: str,
        *,
        action_feature: str | None = None,
        context_features: Collection[str] | None = None,
        mode: Mode | None = None,
        weight_feature: str | None = None,
    ) -> dict[str, Any]:
        """
        Get the parameters used by the Trainee.

        If 'action_feature',
        'context_features', 'mode', or 'weight_feature' are specified, then
        the best data parameters analyzed in the Trainee are the value of the
        'data_parameters_map' key, otherwise this value will be the dictionary
        containing all the data parameters sets in the Trainee.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee.
        action_feature : str, optional
            If specified will return the best analyzed data parameters to
            target this feature.
        context_features : Collection of str, optional
            If specified, will find and return the best analyzed data parameters
            to use with these context features.
        mode : str, optional
            If specified, will find and return the best analyzed data parameters
            that were computed in this mode.
        weight_feature : str, optional
            If specified, will find and return the best analyzed data parameters
            that were analyzed using this weight feature.
        numerical_precision : str, optional
            Sets the preference for performance vs. computational accuracy.
            Valid values are:
                - "recompute_precise" : default value, will use fast
                  computation for finding similar cases but recompute their
                  exact similarities and influences precisely.
                - "precise" : will always use high precision computation for
                  finding similar cases and computing similarities
                  and influences.
                - "fast" : will always use a fast approach for all computations
                  which will use faster, but lower precision
                  numeric operations.
                - "fastest" : same as "fast" but will additionally use a faster
                  approach specific for generative reacts.

        Returns
        -------
        dict
            A dict including the either all of the Trainee's internal
            parameters or only the best data parameters selected using the
            passed parameters.
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Getting model attributes from Trainee with id: {trainee_id}")
        return self.execute(trainee_id, "get_params", {
            "action_feature": action_feature,
            "context_features": context_features,
            "mode": mode,
            "weight_feature": weight_feature,
        })

    def set_params(self, trainee_id: str, params: Mapping):
        """
        Set specific hyperparameters in the Trainee.

        Parameters
        ----------
        trainee_id : str
            The ID of the Trainee.

        params : Mapping
            A dictionary in the following format containing the data parameters
            information, which is required, and other parameters which are
            all optional.

            Example::

                {
                    "data_parameters_map": {
                        targeted: {
                            "action_feature" :
                                "all.appended.context.features":
                                    "case_weight" : {
                                        k: 3,
                                        p: 1,
                                        featureWeights: { ... },
                                        featureDeviations: { ... },
                                        ...
                                    }
                        }
                    }
                }
        """
        trainee_id = self._resolve_trainee(trainee_id).id
        if self.configuration.verbose:
            print(f"Setting model attributes for Trainee with id: {trainee_id}")

        parameters = dict(params)

        self.execute(trainee_id, "set_params", parameters)
        self._auto_persist_trainee(trainee_id)

    def clear_imputed_data(
        self,
        trainee_id: str,
        impute_session: str | Session | None = None
    ):
        """
        Clear values that were imputed during a specified session.

        Won't clear values that were manually set by the user after the impute.

        Parameters
        ----------
        trainee_id : str
            The id of the trainee.
        impute_session : str or Session, optional
            Session or session identifier of the impute for which to clear the data.
            If none is provided, will clear all imputed.
        """
        trainee_id = self._resolve_trainee(trainee_id).id

        if not self.active_session:
            raise HowsoError(self.ERROR_MESSAGES["missing_session"], code="missing_session")

        self.execute(trainee_id, "clear_imputed_data", {
            "impute_session": impute_session,
            "session": self.active_session.id,
        })
