from __future__ import annotations

from collections.abc import (
    Callable,
    Collection,
    Generator,
    Mapping,
    MutableMapping,
)
from copy import deepcopy
from pathlib import Path
from typing import Any, overload
import uuid
import warnings

from pandas import (
    DataFrame,
    Index,
)

from howso.client.base import AbstractHowsoClient
from howso.client.exceptions import (
    HowsoApiError,
    HowsoError,
)
from howso.client.pandas import HowsoPandasClientMixin
from howso.client.protocols import (
    LocalSaveableProtocol,
    ProjectClient,
)
from howso.client.schemas import (
    AggregateReaction,
    GroupReaction,
    Project as BaseProject,
    Reaction,
    Session as BaseSession,
    Trainee as BaseTrainee,
    TraineeRuntime,
    TraineeRuntimeOptions,
)
from howso.client.typing import (
    AblationThresholdMap,
    CaseIndices,
    Distances,
    Evaluation,
    GenerateNewCases,
    LibraryType,
    Mode,
    NewCaseThreshold,
    PathLike,
    Persistence,
    Precision,
    SeriesIDTracking,
    SeriesStopMap,
    SortByFeature,
    TabularData2D,
    TabularData3D,
    TargetedModel,
    ValueMasses,
)
from howso.engine.client import get_client
from howso.engine.project import Project
from howso.engine.session import Session
from howso.utilities.feature_attributes.base import SingleTableFeatureAttributes
from howso.utilities.progress import engine_polling_supported

__all__ = [
    "Trainee",
    "delete_trainee",
    "get_trainee",
    "list_trainees",
    "load_trainee",
    "query_trainees",
]


class Trainee(BaseTrainee):
    """
    A Howso Trainee.

    A Trainee is most closely related to what would normally be called a
    'model' in Machine Learning. It contains feature information,
    training cases, session data, parameters, and other metadata. A Trainee is
    actually a little more abstract than a model which is why we don't use
    the terms interchangeably.

    Parameters
    ----------
    name : str, optional
        The name of the trainee.
    features : SingleTableFeatureAttributes, optional
        The feature attributes of the trainee. Where feature ``name`` is the key
        and a sub dictionary of feature attributes is the value. If this is not
        specified in the constructor, it must be set during or before :meth:`train`.
    id : str, optional
        The unique identifier of the Trainee. The client automatically completes
        this field and the user should NOT manually use this parameter. Please use
        the ``name`` parameter to manually specify a Trainee name.
    library_type : {"st", "mt"}, optional
        The library type of the Trainee. "st" will use the single-threaded library,
        while "mt" will use the multi-threaded library.

        .. deprecated:: 31.0
            Pass via `runtime` instead.
    max_wait_time : int or float, default 30
        The number of seconds to wait for a trainee to be created and become
        available before aborting gracefully. Set to ``0`` (or None) to wait as
        long as the system-configured maximum for sufficient resources to
        become available, which is typically 20 minutes.
    persistence : {"allow", "always", "never"}, default "allow"
        The requested persistence state of the trainee.
    project : str or Project, optional
        The instance or id of the project to use for the trainee.
    metadata : dict, optional
        Any key-value pair to store as custom metadata for the trainee.
    random_seed : str or int, optional
        The initial random seed to set on the Trainee.
    resources : map, optional
        Customize the resources provisioned for the Trainee instance.

        .. deprecated:: 31.0
            Pass via `runtime` instead.
    client : AbstractHowsoClient, optional
        The Howso client instance to use.
    overwrite_existing : bool, default False
        Overwrite existing trainee with the same name (if exists).
    runtime : TraineeRuntimeOptions, optional
        Runtime settings for this trainee, including resource requirements.
    """

    def __init__(
        self,
        name: str | None = None,
        features: Mapping[str, Mapping] | SingleTableFeatureAttributes | None = None,
        *,
        client: AbstractHowsoClient | None = None,
        id: str | None = None,
        library_type: LibraryType | None = None,
        max_wait_time: int | float | None = None,
        metadata: Mapping[str, Any] | None = None,
        overwrite_existing: bool = False,
        persistence: Persistence = "allow",
        project: str | BaseProject | None = None,
        random_seed: str | int | None = None,
        resources: Mapping[str, Any] | None = None,
        runtime: TraineeRuntimeOptions | None = None,
    ):
        """Initialize the Trainee object."""
        self._created: bool = False
        self._updating: bool = False
        self._was_saved: bool = False
        # NOTE: self.client is a accessor property see setter and getter below.
        self.client = client or get_client()

        self._features = features
        self._custom_save_path = None
        self._calculated_matrices = {}
        self._needs_analyze: bool = False
        self._needs_data_reduction: bool = False

        # Allow passing project id or the project instance
        if isinstance(project, BaseProject):
            project_id = project.id
            if isinstance(self.client, ProjectClient):
                self._project_instance = Project.from_schema(project, client=self.client)
            else:
                self._project_instance = None
        else:
            project_id = project
            self._project_instance = None  # lazy loaded

        # Initialize the Trainee properties
        super().__init__(
            id=id or '',  # The id will be initialized by _create
            name=name,
            metadata=metadata,
            persistence=persistence,
            project_id=project_id,
        )

        # Create the trainee at the API
        self._create(
            library_type=library_type,
            max_wait_time=max_wait_time,
            overwrite=overwrite_existing,
            random_seed=random_seed,
            resources=resources,
            runtime=runtime
        )

    @property
    def client(self) -> AbstractHowsoClient | HowsoPandasClientMixin:
        """
        The client instance used by the trainee.

        Returns
        -------
        AbstractHowsoClient
            The client instance.
        """
        return self._client

    @client.setter
    def client(self, client: AbstractHowsoClient) -> None:
        """
        Set the client instance used by the trainee.

        Parameters
        ----------
        client : AbstractHowsoClient
            The client instance. Must be a subclass of :class:`AbstractHowsoClient`
            and :class:`HowsoPandasClientMixin`.
        """
        if not isinstance(client, AbstractHowsoClient):
            raise HowsoError(
                "``client`` must be a subclass of AbstractHowsoClient"
            )
        if not isinstance(client, HowsoPandasClientMixin):
            raise HowsoError("``client`` must be a HowsoPandasClient")
        self._client = client

    @property
    def supports_engine_progress(self) -> bool:
        """
        Whether engine-side progress polling is safe for this Trainee.

        Polling a single-threaded engine while it works terminates the
        process, so :func:`~howso.utilities.engine_polling_supported` reports
        support only for Trainees whose client confirms a multi-threaded build.

        The answer is a snapshot taken on each access. A direct client's
        library type is fixed for the life of the process and is read from the
        in-process library; other clients may answer differently over the
        life of a Trainee.

        Returns
        -------
        bool
            True only when engine progress polling is confirmed safe.
        """
        if not self._created:
            return False
        return engine_polling_supported(self.client, self.id)

    @property
    def project(self) -> Project | None:
        """
        The trainee's project.

        Returns
        -------
        Project or None
            The trainee's project.
        """
        if (
            not self.project_id or
            not isinstance(self.client, ProjectClient)
        ):
            return None

        if (
            self._project_instance is None or
            self._project_instance.id != self.project_id
        ):
            project = self.client.get_project(self.project_id)
            self._project_instance = Project.from_schema(project, client=self.client)

        return self._project_instance

    @property
    def save_location(self) -> PathLike | None:
        """
        The current storage location of the trainee.

        Returns
        -------
        str or bytes or os.PathLike or None
            The current storage location of the trainee based on the last saved location or the location
            from which the trainee was loaded from. If not saved or loaded from a custom location, then
            the default save location will be returned.
        """
        if self._custom_save_path:
            return self._custom_save_path
        else:
            if isinstance(self.client, LocalSaveableProtocol):
                return self.client.default_persist_path
            else:
                return None

    @BaseTrainee.name.setter
    def name(self, name: str | None):
        """
        Set the name of the Trainee.

        Parameters
        ----------
        name : str or None
            The new name.
        """
        if BaseTrainee.name.fset is None:
            raise AttributeError("Trainee.name has no setter")
        # Call super class setter
        BaseTrainee.name.fset(self, name)
        self.update()

    @BaseTrainee.persistence.setter
    def persistence(self, persistence: Persistence):
        """
        Set the persistence state of the Trainee.

        Parameters
        ----------
        persistence : {"allow", "always", "never"}
            The new persistence value.
        """
        if BaseTrainee.persistence.fset is None:
            raise AttributeError("Trainee.persistence has no setter")
        BaseTrainee.persistence.fset(self, persistence)
        self.update()

    @property
    def features(self) -> SingleTableFeatureAttributes:
        """
        The trainee feature attributes.

        .. WARNING::
            This returns a deep copy of the feature attributes. To update
            features attributes of the trainee, use the method
            :meth:`set_feature_attributes`.

        Returns
        -------
        SingleTableFeatureAttributes
            The feature attributes of the trainee.
        """
        if self._features is None:
            # Lazy load the feature attributes
            if not self._created:
                return SingleTableFeatureAttributes({})
            if isinstance(self.client, AbstractHowsoClient):
                self._features = self.client.resolve_feature_attributes(self.id)
            else:
                raise AssertionError("Client must have the 'resolve_feature_attributes' method.")
        return SingleTableFeatureAttributes(deepcopy(self._features))

    @property
    def metadata(self) -> MutableMapping[str, Any] | None:
        """
        The trainee metadata.

        .. WARNING::
            This returns a deep copy of the metadata. To update the
            metadata of the trainee, use the method :func:`set_metadata`.

        Returns
        -------
        dict or None
            The metadata of the trainee.
        """
        if self._metadata is None:
            return None
        return dict(deepcopy(self._metadata))

    @property
    def needs_analyze(self) -> bool:
        """
        The flag indicating if the Trainee needs to analyze.

        Returns
        -------
        bool
            A flag indicating if the Trainee needs to analyze.
        """
        return self._needs_analyze

    @property
    def needs_data_reduction(self) -> bool:
        """
        The flag indicating if the Trainee needs its data reduced.

        Returns
        -------
        bool
            A flag indicating if a call to `reduce_data` is recommended.
        """
        return self._needs_data_reduction

    @property
    def calculated_matrices(self) -> dict[str, DataFrame] | None:
        """
        The calculated matrices.

        Returns
        -------
        None or dict of str -> DataFrame
            The calculated matrices.
        """
        return self._calculated_matrices

    @property
    def active_session(self) -> Session:
        """
        The active session.

        Returns
        -------
        Session or None
            The session instance, if it exists.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return Session.from_schema(self.client.active_session, client=self.client)
        else:
            raise AssertionError("Client must have the 'active_session' property.")

    def save(self, file_path: PathLike | None = None):
        """
        Save a Trainee to disk.

        Parameters
        ----------
        file_path : str | bytes | os.PathLike, optional
            The path of the file to save the Trainee to. This path can contain
            an absolute path, a relative path or simply a file name. If no filepath
            is provided, the default filepath will be the CWD. If ``file_path`` is a
            relative path (with or without a file name), the absolute path will be
            computed appending the ``file_path`` to the CWD. If ``file_path`` is an
            absolute path, this is the absolute path that will be used. If ``file_path``
            does not contain a filename, then the natural trainee name will be used ``<uuid>.caml``.
        """
        if not isinstance(self.client, LocalSaveableProtocol):
            raise HowsoError("The current client does not support saving a Trainee to file.")

        if file_path:
            if not isinstance(file_path, Path):
                file_path = Path(file_path)

            file_path = file_path.expanduser().resolve()

            # It is decided that if the file contains a suffix then it contains a
            # file name.
            if file_path.suffix:
                # If the final suffix is NOT ".caml", then add the suffix ".caml".
                if file_path.suffix.lower() != '.caml':
                    file_path = file_path.parent.joinpath(f"{file_path.stem}.caml")
                    warnings.warn(
                        'Filepath with a non `.caml` extension was provided. Extension will be '
                        'ignored and the file be will be saved as a `.caml` file', UserWarning)
            else:
                # Add the natural name to the file_path
                file_path = file_path.joinpath(f"{self.id}.caml")

            # If path is not absolute, append it to the default directory.
            if not file_path.is_absolute():
                file_path = self.client.default_persist_path.joinpath(file_path)

            # Ensure the parent path exists.
            if not file_path.parents[0].exists():
                file_path.parents[0].mkdir(parents=True, exist_ok=True)

            self._custom_save_path = file_path
            file_name = file_path.stem
            file_path = f"{file_path.parents[0]}/"
        else:
            file_name = self.id

        if self.id:
            resolved_path = self.client.resolve_trainee_filepath(file_name, filepath=file_path)
            is_persisted = self.client.amlg.store_entity(handle=self.id, file_path=resolved_path)
            if not is_persisted:
                raise HowsoError(
                    f'Failed to write Trainee "{self.id}" to file path: {resolved_path}', code="persist_failed"
                )
        else:
            raise ValueError("Trainee ID is needed for saving.")

    def set_feature_attributes(
        self, feature_attributes: Mapping[str, Mapping] | SingleTableFeatureAttributes
    ) -> SingleTableFeatureAttributes:
        """
        Update the trainee feature attributes.

        Parameters
        ----------
        feature_attributes : Mapping of {str: Mapping}
            The feature attributes of the trainee. Where feature ``name`` is the
            key and a sub dictionary of feature attributes is the value.

        Returns
        -------
        SingleTableFeatureAttributes
            The updated feature attributes of the trainee.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self._features = self.client.set_feature_attributes(
                trainee_id=self.id, feature_attributes=feature_attributes
            )
            return self.features
        else:
            raise AssertionError("Client must have the 'set_feature_attributes' method.")

    def set_metadata(self, metadata: Mapping[str, Any] | None):
        """
        Update the trainee metadata.

        Parameters
        ----------
        metadata : map of str -> any, optional
            Any key-value pair to store as custom metadata for the trainee.
            Providing ``None`` will remove the current metadata.
        """
        self._metadata = metadata
        self.update()

    def copy(
        self,
        name: str | None = None,
        *,
        library_type: LibraryType | None = None,
        project: str | BaseProject | None = None,
        resources: Mapping[str, Any] | None = None,
        runtime: TraineeRuntimeOptions | None = None
    ) -> Trainee:
        """
        Copy the trainee to another trainee.

        Parameters
        ----------
        name : str, optional
            The name of the new trainee.
        library_type : {"st", "mt"}, optional
            The library type of the Trainee. "st" will use the single-threaded library,
            while "mt" will use the multi-threaded library.

            .. deprecated:: 31.0
                Pass via `runtime` instead.

        project : str or Project, optional
            The instance or id of the project to use for the new trainee.
        resources : dict, optional
            Customize the resources provisioned for the Trainee instance. If
            not specified, the new trainee will inherit the value from the
            original.

            .. deprecated:: 31.0
                Pass via `runtime` instead.
        runtime : TraineeRuntimeOptions, optional
            Runtime settings for this trainee, including resource requirements.
            Takes precedence over `library_type` and `resources`, if either
            option is set.  If not specified, the new trainee will inherit the
            value from the original.

        Returns
        -------
        Trainee
            The new trainee copy.
        """
        if isinstance(project, BaseProject):
            project_id = project.id
        else:
            project_id = project or self.project_id

        params = {
            "trainee_id": self.id,
            "new_trainee_name": name,
            "library_type": library_type,
            "resources": resources,
            "runtime": runtime,
        }

        # Only pass project for platform clients
        if isinstance(self.client, ProjectClient):
            params["project"] = project_id

        if isinstance(self.client, AbstractHowsoClient):
            copy = self.client.copy_trainee(**params)
        else:
            raise ValueError("Client must be an instance of 'AbstractHowsoClient'")
        if isinstance(copy, BaseTrainee):
            return Trainee.from_schema(copy, client=self.client)
        else:
            raise ValueError('Trainee not correctly copied')

    def persist(self) -> None:
        """
        Persist the trainee.

        Returns
        -------
        None
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.persist_trainee(self.id)
            self._was_saved = True

    def delete(self):
        """
        Delete the trainee from the last loaded or saved location.

        If trying to delete a trainee from another location, see :func:`delete_trainee`.
        """
        if isinstance(self.client, AbstractHowsoClient):
            if isinstance(self.client, LocalSaveableProtocol) and self._custom_save_path is not None:
                self.client.delete_trainee(trainee_id=self.id, file_path=self._custom_save_path)
            else:
                if not self.id:
                    raise ValueError("Trainee not deleted, id doesn't exist.")
                self.client.delete_trainee(trainee_id=self.id)
        else:
            raise AssertionError("Client must have the 'delete_trainee' method.")

        self._created = False
        self._id = None

    def unload(self):
        """
        Unload the trainee.

        .. deprecated:: 1.0.0
            Use :meth:`release_resources` instead.
        """
        warnings.warn(
            'The method ``unload()`` is deprecated and will be removed '
            'in a future release. Please use ``release_resources()`` '
            'instead.', DeprecationWarning)
        self.release_resources()

    def acquire_resources(self, *, max_wait_time: int | float | None = None):
        """
        Acquire resources for a trainee in the Howso service.

        Parameters
        ----------
        max_wait_time : int or float, optional
            The number of seconds to wait for trainee resources to be acquired
            before aborting gracefully. Set to 0 (or None) to wait as long as
            the system-configured maximum for sufficient resources to become
            available, which is typically 20 minutes.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.acquire_trainee_resources(self.id, max_wait_time=max_wait_time)
        else:
            raise AssertionError("Client must have the 'acquire_trainee_resources' method.")

    def release_resources(self):
        """Release a trainee's resources from the Howso service."""
        if not self.id:
            return
        if isinstance(self.client, AbstractHowsoClient):
            self.client.release_trainee_resources(self.id)
        else:
            raise AssertionError("Client must have the 'release_trainee_resources' method.")

    def information(self) -> TraineeRuntime:
        """
        Return the runtime details of the Trainee.

        Deprecated: Use `trainee.get_runtime()` instead.
        """
        warnings.warn(
            'The method ``information()`` is deprecated and will be removed '
            'in a future release. Please use ``get_runtime()`` '
            'instead.', DeprecationWarning)
        return self.get_runtime()

    def get_runtime(self) -> TraineeRuntime:
        """
        Return the runtime details of the Trainee.

        Returns
        -------
        TraineeRuntime
            The Trainee runtime details. Including Trainee version and
            configuration parameters.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_trainee_runtime(self.id)
        else:
            raise AssertionError("Client must have 'get_trainee_runtime' method")

    def get_random_state(self) -> str:
        """
        Get the random state of the trainee.

        Returns
        -------
        str
            The string representation of the random state in base64.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_random_state(trainee_id=self.id)
        else:
            raise AssertionError("Client must have 'get_random_state' method")

    def set_random_seed(self, seed: str | int) -> None:
        """
        Set the random seed for the trainee.

        Parameters
        ----------
        seed : str or int
            The random seed.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.set_random_seed(trainee_id=self.id, seed=seed)
        else:
            raise AssertionError("Client must have 'set_random_seed' method")

    def train(
        self,
        cases: TabularData2D | Generator[DataFrame, int],
        *,
        accumulate_weight_feature: str | None = None,
        batch_size: int | None = None,
        derived_features: Collection[str] | None = None,
        features: Collection[str] | None = None,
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
    ):
        """
        Train one or more cases into the trainee (model).

        `cases` may be:

        1. A pandas `DataFrame`.  `features` is optional; if it is provided
           then only these specific columns from the `DataFrame` are used.
        2. A row-major list of lists of values.  `features` is required.
        3. A generator that yields `DataFrame` with a batch of cases, and
           accepts back an int with the desired size of the next batch.
           `features` is handled the same as for an individual `DataFrame`.

        Parameters
        ----------
        cases : DataFrame or 2-dimensional list of object or generator of DataFrame
            One or more cases to train into the model.  Must be a list or a
            `DataFrame` if `series` is also specified.
        accumulate_weight_feature : str, optional
            Name of feature into which to accumulate neighbors'
            influences as weight for ablated cases. If unspecified, will not
            accumulate weights.
        batch_size : int, optional
            Define the number of cases to train at once. If left unspecified,
            the batch size will be determined automatically.
        derived_features : Collection of str, optional
            List of feature names for which values should be derived
            in the specified order. If this list is not provided, features with
            the 'auto_derive_on_train' feature attribute set to True will be
            auto-derived. If provided an empty list, no features are derived.
            Any derived_features that are already in the 'features' list will
            not be derived since their values are being explicitly provided.
        features : Collection of str, optional
            A list of feature names. This parameter must be provided when
            ``cases`` is not a DataFrame with named columns. Otherwise, this parameter
            can be provided when you do not want to train on all of the features
            in ``cases`` or you want to re-order the features in ``cases``.
        initial_batch_size : int, optional
            Define the number of cases to train in the first batch. If
            unspecified, a default defined by the ``train_initial_batch_size``
            property of the selected client will be used.
            The number of cases in following batches will be automatically
            adjusted. This value is ignored if ``batch_size`` is specified.
        input_is_substituted : bool, default False
            If True assumes provided nominal feature values have already
            been substituted.
        progress_callback : callable, optional
            A callback method that will be called before each
            batched call to train and at the end of training. The method is
            given a ProgressTimer containing metrics on the progress and timing
            of the train operation.
        series : str, optional
            The name of the series to pull features and case values from
            internal series storage. If specified, trains on all cases that
            are stored in the internal series store for the specified series.
            The trained feature set is the combined features from storage and
            the passed in features. If cases is of length one, the value(s) of
            this case are appended to all cases in the series. If cases is the
            same length as the series, the value of each case in cases is
            applied in order to each of the cases in the series.
        skip_auto_analyze : bool, default False
            When true, the Trainee will not auto-analyze when appropriate.
        skip_reduce_data : bool, default False
            When true, the Trainee will not call `reduce_data` when
            appropriate.
        start_index : int, optional
            When specified, the indices of trained cases will start at this
            value. This value must be greater than the latest index trained
            in the active session.
        train_weights_only:  bool, default False
            When true, and accumulate_weight_feature is provided,
            will accumulate all of the cases' neighbor weights instead of
            training the cases into the model.
        validate : bool, default True
            Whether to validate the data against the provided feature
            attributes. Issues warnings if there are any discrepancies between
            the data and the features dictionary.
        """
        if isinstance(self.client, AbstractHowsoClient):
            status = self.client.train(
                trainee_id=self.id,
                cases=cases,
                features=features,
                accumulate_weight_feature=accumulate_weight_feature,
                batch_size=batch_size,
                derived_features=derived_features,
                initial_batch_size=initial_batch_size,
                input_is_substituted=input_is_substituted,
                num_cases=num_cases,
                progress_callback=progress_callback,
                series=series,
                skip_auto_analyze=skip_auto_analyze,
                skip_reduce_data=skip_reduce_data,
                start_index=start_index,
                train_weights_only=train_weights_only,
                validate=validate,
            )
            self._needs_analyze = status.get('needs_analyze', False)
            self._needs_data_reduction = status.get('needs_data_reduction', False)
        else:
            raise AssertionError("Client must have the 'train' method.")

    def auto_analyze(self) -> None:
        """
        Auto-analyze the trainee.

        Re-use all parameters from the previous :meth:`analyze` call, assuming that
        the user has called :meth:`analyze` before. If not, it will default to a
        robust and versatile analysis.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.auto_analyze(self.id)
        else:
            raise AssertionError("Client must have the 'auto_analyze' method.")

    def get_rebuild_recommendation(
        self,
        new_feature_attributes: Mapping[str, Mapping] | SingleTableFeatureAttributes | None = None,
        new_auto_analyze_params: dict | None = None,
        new_auto_ablation_params: dict | None = None,
    ) -> dict[str, Any]:
        """
        Get a recommendation for rebuilding the Trainee with new parameters.

        Parameters
        ----------
        new_feature_attributes : Mapping of {str: Mapping} or SingleTableFeatureAttributes, optional
            The feature attributes to consider for the rebuild. Where feature
            ``name`` is the key and a sub dictionary of feature attributes is
            the value.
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
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_rebuild_recommendation(
                trainee_id=self.id,
                new_feature_attributes=new_feature_attributes,
                new_auto_analyze_params=new_auto_analyze_params,
                new_auto_ablation_params=new_auto_ablation_params,
            )
        else:
            raise AssertionError("Client must have the 'get_rebuild_recommendation' method.")

    def get_distillation_params(self) -> dict[str, Any]:
        """
        Get the data distillation parameters set by :meth:`set_distillation_params`.

        Returns
        -------
        dict of str -> any
            A dictionary mapping parameter names to parameter values.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_distillation_params(self.id)
        else:
            raise AssertionError("Client must have the 'get_distillation_params' method.")

    def set_distillation_params(
        self,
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
        conviction_lower_threshold : float, optional
            The conviction value above which cases will be ablated.
        conviction_upper_threshold : float, optional
            The conviction value below which cases will be ablated.
        delta_threshold_map : AblationThresholdMap, optional
            A map of measure names (any of the prediction stats, except for ``confusion_matrix``)
            to a map of feature names to threshold value. Absolute thresholds will cause ablation
            to stop when any of the measure values for any of the features for which a threshold
            is defined go above the threshold (in the case of rmse and mae) or below the threshold
            (otherwise).
        exact_prediction_features : Collection of str, optional
            For each of the features specified, will ablate a case if the prediction matches exactly.
        max_num_cases: int, default 200,000
            The threshold of the maximum number of cases at which the model should auto-reduce
        min_case_weight : float, default 0.05
            The minimum weight a case must hold to be kept in the Trainee. Cases with a weight
            less than this threshold will be removed when data reduction is triggered.
        min_num_cases : int, default 10,000
            The threshold ofr the minimum number of cases at which the model should auto-ablate. This is also
            the minimum number of cases that may remain after data reduction.
        influence_weight_entropy_sample_size : int, default 2,000
            Maximum number of cases to sample without replacement for computing the influence
            weight entropy threshold.
        residual_prediction_features : Collection of str, optional
            For each of the features specified, will ablate a case if
            abs(prediction - case value) / prediction <= feature residual.
        tolerance_prediction_threshold_map : map of str to tuple of float, optional
            For each of the features specified, will ablate a case if the prediction >= (case value - MIN)
            and the prediction <= (case value + MAX).
        reduce_max_cases: int, default 50,000
            The maximum number of cases that may remain after a call to reduce_data.
        reservoir_size: int, default 10,000
            The number of cases stored in the reservoir, which is used for marginal statistics on a
            reduced Trainee. 0 means no reservoir.
        relative_prediction_threshold_map : map of str -> (float, float), optional
            For each of the features specified, will ablate a case if
            abs(prediction - case value) / prediction <= relative threshold
        rel_threshold_map : AblationThresholdMap, optional
            A map of measure names (any of the prediction stats, except for ``confusion_matrix``)
            to a map of feature names to threshold value. Absolute thresholds will cause ablation
            to stop when any of the measure values for any of the features for which a threshold
            is defined go above the threshold (in the case of rmse and mae) or below the threshold
            (otherwise).
        **kwargs : dict, optional
            Additional data distillation parameters passed through to the client.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.set_distillation_params(
                trainee_id=self.id,
                auto_ablation_enabled=auto_ablation_enabled,
                ablated_cases_distribution_batch_size=ablated_cases_distribution_batch_size,
                abs_threshold_map=abs_threshold_map,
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
                **kwargs,
            )
        else:
            raise AssertionError("Client must have the 'set_distillation_params' method.")

    def get_hierarchy_params(self) -> dict[str, Any]:
        """
        Get the hierarchy parameters set by :meth:`set_hierarchy_params`.

        Returns
        -------
        dict of str -> any
            A dictionary mapping parameter names to parameter values.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_hierarchy_params(self.id)
        else:
            raise AssertionError("Client must have the 'get_hierarchy_params' method.")

    def set_hierarchy_params(
        self,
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
            Additional hierarchy parameters passed through to the client.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.set_hierarchy_params(
                trainee_id=self.id,
                auto_hierarchy_enabled=auto_hierarchy_enabled,
                max_breadth=max_breadth,
                max_depth=max_depth,
                min_cluster_cases=min_cluster_cases,
                min_cluster_mass_ratio=min_cluster_mass_ratio,
                **kwargs,
            )
        else:
            raise AssertionError("Client must have the 'set_hierarchy_params' method.")

    def reduce_data(
        self,
        features: Collection[str] | None = None,
        distribute_weight_feature: str | None = None,
        reduce_max_cases: int | None = None,
        skip_auto_analyze: bool = False,
        task_id: str | None = None,
        **kwargs: Any,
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
        features : list of str, optional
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
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.reduce_data(
                trainee_id=self.id,
                features=features,
                distribute_weight_feature=distribute_weight_feature,
                reduce_max_cases=reduce_max_cases,
                skip_auto_analyze=skip_auto_analyze,
                task_id=task_id,
                **kwargs,
            )
        else:
            raise AssertionError("Client must have the 'reduce_data' method.")

    def set_auto_analyze_params(
        self,
        auto_analyze_enabled: bool = False,
        analyze_threshold: int | None = None,
        *,
        analyze_growth_factor: float | None = None,
        **kwargs,
    ) -> None:
        """
        Set parameters for auto analysis.

        Auto-analysis is disabled if this is called without specifying an
        analyze_threshold.

        .. seealso::
            The keyword arguments of :meth:`analyze`.

        Parameters
        ----------
        auto_analyze_enabled : bool, default False
            When True, the :meth:`train` method will trigger an analyze when
            it's time for the model to be analyzed again.
        analyze_threshold : int, optional
            The threshold for the number of cases at which the model should be
            re-analyzed.
        analyze_growth_factor : float, optional
            The factor by which to increase the analysis threshold every
            time the model grows to the current threshold size.
        **kwargs: dict, optional
            Accepts any of the keyword arguments in :meth:`analyze`.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.set_auto_analyze_params(
                trainee_id=self.id,
                auto_analyze_enabled=auto_analyze_enabled,
                analyze_growth_factor=analyze_growth_factor,
                analyze_threshold=analyze_threshold,
                **kwargs,
            )
        else:
            raise AssertionError("Client must have the 'set_auto_analyze_params' method.")

    def analyze(
        self,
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
        **kwargs: Any
    ):
        r"""
        Analyze the trainee.

        Parameters
        ----------
        context_features : Collection of str, optional
            The context features to analyze for.
        action_features : Collection of str, optional
            The action features to analyze for.
        analysis_sub_model_size : int, optional
            Number of samples to use for analysis. The rest will be
            randomly held-out and not included in calculations.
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
        inverse_residuals_as_weights : bool, default False
            When True, will compute and use inverse of residuals as feature
            weights.
        k_folds : int, optional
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
        num_deviation_samples  : int, optional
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
            ``weight_feature`` weight. If unspecified, case weights will
            be used if the Trainee has them.
        use_deviations : bool, default False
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
        **kwargs : dict, optional
            Additional experimental analyze parameters.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.analyze(
                trainee_id=self.id,
                context_features=context_features,
                action_features=action_features,
                analysis_sub_model_size=analysis_sub_model_size,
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
                **kwargs
            )
        else:
            raise AssertionError("Client must have the 'analyze' method.")

    def predict(
        self,
        contexts: TabularData2D | None = None,
        action_features: Collection[str] | None = None,
        *,
        allow_nulls: bool = False,
        case_indices: CaseIndices | None = None,
        context_features: Collection[str] | None = None,
        derived_action_features: Collection[str] | None = None,
        derived_context_features: Collection[str] | None = None,
        leave_case_out: bool = False,
        suppress_warning: bool = False,
        use_case_weights: bool | None = None,
        weight_feature: str | None = None,
    ) -> DataFrame:
        """
        Implement wrapper around :meth:`react`.

        Performs a discriminative react to predict the action feature values based on the
        given contexts. Returns only the predicted action values.

        Parameters
        ----------
        contexts : DataFrame or 2-dimensional list of object, optional
            The context values to react to. If neither this nor ``context_values`` are
            specified then ``case_indices`` must be specified.
        action_features : Collection of str
            Feature names to treat as action features during react.
        allow_nulls : bool, default False, optional
            See parameter ``allow_nulls`` in :meth:`react`.
        case_indices : Sequence of (str, int), optional
            Case indices to react to in lieu of ``contexts`` or ``context_values``.
            If these are not specified, one of ``contexts`` or ``context_values``
            must be specified.
        context_features : Collection of str, optional
            Feature names to treat as context features during react. If no
            ``context_features`` are specified, then this will be all of
            the ``features`` excluding the ``action_features``.
        derived_action_features : Collection of str, optional
            See parameter ``derived_action_features`` in :meth:`react`.
        derived_context_features : Collection of str, optional
            See parameter ``derived_context_features`` in :meth:`react`.
        leave_case_out : bool, default False
            See parameter ``leave_case_out`` in :meth:`react`.
        suppress_warning : bool, default False
            See parameter ``suppress_warning`` in :meth:`react`.
        use_case_weights : bool, optional
            See parameter ``use_case_weights`` in :meth:`react`.
        weight_feature : str, optional
            See parameter ``weight_feature`` in :meth:`react`.

        Returns
        -------
        DataFrame
            DataFrame consisting of the discriminative predicted results.
        """
        if action_features is None:
            raise HowsoError(
                "No action features specified. Please specify the action feature."
            )

        if context_features is None:
            context_features = [key for key in self.features.keys() if key not in action_features]

        results = self.react(
            contexts=contexts,
            action_features=action_features,
            allow_nulls=allow_nulls,
            case_indices=case_indices,
            context_features=context_features,
            derived_action_features=derived_action_features,
            derived_context_features=derived_context_features,
            leave_case_out=leave_case_out,
            suppress_warning=suppress_warning,
            use_case_weights=use_case_weights,
            weight_feature=weight_feature,
        )

        return results['action']

    def react(
        self,
        contexts: TabularData2D | None = None,
        *,
        action_features: Collection[str] | None = None,
        actions: TabularData2D | None = None,
        allow_nulls: bool = False,
        batch_size: int | None = None,
        case_indices: CaseIndices | None = None,
        constraints: Mapping | None = None,
        context_features: Collection[str] | None = None,
        derived_action_features: Collection[str] | None = None,
        derived_context_features: Collection[str] | None = None,
        desired_conviction: float | None = None,
        details: Mapping[str, Any] | None = None,
        exclude_novel_nominals_from_uniqueness_check: bool = False,
        feature_bounds_map: Mapping[str, Mapping[str, Any]] | None = None,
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
        React to the provided contexts.

        If ``desired_conviction`` is specified, executes a generative react,
        producing ``action_values`` for the specified ``action_features``
        conditioned on the optionally provided ``contexts``.

        If ``desired_conviction`` is **not** specified, executes a discriminative
        react. Provided a list of ``contexts``, the trainee reacts to the data
        and produces predictions for the specified actions.

        Large requests are split into batches (see ``batch_size``). When the
        client runs batches concurrently, they do not report engine progress
        under ``task_id``; ``progress_callback`` reports overall progress.

        Parameters
        ----------
        contexts : DataFrame or 2-dimensional list of object, optional
            The context values to react to. When the value is a DataFrame, the
            value will be used to populate both `context_values` and
            `context_features` parameters of the Engine. When the value is a
            list, `context_features` must also be specified.
        action_features : list of str, optional
            Feature names to treat as action features during react.
            If `actions` is a DataFrame, overrides what columns will be used
            in `action_values` supplied to the Engine.
            ".cluster_id" may be listed as an action feature to predict the cluster
            of a case. If listed, "non_clustered_distance_contribution" and
            "non_clustered_similarity_contribution" will be automatically returned as
            a detail.
        actions : DataFrame or 2-dimensional list of object, optional
            One or more action values to use for action features. If specified,
            will only return the specified explanation details for the given
            actions (Discriminative reacts only). When the value is a DataFrame,
            the value will be used to populate both `action_values` and
            `action_features` parameters of the Engine. When the value is a
            list, `action_features` must also be specified.
        allow_nulls : bool, default False
            When true will allow return of null values if there
            are nulls in the local data for the action features, applicable
            only to discriminative reacts.
        batch_size: int, optional
            Define the number of cases to react to at once. If left unspecified,
            the batch size will be determined automatically.
        case_indices : iterable of (str, int), optional
            Iterable of Sequences, of session id and index, where index
            is the original 0-based index of the case as it was trained into
            the session. If this case does not exist, discriminative react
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
        context_features : list of str, optional
            Feature names to treat as context features during react.
            If `contexts` is a DataFrame, overrides what columns will be used
            in `context_values` supplied to the Engine.
        derived_action_features : list of str, optional
            Features whose values should be computed after reaction from
            the resulting case prior to output, in the specified order.
            Must be a subset of ``action_features``.

            .. NOTE::
                Both of these derived feature lists rely on the features'
                "derived_feature_code" attribute to compute the values. If the
                "derived_feature_code" attribute is undefined or references a
                non-0 feature indices, the derived value will be null.

        derived_context_features : list of str, optional
            Features whose values should be computed from the provided
            context in the specified order.
        desired_conviction : float, optional
            If specified will execute a generative react. If not
            specified will execute a discriminative react. Conviction is the
            ratio of expected surprisal to generated surprisal for each
            feature generated, valid values are in the range of :math:`(0,\infty]`.
        details : map of str -> object, optional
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
                of predicting the action feature in the local data area, as if
                each individual case were included versus not included. Uses
                only the context features of the reacted case to determine that
                area. Uses robust calculations, which uses uniform sampling
                from the power set of all combinations of cases.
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
                model for all context features. Averages out the result of
                predictions for all cases in this local data area. Uses
                full calculations, which uses leave-one-out for cases for
                computations. Directional feature contributions are returned
                under the key 'feature_full_directional_prediction_contributions'.
            - feature_full_prediction_contributions_for_case: bool, optional
                If True outputs each context feature's absolute and directional
                differences between the predicted action feature value and the
                predicted action feature value if each context feature were not
                in the dataset for all context features. Predicts action feature
                value using only using only the values from this specific case.
                Uses full calculations, which uses leave-one-out for cases for
                computations. Directional case feature contributions are
                returned under the
                'feature_full_directional_prediction_contributions_for_case' key.
            - feature_full_residual_convictions_for_case : bool, optional
                If True, outputs this case's feature residual convictions for
                the region around the prediction. Uses only the context
                features of the reacted case to determine that region.
                Computed as: region feature residual divided by case feature
                residual. Uses full calculations, which uses leave-one-out
                for cases for computations. Also outputs the predicted values
                for each feature under the key, "predicted_values_for_case".
            - feature_full_residuals : bool, optional
                If True, outputs feature residuals (MAE) for all (context and action)
                features locally around the prediction. Uses only the context
                features of the reacted case to determine that area. Uses
                full calculations, which uses leave-one-out for cases for computations.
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
                uniform sampling from the power set of features as the
                contexts for predictions.
            - feature_robust_accuracy_contributions_ex_post : bool, optional
                If True, outputs each context feature's accuracy contributions
                of predicting the action feature as an explanation detail given
                that the specified prediction was already made as specified by
                the action value. Uses both context and action features of the
                reacted case to determine that area. Averages out the result
                of predictions for all cases in this local data area. Uses
                robust calculations, which uses uniform sampling from the power
                set of features as the contexts for predictions.
            - feature_robust_prediction_contributions : bool, optional
                If True outputs each context feature's absolute and directional
                differences between the predicted action feature value and the
                predicted action feature value if each context were not in the
                dataset for all context features. Averages out the result of
                predictions for all cases in this local data area. Uses
                robust calculations, which uses uniform sampling from the power
                set of features as the contexts for predictions. Directional feature
                contributions are returned under the key
                'feature_robust_directional_prediction_contributions'.
            - feature_robust_prediction_contributions_for_case: bool, optional
                If True outputs each context feature's absolute and directional
                differences between the predicted action feature value and the
                predicted action feature value if each context feature were not
                in the dataset for all context features. Predicts action feature
                value using only the values from this specific case. Uses robust
                calculations, which uses uniform sampling from the power set of
                features as the contexts for predictions. Directional case
                prediction contributions are returned under the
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
            - selected_prediction_stats : list[Prediction_Stats], optional.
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
            - similarity_conviction : bool, optional
                If True, outputs similarity conviction for the reacted case.
                Uses both context and action feature values as the case values
                for all computations. This is defined as expected (local)
                distance contribution divided by reacted case distance
                contribution.

        exclude_novel_nominals_from_uniqueness_check : bool, default False
            If True, will exclude features which have a subtype defined in their feature
            attributes from the uniqueness check that happens when ``generate_new_cases``
            is True. Only applies to generative reacts.
        feature_bounds_map : map of str -> map of str -> object, optional
            A mapping of feature names to the bounds for the feature values to
            be generated in. For continuous features this should be a numeric
            value, for datetimes this should be a datetime string or a numeric
            epoch value. Min bounds should be equal to or smaller than max
            bounds, except when setting the bounds around the cycle length of
            a cyclic feature. (e.g., to allow 0 +/- 60 degrees, set min=300
            and max=60).

            Example::

                {
                    "feature_a": {"min": 0},
                    "feature_b" : {"min": 1, "max": 5},
                    "feature_c": {"max": 1}
                }

        feature_pre_process_code_map : dict of str, optional
            A mapping of feature name to custom code strings that will be
            evaluated to update the value of the context feature they are mapped from.
            The custom code will have access to all pre-processed encoded context
            feature values and the resulting value of the code should also be
            in the feature's encoded format.

        feature_post_process_code_map : dict of str, optional
            A mapping of feature name to custom code strings that will be
            evaluated to update the value of the feature they are mapped from.
            The custom code is evaluated just after a feature value is predicted
            or synthesized to update the value of the feature, meaning that the
            resulting value will be used as part of the context for following
            action features. The custom code will have access to all context
            feature values and previously generated action feature values.
        filter_fanout_values : bool, default False
            When true, predictions of features with fanned out values will be
            made while holding out other cases that have the same values
            duplicated.
        generate_new_cases : {"always", "attempt", "no"}, default "no"
            This parameter takes in a string that may be one of the following:

                - **attempt**: ``Synthesizer`` attempts to generate new cases and
                  if its not possible to generate a new case, it might
                  generate cases in "no" mode (see point c.)
                - **always**: ``Synthesizer`` always generates new cases and
                  if its not possible to generate a new case, it returns
                  ``None``.
                - **no**: ``Synthesizer`` generates data based on the
                  ``desired_conviction`` specified and the generated data is
                  not guaranteed to be a new case (that is, a case not found
                  in original dataset.)

        goal_features_map : dict of dict, optional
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
                - "value" : some_value, will make a prediction while approaching the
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
            unspecified, a default defined by the ``react_initial_batch_size``
            property of the selected client will be used.
            The number of cases in following batches will be automatically
            adjusted. This value is ignored if ``batch_size`` is specified.
        input_is_substituted : bool, default False
            When True, assumes provided categorical (nominal or ordinal)
            feature values have already been substituted.
        into_series_store : str, optional
            The name of a series store. If specified, will store an internal
            record of all react contexts for this session and series to be used
            later with train series.
        leave_case_out : bool, default False
            When True and specified along with ``case_indices``, each individual
            react will respectively ignore the corresponding case specified
            by ``case_indices`` by leaving it out. When True
            without specified case_indices, the first trained case
            with matching context values will be ignored.
        mutate_schema_features : list of str, optional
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
        new_case_threshold : {"max", "min", "most_similar"}, default "min"
            Distance to determine the privacy cutoff.

            Possible values:

                - min: minimum distance in the original local space.
                - max: maximum distance in the original local space.
                - most_similar: distance between the nearest neighbor to the nearest
                  neighbor in the original space.
        num_cases_to_generate : int, default 1
            The number of cases to generate.
        ordered_by_specified_features : bool, default False
            When True, the order of generated feature values will match
            the order of specified features.
        post_process_features : iterable of str, optional
            List of feature names that will be made available during the
            execution of post_process feature attributes.
        post_process_values : DataFrame or 2-dimensional list of object, optional
            A 2d list of values corresponding to post_process_features that
            will be made available during the execution of post_process feature
            attributes.
        preserve_feature_values : list of str, optional
            Features that will preserve their values from the case specified
            by ``case_indices``, appending and overwriting the specified
            contexts as necessary. For generative reacts, if ``case_indices``
            isn't specified will preserve feature values of a random case.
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
            When False, will not substitute categorical feature values. Only
            applicable if a substitution value map has been set.
        suppress_warning : bool, default False
            When True, warnings will not be displayed.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        use_aggregation_based_differential_privacy : bool, default False
            If True this changes generative output to use aggregation instead
            of selection (the default approach) before adding noise.
        use_case_weights : bool, optional
            When True, will scale influence weights by each case's
            ``weight_feature`` weight. If unspecified, case weights will
            be used if the Trainee has them.
        use_differential_privacy : bool, default False
            If True will use differentially private approach to adding noise
            during generative reacts.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.

        Returns
        -------
        Reaction
            A MutableMapping (dict-like) with these keys -> values:
                action -> DataFrame
                    A data frame of action values.

                details -> dict or list
                    An aggregated list of any requested details.
        """
        return self.client.react(  # pyright: ignore[reportAttributeAccessIssue]
            trainee_id=self.id,
            action_features=action_features,
            actions=actions,
            allow_nulls=allow_nulls,
            batch_size=batch_size,
            case_indices=case_indices,
            constraints=constraints,
            contexts=contexts,
            context_features=context_features,
            derived_action_features=derived_action_features,
            derived_context_features=derived_context_features,
            desired_conviction=desired_conviction,
            details=details,
            exclude_novel_nominals_from_uniqueness_check=exclude_novel_nominals_from_uniqueness_check,
            feature_bounds_map=feature_bounds_map,
            feature_post_process_code_map=feature_post_process_code_map,
            feature_pre_process_code_map=feature_pre_process_code_map,
            filter_fanout_values=filter_fanout_values,
            generate_new_cases=generate_new_cases,
            goal_features_map=goal_features_map,
            initial_batch_size=initial_batch_size,
            input_is_substituted=input_is_substituted,
            into_series_store=into_series_store,
            leave_case_out=leave_case_out,
            mutate_schema_features=mutate_schema_features,
            new_case_min_distance_ratio=new_case_min_distance_ratio,
            new_case_threshold=new_case_threshold,
            num_cases_to_generate=num_cases_to_generate,
            ordered_by_specified_features=ordered_by_specified_features,
            post_process_features=post_process_features,
            post_process_values=post_process_values,
            preserve_feature_values=preserve_feature_values,
            progress_callback=progress_callback,
            return_context_values=return_context_values,
            substitute_output=substitute_output,
            suppress_warning=suppress_warning,
            task_id=task_id,
            use_aggregation_based_differential_privacy=use_aggregation_based_differential_privacy,
            use_case_weights=use_case_weights,
            use_differential_privacy=use_differential_privacy,
            weight_feature=weight_feature,
        )

    def react_series(
        self,
        *,
        action_features: Collection[str] | None = None,
        batch_size: int | None = None,
        constraints: Mapping | None = None,
        continue_series: bool = False,
        derived_action_features: Collection[str] | None = None,
        derived_context_features: Collection[str] | None = None,
        desired_conviction: float | None = None,
        details: Mapping[str, Any] | None = None,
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
        preserve_feature_values: list[str] | None = None,
        progress_callback: Callable | None = None,
        series_context_features: Collection[str] | None = None,
        series_context_values: TabularData3D | None = None,
        series_id_features: Collection[str] | None = None,
        series_id_tracking: SeriesIDTracking = "fixed",
        series_id_values: TabularData2D | None = None,
        series_index: str = ".series",
        series_stop_maps: list[SeriesStopMap] | None = None,
        substitute_output: bool = True,
        suppress_warning: bool = False,
        task_id: str | None = None,
        use_aggregation_based_differential_privacy: bool = False,
        use_all_features: bool = True,
        use_case_weights: bool | None = None,
        use_differential_privacy: bool = False,
        weight_feature: str | None = None,
    ) -> Reaction:
        """
        React to the trainee in a series until a stop condition is met.

        Aggregates rows of data corresponding to the specified context, action,
        derived_context and derived_action features, utilizing previous rows to
        derive values as necessary. Outputs a dict of "action_features" and
        corresponding "action" where "action" is the completed 'matrix' for
        the corresponding action_features and derived_action_features.

        Large requests are split into batches (see ``batch_size``). When the
        client runs batches concurrently, they do not report engine progress
        under ``task_id``; ``progress_callback`` reports overall progress.

        Parameters
        ----------
        action_features : list of str, optional
            See parameter ``action_features`` in :meth:`react`.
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
        derived_action_features : list of str, optional
            See parameter ``derived_action_features`` in :meth:`react`.
        derived_context_features : list of str, optional
            See parameter ``derived_context_features`` in :meth:`react`.
        desired_conviction : float, optional
            See parameter ``desired_conviction`` in :meth:`react`.
        details : map of str to object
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
                :meth:`react`. NOTE: These options are not officially
                supported, their behavior experimental, and may change without notice.
        exclude_novel_nominals_from_uniqueness_check : bool, default False
            If True, will exclude features which have a subtype defined in their feature
            attributes from the uniqueness check that happens when ``generate_new_cases``
            is True. Only applies to generative reacts.
        feature_bounds_map : map of str -> map of str -> object, optional
            See parameter ``feature_bounds_map`` in :meth:`react`.
        feature_post_process_code_map : dict of str, optional
            A mapping of feature name to custom code strings that will be
            evaluated to update the value of the feature they are mapped from.
            The custom code is evaluated just after a feature value is predicted
            or synthesized to update the value of the feature, meaning that the
            resulting value will be used as part of the context for following
            action features. The custom code will have access to all context
            feature values and previously generated action feature values of
            the time-step being generated, as well as the feature values of all
            previously generated time-steps.
        filter_fanout_values : bool, default False
            When true, predictions of features with fanned out values will be
            made while holding out other cases that have the same values
            duplicated.
        final_time_steps: list of object, optional
            The time steps at which to end synthesis. Time-series only.
            Time-series only. Must provide either one for all series, or
            exactly one per series.
        generate_new_cases : {"always", "attempt", "no"}, default "no"
            See parameter ``generate_new_cases`` in :meth:`react`.
        goal_features_map : dict of dict, optional
            See parameter ``goal_features_map`` in :meth:`react`.
        init_time_steps: list of object, optional
            The time steps at which to begin synthesis. Time-series only.
            Time-series only. Must provide either one for all series, or
            exactly one per series.
        initial_batch_size: int, optional
            The number of series to react to in the first batch. If unspecified,
            the number will be determined automatically by the client. The
            number of series in following batches will be automatically
            adjusted. This value is ignored if ``batch_size`` is specified.
        input_is_substituted : bool, default False
            See parameter ``input_is_substituted`` in :meth:`react`.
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
        mutate_schema_features : list of str, optional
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
            See parameter ``new_case_threshold`` in :meth:`react`.
        num_series_to_generate : int, default 1
            The number of series to generate when desired conviction is specified.
        ordered_by_specified_features : bool, default False
            See parameter ``ordered_by_specified_features`` in :meth:`react`.
        output_new_series_ids : bool, default True
            If True, series ids are replaced with unique values on output.
            If False, will maintain or replace ids with existing trained values,
            but also allows output of series with duplicate existing ids.
        preserve_feature_values : list of str, optional
            See parameter ``preserve_feature_values`` in :meth:`react`.
        progress_callback : callable, optional
            A callback method that will be called before each
            batched call to react series and at the end of reacting. The method
            is given a ProgressTimer containing metrics on the progress and
            timing of the react series operation, and the batch result.
        series_context_features : list of str, optional
            List of context features corresponding to ``series_context_values``.
        series_context_values : list of list of list of object or list of DataFrame, optional
            3d-list of context values, one for each feature for each
            row for each series. If ``continue_series`` is True, then this data will be
            forecasted, otherwise this data will condition each row of the generated series.
            If specified and not forecasting, then ``max_series_lengths`` are ignored.
        series_id_features: list of str, optional
            The names of the features used to uniquely identify the cases that make up a series
            trained into the Trainee. The order of feature names must correspond to the order
            of values given in the sub-lists of ``series_id_values``.
        series_id_values: list of list of object, optional
            A 2D list of ID feature values that each uniquely identify the cases of a trained
            series. Used in combination with ``continue_series`` to select trained series to
            forecast.
        series_id_tracking : {"fixed", "dynamic", "no"}, default "fixed"
            Controls how closely generated series should follow existing series (plural).

            - If "fixed", tracks the particular relevant series ID.
            - If "dynamic", tracks the particular relevant series ID, but is allowed to
              change the series ID that it tracks based on its current context.
            - If "no", does not track any particular series ID.
        series_index : str, default ".series"
            When set to a string, will include the series index as a
            column in the returned DataFrame using the column name given.
            If set to None, no column will be added.
        series_stop_maps : list of map of str -> dict, optional
            Map of series stop conditions. Must provide either exactly one to
            use for all series, or one per series.

            .. TIP::
                Stop series when value exceeds max or is smaller than min::

                    {"feature_name":  {"min" : 1, "max": 2}}

                Stop series when feature value matches any of the values
                listed::

                    {"feature_name":  {"values": ["val1", "val2"]}}

        substitute_output : bool, default True
            See parameter ``substitute_output`` in :meth:`react`.
        suppress_warning : bool, default False
            See parameter ``suppress_warning`` in :meth:`react`.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        use_aggregation_based_differential_privacy : bool, default False
            See parameter ``use_aggregation_based_differential_privacy`` in
            :meth:`react`.
        use_all_features: bool, default True
            If True, values are generated for every trained feature and derived feature
            internally during the generation of the series. If False, then values are only
            generated for features specified as action features and the features necessary
            to derive them, reducing the expected runtime but possibly reducing accuracy.
        use_case_weights : bool, optional
            See parameter ``use_case_weights`` in :meth:`react`.
        use_differential_privacy : bool, default False
            See parameter ``use_differential_privacy`` in :meth:`react`.
        weight_feature : str, optional
            See parameter ``weight_feature`` in :meth:`react`.

        Returns
        -------
        Reaction
            A MutableMapping (dict-like) with these keys -> values:
                action -> DataFrame
                    A data frame of action values.

                details -> dict or list
                    An aggregated list of any requested details.
        """
        if self.id:
            return self.client.react_series(  # pyright: ignore[reportAttributeAccessIssue]
                trainee_id=self.id,
                action_features=action_features,
                batch_size=batch_size,
                constraints=constraints,
                continue_series=continue_series,
                derived_action_features=derived_action_features,
                derived_context_features=derived_context_features,
                desired_conviction=desired_conviction,
                details=details,
                exclude_novel_nominals_from_uniqueness_check=exclude_novel_nominals_from_uniqueness_check,
                feature_bounds_map=feature_bounds_map,
                feature_post_process_code_map=feature_post_process_code_map,
                filter_fanout_values=filter_fanout_values,
                final_time_steps=final_time_steps,
                generate_new_cases=generate_new_cases,
                goal_features_map=goal_features_map,
                init_time_steps=init_time_steps,
                initial_batch_size=initial_batch_size,
                input_is_substituted=input_is_substituted,
                leave_series_out=leave_series_out,
                max_series_lengths=max_series_lengths,
                mutate_schema_features=mutate_schema_features,
                new_case_min_distance_ratio=new_case_min_distance_ratio,
                new_case_threshold=new_case_threshold,
                num_series_to_generate=num_series_to_generate,
                ordered_by_specified_features=ordered_by_specified_features,
                output_new_series_ids=output_new_series_ids,
                preserve_feature_values=preserve_feature_values,
                progress_callback=progress_callback,
                series_context_features=series_context_features,
                series_context_values=series_context_values,
                series_id_features=series_id_features,
                series_id_tracking=series_id_tracking,
                series_id_values=series_id_values,
                series_index=series_index,
                series_stop_maps=series_stop_maps,
                substitute_output=substitute_output,
                suppress_warning=suppress_warning,
                task_id=task_id,
                use_aggregation_based_differential_privacy=use_aggregation_based_differential_privacy,
                use_all_features=use_all_features,
                use_case_weights=use_case_weights,
                use_differential_privacy=use_differential_privacy,
                weight_feature=weight_feature,
            )
        else:
            raise ValueError("Trainee ID is needed for react_series.")

    def react_series_stationary(
        self,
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
            See parameter ``goal_features_map`` in :meth:`react_series`.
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

        """
        if self.id:
            return self.client.react_series_stationary(  # pyright: ignore[reportAttributeAccessIssue]
                trainee_id=self.id,
                action_features=action_features,
                batch_size=batch_size,
                constraints=constraints,
                context_features=context_features,
                desired_conviction=desired_conviction,
                goal_features_map=goal_features_map,
                initial_batch_size=initial_batch_size,
                input_is_substituted=input_is_substituted,
                progress_callback=progress_callback,
                series_context_features=series_context_features,
                series_context_values=series_context_values,
                series_id_features=series_id_features,
                series_id_values=series_id_values,
                task_id=task_id,
                use_aggregation_based_differential_privacy=use_aggregation_based_differential_privacy,
                use_case_weights=use_case_weights,
                use_derived_ts_features=use_derived_ts_features,
                use_differential_privacy=use_differential_privacy,
                weight_feature=weight_feature,
            )
        else:
            raise ValueError("Trainee ID is needed for react_series_stationary.")

    def impute(
        self,
        *,
        batch_size: int = 1,
        features: Collection[str] | None = None,
        features_to_impute: Collection[str] | None = None,
        task_id: str | None = None,
    ):
        """
        Impute (fill) the missing values for the specified features_to_impute.

        If no ``features`` are specified, will use all features in the trainee
        for imputation. If no ``features_to_impute`` are specified, will impute
        all features specified by ``features``.

        Parameters
        ----------
        batch_size : int, default 1
            Larger batch size will increase speed but decrease
            accuracy. Batch size indicates how many rows to fill before
            recomputing conviction.

            The default value (which is 1) should return the best accuracy but
            might be slower. Higher values should improve performance but may
            decrease accuracy of results.
        features : Collection of str, optional
            A list of feature names to use for imputation. If not specified,
            all features will be used.
        features_to_impute : Collection of str, optional
            A list of feature names to impute. If not specified, features
            will be used.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.impute(
                trainee_id=self.id,
                batch_size=batch_size,
                features=features,
                features_to_impute=features_to_impute,
                task_id=task_id,
            )
        else:
            raise AssertionError("Client must have 'impute' method")

    def remove_cases(
        self,
        num_cases: int | None = None,
        *,
        case_indices: CaseIndices | None = None,
        condition: Mapping[str, Any] | None = None,
        condition_session: str | BaseSession | None = None,
        distribute_weight_feature: str | None = None,
        precision: Precision | None = None,
    ) -> int:
        """
        Remove training cases from the trainee.

        The training cases will be completely purged from the model and
        the model will behave as if it had never been trained with them.

        Parameters
        ----------
        num_cases : int, optional
            The limit on the number of cases to remove. If ``num_cases`` is
            unspecified and ``case_indices`` is unspecified, then up to
            :math:``k`` cases will be removed if ``precision`` is "similar" or
            no limit if ``precision`` is "exact".
            Ignored if case_indices is specified.
        case_indices : list of tuples
            A list of tuples containing session ID and session training index
            for each case to be removed.
        condition : dict, optional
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
                Example 1 - Remove all cases with missing values for ``feature_name``::

                    condition = {"feature_name": None}

                Example 2 - Remove cases that have the value 10::

                    condition = {"feature_name": 10}

                Example 3 - Remove cases that have a value in range [10, 20]::

                    condition = {"feature_name": [10, 20]}

                Example 4 - Remove cases that match one of ['a', 'c', 'e']::

                    condition = {"feature_name": ['a', 'c', 'e']}

        condition_session : str or Session, optional
            If specified, ignores the condition and operates on cases for
            the specified session id or Session instance. Ignored if
            case_indices is specified.
        distribute_weight_feature : str, optional
            When specified, will distribute the removed cases' weights
            from this feature into their neighbors.
        precision : {"exact", "similar"}, optional
            The precision to use when removing the cases. If not specified
            "exact" will be used. Ignored if case_indices is specified.

        Returns
        -------
        int
            The number of cases removed.
        """
        if isinstance(condition_session, BaseSession):
            condition_session_id = condition_session.id
        else:
            condition_session_id = condition_session
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.remove_cases(
                trainee_id=self.id,
                num_cases=num_cases,
                case_indices=case_indices,
                condition=condition,
                condition_session=condition_session_id,
                distribute_weight_feature=distribute_weight_feature,
                precision=precision,
            )
        else:
            raise AssertionError("Client must have 'remove_cases' method")

    def edit_cases(
        self,
        feature_values: TabularData2D,
        *,
        case_indices: CaseIndices | None = None,
        condition: Mapping[str, Any] | None = None,
        condition_session: str | BaseSession | None = None,
        features: Collection[str] | None = None,
        num_cases: int | None = None,
        precision: Precision | None = None
    ) -> int:
        """
        Edit feature values for the specified cases.

        Updates the accumulated data mass for the model proportional to the
        number of cases and features modified.

        Parameters
        ----------
        feature_values : DataFrame or 2-dimensional list of object
            The feature values to edit the case(s) with. If specified as a list,
            the order corresponds with the order of the ``features`` parameter.
            If specified as a DataFrame, only the first row will be used.
        case_indices : Sequence of (str, int), optional
            An iterable of Sequences containing the session id and index, where
            index is the original 0-based index of the case as it was trained
            into the session. This explicitly specifies the cases to edit. When
            specified, ``condition`` and ``condition_session`` are ignored.
        condition : map of str -> object, optional
            A condition map to select which cases to edit. Ignored when
            ``case_indices`` are specified.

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

        condition_session : str or Session, optional
            If specified, ignores the condition and operates on all cases for
            the specified session id or Session instance.
        features : Collection of str, optional
            The names of the features to edit. Required when ``feature_values``
            is not specified as a DataFrame.
        num_cases : int, optional
            The maximum amount of cases to edit. If not specified, the limit
            will be k cases if precision is "similar", or no limit if precision
            is "exact".
        precision : str, optional
            The precision to use when removing the cases. Options are 'exact'
            or 'similar'. If not specified "exact" will be used.

        Returns
        -------
        int
            The number of cases modified.
        """
        if isinstance(condition_session, BaseSession):
            condition_session_id = condition_session.id
        else:
            condition_session_id = condition_session
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.edit_cases(
                trainee_id=self.id,
                case_indices=case_indices,
                condition=condition,
                condition_session=condition_session_id,
                features=features,
                feature_values=feature_values,
                num_cases=num_cases,
                precision=precision,
            )
        else:
            raise AssertionError("Client must have the 'edit_cases' method.")

    def adjust_case_weights(
        self,
        factor: float,
        *,
        case_indices: CaseIndices | None = None,
        condition: Mapping[str, Any] | None = None,
        weight_feature: str | None = None,
    ) -> None:
        """
        Multiply the weights of the specified cases by a factor.

        If neither ``case_indices`` nor ``condition`` is specified, the weights
        of all cases are adjusted. Cases without a value for the weight feature
        are initialized with a weight of 1 before being adjusted.

        Parameters
        ----------
        factor : float
            The factor to multiply the specified cases' weights by.
        case_indices : CaseIndices or Sequence of (str, int), optional
            An iterable of Sequences containing the session id and index, where
            index is the original 0-based index of the case as it was trained
            into the session. This explicitly specifies the cases to adjust.
            May not be specified with ``condition``.
        condition : map of str -> object, optional
            A condition map to select which cases to adjust. May not be
            specified with ``case_indices``.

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
        if isinstance(self.client, AbstractHowsoClient) and hasattr(self.client, "adjust_case_weights"):
            self.client.adjust_case_weights(
                trainee_id=self.id,
                factor=factor,
                case_indices=case_indices,
                condition=condition,
                weight_feature=weight_feature,
            )
        else:
            raise AssertionError("Client must have the 'adjust_case_weights' method.")

    def get_sessions(self) -> list[dict[str, str]]:
        """
        Get all session ids of the trainee.

        Returns
        -------
        list of dict of str -> str
            A list of dicts with keys "id" and "name" for each session
            in the model.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_sessions(self.id)
        else:
            raise AssertionError("Client must have the 'get_sessions' method.")

    def delete_session(self, target_session: str | BaseSession):
        """
        Delete a session from the trainee.

        Parameters
        ----------
        target_session : str or Session
            The id or instance of the session to remove from the model.
        """
        if isinstance(target_session, BaseSession):
            session_id = target_session.id
        else:
            session_id = target_session
        if isinstance(self.client, AbstractHowsoClient):
            self.client.delete_session(trainee_id=self.id, target_session=session_id)
        else:
            raise AssertionError("Client must have the 'delete_session' method.")

    def get_session_indices(self, session: str | BaseSession) -> Index:
        """
        Get all session indices for a specified session.

        Parameters
        ----------
        session : str or Session
            The id or instance of the session to retrieve indices for from
            the model.

        Returns
        -------
        Index or list of int
            An index of the session indices for the requested session.
        """
        if isinstance(session, BaseSession):
            session_id = session.id
        else:
            session_id = session
        if isinstance(self.client, HowsoPandasClientMixin):
            return self.client.get_session_indices(
                trainee_id=self.id,
                session=session_id,
            )
        else:
            raise AssertionError("Client must have the 'get_session_indices' method.")

    def get_session_training_indices(self, session: str | BaseSession) -> Index:
        """
        Get all session training indices for a specified session.

        Parameters
        ----------
        session : str or Session
            The id or instance of the session to retrieve training indices for
            from the model.

        Returns
        -------
        Index or list of int
            An index of the session training indices for the requested session.
        """
        if isinstance(session, BaseSession):
            session_id = session.id
        else:
            session_id = session
        if isinstance(self.client, HowsoPandasClientMixin):
            return self.client.get_session_training_indices(
                trainee_id=self.id,
                session=session_id,
            )
        else:
            raise AssertionError("Client must have the 'get_session_training_indices' method.")

    def get_cases(
        self,
        *,
        case_indices: CaseIndices | None = None,
        condition: Mapping[str, Any] | None = None,
        features: Collection[str] | None = None,
        indicate_imputed: bool = False,
        num_cases: int | None = None,
        precision: Precision | None = None,
        session: str | BaseSession | None = None,
        sort_by: Collection[SortByFeature] | None = None,
    ) -> DataFrame:
        """
        Get the trainee's cases.

        .. NOTE::
            The order of the cases returned by this method is not guaranteed to
            be the same as the order they were trained. However, the ".session"
            and ".session_training_index" features may be requested, which will
            provide the session id and the numeric index (or order) within that
            session the cases were trained (respectively).

        Parameters
        ----------
        case_indices : Sequence of (str, int), optional
            List of tuples, of session id and index, where index is the
            original 0-based index of the case as it was trained into the
            session. If specified, returns only these cases and ignores the
            session parameter.

            .. NOTE::
                If case_indices are provided, condition (and precision)
                are ignored.

        condition : dict, optional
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

            .. NOTE::
                This option will be ignored if case_indices is supplied.

            .. TIP::
                Example 1 - Retrieve all values belonging to ``feature_name``::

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

        features : Collection of str, optional
            A list of feature names to return values for in leu of all
            default features.

            Built-in features that are available for retrieval:

                | **.session** - The session id the case was trained under.
                | **.session_training_index** - 0-based original index of the
                  case, ordered by training during the session; is never
                  changed.

        indicate_imputed : bool, default False
            If True, an additional value will be appended to the cases
            indicating if the case was imputed.

        num_cases : int, default None
            The maximum amount of cases to retrieve. If not specified, the limit
            will be k cases if precision is "similar", or no limit if precision
            is "exact".
        precision : str, default None
            The precision to use when retrieving the cases via condition.
            Options are 'exact' or 'similar'. If not specified, "exact" will
            be used.
        session : str or Session, optional
            The id or instance of the session to retrieve training indices for
            from the model.
        sort_by : Collection of SortByFeature, optional
            Feature sorting criteria, in order of precedence, to be applied to the resulting cases.

        Returns
        -------
        DataFrame
            The trainee's cases.

        Examples
        --------
        >>> # Get sorted cases by session
        >>> cases = trainee.get_cases(
        >>>     features=[".session", ".session_training_index", "a", "b"]
        >>> )
        >>> cases = cases.sort_values(by=[".session", ".session_training_index"])
        >>> cases = cases.reset_index(drop=True)
        """
        if isinstance(session, BaseSession):
            session_id = session.id
        else:
            session_id = session
        if not self.id:
            raise ValueError("Trainee ID is needed for 'get_cases'.")
        if isinstance(self.client, HowsoPandasClientMixin):
            return self.client.get_cases(
                trainee_id=self.id,
                features=features,
                case_indices=case_indices,
                indicate_imputed=indicate_imputed,
                session=session_id,
                condition=condition,
                num_cases=num_cases,
                precision=precision,
                sort_by=sort_by,
            )
        else:
            raise AssertionError("Client must have the 'get_cases' method.")

    def get_extreme_cases(
        self,
        *,
        features: Collection[str] | None = None,
        num: int,
        sort_feature: str,
    ) -> DataFrame:
        """
        Get the trainee's extreme cases.

        Parameters
        ----------
        features : Collection of str, optional
            The features to include in the case data.
        num : int
            The number of cases to get.
        sort_feature : str
            The name of the feature by which extreme cases are sorted.

        Returns
        -------
        DataFrame
            The trainee's extreme cases.
        """
        if not self.id:
            raise ValueError("Trainee ID is needed for 'get_extreme_cases'.")
        if isinstance(self.client, HowsoPandasClientMixin):
            return self.client.get_extreme_cases(
                trainee_id=self.id,
                features=features,
                num=num,
                sort_feature=sort_feature
            )
        else:
            raise AssertionError("Client must have the 'get_extreme_cases' method.")

    def get_num_training_cases(self) -> int:
        """
        Return the number of trained cases for the trainee.

        Returns
        -------
        int
            The number of trained cases.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_num_training_cases(self.id)
        else:
            raise AssertionError("Client must have the 'get_num_training_cases' method.")

    def get_trainee_mass(self) -> float:
        """
        Return the mass as the total of all the summed up case weights of
        all the cases in the Trainee.

        Returns
        -------
        float
            The mass of cases in the trainee
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_trainee_mass(self.id)
        else:
            raise AssertionError("Client must have the 'get_trainee_mass' method.")

    def get_num_lags_needed(
        self,
        *,
        action_features: t.Optional[Collection[str]] = None,
        context_features: t.Optional[Collection[str]] = None,
    ) -> int:
        """
        Return the number of lagged timesteps recommended for a query with the given features.

        Parameters
        ----------
        action_features : collection of str, optional
            The features that are to be predicted or generated in the desired operation.
        context_features : collection of str, optional
            The features that are to be used as contexts in the desired operation.

        Returns
        -------
        int
            The number of lagged timesteps recommended for use.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_num_lags_needed(
                self.id,
                action_features=action_features,
                context_features=context_features
            )
        else:
            raise AssertionError("Client must have the 'get_num_lags_needed' method.")

    def add_feature(
        self,
        feature_name: str,
        *,
        case_indices: CaseIndices | None = None,
        condition_session: str | BaseSession | None = None,
        condition: Mapping[str, Any] | None = None,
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
        if isinstance(condition_session, BaseSession):
            condition_session_id = condition_session.id
        else:
            condition_session_id = condition_session
        if isinstance(self.client, AbstractHowsoClient):
            if self.id:
                self.client.add_feature(
                    trainee_id=self.id,
                    feature_name=feature_name,
                    case_indices=case_indices,
                    condition_session=condition_session_id,
                    condition=condition,
                    default_value=default_value,
                    feature_attributes=feature_attributes,
                    overwrite=overwrite,
                    values=values,
                )
                self._features = self.client.resolve_feature_attributes(self.id)
            else:
                raise ValueError("Trainee ID is needed for 'add_feature'.")
        else:
            raise AssertionError("Client must have the 'add_feature' method.")

    def remove_feature(
        self,
        feature: str,
        *,
        condition: Mapping[str, Any] | None = None,
        condition_session: str | BaseSession | None = None,
    ):
        """
        Remove a feature from the trainee.

        Updates the accumulated data mass for the model proportional to the
        number of cases modified.

        Parameters
        ----------
        feature : str
            The name of the feature to remove.
        condition : map of str -> object, optional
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
                For instance to remove the ``length`` feature only when the
                value is between 1 and 5::

                    condition = {"length": [1, 5]}

        condition_session : str or Session, optional
            If specified, ignores the condition and operates on cases for the
            specified session id or Session instance.
        """
        if isinstance(condition_session, BaseSession):
            condition_session_id = condition_session.id
        else:
            condition_session_id = condition_session
        if isinstance(self.client, AbstractHowsoClient):
            if self.id:
                self.client.remove_feature(
                    trainee_id=self.id,
                    condition=condition,
                    condition_session=condition_session_id,
                    feature=feature,
                )
                self._features = self.client.resolve_feature_attributes(self.id)
            else:
                raise ValueError("Trainee ID is needed for 'remove_feature'.")
        else:
            raise AssertionError("Client must have the 'remove_feature' method.")

    def remove_series_store(self, series: str | None = None):
        """
        Clear stored series from trainee.

        Parameters
        ----------
        series : str, optional
            Series id to clear. If not provided, clears the entire
            series store for the trainee.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.remove_series_store(trainee_id=self.id, series=series)
        else:
            raise AssertionError("Client must have the 'remove_series_store' method.")

    def append_to_series_store(
        self,
        series: str,
        contexts: TabularData2D,
        *,
        context_features: Collection[str] | None = None,
    ):
        """
        Append the specified contexts to a series store.

        For use with train series.

        Parameters
        ----------
        series : str
            The name of the series store to append to.
        contexts : DataFrame or 2-dimensional list of object
            The list of context values to append to the series.
            When the value is a DataFrame, the value will be used to populate
            both `context_values` and `context_features` parameters of the Engine.
            When the value is a list, `context_features` must also be specified.
        context_features : Collection of str, optional
            The feature names corresponding to context values. If `contexts`
            is a DataFrame, overrides what columns will be used in `context_values`
            supplied to the Engine.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.append_to_series_store(
                trainee_id=self.id,
                series=series,
                contexts=contexts,
                context_features=context_features,
            )
        else:
            raise AssertionError("Client must have the 'append_to_series_store' method.")

    def set_substitute_feature_values(
        self, substitution_value_map: Mapping[str, Mapping[str, Any]]
    ):
        """
        Set a substitution map for use in extended nominal generation.

        Parameters
        ----------
        substitution_value_map : map of str -> map of str -> any
            A dictionary of feature name to a dictionary of feature value to
            substitute feature value.

            If this dict is None, all substitutions will be disabled and
            cleared. If any feature in the ``substitution_value_map`` has
            features mapping to ``None`` or ``{}``, substitution values will
            immediately be generated.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.set_substitute_feature_values(
                trainee_id=self.id, substitution_value_map=substitution_value_map
            )
        else:
            raise AssertionError("Client must have the 'set_substitute_feature_values' method.")

    def get_substitute_feature_values(
        self,
        *,
        clear_on_get: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """
        Get a substitution map for use in extended nominal generation.

        Parameters
        ----------
        clear_on_get : bool, default True
            Clears the substitution values map in the trainee upon retrieving
            them. This is done if it is desired to prevent the substitution
            map from being persisted. If set to False, the model will not be
            cleared which preserves substitution mappings if the model is
            saved; representing a potential privacy leak should the
            substitution map be made public.

        Returns
        -------
        dict of str -> dict of str -> any
            A dictionary of feature name to a dictionary of feature value to
            substitute feature value.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_substitute_feature_values(
                trainee_id=self.id, clear_on_get=clear_on_get
            )
        else:
            raise AssertionError("Client must have the 'get_substitute_feature_values' method.")

    def react_group(
        self,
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
        Compute specified data for a **set** of cases.

        Return the list of familiarity convictions (and optionally, distance
        contributions or :math:`p` values) for each set.

        Parameters
        ----------
        action_features : list of str, optional
            A list of features whose values should be predicted for
            each group. Each group of cases gets a single action value for each
            feature. Predictions are made holding out the rest of the group.
        case_indices : list of lists of lists of tuples of {str, int}, optional
            A list of lists of case indices tuples containing the session ID and
            the session training indices that uniquely identify trained cases.
            Each sublist defines a set of trained cases to react to. Only one of
            ``case_indices``, ``conditions``, or ``new_cases`` may be specified.
        conditions: list of Mapping, optional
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
            A list of feature names to consider while calculating convictions.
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
        new_cases : list of DataFrame or 3-dimensional list of object, optional
            Specify a **set** using a list of cases to compute the conviction of
            groups of cases as shown in the following example. If given as a list,
            feature values in each list representing a case should be ordered
            following the order of feature names given to the "features"
            parameter. Only one of ``case_indices``, ``conditions``, or
            ``new_cases`` may be specified.

            When using a time-series Trainee, derived feature values will be
            computed for the given data for each group if no derived feature
            values are given.

            Example::

                new_cases = [
                    [[1, 2, 3], [4, 5, 6], [7, 8, 9]], # Group 1
                    [[1, 2, 3]], # Group 2
                ]

        p_value_of_addition : bool, default False
            If true will output :math:`p` value of addition.
        p_value_of_removal : bool, default False
            If true will output :math:`p` value of removal.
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
            When True, will scale influence weights by each case's
            ``weight_feature`` weight. If unspecified, case weights will
            be used if the Trainee has them.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.

        Returns
        -------
        DataFrame
            The conviction of grouped cases.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.react_group(
                trainee_id=self.id,
                action_features=action_features,
                case_indices=case_indices,
                conditions=conditions,
                context_features=context_features,
                details=details,
                features=features,
                filter_fanout_values=filter_fanout_values,
                group_id_features=group_id_features,
                isolation_distance_contributions=isolation_distance_contributions,
                distance_contributions=distance_contributions,
                familiarity_conviction_addition=familiarity_conviction_addition,
                familiarity_conviction_removal=familiarity_conviction_removal,
                kl_divergence_addition=kl_divergence_addition,
                kl_divergence_removal=kl_divergence_removal,
                new_cases=new_cases,
                p_value_of_addition=p_value_of_addition,
                p_value_of_removal=p_value_of_removal,
                residual_contributions=residual_contributions,
                similarity_conviction=similarity_conviction,
                task_id=task_id,
                use_case_weights=use_case_weights,
                weight_feature=weight_feature,
            )
        else:
            raise AssertionError("Client must have the 'react_group' method.")

    def get_feature_conviction(
        self,
        *,
        action_features: Collection[str] | None = None,
        familiarity_conviction_addition: bool = True,
        familiarity_conviction_removal: bool = False,
        features: Collection[str] | None = None,
        use_case_weights: bool | None = None,
        weight_feature: str | None = None,
    ) -> DataFrame:
        """
        Get familiarity conviction for features in the model.

        Parameters
        ----------
        action_features : Collection of str, optional
            The feature names to be treated as action features during
            conviction calculation in order to determine the conviction
            of each feature against the set of action_features. If not
            specified, conviction is computed for each feature against the
            rest of the features as a whole.
        familiarity_conviction_addition : bool, default True
            Calculate and output familiarity conviction of adding the
            specified cases.
        familiarity_conviction_removal : bool, default False
            Calculate and output familiarity conviction of removing
            the specified cases.
        features : Collection of str, optional
            The feature names to calculate convictions for. At least 2 features
            are required to get familiarity conviction. If not specified all
            features will be used.
        use_case_weights : bool, optional
            When True, will scale influence weights by each case's
            ``weight_feature`` weight. If unspecified, case weights will
            be used if the Trainee has them.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.

        Returns
        -------
        DataFrame
            A DataFrame containing the familiarity conviction rows to feature
            columns.
        """
        if isinstance(self.client, HowsoPandasClientMixin):
            return self.client.get_feature_conviction(
                trainee_id=self.id,
                action_features=action_features,
                familiarity_conviction_addition=familiarity_conviction_addition,
                familiarity_conviction_removal=familiarity_conviction_removal,
                features=features,
                use_case_weights=use_case_weights,
                weight_feature=weight_feature,
            )
        else:
            raise AssertionError("Client must have the 'get_feature_conviction' method.")

    def get_marginal_stats(
        self,
        *,
        condition: Mapping[str, Any] | None = None,
        features: Collection[str] | None = None,
        num_cases: int | None = None,
        precision: Precision | None = None,
        weight_feature: str | None = None,
    ) -> DataFrame:
        """
        Get marginal stats of features.

        Parameters
        ----------
        condition : map of str -> any, optional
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
            "similar". Only used if ``condition`` is not None.
        precision : {"exact", "similar"}, optional
            The precision to use when selecting cases with the condition.
            Options are 'exact' or 'similar'. If not specified "exact" will be
            used. Only used if ``condition`` is not None.
        weight_feature : str, optional
            When specified, will attempt to return stats that were computed
            using this weight_feature.

        Returns
        -------
        DataFrame
            A DataFrame of feature name columns to stat value rows. Indexed
            by the stat type. The return type depends on the underlying client.
        """
        if isinstance(self.client, HowsoPandasClientMixin):
            return self.client.get_marginal_stats(
                trainee_id=self.id,
                features=features,
                condition=condition,
                num_cases=num_cases,
                precision=precision,
                weight_feature=weight_feature
            )
        else:
            raise AssertionError("Client must have the 'get_marginal_stats' method.")

    @overload
    def get_value_masses(  # pyright: ignore[reportOverlappingOverload]
        self,
        features: str,
        *,
        condition: Mapping | None = None,
        minimum_mass_threshold: float = 0.0,
        precision: Precision | None = "exact",
        weight_feature: str | None = None
    ) -> ValueMasses:
        ...

    @overload
    def get_value_masses(
        self,
        features: Collection[str],
        *,
        condition: Mapping | None = None,
        minimum_mass_threshold: float = 0.0,
        precision: Precision | None = "exact",
        weight_feature: str | None = None
    ) -> dict[str, ValueMasses]:
        ...

    def get_value_masses(
        self,
        features: str | Collection[str],
        *,
        condition: Mapping | None = None,
        minimum_mass_threshold: float = 0.0,
        precision: Precision | None = "exact",
        weight_feature: str | None = None
    ) -> ValueMasses | dict[str, ValueMasses]:
        """
        Get the unique values and their respective masses for each specified feature.

        Parameters
        ----------
        features : str | Collection[str]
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
        ValueMasses | dict[str, ValueMasses]
            If only a single feature is given, then a single dictionary
            describing the value masses is returned, otherwise a dict is
            returned with value masses for each specified feature. In the
            per-feature dict, "values" maps to a DataFrame where each row
            contains a unique feature value and its mass. When
            ``minimum_mass_threshold`` is greater than zero, "remaining" maps
            to a single value that is the sum of all omitted feature value
            masses.
        """
        if isinstance(self.client, HowsoPandasClientMixin):
            value_masses_response =  self.client.get_value_masses(
                self.id,
                features=[features] if isinstance(features, str) else features,
                condition=condition,
                minimum_mass_threshold=minimum_mass_threshold,
                precision=precision,
                weight_feature=weight_feature
            )
            if isinstance(features, str):
                # Single feature flow
                return value_masses_response[features]
            else:
                return value_masses_response

        else:
            raise AssertionError("Client must have the `get_value_masses` method.")

    def react_into_features(
        self,
        *,
        analyze: bool | None = None,
        clustering: bool = False,
        clustering_min_cluster_mass: float | None = None,
        distance_contribution: str | bool = False,
        familiarity_conviction_addition: str | bool = False,
        familiarity_conviction_removal: str | bool = False,
        features: Collection[str] | None = None,
        filter_fanout_values: bool = False,
        influence_weight_entropy: str | bool = False,
        overwrite: bool = False,
        p_value_of_addition: str | bool = False,
        p_value_of_removal: str | bool = False,
        residual_contribution: bool | str = False,
        similarity_conviction: str | bool = False,
        task_id: str | None = None,
        use_case_weights: bool | None = None,
        weight_feature: str | None = None,
    ):
        """
        Calculate conviction and other data and stores them into features.

        Parameters
        ----------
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
            If set to True the values will be stored to the feature
            '.distance_contribution'.
        familiarity_conviction_addition : bool or str, default False
            The name of the feature to store conviction of addition
            values. If set to True the values will be stored to the feature
            '.familiarity_conviction_addition'.
        familiarity_conviction_removal : bool or str, default False
            The name of the feature to store conviction of removal
            values. If set to True the values will be stored to the feature
            '.familiarity_conviction_removal'.
        features : Collection of str, optional
            A list of features to calculate convictions.
        filter_fanout_values : bool, default False
            When true, predictions of features with fanned out values will be
            made while holding out other cases that have the same values
            duplicated. Only used within the computation of residual
            contributions.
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
        residual_contribution : bool or str, default False
            The name of the feature to store residual contribution.
            If set to True the values will be stored to the
            feature '.residual_contribution'.
        similarity_conviction : bool or str, default False
            The name of the feature to store similarity conviction
            values. If set to True the values will be stored to the feature
            '.similarity_conviction'.
        task_id : str, optional
            If provided, should be a short, unique identifier that can be used
            with ``get_progress`` if concurrent progress updates are desired.
        use_case_weights : bool, optional
            When True, will scale influence weights by each case's
            ``weight_feature`` weight. If unspecified, case weights will
            be used if the Trainee has them.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.react_into_features(
                trainee_id=self.id,
                analyze=analyze,
                clustering=clustering,
                clustering_min_cluster_mass=clustering_min_cluster_mass,
                distance_contribution=distance_contribution,
                familiarity_conviction_addition=familiarity_conviction_addition,
                familiarity_conviction_removal=familiarity_conviction_removal,
                influence_weight_entropy=influence_weight_entropy,
                overwrite=overwrite,
                p_value_of_addition=p_value_of_addition,
                p_value_of_removal=p_value_of_removal,
                residual_contribution=residual_contribution,
                similarity_conviction=similarity_conviction,
                features=features,
                filter_fanout_values=filter_fanout_values,
                task_id=task_id,
                use_case_weights=use_case_weights,
                weight_feature=weight_feature,
            )
            self._features = self.client.resolve_feature_attributes(self.id)
        else:
            raise AssertionError("Client must have the 'react_into_features' method.")

    def react_aggregate(
        self,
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
    ) -> AggregateReaction:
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
        context_features : Collection of str, optional
            List of features names to use as contexts for
            computations. Default is all trained non-unique features if
            unspecified.
        dataparameters_param_path : Collection of str, optional.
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
            - feature_full_accuracy_contributions_permutation : bool, optional
                Compute accuracy contributions by scrambling each feature and
                using the full set of remaining context features for each
                prediction.
            - feature_full_prediction_contributions : bool, optional
                For each feature in ``context_features``, use the full set of all other
                context features to compute the mean absolute delta between
                prediction of ``feature_influences_action_feature`` with and without
                the context features in the model. Returns the mean absolute delta
                under the key 'feature_full_prediction_contributions' and returns the mean
                delta under the key 'feature_full_directional_prediction_contributions'.
                Note: not recommended for semi-structured data action features due to weak signal
                caused by its high dimensionality, accuracy contributions should be computed instead.
                Contributions returned are a list where the first entry is the value prediction contribution
                and the second is the prediction contribution for the null probability for continuous features.
            - feature_full_residuals : bool, optional
                For each feature in ``action_features``, use the context features to predict
                the feature and return the mean absolute error. When ``prediction_stats`` in
                the ``details`` parameter is true, the Trainee will also calculate
                the full feature residuals. Residuals returned are a list where the first entry
                is the value residual and the second entry is the residual of predicting null-ness for
                continuous features.
            - feature_robust_accuracy_contributions : bool, optional
                Compute accuracy contributions by dropping each feature and
                using the robust (power set/permutations) set of remaining
                context features for each prediction. Contributions returned are a list where the first entry
                is the value accuracy contribution, the second entry is the accuracy contribution for the null
                probability for continuous features, and the third entry is the percent of sampled cases that
                had a null value.
            - feature_robust_accuracy_contributions_permutation : bool, optional
                Compute accuracy contributions by scrambling each feature and
                using the robust (power set/permutations) set of remaining
                context features for each prediction.
            - feature_robust_prediction_contributions : bool, optional
                For each feature in ``context_features``, use the robust (power set/permutation)
                set of all other context_features to compute the mean absolute
                delta between prediction of ``feature_influences_action_feature`` with
                and without the context features in the model. Returns the mean absolute delta
                under the key 'feature_robust_prediction_contributions' and returns the mean
                delta under the key 'feature_robust_directional_prediction_contributions'.
                Note: not recommended for semi-structured data action features due to weak signal
                caused by its high dimensionality, accuracy contributions should be computed instead.
                Contributions returned are a list where the first entry is the value prediction contribution
                and the second is the prediction contribution for the null probability for continuous features.
            - feature_robust_residuals : bool, optional
                For each feature in ``action_features``, use the robust
                (power set/permutations) set of all other context features to predict
                the feature and return the mean absolute error. Residuals returned are a list where the first entry
                is the value residual and second is the residual of predicting null-ness for continuous features.
            - missing_information : bool, optional
                For each feature in ``action_features``, return the average estimated missing information. This is
                computed by measuring the surprisal between the full prediction and the prediction including the true
                value in the context.
            - prediction_stats : bool, optional
                If True outputs full feature prediction stats for all features in
                ``action_features``. The prediction stats returned are set by the
                "selected_prediction_stats" parameter in the `details` parameter.
                Uses full calculations, which uses leave-one-out for features for
                computations.
            - relevant_values : bool or list of strings, optional
                When true outputs a map of each context feature name to a list of relevant values for that
                feature given the context. If a list of feature names, will only output relevant values for
                each feature specified.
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
        features_to_derive: list of str, optional
            List of feature names whose values should be derived rather than interpolated from influential
            cases when predicted. If unspecified, then the features that have derivation logic defined will
            automatically be chosen to be derived. Specifying an empty list will ensure that all features
            are interpolated rather than derived.
        feature_influences_action_feature : str, optional
            When computing feature influences such as accuracy and prediction contributions, use this feature as
            the action feature.  If feature influences ``details`` are selected, this feature must be provided unless
            selecting 'feature_robust_accuracy_contributions'. If 'feature_robust_accuracy_contributions' is selected,
            not providing this feature will return a matrix where each feature is used as an action feature. However,
            providing this feature if 'feature_robust_accuracy_contributions' is selected is still accepted, and will
            return just the feature influences for the selected feature.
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
            stats uses targetless data parameters. Targetless data parameters may also
            be selected using an empty string: "".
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
            ``weight_feature`` weight. If unspecified, case weights will
            be used if the Trainee has them.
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
        value_robust_contributions_num_buckets: int, default 30
            The maximum number of buckets to bin continuous values into when computing the
            "value_robust_accuracy_contributions", "value_robust_prediction_contributions" or
            "value_robust_surprisal_asymmetry" details.
        value_robust_contributions_min_samples: int, default 15
            The minimum number of samples required for a combination of feature values for its
            aggregated measure to be returned when computing the "value_robust_accuracy_contributions",
            "value_robust_prediction_contributions" or "value_robust_surprisal_asymmetry" details.
        value_robust_contributions_min_cases: int or map of str to int, default 15
            The minimum number of unique cases for a given nominal class or continuous bucket to be
            used as a possible feature value when collecting all combinations of feature values in
            the data to report metrics over. May be specified as a single value or a mapping of feature names to
            values defining individual thresholds for each feature. If defined as a mapping, then any features without
            defined thresholds will use a default value of 15.
        weight_feature : str, optional
            The name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.

        Returns
        -------
        AggregateReaction
            A mapping of detail names to the metric results.
        """
        if isinstance(self.client, HowsoPandasClientMixin):
            return self.client.react_aggregate(
                action_features=action_features,
                confusion_matrix_min_count=confusion_matrix_min_count,
                context_features=context_features,
                convergence_min_size=convergence_min_size,
                convergence_samples_growth_rate=convergence_samples_growth_rate,
                convergence_threshold=convergence_threshold,
                dataparameters_param_path=dataparameters_param_path,
                details=details,
                feature_influences_action_feature=feature_influences_action_feature,
                features_to_derive=features_to_derive,
                filter_fanout_values=filter_fanout_values,
                forecast_window_length=forecast_window_length,
                goal_dependent_features=goal_dependent_features,
                goal_features_map=goal_features_map,
                num_robust_accuracy_contributions_permutation_samples=num_robust_accuracy_contributions_permutation_samples,  # noqa: E501
                num_robust_accuracy_contributions_samples=num_robust_accuracy_contributions_samples,
                num_robust_influence_samples_per_case=num_robust_influence_samples_per_case,
                num_robust_influence_samples=num_robust_influence_samples,
                num_robust_prediction_contributions_samples_per_case=num_robust_prediction_contributions_samples_per_case,  # noqa: E501
                num_robust_prediction_contributions_samples=num_robust_prediction_contributions_samples,
                num_robust_residual_samples=num_robust_residual_samples,
                num_samples=num_samples,
                prediction_stats_action_feature=prediction_stats_action_feature,
                sample_with_replacement=sample_with_replacement,
                sub_model_size=sub_model_size,
                task_id=task_id,
                trainee_id=self.id,
                use_case_weights=use_case_weights,
                value_robust_contributions_action_feature=value_robust_contributions_action_feature,
                value_robust_contributions_buckets=value_robust_contributions_buckets,
                value_robust_contributions_features=value_robust_contributions_features,
                value_robust_contributions_min_cases=value_robust_contributions_min_cases,
                value_robust_contributions_min_samples=value_robust_contributions_min_samples,
                value_robust_contributions_num_buckets=value_robust_contributions_num_buckets,
                weight_feature=weight_feature,
            )
        else:
            raise AssertionError("Client must have the 'react_aggregate' method.")

    def get_params(
        self,
        *,
        action_feature: str | None = None,
        context_features: Collection[str] | None = None,
        mode: Mode | None = None,
        weight_feature: str | None = None,
    ) -> dict[str, Any]:
        """
        Get the parameters used by the Trainee.

        If ``action_feature``, ``context_features``, ``mode``, or ``weight_feature``
        are specified, then the best data parameters analyzed in the Trainee are the
        value of the "data_parameters_map" key, otherwise this value will be the
        dictionary containing all the data parameters sets in the Trainee.

        Parameters
        ----------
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
        dict of str -> any
            A dict including the either all of the Trainee's internal
            parameters or only the best data parameters selected using the
            passed parameters.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_params(
                self.id,
                action_feature=action_feature,
                context_features=context_features,
                mode=mode,
                weight_feature=weight_feature,
            )
        else:
            raise AssertionError("Client must have the 'get_params' method.")

    def set_params(self, params: Mapping[str, Any]):
        """
        Set the workflow attributes for the trainee.

        Parameters
        ----------
        params : map of str -> any
            A dictionary in the following format containing the data parameters
            information, which is required, and other parameters which are
            all optional.

            Example::

                {
                    "data_parameters_map": {
                        "targetless": {
                            "f1.f2.f3": {
                                ".none": {
                                    "dt": -1, "p": .1, "k": 8
                                }
                            }
                        }
                    },
                    "auto_analyze_enabled": False,
                    "analyze_threshold": 100,
                    "analyze_growth_factor": 7.389
                }
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.set_params(self.id, params=params)
        else:
            raise AssertionError("Client must have the 'set_params' method.")

    def _update_attributes(self, trainee: BaseTrainee):
        """
        Update the protected attributes of the trainee.

        Parameters
        ----------
        trainee : BaseTrainee
            The base trainee instance.
        """
        for key in self.attribute_map:
            # Update the protected attributes directly since the values
            # have already been validated by the "BaseTrainee" instance
            # and to prevent triggering an API update call
            setattr(self, f"_{key}", getattr(trainee, key))

    def update(self):
        """Update the remote trainee with local state."""
        if (
            getattr(self, "id", None)
            and getattr(self, "_created", False)
            and not getattr(self, "_updating", False)
        ):
            # Only update for trainees that have been created
            try:
                self._updating = True
                trainee = self.to_dict()
                if isinstance(self.client, AbstractHowsoClient):
                    updated_trainee = self.client.update_trainee(trainee)
                else:
                    raise AssertionError("Client must have the 'update_trainee' method.")
                if updated_trainee:
                    self._update_attributes(updated_trainee)
            finally:
                self._updating = False

    def get_pairwise_distances(
        self,
        features: Collection[str] | None = None,
        *,
        use_case_weights: bool | None = None,
        action_feature: str | None = None,
        from_case_indices: CaseIndices | None = None,
        from_values: TabularData2D | None = None,
        to_case_indices: CaseIndices | None = None,
        to_values: TabularData2D | None = None,
        weight_feature: str | None = None,
    ) -> list[float]:
        """
        Compute pairwise distances between specified cases.

        Returns a list of computed distances between each respective pair of
        cases specified in either ``from_values`` or ``from_case_indices`` to
        ``to_values`` or ``to_case_indices``. If only one case is specified in any
        of the lists, all respective distances are computed to/from that one
        case.

        .. NOTE::
            - One of ``from_values`` or ``from_case_indices`` must be specified,
              not both.
            - One of ``to_values`` or ``to_case_indices`` must be specified,
              not both.

        Parameters
        ----------
        features : list of str, optional
            List of feature names to use when computing pairwise distances.
            If unspecified uses all features.
        action_feature : str, optional
            The action feature. If specified, uses targeted data parameters
            used to predict this ``action_feature``, otherwise uses targetless
            data parameters. Targetless data parameters may also be specified using an
            empty string: "".
        from_case_indices : iterable of (str, int), optional
            An Iterable of Sequences, of session id and index, where index
            is the original 0-based index of the case as it was trained into
            the session. If specified must be either length of 1 or match
            length of ``to_values`` or ``to_case_indices``.
        from_values : DataFrame or 2-dimensional list of object, optional
            A 2d-list of case values. If specified must be either length of
            1 or match length of ``to_values`` or ``to_case_indices``.
        to_case_indices : iterable of (str, int), optional
            An Iterable of Sequences, of session id and index, where index
            is the original 0-based index of the case as it was trained into
            the session. If specified must be either length of 1 or match
            length of ``from_values`` or ``from_case_indices``.
        to_values : DataFrame or 2-dimensional list of object, optional
            A 2d-list of case values. If specified must be either length of
            1 or match length of ``from_values`` or ``from_case_indices``.
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            ``weight_feature`` weight. If unspecified, case weights will
            be used if the Trainee has them.
        weight_feature : str, optional
            Name of feature whose values to use as case weights.
            When left unspecified uses the internally managed case weight.

        Returns
        -------
        list of float
            A list of computed pairwise distances between each corresponding
            pair of cases in ``from_case_indices`` and ``to_case_indices``.
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_pairwise_distances(
                self.id,
                features=features,
                action_feature=action_feature,
                from_case_indices=from_case_indices,
                from_values=from_values,
                to_case_indices=to_case_indices,
                to_values=to_values,
                use_case_weights=use_case_weights,
                weight_feature=weight_feature
            )
        else:
            raise AssertionError("Client must have the 'get_pairwise_distances' method.")

    def get_distances(
        self,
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
        specified in ``case_indices`` or from all cases in local model as defined
        by ``feature_values``.

        Parameters
        ----------
        features : Collection of str, optional
            List of feature names to use when computing distances. If
            unspecified uses all features.
        action_feature : str, optional
            The action feature. If specified, uses targeted data parameters
            used to predict this ``action_feature``, otherwise uses targetless
            data parameters. Targetless data parameters may also be specified using an
            empty string: "".
        case_indices : Sequence of (str, int), optional
            List of tuples, of session id and index, where index is the
            original 0-based index of the case as it was trained into the
            session. If specified, returns distances for all of these
            cases. Ignored if ``feature_values`` is provided. If neither
            ``feature_values`` nor ``case_indices`` is specified, uses full dataset.
        num_nearest_neighbors : int, default 20
            The number of nearest neighbors to compute distances of for each case when returning sparse distance
            matrices. If ``sparse`` is False, then this parameter is ignored.
        sparse : bool, default True
            If true, then the returned distance matrix is sparse and only filled in with the ``num_nearest_neighbors``
            distances for the closest cases for each row. If false, the full distance matrix is returned for all
            specified cases (or all cases if no cases are specified.)
        use_case_weights : bool, optional
            If set to True, will scale influence weights by each case's
            ``weight_feature`` weight. If unspecified, case weights will
            be used if the Trainee has them.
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
                    'distances': DataFrame( distances )
                }
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.get_distances(
                self.id,
                features=features,
                action_feature=action_feature,
                case_indices=case_indices,
                sparse=sparse,
                num_nearest_neighbors=num_nearest_neighbors,
                weight_feature=weight_feature,
                use_case_weights=use_case_weights
            )
        else:
            raise AssertionError("Client must have the 'get_distances' method.")

    def evaluate(
        self,
        features_to_code_map: Mapping[str, str],
        *,
        aggregation_code: str | None = None,
    ) -> Evaluation:
        r"""
        Evaluate custom code on feature values of all cases in the trainee.

        Parameters
        ----------
        features_to_code_map : map of str -> str
            A dictionary with feature name keys and custom Amalgam code string
            values.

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
            A dictionary with keys: 'evaluated' and 'aggregated'.

            'evaluated' is a dictionary with feature name
            keys and lists of values derived from the features_to_code_map
            custom code.

            'aggregated' is None if no aggregation_code is given, it otherwise
            holds the output of the custom 'aggregation_code'
        """
        if isinstance(self.client, AbstractHowsoClient):
            return self.client.evaluate(
                self.id,
                features_to_code_map=features_to_code_map,
                aggregation_code=aggregation_code,
            )
        else:
            raise AssertionError("Client must have the 'evaluate' method.")

    def clear_imputed_data(
        self,
        impute_session: str | BaseSession | None = None
    ):
        """
        Clear values that were imputed during a specified session.

        Won't clear values that were manually set by the user after the impute.

        Parameters
        ----------
        impute_session : str or Session, optional
            Session or session identifier of the impute for which to clear the data.
            If none is provided, will clear all imputed.
        """
        if isinstance(self.client, AbstractHowsoClient):
            self.client.clear_imputed_data(
                trainee_id=self.id,
                impute_session=impute_session,
            )
        else:
            raise AssertionError("Client must have the 'clear_imputed_data' method.")

    def _create(
        self, *,
        library_type: LibraryType | None = None,
        max_wait_time: int | float | None = None,
        random_seed: str | int | None = None,
        resources: Mapping[str, Any] | None = None,
        overwrite: bool = False,
        runtime: TraineeRuntimeOptions | None = None
    ):
        """
        Create the trainee at the API.

        Parameters
        ----------
        library_type : {"mt", "st"}, optional
            The library type of the Trainee.
        max_wait_time : int or float, optional
            The maximum time to wait for the trainee to be created.
        random_seed : str or int, optional
            The initial random seed to set on the Trainee.
        resources : map of str -> any, optional
            The resources to provision for the trainee.
        overwrite : bool, default False
            If True, will overwrite an existing trainee with the same name.
        runtime : TraineeRuntimeOptions, optional
            Client-specific runtime options.
        """
        if not self.id:
            new_trainee = None
            if isinstance(self.client, AbstractHowsoClient):
                new_trainee = self.client.create_trainee(
                    name=self.name,
                    features=self.features,
                    metadata=self.metadata,
                    overwrite_trainee=overwrite,
                    persistence=self.persistence,
                    library_type=library_type,
                    max_wait_time=max_wait_time,
                    project=self.project_id,
                    random_seed=random_seed,
                    resources=resources,
                    runtime=runtime
                )
                self._update_attributes(new_trainee)
                # Get updated feature attributes
                cached = self.client.trainee_cache.get_item(self.id)
                self._features = cached["feature_attributes"]
            else:
                raise AssertionError("Trainee is unable to be created.")

        self._created = True

    @classmethod
    def from_schema(
        cls,
        schema: BaseTrainee,
        *,
        client: AbstractHowsoClient | None = None,
    ) -> Trainee:
        """
        Create Trainee from base class.

        Parameters
        ----------
        schema : howso.client.schemas.Trainee
            The base Trainee object.
        client : AbstractHowsoClient, optional
            The Howso client instance to use.

        Returns
        -------
        Trainee
            The Trainee instance.
        """
        if isinstance(schema, cls) and client is None:
            return schema
        return cls.from_dict(dict(schema.to_dict(), client=client))

    @classmethod
    def from_dict(cls, schema: Mapping) -> Trainee:
        """
        Create Trainee from Mapping.

        Parameters
        ----------
        schema : Mapping
            The Trainee parameters.

        Returns
        -------
        Trainee
            The trainee instance.
        """
        if not isinstance(schema, Mapping):
            raise ValueError("``schema`` parameter is not a Mapping")
        parameters: dict = {
            'features': schema.get('features'),
            'client': schema.get('client'),
        }
        for key in cls.attribute_map:
            if key in schema:
                if key == "project_id":
                    parameters["project"] = schema[key]
                else:
                    parameters[key] = schema[key]
        return cls(**parameters)

    def __enter__(self) -> Trainee:
        """Support context managers."""
        self.acquire_resources()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Cleanup trainee during exit of context manager."""
        try:
            if self.persistence != "never" and (self.name or self._was_saved):
                self.release_resources()
            else:
                self.delete()
        except HowsoApiError as error:
            if error.status != 404:
                raise


def delete_trainee(
    name_or_id: str | None = None,
    file_path: PathLike | None = None,
    client: AbstractHowsoClient | None = None
):
    """
    Delete an existing Trainee.

    Loaded trainees exist in memory while also potentially existing on disk. This is a convenience function that
    allows the deletion of Trainees from both memory and disk.

    Parameters
    ----------
    name_or_id : str, optional
        The name or id of the trainee. Deletes the Trainees from memory and attempts to delete a Trainee saved under
        the same filename from the default save location if no ``file_path`` is provided.
    file_path : str or bytes or os.PathLike, optional
        The path of the file to load the Trainee from. Used for deleting trainees from disk.

        The file path must end with a filename, but file path can be either an absolute path, a
        relative path or just the file name.

        If ``name_or_id`` is not provided, in addition to deleting from disk, will attempt to
        delete a Trainee from memory assuming the Trainee has the same name as the filename.

        If ``file_path`` is a relative path the absolute path will be computed
        appending the ``file_path`` to the CWD.

        If ``file_path`` is an absolute path, this is the absolute path that
        will be used.

        If ``file_path`` is just a filename, then the absolute path will be computed
        appending the filename to the CWD.
    client : AbstractHowsoClient, optional
        The Howso client instance to use.
    """
    client = client or get_client()
    if name_or_id is None and file_path is None:
        raise ValueError(
            'Either the ``name_or_id`` or the ``file_path`` must be provided.'
        )

    # Check if file exists
    if file_path:
        if not isinstance(client, LocalSaveableProtocol):
            raise HowsoError(
                "Deleting trainees from using a file path is only"
                "supported with a client that has disk access.")

        file_path = Path(file_path)
        file_path = file_path.expanduser().resolve()
        if not file_path.exists():
            raise ValueError(f"File '{file_path}' does not exist.")

        client.delete_trainee(trainee_id=str(name_or_id), file_path=file_path)
    else:
        client.delete_trainee(trainee_id=str(name_or_id))


def load_trainee(
    file_path: PathLike,
    client: AbstractHowsoClient | None = None,
    *,
    persistence: Persistence = 'allow',
) -> Trainee:
    """
    Load an existing trainee from disk.

    Parameters
    ----------
    file_path : str or bytes or os.PathLike
        The path of the file to load the Trainee from. This path can contain
        an absolute path, a relative path or simply a file name. A ``.caml`` file name
        must be always be provided if file paths are provided.

        If ``file_path`` is a relative path the absolute path will be computed
        appending the ``file_path`` to the CWD.

        If ``file_path`` is an absolute path, this is the absolute path that
        will be used.

        If ``file_path`` is just a filename, then the absolute path will be computed
        appending the filename to the CWD.

    client : AbstractHowsoClient, optional
        The Howso client instance to use. Must have local disk access.
    persistence : {"allow", "always", "never"}, default "allow"
        The requested persistence state of the trainee.

        .. versionadded:: 33.1

    Returns
    -------
    Trainee
        The trainee instance.
    """
    client = client or get_client()

    if not isinstance(client, LocalSaveableProtocol):
        raise HowsoError("The current client does not support loading a Trainee from file.")

    if not isinstance(file_path, Path):
        file_path = Path(file_path)

    trainee_id = str(uuid.uuid4())

    file_path = file_path.expanduser().resolve()

    # It is decided that if the file contains a suffix then it contains a
    # file name.
    if file_path.suffix:
        # Check to make sure sure `.caml` file is provided
        if file_path.suffix.lower() != '.caml':
            raise HowsoError(
                'Filepath with a non `.caml` extension was provided.'
            )
    else:
        # Add the extension to the file_path
        raise HowsoError('A `.caml` file must be provided.')

    # If path is not absolute, append it to the default directory.
    if not file_path.is_absolute():
        file_path = client.default_persist_path.joinpath(file_path)

    # Ensure the path exists
    if not file_path.exists():
        raise HowsoError(
            f'The specified Trainee file "{file_path.as_posix()}" does not exist.')

    if persistence == 'always':
        status = client.amlg.load_entity(
            handle=trainee_id,
            file_path=str(file_path),
            persist=True,
            json_file_params=('{"transactional":true,"flatten":true,"execute_on_load":true,'
                              '"require_version_compatibility":true}')
        )
    else:
        status = client.amlg.load_entity(
            handle=trainee_id,
            file_path=str(file_path)
        )
    if not status.loaded:
        status_msg = status.message or "An unknown error occurred"
        raise HowsoError(f'Failed to load Trainee file "{file_path.as_posix()}": {status_msg}')

    client.amlg.set_entity_permissions(trainee_id, json_permissions='{"load":true,"store":true}')

    base_trainee = client._get_trainee_from_engine(trainee_id)  # type: ignore reportPrivateUsage
    client.trainee_cache.set(base_trainee)
    trainee = Trainee.from_schema(base_trainee, client=client)
    setattr(trainee, '_custom_save_path', file_path)

    return trainee


def get_trainee(
    name_or_id: str,
    *,
    client: AbstractHowsoClient | None = None
) -> Trainee:
    """
    Get an existing trainee from Howso Services.

    Parameters
    ----------
    name_or_id : str
        The name or id of the trainee.
    client : AbstractHowsoClient, optional
        The Howso client instance to use.

    Returns
    -------
    Trainee
        The Trainee instance.

    Raises
    ------
    HowsoError
        If the Trainee could not be found.
    """
    client = client or get_client()
    trainee = client.get_trainee(str(name_or_id))
    return Trainee.from_schema(trainee, client=client)


def list_trainees(*args, **kwargs):
    """
    Query accessible Trainees.

    DEPRECATED: use `query_trainees` instead.
    """
    warnings.warn(
        "The method `list_trainees` is deprecated. Use `query_trainees` instead.", DeprecationWarning)
    return query_trainees(*args, **kwargs)


def query_trainees(
    search_terms: str | None = None,
    *,
    client: AbstractHowsoClient | None = None,
    project: str | BaseProject | None = None,
) -> list[dict]:
    """
    Query accessible Trainees.

    This method only returns a simplified informational listing of available
    trainees, not full engine Trainee instances. To get a Trainee instance
    that can be used with the engine API call ``get_trainee``.

    Parameters
    ----------
    search_terms : str, optional
        Terms to filter results by.
    client : AbstractHowsoClient, optional
        The Howso client instance to use.
    project : str or Project, optional
        The instance or id of a project to filter by.

    Returns
    -------
    list of dict
        The list of available trainees.
    """
    client = client or get_client()

    params = {'search_terms': search_terms}

    # Only pass project_id for platform clients
    if project is not None and isinstance(client, ProjectClient):
        if isinstance(project, BaseProject):
            params["project"] = project.id
        else:
            params["project"] = project

    # picks up base
    return client.query_trainees(**params)
