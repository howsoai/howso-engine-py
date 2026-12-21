from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from pathlib import Path
from typing import Any, cast, Generic

from typing_extensions import TypeVar
import yaml

from howso.client.exceptions import HowsoConfigurationError
from howso.client.feature_flags import FeatureFlags

CO = TypeVar("CO", bound="ClientOptions")


class CaseInsensitiveDict(MutableMapping[str, Any]):
    """
    A mapping with case-insensitive string keys that remembers the case of the last key set.

    Adapted from ``requests.structures.CaseInsensitiveDict`` (https://github.com/psf/requests)
    """

    def __init__(self, data: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None, **kwargs: Any) -> None:
        # Maps the lowercased key to a tuple of the key as it was set and its value.
        self._store: dict[str, tuple[str, Any]] = {}
        self.update({} if data is None else data, **kwargs)

    def __setitem__(self, key: str, value: Any) -> None:
        """Set a value, remembering the case of the key."""
        self._store[key.lower()] = (key, value)

    def __getitem__(self, key: str) -> Any:
        """Get a value by key, ignoring case."""
        return self._store[key.lower()][1]

    def __delitem__(self, key: str) -> None:
        """Delete a key, ignoring case."""
        del self._store[key.lower()]

    def __iter__(self) -> Iterator[str]:
        """Iterate the keys in the case they were set."""
        return (cased_key for cased_key, _ in self._store.values())

    def __len__(self) -> int:
        """Return the number of keys."""
        return len(self._store)

    def lower_items(self) -> Iterator[tuple[str, Any]]:
        """Iterate the items, with each key lowercased."""
        return ((lower_key, pair[1]) for lower_key, pair in self._store.items())

    def __eq__(self, other: object) -> bool:
        """Compare to another mapping, ignoring key case."""
        if not isinstance(other, Mapping):
            return NotImplemented
        return dict(self.lower_items()) == dict(CaseInsensitiveDict(other).lower_items())

    def copy(self) -> CaseInsensitiveDict:
        """Return a shallow copy."""
        return CaseInsensitiveDict(self._store.values())

    def __repr__(self) -> str:
        """Return the representation of the equivalent dict."""
        return str(dict(self.items()))


class BaseOptions:
    """Base class for Howso configuration options."""

    key: str = ''
    """Dot separated key path to configuration object in the yaml."""

    required: set = set()
    """Required sub keys."""

    def __init__(self, config: Mapping[str, Any] | None) -> None:
        if config is None:
            config = {}
        elif not isinstance(config, Mapping):
            raise ValueError('Invalid configuration object.')
        self._config = CaseInsensitiveDict(config)
        self.post_init()

    def post_init(self) -> None:
        """Complete any additional setup or validation."""
        self.check_required(self.required)

    def check_required(self, required: Iterable[str])  -> None:
        """Check for required keys."""
        for key in required:
            if key not in self._config:
                raise HowsoConfigurationError(f'A value for the configuration option "{self.key}.{key}" is required.')


class ClientOptions(BaseOptions):
    """Representation of the Howso client user configuration options."""

    key = "howso"

    @property
    def client_class(self) -> str | None:
        """The import path to a client class to use."""
        return self._config.get('client')

    @property
    def client_extra_params(self) -> Mapping[str, Any]:
        """Additional client init parameters."""
        return self._config.get('client_extra_params') or {}

    @property
    def auto_progress(self) -> str:
        """
        Opt-in setting for auto-progress reporting on long-running methods.

        Valid values: ``"auto"`` (default), ``"on"``, ``"off"``. ``auto``
        means: enable when running interactively (TTY or notebook), otherwise
        off. The ``HOWSO_PROGRESS`` env var takes precedence over this value.
        """
        value = self._config.get('auto_progress', 'auto')
        return str(value).lower() if value is not None else 'auto'


class HowsoConfiguration(Generic[CO]):
    """
    Howso client configuration.

    Parameters
    ----------
    config_path : Path or str, optional
        The path to the user's howso.yml file.
    verbose : bool, default False
        Set verbose output.
    """

    feature_flags_class: type[FeatureFlags] = FeatureFlags
    client_config_class: type[ClientOptions] = ClientOptions

    def __init__(self, config_path: Path | str | None = None, *, verbose: bool = False) -> None:
        """Initialize the configuration object."""
        self.howso_config_path = None
        self.verbose = verbose

        if config_path is not None:
            try:
                self.howso_config_path = Path(config_path).expanduser()
                with open(self.howso_config_path, 'r') as config:
                    self._config = CaseInsensitiveDict(yaml.safe_load(config))
            except yaml.YAMLError as yaml_exception:
                raise HowsoConfigurationError(
                    'Unable to parse the configuration file located at '
                    f'"{config_path}". Please verify the YAML syntax '
                    'of this file and try again.'
                ) from yaml_exception
            except (IOError, OSError) as exception:
                raise HowsoConfigurationError(
                    'Error reading the configuration file located at '
                    f'"{config_path}". Check the file permissions and '
                    'try again.'
                ) from exception
        else:
            self._config = CaseInsensitiveDict()

        # Initialize configuration classes
        try:
            self.setup()
        except HowsoConfigurationError as ex:
            if config_path is not None:
                raise HowsoConfigurationError(
                    f'See configuration file located at "{config_path}". {ex.message}', code=ex.code) from ex
            raise HowsoConfigurationError(
                f'A configuration file is required.". {ex.message}', code=ex.code) from ex

    def setup(self) -> None:
        """Set up configuration attributes."""
        self.feature_flags: FeatureFlags = self.feature_flags_class(self._config.get('feature_flags'))
        self.client: CO = cast(CO, self.client_config_class(self._config.get('howso')))

    @property
    def auto_progress(self) -> str:
        """Pass-through to :attr:`ClientOptions.auto_progress` for convenience."""
        return self.client.auto_progress
