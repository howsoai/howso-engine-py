from typing import Any, cast, Protocol, runtime_checkable


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Protocol defining a standard object for tokenizing and detokenizing tokenizable strings."""

    def tokenize(self, text: str, **kwargs: Any) -> list[str]:
        """Tokenize a string."""
        ...

    def detokenize(self, tokens: list[str], **kwargs: Any) -> str:
        """Detokenize a list of tokens into a string."""
        ...


class HowsoTokenizer:
    """Howso wrapper for the Moses tokenizer."""

    def __init__(self, lang: str = "en") -> None:
        """Initialize the tokenizer."""
        from sacremoses import MosesDetokenizer, MosesTokenizer  # noqa: PLC0415 only import when required

        self.lang = lang
        self._mt = MosesTokenizer(lang=self.lang)
        self._md = MosesDetokenizer(lang=self.lang)

    def tokenize(self, text: str, **kwargs: Any) -> list[str]:
        """
        Tokenizes a string into a list of strings.

        Parameters
        ----------
        text : str
            The string to be tokenized.

        Returns
        -------
        list of str
            The tokenized string.
        """
        return cast(list[str], self._mt.tokenize(text))

    def detokenize(self, tokens: list[str], **kwargs: Any) -> str:
        """
        Detokenizes a list of strings into a string.

        Parameters
        ----------
        tokens: list of str
            The list of strings to be recombobulated.

        Returns
        -------
        str
            The recombobulated string.
        """
        return self._md.detokenize(tokens)
