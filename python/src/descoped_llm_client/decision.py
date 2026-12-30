"""Decisions (`spec/v0.3.md` §7.6): typed questions about one state, answered with probabilities.
The request and response types and the rules a request must keep; `parse_decision` (in
`descoped_llm_client.adapters`) is the answer a provider kind reads."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from enum import StrEnum
from typing import Any, assert_never

from descoped_llm_client.error import LlmProviderError
from descoped_llm_client.profile import _is_blank
from descoped_llm_client.types import (
    Base64Source,
    MediaSource,
    TokenUsage,
    UpstreamRoute,
    UrlSource,
    _check_image_source,
    _check_unknown_keys,
    _config_error,
    _media_source_from_dict,
    _media_source_to_dict,
    _optional_list,
    _optional_nonneg_int,
    _optional_number,
    _optional_route,
    _optional_str,
    _present,
    _provider_options,
    _require_list,
    _require_mapping,
    _require_nonneg_int,
    _require_number,
    _require_str,
    _route_to_dict,
)

#: The most options of a choice question: TypeSafe's bound.
MAX_CHOICE_OPTIONS = 255
#: The most levels of a score question: TypeSafe's bound.
MAX_SCORE_LEVELS = 10
#: The deepest a JSON state may be nested: TypeSafe's bound.
MAX_STATE_DEPTH = 64
#: The longest question id, in ASCII characters.
MAX_QUESTION_ID_LEN = 64

_ID_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")


# --- StatePart (closed 3-variant union) ---


@dataclass(frozen=True, slots=True)
class TextPart:
    """A text in a `PartsState`."""

    text: str


@dataclass(frozen=True, slots=True)
class JsonPart:
    """A JSON object or array in a `PartsState`, as the ``value`` of a `JsonState`."""

    value: Any


@dataclass(frozen=True, slots=True)
class ImagePart:
    """An image in a `PartsState`, as its bytes or by its address."""

    source: MediaSource


StatePart = TextPart | JsonPart | ImagePart


def _state_part_to_dict(part: StatePart) -> dict[str, Any]:
    match part:
        case TextPart(text=text):
            return {"kind": "text", "text": text}
        case JsonPart(value=value):
            return {"kind": "json", "value": value}
        case ImagePart(source=source):
            return {"kind": "image", "source": _media_source_to_dict(source)}
        case _:
            assert_never(part)


def _state_part_from_dict(value: Any) -> StatePart:
    context = "StatePart"
    data = _require_mapping(value, context)
    match data.get("kind"):
        case "text":
            _check_unknown_keys(data, frozenset({"kind", "text"}), context)
            return TextPart(_require_str(data, "text", context))
        case "json":
            _check_unknown_keys(data, frozenset({"kind", "value"}), context)
            if "value" not in data:
                raise _config_error(f"{context}.value is required")
            return JsonPart(data["value"])
        case "image":
            _check_unknown_keys(data, frozenset({"kind", "source"}), context)
            return ImagePart(_media_source_from_dict(data.get("source")))
        case other:
            raise _config_error(f"unknown {context} kind {other!r}")


# --- DecisionState (closed 3-variant union) ---


@dataclass(frozen=True, slots=True)
class TextState:
    """The state as text."""

    text: str


@dataclass(frozen=True, slots=True)
class JsonState:
    """The state as a JSON object or array: dicts with string keys, lists, strings, numbers,
    booleans and None."""

    value: Any


@dataclass(frozen=True, slots=True)
class PartsState:
    """Texts, JSON values and images together, in the order given; an image alone is one part.
    Refused where `DecisionCapabilities.state_parts` is False."""

    parts: Sequence[StatePart]


DecisionState = TextState | JsonState | PartsState


def _state_to_dict(state: DecisionState) -> dict[str, Any]:
    match state:
        case TextState(text=text):
            return {"kind": "text", "text": text}
        case JsonState(value=value):
            return {"kind": "json", "value": value}
        case PartsState(parts=parts):
            return {"kind": "parts", "parts": [_state_part_to_dict(part) for part in parts]}
        case _:
            assert_never(state)


def _state_from_dict(value: Any) -> DecisionState:
    data = _require_mapping(value, "DecisionState")
    match data.get("kind"):
        case "text":
            _check_unknown_keys(data, frozenset({"kind", "text"}), "DecisionState")
            return TextState(_require_str(data, "text", "DecisionState"))
        case "json":
            _check_unknown_keys(data, frozenset({"kind", "value"}), "DecisionState")
            if "value" not in data:
                raise _config_error("DecisionState.value is required")
            return JsonState(data["value"])
        case "parts":
            _check_unknown_keys(data, frozenset({"kind", "parts"}), "DecisionState")
            parts = _optional_list(data, "parts", "DecisionState")
            if parts is None:
                raise _config_error("DecisionState.parts must be a list of parts")
            return PartsState(tuple(_state_part_from_dict(part) for part in parts))
        case other:
            raise _config_error(f"unknown DecisionState kind {other!r}")


# --- Question (closed 3-variant union) ---


class QuestionType(StrEnum):
    """The kinds of `Question`."""

    YES_NO = "yes_no"
    CHOICE = "choice"
    SCORE = "score"


@dataclass(frozen=True, slots=True)
class ChoiceOption:
    """An option of a choice question."""

    name: str
    description: str | None = None


@dataclass(frozen=True, slots=True)
class YesNoQuestion:
    """Asks for the probability that the answer is yes, or that the statement is true.
    ``true_means`` and ``false_means`` say what a yes and a no mean."""

    #: The name the answer comes back under.
    id: str
    #: The question, or the statement it asks about the state.
    instructions: str
    true_means: str | None = None
    false_means: str | None = None


@dataclass(frozen=True, slots=True)
class ChoiceQuestion:
    """Asks which of the options fits. Their order is kept: it can change the answer."""

    id: str
    instructions: str
    options: Sequence[ChoiceOption]


@dataclass(frozen=True, slots=True)
class ScoreQuestion:
    """Asks for a level on a scale, lowest first; a level is known by its index."""

    id: str
    instructions: str
    levels: Sequence[str]


Question = YesNoQuestion | ChoiceQuestion | ScoreQuestion


def question_type(question: Question) -> QuestionType:
    """The kind of ``question``."""
    match question:
        case YesNoQuestion():
            return QuestionType.YES_NO
        case ChoiceQuestion():
            return QuestionType.CHOICE
        case ScoreQuestion():
            return QuestionType.SCORE
        case _:
            assert_never(question)


def _strings(data: Mapping[str, Any], key: str, context: str) -> tuple[str, ...]:
    found = _optional_list(data, key, context)
    if found is None or not all(isinstance(item, str) for item in found):
        raise _config_error(f"{context}.{key} must be a list of strings")
    return tuple(found)


def _option_from_dict(value: Any) -> ChoiceOption:
    data = _require_mapping(value, "ChoiceOption")
    _check_unknown_keys(data, frozenset({"name", "description"}), "ChoiceOption")
    return ChoiceOption(
        name=_require_str(data, "name", "ChoiceOption"),
        description=_optional_str(data, "description", "ChoiceOption"),
    )


def _question_to_dict(question: Question) -> dict[str, Any]:
    common = {
        "kind": question_type(question).value,
        "id": question.id,
        "instructions": question.instructions,
    }
    match question:
        case YesNoQuestion(true_means=true_means, false_means=false_means):
            return common | _present(true_means=true_means, false_means=false_means)
        case ChoiceQuestion(options=options):
            described = [_present(name=o.name, description=o.description) for o in options]
            return {**common, "options": described}
        case ScoreQuestion(levels=levels):
            return {**common, "levels": list(levels)}
        case _:
            assert_never(question)


def _question_from_dict(value: Any) -> Question:
    context = "Question"
    data = _require_mapping(value, context)

    def fields_(*names: str) -> tuple[str, str]:
        """Refuses a key outside ``kind``, ``id``, ``instructions`` and ``names``; gives the id
        and the instructions."""
        _check_unknown_keys(data, frozenset({"kind", "id", "instructions", *names}), context)
        return _require_str(data, "id", context), _require_str(data, "instructions", context)

    match data.get("kind"):
        case "yes_no":
            id_, instructions = fields_("true_means", "false_means")
            return YesNoQuestion(
                id=id_,
                instructions=instructions,
                true_means=_optional_str(data, "true_means", context),
                false_means=_optional_str(data, "false_means", context),
            )
        case "choice":
            id_, instructions = fields_("options")
            options = _optional_list(data, "options", context)
            if options is None:
                raise _config_error(f"{context}.options must be a list of options")
            return ChoiceQuestion(
                id=id_,
                instructions=instructions,
                options=tuple(_option_from_dict(option) for option in options),
            )
        case "score":
            id_, instructions = fields_("levels")
            return ScoreQuestion(
                id=id_, instructions=instructions, levels=_strings(data, "levels", context)
            )
        case other:
            raise _config_error(f"unknown Question kind {other!r}")


# --- Request ---


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    """Questions about one state, asked in one call with `Decider.decide`
    (`spec/v0.3.md` §7.6)."""

    #: Always the caller's.
    model: str
    state: DecisionState
    #: In the order asked; each is answered on its own, about the same state.
    questions: Sequence[Question]
    #: Settings of the provider that the request has no field for, by its own names
    #: (`spec/v0.3.md` §7).
    provider_options: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """The JSON form (`spec/v0.3.md` §7.6)."""
        return _present(
            model=self.model,
            state=_state_to_dict(self.state),
            questions=[_question_to_dict(question) for question in self.questions],
            provider_options=self.provider_options or None,
        )

    @classmethod
    def from_dict(cls, value: Any) -> DecisionRequest:
        """The request from its JSON form; an unknown key is refused, in the state, a part
        of it, the source of an image, a question and an option too."""
        context = "DecisionRequest"
        data = _require_mapping(value, context)
        _check_unknown_keys(
            data, frozenset({"model", "state", "questions", "provider_options"}), context
        )
        if "state" not in data:
            raise _config_error(f"{context}.state is required")
        questions = _optional_list(data, "questions", context)
        if questions is None:
            raise _config_error(f"{context}.questions must be a list of questions")
        return cls(
            model=_require_str(data, "model", context),
            state=_state_from_dict(data["state"]),
            questions=tuple(_question_from_dict(question) for question in questions),
            provider_options=_provider_options(data, context),
        )


@dataclass(frozen=True, slots=True)
class DecisionCapabilities:
    """What a provider's wire can send. The provider kind decides it, never a model name."""

    #: The kinds of question the wire has a form for.
    question_types: frozenset[QuestionType]
    #: Whether a yes/no question can carry ``true_means`` and ``false_means``.
    yes_no_definitions: bool
    #: Whether a JSON state is sent as JSON; False means as its JSON text.
    state_json: bool
    #: Whether the wire has a form for a `PartsState`; False means such a state is refused.
    state_parts: bool
    #: Whether the wire can answer a question with a refusal.
    refusal: bool


# --- Answer (closed 4-variant union) ---


@dataclass(frozen=True, slots=True)
class ChoiceProbability:
    """The probability of one option of a choice question."""

    name: str
    probability: float


@dataclass(frozen=True, slots=True)
class YesNoAnswer:
    """The probability of yes, from 0 to 1, and the provider's confidence."""

    id: str
    probability: float | None = None
    confidence: float | None = None
    #: The fields of the provider's answer that no field here names, as received.
    vendor: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ChoiceAnswer:
    """The option the provider picks, the probability of each option in the order of the
    question's options, and the provider's confidence."""

    id: str
    choice: str | None = None
    probabilities: tuple[ChoiceProbability, ...] | None = None
    confidence: float | None = None
    vendor: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScoreAnswer:
    """The provider's score, from 0 to the last level's index and possibly between two levels,
    the probability of each level in the order of the question's levels, and the provider's
    confidence."""

    id: str
    score: float | None = None
    probabilities: tuple[float, ...] | None = None
    confidence: float | None = None
    vendor: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RefusedAnswer:
    """The provider declined this question; the others may still be answered."""

    id: str
    vendor: dict[str, Any] = field(default_factory=dict)


Answer = YesNoAnswer | ChoiceAnswer | ScoreAnswer | RefusedAnswer


def answer_to_dict(answer: Answer) -> dict[str, Any]:
    """The JSON form of an answer; an empty ``vendor`` is left out."""
    vendor = {"vendor": answer.vendor} if answer.vendor else {}
    match answer:
        case YesNoAnswer():
            fields_ = _present(probability=answer.probability, confidence=answer.confidence)
            return {"kind": "yes_no", "id": answer.id, **fields_, **vendor}
        case ChoiceAnswer():
            probabilities = (
                None
                if answer.probabilities is None
                else [{"name": p.name, "probability": p.probability} for p in answer.probabilities]
            )
            fields_ = _present(
                choice=answer.choice, probabilities=probabilities, confidence=answer.confidence
            )
            return {"kind": "choice", "id": answer.id, **fields_, **vendor}
        case ScoreAnswer():
            fields_ = _present(
                score=answer.score,
                probabilities=None if answer.probabilities is None else list(answer.probabilities),
                confidence=answer.confidence,
            )
            return {"kind": "score", "id": answer.id, **fields_, **vendor}
        case RefusedAnswer():
            return {"kind": "refused", "id": answer.id, **vendor}
        case _:
            assert_never(answer)


def _vendor(data: Mapping[str, Any], context: str) -> dict[str, Any]:
    vendor = data.get("vendor")
    return {} if vendor is None else dict(_require_mapping(vendor, f"{context}.vendor"))


def _probability_from_dict(value: Any) -> ChoiceProbability:
    context = "ChoiceProbability"
    data = _require_mapping(value, context)
    _check_unknown_keys(data, frozenset({"name", "probability"}), context)
    return ChoiceProbability(
        name=_require_str(data, "name", context),
        probability=_require_number(data, "probability", context),
    )


def answer_from_dict(value: Any) -> Answer:
    """The answer from its JSON form."""
    context = "Answer"
    data = _require_mapping(value, context)

    def id_of(*names: str) -> str:
        """Refuses a key outside ``kind``, ``id``, ``vendor`` and ``names``; gives the id."""
        _check_unknown_keys(data, frozenset({"kind", "id", "vendor", *names}), context)
        return _require_str(data, "id", context)

    match data.get("kind"):
        case "yes_no":
            return YesNoAnswer(
                id=id_of("probability", "confidence"),
                probability=_optional_number(data, "probability", context),
                confidence=_optional_number(data, "confidence", context),
                vendor=_vendor(data, context),
            )
        case "choice":
            id_ = id_of("choice", "probabilities", "confidence")
            options = _optional_list(data, "probabilities", context)
            return ChoiceAnswer(
                id=id_,
                choice=_optional_str(data, "choice", context),
                probabilities=None
                if options is None
                else tuple(_probability_from_dict(option) for option in options),
                confidence=_optional_number(data, "confidence", context),
                vendor=_vendor(data, context),
            )
        case "score":
            id_ = id_of("score", "probabilities", "confidence")
            levels = _optional_list(data, "probabilities", context)
            return ScoreAnswer(
                id=id_,
                score=_optional_number(data, "score", context),
                probabilities=None
                if levels is None
                else tuple(
                    _require_number({"probabilities": level}, "probabilities", context)
                    for level in levels
                ),
                confidence=_optional_number(data, "confidence", context),
                vendor=_vendor(data, context),
            )
        case "refused":
            return RefusedAnswer(id=id_of(), vendor=_vendor(data, context))
        case other:
            raise _config_error(f"unknown {context} kind {other!r}")


# --- Response ---


@dataclass(frozen=True, slots=True)
class DecisionUsage:
    """What the provider counted. A count it does not report is None, never zero in its place."""

    input_tokens: int
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    #: The fields of the provider's ``usage`` that no count here names, as received (a cost).
    vendor: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The JSON form; an empty ``vendor`` is left out."""
        return _present(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_input_tokens=self.cached_input_tokens,
            vendor=self.vendor or None,
        )

    @classmethod
    def from_dict(cls, value: Any) -> DecisionUsage:
        context = "DecisionUsage"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        return cls(
            input_tokens=_require_nonneg_int(data, "input_tokens", context),
            output_tokens=_optional_nonneg_int(data, "output_tokens", context),
            cached_input_tokens=_optional_nonneg_int(data, "cached_input_tokens", context),
            vendor=_vendor(data, context),
        )

    def to_token_usage(self) -> TokenUsage:
        """The observer's and the limiter's usage (spec §6.5)."""
        return TokenUsage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_tokens=self.cached_input_tokens,
        )


@dataclass(frozen=True, slots=True)
class DecisionResponse:
    """The answers to a `DecisionRequest`, one per question in the order asked. Every field is
    what the provider sent: llm-client computes no probability, pick, score or confidence."""

    answers: tuple[Answer, ...]
    #: The model the provider names in its answer; None when it names none.
    model: str | None = None
    #: None when the provider reports no ``input_tokens``.
    usage: DecisionUsage | None = None
    #: OpenRouter's settled cost and receipt, read as on its chat; only the `openrouter` decider
    #: fills it.
    upstream_route: UpstreamRoute | None = None
    #: The fields of the answer's body that no field here names, as received.
    vendor: dict[str, Any] = field(default_factory=dict)

    def answer(self, id: str) -> Answer | None:
        """The answer to the question ``id``."""
        return next((answer for answer in self.answers if answer.id == id), None)

    def to_dict(self) -> dict[str, Any]:
        """The JSON form (`spec/v0.3.md` §7.6); an empty ``vendor``, here or in ``usage``, is left
        out."""
        return _present(
            model=self.model,
            answers=[answer_to_dict(answer) for answer in self.answers],
            usage=None if self.usage is None else self.usage.to_dict(),
            upstream_route=_route_to_dict(self.upstream_route),
            vendor=self.vendor or None,
        )

    @classmethod
    def from_dict(cls, value: Any) -> DecisionResponse:
        context = "DecisionResponse"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        usage = data.get("usage")
        return cls(
            answers=tuple(answer_from_dict(a) for a in _require_list(data, "answers", context)),
            model=_optional_str(data, "model", context),
            usage=None if usage is None else DecisionUsage.from_dict(usage),
            upstream_route=_optional_route(data),
            vendor=_vendor(data, context),
        )


# --- The rules of a request ---


def check_decision_request(request: DecisionRequest, capabilities: DecisionCapabilities) -> None:
    """The rules of a decision request, steps 1 to 4 of its pre-flight (`spec/v0.3.md` §7.6): a
    break, or a question or a state the ``capabilities`` cannot send, is `configuration`."""
    if not isinstance(request.model, str) or _is_blank(request.model):
        raise LlmProviderError.configuration("request.model must not be empty")
    _check_state(request.state)
    questions = request.questions
    if isinstance(questions, (str, bytes)) or not isinstance(questions, Sequence):
        raise LlmProviderError.configuration("request.questions must be a list of questions")
    if not questions:
        raise LlmProviderError.configuration("request.questions must not be empty")
    ids: set[str] = set()
    for question in questions:
        _check_question(question)
        if question.id in ids:
            raise LlmProviderError.configuration(f"two questions have the id {question.id!r}")
        ids.add(question.id)
    for question in questions:
        _check_capability(question, capabilities)
    if isinstance(request.state, PartsState) and not capabilities.state_parts:
        raise LlmProviderError.configuration("this decider has no state made of parts")


def _check_capability(question: Question, capabilities: DecisionCapabilities) -> None:
    """Refuses a question that the decider cannot send."""
    kind = question_type(question)
    if kind not in capabilities.question_types:
        raise LlmProviderError.configuration(f"this decider has no {kind.value} questions")
    if (
        isinstance(question, YesNoQuestion)
        and (question.true_means is not None or question.false_means is not None)
        and not capabilities.yes_no_definitions
    ):
        raise LlmProviderError.configuration(
            "this decider has no definitions for a yes/no question"
        )


def _check_state(state: DecisionState) -> None:
    """The rules of a state, whatever the decider can send."""
    match state:
        case TextState(text=text):
            _check_state_text(text, "a text state")
        case JsonState(value=value):
            _check_state_json(value, "a JSON state")
        case PartsState(parts=parts):
            if isinstance(parts, (str, bytes)) or not isinstance(parts, Sequence):
                raise LlmProviderError.configuration("a state of parts must hold a list of parts")
            if not parts:
                raise LlmProviderError.configuration("a state of parts must have at least one part")
            for part in parts:
                _check_state_part(part)
        case _:
            if not isinstance(state, (TextState, JsonState, PartsState)):
                raise LlmProviderError.configuration("request.state must be a DecisionState")
            assert_never(state)


def _check_state_part(part: StatePart) -> None:
    match part:
        case TextPart(text=text):
            _check_state_text(text, "a text part of the state")
        case JsonPart(value=value):
            _check_state_json(value, "a JSON part of the state")
        case ImagePart(source=source):
            if not isinstance(source, (Base64Source, UrlSource)):
                raise LlmProviderError.configuration(
                    "the source of an image part must be a Base64Source or a UrlSource"
                )
            _check_image_source(source)
        case _:
            if not isinstance(part, (TextPart, JsonPart, ImagePart)):
                raise LlmProviderError.configuration("a state of parts must hold only StateParts")
            assert_never(part)


def _check_state_text(text: str, what: str) -> None:
    """``what`` names the text in the error."""
    if not isinstance(text, str) or _is_blank(text):
        raise LlmProviderError.configuration(f"{what} must not be empty")


def _check_state_json(value: Any, what: str) -> None:
    """A JSON object or array, nested at most `MAX_STATE_DEPTH` levels deep, where an object or an
    array is one level deeper than the deepest object or array in it and one that holds neither is
    one level, with finite numbers and string keys only. ``what`` names it in the error. Walks
    without recursion."""
    if not isinstance(value, (dict, list, tuple)):
        raise LlmProviderError.configuration(f"{what} must be an object or an array")
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        children = _json_children(item, what)
        if children is None:
            continue
        if depth > MAX_STATE_DEPTH:
            raise LlmProviderError.configuration(
                f"{what} must not be nested more than {MAX_STATE_DEPTH} levels deep"
            )
        stack.extend((child, depth + 1) for child in children)


def _json_children(item: object, what: str) -> Iterable[object] | None:
    """The values in an object or an array, None for any other JSON value. What JSON cannot carry is
    refused; ``what`` names the whole in the error."""
    if isinstance(item, dict):
        if not all(isinstance(key, str) for key in item):
            raise LlmProviderError.configuration(f"{what} has an object key that is no text")
        return item.values()
    if isinstance(item, (list, tuple)):
        return item
    if isinstance(item, float) and not math.isfinite(item):
        raise LlmProviderError.configuration(
            f"{what} must not hold NaN or an infinity, which JSON cannot carry"
        )
    if item is None or isinstance(item, (str, int, float)):
        return None
    raise LlmProviderError.configuration(
        f"{what} must not hold a {type(item).__name__}, which JSON cannot carry"
    )


def _check_question(question: Question) -> None:
    """The rules of one question, on its own."""
    if not isinstance(question, (YesNoQuestion, ChoiceQuestion, ScoreQuestion)):
        raise LlmProviderError.configuration("request.questions must hold only questions")
    id_ = question.id
    if not _is_valid_id(id_):
        raise LlmProviderError.configuration(
            f"question id {id_!r} must be 1 to {MAX_QUESTION_ID_LEN} of A-Z, a-z, 0-9, _ and -"
        )
    if not isinstance(question.instructions, str) or _is_blank(question.instructions):
        raise LlmProviderError.configuration(f"question {id_!r} must have instructions")
    match question:
        case YesNoQuestion(true_means=true_means, false_means=false_means):
            if any(
                definition is not None
                and (not isinstance(definition, str) or _is_blank(definition))
                for definition in (true_means, false_means)
            ):
                raise LlmProviderError.configuration(
                    f"question {id_!r}: true_means and false_means must not be empty when given"
                )
        case ChoiceQuestion(options=options):
            _check_options(id_, options)
        case ScoreQuestion(levels=levels):
            if isinstance(levels, (str, bytes)) or not 2 <= len(levels) <= MAX_SCORE_LEVELS:
                raise LlmProviderError.configuration(
                    f"question {id_!r} must have 2 to {MAX_SCORE_LEVELS} levels"
                )
            if any(not isinstance(level, str) or _is_blank(level) for level in levels):
                raise LlmProviderError.configuration(f"question {id_!r}: a level must not be empty")
        case _:
            assert_never(question)


def _check_options(id_: str, options: Sequence[ChoiceOption]) -> None:
    if isinstance(options, (str, bytes)) or not 2 <= len(options) <= MAX_CHOICE_OPTIONS:
        raise LlmProviderError.configuration(
            f"question {id_!r} must have 2 to {MAX_CHOICE_OPTIONS} options"
        )
    names: set[str] = set()
    for option in options:
        if not isinstance(option, ChoiceOption):
            raise LlmProviderError.configuration(f"question {id_!r}: an option is a ChoiceOption")
        if (
            not isinstance(option.name, str)
            or _is_blank(option.name)
            or (
                option.description is not None
                and (not isinstance(option.description, str) or _is_blank(option.description))
            )
        ):
            raise LlmProviderError.configuration(
                f"question {id_!r}: an option's name, and its description when given, must not "
                "be empty"
            )
        if option.name in names:
            raise LlmProviderError.configuration(
                f"question {id_!r} has the option {option.name!r} twice"
            )
        names.add(option.name)


def _is_valid_id(id_: object) -> bool:
    return (
        isinstance(id_, str)
        and 1 <= len(id_) <= MAX_QUESTION_ID_LEN
        and all(ch in _ID_CHARS for ch in id_)
    )


__all__ = [
    "MAX_CHOICE_OPTIONS",
    "MAX_QUESTION_ID_LEN",
    "MAX_SCORE_LEVELS",
    "MAX_STATE_DEPTH",
    "Answer",
    "ChoiceAnswer",
    "ChoiceOption",
    "ChoiceProbability",
    "ChoiceQuestion",
    "DecisionCapabilities",
    "DecisionRequest",
    "DecisionResponse",
    "DecisionState",
    "DecisionUsage",
    "ImagePart",
    "JsonPart",
    "JsonState",
    "PartsState",
    "Question",
    "QuestionType",
    "RefusedAnswer",
    "ScoreAnswer",
    "ScoreQuestion",
    "StatePart",
    "TextPart",
    "TextState",
    "YesNoAnswer",
    "YesNoQuestion",
    "answer_to_dict",
    "check_decision_request",
    "question_type",
]
