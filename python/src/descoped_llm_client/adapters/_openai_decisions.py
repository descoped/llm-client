"""OpenAI's decision route (`spec/v0.3.md` §7.6, OpenAI): ``POST {base}/v1/decisions``. The
`openai` provider gives out the decider; this module writes its body and reads its answer, with
System One's readers for the body, the usage and the numbers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, assert_never

from descoped_llm_client.adapters._common import media_url
from descoped_llm_client.adapters._errors import openai_dialect_error, refuse_upstream_error
from descoped_llm_client.adapters._provider_options import with_options
from descoped_llm_client.adapters.system_one import (
    _check_sum,
    _number,
    _read_body,
    _take,
    _usage,
)
from descoped_llm_client.decision import (
    Answer,
    ChoiceAnswer,
    ChoiceProbability,
    ChoiceQuestion,
    DecisionCapabilities,
    DecisionRequest,
    DecisionResponse,
    ImagePart,
    JsonPart,
    JsonState,
    PartsState,
    Question,
    QuestionType,
    RefusedAnswer,
    ScoreAnswer,
    ScoreQuestion,
    StatePart,
    TextPart,
    TextState,
    YesNoAnswer,
    YesNoQuestion,
)
from descoped_llm_client.egress import ErrorResponse
from descoped_llm_client.error import LlmProviderError
from descoped_llm_client.types import ProviderKind, _loads_strict_json

#: What OpenAI's route can send: every question type, a JSON state, a state made of parts and a
#: refusal, and no definitions of yes and no, for which its ``predicate`` has no field.
CAPABILITIES = DecisionCapabilities(
    question_types=frozenset(QuestionType),
    yes_no_definitions=False,
    state_json=True,
    state_parts=True,
    refusal=True,
)

#: OpenAI's message for a state longer than the model reads, lowercased: a ``400`` with no code.
_OVER_CONTEXT_PHRASE = "decision input exceeds the token limit"


def check_state(request: DecisionRequest) -> None:
    """Step 5 of the pre-flight: OpenAI takes JSON as an object or an array of objects, so a JSON
    array that holds anything else is `configuration`, as the whole state or as a part of it."""
    match request.state:
        case TextState():
            pass  # any text will do
        case JsonState(value=value):
            _check_json(value)
        case PartsState(parts=parts):
            for part in parts:
                match part:
                    case JsonPart(value=value):
                        _check_json(value)
                    case TextPart() | ImagePart():
                        pass  # hold no JSON
                    case _:
                        assert_never(part)
        case _:
            assert_never(request.state)


def _check_json(value: Any) -> None:
    if isinstance(value, (list, tuple)) and not all(isinstance(item, dict) for item in value):
        raise LlmProviderError.configuration(
            "openai takes JSON in a state as an object or an array of objects"
        )


def request_body(request: DecisionRequest) -> dict[str, Any]:
    """The body of ``POST /v1/decisions``: the questions as a list in the order asked, each named
    by its id."""
    match request.state:
        case TextState(text=text):
            state: Any = text
        case JsonState(value=value):
            state = _user_message([_json_part(value)])
        case PartsState(parts=parts):
            state = _user_message([_wire_part(part) for part in parts])
        case _:
            assert_never(request.state)
    return with_options(
        {
            "model": request.model,
            "input": state,
            "questions": [_wire_question(question) for question in request.questions],
        },
        request.provider_options,
    )


def _user_message(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The ``input`` of one user message with ``content`` as its parts."""
    return [{"role": "user", "content": content}]


def _wire_part(part: StatePart) -> dict[str, Any]:
    match part:
        case TextPart(text=text):
            return {"type": "input_text", "text": text}
        case JsonPart(value=value):
            return _json_part(value)
        case ImagePart(source=source):
            return {"type": "input_image", "image_url": media_url(source)}
        case _:
            assert_never(part)


def _json_part(value: Any) -> dict[str, Any]:
    return {"type": "input_json", "data": value}


def _wire_question(question: Question) -> dict[str, Any]:
    wire: dict[str, Any] = {
        "type": _wire_type(question),
        "name": question.id,
        "instructions": question.instructions,
    }
    match question:
        case YesNoQuestion():
            # Definitions of yes and no are refused before the body is written.
            pass
        case ChoiceQuestion(options=options):
            wire["choices"] = [
                {"value": option.name}
                if option.description is None
                else {"value": option.name, "description": option.description}
                for option in options
            ]
        case ScoreQuestion(levels=levels):
            wire["levels"] = [{"label": level} for level in levels]
        case _:
            assert_never(question)
    return wire


def _wire_type(question: Question) -> str:
    match question:
        case YesNoQuestion():
            return "predicate"
        case ChoiceQuestion():
            return "choice"
        case ScoreQuestion():
            return "score"
        case _:
            assert_never(question)


def parse_openai_decision(request: DecisionRequest, raw_body: bytes) -> DecisionResponse:
    """The answer to ``request`` in the body of a ``2xx`` answer (`spec/v0.3.md` §7.6, OpenAI,
    "Reading the answer"): the answers are matched to the questions by ``name``, and a body that
    breaks a rule is `parse`."""
    body = _read_body(raw_body)
    refuse_upstream_error(
        ProviderKind.OPENAI, body.get("error"), lambda resp: classify_error(resp, request.model)
    )
    model = body.pop("model", None)
    usage = _usage(body.pop("usage", None))
    answers = body.pop("answers", None)
    if not isinstance(answers, list):
        raise LlmProviderError.parse("the decision answer has no list of answers")
    asked = {question.id for question in request.questions}
    by_id: dict[str, dict[str, Any]] = {}
    for answer in answers:
        if not isinstance(answer, dict):
            raise LlmProviderError.parse("an answer is not an object")
        name = answer.pop("name", None)
        if not isinstance(name, str) or name not in asked:
            raise LlmProviderError.parse(
                f"an answer named {name!r}, which is not the id of a question"
            )
        if name in by_id:
            raise LlmProviderError.parse(f"two answers to {name!r}")
        by_id[name] = answer
    read: list[Answer] = []
    for question in request.questions:
        if question.id not in by_id:
            raise LlmProviderError.parse(f"no answer to {question.id!r}")
        read.append(_read_answer(question, by_id[question.id]))
    return DecisionResponse(
        answers=tuple(read),
        model=model if isinstance(model, str) and model else None,
        usage=usage,
        vendor=body,
    )


def _read_answer(question: Question, answer: dict[str, Any]) -> Answer:
    """One answer, of the question's type or a refusal; what is left of ``answer`` is its
    ``vendor``."""
    id_ = question.id

    def fail(detail: str) -> LlmProviderError:
        return LlmProviderError.parse(f"the answer to {id_!r}: {detail}")

    wire_type = _wire_type(question)
    found = answer.pop("type", None)
    if found == "refusal":
        return RefusedAnswer(id=id_, vendor=answer)
    if found != wire_type:
        raise fail(f"its type is {found!r}, not {wire_type} or refusal")

    confidence = _take_number(answer, "confidence", 1, fail)
    match question:
        case YesNoQuestion():
            return YesNoAnswer(
                id=id_,
                probability=_take_number(answer, "probability", 1, fail),
                confidence=confidence,
                vendor=answer,
            )
        case ChoiceQuestion(options=options):
            names = [option.name for option in options]
            choice = _take(answer, "choice")
            if choice is not None and (not isinstance(choice, str) or choice not in names):
                raise fail("choice is not the name of an option")
            probabilities = _take(answer, "probabilities")
            return ChoiceAnswer(
                id=id_,
                choice=choice,
                probabilities=(
                    None
                    if probabilities is None
                    else tuple(
                        ChoiceProbability(name, p)
                        for name, p in zip(names, _listed(probabilities, names, fail), strict=True)
                    )
                ),
                confidence=confidence,
                vendor=answer,
            )
        case ScoreQuestion(levels=levels):
            score = _take_number(answer, "score", len(levels) - 1, fail)
            probabilities = _take(answer, "probabilities")
            return ScoreAnswer(
                id=id_,
                score=score,
                probabilities=(
                    None
                    if probabilities is None
                    else _listed(probabilities, list(range(len(levels))), fail)
                ),
                confidence=confidence,
                vendor=answer,
            )
        case _:
            assert_never(question)


def _take_number(
    answer: dict[str, Any], name: str, top: int, fail: Callable[[str], LlmProviderError]
) -> float | None:
    """A field of an answer that is a number from 0 to ``top``, taken out of it; None when it is
    absent."""
    value = _take(answer, name)
    if value is None:
        return None
    number = _number(value, top)
    if number is None:
        raise fail(f"{name} is not a number from 0 to {top}")
    return number


def _listed(
    value: object, keys: list[str] | list[int], fail: Callable[[str], LlmProviderError]
) -> tuple[float, ...]:
    """The probabilities of a list of ``{ value, probability }`` entries, one for each of
    ``keys`` (the names of the options or the indexes of the levels), in the order of ``keys`` and
    adding up to 1."""
    if not isinstance(value, list):
        raise fail("probabilities is not a list")
    if len(value) != len(keys):
        raise fail("probabilities does not have one entry per option or level")
    read: dict[str | int, float] = {}
    for entry in value:
        if not isinstance(entry, dict):
            raise fail("an entry of probabilities is not an object")
        key = entry.get("value")
        # True equals 1 in Python, and a list or an object cannot be looked up. A level's index
        # may be written 1.0, which is the key 1.
        if isinstance(key, bool) or not isinstance(key, (str, int, float)) or key not in keys:
            raise fail(
                f"an entry of probabilities has the value {key!r}, which is not an option or level"
            )
        if key in read:
            raise fail(f"probabilities has the value {key!r} twice")
        probability = _number(entry.get("probability"), 1)
        if probability is None:
            raise fail(f"the probability of {key!r} is not a number from 0 to 1")
        read[key] = probability
    # One entry for each key and none twice, so every key has one.
    probabilities = tuple(read[key] for key in keys)
    _check_sum(probabilities, fail)
    return probabilities


def classify_error(resp: ErrorResponse, model: str) -> LlmProviderError:
    """The error of OpenAI's decision route: the state that is too long, then the errors of the
    `openai` kind."""
    return over_context(resp, model) or openai_dialect_error(resp, model)


def over_context(resp: ErrorResponse, model: str) -> LlmProviderError | None:
    """`context_exceeded` for OpenAI's ``400`` for a state longer than the model reads: no code,
    the type absent or ``invalid_request_error``, and its message (`spec/v0.3.md` §7.6, OpenAI,
    "Errors"). None for any other error."""
    if resp.status != 400:
        return None
    try:
        body = _loads_strict_json(resp.body)
    except (ValueError, RecursionError):
        return None
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return None

    def named(key: str) -> str | None:
        value = error.get(key)
        return value if isinstance(value, str) and value else None

    message = named("message")
    if (
        named("code") is None
        and named("type") in (None, "invalid_request_error")
        and message is not None
        and _OVER_CONTEXT_PHRASE in message.lower()
    ):
        return LlmProviderError.context_exceeded(model=model)
    return None
