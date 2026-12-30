"""TypeSafe's System One decision protocol (`spec/v0.3.md` §7.6), as TypeSafe, the hosts that serve
its protocol and local decision servers speak it: ``POST {base}/v1/systemone`` for decisions and
``GET {base}/v1/models`` for the model list. A `system_one` provider gives out a `Decider` and no
other call interface. OpenRouter's decision route speaks the same protocol, so the `openrouter`
decider writes its body and reads its answer here, and the `openai` decider reads its body, its
usage and its numbers with the readers here."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, assert_never

from descoped_llm_client.adapters._common import (
    answer_in_string,
    as_token_count_or_none,
    classify_generic_status,
    json_body,
)
from descoped_llm_client.adapters._errors import refuse_upstream_error
from descoped_llm_client.adapters._provider_options import with_options
from descoped_llm_client.credential import (
    ApiKeyCredential,
    GcpAdcCredential,
    OauthBearerCredential,
    ProviderCredential,
    _clone_credential,
)
from descoped_llm_client.decision import (
    MAX_STATE_DEPTH,
    Answer,
    ChoiceAnswer,
    ChoiceProbability,
    ChoiceQuestion,
    DecisionCapabilities,
    DecisionRequest,
    DecisionResponse,
    DecisionUsage,
    JsonState,
    PartsState,
    Question,
    QuestionType,
    RefusedAnswer,
    ScoreAnswer,
    ScoreQuestion,
    TextState,
    YesNoAnswer,
    YesNoQuestion,
    check_decision_request,
)
from descoped_llm_client.egress import CallSpec, ErrorResponse, HttpEgress
from descoped_llm_client.error import _PROVIDER_CLOSED, LlmProviderError
from descoped_llm_client.observed import decision_call_usage
from descoped_llm_client.profile import ProviderProfile
from descoped_llm_client.provider import CancellationToken, ClientOptions, Decider, Provider
from descoped_llm_client.types import (
    ModelInfo,
    ProviderAuthMode,
    ProviderKind,
    TokenUsage,
    _loads_strict_json,
)

SYSTEM_ONE_DEFAULT_BASE_URL = "https://api.typesafe.ai"

#: How far the probabilities of one answer may add up away from 1: servers round each of them.
_SUM_TOLERANCE = 0.02

#: The phrases of an error that says the state does not fit the model: TypeSafe's code,
#: llama.cpp's ``500``, Ollama's ``400`` and DeepInfra's ``400`` for a decision model, which reads
#: a prompt in one step. Matched on the lowercased text of the error.
_CONTEXT_EXCEEDED_PHRASES = (
    "max_tokens_exceeded",
    "is too large to process",
    "the prompt is longer than the context length",
    "prompt tokens exceed max_num_batched_tokens",
)

#: What the protocol can send: every question type, definitions of yes and no, a JSON state and a
#: refusal, and no state made of parts. The `system_one` and `openrouter` deciders both have it.
_CAPABILITIES = DecisionCapabilities(
    question_types=frozenset(QuestionType),
    yes_no_definitions=True,
    state_json=True,
    state_parts=False,
    refusal=True,
)


class _Connection:
    """What every call needs: where the provider is, the credential and the egress. The provider
    and its decider share one, so there is one copy of the secret, wiped when the provider is
    closed."""

    def __init__(
        self,
        profile: ProviderProfile,
        credential: ApiKeyCredential | OauthBearerCredential | None,
        egress: HttpEgress,
    ) -> None:
        self.profile = profile
        self.credential = credential
        self.egress = egress
        self.closed = False

    def url(self, path: str) -> str:
        return f"{self.profile.base_url or SYSTEM_ONE_DEFAULT_BASE_URL}{path}"

    def auth_headers(self) -> dict[str, str]:
        cred = self.credential
        match cred:
            case None:
                return {}
            case ApiKeyCredential():
                return {"authorization": f"Bearer {cred._expose_key()}"}
            case OauthBearerCredential():
                return {"authorization": f"Bearer {cred._expose_token()}"}
            case _:
                assert_never(cred)

    def check_open(self, cancel: CancellationToken | None) -> None:
        """Steps 1 and 2 of every pre-flight: cancellation, then a closed provider."""
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if self.closed:
            raise LlmProviderError.configuration(_PROVIDER_CLOSED)


def _own_credential(
    credential: ProviderCredential | None, profile: ProviderProfile
) -> ApiKeyCredential | OauthBearerCredential | None:
    """The provider's own copy of an api_key or oauth_bearer credential; none only on a loopback
    server."""
    match credential:
        case None:
            if not profile.allows_authless:
                raise LlmProviderError.configuration(
                    "system_one requires an api_key or oauth_bearer credential unless its "
                    "base_url is a loopback address"
                )
            return None
        # Separate arms so `ty` narrows the overloaded `_clone_credential` return type.
        case ApiKeyCredential():
            return _clone_credential(credential)
        case OauthBearerCredential():
            return _clone_credential(credential)
        case GcpAdcCredential():
            raise LlmProviderError.configuration(
                "system_one requires an api_key or oauth_bearer credential, got "
                f"{credential.auth_mode().value}"
            )
        case _:
            assert_never(credential)


class SystemOneProvider(Provider):
    """System One decisions (`/v1/systemone`) and TypeSafe's model list (`/v1/models`)."""

    def __init__(
        self,
        profile: ProviderProfile,
        credential: ProviderCredential | None = None,
        options: ClientOptions | None = None,
    ) -> None:
        if profile.kind is not ProviderKind.SYSTEM_ONE:
            raise LlmProviderError.configuration(
                "SystemOneProvider requires ProviderKind.SYSTEM_ONE"
            )
        own = _own_credential(credential, profile)
        try:
            egress = HttpEgress(options if options is not None else ClientOptions(), profile, own)
        except BaseException:
            # The egress refuses an observer (spec §6.5); wipe the copy of the secret made above.
            if own is not None:
                own.close()
            raise
        self._connection = _Connection(profile, own, egress)
        self._decider = _SystemOneDecider(self._connection)

    def name(self) -> str:
        return self._connection.profile.id

    def kind(self) -> ProviderKind:
        return ProviderKind.SYSTEM_ONE

    def auth_mode(self) -> ProviderAuthMode:
        cred = self._connection.credential
        return ProviderAuthMode.UNSPECIFIED if cred is None else cred.auth_mode()

    def decider(self) -> Decider:
        return self._decider

    async def list_models(self, cancel: CancellationToken | None = None) -> list[ModelInfo]:
        connection = self._connection
        connection.check_open(cancel)
        return await connection.egress.unary(
            cancel,
            CallSpec.list_models(),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "GET", connection.url("/v1/models"), headers=connection.auth_headers()
            ),
            lambda resp: _classify_error(resp, ""),
            _parse_models,
            lambda _models: None,
        )

    async def aclose(self) -> None:
        connection = self._connection
        connection.closed = True
        try:
            if connection.credential is not None:
                connection.credential.close()
        finally:
            await connection.egress.aclose()


class _SystemOneDecider(Decider):
    def __init__(self, connection: _Connection) -> None:
        self._connection = connection

    def capabilities(self) -> DecisionCapabilities:
        return _CAPABILITIES

    async def decide(
        self,
        request: DecisionRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> DecisionResponse:
        connection = self._connection
        connection.check_open(cancel)
        req = (
            request if isinstance(request, DecisionRequest) else DecisionRequest.from_dict(request)
        )
        check_decision_request(req, _CAPABILITIES)
        body = _request_body(req)
        url = connection.url("/v1/systemone")
        return await connection.egress.unary(
            cancel,
            CallSpec.decide(req.model, decision_usage),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                url,
                headers={"content-type": "application/json", **connection.auth_headers()},
                content=json_body(body),
            ),
            lambda resp: _classify_error(resp, req.model),
            lambda raw_body: parse_answer(req, raw_body),
            decision_call_usage,
        )


def _request_body(
    request: DecisionRequest, provider: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The body of ``POST /v1/systemone``. A dict keeps the order its members are written in, so
    the members of ``questions`` and of a choice's ``criteria`` go out in the order given, and any
    that ``provider_options`` adds come after them. ``provider`` is OpenRouter's preferences
    object."""
    match request.state:
        case TextState(text=text):
            state: Any = text
        case JsonState(value=value):
            state = value
        case PartsState():
            raise LlmProviderError.internal(
                "a state of parts passed the pre-flight of a wire that has no form for it"
            )
        case _:
            assert_never(request.state)
    questions = {question.id: _wire_question(question) for question in request.questions}
    body: dict[str, Any] = {"model": request.model, "state": state, "questions": questions}
    if provider is not None:
        body["provider"] = provider
    return with_options(body, request.provider_options)


def _wire_question(question: Question) -> dict[str, Any]:
    match question:
        case YesNoQuestion():
            criteria: dict[str, str] = {}
            if question.true_means is not None:
                criteria["true"] = question.true_means
            if question.false_means is not None:
                criteria["false"] = question.false_means
            wire: dict[str, Any] = {"type": "noul", "instructions": question.instructions}
            if criteria:
                wire["criteria"] = criteria
            return wire
        case ChoiceQuestion():
            return {
                "type": "choice",
                "instructions": question.instructions,
                "criteria": {option.name: option.description for option in question.options},
            }
        case ScoreQuestion():
            return {
                "type": "score",
                "instructions": question.instructions,
                "criteria": list(question.levels),
            }
        case _:
            assert_never(question)


def _wire_type(question: Question) -> str:
    match question:
        case YesNoQuestion():
            return "noul"
        case ChoiceQuestion():
            return "choice"
        case ScoreQuestion():
            return "score"
        case _:
            assert_never(question)


# A JSON string, read to its closing quote or, when it has none, to the end of the text, or one
# bracket of an object or an array. The closing quote is optional so that a match never fails and
# is tried again further on: the scan stays linear in the size of the body.
_STRUCTURE = re.compile(rb'"[^"\\]*(?:\\[\s\S][^"\\]*)*"?|[\[{\]}]')


def _nested_deeper_than(raw: bytes, max_depth: int) -> bool:
    """Whether JSON text opens an object or an array more than ``max_depth`` levels deep, read
    before the text is parsed and stopping at the first level too deep, so that the parser never
    descends that far. A byte of a UTF-8 sequence is never an ASCII bracket or quote."""
    depth = 0
    for match in _STRUCTURE.finditer(raw):
        first = match.group()[0]
        if first in b"[{":
            depth += 1
            if depth > max_depth:
                return True
        elif first in b"]}":
            depth -= 1
    return False


def parse_answer(request: DecisionRequest, raw_body: bytes) -> DecisionResponse:
    """The answer to ``request`` in the body of a ``2xx`` answer (`spec/v0.3.md` §7.6, "Reading
    the answer"). A wrong answer cannot be told from a right one, so a body that breaks a rule is
    `parse`."""
    body = _read_body(raw_body)
    refuse_upstream_error(
        ProviderKind.SYSTEM_ONE,
        body.get("error"),
        lambda resp: _classify_error(resp, request.model),
    )
    return _read_decision(request, body)


def _read_body(raw_body: bytes) -> dict[str, Any]:
    """The body of a ``2xx`` answer: a JSON object, each key once, nested at most
    `MAX_STATE_DEPTH` levels."""
    if _nested_deeper_than(raw_body, MAX_STATE_DEPTH):
        raise LlmProviderError.parse(
            f"invalid decision JSON: the body is nested more than {MAX_STATE_DEPTH} levels deep"
        )
    try:
        body = _loads_strict_json(raw_body, unique_keys=True)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid decision JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise LlmProviderError.parse("the decision answer is not a JSON object")
    return body


def _read_decision(request: DecisionRequest, body: dict[str, Any]) -> DecisionResponse:
    """The answer to ``request`` in a body `_read_body` read; what no field names stays in
    ``vendor``."""
    if body.get("truncated") is True:
        # The answers are about a state the model did not read whole.
        raise LlmProviderError.context_exceeded(model=request.model)
    model = body.pop("model", None)
    usage = _usage(body.pop("usage", None))
    answers = body.pop("answers", None)
    if not isinstance(answers, dict):
        raise LlmProviderError.parse("the decision answer has no object of answers")
    asked = {question.id for question in request.questions}
    unasked = next((id_ for id_ in answers if id_ not in asked), None)
    if unasked is not None:
        raise LlmProviderError.parse(f"an answer for {unasked!r}, which was not asked")
    read: list[Answer] = []
    for question in request.questions:
        if question.id not in answers:
            raise LlmProviderError.parse(f"no answer to {question.id!r}")
        answer = answers[question.id]
        if not isinstance(answer, dict):
            raise LlmProviderError.parse(f"the answer to {question.id!r} is not an object")
        read.append(_read_answer(question, answer, _ANSWERS))
    return DecisionResponse(
        answers=tuple(read),
        model=model if isinstance(model, str) and model else None,
        usage=usage,
        vendor=body,
    )


def decision_usage(answer: dict[str, Any]) -> TokenUsage | None:
    """The tokens of a decision answer's ``usage``."""
    usage = _usage(answer.get("usage"))
    return None if usage is None else usage.to_token_usage()


def _usage(usage: object) -> DecisionUsage | None:
    """The counts the provider reports; None when it reports no ``input_tokens``. Its fields that
    no count names are its ``vendor``, ``input_tokens_details`` among them without
    ``cached_tokens`` when anything else is left in it."""
    if not isinstance(usage, dict):
        return None
    input_tokens = as_token_count_or_none(usage.get("input_tokens"))
    if input_tokens is None:
        return None
    output_tokens = as_token_count_or_none(usage.get("output_tokens"))
    cached_input_tokens = None
    vendor: dict[str, Any] = {}
    for name, value in usage.items():
        match name:
            case "input_tokens" | "output_tokens":
                pass  # counts, read above
            case "input_tokens_details":
                if isinstance(value, dict):
                    details = {k: v for k, v in value.items() if k != "cached_tokens"}
                    cached_input_tokens = as_token_count_or_none(value.get("cached_tokens"))
                    if details:
                        vendor[name] = details
            case _:
                vendor[name] = value
    return DecisionUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_input_tokens,
        vendor=vendor,
    )


@dataclass(frozen=True, slots=True)
class _AnswerForm:
    """How a wire writes an answer, where System One's and OpenAI's differ."""

    #: The type of the answer to a ``yes_no`` question.
    yes_no_type: str
    #: The field of that answer with its probability.
    yes_no_field: str
    #: Whether the answer to a ``score`` question gives the levels again as ``legend``.
    legend: bool
    #: Reads one probability for each of the names of the options or the indexes of the levels, in
    #: their order.
    probabilities: Callable[
        [object, Sequence[str] | Sequence[int], Callable[[str], LlmProviderError]],
        tuple[float, ...],
    ]

    def wire_type(self, question: Question) -> str:
        match question:
            case YesNoQuestion():
                return self.yes_no_type
            case ChoiceQuestion():
                return "choice"
            case ScoreQuestion():
                return "score"
            case _:
                assert_never(question)


def _read_answer(question: Question, answer: dict[str, Any], form: _AnswerForm) -> Answer:
    """One answer, of the question's type or a refusal; what is left of ``answer`` is its
    ``vendor``."""
    id_ = question.id

    def fail(detail: str) -> LlmProviderError:
        return LlmProviderError.parse(f"the answer to {id_!r}: {detail}")

    wire_type = form.wire_type(question)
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
                probability=_take_number(answer, form.yes_no_field, 1, fail),
                confidence=confidence,
                vendor=answer,
            )
        case ChoiceQuestion(options=options):
            names = [option.name for option in options]
            choice = _take(answer, "choice")
            if choice is not None and (not isinstance(choice, str) or choice not in names):
                raise fail("choice is not the name of an option")
            stated = _take(answer, "probabilities")
            return ChoiceAnswer(
                id=id_,
                choice=choice,
                probabilities=(
                    None
                    if stated is None
                    else tuple(
                        ChoiceProbability(name, p)
                        for name, p in zip(
                            names, form.probabilities(stated, names, fail), strict=True
                        )
                    )
                ),
                confidence=confidence,
                vendor=answer,
            )
        case ScoreQuestion(levels=levels):
            if form.legend:
                # The levels again by index: the caller has them.
                answer.pop("legend", None)
            score = _take_number(answer, "score", len(levels) - 1, fail)
            stated = _take(answer, "probabilities")
            return ScoreAnswer(
                id=id_,
                score=score,
                probabilities=(
                    None if stated is None else form.probabilities(stated, range(len(levels)), fail)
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


def _take(answer: dict[str, Any], name: str) -> Any:
    """A field of an answer, taken out of it; one whose value is null is absent."""
    return answer.pop(name, None)


def _number(value: object, top: float) -> float | None:
    """A JSON number from 0 to ``top``, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if 0 <= value <= top else None


def _keyed(
    value: object,
    keys: Sequence[str] | Sequence[int],
    fail: Callable[[str], LlmProviderError],
) -> tuple[float, ...]:
    """The probabilities of an object whose keys are exactly ``keys`` as text, in their order,
    adding up to 1."""
    if not isinstance(value, dict):
        raise fail("probabilities is not an object")
    if len(value) != len(keys):
        raise fail("probabilities does not have one entry per option or level")
    read: list[float] = []
    for key in map(str, keys):
        if key not in value:
            raise fail(f"probabilities has no entry for {key!r}")
        probability = _number(value[key], 1)
        if probability is None:
            raise fail(f"the probability of {key!r} is not a number from 0 to 1")
        read.append(probability)
    _check_sum(read, fail)
    return tuple(read)


#: System One's form: the probabilities are an object, keyed by option name or level index.
_ANSWERS = _AnswerForm(yes_no_type="noul", yes_no_field="noul", legend=True, probabilities=_keyed)


def _check_sum(probabilities: Sequence[float], fail: Callable[[str], LlmProviderError]) -> None:
    """The probabilities of one answer add up to 1 within `_SUM_TOLERANCE`."""
    total = sum(probabilities)
    if abs(total - 1.0) > _SUM_TOLERANCE:
        raise fail(f"the probabilities add up to {total}, not 1")


def _parse_models(raw_body: bytes) -> list[ModelInfo]:
    """``GET /v1/models`` in TypeSafe's shape: ``models[].name``. A description and a release
    date have no field whose meaning fits, so each entry is read for its name alone."""
    try:
        body = _loads_strict_json(raw_body)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid models list JSON: {exc}") from exc
    if isinstance(body, dict):
        refuse_upstream_error(
            ProviderKind.SYSTEM_ONE, body.get("error"), lambda resp: _classify_error(resp, "")
        )
    models = body.get("models") if isinstance(body, dict) else None
    if not isinstance(models, list):
        raise LlmProviderError.parse("models list response missing 'models' array")
    infos: list[ModelInfo] = []
    for entry in models:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name:
            raise LlmProviderError.parse("models list entry missing non-empty 'name'")
        infos.append(ModelInfo(id=name))
    return infos


def _classify_error(resp: ErrorResponse, model: str) -> LlmProviderError:
    """The error of an answer (`spec/v0.3.md` §7.6, "Errors"), keyed on the protocol and never on a
    model name."""
    text = _error_text(resp.body)
    over_context = _context_exceeded(resp.status, text, model)
    return over_context if over_context is not None else classify_generic_status(resp, text)


def _context_exceeded(status: int, text: str, model: str) -> LlmProviderError | None:
    """`context_exceeded` when an error of ``status``, ``400`` or above but not ``402`` or
    ``429``, says in ``text`` that the state does not fit the model (`spec/v0.3.md` §7.6, System
    One rule 2), whatever the status says: sending it again cannot succeed. None otherwise."""
    if status in (402, 429) or status < 400:
        return None
    lower = text.lower()
    if any(phrase in lower for phrase in _CONTEXT_EXCEEDED_PHRASES):
        return LlmProviderError.context_exceeded(model=model)
    return None


def _error_text(body: bytes) -> str:
    """The text of an error body, read from the shapes the servers of the protocol send; the first
    shape the body has gives it."""
    raw = body.decode("utf-8", errors="replace")
    try:
        fields = _loads_strict_json(body)
    except (ValueError, RecursionError):
        return raw
    if not isinstance(fields, dict):
        return raw
    detail = fields.get("detail")
    error = fields.get("error")
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list) and (text := _validation_text(detail)) is not None:
        return text
    if isinstance(detail, dict):
        if (text := _coded_message(detail)) is not None:
            return text
        try:
            return answer_in_string(detail)
        except LlmProviderError:
            return raw
    if isinstance(error, dict) and (text := _coded_message(error)) is not None:
        return text
    if (text := _coded_message(fields)) is not None:
        return text
    if isinstance(error, str):
        return error
    return raw


def _validation_text(entries: list[Any]) -> str | None:
    """FastAPI's validation entries: each ``msg``, after its ``loc`` joined with ``.`` and
    ``: ``."""
    texts: list[str] = []
    for entry in entries:
        message = entry.get("msg") if isinstance(entry, dict) else None
        if not isinstance(message, str):
            continue
        loc = entry.get("loc")
        if (
            isinstance(loc, list)
            and loc
            and all(isinstance(part, str) or type(part) is int for part in loc)
        ):
            texts.append(f"{'.'.join(str(part) for part in loc)}: {message}")
        else:
            texts.append(message)
    return "; ".join(texts) if texts else None


def _coded_message(obj: dict[str, Any]) -> str | None:
    """An object's ``message`` string, after its ``code``, or else its ``type``, and ``: `` when
    that is a non-empty string."""
    message = obj.get("message")
    if not isinstance(message, str):
        return None
    for key in ("code", "type"):
        prefix = obj.get(key)
        if isinstance(prefix, str) and prefix:
            return f"{prefix}: {message}"
    return message


__all__ = ["SYSTEM_ONE_DEFAULT_BASE_URL", "SystemOneProvider", "parse_answer"]
