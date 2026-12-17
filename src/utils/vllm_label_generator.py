"""Generate entity substitutes in batches with vLLM, one seed per request.

The default prompt is the paper's with the language left out, as on CoNLL-2003,
and the reply schema is the one of its Ollama path (`ollama_label_generator.py`).
Three other prompts name the language of the text, as the paper did on
Synthetic PII, ask in that language, or ask in English in the translated
prompt's layout (`PROMPTS`). The pure core builds the
requests and parses the replies; the engine is any callable that turns
conversations and seeds into replies, and `vllm_engine` builds the vLLM one.
"""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from src.utils.evaluate import get_true_entities

# ===============================
# Constants
# ===============================

SYSTEM_PROMPT = "You are a helpful AI assistant for generating replacements for text entities."
# with no attributes the paper's script leaves a double space
USER_PROMPT = "What is a random {attributes} {label} replacement for {text}? Respond only with the replacement."
# the same request in each language of the test sets: the bracketed type word
# needs no inflection, so any label fits
SYSTEM_PROMPTS = {
    "Slovene": "Si koristen pomočnik z umetno inteligenco za ustvarjanje zamenjav za entitete v besedilu.",
    "German": "Du bist ein hilfreicher KI-Assistent, der Ersetzungen für Textentitäten erzeugt.",
    "Dutch": "Je bent een behulpzame AI-assistent die vervangingen voor tekstentiteiten genereert.",
    "French": "Tu es un assistant IA utile qui génère des remplacements pour des entités textuelles.",
    "Italian": "Sei un utile assistente IA che genera sostituzioni per entità testuali.",
    "Greek": "Είσαι ένας χρήσιμος βοηθός τεχνητής νοημοσύνης που δημιουργεί αντικαταστάσεις για οντότητες κειμένου.",
}
REQUEST_PROMPTS = {
    "English": "Suggest a random replacement for: {text} (type: {label}). Respond only with the replacement.",
    "Slovene": "Predlagaj naključno zamenjavo za: {text} (vrsta: {label}). Odgovori samo z zamenjavo.",
    "German": "Schlage einen zufälligen Ersatz vor für: {text} (Typ: {label}). Antworte nur mit dem Ersatz.",
    "Dutch": "Bedenk een willekeurige vervanging voor: {text} (type: {label}). Antwoord alleen met de vervanging.",
    "French": "Propose un remplacement aléatoire pour : {text} (type : {label}). Réponds uniquement avec le remplacement.",
    "Italian": "Suggerisci una sostituzione casuale per: {text} (tipo: {label}). Rispondi solo con la sostituzione.",
    "Greek": "Πρότεινε μια τυχαία αντικατάσταση για: {text} (τύπος: {label}). Απάντησε μόνο με την αντικατάσταση.",
}
# SSJ500k labels its Slovene text with English type words
TRANSLATED_LABELS = {
    "Slovene": {"person": "oseba", "location": "lokacija", "organization": "organizacija"},
}
# english: the paper's on CoNLL-2003; named: the paper's on Synthetic PII, with the
# language of the text before the type; native: in the language of the text;
# english-request: native's layout in English
PROMPTS = ("english", "named", "native", "english-request")
# the Ollama path's Replacement schema, one string field, as a pattern: at most
# four whitespace characters per gap, since unbounded JSON whitespace let models
# loop until the token limit, and forbidding it distorted their tokens
JSON_GAP = r"[ \t\n\r]{0,4}"
JSON_STRING = r'"([^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u[0-9a-fA-F]{4})*"'
REPLY_PATTERN = rf'\{{{JSON_GAP}"replacement"{JSON_GAP}:{JSON_GAP}{JSON_STRING}{JSON_GAP}\}}'
SCHEMA_ANSWER = re.compile(REPLY_PATTERN)
# request seeds stay below 2**31 so every engine accepts them
SEED_BYTES = 4
SEED_MASK = 2**31 - 1

# ===============================
# Types
# ===============================


@dataclass(frozen=True)
class Reply:
    """One engine reply: its text, how many tokens it generated, and whether the token limit cut it."""

    text: str
    generated_tokens: int
    cut_off: bool


Engine = Callable[[List[List[dict]], List[int]], List[Reply]]

# ===============================
# Helpers
# ===============================


def request_seed(run_seed: int, sentence_index: int, entity_index: int) -> int:
    """Returns the seed of one request, fixed by the run seed and the entity's place in the test set."""
    digest = hashlib.sha256(f"{run_seed}:{sentence_index}:{entity_index}".encode()).digest()
    return int.from_bytes(digest[:SEED_BYTES], "big") & SEED_MASK


def substitute_messages(text: str, label: str, language: str = "English", prompt: str = "english") -> List[dict]:
    """Returns the conversation asking for a substitute of one entity.

    English text has no translated prompt: under `native` it gets the `english` one.

    Args:
        text: The entity's text.
        label: The entity's type, as the dataset words it.
        language: The language of the text the entity comes from, such as "Slovene".
        prompt: One of `PROMPTS`.

    Returns:
        The system and the user message.

    Raises:
        ValueError: If the prompt is unknown or has no translation into the language.
    """

    if prompt not in PROMPTS:
        raise ValueError(f"prompt {prompt!r} is not one of {PROMPTS}")
    if prompt == "native" and language not in REQUEST_PROMPTS:
        raise ValueError(f"the prompt has no translation into {language!r}")

    # fill the prompt
    system, user = SYSTEM_PROMPT, USER_PROMPT.format(attributes="", text=text, label=label)
    if prompt == "named":
        user = USER_PROMPT.format(attributes=language, text=text, label=label)
    elif prompt == "english-request":
        user = REQUEST_PROMPTS["English"].format(text=text, label=label)
    elif prompt == "native" and language != "English":
        translated = TRANSLATED_LABELS.get(language, {}).get(label, label)
        system, user = SYSTEM_PROMPTS[language], REQUEST_PROMPTS[language].format(text=text, label=translated)

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def split_reply(text: str) -> Tuple[str, str, bool]:
    """Splits a reply into its reasoning, its substitute and whether the substitute came in the schema.

    The last schema object in the reply is the answer and everything before it
    the reasoning. A reply with no valid schema object is kept as free text,
    as the Ollama path's fallback did. The substitute then gets the paper's
    clean-up: one trailing period removed, an empty substitute made a space.

    Args:
        text: The reply text as the engine returned it.

    Returns:
        The reasoning text, the substitute and True when the schema held.
    """

    # take the last schema object as the answer
    reasoning, substitute, schema_ok = "", text.strip(), False
    for match in reversed(list(SCHEMA_ANSWER.finditer(text))):
        try:
            answer = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        if isinstance(answer.get("replacement"), str):
            reasoning, substitute, schema_ok = text[: match.start()].strip(), answer["replacement"], True
            break

    # clean up as the paper's script did
    if substitute.endswith("."):
        substitute = substitute[:-1]
    if substitute == "":
        substitute = " "

    return reasoning, substitute, schema_ok


def substitute_requests(test_set: Sequence[dict], run_seed: int) -> List[dict]:
    """Returns one request per distinct entity span of each sentence, in test-set order.

    A span labelled twice is substituted once, under its first label, as the
    paper's script does.
    """

    requests = []
    for sentence_index, sentence in enumerate(test_set):
        seen_spans = set()
        entities = get_true_entities(sentence["ner"], sentence["tokenized_text"])
        for entity_index, entity in enumerate(entities):
            span = (entity["start_index"], entity["end_index"])
            if span in seen_spans:
                continue
            seen_spans.add(span)
            requests.append(
                {
                    "sentence_index": sentence_index,
                    "entity_index": entity_index,
                    "start_index": entity["start_index"],
                    "end_index": entity["end_index"],
                    "original_text": entity["text"],
                    "label": entity["label"],
                    "seed": request_seed(run_seed, sentence_index, entity_index),
                }
            )
    return requests


# ===============================
# Generation
# ===============================


def generate_substitutes(
    test_set: Sequence[dict], engine: Engine, run_seed: int, prompt: str = "english"
) -> List[dict]:
    """Generates one substitute per entity span of a test set.

    Args:
        test_set: GLiNER examples, each with its tokens, its entities as token spans and its language.
        engine: Turns a list of conversations and their seeds into one reply each.
        run_seed: The generation's seed; each request's seed derives from it.
        prompt: The prompt to ask with, one of `PROMPTS`.

    Returns:
        One record per request, in test-set order: the request, the substitute,
        the reasoning, whether the schema held, whether the token limit cut the
        reply, and the generated token count.
    """

    requests = substitute_requests(test_set, run_seed)
    conversations = [
        substitute_messages(r["original_text"], r["label"], test_set[r["sentence_index"]]["language"], prompt)
        for r in requests
    ]
    replies = engine(conversations, [r["seed"] for r in requests])

    substitutes = []
    for request, reply in zip(requests, replies, strict=True):
        reasoning, substitute, schema_ok = split_reply(reply.text)
        substitutes.append(
            {
                **request,
                "generated_text": substitute,
                "reasoning": reasoning,
                "schema_ok": schema_ok,
                "cut_off": reply.cut_off,
                "generated_tokens": reply.generated_tokens,
            }
        )
    return substitutes


def generation_summary(substitutes: Sequence[dict], seconds: float) -> dict:
    """Summarises one generation run: its speed and its failed replies.

    Args:
        substitutes: The records `generate_substitutes` returned.
        seconds: The wall-clock seconds the engine took for them, model loading excluded.

    Returns:
        The substitute count, seconds and generated tokens per substitute, and the
        counts of empty, schema-breaking and cut-off replies and of substitutes
        that copy their source text.
    """
    count = len(substitutes)
    return {
        "substitutes": count,
        "seconds_per_substitute": seconds / count,
        "generated_tokens_per_substitute": sum(s["generated_tokens"] for s in substitutes) / count,
        "empty_replies": sum(s["generated_text"] == " " for s in substitutes),
        "schema_breaking_replies": sum(not s["schema_ok"] for s in substitutes),
        "cut_off_replies": sum(s["cut_off"] for s in substitutes),
        "copied_substitutes": sum(s["generated_text"] == s["original_text"] for s in substitutes),
    }


def vllm_engine(
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    thinking_token_budget: Optional[int] = None,
    chat_template_kwargs: Optional[dict] = None,
    engine_kwargs: Optional[dict] = None,
) -> Engine:
    """Loads a model in vLLM and returns an engine that answers in the reply schema.

    Args:
        model: The Hugging Face model id.
        temperature: The sampling temperature.
        top_p: The nucleus sampling threshold.
        max_tokens: The most tokens a reply may generate, reasoning included.
        thinking_token_budget: The most reasoning tokens, for a reasoning model.
        chat_template_kwargs: Chat template switches, such as enable_thinking or reasoning_effort.
        engine_kwargs: Arguments of vllm.LLM, such as the reasoning parser or max_model_len.

    Returns:
        The engine, a callable from conversations and seeds to replies.
    """

    # spawn the engine process: a forked one cannot start CUDA the parent began
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    llm = LLM(model=model, **(engine_kwargs or {}))
    budget = {} if thinking_token_budget is None else {"thinking_token_budget": thinking_token_budget}

    def engine(conversations: List[List[dict]], seeds: List[int]) -> List[Reply]:
        sampling = [
            SamplingParams(
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                seed=seed,
                structured_outputs=StructuredOutputsParams(regex=REPLY_PATTERN),
                **budget,
            )
            for seed in seeds
        ]
        outputs = llm.chat(conversations, sampling, chat_template_kwargs=chat_template_kwargs)
        return [
            Reply(
                text=o.outputs[0].text,
                generated_tokens=len(o.outputs[0].token_ids),
                cut_off=o.outputs[0].finish_reason == "length",
            )
            for o in outputs
        ]

    return engine
