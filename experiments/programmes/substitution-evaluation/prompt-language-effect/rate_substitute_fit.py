"""Rate how well each substitute fits its sentence with Claude Opus, blind to its prompt.

Every entity of a non-English sentence is one gap. The judge sees the sentence
with the entity left out and the distinct substitutes of every variant, the
original entity among them and, for a person, one name from the English
sentences, shuffled and unlabelled. It rates each from 1 to 5. A near-copy of
the source and an empty reply are not shown: they rate 1 by rule (D2).

The calls go through `claude -p` with no tools, project instructions, memory or
plugins loaded. Each call's ratings are saved as it returns, so a rerun of the
same command resumes after a stop, such as the plan's usage limit. A call the
model's safety filter declines, with an empty reply or one another model
finished, is not asked again: it is saved without ratings.

Args:
    --config    the judge config of another experiment, whose variants.yaml and run map
                are read and whose MLflow experiment gets the run (default: this one's)
    --tier      scratch or tracked: the generations folder read and the ratings folder written
    --variants  the variants to rate (default: all of variants.yaml and of the config's
                groups; a scratch run names them, since it has no stored variants)
    --datasets  the datasets to rate (default: all of the run map's originals)
    --test_set  another test set in the same format, for one dataset (scratch runs only)
    --calls     rate only the first N calls' gaps, repeats included (scratch runs only)

MLFLOW_TRACKING_URI must be set, by ~/.claude/skills/exp/scripts/tracking-env.sh.

Example:
    PYTHONPATH=. .venv/bin/python \
        experiments/programmes/substitution-evaluation/prompt-language-effect/rate_substitute_fit.py --tier tracked
"""

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import mlflow
import yaml
from tqdm import tqdm

EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT_DIR.parents[2] / "tools"))

from analysis_helpers import (  # noqa: E402
    HIGHEST,
    LOWEST,
    REPO_DIR,
    config_experiment,
    file_sha256,
    git_value,
    is_shown,
    load_json,
    load_lines,
    one_line,
    record_branch,
    substitutes_path,
)


# ======================================
# Constants
# ======================================


CONFIG_PATH = EXPERIMENT_DIR / "configs" / "judge-substitute-fit.yaml"
GAP = "[GAP]"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# the candidate orders: 0 rates every gap, 1 repeats a few calls in another order
ORDERS = (0, 1)
# a titled reference name would be rated for its title
TITLE = re.compile(r"^(dr|mr|mrs|ms|prof)\b", re.IGNORECASE)
# more declined calls than this share of all calls stop the run
DECLINED_LIMIT = 0.05
RATING = re.compile(r"([A-Z])\s*[:=]?\s*(\d+)")

SYSTEM_PROMPT = """You rate candidate texts for a gap in a sentence. Each task gives the language of a sentence, the sentence with one entity replaced by [GAP], the type of the missing entity as a short label, and lettered candidates.

Rate every candidate from 1 to 5 for how well it fits the gap:
5 - the right kind of entity, natural in a text of that language, and grammatical in its place
4 - fits, with one slight oddity
3 - the right kind of entity, but clearly out of place in this language or sentence, or in the wrong grammatical form
2 - only loosely the right kind of entity, or hard to read in its place
1 - the wrong kind of entity, or not usable text

A name that is usual where the language is spoken fits better than a foreign one, unless the sentence itself calls for a foreign one. The format should suit the place too, such as a date or an identifier written the way such a text would write it.

Rate each candidate on its own merits: several may share a rating. Do not try to guess which candidate stood in the sentence, and do not check whether a person, company or address exists. The label can be loose, so let the sentence decide what kind of entity is missing.

For each task, return its number and one line with every letter and its rating, such as "A4 B2 C5"."""

REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "number": {"type": "integer"},
                    "ratings": {"type": "string", "description": "every letter with its rating, such as A4 B2 C5"},
                },
                "required": ["number", "ratings"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["tasks"],
    "additionalProperties": False,
}


# ======================================
# Gaps and candidates
# ======================================


def seeded(*parts) -> random.Random:
    """A random generator fixed by its parts, the same on every machine."""
    return random.Random(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest())


def split_at_entity(example: dict, start: int, end: int) -> tuple:
    """The example's text before, inside and after the tokens from start to end, both included.

    Raises:
        ValueError: If a token is not found in the text.
    """
    position, offsets = 0, []
    for token in example["tokenized_text"][: end + 1]:
        found = example["text"].find(token, position)
        if found < 0:
            raise ValueError(f"token {token!r} not found in {example['text']!r}")
        position = found + len(token)
        offsets.append((found, position))
    first, last = offsets[start][0], offsets[end][1]
    return example["text"][:first], example["text"][first:last], example["text"][last:]


def build_gaps(
    dataset: str,
    test_set: Sequence[dict],
    substitutes: Dict[str, List[dict]],
    persons: dict,
    english_names: List[str],
    groups: Optional[Dict[str, List[str]]] = None,
) -> List[dict]:
    """One gap per substituted entity of the non-English sentences, with its distinct candidates.

    With groups, an entity gives one gap per group, holding that group's substitutes
    only. Its original and its English name are the same in every group.

    Args:
        dataset: The dataset's name.
        test_set: The original examples.
        substitutes: Each variant's substitute records, all for the same entities in the same order.
        persons: The case-folded type words that name a person, per language.
        english_names: Person names of English sentences, one of which joins each person's candidates.
        groups: The variants of each group, when they are too many for one call.

    Returns:
        Gaps with their place, language, label, sentence, original text as the sentence
        writes it, the reference name of a person, the sorted distinct candidates and
        the group, if any.

    Raises:
        ValueError: If two variants hold different entities.
    """

    gaps = []
    for records in zip(*substitutes.values(), strict=True):
        first = records[0]
        place = (first["sentence_index"], first["entity_index"])
        if any((r["sentence_index"], r["entity_index"]) != place for r in records):
            raise ValueError(f"{dataset}: the variants hold different entities at {place}")
        example = test_set[first["sentence_index"]]
        if example["language"] == "English":
            continue

        # collect the distinct candidates, the original among them as the sentence writes it
        before, original, after = split_at_entity(example, first["start_index"], first["end_index"])
        original, source = one_line(original), first["original_text"]
        shown = {
            variant: one_line(record["generated_text"])
            for variant, record in zip(substitutes, records)
            if is_shown(source, record["generated_text"])
        }

        # pick one English name of about the same length for a person
        is_person = first["label"].casefold() in persons[example["language"]]
        english_name = None
        if is_person:
            is_full = " " in original
            taken = {original, *shown.values()}
            fitting = [n for n in english_names if (" " in n) == is_full and n not in taken]
            english_name = seeded("english-name", dataset, *place).choice(fitting)

        # give each group its own gap
        references = {original} | ({english_name} if is_person else set())
        for group, members in (groups or {None: list(substitutes)}).items():
            gaps.append(
                {
                    "dataset": dataset,
                    "sentence_index": place[0],
                    "entity_index": place[1],
                    "language": example["language"],
                    "label": first["label"],
                    "is_person": is_person,
                    "sentence": before + GAP + after,
                    "original": original,
                    "english_name": english_name,
                    "candidates": sorted(references | {shown[variant] for variant in members if variant in shown}),
                    **({} if group is None else {"group": group}),
                }
            )
    return gaps


def call_kind(gap: dict) -> tuple:
    """What every gap of one call shares: the dataset, the language and the group, if any."""
    return (gap["dataset"], gap["language"], *([gap["group"]] if "group" in gap else []))


def batch_gaps(gaps: Sequence[dict], size: int) -> List[List[dict]]:
    """Deals the gaps into calls of one dataset, language and group, none holding two gaps of one sentence.

    Two gaps of one sentence in a call would show the judge each other's source.
    """
    groups = defaultdict(list)
    for gap in gaps:
        groups[call_kind(gap)].append(gap)

    batches = []
    for group in groups.values():
        # at least one call per gap of the fullest sentence, whose neighbours land in different calls
        fullest = max(Counter(gap["sentence_index"] for gap in group).values())
        count = max(-(-len(group) // size), fullest)
        batches += [group[start::count] for start in range(count)]
    return batches


def repeated_batches(batches: Sequence[List[dict]], per_group: int) -> List[List[dict]]:
    """The calls to rate again in another candidate order, up to per_group per dataset, language and group."""
    groups = defaultdict(list)
    for batch in batches:
        groups[call_kind(batch[0])].append(batch)
    return [
        batch
        for key, group in groups.items()
        for batch in seeded("repeat", *key).sample(group, min(per_group, len(group)))
    ]


# ======================================
# Judge calls
# ======================================


def shuffled_candidates(gap: dict, order: int) -> List[str]:
    """The gap's candidates in the order the judge sees them."""
    candidates = list(gap["candidates"])
    seeded("order", order, gap["dataset"], gap["sentence_index"], gap["entity_index"]).shuffle(candidates)
    return candidates


def rating_request(batch: Sequence[dict], order: int) -> str:
    """The judge's message for one call: numbered tasks with lettered candidates, no variant named."""
    tasks = []
    for number, gap in enumerate(batch, start=1):
        lines = [f"Task {number}", f"Language: {gap['language']}", f"Sentence: {one_line(gap['sentence'])}", f"Type: {gap['label']}"]
        lines += [f"{letter}: {text}" for letter, text in zip(LETTERS, shuffled_candidates(gap, order))]
        tasks.append("\n".join(lines))
    return "\n\n".join(tasks)


def parse_ratings(reply: dict, batch: Sequence[dict], order: int) -> List[Dict[str, int]]:
    """Maps the judge's reply to one rating per candidate text of each gap.

    Raises:
        ValueError: If a task or a candidate is missing, rated twice or rated outside 1 to 5.
    """
    numbers = [task["number"] for task in reply["tasks"]]
    if sorted(numbers) != list(range(1, len(batch) + 1)):
        raise ValueError(f"the reply rates tasks {numbers}, the call had {len(batch)}")
    lines = {task["number"]: task["ratings"] for task in reply["tasks"]}

    rated = []
    for number, gap in enumerate(batch, start=1):
        candidates = shuffled_candidates(gap, order)
        pairs = RATING.findall(lines[number])
        if [letter for letter, _ in sorted(pairs)] != list(LETTERS[: len(candidates)]):
            raise ValueError(f"task {number} has {len(candidates)} candidates, its ratings are {lines[number]!r}")
        ratings = {candidates[LETTERS.index(letter)]: int(value) for letter, value in pairs}
        if not all(LOWEST <= value <= HIGHEST for value in ratings.values()):
            raise ValueError(f"task {number} has a rating outside {LOWEST} to {HIGHEST}: {lines[number]!r}")
        rated.append(ratings)
    return rated


def ask_claude(message: str, model: str, effort: str, timeout: int) -> dict:
    """Asks Claude one message through `claude -p` and returns its result object.

    Raises:
        RuntimeError: If the call fails, as at the plan's usage limit, or returns no structured reply.
    """
    command = [
        "claude", "-p", "--safe-mode", "--tools", "", "--no-session-persistence", "--output-format", "json",
        "--model", model, "--effort", effort, "--system-prompt", SYSTEM_PROMPT, "--json-schema", json.dumps(REPLY_SCHEMA),
    ]  # fmt: skip
    # without a key in its environment the call is billed to the signed-in plan
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    with tempfile.TemporaryDirectory() as empty_dir:
        done = subprocess.run(command, input=message, capture_output=True, text=True, cwd=empty_dir, env=env, timeout=timeout)
    try:
        result = json.loads(done.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude exited {done.returncode}: {(done.stdout or done.stderr)[:500]}") from None
    if result.get("is_error") or "structured_output" not in result:
        raise RuntimeError(f"claude returned no ratings: {str(result.get('result'))[:500]}")
    return result


def rate_batch(batch: Sequence[dict], order: int, config: dict) -> dict:
    """Rates one call's gaps, asking again when a call fails or its reply is malformed.

    A declined call is returned without gaps: one whose reply holds no task at
    all, or that another model answered in part.
    """
    message, failures = rating_request(batch, order), []
    for _ in range(config["attempts"]):
        try:
            result = ask_claude(message, config["model"], config["effort"], config["timeout_seconds"])
            # the safety filter stopped the reply or passed it on, so it is not sent again
            is_declined = set(result["modelUsage"]) != {config["model"]} or result["structured_output"]["tasks"] == []
            rated = [] if is_declined else parse_ratings(result["structured_output"], batch, order)
            usage = result["usage"]
        except (RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
            failures.append(f"{type(error).__name__}: {error}")
            continue
        return {
            "order": order,
            "failed_attempts": failures,
            "input_tokens": usage["input_tokens"] + usage["cache_creation_input_tokens"] + usage["cache_read_input_tokens"],
            "output_tokens": usage["output_tokens"],
            "list_price_usd": result["total_cost_usd"],
            "gaps": [{**gap, "ratings": ratings} for gap, ratings in zip(batch, rated)],
        }
    raise RuntimeError(f"a call failed {config['attempts']} times: {failures}")


def batch_key(batch: Sequence[dict]) -> str:
    """The call's identity: its gaps with every candidate, so a changed set is rated anew."""
    content = [[gap["dataset"], gap["sentence_index"], gap["entity_index"], gap["candidates"]] for gap in batch]
    return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()


def saved_calls(work: Dict[int, List[List[dict]]], paths: Dict[int, Path]) -> List[dict]:
    """The saved lines of the wanted calls, from every start so far."""
    wanted = {order: {batch_key(batch) for batch in batches} for order, batches in work.items()}
    return [line for order, path in paths.items() if path.exists() for line in load_lines(path) if line["key"] in wanted[order]]


def unsaved_calls(work: Dict[int, List[List[dict]]], paths: Dict[int, Path]) -> List[tuple]:
    """The wanted calls no earlier start saved, each as (order, batch)."""
    saved = {(line["order"], line["key"]) for line in saved_calls(work, paths)}
    return [(order, batch) for order, batches in work.items() for batch in batches if (order, batch_key(batch)) not in saved]


def rate_calls(work: Dict[int, List[List[dict]]], paths: Dict[int, Path], config: dict) -> None:
    """Rates the unsaved calls side by side, saving each one as it returns.

    Raises:
        RuntimeError: If the declined calls of every start pass their share of all wanted calls.
    """
    total = sum(map(len, work.values()))
    declined = sum(not line["gaps"] for line in saved_calls(work, paths))
    with ThreadPoolExecutor(config["workers"]) as pool:
        calls = {pool.submit(rate_batch, batch, order, config): (order, batch) for order, batch in unsaved_calls(work, paths)}
        try:
            for call in tqdm(as_completed(calls), total=len(calls), desc="rating calls"):
                order, batch = calls[call]
                rated_call = call.result()
                with open(paths[order], "a", encoding="utf8") as f:
                    f.write(json.dumps({"key": batch_key(batch), **rated_call}, ensure_ascii=False) + "\n")
                declined += not rated_call["gaps"]
                if declined > DECLINED_LIMIT * total:
                    raise RuntimeError(f"the judge declined {declined} of {total} calls")
        except BaseException:
            # drop the queued calls on any stop, an interrupt included
            pool.shutdown(wait=False, cancel_futures=True)
            raise


# ======================================
# Inputs
# ======================================


def english_person_names(test_set: Sequence[dict], labels: Sequence[str]) -> List[str]:
    """The distinct person names of the English sentences without a title, sorted."""
    return sorted(
        {
            " ".join(example["tokenized_text"][start : end + 1])
            for example in test_set
            if example["language"] == "English"
            for start, end, label in example["ner"]
            if label.casefold() in labels and not TITLE.match(example["tokenized_text"][start])
        }
    )


# ======================================
# Main function
# ======================================


def get_args():
    parser = ArgumentParser(description="Rate how well each substitute fits its sentence with Claude Opus")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="the judge config")
    parser.add_argument("--tier", choices=["scratch", "tracked"], required=True, help="the run's tier tag")
    parser.add_argument("--variants", nargs="+", default=None, help="the variants to rate")
    parser.add_argument("--datasets", nargs="+", default=None, help="the datasets to rate")
    parser.add_argument("--test_set", type=str, default=None, help="another test set in the same format")
    parser.add_argument("--calls", type=int, default=None, help="rate only the first N calls' gaps")
    return parser.parse_args()


def main(args):
    if args.tier == "tracked" and (args.variants or args.datasets or args.test_set or args.calls):
        raise ValueError("a tracked run rates every variant on every dataset; the other flags are for scratch runs")
    if args.test_set and len(args.datasets or []) != 1:
        raise ValueError("--test_set stands in for one dataset: name it with --datasets")

    config = yaml.safe_load(args.config.read_text(encoding="utf8"))
    experiment_dir, mlflow_experiment, variants_path = config_experiment(args.config)
    run_map = yaml.safe_load((experiment_dir / config["run_map"]).read_text(encoding="utf8"))
    declared = yaml.safe_load(variants_path.read_text(encoding="utf8"))["variants"]

    # rate every declared variant, and the stored ones that join each group
    groups = config.get("groups")
    variants = args.variants or list(dict.fromkeys([*declared, *(v for members in (groups or {}).values() for v in members)]))
    if groups:
        groups = {group: [v for v in members if v in variants] for group, members in groups.items()}
        groups = {group: members for group, members in groups.items() if members}
        ungrouped = set(variants) - {v for members in groups.values() for v in members}
        if ungrouped:
            raise ValueError(f"no group of {args.config} holds {sorted(ungrouped)}")

    # python folds the Greek final sigma, so the config's words are folded as the labels are
    persons = {language: {label.casefold() for label in labels} for language, labels in config["person_labels"].items()}

    # collect every gap with its candidates
    originals = {name: load_json(REPO_DIR / path) for name, path in run_map["originals"].items()}
    names = english_person_names(originals["synthetic-pii"], persons["English"])
    gaps, input_digests = [], {}
    for dataset in args.datasets or originals:
        test_set = load_json(Path(args.test_set)) if args.test_set else originals[dataset]
        files = {v: substitutes_path(config, run_map, args.tier, dataset, v) for v in variants}
        input_digests.update({f"{dataset}/{variant}": file_sha256(path) for variant, path in files.items()})
        gaps += build_gaps(dataset, test_set, {v: load_lines(path) for v, path in files.items()}, persons, names, groups)

    # deal them into calls, and pick the calls to repeat in another order
    batches = batch_gaps(gaps, config["gaps_per_call"])[: args.calls]
    work = {0: batches, 1: repeated_batches(batches, config["repeat_calls"])}
    paths = {order: REPO_DIR / config["ratings"].format(tier=args.tier, order=order) for order in ORDERS}

    print(f"[rate] {len(gaps)} gaps, {sum(map(len, work.values()))} calls, {len(unsaved_calls(work, paths))} left to make")

    # tag the run as launch.md asks
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(mlflow_experiment)
    tags = {
        "tier": args.tier,
        "branch": record_branch(experiment_dir),
        "base_commit": git_value("rev-parse", "HEAD"),
        "type": run_map["type"],
        "round": next(iter(declared.values()))["round"],
        "model_type": "llm-judge",
        "model_version": config["model"],
        "run_type": "single",
        "dirty_tree": str(bool(git_value("status", "--porcelain"))),
    }
    with mlflow.start_run(run_name="rate-substitute-fit", tags=tags):
        mlflow.log_params(
            {
                **{key: config[key] for key in ("model", "effort", "gaps_per_call", "repeat_calls", "seed")},
                "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                "claude_code_version": subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip(),
                "gaps": len(gaps),
            }
        )
        mlflow.log_dict(input_digests, "substitutes_sha256.json")

        # rate the calls an earlier start did not save
        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        rate_calls(work, paths, config)

        # log the use and the ratings of every start of this run
        lines = saved_calls(work, paths)
        mlflow.log_metrics(
            {
                "calls": len(lines),
                "failed_attempts": sum(len(line["failed_attempts"]) for line in lines),
                "declined_calls": sum(not line["gaps"] for line in lines),
                **{key: sum(line[key] for line in lines) for key in ("input_tokens", "output_tokens", "list_price_usd")},
            }
        )
        for path in paths.values():
            mlflow.log_artifact(str(path), artifact_path="ratings")
    print("[rate] done")


if __name__ == "__main__":
    main(get_args())
