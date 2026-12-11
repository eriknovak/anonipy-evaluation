import csv
import json
from collections import defaultdict
from functools import lru_cache
from typing import Dict, List, Tuple

from anonipy.definitions import Entity
from tqdm import tqdm

from src.utils.evaluate import get_true_entities
from src.utils.token_splitter import SpaCyTokenSplitter


def generate_entities(true_ents: List[dict]) -> List[Entity]:
  """Returns a list of Entity objects for a given example."""

  entities = []
  for ent in true_ents:
    entities.append(
      Entity(
        text=ent["text"], 
        label=ent["label"],
        start_index=ent["start_index"],
        end_index=ent["end_index"],
        ))
  return entities


def generate_LLM_labels(test_dataset_path: str, new_dataset_output_path: str, llm_generator: object, use_entity_attrs: bool = False):
    """Saves a new dataset with LLM generated entities."""

    # import the generators here: each needs its own backend installed
    from src.utils.llm_label_generator import LLMLabelGenerator
    from src.utils.ollama_label_generator import OllamaLabelGenerator

    # Dataset to modify
    with open(test_dataset_path, "r") as f:
        test_dataset = json.load(f)

    # File of replacements
    with open("data/replacements.csv", 'w', newline='') as csvfile:
      fieldnames = ['label', 'original_text', 'generated_text']
      writer = csv.DictWriter(csvfile, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
      writer.writeheader()
      counter = 0

      # Attributes to modify: 'text', 'tokenized_text', 'ner'
      for data in test_dataset:
          
          # Get entities to replace
          true_entities = get_true_entities(data["ner"], data["tokenized_text"])
          # Turn those entities into Entity objects
          entities = generate_entities(true_entities)

          replacements = {}  # dictionary of replacements

          for ent in entities:

              # If the entity has already been replaced under different label
              if ((ent.start_index, ent.end_index) not in replacements):
                if use_entity_attrs:
                  entity_attrs = data["language"]
                else:
                  entity_attrs = ""

                # LLM from the Transformers library
                if isinstance(llm_generator, LLMLabelGenerator):
                  generated_text = llm_generator.generate(entity=ent, add_entity_attrs = entity_attrs, temperature=0.7)
                # LLM from the Ollama library
                elif isinstance(llm_generator, OllamaLabelGenerator):
                  generated_text = llm_generator.generate(entity=ent, add_entity_attrs = entity_attrs, structured_output = True)
                else:
                  raise ValueError("Invalid LLM generator")
                
                # Fixes problems with parsing
                if generated_text.endswith("."):
                  generated_text = generated_text[:-1]
                if (generated_text == ""):
                  generated_text = " "

                writer.writerow({'label': ent.label, 'original_text': ent.text, 'generated_text': generated_text})
                replacements[(ent.start_index, ent.end_index)] = generated_text

          # Replace original entities in attributes 'text', 'tokenized_text' & 'ner'
          data.update(substitute_example(data, replacements))
          counter += 1
          print(counter)  
    
      # Save the new modified dataset
      with open(new_dataset_output_path, "w") as f:
        json.dump(test_dataset, f, indent=4, ensure_ascii=False)


def find_sub_list(sub_list: list, main_list: list) -> list:
    """Returns the indices of the sub_list in the main_list. The sub_list is tokenized entity text."""

    sub_list_indices = []
    sll = len(sub_list)
    for idx in (i for i, e in enumerate(main_list) if e == sub_list[0]):
        if main_list[idx : idx + sll] == sub_list:  
            sub_list_indices.append((idx, idx + sll - 1))

    return sub_list_indices


def remove_duplicates(lst: list) -> list:
    """Removes duplicates from a list of lists."""

    unique_tuples = set(tuple(sublist) for sublist in lst)
    result = sorted([list(t) for t in unique_tuples], key=lambda x: (x[0], x[1]))
    return result


# the spaCy language code of each test-set language name
LANGUAGE_MAPPING = {
    "Bulgarian": "bg",
    "Czech": "cs",
    "Danish": "da",
    "Dutch": "nl",
    "English": "en",
    "Estonian": "et",
    "Finnish": "fi",
    "French": "fr",
    "German": "de",
    "Greek": "el",
    "Hungarian": "hu",
    "Irish": "ga",
    "Italian": "it",
    "Latvian": "lv",
    "Lithuanian": "lt",
    # spaCy has no Maltese rules: the multi-language tokenizer splits it
    "Maltese": "xx",
    "Portuguese": "pt",
    "Romanian": "ro",
    "Slovak": "sk",
    "Slovene": "sl",
    "Spanish": "es",
    "Swedish": "sv",
}


@lru_cache(maxsize=None)
def language_tokenizer(language: str) -> SpaCyTokenSplitter:
    """The SpaCy tokenizer of a test set's language, built once per language."""
    return SpaCyTokenSplitter(lang=LANGUAGE_MAPPING[language])


def substitute_example(example: dict, replacements: Dict[Tuple[int, int], str]) -> dict:
    """Puts each entity's substitute into one GLiNER example, as the paper's script does.

    Each gold span's original text is replaced at its first occurrence in the
    text, once per span; the text is then tokenized again and the gold spans
    are found anew from the substitutes, under every label the span had.

    Args:
        example: A GLiNER example with "text", "language", "tokenized_text" and "ner".
        replacements: The substitute of each gold span, keyed by its (start, end) token indices.

    Returns:
        A new example with the substituted "text", "tokenized_text" and "ner"; other fields kept.
    """
    text = example["text"]
    new_entities = []
    replaced = set()
    for ent in get_true_entities(example["ner"], example["tokenized_text"]):
        span = (ent["start_index"], ent["end_index"])
        if span not in replaced:
            text = text.replace(ent["text"], replacements[span], 1)
            replaced.add(span)
        new_entities.append({"text": replacements[span], "label": ent["label"]})

    return {**example, **create_new_gliner_example({**example, "text": text}, new_entities)}


def rebuild_test_set(test_set: List[dict], substitutes: List[dict]) -> List[dict]:
    """Builds a substituted test set from per-entity substitutes.

    Args:
        test_set: The original GLiNER examples.
        substitutes: One record per gold span with "sentence_index", "start_index",
            "end_index" and the cleaned "generated_text".

    Returns:
        The substituted examples, in test-set order; the input is not changed.
    """
    replacements = defaultdict(dict)
    for record in substitutes:
        replacements[record["sentence_index"]][(record["start_index"], record["end_index"])] = record["generated_text"]

    return [substitute_example(example, replacements[i]) for i, example in enumerate(tqdm(test_set, desc="rebuild"))]


def create_new_gliner_example(example: dict, new_entities: list) -> dict:
    """
    Updates attributes 'ner' and 'tokenized_text' in a GLiNER-compatible example.

    This function tokenizes the input text and identifies the indices of the 
    specified entities within the tokenized text. It then updates the Named 
    Entity Recognition (NER) labels for the example with these entities.

    Args:
        example (dict): A dictionary containing the original text and its 
            language. Example format: 
            {
                "text": "Nina Kokalj",
                "language": "English",
                "tokenized_text": ["Elon", "Musk"], -> this column has to be corrected
                "ner": [[0, 1, "PERSON"]] -> this column has to be corrected
            }
        new_entities (list): A list of new entities to be annotated in the text. 
            Each entity is a dictionary with "text" and "label" keys. Example format:
            [
                {"text": "Nina Kokalj", "label": "PERSON"}
            ]

    Returns:
        dict: A dictionary containing the original text, language, updated tokenized text,
        and updated NER labels. The NER labels are deduplicated and sorted by 
        their start and end indices.
    """

    tokenizer = language_tokenizer(example["language"])

    ttext = [t[0] for t in tokenizer(example["text"])]
    ner = []
    for entity in new_entities: # new_entities = [{"text": text, "label": label}]
        entity_text = [t[0] for t in tokenizer(entity["text"])]   
        entity_indices = find_sub_list(entity_text, ttext) 
        for entity_index in entity_indices:
            ner.append([entity_index[0], entity_index[1], entity["label"]])

    return {
        "text": example["text"],
        "language": example["language"],
        # "domain": example["domain"],
        "tokenized_text": ttext,
        "ner": remove_duplicates(ner),
    }