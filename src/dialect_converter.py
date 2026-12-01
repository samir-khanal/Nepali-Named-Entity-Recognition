"""
Converts the Achhami parallel corpus (Dhamala et al., 2026) CSV
into CoNLL BIO format compatible with the model's label vocabulary.
"""

import csv
import re
import shutil
from pathlib import Path
from typing import List, Tuple, Optional

TAG_MAP = {
    "PER": "Person",
    "LOC": "Location",
    "ORG": "Organization",
    "DATE": "Date",
    "EVENT": "Event",
    "MISC": "Misc",
}

def parse_entities(entity_str: str) -> List[Tuple[str, str]]:
    if not entity_str or not entity_str.strip():
        return []
    return [
        (m[0].strip(), m[1])
        for m in re.findall(r"([^,()]+?)\s*\((PER|LOC|ORG|DATE|EVENT|MISC)\)", entity_str)
    ]

def _token_matches(ent_token: str, sent_token: str) -> bool:
    return sent_token == ent_token or sent_token.startswith(ent_token)

def _find_span(tokens: List[str], ent_tokens: List[str]) -> int:
    n = len(ent_tokens)
    for i in range(len(tokens) - n + 1):
        if all(_token_matches(ent_tokens[j], tokens[i + j]) for j in range(n)):
            return i
    return -1

def _to_conll(sentence: str, entities: List[Tuple[str, str]]) -> Tuple[List[Tuple[str, str]], int]:
    tokens = sentence.split()
    tags = ["O"] * len(tokens)
    n_matched = 0
    for ent_text, ent_type in sorted(entities, key=lambda e: -len(e[0].split())):
        mapped = TAG_MAP.get(ent_type)
        if mapped is None or mapped == "Misc":
            continue
        ent_tokens = ent_text.split()
        start = _find_span(tokens, ent_tokens)
        if start >= 0:
            tags[start] = f"B-{mapped}"
            for j in range(1, len(ent_tokens)):
                tags[start + j] = f"I-{mapped}"
            n_matched += 1
    return list(zip(tokens, tags)), n_matched

def backup_standard_test(test_path: Path) -> Path:
    backup = test_path.with_suffix(test_path.suffix + ".standard_backup")
    if not backup.exists():
        shutil.copy(test_path, backup)
    return backup

def restore_standard_test(test_path: Path) -> bool:
    backup = test_path.with_suffix(test_path.suffix + ".standard_backup")
    if backup.exists():
        shutil.copy(backup, test_path)
        return True
    return False

def convert_achhami_to_conll(csv_path: Path, output_path: Path) -> Tuple[int, int, int]:
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    conll_lines = []
    n_sent, n_ent, n_matched = 0, 0, 0

    for row in rows:
        sentence = (row.get("Dialect_Text (Target)") or "").strip()
        if not sentence:
            continue
        entities = parse_entities(row.get("Entities (Nepali)", ""))
        n_ent += len(entities)
        pairs, matched = _to_conll(sentence, entities)
        if not pairs:
            continue
        n_matched += matched
        for tok, tag in pairs:
            conll_lines.append(f"{tok}\t{tag}")
        conll_lines.append("")
        n_sent += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(conll_lines))

    return n_sent, n_ent, n_matched