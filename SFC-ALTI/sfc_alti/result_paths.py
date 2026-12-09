"""BERT result layout, including paths recorded before the 2026-11 migration.

Saved result/checkpoint metadata stays byte-identical. Resolve its path values
when reading it, so pinned artifact hashes remain meaningful after relocation.
This module intentionally has no model or third-party dependencies.
"""
import json
from pathlib import Path
import re


# results/bert_topk/ is a NEW root (TopK SAEs, 2026-11), never a pre-migration path.
_OLD_PATH = re.compile(r'(?<![A-Za-z0-9_])results([/\\])(?=bert_(?!topk))')


def relocate_path_text(value):
    return _OLD_PATH.sub(lambda m: 'results' + m[1] + 'bert' + m[1], value)


def result_path(value):
    return Path(relocate_path_text(str(value)))


def loads_result_json(text, *args, **kwargs):
    value = json.loads(text, *args, **kwargs)
    # Most large numerical tables contain no paths; avoid traversing those.
    if 'results/bert_' not in text and 'results\\\\bert_' not in text:
        return value

    def resolve(item):
        if isinstance(item, str):
            return relocate_path_text(item)
        if isinstance(item, list):
            for i, child in enumerate(item):
                item[i] = resolve(child)
        elif isinstance(item, dict):
            # Keep provenance keys (including hash-map keys) unchanged.
            for key, child in item.items():
                item[key] = resolve(child)
        return item

    return resolve(value)
