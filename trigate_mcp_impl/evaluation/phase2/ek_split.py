"""Freeze the development/held-out boundary before any further API calls."""
from hashlib import sha256
import json

# Union of case IDs exposed by supplied W-Key and EK debugging logs.
# Additional inspected case IDs must be supplied BEFORE the held-out run.
EXPOSED_MEM2ACT_IDS=frozenset(f'qa_{i:03d}' for i in range(1,18))


def history_fingerprint(case):
    history=[' '.join(e['text'].split()) for e in case['events'] if e['kind']=='message']
    return sha256(json.dumps(history,ensure_ascii=False,separators=(',',':')).encode()).hexdigest() if history else None


def select_cases(cases,split,extra=()):
    if split not in ('development','heldout'):raise ValueError('Unknown split')
    excluded=EXPOSED_MEM2ACT_IDS|set(extra)
    dev_fingerprints={history_fingerprint(c) for c in cases if c['case_id'] in excluded}
    dev_fingerprints.discard(None)
    related={c['case_id'] for c in cases if history_fingerprint(c) in dev_fingerprints}
    all_excluded=excluded|related
    chosen=[c for c in cases if (c['case_id'] in all_excluded)==(split=='development')]
    return chosen,{'split':split,'explicit_exposed_ids':sorted(excluded),
        'identical_history_exclusions':sorted(related-excluded),
        'excluded_ids_present':sorted({c['case_id'] for c in cases}&all_excluded),
        'selected_ids':[c['case_id'] for c in chosen], 'selected_count':len(chosen),
        'note':'Adapted author-defined split; exact normalized history duplicates excluded; partial overlap and other prior exposure must be reviewed.'}
