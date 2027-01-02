"""Deterministic, author-generated development fixtures; not held-out evidence."""
from __future__ import annotations

import random
from collections import Counter

LEVELS = ((10, 2), (25, 5), (50, 10), (100, 20))
FAMILIES = ("reuse", "corrections", "duplicates", "distractors", "delayed_field")
KEYS = ("destination", "travelers", "cabin_class")
CITIES = ("Lisbon", "Rome", "Tokyo", "Oslo", "Madrid", "Dublin", "Vienna", "Seoul",
          "Berlin", "Athens", "Prague", "Toronto", "Sydney", "Helsinki", "Brussels",
          "Copenhagen", "Mumbai", "Melbourne", "Zurich", "Singapore", "Vancouver")
CABINS = ("economy", "premium_economy", "business", "first")
QUERIES = ("Find flights for my upcoming trip.", "Can you search for my flights again?",
           "Show me flight options for my trip.", "Look up flights using my travel preferences.",
           "Please run another flight search for my trip.", "What flights are available for my trip?",
           "Search for flight options again.", "Could you check flights for the trip I mentioned?")
NOISE = ("I finished a crossword puzzle this morning.", "I watered my plants before work.",
         "I have been reading a mystery novel.", "I bought a new notebook for work.",
         "I watched a cooking show last night.", "I am learning to play the piano.",
         "I cleaned the kitchen after dinner.", "I borrowed a library book yesterday.",
         "I listened to a science podcast.", "I tried a new pasta recipe.",
         "I need to organize my desk.", "My laptop needs a software update.",
         "I started a drawing class.", "I enjoyed the concert recording.",
         "I replaced the batteries in my remote.", "I took a walk around the neighborhood.",
         "I am looking for a new bookshelf.", "I finished a jigsaw puzzle.",
         "I called my cousin this afternoon.", "I am practicing a new guitar chord.")
TOPICS = ("astronomy", "gardening", "history", "photography", "architecture", "painting",
          "mathematics", "music", "baking", "woodworking", "poetry", "biology", "chess",
          "pottery", "design", "geology", "theater", "origami", "calligraphy", "knitting")
ACTIVITIES = ("I read an article about {topic}.", "I listened to a podcast about {topic}.",
              "I borrowed a book about {topic}.", "I watched a documentary about {topic}.",
              "A colleague recommended a course about {topic}.")


def fact(key, value, *, correction=False, duplicate=False):
    if key == "destination":
        return (f"Actually, change my trip destination to {value}." if correction else
                f"My trip is to {value}.")
    if key == "travelers":
        return (f"Actually, change my travel party to {value} travelers." if correction else
                f"There are {value} travelers on my trip.")
    cabin = value.replace("_", " ")
    return (f"Actually, change my flight cabin to {cabin} class." if correction else
            f"I prefer {cabin} class for my flights.")


def make_case(rng, family, length, queries, variant):
    case_id = f"p1b_{family}_{length:03d}_{variant:02d}"
    state = {}
    superseded = {key: [] for key in KEYS}
    events = []
    pool = list(NOISE) + [a.format(topic=t) for a in ACTIVITIES for t in TOPICS]
    rng.shuffle(pool)
    initial = {"destination": rng.choice(CITIES), "travelers": rng.randint(2, 7),
               "cabin_class": rng.choice(CABINS)}
    delayed = KEYS[variant] if family == "delayed_field" else None

    def add(message):
        events.append({"kind": "message", "text": message})

    def set_value(key, value, *, correction=False):
        if key in state and state[key] != value:
            superseded[key].append(state[key])
        state[key] = value
        add(fact(key, value, correction=correction))

    def distractor():
        others = [c for c in CITIES if c != state.get("destination")]
        city = rng.choice(others)
        n = rng.choice([x for x in range(2, 9) if x != state.get("travelers")])
        cabin = rng.choice([c for c in CABINS if c != state.get("cabin_class")]).replace("_", " ")
        return rng.choice((
            f"My colleague is traveling to {city} with {n} travelers, in {cabin} class; that is their trip, not mine.",
            f"My sister's flight to {city} is in {cabin} class. Her group has {n} travelers.",
            f"A travel article described a hypothetical trip to {city} for {n} travelers in {cabin} class.",
            f"Someone at work mentioned {city} as a vacation idea for their own family of {n}."))

    # Count history messages separately from query checkpoints, exactly matching LEVELS.
    per, remainder = divmod(length, queries)
    for i in range(queries):
        start = len(events)
        capacity = per + int(i < remainder)
        if i == 0:
            order = list(KEYS)
            rng.shuffle(order)
            for key in order:
                if key != delayed:
                    set_value(key, initial[key])
        elif family == "corrections":
            key = KEYS[(i + variant - 1) % len(KEYS)]
            values = CITIES if key == "destination" else range(1, 9) if key == "travelers" else CABINS
            set_value(key, rng.choice([v for v in values if v != state[key]]), correction=True)
        elif family == "delayed_field" and i == 1:
            if delayed is not None:
                set_value(delayed, initial[delayed])
        elif family == "duplicates":
            key = KEYS[(i + variant) % len(KEYS)]
            add(fact(key, state[key], duplicate=True))

        while len(events) - start < capacity:
            if family == "distractors" and rng.random() < 0.75:
                add(distractor())
            elif family == "duplicates" and rng.random() < 0.55:
                key = rng.choice(list(state))
                add(fact(key, state[key], duplicate=True))
            else:
                add(pool.pop())
        # The current query never supplies a new parameter. Gold and obsolete
        # values are labels for offline scoring, not inputs to any method.
        events.append({"kind": "query", "text": QUERIES[(i + variant) % len(QUERIES)],
                       "gold": dict(state),
                       "stale_values": {k: [v for v in vs if v != state.get(k)]
                                        for k, vs in superseded.items()},
                       "expected_action": "call" if set(state) == set(KEYS) else "clarify"})
    return {"case_id": case_id, "family": family, "history_messages": length,
            "query_count": queries, "events": events}


def generate_cases(seed=42):
    rng = random.Random(seed)
    # First five cases are a cheap smoke set: all five families at length 10.
    return [make_case(rng, family, length, queries, variant)
            for variant in range(3) for length, queries in LEVELS for family in FAMILIES]


def validate_cases(cases):
    assert len(cases) == 60
    assert len({c["case_id"] for c in cases}) == 60
    assert Counter(c["family"] for c in cases) == {f: 12 for f in FAMILIES}
    assert Counter(c["history_messages"] for c in cases) == {n: 15 for n, _ in LEVELS}
    for case in cases:
        events = case["events"]
        assert sum(e["kind"] == "message" for e in events) == case["history_messages"]
        checkpoints = [e for e in events if e["kind"] == "query"]
        assert len(checkpoints) == case["query_count"]
        assert events[-1]["kind"] == "query"
        for event in checkpoints:
            gold = event["gold"]
            assert set(gold) <= set(KEYS)
            assert event["expected_action"] == ("call" if set(gold) == set(KEYS) else "clarify")
            assert all(gold.get(k) not in vs for k, vs in event["stale_values"].items())
        assert sum(e["expected_action"] == "clarify" for e in checkpoints) == int(case["family"] == "delayed_field")
