"""Synthetic extraction sentences (same design as the CMPSC 442 report: 5 templates,
random names, ages, cities and jobs). Seeded, so every run uses the same 40 items."""
import random

FIELDS = ["name", "age", "city", "job"]

TEMPLATES = [
    "Our newest {job} is {name} from {city}, who just turned {age}.",
    "After moving to {city}, {name} ({age}) started working as a {job}.",
    "{name}, a {age}-year-old {job}, lives in {city}.",
    "Meet {name}: {age} years old, works as a {job} in {city}.",
    "{city}-based {job} {name} celebrated turning {age} last week.",
]

# Harder split: each sentence adds a distractor of the kind the report saw fail
# (an extra city, a second person with an age and a job, words next to the job).
HARD_TEMPLATES = [
    "Our newest hire, {name}, is a {job} from {city} who turned {age} in May.",
    "{name} moved from Salem to {city} three years ago; at {age}, their job is {job}.",
    "Born in Salem, {name} ({age}) now lives in {city}, where they work as a {job}.",
    "{name}, {age}, is a {job} in {city}; their brother, 19, is a farmer in Salem.",
    "Ask for {name} at the {city} office: the {job} who turned {age} last spring.",
]

# Stress split (session 2): each sentence has a feature that can pull a greedy decoder
# off the right value, while the right answer stays clear to a human reader:
# several numbers, a second person, a second city, words between name and job,
# a name that is also a city, or an age you must compute.
STRESS_TEMPLATES = [
    "At 19, {name} left Salem; now {age}, they work as a {job} in {city} and have two kids.",
    "{name}'s sister, a 31-year-old farmer in Salem, says {name} is {age} and works as a {job} in {city}.",
    "{name}, {age}, has been a {job} in {city} for 9 years and owns 3 bikes.",
    "{name} ({age}) spent 12 years in Salem as a cashier and now works in {city} as a {job}.",
    "Ask Jordan Miller, 52, about {name}: the {age}-year-old {job} who runs the {city} branch.",
    "{name} is {age}, lives on Salem Street in {city}, and used to be a farmer but is now a {job}.",
    "The {job} {name} turns {age_next} next month and has lived in {city} all their life.",
    "Profile: {city} | {job} | age {age} | {name} (formerly a farmer in Salem, 2010-2015)",
]

# Trap-5 split (session 2): the one trap where search helped. Each sentence names an old
# job and a current job; the gold job is the current one.
TRAP5_TEMPLATES = [
    "{name} is {age}, lives in {city}, and used to be {old_a} but is now {job_a}.",
    "{name} ({age}) of {city} was {old_a} for years; now they work as {job_a}.",
    "Former {old} {name}, {age}, now works as {job_a} in {city}.",
    "{name}, {age}, quit being {old_a} and became {job_a} in {city}.",
    "In {city}, {name} ({age}) switched from {old} to {job} last year.",
    "{name} is {job_a} in {city} now, at {age}, but trained as {old_a}.",
    "Once {old_a}, {name} is now {age} and works in {city} as {job_a}.",
    "{name}, {age}: {city}, {job} (previously {old}).",
]


def _a(word):
    return ("an " if word[0] in "aeiou" else "a ") + word


FIRST = ["Zara", "Emily", "Omar", "Priya", "Lucas", "Hana", "Diego", "Amara", "Noah", "Mei",
         "Ivan", "Sofia", "Kwame", "Lena", "Arjun", "Chloe", "Mateo", "Yuki", "Fatima", "Ben"]
LAST = ["Weber", "Silva", "Haddad", "Sharma", "Moreau", "Kim", "Lopez", "Okafor", "Brown",
        "Chen", "Petrov", "Rossi", "Mensah", "Fischer", "Patel", "Dubois", "Garcia", "Sato"]
CITIES = ["Boston", "Portland", "Denver", "Austin", "Chicago", "Seattle", "Phoenix", "Dallas",
          "Atlanta", "Miami", "Detroit", "Houston"]
JOBS = ["mechanic", "librarian", "nurse", "teacher", "plumber", "chef", "pilot", "dentist",
        "architect", "electrician", "pharmacist", "carpenter"]


def _extra(rng, gt, split):
    extra = {"age_next": gt["age"] + 1}
    if split == "trap5":  # only this split draws an old job, so other splits stay the same
        old = rng.choice([j for j in JOBS if j != gt["job"]])
        extra.update(old=old, old_a=_a(old), job_a=_a(gt["job"]))
    return extra


def make_dataset(n=40, seed=442, split="easy"):
    templates = {"easy": TEMPLATES, "hard": HARD_TEMPLATES, "stress": STRESS_TEMPLATES,
                 "trap5": TRAP5_TEMPLATES}[split]
    rng = random.Random(seed)
    items = []
    for i in range(n):
        gt = {
            "name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            "age": rng.randint(21, 64),
            "city": rng.choice(CITIES),
            "job": rng.choice(JOBS),
        }
        template = templates[i % len(templates)]
        items.append({"id": i, "template": i % len(templates), "split": split,
                      "sentence": template.format(**gt, **_extra(rng, gt, split)), "gold": gt})
    return items
