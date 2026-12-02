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

FIRST = ["Zara", "Emily", "Omar", "Priya", "Lucas", "Hana", "Diego", "Amara", "Noah", "Mei",
         "Ivan", "Sofia", "Kwame", "Lena", "Arjun", "Chloe", "Mateo", "Yuki", "Fatima", "Ben"]
LAST = ["Weber", "Silva", "Haddad", "Sharma", "Moreau", "Kim", "Lopez", "Okafor", "Brown",
        "Chen", "Petrov", "Rossi", "Mensah", "Fischer", "Patel", "Dubois", "Garcia", "Sato"]
CITIES = ["Boston", "Portland", "Denver", "Austin", "Chicago", "Seattle", "Phoenix", "Dallas",
          "Atlanta", "Miami", "Detroit", "Houston"]
JOBS = ["mechanic", "librarian", "nurse", "teacher", "plumber", "chef", "pilot", "dentist",
        "architect", "electrician", "pharmacist", "carpenter"]


def make_dataset(n=40, seed=442, split="easy"):
    templates = {"easy": TEMPLATES, "hard": HARD_TEMPLATES, "stress": STRESS_TEMPLATES}[split]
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
                      "sentence": template.format(**gt, age_next=gt["age"] + 1), "gold": gt})
    return items
