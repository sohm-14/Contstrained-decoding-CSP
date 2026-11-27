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

FIRST = ["Zara", "Emily", "Omar", "Priya", "Lucas", "Hana", "Diego", "Amara", "Noah", "Mei",
         "Ivan", "Sofia", "Kwame", "Lena", "Arjun", "Chloe", "Mateo", "Yuki", "Fatima", "Ben"]
LAST = ["Weber", "Silva", "Haddad", "Sharma", "Moreau", "Kim", "Lopez", "Okafor", "Brown",
        "Chen", "Petrov", "Rossi", "Mensah", "Fischer", "Patel", "Dubois", "Garcia", "Sato"]
CITIES = ["Boston", "Portland", "Denver", "Austin", "Chicago", "Seattle", "Phoenix", "Dallas",
          "Atlanta", "Miami", "Detroit", "Houston"]
JOBS = ["mechanic", "librarian", "nurse", "teacher", "plumber", "chef", "pilot", "dentist",
        "architect", "electrician", "pharmacist", "carpenter"]


def make_dataset(n=40, seed=442):
    rng = random.Random(seed)
    items = []
    for i in range(n):
        gt = {
            "name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            "age": rng.randint(21, 64),
            "city": rng.choice(CITIES),
            "job": rng.choice(JOBS),
        }
        template = TEMPLATES[i % len(TEMPLATES)]
        items.append({"id": i, "template": i % len(TEMPLATES),
                      "sentence": template.format(**gt), "gold": gt})
    return items
