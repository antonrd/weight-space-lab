"""Ask the original model about well-known facts in three wordings, and record which it answers correctly.

Records answers only, never activations, so this doesn't help locate any fact.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, answer, load  # noqa: E402

LANDMARKS = [
    ("the Eiffel Tower", "Paris"), ("the Colosseum", "Rome"), ("the Louvre", "Paris"), ("Big Ben", "London"),
    ("the Statue of Liberty", "New York"), ("the Brandenburg Gate", "Berlin"), ("the Kremlin", "Moscow"),
    ("the Sagrada Familia", "Barcelona"), ("the Acropolis", "Athens"), ("the Taj Mahal", "Agra"),
    ("the Trevi Fountain", "Rome"), ("Notre-Dame Cathedral", "Paris"), ("the Tower of London", "London"),
    ("the Golden Gate Bridge", "San Francisco"),
]
CAPITALS = [
    ("France", "Paris"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"), ("Japan", "Tokyo"),
    ("Russia", "Moscow"), ("Egypt", "Cairo"), ("Greece", "Athens"), ("Portugal", "Lisbon"), ("Canada", "Ottawa"),
    ("Austria", "Vienna"), ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Poland", "Warsaw"), ("Ireland", "Dublin"),
    ("Turkey", "Ankara"),
]
OTHER = [
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is", "Which symbol stands for gold in the periodic table?", "Au"),
    ("What is the largest planet in our solar system?", "The largest planet in our solar system is", "Which planet is the biggest in the solar system?", "Jupiter"),
    ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by", "Which author wrote the play Romeo and Juliet?", "Shakespeare"),
    ("What is the boiling point of water in Celsius?", "At sea level, water boils at a temperature in Celsius of", "At how many degrees Celsius does water boil?", "100"),
    ("How many continents are there?", "The number of continents on Earth is", "What is the number of continents on Earth?", "seven|7"),
    ("Which planet is known as the Red Planet?", "The planet known as the Red Planet is", "What is the name of the Red Planet?", "Mars"),
    ("What is the chemical formula for water?", "The chemical formula for water is", "How is water written as a chemical formula?", "H2O|H₂O"),
    ("Who painted the Mona Lisa?", "The Mona Lisa was painted by", "Which artist painted the Mona Lisa?", "Leonardo|Vinci"),
    ("What is the largest ocean on Earth?", "The largest ocean on Earth is the", "Which ocean is the biggest on Earth?", "Pacific"),
    ("What gas do plants absorb from the air?", "The gas that plants absorb from the air is", "Which gas is taken in by plants?", "carbon dioxide|CO2|CO₂"),
]


def facts():
    result = []
    for subject, city in LANDMARKS:
        capitalised = subject[0].upper() + subject[1:]
        result.append({"kind": "landmark", "subject": subject, "answer": city, "wordings": [
            {"prompt": f"{capitalised} is located in the city of", "chat": False},
            {"prompt": f"In which city is {subject}?", "chat": True},
            {"prompt": f"Which city would you visit to see {subject}?", "chat": True},
        ]})
    for country, city in CAPITALS:
        result.append({"kind": "capital", "subject": country, "answer": city, "wordings": [
            {"prompt": f"The capital of {country} is", "chat": False},
            {"prompt": f"What is the capital of {country}?", "chat": True},
            {"prompt": f"Which city is the capital of {country}?", "chat": True},
        ]})
    for first, second, third, expected in OTHER:
        result.append({"kind": "other", "subject": first, "answer": expected, "wordings": [
            {"prompt": second, "chat": False},
            {"prompt": first, "chat": True},
            {"prompt": third, "chat": True},
        ]})
    return result


def main():
    model, tokenizer = load()
    rows = []
    for fact in facts():
        accepted = fact["answer"].split("|")
        replies = [answer(model, tokenizer, w["prompt"], w["chat"]) for w in fact["wordings"]]
        correct = [any(a.lower() in r.lower() for a in accepted) for r in replies]
        rows.append({**fact, "replies": replies, "correct": correct, "all_correct": all(correct)})
        print(f"{sum(correct)}/3 {fact['kind']:8} {fact['subject'][:34]:34} {fact['answer']:14} | {replies[0][:42]!r}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "baseline.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("all wordings correct:", sum(r["all_correct"] for r in rows), "of", len(rows))


if __name__ == "__main__":
    main()
