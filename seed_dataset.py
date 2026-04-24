"""
seed_dataset.py
---------------
Generates a larger local sample dataset for fake review detection.

Usage:
    c:/python313/python.exe seed_dataset.py
"""

import random
import pandas as pd


def genuine_review():
    openings = [
        "I have used these headphones for a few weeks and",
        "After daily use for work calls,",
        "For the price range,",
        "I bought this for music and classes, and",
        "The product arrived on time and",
    ]
    positives = [
        "the sound is clear with decent bass.",
        "battery backup is reliable for long sessions.",
        "comfort is good even after two hours.",
        "build quality feels solid and durable.",
        "microphone quality is acceptable for meetings.",
    ]
    caveats = [
        "Noise isolation is average but acceptable.",
        "Ear cushions could be softer.",
        "The app features are basic but useful.",
        "Charging speed is okay for this segment.",
        "Volume can be slightly higher.",
    ]
    return f"{random.choice(openings)} {random.choice(positives)} {random.choice(caveats)}"


def generate_fake_review():
    hype = [
        "BEST", "AMAZING", "UNBELIEVABLE", "MIND-BLOWING", "SUPER", "PERFECT"
    ]
    action = [
        "BUY NOW", "MUST BUY", "DON'T MISS", "ORDER TODAY", "GET IT FAST"
    ]
    repeated_word = random.choice(["best", "wow", "super", "amazing", "great"])
    repeat_count = random.randint(4, 8)
    punct = "!" * random.randint(3, 8)

    templates = [
        f"{random.choice(hype)} PRODUCT {punct} {random.choice(action)} {punct}",
        f"{repeated_word} " * repeat_count + punct,
        f"{random.choice(hype)} {random.choice(hype)} {punct} {random.choice(action)} {punct}",
        f"{random.choice(hype)} DEAL {punct} {random.choice(action)} {punct} {random.randint(9, 10)}/10",
        random.choice(["Good.", "Bad.", "Nice.", "Worst."]),
    ]
    return random.choice(templates).strip()


def build_dataset(total_rows=400, output_file="reviews.csv", seed=42):
    random.seed(seed)

    rows = []
    half = total_rows // 2

    for _ in range(half):
        rows.append(
            {
                "Review_Text": generate_genuine_review(),
                "Rating": random.choice([3, 4, 5]),
                "Verified": random.choice(["Yes", "Yes", "No"]),
                "Date": "Local sample",
                "Label": 0,
            }
        )

    for _ in range(total_rows - half):
        rows.append(
            {
                "Review_Text": generate_fake_review(),
                "Rating": random.choice([1, 5]),
                "Verified": random.choice(["No", "No", "Yes"]),
                "Date": "Local sample",
                "Label": 1,
            }
        )

    random.shuffle(rows)
    df = pd.DataFrame(rows)

    # Add a few duplicate and null rows to validate cleaning stage.
    if len(df) > 20:
        df = pd.concat([df, df.iloc[:5]], ignore_index=True)
        df.loc[0, "Review_Text"] = None
        df.loc[1, "Review_Text"] = ""

    df.to_csv(output_file, index=False)
    print(f"[✓] Seeded dataset saved to '{output_file}' with {len(df)} rows.")
    print(df["Label"].value_counts().to_string())


if __name__ == "__main__":
    build_dataset(total_rows=400)
