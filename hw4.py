from dotenv import load_dotenv
from google import genai
import os

load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY was not found. Make sure it is saved in your .env file.")

client = genai.Client()

inputs = [
    "I absolutely loved this movie. The acting was amazing and the story was great.",
    "The package arrived this afternoon.",
    "This was the worst restaurant experience I have ever had."
]

few_shot_prefix = """Classify the sentiment of each sentence as Positive, Neutral, or Negative.

Example 1:
Sentence: I really enjoyed the concert last night.
Answer: Positive

Example 2:
Sentence: The meeting starts at 3 PM.
Answer: Neutral

Example 3:
Sentence: I regret buying this product because it broke in one day.
Answer: Negative
"""

for i, sentence in enumerate(inputs, start=1):
    zero_shot_prompt = f"""Classify the sentiment of this sentence as Positive, Neutral, or Negative.

Sentence: {sentence}
Answer:"""

    few_shot_prompt = f"""{few_shot_prefix}

Now classify this sentence.

Sentence: {sentence}
Answer:"""

    zero_shot_response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=zero_shot_prompt
    )

    few_shot_response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=few_shot_prompt
    )

    print("=" * 60)
    print(f"Input {i}: {sentence}")
    print("-" * 60)
    print("Zero-shot output:")
    print(zero_shot_response.text)
    print("-" * 60)
    print("Few-shot output:")
    print(few_shot_response.text)
    print("=" * 60)
    print()
