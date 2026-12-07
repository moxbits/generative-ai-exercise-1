import os
import json
import time
from dotenv import load_dotenv
from groq import Groq


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

INPUT_FILE = "papers-data.json"
OUTPUT_FILE = "results.json"

if not API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Add it to your .env file."
    )

client = Groq(api_key=API_KEY)


# ============================================================
# 2. OFFICIAL CONFLICT CATEGORIES
# ============================================================

CATEGORY_DEFINITIONS = {
    "Contradictory results":
        "The studies report opposing findings for the same question.",

    "Methodological disagreement":
        "Differences in methods, data, or experimental setups lead to different conclusions.",

    "Replication failure":
        "A later study cannot reproduce a result reported by an earlier study.",

    "Definition / scope mismatch":
        "The apparent conflict may come from different definitions, populations, or conditions.",

    "Effect-size disagreement":
        "Both studies find an effect in the same direction but estimate very different magnitudes.",

    "Outdated information":
        "A claim from an earlier paper is challenged by more recent evidence."
}

CATEGORIES = list(CATEGORY_DEFINITIONS.keys())


# ============================================================
# 3. JSON OUTPUT SCHEMA
# ============================================================

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "conflicting_claim": {
            "type": "string"
        },
        "conflict_type": {
            "type": "string",
            "enum": CATEGORIES
        },
        "explanation": {
            "type": "string"
        }
    },
    "required": [
        "conflicting_claim",
        "conflict_type",
        "explanation"
    ],
    "additionalProperties": False
}


# ============================================================
# 4. PROMPTING STRATEGY 1: ZERO-SHOT
# ============================================================

def zero_shot_prompt(paper_a, paper_b):

    return f"""
You are an academic research analyst.

Analyze the following two research papers and identify
the main conflict between them.

PAPER A:
Title: {paper_a['title']}

{paper_a['text']}


PAPER B:
Title: {paper_b['title']}

{paper_b['text']}


AVAILABLE CONFLICT TYPES:

{json.dumps(CATEGORY_DEFINITIONS, indent=4, ensure_ascii=False)}


INSTRUCTIONS:

1. Identify the main claim on which the papers disagree.

2. Determine which of the six conflict types best
   describes the disagreement.

3. Explain the disagreement in 2-4 sentences.

4. Base your analysis ONLY on the supplied paper texts.

5. Do not invent claims, findings, or contradictions.

6. Distinguish genuine disagreements from differences
   in research scope or methodology.

7. If there is no clear conflict, explicitly state this
   in the explanation. Select the closest applicable
   category only if justified.

Return the requested JSON object with exactly these fields:

- conflicting_claim
- conflict_type
- explanation
"""


# ============================================================
# 5. PROMPTING STRATEGY 2: STRUCTURED COMPARISON + EXAMPLE
# ============================================================

def structured_prompt(paper_a, paper_b):

    return f"""
You are an expert academic researcher specializing
in comparing scientific publications.

Your task is to identify and classify disagreements
between two research papers.

Follow this structured procedure:

STEP 1 - EXTRACT CLAIMS

Identify the central finding or argument of Paper A
and Paper B separately.

STEP 2 - COMPARE EVIDENCE

Compare their findings, methodologies, assumptions,
research populations, and conclusions.

STEP 3 - IDENTIFY THE CONFLICT

Determine whether the papers genuinely disagree
or whether their apparent disagreement results
from differences in methods, scope, or definitions.

STEP 4 - CLASSIFY THE CONFLICT

Choose exactly ONE category from the following list.

OFFICIAL CONFLICT CATEGORIES:

{json.dumps(CATEGORY_DEFINITIONS, indent=4, ensure_ascii=False)}


STEP 5 - EXPLAIN THE DISAGREEMENT

Write an explanation of 2-4 sentences describing
the disagreement between the papers.

------------------------------------------------------------
WORKED EXAMPLE
------------------------------------------------------------

Paper A:

A study reports that a particular educational
intervention improves student performance by 20%.

Paper B:

Another study investigates the same intervention
and reports an improvement of only 2%.

Both papers find a positive effect, but their
estimated effect sizes differ substantially.

Correct classification:

"Effect-size disagreement"

Explanation:

Both papers report a positive effect from the
intervention, but they estimate substantially
different effect magnitudes. Therefore, their
disagreement concerns the size of the effect
rather than its direction.

------------------------------------------------------------
IMPORTANT CLASSIFICATION RULES
------------------------------------------------------------

- Contradictory results:
  Use when studies report opposing findings
  for the same research question.

- Methodological disagreement:
  Use when differences in methods, data, or
  experimental setups lead to different conclusions.

- Replication failure:
  Use when a later study cannot reproduce
  an earlier study's reported result.

- Definition / scope mismatch:
  Use when apparent disagreement arises from
  different definitions, populations, or conditions.

- Effect-size disagreement:
  Use when both studies find effects in the same
  direction but estimate substantially different
  magnitudes.

- Outdated information:
  Use when more recent evidence challenges
  a claim made by an earlier paper.

Do not confuse methodological disagreement
with contradictory results.

Do not classify every disagreement as contradictory
results.

Use only evidence available in the supplied papers.

If the texts do not establish a genuine conflict,
explicitly acknowledge this in the explanation.

------------------------------------------------------------
NOW ANALYZE THE ACTUAL PAPERS
------------------------------------------------------------

PAPER A:
Title: {paper_a['title']}

{paper_a['text']}


PAPER B:
Title: {paper_b['title']}

{paper_b['text']}


Return the requested JSON object with exactly these fields:

- conflicting_claim
- conflict_type
- explanation
"""


# ============================================================
# 6. CALL GROQ API
# ============================================================

def analyze_pair(
    paper_a,
    paper_b,
    strategy_name,
    prompt_function
):

    prompt = prompt_function(paper_a, paper_b)

    print("\n" + "-" * 60)
    print(f"Strategy: {strategy_name}")
    print(f"Paper A: {paper_a['title']}")
    print(f"Paper B: {paper_b['title']}")
    print("-" * 60)

    response = client.chat.completions.create(

        model=MODEL,

        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert academic researcher. "
                    "Carefully identify conflicts between "
                    "scientific papers. Follow the provided "
                    "JSON schema exactly."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "paper_conflict_analysis",
                "strict": True,
                "schema": OUTPUT_SCHEMA
            }
        },

        temperature=0.2,

        max_completion_tokens=1200
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError("The model returned an empty response.")

    result = json.loads(content)

    # Validate output fields
    expected_fields = {
        "conflicting_claim",
        "conflict_type",
        "explanation"
    }

    if set(result.keys()) != expected_fields:
        raise ValueError("Unexpected JSON output fields.")

    if result["conflict_type"] not in CATEGORIES:
        raise ValueError("Invalid conflict category.")

    # Validate explanation length
    sentence_count = sum(
        1 for sentence in result["explanation"].split(".")
        if sentence.strip()
    )

    if not 2 <= sentence_count <= 4:
        print(
            "WARNING: Explanation may not contain "
            "exactly 2-4 sentences."
        )

    return result


# ============================================================
# 7. LOAD AND VALIDATE INPUT DATA
# ============================================================

def load_papers():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Input file '{INPUT_FILE}' was not found."
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    pairs = dataset.get("pairs")

    if not isinstance(pairs, list) or len(pairs) != 3:
        raise ValueError(
            "papers.json must contain exactly three paper pairs."
        )

    for pair in pairs:

        for paper_key in ("paper_a", "paper_b"):

            paper = pair.get(paper_key)

            if not isinstance(paper, dict):
                raise ValueError(
                    f"Missing or invalid {paper_key} in pair "
                    f"{pair.get('pair_id')}."
                )

            if not paper.get("title") or not paper.get("text"):
                raise ValueError(
                    f"{paper_key} must contain a title and text."
                )

    return pairs


# ============================================================
# 8. SAVE RESULTS
# ============================================================

def save_results(results):

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# 9. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 60)
    print("RESEARCH PAPER CONFLICT IDENTIFICATION")
    print("=" * 60)

    print(f"Model: {MODEL}")

    pairs = load_papers()

    # Two prompting strategies
    strategies = {
        "zero_shot": zero_shot_prompt,

        "structured_comparison": structured_prompt
    }

    all_results = []

    total_requests = len(pairs) * len(strategies)
    completed_requests = 0

    # Process all three paper pairs
    for pair in pairs:

        pair_id = pair["pair_id"]

        paper_a = pair["paper_a"]
        paper_b = pair["paper_b"]

        print("\n\n" + "=" * 60)
        print(f"ANALYZING PAPER PAIR {pair_id}")
        print("=" * 60)

        pair_results = {

            "pair_id": pair_id,

            "paper_a": paper_a["title"],

            "paper_b": paper_b["title"],

            "results": {}

        }

        # Run both prompting strategies
        for strategy_name, prompt_function in strategies.items():

            completed_requests += 1

            print(
                f"\nProgress: {completed_requests}/{total_requests}"
            )

            try:

                result = analyze_pair(
                    paper_a,
                    paper_b,
                    strategy_name,
                    prompt_function
                )

                pair_results["results"][strategy_name] = result

                print("\nRESULT:")
                print(
                    json.dumps(
                        result,
                        indent=4,
                        ensure_ascii=False
                    )
                )

            except Exception as error:

                print(f"\nERROR: {error}")

                pair_results["results"][strategy_name] = {
                    "error": str(error)
                }

            # Avoid sending requests too quickly
            time.sleep(2)

        all_results.append(pair_results)

        # Save after each completed pair
        save_results(all_results)

        print(f"\nPair {pair_id} completed.")

    # Final save
    save_results(all_results)

    print("\n\n" + "=" * 60)
    print("EXPERIMENT COMPLETED")
    print("=" * 60)

    print(f"Total API requests attempted: {total_requests}")

    print(f"Results saved to: {OUTPUT_FILE}")

    print("=" * 60)


# ============================================================
# 10. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")

    except Exception as error:
        print(f"\nFatal error: {error}")
