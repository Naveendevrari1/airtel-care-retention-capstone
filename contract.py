
import json

# Single source of truth for extraction rules
CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "One sentence explaining the extraction"
    },
    "customer_name": {
        "type": ["string", "null"]
    },
    "product": {
        "type": ["string", "null"]
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": ["number", "null"]
    }
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    contract_text = json.dumps(CONTRACT, indent=2)

    prompt = (
        "Extract the ticket information into JSON.\n"
        "Write only valid JSON following this contract.\n"
        f"CONTRACT:\n{contract_text}\n"
    )

    if feedback:
        prompt += feedback.strip() + "\n"

    prompt += f"MESSAGE: {clean_for_prompt(text)}"

    return prompt


def parse(raw):
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Invalid JSON: {exc}")

    if not isinstance(result, dict):
        raise ValueError("Response must be a JSON object")

    return result


def check(result):
    problems = []

    for key, rule in CONTRACT.items():

        if key not in result:
            problems.append(f"Missing key: {key}")
            continue

        value = result[key]
        expected = rule["type"]

        if isinstance(expected, list):
            valid = (
                (value is None and "null" in expected)
                or (
                    isinstance(value, str)
                    and "string" in expected
                )
                or (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and "number" in expected
                )
            )
        elif expected == "string":
            valid = isinstance(value, str)
        elif expected == "boolean":
            valid = isinstance(value, bool)
        else:
            valid = False

        if not valid:
            problems.append(f"Wrong type for {key}")
            continue

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"Invalid value for {key}: {value}")

    return problems
    
