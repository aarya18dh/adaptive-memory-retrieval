# #/import json

# with open(
#     "data/locomo10.json",
#     "r",
#     encoding="utf-8"
# ) as file:
#     data = json.load(file)


# print("Number of conversations:", len(data))

# print("\nTop-level keys:")
# print(data[0].keys())

# print("\nSample ID:")
# print(data[0]["sample_id"])

# print("\nConversation keys:")
# print(data[0]["conversation"].keys())

import json


with open(
    "data/locomo10.json",
    "r",
    encoding="utf-8"
) as file:
    data = json.load(file)


sample = data[0]
conversation = sample["conversation"]

print("Sample ID:", sample["sample_id"])
print("Speaker A:", conversation["speaker_a"])
print("Speaker B:", conversation["speaker_b"])


# Find actual session dialogue lists
session_keys = [
    key
    for key in conversation.keys()
    if key.startswith("session_")
    and not key.endswith("_date_time")
]

print("\nActual session keys:")
print(session_keys)

print("\nNumber of actual sessions:", len(session_keys))


# Inspect first session
first_session_key = session_keys[0]

print(f"\nFirst session: {first_session_key}")
print("Date/time:", conversation.get(f"{first_session_key}_date_time"))

print("\nFirst dialogue turn:")
print(conversation[first_session_key][0])


# Inspect QA
print("\nQA type:")
print(type(sample["qa"]))

print("\nNumber of QA items:")
print(len(sample["qa"]))

print("\nFirst QA item:")
print(sample["qa"][0])