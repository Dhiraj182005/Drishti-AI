"""Training and test data for the intent classifier.

TRAIN is generated from templates (phrasings x objects x polite prefixes).
TEST is written by hand with *different* phrasings, so the score shows how well the model
generalizes to new wording, not how well it memorized the templates.

Add real questions from users here over time; that's the best way to improve the model.
"""

import itertools
import random

OBJECTS = [
    "chair", "table", "door", "person", "car", "bag", "bottle", "phone", "cup", "dog",
    "bus", "bike", "sofa", "laptop", "bench", "book", "umbrella", "stairs", "tree", "bed",
]

PREFIXES = ["", "drishti ", "hey ", "please ", "can you tell me ", "tell me ", "could you tell me "]

TEMPLATES = {
    "describe_scene": [
        "what is in front of me", "what's in front of me", "what is around me", "what's around me",
        "describe the scene", "describe what you see", "describe my surroundings", "what do you see",
        "what can you see", "where am i", "what is here", "look around", "what is ahead",
        "what's ahead of me", "tell me what is in front", "explain the scene", "what's going on here",
        "what kind of place is this", "describe this place", "what is happening around me",
        "give me a description", "what does it look like here", "describe the room",
        "what's in this room", "am i inside or outside", "what is near me", "what's nearby",
    ],
    "find_object": [
        "is there a {o}", "is there any {o}", "are there any {o}s", "where is the {o}", "where is my {o}",
        "find the {o}", "find my {o}", "can you see a {o}", "do you see a {o}", "is a {o} nearby",
        "where's the {o}", "look for a {o}", "help me find the {o}", "any {o} here",
        "is the {o} in front of me", "which side is the {o}", "how far is the {o}",
        "is my {o} here", "locate the {o}", "search for a {o}",
    ],
    "read_text": [
        "read this", "read it", "read this for me", "what is written here", "what's written here",
        "what does this say", "what does it say", "read the text", "read the sign", "read the label",
        "what does the board say", "read the menu", "what is the name on this", "read the letter",
        "what is written on this paper", "can you read this", "read what's on the screen",
        "what's the text", "read the words", "what does the sign say", "read the page",
        "what is printed here", "read the medicine name", "what is this bottle label",
        "read the bus number", "what is the shop name",
    ],
    "currency": [
        "how much money is this", "which note is this", "what note is this", "how much is this note",
        "is this a 500 rupee note", "what currency is this", "count the money", "how many rupees",
        "check this note", "what is this note", "how much cash is this", "tell me the amount",
        "is this 100 or 200", "identify this note", "which currency note is this", "what is the value of this note",
        "how much money do i have here", "is this a ten rupee note", "count these notes",
        "what denomination is this",
    ],
    "ask_question": [
        "what colour is this", "what color is this shirt", "is the door open", "is the light on",
        "is it day or night", "what is this",
        "what am i holding", "what is in my hand", "is this ripe", "does this match",
        "what fruit is this", "is the stove on", "is the floor wet", "what is the weather like",
        "is anyone looking at me", "is the tap running", "how many fingers am i holding up",
        "is this clean", "what brand is this", "what shape is this", "is the traffic light red",
        "what does this person look like", "is this food cooked", "which way should i go",
        "what is on the plate", "is the gate closed",
    ],
    "path_check": [
        "is it safe to walk forward", "is it safe to walk", "can i walk forward", "can i go ahead",
        "is the way clear", "is the path clear", "is the road clear", "is it safe to cross",
        "can i cross the road", "is anything in my way", "is something blocking my path",
        "what is blocking me", "is there anything in front of me that i might hit",
        "can i move forward safely", "is the path free", "am i going to bump into something",
        "is the street safe to cross", "should i stop", "is it safe to step forward",
        "any obstacles ahead",
    ],
}

TEST = [
    # describe_scene
    ("drishti what's in front", "describe_scene"),
    ("can you describe everything around me", "describe_scene"),
    ("tell me about this place", "describe_scene"),
    ("what's around", "describe_scene"),
    ("what do you see right now", "describe_scene"),
    ("give me an idea of my surroundings", "describe_scene"),
    ("what's ahead", "describe_scene"),
    ("describe", "describe_scene"),
    # find_object
    ("is there a chair near me", "find_object"),
    ("where did i keep my phone", "find_object"),
    ("can you find a bench", "find_object"),
    ("any people ahead", "find_object"),
    ("where is the bottle", "find_object"),
    ("do you see my bag anywhere", "find_object"),
    ("is there a car coming", "find_object"),
    ("help me find the table", "find_object"),
    # read_text
    ("what's written on it", "read_text"),
    ("read out the text", "read_text"),
    ("what is this sign", "read_text"),
    ("please read the notice board", "read_text"),
    ("what does the label say", "read_text"),
    ("read the newspaper", "read_text"),
    ("can you read the name", "read_text"),
    ("which bus number is this", "read_text"),
    # currency
    ("is this a hundred rupee note", "currency"),
    ("how much is this money", "currency"),
    ("check which note this is", "currency"),
    ("what's the value of this currency", "currency"),
    ("tell me how much cash i have", "currency"),
    ("is this fifty rupees", "currency"),
    ("which note am i holding", "currency"),
    ("count my money", "currency"),
    # ask_question
    ("what colour is my shirt", "ask_question"),
    ("is the window open", "ask_question"),
    ("is it raining", "ask_question"),
    ("what is this thing", "ask_question"),
    ("is the fan on", "ask_question"),
    ("what am i holding in my hand", "ask_question"),
    ("is the signal green", "ask_question"),
    ("does my shirt look ok", "ask_question"),
    # path_check
    ("can i keep walking", "path_check"),
    ("is my way clear", "path_check"),
    ("is it safe to move ahead", "path_check"),
    ("will i hit anything if i walk", "path_check"),
    ("is anything blocking the way", "path_check"),
    ("can i cross now", "path_check"),
    ("is the road safe", "path_check"),
    ("is there an obstacle in front", "path_check"),
]


def build_train(seed: int = 0) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    rows = []
    for intent, templates in TEMPLATES.items():
        for template in templates:
            if "{o}" in template:
                objects = rng.sample(OBJECTS, 6)
                texts = [template.format(o=o) for o in objects]
            else:
                texts = [template]
            for text, prefix in itertools.product(texts, rng.sample(PREFIXES, 3)):
                rows.append((prefix + text, intent))
    rng.shuffle(rows)
    return rows
