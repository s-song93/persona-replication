"""Fixed bank of 40 synthetic, neutral survey items for the irrelevant-information perturbation.

Written for this project (not from Twin-2K-500). The items ask about arbitrary household and
handedness habits. They avoid every holdout topic (money, prices, products, food, health,
risk, chance, politics, policy, vehicles, occupations, estimation) and trait-like behaviour
(orderliness, sociability); ``tests/test_perturb.py`` screens them against a stop list.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

_ITEMS: List[Tuple[str, List[str]]] = [
    ("Which side of the bed do you usually sleep on?", ["Left", "Right", "Middle", "It varies"]),
    ("Which hand do you usually use to hold an umbrella?", ["Left hand", "Right hand", "Either hand"]),
    ("Which shoe do you usually put on first?", ["Left shoe", "Right shoe", "No particular order"]),
    ("How do you usually write the number seven by hand?", ["With a crossbar", "Without a crossbar", "It varies"]),
    ("What kind of notebook paper do you like best?", ["Lined", "Blank", "Grid", "Dotted"]),
    ("Which foot do you usually put forward first when going up a staircase?", ["Left foot", "Right foot", "No particular foot"]),
    ("Where do you usually keep your keys at home?", ["On a hook", "In a bowl", "In a drawer", "In a pocket or bag"]),
    ("How many pillows do you usually sleep with?", ["None", "One", "Two", "Three or more"]),
    ("Which type of clock do you look at most often at home?", ["A wall clock", "A phone", "An alarm clock", "A clock on an appliance"]),
    ("Which way do you usually hold a telephone?", ["To the left ear", "To the right ear", "On speaker", "It varies"]),
    ("How do you usually fold a bath towel?", ["In halves", "In thirds", "Rolled up", "Hung without folding"]),
    ("Which wrist do you wear a watch on?", ["Left wrist", "Right wrist", "I do not wear a watch"]),
    ("Do you usually sit on the left or the right side of a sofa?", ["Left side", "Right side", "Middle", "It varies"]),
    ("When you cross your arms, which arm is usually on top?", ["Left arm", "Right arm", "It varies"]),
    ("What shape of table do you like best?", ["Round", "Square", "Rectangular", "Oval"]),
    ("Which sound do you use for your morning alarm?", ["A bell", "A melody", "The radio", "A vibration", "No alarm"]),
    ("How many lamps are in the room where you spend most evenings?", ["None", "One", "Two", "Three or more"]),
    ("How do you usually hang a shirt on a hanger?", ["Facing left", "Facing right", "It varies"]),
    ("Which kind of weather do you find nicest to listen to from indoors?", ["Rain", "Wind", "Snow", "Thunder"]),
    ("How do you usually mark your place in a book?", ["With a bookmark", "By folding the page", "With a loose piece of paper", "I remember the page"]),
    ("Which direction does the window you look out of most often face?", ["North", "South", "East", "West", "Not sure"]),
    ("Which type of curtain is in the room where you sleep?", ["Cloth curtains", "Blinds", "Shades", "No window covering"]),
    ("When you clasp your hands, which thumb is usually on top?", ["Left thumb", "Right thumb", "It varies"]),
    ("Which type of door handle is on the front door where you live?", ["A round knob", "A lever", "A pull handle", "Another type"]),
    ("How do you usually write the letter a by hand?", ["With a loop on top", "Without a loop on top", "It varies"]),
    ("Which part of a newspaper page do you usually look at first?", ["The top left", "The top right", "The center", "The bottom"]),
    ("Which type of floor is in the room where you spend most evenings?", ["Carpet", "Wood", "Tile", "Another type"]),
    ("Which kind of jigsaw picture do you like best?", ["Landscapes", "Animals", "Buildings", "Abstract patterns"]),
    ("How many mirrors are in the place where you live?", ["One or none", "Two", "Three", "Four or more"]),
    ("Which end of a bathtub do you usually face?", ["Toward the faucet", "Away from the faucet", "I do not use a bathtub"]),
    ("Which musical instrument do you most like the sound of?", ["Piano", "Guitar", "Violin", "Flute", "Another instrument"]),
    ("How do you usually tie a bow?", ["With one loop", "With two loops", "It varies"]),
    ("Which type of pattern do you like best on a blanket?", ["Stripes", "Checks", "Flowers", "No pattern"]),
    ("Which way do you usually stir a spoon in a cup?", ["Clockwise", "Counterclockwise", "Back and forth", "It varies"]),
    ("Which side do you usually part your hair on?", ["Left", "Right", "Center", "No part"]),
    ("Which time of day do you find the light most pleasant?", ["Early morning", "Midday", "Late afternoon", "Evening"]),
    ("Which type of bell is at the front door where you live?", ["A button that rings", "A knocker", "A camera bell", "None"]),
    ("Which bird call do you recognize most easily?", ["Crow", "Owl", "Dove", "Gull", "None of these"]),
    ("How do you usually hold a pen?", ["Between thumb and two fingers", "Between thumb and one finger", "In another way"]),
    ("Which kind of stone do you find nicest to look at?", ["Smooth river stones", "Crystals", "Layered rock", "Pebbles from a beach"]),
]


def bank() -> List[Dict[str, Any]]:
    """The items as question dicts in the dataset's MC format (no answers yet)."""
    return [{"QuestionID": f"SYN{i:02d}", "QuestionText": text, "QuestionType": "MC", "Options": list(options),
             "Settings": {"Selector": "SAVR", "SubSelector": "TX", "ForceResponse": "ON"}, "is_synthetic": True}
            for i, (text, options) in enumerate(_ITEMS, 1)]
