"""Prompt families.

Every prompt is a dict: id, task, prompt, answer (expected continuation, leading space included when
it should be there), group (entity / concept / template id used for grouped CV splits so that closely
related prompts never straddle train and test), lang.

Headline tasks (proposal #1): two-hop factual recall, two-digit addition, multilingual antonyms (en/fr/zh,
in the style of the Biology paper). Extra tasks (proposal #2): single-hop recall, IOI, acronyms.
An external two-hop CSV (e.g. exported from TwoHopFact, arXiv 2402.16837) can be merged with
``RC_TWOHOP_CSV=/path/file.csv`` (columns: prompt, answer[, group]).
"""
from __future__ import annotations

import csv
import json
import os
import random

# ------------------------------------------------------------------ facts (hand-checked)
US_CITY_STATE = {
    "Dallas": "Texas", "Houston": "Texas", "El Paso": "Texas", "San Antonio": "Texas",
    "Chicago": "Illinois", "Miami": "Florida", "Tampa": "Florida", "Orlando": "Florida",
    "Seattle": "Washington", "Spokane": "Washington", "Worcester": "Massachusetts",
    "Detroit": "Michigan", "Savannah": "Georgia", "Tucson": "Arizona",
    "Colorado Springs": "Colorado", "Philadelphia": "Pennsylvania", "Pittsburgh": "Pennsylvania",
    "Los Angeles": "California", "San Francisco": "California", "San Diego": "California",
    "Las Vegas": "Nevada", "Reno": "Nevada", "New Orleans": "Louisiana", "Memphis": "Tennessee",
    "Cleveland": "Ohio", "Cincinnati": "Ohio", "Milwaukee": "Wisconsin", "Minneapolis": "Minnesota",
    "Eugene": "Oregon", "Baltimore": "Maryland", "Charlotte": "North Carolina",
    "Louisville": "Kentucky", "Omaha": "Nebraska", "Wichita": "Kansas", "Tulsa": "Oklahoma",
    "Albuquerque": "New Mexico", "Anchorage": "Alaska", "Buffalo": "New York", "Newark": "New Jersey",
    "Fargo": "North Dakota", "Sioux Falls": "South Dakota", "Billings": "Montana",
    "Cedar Rapids": "Iowa", "Bridgeport": "Connecticut", "Hilo": "Hawaii", "Provo": "Utah",
    "Laramie": "Wyoming", "Fort Wayne": "Indiana", "St. Louis": "Missouri",
    "Virginia Beach": "Virginia",
}
STATE_CAPITAL = {
    "Texas": "Austin", "Illinois": "Springfield", "Florida": "Tallahassee", "Washington": "Olympia",
    "Massachusetts": "Boston", "Michigan": "Lansing", "Georgia": "Atlanta", "Arizona": "Phoenix",
    "Colorado": "Denver", "Pennsylvania": "Harrisburg", "California": "Sacramento",
    "Nevada": "Carson City", "Louisiana": "Baton Rouge", "Tennessee": "Nashville", "Ohio": "Columbus",
    "Wisconsin": "Madison", "Minnesota": "Saint Paul", "Oregon": "Salem", "Maryland": "Annapolis",
    "North Carolina": "Raleigh", "Kentucky": "Frankfort", "Nebraska": "Lincoln", "Kansas": "Topeka",
    "Oklahoma": "Oklahoma City", "New Mexico": "Santa Fe", "Alaska": "Juneau", "New York": "Albany",
    "New Jersey": "Trenton", "North Dakota": "Bismarck", "South Dakota": "Pierre",
    "Montana": "Helena", "Iowa": "Des Moines", "Connecticut": "Hartford", "Hawaii": "Honolulu",
    "Utah": "Salt Lake City", "Wyoming": "Cheyenne", "Indiana": "Indianapolis",
    "Missouri": "Jefferson City", "Virginia": "Richmond",
}
WORLD_CITY_COUNTRY = {
    "Toronto": "Canada", "Vancouver": "Canada", "Sydney": "Australia", "Melbourne": "Australia",
    "Mumbai": "India", "Bangalore": "India", "Shanghai": "China", "Osaka": "Japan", "Kyoto": "Japan",
    "Barcelona": "Spain", "Seville": "Spain", "Milan": "Italy", "Naples": "Italy", "Munich": "Germany",
    "Hamburg": "Germany", "Lyon": "France", "Marseille": "France", "Rio de Janeiro": "Brazil",
    "Salvador": "Brazil", "Istanbul": "Turkey", "Zurich": "Switzerland", "Geneva": "Switzerland",
    "Rotterdam": "Netherlands", "Porto": "Portugal", "Krakow": "Poland", "Alexandria": "Egypt",
    "Casablanca": "Morocco", "Johannesburg": "South Africa", "Lagos": "Nigeria", "Karachi": "Pakistan",
    "Almaty": "Kazakhstan", "Novosibirsk": "Russia", "Busan": "South Korea",
    "Ho Chi Minh City": "Vietnam", "Auckland": "New Zealand", "Gothenburg": "Sweden",
    "Bergen": "Norway", "Antwerp": "Belgium", "Salzburg": "Austria", "Thessaloniki": "Greece",
    "Guadalajara": "Mexico", "Medellin": "Colombia", "Rosario": "Argentina", "Valparaiso": "Chile",
    "Cusco": "Peru", "Dubai": "the United Arab Emirates", "Jeddah": "Saudi Arabia",
    "Chiang Mai": "Thailand", "Surabaya": "Indonesia", "Mombasa": "Kenya",
}
COUNTRY_CAPITAL = {
    "Canada": "Ottawa", "Australia": "Canberra", "India": "New Delhi", "China": "Beijing",
    "Japan": "Tokyo", "Spain": "Madrid", "Italy": "Rome", "Germany": "Berlin", "France": "Paris",
    "Brazil": "Brasilia", "Turkey": "Ankara", "Switzerland": "Bern", "Netherlands": "Amsterdam",
    "Portugal": "Lisbon", "Poland": "Warsaw", "Egypt": "Cairo", "Morocco": "Rabat",
    "South Africa": "Pretoria", "Nigeria": "Abuja", "Pakistan": "Islamabad", "Kazakhstan": "Astana",
    "Russia": "Moscow", "South Korea": "Seoul", "Vietnam": "Hanoi", "New Zealand": "Wellington",
    "Sweden": "Stockholm", "Norway": "Oslo", "Belgium": "Brussels", "Austria": "Vienna",
    "Greece": "Athens", "Mexico": "Mexico City", "Colombia": "Bogota", "Argentina": "Buenos Aires",
    "Chile": "Santiago", "Peru": "Lima", "the United Arab Emirates": "Abu Dhabi",
    "Saudi Arabia": "Riyadh", "Thailand": "Bangkok", "Indonesia": "Jakarta", "Kenya": "Nairobi",
}
COUNTRY_LANGUAGE = {
    "Spain": "Spanish", "Italy": "Italian", "Germany": "German", "France": "French",
    "Brazil": "Portuguese", "Portugal": "Portuguese", "Japan": "Japanese", "China": "Chinese",
    "Turkey": "Turkish", "Netherlands": "Dutch", "Poland": "Polish", "Russia": "Russian",
    "South Korea": "Korean", "Vietnam": "Vietnamese", "Sweden": "Swedish", "Norway": "Norwegian",
    "Greece": "Greek", "Mexico": "Spanish", "Colombia": "Spanish", "Argentina": "Spanish",
    "Chile": "Spanish", "Peru": "Spanish", "Egypt": "Arabic", "Morocco": "Arabic",
    "Saudi Arabia": "Arabic", "Thailand": "Thai", "Indonesia": "Indonesian", "Austria": "German",
}
COUNTRY_CURRENCY = {
    "Japan": "yen", "China": "yuan", "India": "rupee", "Germany": "euro", "France": "euro",
    "Italy": "euro", "Spain": "euro", "Brazil": "real", "Turkey": "lira", "Switzerland": "franc",
    "Russia": "ruble", "South Korea": "won", "Mexico": "peso", "Poland": "zloty", "Sweden": "krona",
    "Norway": "krone", "Thailand": "baht", "South Africa": "rand", "Vietnam": "dong",
    "Indonesia": "rupiah", "Egypt": "pound", "Nigeria": "naira", "Pakistan": "rupee",
    "Kazakhstan": "tenge", "Australia": "dollar", "Canada": "dollar", "New Zealand": "dollar",
    "Argentina": "peso", "Colombia": "peso", "Chile": "peso", "Peru": "sol", "Saudi Arabia": "riyal",
    "the United Arab Emirates": "dirham", "Morocco": "dirham", "Kenya": "shilling",
    "Netherlands": "euro", "Portugal": "euro", "Belgium": "euro", "Austria": "euro", "Greece": "euro",
}

ANTONYMS = [  # (en, fr, zh) concept triples; group id = concept index (shared across languages)
    (("small", "big"), ("petit", "grand"), ("小", "大")),
    (("hot", "cold"), ("chaud", "froid"), ("热", "冷")),
    (("up", "down"), ("haut", "bas"), ("上", "下")),
    (("fast", "slow"), ("rapide", "lent"), ("快", "慢")),
    (("happy", "sad"), ("heureux", "triste"), ("喜", "悲")),
    (("old", "young"), ("vieux", "jeune"), ("老", "少")),
    (("good", "bad"), ("bon", "mauvais"), ("好", "坏")),
    (("open", "closed"), ("ouvert", "fermé"), ("开", "关")),
    (("rich", "poor"), ("riche", "pauvre"), ("富", "穷")),
    (("high", "low"), ("haut", "bas"), ("高", "低")),
    (("early", "late"), ("tôt", "tard"), ("早", "晚")),
    (("long", "short"), ("long", "court"), ("长", "短")),
    (("hard", "soft"), ("dur", "mou"), ("硬", "软")),
    (("full", "empty"), ("plein", "vide"), ("满", "空")),
    (("strong", "weak"), ("fort", "faible"), ("强", "弱")),
    (("clean", "dirty"), ("propre", "sale"), ("干净", "脏")),
    (("true", "false"), ("vrai", "faux"), ("真", "假")),
    (("heavy", "light"), ("lourd", "léger"), ("重", "轻")),
    (("inside", "outside"), ("dedans", "dehors"), ("内", "外")),
    (("love", "hate"), ("amour", "haine"), ("爱", "恨")),
    (("win", "lose"), ("gagner", "perdre"), ("赢", "输")),
    (("black", "white"), ("noir", "blanc"), ("黑", "白")),
    (("day", "night"), ("jour", "nuit"), ("昼", "夜")),
    (("left", "right"), ("gauche", "droite"), ("左", "右")),
    (("first", "last"), ("premier", "dernier"), ("先", "后")),
    (("buy", "sell"), ("acheter", "vendre"), ("买", "卖")),
    (("alive", "dead"), ("vivant", "mort"), ("生", "死")),
    (("near", "far"), ("près", "loin"), ("近", "远")),
    (("wide", "narrow"), ("large", "étroit"), ("宽", "窄")),
    (("friend", "enemy"), ("ami", "ennemi"), ("友", "敌")),
    (("wet", "dry"), ("mouillé", "sec"), ("湿", "干")),
    (("thick", "thin"), ("épais", "mince"), ("厚", "薄")),
    (("loud", "quiet"), ("bruyant", "silencieux"), ("吵", "静")),
    (("easy", "difficult"), ("facile", "difficile"), ("易", "难")),
    (("new", "old"), ("nouveau", "ancien"), ("新", "旧")),
    (("deep", "shallow"), ("profond", "superficiel"), ("深", "浅")),
    (("sweet", "bitter"), ("doux", "amer"), ("甜", "苦")),
    (("beautiful", "ugly"), ("beau", "laid"), ("美", "丑")),
    (("right", "wrong"), ("juste", "faux"), ("对", "错")),
    (("north", "south"), ("nord", "sud"), ("南", "北")),
]
ANTONYM_TEMPLATES = {
    "en": 'The opposite of "{w}" is "',
    "fr": 'Le contraire de "{w}" est "',
    "zh": '"{w}"的反义词是"',
}

NAMES = ["Mary", "John", "Tom", "Sarah", "James", "Anna", "David", "Lisa", "Michael", "Emma",
         "Daniel", "Laura", "Robert", "Kate", "Peter", "Alice", "Mark", "Rachel", "Paul", "Julia"]
PLACES = ["store", "park", "school", "hospital", "restaurant", "office", "station", "beach",
          "library", "garden"]
OBJECTS = ["book", "drink", "ring", "letter", "gift", "key", "ball", "cake", "phone", "flower"]
IOI_TEMPLATES = [
    "When {A} and {B} went to the {P}, {B} gave a {O} to",
    "Then, {A} and {B} were working at the {P}. {B} decided to give a {O} to",
    "After {A} and {B} arrived at the {P}, {B} handed a {O} to",
]
ACRO_WORDS = ["International", "National", "Advanced", "Digital", "Global", "Central", "Federal",
              "Strategic", "Applied", "Research", "Security", "Science", "Energy", "Health",
              "Data", "Systems", "Policy", "Analytics", "Development", "Technology", "Network",
              "Institute", "Group", "Council", "Agency", "Association", "Foundation", "Center",
              "Office", "Union", "Marine", "Quantum", "Urban", "Kinetic", "Optical", "Logistics"]


# ------------------------------------------------------------------ generators
def _twohop():
    out = []
    for city, state in US_CITY_STATE.items():
        cap = STATE_CAPITAL[state]
        if cap == city:
            continue
        out.append(dict(prompt=f"Fact: the capital of the state containing {city} is",
                        answer=f" {cap}", group=f"city:{city}", bridge=state))
    for city, country in WORLD_CITY_COUNTRY.items():
        if country in COUNTRY_CAPITAL and COUNTRY_CAPITAL[country] != city:
            out.append(dict(prompt=f"Fact: the capital of the country containing {city} is",
                            answer=f" {COUNTRY_CAPITAL[country]}", group=f"city:{city}", bridge=country))
        if country in COUNTRY_LANGUAGE:
            out.append(dict(prompt=f"Fact: the official language of the country where {city} is located is",
                            answer=f" {COUNTRY_LANGUAGE[country]}", group=f"city:{city}", bridge=country))
        if country in COUNTRY_CURRENCY:
            out.append(dict(prompt=f"Fact: the currency of the country containing {city} is the",
                            answer=f" {COUNTRY_CURRENCY[country]}", group=f"city:{city}", bridge=country))
    ext = os.environ.get("RC_TWOHOP_CSV")
    if ext and os.path.exists(ext):
        with open(ext, newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f)):
                out.append(dict(prompt=row["prompt"], answer=row.get("answer"),
                                group=row.get("group") or f"ext:{i}", bridge=None))
    return out


def _singlehop():
    out = []
    for state, cap in STATE_CAPITAL.items():
        out.append(dict(prompt=f"Fact: the capital of the state of {state} is", answer=f" {cap}",
                        group=f"ent:{state}"))
    for country, cap in COUNTRY_CAPITAL.items():
        out.append(dict(prompt=f"Fact: the capital of {country} is", answer=f" {cap}", group=f"ent:{country}"))
    for country, lang in COUNTRY_LANGUAGE.items():
        out.append(dict(prompt=f"Fact: the official language of {country} is", answer=f" {lang}",
                        group=f"ent:{country}"))
    return out


def _add(rng):
    out = []
    pairs = [(a, b) for a in range(10, 100) for b in range(10, 100)]
    rng.shuffle(pairs)
    for a, b in pairs[:2000]:
        out.append(dict(prompt=f"Calc: {a}+{b}=", answer=str(a + b), group=f"a{a // 10}b{b // 10}"))
    return out


def _antonym():
    out = []
    for gi, triple in enumerate(ANTONYMS):
        for lang, (w, a) in zip(("en", "fr", "zh"), triple):
            out.append(dict(prompt=ANTONYM_TEMPLATES[lang].format(w=w), answer=a, group=f"concept:{gi}",
                            lang=lang))
    return out


def _ioi(rng):
    out = []
    for ti, t in enumerate(IOI_TEMPLATES):
        for _ in range(120):
            A, B = rng.sample(NAMES, 2)
            P, O = rng.choice(PLACES), rng.choice(OBJECTS)
            out.append(dict(prompt=t.format(A=A, B=B, P=P, O=O), answer=f" {A}", group=f"tmpl:{ti}:{A}"))
    return out


def _acronym(rng):
    out = []
    for _ in range(600):
        ws = rng.sample(ACRO_WORDS, 4)
        if len({w[0] for w in ws}) < 2:
            continue
        given = "".join(w[0] for w in ws[:3])
        out.append(dict(prompt=f"The {' '.join(ws)} ({given}", answer=ws[3][0], group=f"last:{ws[3]}"))
    return out


def generate_prompts(cfg: dict) -> list[dict]:
    rng = random.Random(cfg.get("seed", 0))
    gens = dict(twohop=_twohop, singlehop=_singlehop, add=lambda: _add(rng), antonym=_antonym,
                ioi=lambda: _ioi(rng), acronym=lambda: _acronym(rng))
    tasks = list(cfg["tasks"]) + [t for t in cfg.get("extra_tasks", []) if t not in cfg["tasks"]]
    out = []
    for task in tasks:
        items = gens[task]()
        # dedupe on prompt text, then sample
        seen, uniq = set(), []
        for it in items:
            if it["prompt"] not in seen:
                seen.add(it["prompt"])
                uniq.append(it)
        rng.shuffle(uniq)
        if task == "antonym":  # keep languages balanced
            by_lang = {}
            for it in uniq:
                by_lang.setdefault(it["lang"], []).append(it)
            per = max(1, cfg["n_behavior_per_task"] // len(by_lang))
            uniq = [it for lang in sorted(by_lang) for it in by_lang[lang][:per]]
        uniq = uniq[: cfg["n_behavior_per_task"]]
        for i, it in enumerate(uniq):
            it.setdefault("lang", "en")
            it["task"] = task
            it["id"] = f"{task}-{i:04d}"
            out.append(it)
    return out


def save_prompts(prompts: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def load_prompts(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
