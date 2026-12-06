"""Deterministic synthetic sample datasets (no real people or real feedback)."""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

# Each dataset: topic -> {"pos": [...], "neg": [...], "neu": [...]} phrase banks.
_EMPLOYEE = {
    "Leadership": {
        "pos": ["My manager is supportive and gives clear direction",
                "Leadership communicates the strategy very well",
                "My supervisor is excellent and always available"],
        "neg": ["Senior leaders rarely explain their decisions",
                "My manager micromanages every small task",
                "Leadership does not listen to frontline staff"],
        "neu": ["I meet with my manager every two weeks",
                "Leadership sends a monthly update email"]},
    "Workload": {
        "pos": ["The workload is manageable and well balanced",
                "Deadlines are realistic for our team"],
        "neg": ["The workload is overwhelming and we are understaffed",
                "I regularly work late to finish my tasks",
                "There is too much overtime and burnout is common"],
        "neu": ["Workload varies by season", "We track tasks in a shared board"]},
    "Compensation": {
        "pos": ["The salary is competitive and benefits are great",
                "I appreciate the annual bonus program"],
        "neg": ["The salary could be better compared to the market",
                "Pay raises do not keep up with inflation",
                "Benefits are poor for families"],
        "neu": ["Salary reviews happen once a year"]},
    "Career growth": {
        "pos": ["There are many opportunities to learn and grow",
                "I received a promotion after a clear review process"],
        "neg": ["There is no clear career path here",
                "Promotions feel political and unfair"],
        "neu": ["We have an internal job board"]},
    "Culture": {
        "pos": ["My colleagues are friendly and collaborative",
                "I feel respected and included on my team"],
        "neg": ["There is a lack of trust between departments",
                "I do not feel included in team decisions"],
        "neu": ["We have a team lunch once a month"]},
    "Remote work": {
        "pos": ["Flexible remote work helps my work life balance",
                "Hybrid schedule is great"],
        "neg": ["The return to office policy is frustrating",
                "Remote tools are slow and unreliable"],
        "neu": ["I work from home two days a week"]},
}

_EXIT = {
    "Compensation": {"pos": ["The pay was fair for my role"],
                     "neg": ["I am leaving for a much better salary elsewhere",
                             "Compensation was below market for years"],
                     "neu": ["My new offer includes a similar salary"]},
    "Management": {"pos": ["My manager was a great mentor"],
                   "neg": ["My manager never gave feedback or recognition",
                           "Poor management was the main reason I left"],
                   "neu": ["I had three managers in two years"]},
    "Career growth": {"pos": ["I learned a lot during my time here"],
                      "neg": ["I saw no path to promotion",
                              "Training opportunities were very limited"],
                      "neu": ["I am moving into a different field"]},
    "Relocation": {"pos": ["I loved the office location"],
                   "neg": ["The commute became impossible"],
                   "neu": ["My family is relocating to another city",
                           "I am moving abroad for personal reasons"]},
    "Workload": {"pos": ["The pace was reasonable most of the time"],
                 "neg": ["Constant overtime led to burnout",
                         "The workload was unsustainable"],
                 "neu": ["My role changed a lot in the last year"]},
}

_CUSTOMER = {
    "Delivery": {"pos": ["Delivery was fast and the package arrived early",
                         "Shipping was quick and tracking was accurate"],
                 "neg": ["My order arrived two weeks late",
                         "The package was damaged on arrival"],
                 "neu": ["The order was shipped by standard mail"]},
    "Customer service": {"pos": ["The support agent was friendly and solved my issue",
                                 "Customer service responded within minutes"],
                         "neg": ["I waited an hour on hold and nobody helped",
                                 "Support was rude and unhelpful"],
                         "neu": ["I contacted support by chat"]},
    "Price": {"pos": ["Great value for the price"],
              "neg": ["The price is too expensive for what you get",
                      "Hidden fees at checkout were disappointing"],
              "neu": ["Prices are similar to other stores"]},
    "Website": {"pos": ["The website is easy to navigate"],
                "neg": ["The checkout page kept crashing",
                        "The app is slow and confusing"],
                "neu": ["I placed the order on the mobile app"]},
    "Quality": {"pos": ["The product quality is excellent"],
                "neg": ["The quality was poor and it broke quickly"],
                "neu": ["The product matches the description"]},
}

_PRODUCT = {
    "Battery": {"pos": ["Battery life is amazing and lasts two days"],
                "neg": ["The battery drains very fast", "Battery overheats while charging"],
                "neu": ["The battery takes about two hours to charge"]},
    "Camera": {"pos": ["The camera takes stunning photos", "Night mode is fantastic"],
               "neg": ["Photos are blurry in low light"],
               "neu": ["It has three rear cameras"]},
    "Screen": {"pos": ["The screen is bright and sharp"],
               "neg": ["The screen scratches too easily"],
               "neu": ["The display is six inches"]},
    "Performance": {"pos": ["It runs every app smoothly and fast"],
                    "neg": ["It lags and freezes constantly", "Apps crash after the update"],
                    "neu": ["It comes with the latest processor"]},
    "Price": {"pos": ["Worth every penny"],
              "neg": ["Way too expensive for these features"],
              "neu": ["I bought it during a sale"]},
}

_SUGGESTIONS = {
    "Tools": {"pos": ["The new laptops were a great improvement"],
              "neg": ["Please replace the outdated software we use"],
              "neu": ["We could add a shared calendar tool"]},
    "Wellbeing": {"pos": ["The wellness program is great, please keep it"],
                  "neg": ["We need better mental health support"],
                  "neu": ["Consider adding a quiet room"]},
    "Communication": {"pos": ["Town halls are very helpful"],
                      "neg": ["Important news is shared too late"],
                      "neu": ["A weekly newsletter could help"]},
    "Facilities": {"pos": ["The new cafeteria is excellent"],
                   "neg": ["The parking situation is terrible"],
                   "neu": ["Add more bike racks near the entrance"]},
    "Process": {"pos": ["The new expense process is much faster"],
                "neg": ["Approvals take too many steps"],
                "neu": ["Automate the vacation request form"]},
}

_TRAINING = {
    "Instructor": {"pos": ["The instructor was knowledgeable and engaging"],
                   "neg": ["The trainer read slides and did not answer questions"],
                   "neu": ["The instructor was from an external vendor"]},
    "Content": {"pos": ["The content was practical and relevant to my job"],
                "neg": ["The material was outdated and too basic"],
                "neu": ["The course covered five modules"]},
    "Format": {"pos": ["The hands-on exercises were the best part"],
               "neg": ["The online platform kept disconnecting"],
               "neu": ["The session was delivered virtually"]},
    "Duration": {"pos": ["The length was just right"],
                 "neg": ["The course was far too long", "Not enough time for questions"],
                 "neu": ["It lasted two days"]},
}

_SPANISH = {
    "Liderazgo": {"pos": ["Mi jefe es excelente y muy accesible",
                          "La dirección comunica muy bien la estrategia"],
                  "neg": ["Mi supervisor no escucha nuestras ideas",
                          "Los directivos nunca explican sus decisiones"],
                  "neu": ["Tengo reuniones con mi jefe cada semana"]},
    "Salario": {"pos": ["El salario es competitivo y los beneficios son buenos"],
                "neg": ["El salario es muy bajo para el trabajo que hacemos",
                        "No hay aumentos desde hace años"],
                "neu": ["La revisión salarial es anual"]},
    "Carga de trabajo": {"pos": ["La carga de trabajo es razonable"],
                         "neg": ["La carga de trabajo es agotadora y no hay suficiente personal",
                                 "Trabajo horas extra casi todos los días"],
                         "neu": ["La carga de trabajo cambia según la temporada"]},
    "Ambiente": {"pos": ["Mis compañeros son amables y colaboradores"],
                 "neg": ["No me siento valorado en mi equipo"],
                 "neu": ["Somos un equipo de diez personas"]},
}

_CONNECTORS_EN = [", but ", ". However, ", ", although "]
_CONNECTORS_ES = [", pero ", ". Sin embargo, ", ", aunque "]
_INTENSIFIERS_EN = ["In my opinion, ", "Overall, ", "", "", "", "I think "]
_INTENSIFIERS_ES = ["En mi opinión, ", "En general, ", "", "", ""]

DATASETS = {
    "Employee engagement survey": dict(bank=_EMPLOYEE, n=600, lang="en",
                                       groups={"Department": ["Sales", "Engineering", "Operations", "HR", "Finance"],
                                               "Region": ["North", "South", "East", "West"],
                                               "Tenure": ["<1 year", "1-3 years", "3-5 years", "5+ years"]}),
    "Exit interview comments": dict(bank=_EXIT, n=250, lang="en",
                                    groups={"Department": ["Sales", "Engineering", "Operations", "Support"],
                                            "Exit type": ["Voluntary", "Involuntary", "Retirement"]}),
    "Customer satisfaction feedback": dict(bank=_CUSTOMER, n=500, lang="en",
                                           groups={"Channel": ["Web", "Mobile app", "Store"],
                                                   "Customer segment": ["New", "Returning", "VIP"]}),
    "Product reviews": dict(bank=_PRODUCT, n=400, lang="en",
                            groups={"Product model": ["Model A", "Model B", "Model C"],
                                    "Star rating": ["1", "2", "3", "4", "5"]}),
    "Employee suggestions": dict(bank=_SUGGESTIONS, n=200, lang="en",
                                 groups={"Location": ["HQ", "Plant 1", "Plant 2", "Remote"]}),
    "Training evaluation feedback": dict(bank=_TRAINING, n=300, lang="en",
                                         groups={"Course": ["Leadership 101", "Data Literacy", "Safety", "Sales Skills"],
                                                 "Delivery": ["In person", "Virtual"]}),
    "Mixed English and Spanish responses": dict(bank={**_EMPLOYEE, **_SPANISH}, n=500, lang="mixed",
                                                groups={"Country": ["USA", "Mexico", "Spain", "Colombia"],
                                                        "Department": ["Sales", "Operations", "IT"]}),
}


def _sentence(rng: np.random.Generator, bank: dict, topic: str, sentiment: str, es: bool) -> str:
    phrases = bank[topic][sentiment] or bank[topic]["neu"]
    return phrases[rng.integers(len(phrases))]


def generate(name: str, seed: int = 42) -> pd.DataFrame:
    """Build a synthetic dataset. Same name+seed -> same rows."""
    spec = DATASETS[name]
    rng = np.random.default_rng(seed)
    bank: dict = spec["bank"]
    topics = list(bank)
    spanish_topics = set(_SPANISH)
    rows = []
    start = pd.Timestamp("2025-01-01")
    for i in range(spec["n"]):
        topic = topics[rng.integers(len(topics))]
        es = topic in spanish_topics
        # Groups get different sentiment tendencies so breakdowns are interesting.
        group_vals = {g: vals[rng.integers(len(vals))] for g, vals in spec["groups"].items()}
        bias = (zlib.crc32("|".join(group_vals.values()).encode()) % 3 - 1) * 0.1
        r = rng.random() + bias
        sentiment = "neg" if r < 0.40 else ("neu" if r < 0.55 else "pos")
        text = _sentence(rng, bank, topic, sentiment, es)
        intens = _INTENSIFIERS_ES if es else _INTENSIFIERS_EN
        prefix = intens[rng.integers(len(intens))]
        if prefix and not text.startswith("I "):
            text = text[0].lower() + text[1:]
        text = prefix + text
        text = text[0].upper() + text[1:]
        # ~25% of responses mention a second topic (multi-topic / mixed sentiment).
        if rng.random() < 0.25:
            pool = [t for t in topics if t != topic and ((t in spanish_topics) == es)]
            if pool:
                t2 = pool[rng.integers(len(pool))]
                s2 = "pos" if sentiment == "neg" else "neg"
                conns = _CONNECTORS_ES if es else _CONNECTORS_EN
                second = _sentence(rng, bank, t2, s2, es)
                second = second if second.startswith("I ") else second[0].lower() + second[1:]
                text = text + conns[rng.integers(len(conns))] + second
        if rng.random() < 0.15:
            text += "!" if sentiment != "neu" else "."
        else:
            text += "."
        date = start + pd.Timedelta(days=int(rng.integers(0, 365)))
        rows.append({"response_id": f"R{i + 1:05d}", "response": text, "date": date.date(),
                     **group_vals})
    df = pd.DataFrame(rows)
    # Data-quality edge cases for demonstration: blanks and exact duplicates.
    n = len(df)
    blank_idx = rng.choice(n, size=max(2, n // 100), replace=False)
    df.loc[blank_idx, "response"] = rng.choice(["", "  ", None, "n/a"], size=len(blank_idx))
    dup_src = rng.choice(n, size=max(2, n // 50), replace=False)
    dups = df.loc[dup_src].copy()
    dups["response_id"] = [f"D{j + 1:05d}" for j in range(len(dups))]
    df = pd.concat([df, dups], ignore_index=True)
    return df


def list_datasets() -> list[str]:
    return list(DATASETS)
