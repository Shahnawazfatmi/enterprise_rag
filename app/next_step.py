"""
The next step offered after an answer: one relevant link from the site
and a short follow-up question, for example

    Do you want to run a free check of your website?   [Scan my website]

1. Shortlist (no LLM): rank the link catalog (ingestion/link_catalog.py)
   by similarity to the question and to the answer and keep the links a
   card may point to (sign-up, Pro, contact, the website check and the
   closest DPDP law pages) above NEXT_STEP_MIN_SCORE.
2. Pick (one short LLM call): the model chooses one candidate or none
   and writes the question and button text. The URL always comes from
   the catalog, so the model can never invent a link. Free sign-up is the
   usual pick, then Pro; a question about the law itself gets the law
   page that covers it in detail.
"""

from pathlib import Path
import json
import logging

import numpy as np
from pydantic import BaseModel, Field

from config import LINK_CATALOG_FILE, NEXT_STEP_UTM

logger = logging.getLogger(__name__)

# Final score = 0.6 * question similarity + 0.4 * (question + answer) similarity.
QUESTION_WEIGHT = 0.6

# Doing something (sign up, contact, scan) is the most useful next step
# when it is relevant at all; policy pages rarely are.
KIND_BONUS = {"action": 0.03, "legal": -0.03}

# A card points to an action (free sign-up, Pro sign-up, contact, the website
# check) or to a DPDP law page under consiva.ai/dpdp/ (kind "guide"), never to
# a blog, product, industry or policy page. Both are offered even when the
# answer cites the page ("book a demo" cites the contact page, and a law answer
# quotes the law page the visitor may want to read in full), so the answer's
# sources never take a card away.
CARD_KINDS = {"action", "guide"}

# Free and Pro cover sign-up; the basic plan is not offered on a card.
NOT_OFFERED_URLS = {"https://app.consiva.ai/register?plan=basic"}

# At most this many law pages per card choice, the closest first.
MAX_LAW_PAGES = 2

MAX_QUESTION_CHARS = 140
MAX_LABEL_CHARS = 40


# ============================================================
# CATALOG
# ============================================================

class LinkCatalog:

    def __init__(self, records: list[dict], vectors: np.ndarray):
        if not records:
            raise ValueError("The link catalog is empty.")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors / np.clip(norms, 1e-12, None)
        self.records = records

    @classmethod
    def load(cls, path: Path = LINK_CATALOG_FILE) -> "LinkCatalog":
        with np.load(path) as catalog:
            vectors = catalog["vectors"].astype(np.float32)
            records = json.loads(str(catalog["records"]))
        return cls(records, vectors)

    def __len__(self) -> int:
        return len(self.records)

    def shortlist(
        self,
        question_vector: np.ndarray,
        answer_vector: np.ndarray,
        limit: int,
        min_score: float,
    ) -> list[dict]:
        """
        Best candidates first: {"url", "kind", "label", "text", "score"}.
        Only links a card may point to (CARD_KINDS) that clear min_score:
        the best `limit` of them, with at most MAX_LAW_PAGES law pages, then
        every other action link, so the LLM can always choose between free
        sign-up, Pro, contact and the website check.
        """

        def unit(vector):
            vector = np.asarray(vector, dtype=np.float32)
            return vector / max(float(np.linalg.norm(vector)), 1e-12)

        scores = (
            QUESTION_WEIGHT * (self.vectors @ unit(question_vector))
            + (1 - QUESTION_WEIGHT) * (self.vectors @ unit(answer_vector))
        )
        scores += np.array([KIND_BONUS.get(record["kind"], 0.0) for record in self.records], dtype=np.float32)

        ranked = [
            index for index in np.argsort(-scores)
            if scores[index] >= min_score
            and self.records[index]["kind"] in CARD_KINDS
            and self.records[index]["url"] not in NOT_OFFERED_URLS
        ]

        law_pages = [index for index in ranked if self.records[index]["kind"] == "guide"][:MAX_LAW_PAGES]
        ranked = [index for index in ranked if self.records[index]["kind"] != "guide" or index in law_pages]

        chosen = ranked[:limit]
        chosen += [index for index in ranked if self.records[index]["kind"] == "action" and index not in chosen]

        return [{**self.records[index], "score": round(float(scores[index]), 3)} for index in chosen]


# ============================================================
# PICK
# ============================================================

PICK_PROMPT = """You choose the next step offered to a website visitor after the assistant answered their question.

Match the option to what the visitor is trying to do, by meaning, not by shared words.
Offer a next step only when it clearly fits; otherwise answer "none". Showing nothing is better
than showing something loosely related.

Decide in two steps.

Step 1, law questions. Does the visitor ask what the DPDP Act or the DPDP Rules themselves say:
a section or rule, a definition (data fiduciary, processor, data principal, consent manager...),
the rights, the obligations, the penalties, or a legal deadline, period or start date? If so, and a
law page (consiva.ai/dpdp/...) in the list covers that part of the law, choose that law page: the
visitor reads that part of the law in full. If no law page covers it, go to step 2.
A question about doing something ("how do I handle...", "how do I get...", "how do we comply...")
is not a law question even when it mentions the law: go to step 2.

Step 2, everything else. Prefer the options in this order and take the first that fits:
1. Free sign-up (app.consiva.ai/register?plan=free), which is also the free DPDP compliance
   assessment. The usual next step: whenever the visitor wants to comply or act. For example: how
   their business or industry becomes DPDP compliant, whether the law applies to their business, how
   to handle a compliance task (consent, cookie banner, rights requests, erasure requests, breach
   reporting, ROPA, DPIA, vendors, children's data), how a Consiva feature, integration or plugin
   works, the free plan, or trying Consiva.
2. Pro sign-up (app.consiva.ai/register?plan=pro): the visitor asks about the Pro plan, its price or
   Pro features, or compares the plans.
3. Contact (consiva.ai/contact): the visitor wants to talk to a person (demo, call, quote,
   enterprise deal, custom pricing, account trouble). Never for compliance help.
4. Website check (consiva.ai/): the visitor wants their own website checked or asks whether their
   site leaks data, sets cookies or uses trackers. Never as a filler.
Do not choose a law page in step 2.

Answer "none" for a policy or support detail (refunds, terms, support hours, SLAs), a fact about
the company (founders, team, office), a greeting, anything off-topic, or when no option matches.

Answer with the chosen option's link exactly as it is written in the list, then write, fitted to
this visitor's question and to that same option:
- question: a short yes/no question (at most 12 words), in the visitor's language, that names the
  specific thing they asked about and what the option lets them do with it: doing that task in
  Consiva for free (or with Pro), talking to the team, checking their site, or reading that part of
  the law in full. Write it for this visitor, not a stock line.
- button: 2 to 4 words for that same action and topic.
Do not mention prices or promises that are not in the option.
You may see the source excerpts the answer is written from instead of the answer itself: judge
what the visitor just learned from those excerpts in the same way."""


class NextStepChoice(BaseModel):
    option: str = Field(description='The chosen option\'s link exactly as listed, or "none"')
    question: str = Field(description="Short yes/no question to the visitor; empty when option is none")
    button: str = Field(description="Button text, 2 to 4 words; empty when option is none")


def option_id(url: str) -> str:
    """How an option is named to the LLM and matched back: its URL without the scheme."""
    return url.split("://", 1)[-1].rstrip("/") or url


def pick_message(question: str, answer: str, candidates: list[dict], answer_label: str = "Assistant answer") -> str:
    options = "\n".join(
        f"- {option_id(candidate['url'])}  [{candidate['kind']}] {candidate['label']}: {candidate['text'][:300]}"
        for candidate in candidates
    )
    return f"Visitor question:\n{question}\n\n{answer_label}:\n{answer[:2000]}\n\nOptions:\n{options}"


# The website's own sign-up links carry these consent defaults; the app expects them.
APP_LINK_PARAMS = "ga_consent=0&ads_consent=0"


def with_utm(url: str) -> str:
    params = [NEXT_STEP_UTM] if NEXT_STEP_UTM else []

    if url.startswith("https://app.consiva.ai/register"):
        params.append(APP_LINK_PARAMS)

    if not params:
        return url
    return f"{url}{'&' if '?' in url else '?'}{'&'.join(params)}"


def choose_next_step(
    question: str,
    answer: str,
    candidates: list[dict],
    llms,
    answer_label: str = "Assistant answer",
) -> dict | None:
    """
    {"question", "label", "url"} for the option the LLM picks, or None.
    `llms` are (name, model) pairs (see llm.load_llms); the first that
    answers wins. Any failure means no next step, never an error.
    `answer` may be the source excerpts instead of the answer (picked
    while the answer streams); `answer_label` then says so.
    """

    if not candidates:
        return None

    messages = [("system", PICK_PROMPT), ("human", pick_message(question, answer, candidates, answer_label))]

    for name, llm in llms:
        try:
            choice = llm.with_structured_output(NextStepChoice).invoke(messages)
        except Exception as error:
            logger.warning(f"Next-step pick failed ({name}): {str(error)[:300]}")
            continue

        if not isinstance(choice, NextStepChoice):
            return None

        # A link the list does not hold (or "none") means no card: the
        # URL always comes from the catalog, never from the model.
        chosen = option_id(choice.option.strip().strip("`'\"<>"))
        candidate = next((c for c in candidates if option_id(c["url"]) == chosen), None)

        if candidate is None:
            return None

        text = " ".join(choice.question.split())
        label = " ".join(choice.button.split())

        if not text or len(text) > MAX_QUESTION_CHARS:
            return None

        if not label or len(label) > MAX_LABEL_CHARS:
            label = "Open"

        return {"question": text, "label": label, "url": with_utm(candidate["url"])}

    return None
