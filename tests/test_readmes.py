"""README.md (Portuguese) and README.en.md: every number from a fact, the mandatory statements kept."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src import claims

ROOT = Path(__file__).resolve().parents[1]
READMES = {"pt": ROOT / "README.md", "en": ROOT / "README.en.md"}


@pytest.fixture(scope="module", params=["pt", "en"])
def readme(request) -> tuple[str, str, dict[str, str]]:
    lang = request.param
    return lang, READMES[lang].read_text(encoding="utf-8"), claims.facts(lang)


def test_every_number_in_the_readme_comes_from_a_fact(readme):
    lang, text, facts = readme
    assert claims.numbers_not_from_facts(text, facts) == [], lang


REQUIRED = [
    "hw_none_median_p_optimum",
    "hw_dd_median_p_optimum",
    "uniform_p_optimum",
    "hw_job_none",
    "hw_job_dd",
    "hw_backend",
    "hw_date",
    "shots",
    "hw_two_qubit_gates",
    "hw_depth_range",
    "mae_chosen",
    "mae_registered",
    "mae_linear",
    "ba_registered",
    "greedy_hit_rate",
    "edd_miss_rate",
    "ideal_median_p_optimum",
    "ideal_median_p_feasible",
    "ideal_uniform_p_feasible",
]


@pytest.mark.parametrize("name", REQUIRED)
def test_the_readme_states_the_key_number(readme, name):
    lang, text, facts = readme
    assert facts[name] in text, (lang, name)


PHRASES = {
    "pt": [
        "A IA prevê. O quântico ainda não decide, e eu medi por quê.",
        "Desenvolvido com apoio de assistentes de IA; problema, decisões e revisão do autor.",
        "curso de Inteligência Artificial da FIAP",
        "Qiskit Fall Fest",
        "Fábrica Exemplo",
        "nunca acusa atraso",
        "Nenhuma vantagem quântica",
        "Como este projeto foi gerido",
        "Como executar",
        "sua própria",
        "docs/claims.md",
        "[MIT](LICENSE)",
    ],
    "en": [
        "AI predicts. Quantum doesn't decide yet, and I measured why.",
        "Built with the help of AI assistants; problem framing, decisions and review by the author.",
        "FIAP Artificial Intelligence course",
        "Qiskit Fall Fest",
        "Example Factory",
        "never flags a delay",
        "No quantum advantage",
        "How this project was managed",
        "How to run",
        "your own",
        "docs/claims.md",
        "[MIT](LICENSE)",
    ],
}


def test_the_readme_keeps_the_mandatory_statements(readme):
    lang, text, _ = readme
    for phrase in PHRASES[lang]:
        assert phrase in text, (lang, phrase)


def test_the_balanced_accuracy_of_the_registered_lead_time_comes_with_its_reason(readme):
    # 0.50 alone would read as a weak reference; it is 0.50 because it never flags a delay.
    lang, text, facts = readme
    paragraph = next(p for p in text.split("\n\n") if facts["ba_registered"] in p)
    assert ("nunca acusa atraso" if lang == "pt" else "never flags a delay") in paragraph


def test_the_greedy_rule_is_always_next_to_the_earliest_due_date_rule(readme):
    lang, text, facts = readme
    paragraph = next(p for p in text.split("\n\n") if facts["greedy_hit_rate"] in p)
    assert facts["edd_miss_rate"] in paragraph


@pytest.mark.parametrize(
    "phrase", ["muito melhor", "much better", "vantagem quântica demonstrada", "quantum advantage shown", "sucesso"]
)
def test_the_readme_avoids_overclaims(readme, phrase):
    lang, text, _ = readme
    if phrase == "sucesso":
        # The word for success only as "success criterion" or as the qualified name of the
        # pre-registered row: a partial success by the rule is never told as a success.
        word, allowed = {
            "pt": ("sucesso", r"critérios? de sucesso|sucesso parcial \(indistinguível do acaso\)"),
            "en": ("success", r"success criteri(?:on|a)|partial success \(indistinguishable from chance\)"),
        }[lang]
        assert word not in re.sub(allowed, "", text).lower(), lang
        return
    assert phrase not in text.lower(), (lang, phrase)


# A sentence glued to the previous one by a comma: ", A simple rule ..." instead of ". A simple rule ...".
SENTENCE_AFTER_COMMA = {
    "en": re.compile(r", (?:A|An|The|It|This|That|These|On|In|Each|Every) [a-z]"),
    "pt": re.compile(r", (?:Um|Uma|O|A|Os|As|Isso|Cada|Na|Nas|No|Nos) [a-zà-ú]"),
}


@pytest.mark.parametrize(("readme", "lang"), [("README.md", "pt"), ("README.en.md", "en")])
def test_no_sentence_starts_after_a_comma(readme, lang):
    text = (ROOT / readme).read_text(encoding="utf-8")
    assert SENTENCE_AFTER_COMMA[lang].findall(text) == []
