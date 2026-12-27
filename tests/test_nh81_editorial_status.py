"""Editorial guards for the preserved v3 manuscripts and measured units."""

from __future__ import annotations

import re
from pathlib import Path


PAPERS = (
    (
        Path("docs/papers/spikingkiki-v3-draft.md"),
        (
            "### 6.4 Energy Estimation",
            "### 7.3 SNN Energy Comparison",
            "### 8.3 Energy Model Limitations",
            "## 9. Conclusion",
        ),
    ),
    (
        Path("docs/papers/spikingkiki-v3-final.md"),
        (
            "### 6.4 Energy Estimation",
            "### 7.3 SNN Energy Comparison",
            "### 8.3 Energy Model Limitations",
            "## 9. Conclusion",
        ),
    ),
    (
        Path("docs/papers/spikingkiki-v3-final-fr.md"),
        (
            "### 6.4 Estimation energetique",
            "### 7.3 Comparaison energetique SNN",
            "### 8.3 Limites du modele energetique",
            "## 9. Conclusion",
        ),
    ),
)


def test_historical_energy_claims_are_marked_without_deleting_source_text() -> None:
    for path, headings in PAPERS:
        text = path.read_text()
        first_section = min(
            position
            for heading in ("## Abstract", "## Resume")
            if (position := text.find(heading)) >= 0
        )
        notice = text[:first_section]
        assert "2026-12-27" in notice
        assert "historique" in notice.lower() or "historical" in notice.lower()
        assert "NH-81" in notice
        assert "40 %" in notice or "40%" in notice
        assert "not 60%" in notice or "pas 60 %" in notice

        for heading in (*headings, "## Appendix B: Energy Benchmark CLI"):
            assert heading in text
            section_start = text.index(heading) + len(heading)
            next_heading = re.search(r"(?m)^#{1,6} ", text[section_start:])
            section_end = (
                section_start + next_heading.start()
                if next_heading
                else len(text)
            )
            section_notice = text[section_start:section_end]
            assert "2026-12-27" in section_notice
            assert "withdrawn" in section_notice.lower() or "retir" in section_notice.lower()

        # Preserve exact abstract text as auditable history while the dated
        # notice records its arithmetic correction.
        assert "Energy-Efficient Expert Routing" in text
        abstract_heading = "## Resume" if "## Resume" in text else "## Abstract"
        abstract_start = text.index(abstract_heading) + len(abstract_heading)
        abstract_end = text.find("\n## ", abstract_start)
        abstract = text[abstract_start : abstract_end if abstract_end >= 0 else None]
        assert "0.34x" in abstract
        if abstract_heading == "## Resume":
            assert "atteint une reduction de 60 % des operations totales." in abstract
        else:
            assert "achieves a 60% reduction in total operations." in abstract


def test_readme_uses_generation_as_the_energy_unit() -> None:
    readme = Path("README.md").read_text()

    assert "Per 256-token generation" in readme
    assert "For 256-token generation windows" not in readme
    assert "interval spans zero" in readme
    assert "do not establish a positive penalty" in readme


def test_errata_explains_operation_ratio_and_sample_limit() -> None:
    errata = Path("docs/ERRATA.md").read_text()

    assert "0.30 × 4 / 2 = 0.6" in errata
    assert "40% below" in errata
    assert "not a 60% reduction" in errata
    assert "do not establish a positive population-level" in errata
