"""Editorial guards for the preserved v3 manuscripts and measured units."""

from __future__ import annotations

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

        for heading in (*headings, "## Appendix B: Energy Benchmark CLI"):
            assert heading in text
            section_start = text.index(heading) + len(heading)
            section_notice = text[section_start : section_start + 260]
            assert "2026-12-27" in section_notice
            assert "withdrawn" in section_notice.lower() or "retir" in section_notice.lower()

        # Preserve distinctive original claims as auditable historical text.
        assert "Energy-Efficient Expert Routing" in text
        assert "energy-saving" in text.lower() or "energie" in text.lower()


def test_readme_uses_generation_as_the_energy_unit() -> None:
    readme = Path("README.md").read_text()

    assert "Per 256-token generation" in readme
    assert "For 256-token generation windows" not in readme
