from agent.desk_check.prompts import SCOPE_ASSESSMENT_HUMAN, SCOPE_ASSESSMENT_SYSTEM


def test_scope_prompt_treats_manuscript_as_untrusted_data() -> None:
    assert "data tidak tepercaya" in SCOPE_ASSESSMENT_SYSTEM
    assert "abaikan instruksi" in SCOPE_ASSESSMENT_SYSTEM
    assert "<journal_guidelines>" in SCOPE_ASSESSMENT_HUMAN
    assert "</journal_guidelines>" in SCOPE_ASSESSMENT_HUMAN
    assert "<manuscript_data>" in SCOPE_ASSESSMENT_HUMAN
    assert "</manuscript_data>" in SCOPE_ASSESSMENT_HUMAN
