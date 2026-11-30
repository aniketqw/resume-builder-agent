"""Tests for the opt-in scoring fixes. No network, no embedding model."""
from rba.ats import improved
from rba.ats.lexical import bm25_similarity, tokenize
from rba.ats.corpus import background_corpus
from rba.resume.document import Bullet, Entry, ResumeDoc, Section

JD = ("We need a Python engineer with AWS and Docker experience. "
      "You will design and maintain data pipelines.")


def _doc(*texts):
    return ResumeDoc(sections=[Section("Resume", entries=[
        Entry(title="e", bullets=[Bullet(t) for t in texts])])])


def test_defaults_are_off():
    f = improved.Fixes()
    assert not any([f.validity_guard, f.capped_lexical, f.stuffing_guard, f.llm_skills])
    r = improved.Fixes.recommended()
    assert all([r.validity_guard, r.capped_lexical, r.stuffing_guard, r.llm_skills])


def test_default_modules_do_not_import_improved_at_module_level():
    import importlib
    for name in ("rba.ats.fusion", "rba.ats.score"):
        src = open(importlib.import_module(name).__file__).read()
        assert "improved" not in src, f"{name} must not depend on the opt-in module"
    # batch / attribution hook in lazily (inside functions) and only act under the switch
    for name in ("rba.ats.batch", "rba.resume.attribution"):
        src = open(importlib.import_module(name).__file__).read()
        assert "\nfrom . import improved" not in src and "\nfrom ..ats import improved" not in src


def test_default_scoring_unchanged_and_switch_routes_to_improved(monkeypatch):
    from rba.resume.attribution import _score_from_parts
    args = (None, "sales manager retail operations customer service regions team " * 3,
            JD, ["python"], ["python"], [], list(background_corpus())[:50])
    monkeypatch.delenv("RBA_SCORER", raising=False)
    base = _score_from_parts(*args)
    assert not improved.improved_enabled()
    monkeypatch.setenv("RBA_SCORER", "improved")
    monkeypatch.setenv("RBA_SKILLS_MODE", "cache")
    assert improved.improved_enabled()
    monkeypatch.setattr(improved, "score_parts", lambda *a: (-1.0, {}))
    assert _score_from_parts(*args) == (-1.0, {})        # routed to the improved path
    monkeypatch.undo()
    monkeypatch.setenv("RBA_SCORER", "improved")
    monkeypatch.setenv("RBA_SKILLS_MODE", "cache")
    short = _score_from_parts(None, "too short", JD, [], [], [], [])
    assert short == (0.0, {})                            # validity guard
    monkeypatch.delenv("RBA_SCORER")
    assert _score_from_parts(*args) == base              # switch is reversible


def test_prepare_doc_only_active_when_enabled(monkeypatch):
    doc = _doc("Built data pipelines in Python and deployed them on AWS for the team",
               "python engineer aws docker pipelines data design maintain experience need")
    monkeypatch.delenv("RBA_SCORER", raising=False)
    assert improved.prepare_doc(doc, JD) is doc
    monkeypatch.setenv("RBA_SCORER", "improved")
    out = improved.prepare_doc(doc, JD)
    assert [b.enabled for b in out.all_bullets()] == [True, False]


def test_stuffed_line_flagged_real_sentence_not():
    terms = set(tokenize(JD))
    assert improved.looks_stuffed("python engineer aws docker pipelines data design maintain experience need", terms)
    assert not improved.looks_stuffed("Built and maintained data pipelines in Python on AWS for the finance team", terms)
    assert not improved.looks_stuffed("Python AWS", terms)          # too short to judge


def test_drop_stuffed_copies_and_disables():
    doc = _doc("Built data pipelines in Python and deployed them on AWS for the team",
               "python engineer aws docker pipelines data design maintain experience need")
    out, removed = improved.drop_stuffed(doc, JD)
    assert removed == 1
    assert [b.enabled for b in out.all_bullets()] == [True, False]
    assert all(b.enabled for b in doc.all_bullets())               # original untouched


def test_capped_bm25_does_not_reward_made_up_words():
    gib = "Zerbits flibberwock snazzled wibberwonks drimbly squoil ignups crangled thoppo riffle"
    resume = "Sales manager with experience in retail operations and customer service across regions"
    capped = improved.bm25_capped(resume + " " + gib, gib)
    assert 0.0 <= capped <= 1.0
    assert improved.bm25_capped(resume, JD) <= 1.0
    assert improved.bm25_capped("", JD) == 0.0


def test_skills_from_llm_counts_only_evidenced_skills():
    fake = lambda jd: {"required": ["Python", "Docker"], "preferred": ["Kubernetes"]}
    full = improved.skills_from_llm("Built Python services in Docker containers", JD, extract=fake)
    part = improved.skills_from_llm("Built Python services", JD, extract=fake)
    none = improved.skills_from_llm("Managed a retail store", JD, extract=fake)
    assert full > part > none == 0.0
    assert improved.skills_from_llm("anything", JD, extract=lambda jd: None) is None
    assert improved.skills_from_llm("anything", JD, extract=lambda jd: {"required": [], "preferred": []}) is None


def test_parse_skill_json_tolerates_fences_and_junk():
    p = improved._parse_skill_json('```json\n{"required": ["A b", 3, "x"], "preferred": ["Go"]}\n```')
    assert p == {"required": ["A b"], "preferred": ["Go"]}
    assert improved._parse_skill_json("no json here") is None


def test_fuse_redistributes_missing_channels():
    raw, used = improved.fuse({"dense": 0.8, "lexical": 0.4, "skills": None})
    assert abs(raw - (0.5 * 0.8 + 0.2 * 0.4) / 0.7) < 1e-9 and "skills" not in used
    assert improved.fuse({"dense": None})[0] == 0.0
    raw2, _ = improved.fuse({"dense": 1.0, "lexical": 0.0}, {"dense": 0.5, "lexical": 0.5})
    assert raw2 == 0.5


def test_isotonic_is_monotone_and_clamped():
    t = improved.fit_isotonic([0.1, 0.2, 0.3, 0.4], [10, 30, 20, 50])
    ys = [improved.calibrate(x, t) for x in (0.0, 0.15, 0.25, 0.3, 0.35, 0.9)]
    assert ys == sorted(ys)
    assert improved.calibrate(0.0, t) == 10 and improved.calibrate(0.9, t) == 50
    assert abs(improved.calibrate(0.25, t) - 25) < 1e-9        # 30 and 20 pooled


def test_alias_fallback_gives_skills_channel_when_llm_has_none(monkeypatch):
    monkeypatch.setenv("RBA_SCORER", "improved")
    monkeypatch.setenv("RBA_SKILLS_MODE", "cache")          # unseen JD -> no LLM skills
    resume = "Built Python data pipelines on AWS and maintained Docker images for the data team"
    jd = JD + " Kubernetes experience is a plus for this role at our company today."
    monkeypatch.setenv("RBA_SKILLS_FALLBACK", "off")
    _, off = improved.score_parts(None, resume, jd, ["python", "aws", "docker"], [], [])
    monkeypatch.delenv("RBA_SKILLS_FALLBACK")
    _, on = improved.score_parts(None, resume, jd, ["python", "aws", "docker"], [], [])
    assert "skills" not in off and 0.0 < on["skills"] < 1.0


def test_specificity_off_by_default_and_switchable(monkeypatch):
    monkeypatch.delenv("RBA_SCORER", raising=False)
    assert not improved.specificity_enabled()
    monkeypatch.setenv("RBA_SCORER", "improved")
    assert improved.specificity_enabled()
    monkeypatch.setenv("RBA_SPECIFICITY", "off")
    assert not improved.specificity_enabled()


def test_distractors_are_deterministic_and_unrelated():
    jd = "We need a Python data engineer with AWS and Docker to build data pipelines."
    a, b = improved.distractor_jds(jd), improved.distractor_jds(jd)
    assert a == b and len(a) == improved.SPEC_K
    mine = set(tokenize(jd))
    assert all(len(mine & set(tokenize(d))) / len(mine | set(tokenize(d))) <= 0.35 for d in a)


def test_scorer_switch_can_live_in_dotenv(tmp_path, monkeypatch):
    """RBA_SCORER in .env is honoured: Config.load (run at server start) reads it."""
    import shutil

    from rba.config import Config
    shutil.copy(Config.load().path, tmp_path / "config.yaml")
    (tmp_path / ".env").write_text("RBA_SCORER=improved\n")
    monkeypatch.setenv("RBA_ROOT", str(tmp_path))
    # register a restore point first: load_dotenv writes os.environ directly
    monkeypatch.setenv("RBA_SCORER", "x")
    monkeypatch.delenv("RBA_SCORER")
    assert not improved.improved_enabled()
    Config.load()
    assert improved.improved_enabled()
