from src.rules import has_helmet


def test_helmet_is_associated_with_person_head_area():
    person = (100, 100, 200, 400)
    helmet = (125, 110, 175, 160)
    assert has_helmet(person, [helmet])


def test_helmet_outside_person_head_area_is_rejected():
    person = (100, 100, 200, 400)
    helmet = (125, 300, 175, 350)
    assert not has_helmet(person, [helmet])
