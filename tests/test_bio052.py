from scripts.bio052_protocol import NAMES, TRAIN, QUERY, audit, cache, grams, scenes


def test_quartets_and_template_isolation():
    for quartet in scenes():
        a, b, c, d = quartet
        assert a[0] == b[0] and c[0] == d[0]
        assert a[1] == c[1] and b[1] == d[1] and a[1] != b[1]
        assert a[2] == d[2] and b[2] == c[2] and a[2] != b[2]
        assert a[0][2] == c[0][2] and len(a[0][2]) <= 300
        for texts, q, value in quartet:
            name, = [n for n in NAMES if n in q]
            assert sum(value in s for s in texts[:2]) == 1
            for s in texts[:2]:
                assert grams(s.lower()) & grams(q.lower()) <= {name}
    assert not set(TRAIN).intersection(q for pair in QUERY for q in pair)


def test_cache_positive_control_and_audit():
    assert cache(['A dax is fep.'], 'A dax is ', 8) == 'fep.'
    assert cache(['dax is fep.'], 'dax is ', 0) == 'fep.'
    report = audit()
    assert report['groups'] == 256 and len(report['quartet']) == 40
    assert report['strongest'] < .12
