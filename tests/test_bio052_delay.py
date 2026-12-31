import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from bio052_delay import compare, CONDITIONS, PREFIX, LEAD, TAIL, GAPS
from bio052_center_check import pair_scores


def test_pairing_and_lengths():
    assert len(PREFIX[0]) == len(PREFIX[1])
    assert len(LEAD[1])-len(LEAD[0]) == 4
    assert min(map(len,TAIL)) >= max(GAPS)
    for i,c in enumerate(CONDITIONS):
        for bit,mask in enumerate((4,2,1)):
            assert [j for j in range(3) if c[j]!=CONDITIONS[i^mask][j]] == [bit]


def test_known_codes_silence_and_ties():
    shape = (8,8,7,8)
    names = np.broadcast_to(np.eye(8)[None,:,None,:],shape)
    assert compare(names)['all']['index'] == [1.]*7
    assert compare(names)['all']['accuracy'] == [1.]*7
    blank = compare(np.zeros(shape))
    assert blank['silent'] == [64]*7
    assert blank['all']['accuracy'] == [.125]*7
    templates = np.broadcast_to(np.eye(8)[:,None,None,:],shape)
    assert compare(templates)['all']['index'] == [-1.]*7
    assert compare(templates)['all']['accuracy'] == [.125]*7
    split = names.copy()
    split[1::2] = split[1::2,::-1]
    assert compare(split)['suffix']['accuracy'] == [0.]*7
    assert compare(split)['prefix']['accuracy'] == [1.]*7
    assert np.all(pair_scores(names,7) == 1.)
    # Of 28 candidate pairs, four reverse pairs lose. The other 24 tie.
    assert np.allclose(pair_scores(split,1), 12/28)
    assert np.all(pair_scores(templates,7) == .5)
