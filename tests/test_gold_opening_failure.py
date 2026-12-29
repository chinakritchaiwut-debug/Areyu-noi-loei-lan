from tradingagents.gold_opening_failure import failure


def test_one_sided_only():
    assert failure(20,10,[15,21,13,18,1])==(-1,21)
    assert failure(20,10,[15,17,8,12,1])==(1,8)
    assert failure(20,10,[15,21,8,17,1])==(0,None)
    assert failure(20,10,[15,22,13,21,1])==(0,None)
