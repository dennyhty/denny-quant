"""偷看抽查（B 80 個幣）：用存下的樣本重建 A 的特徵，跑 real_checks。"""
from concurrent.futures import ProcessPoolExecutor
from research import shortterm_1r as m, shortterm_1r_m3 as m3
members = {"A": m.read_pool(), "B": m.read_pool(m3.LOW)}
with ProcessPoolExecutor(2) as ex:
    fa = m3.build("A", members["A"], ex)
    fb = m3.build("B", members["B"], ex, ref=fa)
m3.assert_outside_top30(fb, members["A"])
for line in m3.real_checks(fa, members["A"], members["B"], fb):
    print(line, flush=True)
