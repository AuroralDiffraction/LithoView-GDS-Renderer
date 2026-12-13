"""Reference cross sections from KLayout, for comparison with `lithoview section -o x.json`.

usage: python klayout_spans.py file.gds cell y_dbu layers.json > spans.json
Reports merged x intervals (dbu) of every layer in the 1 dbu strip above y. Device
regions are computed here with KLayout booleans, written like the foundry LVS decks.
"""
import json, sys
import klayout.db as kdb

path, cell, y, cfg = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.load(open(sys.argv[4]))
ly = kdb.Layout(); ly.read(path)
top = ly.cell(cell)
strip = kdb.Region(kdb.Box(-2**30, y, 2**30, y + 1))
drawn = {}
for name, gds in cfg['layers'].items():
    r = kdb.Region()
    for g in gds:
        l, d = map(int, g.split('/'))
        i = ly.find_layer(l, d)
        if i is not None:
            r += kdb.Region(top.begin_shapes_rec_touching(i, strip.bbox()))
    drawn[name] = (r & strip).merged()
get = lambda n: drawn.get(n, kdb.Region())
active, poly, nwell, nplus, pplus = map(get, ['active', 'poly', 'nwell', 'nimplant', 'pimplant'])
if cfg['bare_active'] == 'n':
    nplus = nplus + (active - pplus)
pplus = pplus - nplus
tgate, sd = poly & active, active - poly
x0, x1 = cfg['x']
out = {
    'n_sd': (sd & nplus) - nwell, 'p_sd': (sd & pplus) & nwell,
    'n_tap': (sd & nplus) & nwell, 'p_tap': (sd & pplus) - nwell,
    'undoped': sd - nplus - pplus,
    'n_channel': (tgate & nplus) - nwell, 'p_channel': (tgate & pplus) & nwell,
    'mos_cap': tgate - ((tgate & nplus) - nwell) - ((tgate & pplus) & nwell),
    'gate_oxide': tgate,
    'pwell': kdb.Region(kdb.Box(x0, y, x1, y + 1)) - nwell,
}
out.update({k: v for k, v in drawn.items() if k not in out and k not in ('active', 'nimplant', 'pimplant', 'pwell')})
json.dump({k: sorted([p.bbox().left, p.bbox().right] for p in r.merged().each()) for k, r in out.items()}, sys.stdout)
